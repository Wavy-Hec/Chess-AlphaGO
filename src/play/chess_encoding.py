"""Conversion between pgx full-chess actions and standard chess notation (UCI/FEN).

WHY THIS EXISTS
---------------
pgx represents the chess board *from the side-to-move's perspective* and flips it
after every move. So a raw action index (``from_square * 73 + plane``) and the
internal ``state._x.board`` are in a relative frame, not absolute coordinates.
Decoding actions to absolute squares by hand is error-prone for black-to-move
positions, castling, en passant and promotions.

To be correct-by-construction we lean on pgx's own ``to_fen`` (which un-flips the
board into a standard FEN) and recover a move by *applying the action and diffing
the board before/after*. This sidesteps every flip/rotation subtlety: we only ever
read absolute coordinates out of FEN strings.

The public surface the rest of the app uses:

    state_to_fen(state)        -> str           # standard FEN
    fen_to_state(fen)          -> pgx.State      # single (unbatched) state
    legal_actions(state)       -> np.ndarray     # legal action indices
    action_to_uci(state, a)    -> str            # e.g. "e2e4", "e7e8q", "e1g1"
    uci_to_action(state, uci)  -> int            # inverse, over the legal moves
    legal_uci_map(state)       -> dict[str,int]  # {uci: action} for this position
    legal_uci_list(state)      -> list[str]
    game_status(state)         -> str            # in_progress/checkmate/...

All functions operate on a *single* (non-batched) pgx state.
"""

from __future__ import annotations

import functools

import jax
import numpy as np

import pgx
import pgx.experimental.chess as pgx_chess

# Single shared chess environment. pgx envs are stateless/functional, so one
# instance is safe to reuse for stepping (env.step returns a new state).
_ENV = pgx.make("chess")

# IMPORTANT: jit env.step ONCE and reuse it. Calling pgx's chess env.step eagerly
# per move re-runs XLA codegen for the (very large) chess kernels every time and,
# on CPU, quickly exhausts the LLVM JIT's executable-memory slabs ("Unable to
# allocate section memory"). A single jitted, cached executable avoids that.
_STEP = jax.jit(_ENV.step)

NUM_ACTIONS = _ENV.num_actions  # expected 4672 for full chess


# --------------------------------------------------------------------------- #
# FEN <-> state
# --------------------------------------------------------------------------- #
def state_to_fen(state) -> str:
    """Standard FEN for a single pgx chess state (pgx un-flips internally)."""
    return pgx_chess.to_fen(state)


def fen_to_state(fen: str):
    """Build a single (unbatched) pgx chess state from a FEN string."""
    return pgx_chess.from_fen(fen)


# --------------------------------------------------------------------------- #
# FEN placement parsing (absolute coordinates)
# --------------------------------------------------------------------------- #
def _parse_placement(fen: str) -> dict[int, str]:
    """Parse the placement field of a FEN into {square_index: piece_char}.

    Square index is 0..63 with a1=0, b1=1, ..., h1=7, a2=8, ..., h8=63
    (file + 8 * rank, file/rank zero-based). Piece chars are standard FEN
    (uppercase = white, lowercase = black). Empty squares are omitted.
    """
    placement = fen.split(" ", 1)[0]
    board: dict[int, str] = {}
    ranks = placement.split("/")  # ranks[0] is rank 8, ranks[7] is rank 1
    for i, rank_str in enumerate(ranks):
        rank = 7 - i  # zero-based rank index (0 = rank 1)
        file = 0
        for ch in rank_str:
            if ch.isdigit():
                file += int(ch)
            else:
                board[file + 8 * rank] = ch
                file += 1
    return board


def _square_name(sq: int) -> str:
    """0..63 -> algebraic name, e.g. 0 -> 'a1', 63 -> 'h8'."""
    return f"{chr(ord('a') + (sq % 8))}{(sq // 8) + 1}"


def _active_color_is_white(fen: str) -> bool:
    return fen.split(" ")[1] == "w"


# --------------------------------------------------------------------------- #
# Legal action enumeration
# --------------------------------------------------------------------------- #
def legal_actions(state) -> np.ndarray:
    """Indices where ``state.legal_action_mask`` is True."""
    return np.flatnonzero(np.asarray(state.legal_action_mask))


# --------------------------------------------------------------------------- #
# action -> UCI via before/after board diff
# --------------------------------------------------------------------------- #
def action_to_uci(state, action: int) -> str:
    """Recover the UCI string for ``action`` applied to ``state``.

    Works by stepping the env and diffing the absolute (FEN-derived) board:
    the mover's piece that disappears marks the origin, the mover's piece that
    appears marks the destination, and a pawn becoming a non-pawn marks a
    promotion. Castling is encoded as the king's two-square move (e1g1/e1c1),
    matching the UCI convention used by chess.js/python-chess.
    """
    fen_before = state_to_fen(state)
    mover_white = _active_color_is_white(fen_before)
    before = _parse_placement(fen_before)

    next_state = _STEP(state, int(action))
    after = _parse_placement(state_to_fen(next_state))

    def is_mover(piece: str | None) -> bool:
        if piece is None:
            return False
        return piece.isupper() if mover_white else piece.islower()

    # Squares the mover vacated / arrived at.
    from_candidates: list[int] = []
    to_candidates: list[int] = []
    all_squares = set(before) | set(after)
    for sq in all_squares:
        b = before.get(sq)
        a = after.get(sq)
        if b == a:
            continue
        if is_mover(b):  # a mover piece left this square
            from_candidates.append(sq)
        if is_mover(a):  # a mover piece now sits here
            to_candidates.append(sq)

    if not from_candidates or not to_candidates:
        raise ValueError(
            f"Could not decode action {action}: "
            f"from={from_candidates} to={to_candidates} "
            f"(before={fen_before})"
        )

    king = "K" if mover_white else "k"
    if len(from_candidates) > 1 or len(to_candidates) > 1:
        # Castling: two mover pieces moved (king + rook). Encode the king move.
        from_sq = next((s for s in from_candidates if before.get(s) == king), from_candidates[0])
        to_sq = next((s for s in to_candidates if after.get(s) == king), to_candidates[0])
    else:
        from_sq = from_candidates[0]
        to_sq = to_candidates[0]

    uci = _square_name(from_sq) + _square_name(to_sq)

    # Promotion: a pawn left the origin but a non-pawn arrived at the destination.
    moved_piece = before.get(from_sq, "")
    arrived_piece = after.get(to_sq, "")
    if moved_piece.upper() == "P" and arrived_piece.upper() != "P":
        uci += arrived_piece.lower()  # q/r/b/n

    return uci


# --------------------------------------------------------------------------- #
# Per-position legal-move maps (cached by FEN)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=4096)
def _legal_uci_map_by_fen(fen: str) -> dict[str, int]:
    state = fen_to_state(fen)
    return {action_to_uci(state, int(a)): int(a) for a in legal_actions(state)}


def legal_uci_map(state) -> dict[str, int]:
    """{uci: action} for every legal action in this position (cached by FEN)."""
    return dict(_legal_uci_map_by_fen(state_to_fen(state)))


def legal_uci_list(state) -> list[str]:
    return list(_legal_uci_map_by_fen(state_to_fen(state)).keys())


def uci_to_action(state, uci: str) -> int:
    """Action index for a UCI move in this position. Raises if illegal."""
    mapping = _legal_uci_map_by_fen(state_to_fen(state))
    if uci not in mapping:
        raise KeyError(f"Illegal/unknown move {uci!r}; legal: {sorted(mapping)}")
    return mapping[uci]


# --------------------------------------------------------------------------- #
# Game status
# --------------------------------------------------------------------------- #
def game_status(state) -> str:
    """Coarse game status string derived from terminal flags and rewards.

    Returns one of: in_progress, checkmate, stalemate, draw.
    (Win/loss attribution relative to the human is done in the session layer,
    which knows which color the human is playing.)
    """
    terminated = bool(np.asarray(state.terminated))
    truncated = bool(np.asarray(state.truncated))
    if not terminated and not truncated:
        return "in_progress"
    rewards = np.asarray(state.rewards)
    if terminated and np.any(rewards != 0):
        return "checkmate"
    # Terminated with zero reward = stalemate / draw rule; truncated = step cap.
    return "draw" if truncated else "stalemate"


def step(state, action: int):
    """Apply an action to a single state (cached jitted env.step)."""
    return _STEP(state, int(action))


def new_initial_state(seed: int = 0):
    """A fresh starting position (single, unbatched)."""
    import jax

    return _ENV.init(jax.random.PRNGKey(seed))
