"""The board: pgx's rules, translated into normal chess notation.

pgx always shows a position from the side to move, so on Black's turn the board arrives
mirrored top to bottom, with the colors swapped. This file is the only place that deals
with that. Everything it hands out is the right way up: squares run from "a1", White's
pieces are upper case, and a move is "b1c3", or "a4a5q" when a pawn promotes.
"""

from typing import Callable, NamedTuple

import jax
import numpy as np
import pgx
from pgx import gardner_chess as five
from pgx._src.games import chess as eight
from pgx.experimental.chess import to_fen

LETTERS = " PNBRQK"  # pgx numbers the pieces 1 to 6. The opponent's are negative.
PAWN = 1


class Rules(NamedTuple):
    """Where to find each fact. pgx's two games store the same things differently."""

    size: int
    landing: np.ndarray  # landing[from_square, plane] is the square a move ends on
    move_limit: int  # pgx calls the game a draw after this many moves, counting both sides
    pieces: Callable  # the position as one flat array, column by column
    black_to_move: Callable
    quiet_moves: Callable  # moves in a row without a capture or a pawn move
    can_move: Callable
    in_check: Callable
    too_few_pieces: Callable
    fen: Callable


RULES = {
    "gardner_chess": Rules(
        size=5,
        landing=np.asarray(five.TO_MAP),
        move_limit=five.MAX_TERMINATION_STEPS,
        pieces=lambda s: s._board,
        black_to_move=lambda s: s._turn,
        quiet_moves=lambda s: s._halfmove_count,
        # Not s.legal_action_mask: once a game is over, pgx marks every move as legal.
        can_move=jax.jit(lambda s: five._legal_action_mask(s).any()),
        # pgx can only say "I could take the enemy king", so ask it from the other side.
        in_check=jax.jit(lambda s: five._is_checking(five._flip(s))),
        too_few_pieces=jax.jit(five.has_insufficient_pieces),
        fen=lambda s: s._to_fen(),
    ),
    "chess": Rules(
        size=8,
        landing=np.asarray(eight.FROM_PLANE),
        move_limit=eight.MAX_TERMINATION_STEPS,
        pieces=lambda s: s._x.board,
        black_to_move=lambda s: s._x.color,
        quiet_moves=lambda s: s._x.halfmove_count,
        can_move=lambda s: s._x.legal_action_mask.any(),
        in_check=jax.jit(lambda s: eight._is_checked(s._x)),
        too_few_pieces=jax.jit(lambda s: eight.has_insufficient_pieces(s._x)),
        fen=to_fen,
    ),
}


class Board:
    """Gardner's 5x5 chess ("gardner_chess") or full chess ("chess")."""

    def __init__(self, env_id: str):
        self.rules = RULES[env_id]
        self.size = self.rules.size
        self.env = pgx.make(env_id)
        # Compile once and reuse. Uncompiled, every call redoes that work and keeps a little
        # memory, until the program crashes.
        self.step = jax.jit(self.env.step)
        self._init = jax.jit(self.env.init)

    def start(self):
        # pgx also numbers the players and hands out White at random. This file ignores the
        # numbers and asks whose turn it is. Only the search in agent.py needs them, to look
        # up who a reward belongs to.
        return self._init(jax.random.PRNGKey(0))

    def turn(self, state) -> str:
        return "black" if self.rules.black_to_move(state) else "white"

    def _square(self, index: int, black: bool) -> str:
        file, rank = divmod(int(index), self.size)
        if black:
            rank = self.size - 1 - rank  # undo pgx's mirror
        return "abcdefgh"[file] + str(rank + 1)

    def squares(self, state) -> dict[str, str]:
        """The position as {"a1": "R", "e5": "k", ...}. Empty squares are left out."""
        black = self.turn(state) == "black"
        found = {}
        for index, piece in enumerate(np.asarray(self.rules.pieces(state))):
            if piece:
                letter = LETTERS[abs(piece)]
                is_white = (piece > 0) != black
                found[self._square(index, black)] = letter if is_white else letter.lower()
        return found

    def moves(self, state) -> dict[str, int]:
        """Every legal move while the game is on, as {"b1c3": the number pgx knows it by}."""
        black = self.turn(state) == "black"
        pieces = np.asarray(self.rules.pieces(state))
        planes = self.rules.landing.shape[1]
        legal = {}
        for action in np.flatnonzero(state.legal_action_mask):
            # A move is numbered from_square * planes + plane, where the plane says
            # which way and how far. The first nine planes are promotions to a rook,
            # bishop or knight. Any other move onto the last rank makes a queen.
            start, plane = divmod(int(action), planes)
            end = self.rules.landing[start, plane]
            name = self._square(start, black) + self._square(end, black)
            if pieces[start] == PAWN and start % self.size == self.size - 2:
                name += "rbn"[plane // 3] if plane < 9 else "q"
            legal[name] = int(action)
        return legal

    def notation(self, state, move: str, after) -> str:
        """Write a move the way chess players do: "b1c3" becomes "Nc3"."""
        squares = self.squares(state)
        start, end, promotion = move[:2], move[2:4], move[4:]
        piece = squares[start].upper()
        # A pawn that changes file is capturing, even en passant onto an empty square.
        takes = end in squares or (piece == "P" and start[0] != end[0])

        if piece == "K" and abs(ord(start[0]) - ord(end[0])) == 2:
            text = "O-O" if end[0] == "g" else "O-O-O"
        elif piece == "P":
            text = f"{start[0]}x{end}" if takes else end
            if promotion:
                text += "=" + promotion.upper()
        else:
            # If another piece of the same kind could go there too, say which one moved.
            others = [m[:2] for m in self.moves(state)
                      if m[2:4] == end and m[:2] != start and squares[m[:2]] == squares[start]]
            if not others:
                which = ""
            elif all(o[0] != start[0] for o in others):
                which = start[0]
            elif all(o[1] != start[1] for o in others):
                which = start[1]
            else:
                which = start
            text = piece + which + ("x" if takes else "") + end

        if self.rules.in_check(after):
            text += "+" if self.rules.can_move(after) else "#"
        return text

    def king_in_check(self, state) -> str | None:
        """The square of the king under attack, if there is one."""
        if not self.rules.in_check(state):
            return None
        king = "k" if self.turn(state) == "black" else "K"
        return next(square for square, piece in self.squares(state).items() if piece == king)

    def ending(self, state) -> dict | None:
        """None while the game is on, otherwise who won (None for a draw) and how."""
        if not state.terminated:
            return None
        if state.rewards.any():
            # Only checkmate pays out, and it is the side to move that has been mated.
            winner = "black" if self.turn(state) == "white" else "white"
            return {"winner": winner, "how": "checkmate"}
        if not self.rules.can_move(state):
            how = "stalemate"
        elif self.rules.too_few_pieces(state):
            how = "too few pieces"
        elif self.rules.quiet_moves(state) >= 100:  # fifty by each side
            how = "fifty moves"
        elif state._step_count >= self.rules.move_limit:
            how = "move limit"
        else:
            how = "repetition"
        return {"winner": None, "how": how}
