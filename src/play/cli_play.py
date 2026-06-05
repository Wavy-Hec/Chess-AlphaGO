"""Play full 8x8 chess against the AlphaZero agent in the terminal.

This is the Phase 1 milestone: a complete human-vs-agent game loop with no web
stack. The agent here may be untrained (random weights) if no checkpoint is given
-- it still plays *legal* chess, which is enough to validate the whole pipeline.

Usage (inside the pgx conda env):
    python -m play.cli_play                         # fresh/untrained agent, you=white
    python -m play.cli_play --checkpoint path.ckpt  # load a trained agent
    python -m play.cli_play --color black           # play as black
    python -m play.cli_play --simulations 200       # MCTS strength (Phase 2)

Enter moves in UCI (e.g. e2e4, e7e8q, e1g1 for castling). Commands: 'moves'
lists legal moves, 'fen' prints the FEN, 'quit' exits.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from play import chess_encoding as ce  # noqa: E402
from play.agent import Agent  # noqa: E402

# Unicode glyphs for a readable terminal board.
_GLYPH = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}


def render_board(state, flip: bool) -> str:
    """ASCII board from the FEN placement. flip=True shows black's perspective."""
    fen = ce.state_to_fen(state)
    board = ce._parse_placement(fen)  # {square: piece}
    ranks = range(7, -1, -1) if not flip else range(0, 8)
    files = range(0, 8) if not flip else range(7, -1, -1)
    lines = []
    for r in ranks:
        row = [f"{r + 1} "]
        for f in files:
            piece = board.get(f + 8 * r)
            row.append(_GLYPH.get(piece, ".") if piece else ".")
        lines.append(" ".join(row))
    file_labels = "abcdefgh" if not flip else "hgfedcba"
    lines.append("  " + " ".join(file_labels))
    return "\n".join(lines)


def human_turn(state, human_color: int) -> int:
    """Prompt for a legal UCI move; return the chosen action index."""
    legal = ce.legal_uci_map(state)
    while True:
        raw = input("Your move (UCI, or 'moves'/'fen'/'quit'): ").strip().lower()
        if raw in ("quit", "exit", "q"):
            print("Bye.")
            sys.exit(0)
        if raw == "moves":
            print("  legal:", " ".join(sorted(legal)))
            continue
        if raw == "fen":
            print("  fen:", ce.state_to_fen(state))
            continue
        if raw in legal:
            return legal[raw]
        print(f"  '{raw}' is not legal. Type 'moves' to list options.")


def result_text(state, human_color: int) -> str:
    status = ce.game_status(state)
    if status in ("stalemate", "draw"):
        return f"Game over: {status} (1/2-1/2)."
    if status == "checkmate":
        rewards = np.asarray(state.rewards)
        human_reward = float(rewards[human_color])
        if human_reward > 0:
            return "Checkmate -- you win! \U0001F389"
        if human_reward < 0:
            return "Checkmate -- the agent wins."
        return "Game over."
    return "Game over."


def main():
    ap = argparse.ArgumentParser(description="Play chess vs the AlphaZero agent (CLI).")
    ap.add_argument("--checkpoint", default=None, help="Path to a .ckpt; omit for an untrained agent.")
    ap.add_argument("--color", choices=["white", "black"], default="white", help="Your color.")
    ap.add_argument("--simulations", type=int, default=0,
                    help="MCTS simulations for the agent (0 = greedy; needs Phase 2 for >0).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    human_color = 0 if args.color == "white" else 1

    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        agent = Agent.from_checkpoint(args.checkpoint, num_simulations=args.simulations)
        if agent.env_id != "chess":
            print(f"WARNING: checkpoint env_id is {agent.env_id!r}, not 'chess'.")
    else:
        print("No checkpoint given -- using an UNTRAINED agent (legal but weak/random moves).")
        agent = Agent.fresh(env_id="chess", seed=args.seed, num_simulations=args.simulations)

    state = ce.new_initial_state(seed=args.seed)
    flip = human_color == 1
    print("\nYou are", args.color.upper(), "| agent simulations:", args.simulations)
    print("(first agent move may take a moment to JIT-compile)\n")

    while ce.game_status(state) == "in_progress":
        print(render_board(state, flip))
        print()
        if int(state.current_player) == human_color:
            action = human_turn(state, human_color)
            uci = ce.action_to_uci(state, action)
            print(f"  you played: {uci}")
        else:
            print("  agent thinking...")
            action = agent.select_move(state, num_simulations=args.simulations)
            uci = ce.action_to_uci(state, action)
            print(f"  agent played: {uci}")
        state = ce.step(state, action)
        print()

    print(render_board(state, flip))
    print()
    print(result_text(state, human_color))


if __name__ == "__main__":
    main()
