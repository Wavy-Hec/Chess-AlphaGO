"""Play in the terminal. Run it from src/:

    python -m play.cli_play                                             # 5x5, trained network
    python -m play.cli_play --color black --simulations 400
    python -m play.cli_play --checkpoint checkpoints/<run>/000400.ckpt  # one you trained
    python -m play.cli_play --board 8                                   # full chess, untrained

Type moves as "b1c3", or "a4a5q" to promote. Also: "moves", "fen", "quit".
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from play.agent import Agent  # noqa: E402
from play.game import Game  # noqa: E402

GLYPHS = dict(zip("KQRBNPkqrbnp", "♔♕♖♗♘♙♚♛♜♝♞♟"))


def draw(game: Game) -> str:
    """The board as text, with your side at the bottom."""
    size = game.board.size
    files, ranks = "abcdefgh"[:size], range(size, 0, -1)
    if game.you == "black":
        files, ranks = files[::-1], range(1, size + 1)
    squares = game.board.squares(game.state)
    rows = [f"{rank} " + " ".join(GLYPHS.get(squares.get(f"{file}{rank}"), "·") for file in files) for rank in ranks]
    return "\n".join(["", *rows, "  " + " ".join(files), ""])


def ask(game: Game) -> str:
    legal = game.board.moves(game.state)
    while True:
        typed = input("Your move: ").strip().lower()
        if typed in legal:
            return typed
        if typed == "quit":
            sys.exit()
        if typed == "fen":
            print(game.board.rules.fen(game.state))
        else:
            print("Legal moves:", " ".join(sorted(legal)))


def explain(move: dict) -> str:
    """One line on what the network played and whether the search changed its mind."""
    thinking = move["thinking"]
    first = max(thinking["options"], key=lambda option: option["instinct"])
    mind = "its first instinct" if first["played"] else f"first instinct was {first['notation']}"
    score = (1 + thinking["expects"]) / 2
    return f"The network plays {move['notation']} ({mind}). It expects to score {score:.0%}, where 50% is a draw."


def main():
    parser = argparse.ArgumentParser(description="Play chess against the network.")
    parser.add_argument("--checkpoint", help="a .ckpt file from train.py or train_chess.py")
    parser.add_argument("--board", choices=["5", "8"], default="5", help="8 is full chess, untrained")
    parser.add_argument("--color", choices=["white", "black"], default="white", help="your side")
    parser.add_argument("--simulations", type=int, default=128, help="how many times it looks ahead before each move")
    args = parser.parse_args()

    if args.checkpoint:
        agent = Agent.load(args.checkpoint)
    else:
        agent = Agent.untrained("chess") if args.board == "8" else Agent.load()

    game = Game(agent, args.color, args.simulations)
    print(f"You are {args.color}, against {agent.name}. Its first move takes a few seconds.")
    while game.result is None:
        if game.your_turn:
            print(draw(game))
            game.play(ask(game))
        else:
            game.reply()
            print(explain(game.moves[-1]))

    winner, how = game.result["winner"], game.result["how"]
    print(draw(game))
    print(f"Draw: {how}." if winner is None else f"{'You win' if winner == game.you else 'The network wins'}: {how}.")


if __name__ == "__main__":
    main()
