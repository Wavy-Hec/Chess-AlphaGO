"""Does a whole game hold together, from the first move to the result?

Run from src/:  python tests/test_game.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from play.agent import Agent
from play.game import Game

AGENT = Agent.load()


def refuses(action, *arguments):
    try:
        action(*arguments)
    except ValueError:
        return True
    return False


def test_a_game_played_to_the_end():
    for you in ("white", "black"):
        game = Game(AGENT, you, simulations=0)
        while game.result is None:
            if game.your_turn:
                game.play(game.view()["legal"][0])
            else:
                game.reply()
            json.dumps(game.view())  # the page receives this, so it has to survive the trip
        # The network explains its own moves and only those: every second one.
        yours = 0 if you == "white" else 1
        assert [bool(move["thinking"]) for move in game.moves[:4]] == [i % 2 != yours for i in range(4)]
        assert game.view()["legal"] == []


def test_it_refuses_what_is_not_allowed():
    game = Game(AGENT, "white", simulations=0)
    assert refuses(game.reply)  # it is your turn
    assert refuses(game.play, "a1a5")  # a rook cannot jump over pawns
    game.play("b1c3")
    assert refuses(game.play, "a2a3")  # now it is the network's turn
    game.resign()
    assert game.result == {"winner": "black", "how": "resignation"}
    assert refuses(game.reply)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
