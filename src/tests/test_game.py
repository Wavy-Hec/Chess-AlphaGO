"""Does a whole game hold together, from the first move to the result?"""

import json

import pytest

from play.game import Game


@pytest.mark.parametrize("you", ["white", "black"])
def test_a_game_played_to_the_end(agent, you):
    game = Game(agent, you, simulations=0)
    while game.result is None:
        if game.your_turn:
            game.play(game.view()["legal"][0])
        else:
            game.reply()
        json.dumps(game.view())  # the page receives this, so it has to survive the trip
    # The network explains its own moves and only those: every second one.
    explained = [bool(move["thinking"]) for move in game.moves[:4]]
    expected = [False, True, False, True] if you == "white" else [True, False, True, False]
    assert explained == expected
    assert game.view()["legal"] == []


def test_it_refuses_what_is_not_allowed(agent):
    game = Game(agent, "white", simulations=0)
    with pytest.raises(ValueError):
        game.reply()  # it is your turn
    with pytest.raises(ValueError):
        game.play("a1a5")  # a rook cannot jump over pawns
    game.play("b1c3")
    with pytest.raises(ValueError):
        game.play("a2a3")  # now it is the network's turn
    game.resign()
    assert game.result == {"winner": "black", "how": "resignation"}
    with pytest.raises(ValueError):
        game.reply()
