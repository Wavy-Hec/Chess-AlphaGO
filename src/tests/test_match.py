"""Does a match play like the page does, and give the points to the right side?"""

import jax
import pytest

import match
from play.agent import Agent


@pytest.fixture(scope="module")
def beginner():
    return Agent.untrained("gardner_chess")


def test_it_plays_and_scores_like_the_page(agent, beginner):
    """Play the same games again, one move at a time, with the code behind the page."""
    openings, simulations = 3, 8
    with_white, with_black = match.play_match(agent, beginner, openings, simulations)

    board = agent.board
    step = jax.jit(jax.vmap(board.env.step))
    states = match.random_openings(board.env, step, openings)
    for i in range(openings):
        for color, points in (("white", with_white[i]), ("black", with_black[i])):
            state = jax.tree.map(lambda x: x[i], states)
            while board.ending(state) is None:
                player = agent if board.turn(state) == color else beginner
                move = player.think(state, simulations)["move"]
                state = board.step(state, board.moves(state)[move])
            winner = board.ending(state)["winner"]
            assert points == {color: 1, None: 0.5}.get(winner, 0)


def test_the_trained_network_beats_a_beginner_with_both_colors(agent, beginner):
    with_white, with_black = match.play_match(agent, beginner, openings=8, simulations=8)
    assert with_white.mean() > 0.8 and with_black.mean() > 0.8


@pytest.mark.parametrize("better, worse, chance", [
    (0, 0, 1), (5, 5, 1), (3, 0, 0.25), (0, 3, 0.25), (9, 1, 22 / 1024), (30, 5, 2.2e-5),
])
def test_chance_of_luck(better, worse, chance):
    assert match.chance_of_luck(better, worse) == pytest.approx(chance, rel=0.05)
