"""Does the opponent load, report numbers that add up, and play a checkmate that it finds?"""

import hashlib

import jax
import numpy as np
import pytest
from pgx.gardner_chess import _from_fen as small_position

from play.agent import Agent, _read_checkpoint


@pytest.mark.parametrize("simulations", [0, 32])
def test_what_it_reports_adds_up(agent, simulations):
    state = agent.board.start()
    thinking = agent.think(state, simulations)
    options = thinking["options"]
    assert {option["move"] for option in options} == set(agent.board.moves(state))
    assert sum(option["instinct"] for option in options) == pytest.approx(1, abs=1e-4)
    assert sum(option["settled"] for option in options) == pytest.approx(1, abs=1e-4)
    assert [option["move"] for option in options if option["played"]] == [thinking["move"]]
    assert -1 <= thinking["expects"] <= 1


def test_without_looking_ahead_it_plays_its_first_instinct(agent):
    thinking = agent.think(agent.board.start(), simulations=0)
    favorite = max(thinking["options"], key=lambda option: option["instinct"])
    assert thinking["move"] == favorite["move"]
    assert all(option["expects"] is None for option in thinking["options"])


@pytest.mark.parametrize("fen", [
    "k4/4Q/1K3/5/5 w - - 0 1",
    "5/5/1k3/4q/K4 b - - 0 1",
    # Here its instinct prefers to make a queen, and the search alone would do that.
    "rnb1k/pP1qp/3p1/pB1PP/RN1QK w - - 1 5",
])
def test_it_plays_a_checkmate_that_it_finds(agent, fen):
    state = small_position(fen)
    thinking = agent.think(state, simulations=128)
    after = agent.board.step(state, agent.board.moves(state)[thinking["move"]])
    assert agent.board.ending(after) == {"winner": agent.board.turn(state), "how": "checkmate"}
    assert thinking["expects"] == 1  # and it knows that this wins


def test_it_reads_the_settings_saved_by_train_py():
    path = "checkpoints/gardner_chess_20251118091232/000000.ckpt"
    settings = _read_checkpoint(path)["settings"]
    assert settings["num_channels"] == 128 and settings["selfplay_batch_size"] == 1024
    agent = Agent.load(path)
    assert agent.name == "your network, iteration 0"
    state = agent.board.start()
    assert agent.think(state, simulations=0)["move"] in agent.board.moves(state)


def test_random_numbers_repeat():
    # Training needs them. NVIDIA warned in early 2025 that JAX's did not repeat on 50-series GPUs.
    draw = jax.jit(lambda key: jax.random.bits(key, (1 << 20,)))
    for _ in range(50):
        numbers = np.asarray(draw(jax.random.PRNGKey(0)))
        # The same million numbers every time, on every computer.
        assert hashlib.sha256(numbers.tobytes()).hexdigest()[:16] == "7a5f93479f388954"


def test_an_untrained_network_can_play_full_chess():
    agent = Agent.untrained("chess")
    state = agent.board.start()
    assert agent.think(state, simulations=0)["move"] in agent.board.moves(state)
