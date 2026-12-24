"""Does the opponent load properly, think honestly, and see a mate when there is one?

Run from src/:  python tests/test_agent.py
"""

import glob
import hashlib
import os
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)

import jax
import numpy as np
from pgx.gardner_chess import _from_fen as small_position

from play.agent import Agent, _read_checkpoint

AGENT = Agent.load()


def test_what_it_reports_adds_up():
    state = AGENT.board.start()
    for simulations in (0, 32):
        thinking = AGENT.think(state, simulations)
        options = thinking["options"]
        assert {option["move"] for option in options} == set(AGENT.board.moves(state))
        assert abs(sum(option["instinct"] for option in options) - 1) < 1e-4
        assert abs(sum(option["settled"] for option in options) - 1) < 1e-4
        assert [option["move"] for option in options if option["played"]] == [thinking["move"]]
        assert -1 <= thinking["expects"] <= 1


def test_without_looking_ahead_it_plays_its_first_instinct():
    thinking = AGENT.think(AGENT.board.start(), simulations=0)
    favourite = max(thinking["options"], key=lambda option: option["instinct"])
    assert thinking["move"] == favourite["move"]
    assert all(option["expects"] is None for option in thinking["options"])


def test_it_plays_a_checkmate_that_it_finds():
    # In the last one its instinct prefers to make a queen, and the search alone would do that.
    for fen in ("k4/4Q/1K3/5/5 w - - 0 1", "5/5/1k3/4q/K4 b - - 0 1", "rnb1k/pP1qp/3p1/pB1PP/RN1QK w - - 1 5"):
        state = small_position(fen)
        thinking = AGENT.think(state, simulations=128)
        after = AGENT.board.step(state, AGENT.board.moves(state)[thinking["move"]])
        assert AGENT.board.ending(after)["how"] == "checkmate", (fen, thinking["move"])
        assert thinking["expects"] == 1  # and it knows that this wins


def test_it_reads_the_settings_saved_by_train_py():
    path = sorted(glob.glob(os.path.join(SRC, "checkpoints", "gardner_chess_*", "*.ckpt")))[0]
    settings = _read_checkpoint(path)["settings"]
    assert settings["num_channels"] == 128 and settings["selfplay_batch_size"] == 1024
    agent = Agent.load(path)
    assert agent.name == "your network, iteration 0"
    assert agent.think(agent.board.start(), simulations=0)["move"] in agent.board.moves(agent.board.start())


def test_random_numbers_repeat():
    # Training needs them. NVIDIA warned in early 2025 that JAX's did not repeat on 50-series cards.
    draw = jax.jit(lambda key: jax.random.bits(key, (1 << 20,)))
    seen = {hashlib.sha256(np.asarray(draw(jax.random.PRNGKey(0))).tobytes()).hexdigest()[:16] for _ in range(50)}
    assert seen == {"7a5f93479f388954"}  # the same million numbers every time, on every computer


def test_an_untrained_network_can_play_full_chess():
    agent = Agent.untrained("chess")
    state = agent.board.start()
    assert agent.think(state, simulations=0)["move"] in agent.board.moves(state)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
