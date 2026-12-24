"""Does a stopped run go on exactly where it was, without harming anything it already saved?"""

import csv
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import jax
import numpy as np
import pytest

import checkpoint
from play.agent import Agent, _Unpickler

SETTINGS = {"env_id": "chess", "num_channels": 128, "num_layers": 6, "resnet_v2": True, "seed": 0,
            "selfplay_batch_size": 64, "max_num_iters": 400}
# As much of a stopped run as checkpoint.settings looks at.
STOPPED = {"iteration": 120, "config": SimpleNamespace(**SETTINGS)}


def test_a_crash_while_saving_leaves_the_last_checkpoint_alone(tmp_path):
    path = f"{tmp_path}/000010.ckpt"
    checkpoint.save(path, {"iteration": 10})
    with pytest.raises(Exception):
        checkpoint.save(path, {"iteration": 10, "cannot be saved": lambda: None})
    assert checkpoint.load(path) == {"iteration": 10}


def test_a_finished_network_is_not_a_run():
    with pytest.raises(SystemExit, match="finished network"):
        checkpoint.load("baselines/gardner_chess_v0.ckpt")


def test_it_will_not_write_over_later_checkpoints(tmp_path):
    for name, iteration in [("000000", 0), ("000010", 10), ("000020", 20), ("best", 10)]:
        checkpoint.save(f"{tmp_path}/{name}.ckpt", {"iteration": iteration})
    assert checkpoint.load(f"{tmp_path}/000020.ckpt")["iteration"] == 20
    for name in ("000010", "best"):
        with pytest.raises(SystemExit, match="000020.ckpt"):
            checkpoint.load(f"{tmp_path}/{name}.ckpt")


def test_it_keeps_the_old_settings_unless_you_type_new_ones():
    new = checkpoint.settings(STOPPED, {"resume": "x", "max_num_iters": 800})
    assert new == {**SETTINGS, "resume": "x", "max_num_iters": 800}


@pytest.mark.parametrize("name, value", [
    ("env_id", "gardner_chess"), ("num_channels", 64), ("num_layers", 2), ("resnet_v2", False),
    ("seed", 1),
])
def test_some_settings_cannot_change(name, value):
    with pytest.raises(SystemExit, match=f"{name}={SETTINGS[name]}"):
        checkpoint.settings(STOPPED, {name: value})


def test_a_finished_run_needs_a_higher_max_num_iters():
    with pytest.raises(SystemExit, match="max_num_iters"):
        checkpoint.settings({**STOPPED, "iteration": 400}, {"resume": "x"})


def read(run):
    """The last checkpoint of a run, and its log."""
    with open(run / "000004.ckpt", "rb") as f:
        end = _Unpickler(f).load()
    with open(run / "timing.csv", newline="") as f:
        return end, list(csv.DictReader(f))


@pytest.mark.parametrize("command", ["train.py", "train.py env_id=chess"], ids=["5x5", "8x8"])
def test_a_continued_run_ends_like_one_that_never_stopped(command, tmp_path):
    script, *board = command.split()
    shutil.copytree("baselines", tmp_path / "baselines")  # train.py looks for it where it runs

    # On the CPU, because a GPU may round differently from one run to the next.
    # The cache saves the second run from compiling everything again.
    env = {**os.environ, "JAX_PLATFORMS": "cpu",
           "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "cache")}

    def train(*settings):
        command = [sys.executable, os.path.abspath(script), *settings]
        subprocess.run(command, cwd=tmp_path, env=env, check=True)

    train(*board, "num_channels=16", "num_layers=1", "selfplay_batch_size=8", "num_simulations=2",
          "max_num_steps=8", "training_batch_size=16", "eval_interval=2", "max_num_iters=5")
    [whole] = (tmp_path / "checkpoints").iterdir()

    # Cut a copy back, as if it had crashed after iteration 3. Its last checkpoint is then the
    # one from iteration 2.
    crashed = shutil.copytree(whole, tmp_path / "checkpoints" / "crashed")
    (crashed / "000004.ckpt").unlink()
    timing = crashed / "timing.csv"
    header_and_three_rows = timing.read_text().splitlines(keepends=True)[:4]
    timing.write_text("".join(header_and_three_rows))
    train("resume=checkpoints/crashed/000002.ckpt")  # the checkpoint has the other settings

    whole_end, whole_log = read(whole)
    crashed_end, crashed_log = read(crashed)
    for part in ("model", "opt_state", "rng_key", "iteration", "frames"):
        same = jax.tree_util.tree_map(np.array_equal, whole_end[part], crashed_end[part])
        assert all(jax.tree_util.tree_leaves(same)), part
    assert [row["iteration"] for row in crashed_log] == ["1", "2", "3", "4", "5"]
    for log in (whole_log, crashed_log):
        # "hours" goes on counting after a stop, so the last one covers every iteration.
        seconds = sum(float(row["iter_seconds"]) for row in log)
        assert float(log[-1]["hours"]) * 3600 == pytest.approx(seconds)
        for row in log:
            # No two runs are equally fast.
            del row["hours"], row["iter_seconds"], row["frames_per_sec"]
    assert whole_log == crashed_log

    # You can play the result. It only loads if agent.py builds a network of the size that
    # train.py saved, because this one is much smaller than usual.
    agent = Agent.load(crashed / "000004.ckpt")
    assert agent.name == "your network, iteration 4"
    state = agent.board.start()
    assert agent.think(state, simulations=0)["move"] in agent.board.moves(state)
