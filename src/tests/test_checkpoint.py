"""Does a stopped run go on exactly where it was, without harming anything it already saved?

Run from src/:  python tests/test_checkpoint.py     (takes a minute or two, because it really trains)
"""

import csv
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)

import jax
import numpy as np

import checkpoint

SETTINGS = {"env_id": "chess", "num_channels": 128, "num_layers": 6, "resnet_v2": True, "seed": 0,
            "selfplay_batch_size": 256, "max_num_iters": 400}


def refuses(action, *arguments):
    try:
        action(*arguments)
    except SystemExit as reason:
        return str(reason)
    raise AssertionError("it should have refused")


def test_a_crash_while_saving_leaves_the_last_checkpoint_alone():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "000010.ckpt")
        checkpoint.save(path, {"iteration": 10})
        try:
            checkpoint.save(path, {"iteration": 10, "cannot be saved": lambda: None})
        except Exception:
            pass
        assert checkpoint.load(path) == {"iteration": 10}


def test_it_will_not_write_over_later_checkpoints():
    with tempfile.TemporaryDirectory() as folder:
        for iteration in (0, 10, 20):
            checkpoint.save(os.path.join(folder, f"{iteration:06d}.ckpt"), {"iteration": iteration})
        checkpoint.save(os.path.join(folder, "best.ckpt"), {"iteration": 10})
        assert checkpoint.load(os.path.join(folder, "000020.ckpt"))["iteration"] == 20
        assert "000020.ckpt" in refuses(checkpoint.load, os.path.join(folder, "000010.ckpt"))
        assert "000020.ckpt" in refuses(checkpoint.load, os.path.join(folder, "best.ckpt"))


def test_it_keeps_the_old_settings_unless_you_type_new_ones():
    stopped = {"iteration": 120, "config": SimpleNamespace(**{**SETTINGS, "selfplay_batch_size": 64})}
    new = checkpoint.settings(stopped, {"resume": "x", "max_num_iters": 800})
    assert new == {**SETTINGS, "selfplay_batch_size": 64, "max_num_iters": 800, "resume": "x"}
    others = {"env_id": "gardner_chess", "num_channels": 64, "num_layers": 2, "resnet_v2": False, "seed": 1}
    for name, other in others.items():
        assert f"{name}={SETTINGS[name]}" in refuses(checkpoint.settings, stopped, {name: other})
    stopped["iteration"] = 400
    assert "max_num_iters" in refuses(checkpoint.settings, stopped, {"resume": "x"})


class OpenAnyway(pickle.Unpickler):
    """Reads a checkpoint without the trainer that wrote it."""

    def find_class(self, module, name):
        return SimpleNamespace if name == "Config" else super().find_class(module, name)


def test_a_continued_run_ends_like_one_that_never_stopped():
    trainers = ("train.py", "train_chess.py")
    tiny = ["num_channels=16", "num_layers=1", "selfplay_batch_size=8", "num_simulations=2", "max_num_steps=8",
            "training_batch_size=16", "eval_interval=2", "max_num_iters=5"]

    def train(top, options):
        """Run both trainers at once, each in its own folder, and wait for them."""
        # On the processor, because a graphics card may round differently from one run to the next.
        quiet = {**os.environ, "JAX_PLATFORMS": "cpu", "WANDB_MODE": "disabled",
                 "JAX_COMPILATION_CACHE_DIR": os.path.join(top, "cache")}
        jobs = [subprocess.Popen([sys.executable, os.path.join(SRC, trainer), *options[trainer]],
                                 cwd=os.path.join(top, trainer), env=quiet, stdout=subprocess.DEVNULL)
                for trainer in trainers]
        assert [job.wait() for job in jobs] == [0, 0]

    def look(folder):
        """The last checkpoint, and the log without the columns that measure time."""
        with open(os.path.join(folder, "000004.ckpt"), "rb") as f:
            end = OpenAnyway(f).load()
        with open(os.path.join(folder, "timing.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        assert np.isclose(float(rows[-1]["hours"]) * 3600, sum(float(row["iter_seconds"]) for row in rows))
        log = [{name: value for name, value in row.items() if name != "hours" and "sec" not in name} for row in rows]
        return end, log

    with tempfile.TemporaryDirectory() as top:
        for trainer in trainers:
            os.mkdir(os.path.join(top, trainer))
            os.symlink(os.path.join(SRC, "baselines"), os.path.join(top, trainer, "baselines"))
        train(top, {trainer: tiny for trainer in trainers})

        # Copy each run and cut the copy back, as if it had crashed after iteration 3. Its last
        # checkpoint is then the one from iteration 2.
        for trainer in trainers:
            os.chdir(os.path.join(top, trainer, "checkpoints"))
            shutil.copytree(os.listdir(".")[0], "whole")
            os.rename(next(name for name in os.listdir(".") if name != "whole"), "crashed")
            os.remove("crashed/000004.ckpt")
            with open("crashed/timing.csv") as f:
                rows = f.readlines()[:4]
            with open("crashed/timing.csv", "w") as f:
                f.writelines(rows)
        os.chdir(SRC)
        train(top, {trainer: ["resume=checkpoints/crashed/000002.ckpt"] for trainer in trainers})

        for trainer in trainers:
            whole, continued = (look(os.path.join(top, trainer, "checkpoints", name)) for name in ("whole", "crashed"))
            for part in ("model", "opt_state", "rng_key", "iteration", "frames"):
                same = jax.tree_util.tree_map(np.array_equal, whole[0][part], continued[0][part])
                assert all(jax.tree_util.tree_leaves(same)), (trainer, part)
            assert [row["iteration"] for row in continued[1]] == ["1", "2", "3", "4", "5"], trainer
            assert whole[1] == continued[1], trainer


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name, flush=True)
