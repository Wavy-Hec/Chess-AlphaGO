"""Saves a training run, and continues a stopped one.

    python train.py resume=checkpoints/<run>/000120.ckpt

A checkpoint holds everything the training loop knows at the start of an iteration: the
network, the optimizer's memory, the random key and the counters. Put those back, and the
loop goes on as if it had never stopped.
"""

import csv
import os
import pickle
import re

# The saved weights only fit a network of this shape playing this game, and the random numbers
# go on from the saved key, so a new seed would do nothing.
FIXED = ("env_id", "num_channels", "num_layers", "resnet_v2", "seed")


def save(path, contents):
    """Write a checkpoint. It gets its real name last, so a crash cannot leave half of one."""
    with open(path + ".part", "wb") as f:
        pickle.dump(contents, f)
        f.flush()
        os.fsync(f.fileno())  # wait until it is really on the disk, in case the power goes
    os.replace(path + ".part", path)


def load(path):
    """Read the checkpoint to continue from.

    The run goes on in the same folder, so there must not be a later one there: it would be
    written over.
    """
    with open(path, "rb") as f:
        stopped = pickle.load(f)
    if "iteration" not in stopped:
        raise SystemExit(f"{path} is a finished network, not a training run that can go on.")
    names = os.listdir(os.path.dirname(path) or ".")
    last = max((int(name[:-5]) for name in names if re.fullmatch(r"\d+\.ckpt", name)), default=0)
    if last > stopped["iteration"]:
        raise SystemExit(f"This run got further than that, to {last:06d}.ckpt. Continue from "
                         f"there, or copy {os.path.basename(path)} to a folder of its own first.")
    return stopped


def settings(stopped, typed):
    """The settings the run was started with, except for the ones typed now."""
    old = vars(stopped["config"])
    for name in FIXED:
        if name in typed and typed[name] != old[name]:
            raise SystemExit(f"This run has {name}={old[name]}, and that cannot change halfway.")
    new = {**old, **typed}
    if stopped["iteration"] >= new["max_num_iters"]:
        raise SystemExit(f"This run has done all {new['max_num_iters']} iterations. "
                         "To train it further, add a higher max_num_iters.")
    return new


def open_log(path, columns, iteration):
    """Open timing.csv for writing, with the rows up to `iteration` still in it.

    A stopped run may have logged iterations after its last checkpoint. Those are about to be
    done again, so their old rows go.
    """
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.reader(f):
                # isdigit leaves out the header, and a line that a power cut has damaged.
                if row and row[0].isdigit() and int(row[0]) <= iteration:
                    rows.append(row)
    with open(path + ".part", "w", newline="") as f:
        csv.writer(f).writerows([columns, *rows])
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".part", path)
    # buffering=1 writes every row as soon as it is complete, so a run cut short keeps its log.
    return csv.DictWriter(open(path, "a", newline="", buffering=1), columns)
