# Copyright 2023 The Pgx Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This is the AlphaZero example of pgx (examples/alphazero/train.py), changed for this project. It
# also trains full chess, continues stopped runs, writes timing.csv, leaves illegal moves out of
# the evaluation, and draws the end of one game.

"""Trains a network to play chess the way AlphaZero does: by playing against itself.

    python train.py                                        # 5x5 chess
    python train.py env_id=chess                           # full 8x8 chess
    python train.py num_simulations=64 max_num_iters=800   # any setting in Config
    python train.py resume=checkpoints/<run>/000120.ckpt   # continue a stopped run

Every iteration has three steps:

    selfplay    play many games at once, with a search before every move
    who_won     give every position the result of its game
    train       teach the network to predict what the search chose, and who won

Every few iterations the network is saved, and evaluate() measures it.
"""

import os
import time
from functools import partial
from typing import Literal, NamedTuple

import haiku as hk
import jax
import jax.numpy as jnp
import mctx
import numpy as np
import optax
import pgx
import wandb
from omegaconf import OmegaConf
from pgx.experimental import auto_reset
from pydantic import BaseModel

import checkpoint
from network import AZNet


class Config(BaseModel, extra="forbid"):  # so that a misspelled setting is an error
    """Every setting, with its default for 5x5.

    Checkpoints contain one of these, and only open while the class has this name.
    """

    env_id: Literal["gardner_chess", "chess"] = "gardner_chess"  # 5x5 or 8x8
    seed: int = 0  # for the games. The network always starts from the same weights.
    max_num_iters: int = 400
    # the network
    num_channels: int = 128
    num_layers: int = 6  # residual blocks
    resnet_v2: bool = True  # batch norm before each convolution instead of after it
    # self-play
    selfplay_batch_size: int = 1024  # games at the same time
    max_num_steps: int = 256  # moves in each of them, every iteration
    num_simulations: int = 32  # how many times the search looks ahead before a move
    # learning
    training_batch_size: int = 4096  # has to divide selfplay_batch_size * max_num_steps
    learning_rate: float = 0.001
    # saving and measuring
    eval_interval: int = 5  # iterations between checkpoints
    use_wandb: bool = False  # also log to Weights & Biases, which needs an account
    resume: str = ""  # the checkpoint to continue from


# One position of full chess takes three times the memory, so fewer games fit on the GPU at the
# same time. And there is more to learn.
CHESS_DEFAULTS = {
    "max_num_iters": 2000,
    "selfplay_batch_size": 256,
    "training_batch_size": 1024,
    "eval_interval": 10,
}

typed = OmegaConf.from_cli()
stopped = checkpoint.load(typed.resume) if "resume" in typed else None
if stopped:
    config = Config(**checkpoint.settings(stopped, typed))
elif typed.get("env_id") == "chess":
    config = Config(**{**CHESS_DEFAULTS, **typed})
else:
    config = Config(**typed)
print(config)

env = pgx.make(config.env_id)
num_devices = jax.local_device_count()
games_per_device = config.selfplay_batch_size // num_devices


def forward_fn(observation, is_training):
    net = AZNet(
        num_actions=env.num_actions,
        num_channels=config.num_channels,
        num_blocks=config.num_layers,
        resnet_v2=config.resnet_v2,
    )
    return net(observation, is_training=is_training, test_local_stats=False)


# forward.init makes a model and forward.apply runs it. A model is a pair: the weights, and the
# running averages of batch norm.
forward = hk.without_apply_rng(hk.transform_with_state(forward_fn))
optimizer = optax.adam(config.learning_rate)


def predict(model, state):
    """Ask the network: a score for every move, and the result it expects, from -1 to 1."""
    (logits, value), _ = forward.apply(*model, state.observation, is_training=False)
    return logits, value


def mask_illegal(logits, state):
    """Give illegal moves the lowest score there is, so that they are never chosen."""
    logits = logits - logits.max(axis=-1, keepdims=True)  # as mctx does at the root
    return jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)


def look_ahead(model, rng_key, action, state):
    """One step of the search: try a move, and ask the network about the position after it.

    mctx decides the arguments. rng_key is there for games with dice.
    """
    mover = state.current_player
    state = jax.vmap(env.step)(state, action)
    logits, value = predict(model, state)
    output = mctx.RecurrentFnOutput(
        reward=state.rewards[jnp.arange(games_per_device), mover],
        # The value is the next player's view, and what is good for them is bad for the mover,
        # hence -1. Nothing follows a finished game, hence 0.
        discount=jnp.where(state.terminated, 0.0, -1.0),
        prior_logits=mask_illegal(logits, state),
        value=jnp.where(state.terminated, 0.0, value),
    )
    return output, state


@jax.pmap
def selfplay(model, rng_key):
    """Play max_num_steps moves in every game. Where a game ends, a new one starts.

    Returns four things for every move: the position before it, how much the search liked each
    possible move, the reward of the player who moved, and whether the game ended.
    """

    def play_move(state, key):
        search_key, reset_key = jax.random.split(key)
        logits, value = predict(model, state)
        search = mctx.gumbel_muzero_policy(
            params=model,
            rng_key=search_key,
            root=mctx.RootFnOutput(prior_logits=logits, value=value, embedding=state),
            recurrent_fn=look_ahead,
            num_simulations=config.num_simulations,
            invalid_actions=~state.legal_action_mask,
            gumbel_scale=1.0,  # noise, so that it also tries moves it does not believe in
        )
        reset_keys = jax.random.split(reset_key, games_per_device)
        after = jax.vmap(auto_reset(env.step, env.init))(state, search.action, reset_keys)
        reward = after.rewards[jnp.arange(games_per_device), state.current_player]
        return after, (state.observation, search.action_weights, reward, after.terminated)

    rng_key, sub_key = jax.random.split(rng_key)
    state = jax.vmap(env.init)(jax.random.split(sub_key, games_per_device))
    # scan is a for loop that JAX can compile. It passes the state on and collects the rest.
    _, moves = jax.lax.scan(play_move, state, jax.random.split(rng_key, config.max_num_steps))
    return moves


def who_won(reward, terminated):
    """The result of its game for every position, seen by the player to move: 1, 0 or -1.

    The reward comes with the last move of a game, so go back from the last move to the first and
    pass the result on. The arrays are (device, move, game), so [:, i] is move i of every game.
    Self-play stops in the middle of the last games. Their positions are not `finished`.
    """
    result, finished = reward.copy(), terminated.copy()
    for i in reversed(range(config.max_num_steps - 1)):
        # The next move was the opponent's, and their win is this player's loss.
        result[:, i] = np.where(terminated[:, i], reward[:, i], -result[:, i + 1])
        finished[:, i] |= finished[:, i + 1]
    return result, finished


class Samples(NamedTuple):
    """Positions, and what the network should have said about them."""

    observation: np.ndarray
    policy_target: np.ndarray  # how much the search liked each move
    value_target: np.ndarray  # the result for the player to move
    finished: np.ndarray  # False where nobody knows the result


def loss_fn(params, averages, samples):
    """How far the network is from what the search chose, and from who really won."""
    (logits, value), averages = forward.apply(
        params, averages, samples.observation, is_training=True
    )
    policy_loss = optax.softmax_cross_entropy(logits, samples.policy_target).mean()
    value_loss = (optax.l2_loss(value, samples.value_target) * samples.finished).mean()
    return policy_loss + value_loss, (averages, policy_loss, value_loss)


@partial(jax.pmap, axis_name="device")
def train(model, opt_state, samples):
    """Change the network a little, so that it does better on these samples."""
    params, averages = model
    grads, (averages, policy_loss, value_loss) = jax.grad(loss_fn, has_aux=True)(
        params, averages, samples
    )
    grads = jax.lax.pmean(grads, axis_name="device")  # so that every copy changes the same way
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
    return (params, averages), opt_state, policy_loss, value_loss


# pgx publishes a trained network for 5x5. It has none for full chess, so there the opponent plays
# random legal moves.
baseline = pgx.make_baseline_model("gardner_chess_v0") if config.env_id == "gardner_chess" else None


@jax.pmap
def evaluate(model, rng_key):
    """Play against the opponent. Returns 1, 0 or -1 for every game.

    Nobody looks ahead here. Both sides pick a move at random, with a better chance for the moves
    they like better, because otherwise every game would be the same. So this shows whether the
    network makes progress, not how well it plays with a search.
    """
    rng_key, sub_key = jax.random.split(rng_key)
    state = jax.vmap(env.init)(jax.random.split(sub_key, games_per_device))

    def play_move(carry):
        key, state, result = carry
        key, sub_key = jax.random.split(key)
        my_logits, _ = predict(model, state)
        if baseline:
            their_logits, _ = baseline(state.observation)
        else:
            their_logits = jnp.zeros_like(my_logits)  # the same chance for every legal move
        # The network is player 0, who has White in some games and Black in others.
        my_turn = state.current_player[:, None] == 0
        logits = mask_illegal(jnp.where(my_turn, my_logits, their_logits), state)
        state = jax.vmap(env.step)(state, jax.random.categorical(sub_key, logits))
        return key, state, result + state.rewards[:, 0]  # only the last move has a reward

    def still_playing(carry):
        _, state, _ = carry
        return ~state.terminated.all()

    start = (rng_key, state, jnp.zeros(games_per_device))
    _, _, result = jax.lax.while_loop(still_playing, play_move, start)
    return result


def draw_last_position(model, path):
    """Play one game, always the move with the highest score, and draw how it ends."""

    def play_move(state):
        logits, _ = predict(model, state)
        return jax.vmap(env.step)(state, mask_illegal(logits, state).argmax(axis=-1))

    state = jax.vmap(env.init)(jax.random.PRNGKey(0)[None])  # the network expects a batch
    state = jax.lax.while_loop(lambda state: ~state.terminated.all(), play_move, state)
    state.save_svg(path, color_theme="dark", scale=2.0)


def first_copy(tree):
    """What the first device has, as ordinary arrays."""
    return jax.device_get(jax.tree.map(lambda x: x[0], tree))


def main():
    if stopped:  # go on where that run was, in the same folder
        folder = os.path.dirname(config.resume)
        model, opt_state, rng_key = stopped["model"], stopped["opt_state"], stopped["rng_key"]
        iteration, frames, hours = stopped["iteration"], stopped["frames"], stopped["hours"]
    else:
        folder = os.path.join("checkpoints", f"{config.env_id}_{time.strftime('%Y%m%d%H%M%S')}")
        os.makedirs(folder)
        example = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2)).observation
        model = forward.init(jax.random.PRNGKey(0), example, is_training=True)
        opt_state = optimizer.init(model[0])
        rng_key = jax.random.PRNGKey(config.seed)
        iteration, frames, hours = 0, 0, 0.0
    print(f"Saving this run in {folder}. JAX compiles first, so the start takes a while.")

    # Give every device a copy. pmap makes them, with the same axis name as train, so that they
    # are placed like the ones train returns. Otherwise JAX would compile everything twice.
    model, opt_state = jax.pmap(lambda _: (model, opt_state), axis_name="device")(
        jnp.arange(num_devices)
    )

    columns = ["iteration", "hours", "frames", "iter_frames", "iter_seconds", "frames_per_sec",
               "policy_loss", "value_loss", "win_rate", "draw_rate"]
    timing = checkpoint.open_log(os.path.join(folder, "timing.csv"), columns, iteration)
    wandb.init(
        project="pgx-az",
        config=config.model_dump(),
        mode=None if config.use_wandb else "disabled",
    )
    measured = {}  # what the last evaluation found

    while True:
        if iteration % config.eval_interval == 0:
            # Save, before anything else happens, so that a continued run starts right here. It
            # finds its own checkpoint in place, and leaves it alone in case a new setting fails.
            path = os.path.join(folder, f"{iteration:06d}.ckpt")
            if not os.path.exists(path):
                checkpoint.save(path, {
                    "config": config,
                    "env_id": env.id,
                    "env_version": env.version,
                    "pgx.__version__": pgx.__version__,
                    "model": first_copy(model),
                    "opt_state": first_copy(opt_state),
                    "rng_key": rng_key,
                    "iteration": iteration,
                    "frames": frames,
                    "hours": hours,
                })

            # Measure
            rng_key, sub_key = jax.random.split(rng_key)
            result = evaluate(model, jax.random.split(sub_key, num_devices))
            measured = {
                "win_rate": (result == 1).mean().item(),
                "draw_rate": (result == 0).mean().item(),
            }
            print(f"Against {'the pgx baseline' if baseline else 'random moves'}: "
                  f"{measured['win_rate']:.0%} won, {measured['draw_rate']:.0%} drawn")

        if iteration == config.max_num_iters:
            break
        iteration += 1
        started = time.time()

        # Play
        rng_key, sub_key = jax.random.split(rng_key)
        moves = jax.device_get(selfplay(model, jax.random.split(sub_key, num_devices)))
        observation, action_weights, reward, terminated = moves
        samples = Samples(observation, action_weights, *who_won(reward, terminated))
        # (device, move, game, ...) becomes one long row of positions
        samples = jax.tree.map(lambda x: x.reshape(-1, *x.shape[3:]), samples)
        iter_frames = len(samples.finished)

        # Learn, in random order, because positions from the same game are too much alike
        rng_key, sub_key = jax.random.split(rng_key)
        order = jax.device_get(jax.random.permutation(sub_key, iter_frames))
        num_updates = iter_frames // config.training_batch_size
        policy_losses, value_losses = [], []
        for chosen in order.reshape(num_updates, num_devices, -1):
            minibatch = jax.tree.map(lambda x: x[chosen], samples)
            model, opt_state, policy_loss, value_loss = train(model, opt_state, minibatch)
            policy_losses.append(policy_loss.mean().item())
            value_losses.append(value_loss.mean().item())

        iter_seconds = time.time() - started
        hours += iter_seconds / 3600
        frames += iter_frames
        row = {
            "iteration": iteration,
            "hours": hours,
            "frames": frames,
            "iter_frames": iter_frames,
            "iter_seconds": iter_seconds,
            "frames_per_sec": iter_frames / iter_seconds,
            "policy_loss": sum(policy_losses) / num_updates,
            "value_loss": sum(value_losses) / num_updates,
            **measured,
        }
        print(f"Iteration {iteration} of {config.max_num_iters}: "
              f"policy loss {row['policy_loss']:.3f}, value loss {row['value_loss']:.3f}, "
              f"{row['frames_per_sec']:,.0f} frames per second")
        timing.writerow(row)
        wandb.log(row)

    draw_last_position(first_copy(model), os.path.join(folder, f"{config.env_id}_final.svg"))


if __name__ == "__main__":
    main()
