# Full 8x8 chess AlphaZero trainer.
#
# Adapted from src/train.py (the pgx Gardner-chess trainer) with the changes
# needed for full chess:
#   * env_id defaults to "chess" (4672 actions, 8x8x119 observations)
#   * the pgx baseline model is REMOVED -- pgx ships no "chess_v0" baseline, so
#     train.py's `make_baseline_model(env_id+"_v0")` would crash. Evaluation is
#     done against a RANDOM-legal-move opponent instead (cheap, always available).
#   * single-GPU-friendly defaults (smaller batches; full chess is memory heavy)
#   * wandb is optional (off by default) to avoid a login requirement
#
# COMPUTE REALITY: full-chess AlphaZero is extremely expensive. On a single GPU
# this produces a network that plays legal but weak chess. Lean on inference-time
# MCTS (Agent.think in src/play/agent.py, with many simulations) for playing strength.
#
# Usage (inside the pgx conda env, from src/):
#   python train_chess.py                       # defaults
#   python train_chess.py max_num_iters=500     # shorter. The default is 2000
#   python train_chess.py resume=checkpoints/<run>/000120.ckpt   # continue a stopped run
#   # tiny smoke run (CPU):
#   python train_chess.py selfplay_batch_size=8 num_simulations=2 \
#       max_num_steps=8 training_batch_size=8 max_num_iters=1 eval_interval=1

import csv
import datetime
import os
import time
from functools import partial
from typing import NamedTuple

import haiku as hk
import jax
import jax.numpy as jnp
import mctx
import optax
import pgx
from omegaconf import OmegaConf
from pgx.experimental import auto_reset
from pydantic import BaseModel

import checkpoint
from network import AZNet

devices = jax.local_devices()
num_devices = len(devices)


class Config(BaseModel):
    env_id: pgx.EnvId = "chess"
    seed: int = 0
    max_num_iters: int = 2000
    # network params (single-GPU-friendly; AlphaZero proper used 256ch / 19-40 blocks)
    num_channels: int = 128
    num_layers: int = 6
    resnet_v2: bool = True
    # selfplay params (full chess obs/policy are large -> smaller batch than Gardner)
    selfplay_batch_size: int = 256
    num_simulations: int = 32
    max_num_steps: int = 256
    # training params
    training_batch_size: int = 1024
    learning_rate: float = 0.001
    # eval params
    eval_interval: int = 10
    # logging
    use_wandb: bool = False
    # continue a stopped run from this checkpoint
    resume: str = ""

    class Config:
        extra = "forbid"


conf_dict = OmegaConf.from_cli()
stopped = None  # the run to continue, if there is one
if "resume" in conf_dict:
    stopped = checkpoint.load(conf_dict.resume)
    conf_dict = checkpoint.settings(stopped, conf_dict)
config: Config = Config(**conf_dict)
print(config)

env = pgx.make(config.env_id)
# NOTE: no pgx baseline model for full chess; we evaluate vs a random opponent.


def forward_fn(x, is_eval=False):
    net = AZNet(
        num_actions=env.num_actions,
        num_channels=config.num_channels,
        num_blocks=config.num_layers,
        resnet_v2=config.resnet_v2,
    )
    policy_out, value_out = net(x, is_training=not is_eval, test_local_stats=False)
    return policy_out, value_out


forward = hk.without_apply_rng(hk.transform_with_state(forward_fn))
optimizer = optax.adam(learning_rate=config.learning_rate)


def recurrent_fn(model, rng_key: jnp.ndarray, action: jnp.ndarray, state: pgx.State):
    # model: params
    # state: embedding
    del rng_key
    model_params, model_state = model

    current_player = state.current_player
    state = jax.vmap(env.step)(state, action)

    (logits, value), _ = forward.apply(model_params, model_state, state.observation, is_eval=True)
    # mask invalid actions
    logits = logits - jnp.max(logits, axis=-1, keepdims=True)
    logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)

    reward = state.rewards[jnp.arange(state.rewards.shape[0]), current_player]
    value = jnp.where(state.terminated, 0.0, value)
    discount = -1.0 * jnp.ones_like(value)
    discount = jnp.where(state.terminated, 0.0, discount)

    recurrent_fn_output = mctx.RecurrentFnOutput(
        reward=reward,
        discount=discount,
        prior_logits=logits,
        value=value,
    )
    return recurrent_fn_output, state


class SelfplayOutput(NamedTuple):
    obs: jnp.ndarray
    reward: jnp.ndarray
    terminated: jnp.ndarray
    action_weights: jnp.ndarray
    discount: jnp.ndarray


@jax.pmap
def selfplay(model, rng_key: jnp.ndarray) -> SelfplayOutput:
    model_params, model_state = model
    batch_size = config.selfplay_batch_size // num_devices

    def step_fn(state, key) -> SelfplayOutput:
        key1, key2 = jax.random.split(key)
        observation = state.observation

        (logits, value), _ = forward.apply(
            model_params, model_state, state.observation, is_eval=True
        )
        root = mctx.RootFnOutput(prior_logits=logits, value=value, embedding=state)

        policy_output = mctx.gumbel_muzero_policy(
            params=model,
            rng_key=key1,
            root=root,
            recurrent_fn=recurrent_fn,
            num_simulations=config.num_simulations,
            invalid_actions=~state.legal_action_mask,
            qtransform=mctx.qtransform_completed_by_mix_value,
            gumbel_scale=1.0,
        )
        actor = state.current_player
        keys = jax.random.split(key2, batch_size)
        state = jax.vmap(auto_reset(env.step, env.init))(state, policy_output.action, keys)
        discount = -1.0 * jnp.ones_like(value)
        discount = jnp.where(state.terminated, 0.0, discount)
        return state, SelfplayOutput(
            obs=observation,
            action_weights=policy_output.action_weights,
            reward=state.rewards[jnp.arange(state.rewards.shape[0]), actor],
            terminated=state.terminated,
            discount=discount,
        )

    # Run selfplay for max_num_steps by batch
    rng_key, sub_key = jax.random.split(rng_key)
    keys = jax.random.split(sub_key, batch_size)
    state = jax.vmap(env.init)(keys)
    key_seq = jax.random.split(rng_key, config.max_num_steps)
    _, data = jax.lax.scan(step_fn, state, key_seq)

    return data


class Sample(NamedTuple):
    obs: jnp.ndarray
    policy_tgt: jnp.ndarray
    value_tgt: jnp.ndarray
    mask: jnp.ndarray


@jax.pmap
def compute_loss_input(data: SelfplayOutput) -> Sample:
    batch_size = config.selfplay_batch_size // num_devices
    # If episode is truncated, there is no value target
    # So when we compute value loss, we need to mask it
    value_mask = jnp.cumsum(data.terminated[::-1, :], axis=0)[::-1, :] >= 1

    # Compute value target
    def body_fn(carry, i):
        ix = config.max_num_steps - i - 1
        v = data.reward[ix] + data.discount[ix] * carry
        return v, v

    _, value_tgt = jax.lax.scan(
        body_fn,
        jnp.zeros(batch_size),
        jnp.arange(config.max_num_steps),
    )
    value_tgt = value_tgt[::-1, :]

    return Sample(
        obs=data.obs,
        policy_tgt=data.action_weights,
        value_tgt=value_tgt,
        mask=value_mask,
    )


def loss_fn(model_params, model_state, samples: Sample):
    (logits, value), model_state = forward.apply(
        model_params, model_state, samples.obs, is_eval=False
    )

    policy_loss = optax.softmax_cross_entropy(logits, samples.policy_tgt)
    policy_loss = jnp.mean(policy_loss)

    value_loss = optax.l2_loss(value, samples.value_tgt)
    value_loss = jnp.mean(value_loss * samples.mask)  # mask if the episode is truncated

    return policy_loss + value_loss, (model_state, policy_loss, value_loss)


@partial(jax.pmap, axis_name="i")
def train(model, opt_state, data: Sample):
    model_params, model_state = model
    grads, (model_state, policy_loss, value_loss) = jax.grad(loss_fn, has_aux=True)(
        model_params, model_state, data
    )
    grads = jax.lax.pmean(grads, axis_name="i")
    updates, opt_state = optimizer.update(grads, opt_state)
    model_params = optax.apply_updates(model_params, updates)
    model = (model_params, model_state)
    return model, opt_state, policy_loss, value_loss


@jax.pmap
def evaluate_vs_random(rng_key, my_model):
    """Play the current model (greedy) vs a uniform-random legal-move opponent.

    Replaces train.py's evaluate(), which needed a pgx baseline that does not
    exist for full chess. Returns per-game reward in {-1, 0, 1} from my view.
    """
    my_player = 0
    my_model_params, my_model_state = my_model

    key, subkey = jax.random.split(rng_key)
    batch_size = config.selfplay_batch_size // num_devices
    keys = jax.random.split(subkey, batch_size)
    state = jax.vmap(env.init)(keys)

    def body_fn(val):
        key, state, R = val
        (my_logits, _), _ = forward.apply(
            my_model_params, my_model_state, state.observation, is_eval=True
        )
        my_logits = jnp.where(state.legal_action_mask, my_logits, jnp.finfo(my_logits.dtype).min)
        my_action = jnp.argmax(my_logits, axis=-1)

        # Uniform random over legal moves via gumbel-argmax (safe when no legal
        # moves remain on terminated boards: argmax of all -inf -> 0).
        key, subkey = jax.random.split(key)
        gumbel = jax.random.gumbel(subkey, my_logits.shape)
        opp_scores = jnp.where(state.legal_action_mask, gumbel, -jnp.inf)
        opp_action = jnp.argmax(opp_scores, axis=-1)

        is_my_turn = state.current_player == my_player
        action = jnp.where(is_my_turn, my_action, opp_action)
        state = jax.vmap(env.step)(state, action)
        R = R + state.rewards[jnp.arange(batch_size), my_player]
        return (key, state, R)

    _, _, R = jax.lax.while_loop(
        lambda x: ~(x[1].terminated.all()), body_fn, (key, state, jnp.zeros(batch_size))
    )
    return R


def render_one_game_svg(model_0, out_path: str):
    """Play a single game with the trained model (no MCTS) and save final board as SVG."""
    model_params, model_state = model_0

    key = jax.random.PRNGKey(config.seed + 123)
    state = env.init(key)

    # Compile both once. Uncompiled, every move keeps some memory, and a long game crashes.
    judge = jax.jit(partial(forward.apply, is_eval=True))
    step = jax.jit(env.step)

    while not bool(state.terminated):
        (logits, value), _ = judge(model_params, model_state, state.observation[None, ...])
        logits = logits[0]
        logits = logits - jnp.max(logits)
        logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
        action = int(jnp.argmax(logits))
        state = step(state, action)

    dirpath = os.path.dirname(out_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    state.save_svg(out_path, color_theme="dark", scale=2.0)
    print(f"[render] Saved final board to {out_path}")


def save_checkpoint(ckpt_dir, model, opt_state, rng_key, iteration, frames, hours):
    """Save a checkpoint that src/play/agent.py can load."""
    model_0, opt_state_0 = jax.tree_util.tree_map(lambda x: x[0], (model, opt_state))
    checkpoint.save(
        os.path.join(ckpt_dir, f"{iteration:06d}.ckpt"),
        {
            "config": config,
            "env_id": env.id,
            "env_version": env.version,
            "rng_key": rng_key,
            "model": jax.device_get(model_0),
            "opt_state": jax.device_get(opt_state_0),
            "iteration": iteration,
            "frames": frames,
            "hours": hours,
            "pgx.__version__": pgx.__version__,
        },
    )


if __name__ == "__main__":
    if config.use_wandb:
        import wandb

        wandb.init(project="pgx-az-chess", config=config.model_dump())

    # Initialize model and opt_state
    dummy_state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2))
    dummy_input = dummy_state.observation
    if stopped:  # carry on where that run was, in the same folder
        ckpt_dir = os.path.dirname(config.resume)
        model, opt_state, rng_key = stopped["model"], stopped["opt_state"], stopped["rng_key"]
        iteration, frames, hours = stopped["iteration"], stopped["frames"], stopped["hours"]
    else:
        now = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        ckpt_dir = os.path.join("checkpoints", f"{config.env_id}_{now}")
        os.makedirs(ckpt_dir, exist_ok=True)
        model = forward.init(jax.random.PRNGKey(0), dummy_input)  # (params, state)
        opt_state = optimizer.init(params=model[0])
        rng_key = jax.random.PRNGKey(config.seed)
        iteration, frames, hours = 0, 0, 0.0

    # pmap wants one copy per device, stacked along a new first axis.
    model, opt_state = jax.tree_util.tree_map(lambda x: jnp.stack([x] * num_devices), (model, opt_state))

    timing_file = checkpoint.open_log(
        os.path.join(ckpt_dir, "timing.csv"),
        ["iteration", "hours", "frames", "iter_frames", "iter_seconds",
         "frames_per_sec", "policy_loss", "value_loss", "eval_vs_random_winrate"],
        iteration,
    )
    timing_writer = csv.writer(timing_file)
    eval_winrate = float("nan")

    while True:
        if iteration % config.eval_interval == 0:
            # Saved before anything else happens in this iteration, so a continued run starts here.
            # The one it continues from stays as it is, in case a setting typed now does not work.
            if not stopped or iteration > stopped["iteration"]:
                save_checkpoint(ckpt_dir, model, opt_state, rng_key, iteration, frames, hours)
            rng_key, subkey = jax.random.split(rng_key)
            keys = jax.random.split(subkey, num_devices)
            R = evaluate_vs_random(keys, model)
            eval_winrate = ((R == 1).sum() / R.size).item()
            log = {
                "iteration": iteration,
                "eval/vs_random/avg_R": R.mean().item(),
                "eval/vs_random/win_rate": eval_winrate,
                "eval/vs_random/draw_rate": ((R == 0).sum() / R.size).item(),
                "eval/vs_random/lose_rate": ((R == -1).sum() / R.size).item(),
            }
            print(log)
            if config.use_wandb:
                wandb.log(log)

        if iteration >= config.max_num_iters:
            break

        iteration += 1
        st = time.time()

        # Selfplay
        rng_key, subkey = jax.random.split(rng_key)
        keys = jax.random.split(subkey, num_devices)
        data: SelfplayOutput = selfplay(model, keys)
        samples: Sample = compute_loss_input(data)

        # Shuffle samples and make minibatches
        samples = jax.device_get(samples)
        iter_frames = samples.obs.shape[0] * samples.obs.shape[1] * samples.obs.shape[2]
        frames += iter_frames
        samples = jax.tree_util.tree_map(lambda x: x.reshape((-1, *x.shape[3:])), samples)
        rng_key, subkey = jax.random.split(rng_key)
        ixs = jax.random.permutation(subkey, jnp.arange(samples.obs.shape[0]))
        samples = jax.tree_util.tree_map(lambda x: x[ixs], samples)
        num_updates = samples.obs.shape[0] // config.training_batch_size
        minibatches = jax.tree_util.tree_map(
            lambda x: x.reshape((num_updates, num_devices, -1) + x.shape[1:]), samples
        )

        # Training
        policy_losses, value_losses = [], []
        for i in range(num_updates):
            minibatch: Sample = jax.tree_util.tree_map(lambda x: x[i], minibatches)
            model, opt_state, policy_loss, value_loss = train(model, opt_state, minibatch)
            policy_losses.append(policy_loss.mean().item())
            value_losses.append(value_loss.mean().item())
        policy_loss = sum(policy_losses) / len(policy_losses)
        value_loss = sum(value_losses) / len(value_losses)

        iter_seconds = time.time() - st
        hours += iter_seconds / 3600.0
        frames_per_sec = iter_frames / max(iter_seconds, 1e-8)

        print({
            "iteration": iteration,
            "train/policy_loss": policy_loss,
            "train/value_loss": value_loss,
            "frames_per_sec": frames_per_sec,
            "hours": hours,
        })
        if config.use_wandb:
            wandb.log({
                "iteration": iteration,
                "train/policy_loss": policy_loss,
                "train/value_loss": value_loss,
                "hours": hours,
                "frames": frames,
            })

        timing_writer.writerow(
            [iteration, hours, frames, iter_frames, iter_seconds,
             frames_per_sec, policy_loss, value_loss, eval_winrate]
        )
        timing_file.flush()

    timing_file.close()

    # Render one final game as SVG.
    model_0, _ = jax.tree_util.tree_map(lambda x: x[0], (model, opt_state))
    svg_path = os.path.join(ckpt_dir, f"{config.env_id}_final.svg")
    render_one_game_svg(model_0, svg_path)
    print(f"[done] checkpoints in {ckpt_dir}")
