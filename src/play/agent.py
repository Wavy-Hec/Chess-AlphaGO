"""Load a trained AlphaZero checkpoint and pick the agent's move.

Mirrors the exact Haiku forward setup used in ``src/train.py`` (lines 71-82) so a
checkpoint produced by training is loadable here unchanged.

Two move-selection strategies:
  - ``select_move_greedy``: one forward pass, argmax over legal logits. Fast, weak.
  - ``select_move``       : single-game MCTS (mctx Gumbel MuZero). Much stronger;
                            the main strength lever for a single-GPU-trained net.
                            (Added in Phase 2 of the build.)

CHECKPOINT FORMAT
-----------------
``train_chess.py`` saves a dict with at least:
    model      : (params, net_state)         # Haiku transform_with_state output
    env_id     : "chess"
    net_config : {num_channels, num_layers, resnet_v2}   # plain ints/bools

We read ``net_config``/``env_id`` as plain values so we never need to unpickle the
training ``Config`` class (which lives in ``__main__`` when train.py runs as a
script and would otherwise be unloadable here). For robustness we still fall back
to the pickled ``config`` object's attributes if ``net_config`` is absent.
"""

from __future__ import annotations

import os
import pickle
import sys

import jax
import jax.numpy as jnp
import haiku as hk
import mctx
import numpy as np

import pgx

# Make ``src`` importable so ``from network import AZNet`` works regardless of cwd.
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from network import AZNet  # noqa: E402


def _make_placeholder(name: str):
    """A permissive stand-in for an unimportable pickled class (e.g. the trainer's
    pydantic Config, which lives in __main__ when train_chess.py runs as a script).
    It swallows whatever pickle state it is given so unpickling doesn't crash; we
    never read from it (network hyperparameters come from the plain 'net_config')."""

    class _Placeholder:
        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)
            elif isinstance(state, tuple) and state and isinstance(state[0], dict):
                self.__dict__.update(state[0])

    _Placeholder.__name__ = name
    return _Placeholder


class _ForgivingUnpickler(pickle.Unpickler):
    """Unpickler that substitutes a placeholder for classes it cannot import."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError, ImportError):
            return _make_placeholder(name)


def _load_checkpoint_dict(ckpt_path: str) -> dict:
    with open(ckpt_path, "rb") as f:
        return _ForgivingUnpickler(f).load()


def _net_config_from_checkpoint(ckpt: dict) -> dict:
    """Extract network hyperparameters without depending on the Config class."""
    if "net_config" in ckpt:
        nc = ckpt["net_config"]
        return {
            "num_channels": int(nc["num_channels"]),
            "num_layers": int(nc["num_layers"]),
            "resnet_v2": bool(nc["resnet_v2"]),
        }
    # Fallback: a pickled config object with plain attributes.
    cfg = ckpt.get("config")
    try:
        return {
            "num_channels": int(cfg.num_channels),
            "num_layers": int(cfg.num_layers),
            "resnet_v2": bool(cfg.resnet_v2),
        }
    except Exception:
        # Last resort: AZNet defaults (matches train.py / train_chess.py defaults).
        return {"num_channels": 128, "num_layers": 6, "resnet_v2": True}


class Agent:
    """Wraps a network (trained or freshly initialised) for single-game inference."""

    def __init__(
        self,
        env_id: str,
        params,
        net_state,
        num_channels: int,
        num_layers: int,
        resnet_v2: bool,
        num_simulations: int = 128,
    ):
        self.env_id = env_id
        self.env = pgx.make(env_id)
        self.params = params
        self.net_state = net_state
        self.num_channels = num_channels
        self.num_layers = num_layers
        self.resnet_v2 = resnet_v2
        self.num_simulations = num_simulations
        self._rng_counter = 0
        self._mcts_fns: dict[int, callable] = {}  # num_simulations -> jitted fn

        def forward_fn(x, is_eval=False):
            net = AZNet(
                num_actions=self.env.num_actions,
                num_channels=self.num_channels,
                num_blocks=self.num_layers,
                resnet_v2=self.resnet_v2,
            )
            return net(x, is_training=not is_eval, test_local_stats=False)

        self.forward = hk.without_apply_rng(hk.transform_with_state(forward_fn))

        # jit the forward pass ONCE and reuse. Eagerly re-applying the (large)
        # ResNet per move re-runs XLA codegen each time and can exhaust the CPU
        # LLVM JIT's executable memory; a single cached executable avoids that.
        @jax.jit
        def _apply(obs):
            (logits, value), _ = self.forward.apply(
                self.params, self.net_state, obs, is_eval=True
            )
            return logits, value

        self._apply_jit = _apply

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def from_checkpoint(cls, ckpt_path: str, num_simulations: int = 128) -> "Agent":
        ckpt = _load_checkpoint_dict(ckpt_path)
        params, net_state = ckpt["model"]
        env_id = ckpt.get("env_id", "chess")
        nc = _net_config_from_checkpoint(ckpt)
        return cls(
            env_id=env_id,
            params=params,
            net_state=net_state,
            num_simulations=num_simulations,
            **nc,
        )

    @classmethod
    def fresh(
        cls,
        env_id: str = "chess",
        num_channels: int = 128,
        num_layers: int = 6,
        resnet_v2: bool = True,
        seed: int = 0,
        num_simulations: int = 128,
    ) -> "Agent":
        """An UNTRAINED agent with random weights.

        Useful for exercising the full play/serve pipeline on CPU before a real
        checkpoint exists. It plays legal but essentially random/weak moves.
        """
        env = pgx.make(env_id)

        def forward_fn(x, is_eval=False):
            net = AZNet(
                num_actions=env.num_actions,
                num_channels=num_channels,
                num_blocks=num_layers,
                resnet_v2=resnet_v2,
            )
            return net(x, is_training=not is_eval, test_local_stats=False)

        forward = hk.without_apply_rng(hk.transform_with_state(forward_fn))
        dummy = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(seed), 2))
        params, net_state = forward.init(jax.random.PRNGKey(seed), dummy.observation)
        return cls(
            env_id=env_id,
            params=params,
            net_state=net_state,
            num_channels=num_channels,
            num_layers=num_layers,
            resnet_v2=resnet_v2,
            num_simulations=num_simulations,
        )

    # ------------------------------------------------------------------ #
    # Inference: greedy (no search)
    # ------------------------------------------------------------------ #
    def policy_value(self, state):
        """Return (logits, value) for a single state (legal-masked logits)."""
        logits, value = self._apply_jit(state.observation[None, ...])
        logits = logits[0]
        logits = logits - jnp.max(logits)
        logits = jnp.where(
            state.legal_action_mask, logits, jnp.finfo(logits.dtype).min
        )
        return logits, float(value[0])

    def select_move_greedy(self, state) -> int:
        logits, _ = self.policy_value(state)
        return int(jnp.argmax(logits))

    # ------------------------------------------------------------------ #
    # Inference: MCTS (mctx Gumbel MuZero) -- the real strength lever
    # ------------------------------------------------------------------ #
    def _make_mcts_fn(self, num_simulations: int, gumbel_scale: float):
        """Build a jitted single-game MCTS move-selector.

        ``num_simulations`` is captured as a Python constant so it is static to
        the jit (mctx requires it). ``recurrent_fn`` mirrors train.py:86-111; it
        operates on a *batched* state, so we feed a batch of 1 (tree_map x[None]).
        ``gumbel_scale=0`` removes exploration noise for stronger, decisive play.
        """
        model = (self.params, self.net_state)
        forward = self.forward
        params, net_state = self.params, self.net_state
        env = self.env

        def recurrent_fn(model, rng_key, action, state):
            del rng_key
            mp, ms = model
            current_player = state.current_player
            state = jax.vmap(env.step)(state, action)
            (logits, value), _ = forward.apply(mp, ms, state.observation, is_eval=True)
            logits = logits - jnp.max(logits, axis=-1, keepdims=True)
            logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
            reward = state.rewards[jnp.arange(state.rewards.shape[0]), current_player]
            value = jnp.where(state.terminated, 0.0, value)
            discount = -1.0 * jnp.ones_like(value)
            discount = jnp.where(state.terminated, 0.0, discount)
            return (
                mctx.RecurrentFnOutput(
                    reward=reward, discount=discount, prior_logits=logits, value=value
                ),
                state,
            )

        @jax.jit
        def run(rng_key, state_b):
            (logits, value), _ = forward.apply(params, net_state, state_b.observation, is_eval=True)
            root = mctx.RootFnOutput(prior_logits=logits, value=value, embedding=state_b)
            out = mctx.gumbel_muzero_policy(
                params=model,
                rng_key=rng_key,
                root=root,
                recurrent_fn=recurrent_fn,
                num_simulations=num_simulations,
                invalid_actions=~state_b.legal_action_mask,
                qtransform=mctx.qtransform_completed_by_mix_value,
                gumbel_scale=gumbel_scale,
            )
            return out.action[0]

        return run

    def select_move(
        self,
        state,
        num_simulations: int | None = None,
        gumbel_scale: float = 0.0,
    ) -> int:
        """Pick the agent's move. num_simulations<=0 falls back to greedy."""
        n = self.num_simulations if num_simulations is None else num_simulations
        if n is None or n <= 0:
            return self.select_move_greedy(state)
        if n not in self._mcts_fns:
            self._mcts_fns[n] = self._make_mcts_fn(n, gumbel_scale)
        state_b = jax.tree_util.tree_map(lambda x: x[None, ...], state)
        self._rng_counter += 1
        action = self._mcts_fns[n](jax.random.PRNGKey(self._rng_counter), state_b)
        return int(action)

    def warm_up(self, num_simulations: int | None = None):
        """Trigger jit compilation up front so the first real move isn't laggy."""
        state = self.env.init(jax.random.PRNGKey(0))
        self.select_move(state, num_simulations=num_simulations)
