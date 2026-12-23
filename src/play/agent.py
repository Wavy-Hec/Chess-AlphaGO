"""The opponent: a network with an opinion, and a search that checks it.

Shown a position, the network answers two questions. Which moves look good? That is its
first instinct. And how will this end, from -1 (I lose) to +1 (I win)?

The search then plays promising moves in its head, asks the network about each position
it reaches, and comes back with a better answer. It is the same search train.py uses, and
that better answer is what train.py trains the network towards.
"""

from __future__ import annotations

import os
import pickle

import haiku as hk
import jax
import jax.numpy as jnp
import mctx

from network import AZNet
from play.board import Board

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(SRC, "baselines", "gardner_chess_v0.ckpt")


class _Unpickler(pickle.Unpickler):
    """Reads checkpoints whose settings object was a class inside the training script.

    That class only exists while train.py is running, so an empty stand-in takes its
    place and just holds on to the values.
    """

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (AttributeError, ImportError):
            return type(name, (), {"__setstate__": lambda self, state: self.__dict__.update(state)})


def _read_checkpoint(path: str) -> dict:
    """Bring the three kinds of checkpoint in this repo to one shape."""
    with open(path, "rb") as f:
        saved = _Unpickler(f).load()

    if "params" in saved:  # the baseline network published with pgx
        return {
            "env_id": "gardner_chess",
            "weights": (saved["params"], saved["state"]),
            "settings": saved["args"],
            "name": "the baseline network that comes with pgx",
        }

    if "net_config" in saved:  # train_chess.py
        settings = saved["net_config"]
    else:  # train.py pickles a pydantic object, which keeps its values one level down
        settings = vars(saved["config"])["__dict__"]
    return {
        "env_id": saved["env_id"],
        "weights": saved["model"],
        "settings": settings,
        "name": f"your network at iteration {saved['iteration']}",
    }


def _build_network(num_actions: int, settings: dict):
    def forward(observation, is_training=False):
        net = AZNet(
            num_actions=num_actions,
            num_channels=settings["num_channels"],
            num_blocks=settings["num_layers"],
            resnet_v2=settings["resnet_v2"],
        )
        return net(observation, is_training=is_training, test_local_stats=False)

    return hk.without_apply_rng(hk.transform_with_state(forward))


class Agent:
    def __init__(self, env_id: str, weights, settings: dict, name: str):
        self.name = name
        self.board = Board(env_id)
        self.env = self.board.env
        self.weights = weights
        self.net = _build_network(self.env.num_actions, settings)
        self._searches = {}  # one compiled search per number of simulations

    @classmethod
    def load(cls, path: str = BASELINE) -> "Agent":
        """A trained network. Leave out the path for the 5x5 one that ships with pgx."""
        return cls(**_read_checkpoint(path))

    @classmethod
    def untrained(cls, env_id: str) -> "Agent":
        """A network with random weights. It knows the rules and nothing else."""
        board = Board(env_id)
        settings = {"num_channels": 128, "num_layers": 6, "resnet_v2": True}
        net = _build_network(board.env.num_actions, settings)
        # Training mode, because that is when batch norm sets up its running averages.
        weights = net.init(jax.random.PRNGKey(0), board.start().observation[None], is_training=True)
        return cls(env_id, weights, settings, "an untrained network that only knows the rules")

    def _ask(self, weights, state):
        """The network's instinct and expected result for a batch of positions."""
        (logits, value), _ = self.net.apply(*weights, state.observation)
        logits = logits - logits.max(axis=-1, keepdims=True)
        # Illegal moves get the lowest score there is, so they are never picked.
        logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
        return logits, value

    def _imagine(self, weights, rng_key, action, state):
        """One step of the search: play a move in its head and judge what comes of it."""
        mover = state.current_player
        state = jax.vmap(self.env.step)(state, action)
        logits, value = self._ask(weights, state)
        over = state.terminated
        return mctx.RecurrentFnOutput(
            reward=state.rewards[jnp.arange(len(mover)), mover],
            # The value is the next player's view, and what is good for them is bad for
            # the mover, hence -1. Nothing follows a finished game, hence 0.
            discount=jnp.where(over, 0.0, -1.0),
            prior_logits=logits,
            value=jnp.where(over, 0.0, value),
        ), state

    def _search(self, weights, state, simulations: int):
        logits, value = self._ask(weights, state)
        instinct = jax.nn.softmax(logits)
        if simulations == 0:
            return {"action": logits.argmax(axis=-1), "instinct": instinct, "settled": instinct,
                    "visits": jnp.zeros_like(instinct), "expects": jnp.zeros_like(instinct), "value": value}
        out = mctx.gumbel_muzero_policy(
            params=weights,
            rng_key=jax.random.PRNGKey(0),
            root=mctx.RootFnOutput(prior_logits=logits, value=value, embedding=state),
            recurrent_fn=self._imagine,
            num_simulations=simulations,
            invalid_actions=~state.legal_action_mask,
            qtransform=mctx.qtransform_completed_by_mix_value,
            gumbel_scale=0.0,  # training adds noise here to explore. A real game should not.
        )
        tree = out.search_tree.summary()
        return {"action": out.action, "instinct": instinct, "settled": out.action_weights,
                "visits": tree.visit_counts, "expects": tree.qvalues, "value": value}

    def think(self, state, simulations: int = 128) -> dict:
        """Choose a move, and say what was considered on the way.

        `simulations` is how many positions it may look at first. With 0 it plays on
        instinct. Every number is from the network's own point of view.
        """
        if simulations not in self._searches:
            self._searches[simulations] = jax.jit(lambda w, s: self._search(w, s, simulations))
        batch = jax.tree_util.tree_map(lambda x: x[None], state)  # the network expects a batch
        out = jax.device_get(self._searches[simulations](self.weights, batch))
        out = {key: value[0] for key, value in out.items()}
        chosen = int(out["action"])

        options = [
            {
                "move": move,
                "notation": self.board.notation(state, move, self.board.step(state, action)),
                "instinct": float(out["instinct"][action]),
                "settled": float(out["settled"][action]),
                # Without a visit the search has no opinion on where a move leads.
                "expects": float(out["expects"][action]) if out["visits"][action] else None,
                "played": action == chosen,
            }
            for move, action in self.board.moves(state).items()
        ]
        options.sort(key=lambda option: option["settled"], reverse=True)
        played = next(option for option in options if option["played"])
        return {
            "move": played["move"],
            "simulations": simulations,
            # What it expects from the move it chose. On instinct alone nothing has been
            # tried out, so all it has is the network's feeling about the position.
            "expects": played["expects"] if simulations else float(out["value"]),
            "options": options,
        }
