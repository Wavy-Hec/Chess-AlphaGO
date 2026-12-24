"""The opponent: a network, and the search that uses it to choose a move.

The network gives two answers about a position: how good each move looks, which is its first
instinct, and how it expects the game to end, from -1 (it loses) to +1 (it wins). Papers about
AlphaZero call them the policy and the value.

The search tries promising moves, asks the network about every position it reaches, and comes
back with a better answer. train.py uses the same search. It trains the first answer toward
what the search settled on, and the second toward how the game really ended.
"""

import os
import pickle
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import mctx

from network import AZNet
from play.board import Board

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(SRC, "baselines", "gardner_chess_v0.ckpt")


class _Unpickler(pickle.Unpickler):
    """Opens a checkpoint without the training script that wrote it.

    The settings in it were saved as an object of that script's Config class, which does not
    exist here. A plain object takes its place.
    """

    def find_class(self, module, name):
        return SimpleNamespace if name == "Config" else super().find_class(module, name)


def _read_checkpoint(path: str) -> dict:
    """Bring the two kinds of .ckpt file to one shape: the arguments of Agent."""
    with open(path, "rb") as f:
        saved = _Unpickler(f).load()

    if "params" in saved:  # the baseline network published with pgx
        return {
            "env_id": "gardner_chess",
            "weights": (saved["params"], saved["state"]),
            "settings": saved["args"],
            "name": "the pgx baseline",
        }

    return {  # a run of train.py
        "env_id": saved["env_id"],
        "weights": saved["model"],
        "settings": vars(saved["config"])["__dict__"],  # where pydantic keeps the actual settings
        "name": f"your network, iteration {saved['iteration']}",
    }


def _build_network(num_actions: int, settings: dict):
    """The pair of functions Haiku makes of AZNet: init creates weights, apply runs them.

    "weights" is a pair as well: the learned numbers, and batch norm's running averages.
    """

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
        self.weights = weights
        self.net = _build_network(self.board.env.num_actions, settings)
        # Compiled once for each number of simulations (its third argument) and of positions,
        # then reused.
        self._compiled_search = jax.jit(self._search, static_argnums=2)

    @classmethod
    def load(cls, path: str = BASELINE) -> "Agent":
        """A trained network. Leave out the path for the 5x5 one published with pgx."""
        return cls(**_read_checkpoint(path))

    @classmethod
    def untrained(cls, env_id: str) -> "Agent":
        """A network with random weights. It knows the rules and nothing else."""
        settings = {"num_channels": 128, "num_layers": 6, "resnet_v2": True}
        agent = cls(env_id, weights=None, settings=settings, name="an untrained network")
        # Training mode, because that is when batch norm sets up its running averages.
        example = agent.board.start().observation[None]
        agent.weights = agent.net.init(jax.random.PRNGKey(0), example, is_training=True)
        return agent

    def _predict(self, weights, state):
        """A raw score for every move, and the expected result, for a batch of positions."""
        (logits, value), _ = self.net.apply(*weights, state.observation)
        # Illegal moves get the lowest score there is, so they are never picked.
        logits = jnp.where(state.legal_action_mask, logits, jnp.finfo(logits.dtype).min)
        return logits, value

    def _look_ahead(self, weights, rng_key, action, state):
        """One step of the search: play a move and judge the position it leads to.

        mctx calls this once per look ahead and decides the arguments. rng_key is there for
        games with dice.
        """
        mover = state.current_player
        state = jax.vmap(self.board.env.step)(state, action)
        logits, value = self._predict(weights, state)
        over = state.terminated
        judgement = mctx.RecurrentFnOutput(
            reward=state.rewards[jnp.arange(len(mover)), mover],
            # The value is the next player's view, and what is good for them is bad for
            # the mover, hence -1. Nothing follows a finished game, hence 0.
            discount=jnp.where(over, 0.0, -1.0),
            prior_logits=logits,
            value=jnp.where(over, 0.0, value),
        )
        return judgement, state

    def _search(self, weights, state, simulations: int):
        """Choose a move in every position of a batch, and return the numbers behind it."""
        logits, value = self._predict(weights, state)
        instinct = jax.nn.softmax(logits)
        if simulations == 0:
            return {
                "action": logits.argmax(axis=-1),
                "value": value,
                "instinct": instinct,
                "settled": instinct,
                "visits": jnp.zeros_like(instinct),
                "expects": jnp.zeros_like(instinct),
            }

        out = mctx.gumbel_muzero_policy(
            params=weights,
            rng_key=jax.random.PRNGKey(0),
            root=mctx.RootFnOutput(prior_logits=logits, value=value, embedding=state),
            recurrent_fn=self._look_ahead,
            num_simulations=simulations,
            invalid_actions=~state.legal_action_mask,
            gumbel_scale=0.0,  # training adds noise here to explore. A real game should not.
        )
        # The one rule added on top of the search: play a checkmate that it has tried. On its
        # own the search weighs results against instinct, and may put the checkmate off. Only
        # checkmate has a reward of 1, and moves it has not tried have a reward of 0.
        mates = out.search_tree.children_rewards[:, out.search_tree.ROOT_INDEX] == 1
        found, mate = mates.any(axis=-1), mates.argmax(axis=-1)
        only_mate = jax.nn.one_hot(mate, mates.shape[-1])

        tree = out.search_tree.summary()
        return {
            # The best of the moves it tried most often. Now and then that is not the move
            # with the biggest "settled".
            "action": jnp.where(found, mate, out.action),
            "value": value,
            "instinct": instinct,
            # The first instinct corrected by what the search found, not a count of visits.
            "settled": jnp.where(found[:, None], only_mate, out.action_weights),
            "visits": tree.visit_counts,
            "expects": tree.qvalues,
        }

    def choose(self, states, simulations: int):
        """The move it plays in each of a batch of positions, as pgx numbers the moves."""
        return self._compiled_search(self.weights, states, simulations)["action"]

    def think(self, state, simulations: int) -> dict:
        """Choose a move, and say what was considered on the way.

        `simulations` is how many times it may look ahead first. With 0 it plays on
        instinct. Every number is from the network's own point of view.
        """
        batch = jax.tree.map(lambda x: x[None], state)  # the network expects a batch
        out = jax.device_get(self._compiled_search(self.weights, batch, simulations))
        out = {key: value[0] for key, value in out.items()}

        options = [
            {
                "move": move,
                "notation": self.board.notation(state, move, self.board.step(state, action)),
                "instinct": float(out["instinct"][action]),
                "settled": float(out["settled"][action]),
                # Without a visit the search has no opinion on where a move leads.
                "expects": float(out["expects"][action]) if out["visits"][action] else None,
                "played": action == int(out["action"]),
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
