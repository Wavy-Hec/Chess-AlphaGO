"""Smoke test for the inference agent.

Verifies that an (untrained) agent can be constructed, that greedy and (later)
MCTS move selection return *legal* actions, and reports compile-vs-cached timing.

Run:
    /home/hectorlugo02/anaconda3/envs/pgx/bin/python src/tests/test_agent_smoke.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from play import chess_encoding as ce
from play.agent import Agent


def test_greedy_returns_legal_move():
    agent = Agent.fresh(env_id="chess", seed=0)
    state = ce.new_initial_state(seed=0)

    t0 = time.time()
    a1 = agent.select_move_greedy(state)
    t_compile = time.time() - t0

    t0 = time.time()
    a2 = agent.select_move_greedy(state)
    t_cached = time.time() - t0

    legal = set(int(x) for x in ce.legal_actions(state))
    assert a1 in legal, f"greedy move {a1} not legal"
    assert a2 in legal
    print(f"  greedy: compile={t_compile:.2f}s cached={t_cached:.3f}s  move={ce.action_to_uci(state, a1)}")


def test_play_a_few_legal_moves():
    """The agent and a random opponent should produce a legal, progressing game."""
    agent = Agent.fresh(env_id="chess", seed=1)
    state = ce.new_initial_state(seed=1)
    plies = 0
    rng = np.random.default_rng(0)
    while ce.game_status(state) == "in_progress" and plies < 12:
        if plies % 2 == 0:
            action = agent.select_move_greedy(state)
        else:
            legal = ce.legal_actions(state)
            action = int(rng.choice(legal))
        assert action in set(int(x) for x in ce.legal_actions(state))
        state = ce.step(state, action)
        plies += 1
    print(f"  played {plies} legal plies; status={ce.game_status(state)}")


def test_mcts_returns_legal_move():
    agent = Agent.fresh(env_id="chess", seed=0)
    state = ce.new_initial_state(seed=0)
    t0 = time.time()
    a = agent.select_move(state, num_simulations=32)
    t_compile = time.time() - t0
    assert a in set(int(x) for x in ce.legal_actions(state)), f"MCTS move {a} not legal"
    print(f"  mcts(32): compile={t_compile:.2f}s  move={ce.action_to_uci(state, a)}")


if __name__ == "__main__":
    print("Agent greedy smoke test...")
    test_greedy_returns_legal_move()
    print("MCTS smoke test...")
    test_mcts_returns_legal_move()
    print("Play-a-few-moves test...")
    test_play_a_few_legal_moves()
    print("AGENT SMOKE TESTS PASSED")
