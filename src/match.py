"""Plays two checkpoints against each other, to see whether the network is getting better.

    python match.py checkpoints/<run>/000400.ckpt checkpoints/<run>/000100.ckpt
    python match.py checkpoints/<run>/000400.ckpt baselines/gardner_chess_v0.ckpt

A network always plays the same move in the same position, so without help every game would be
the same. That is why each game starts with a few random moves. Such an opening can be better for
one side, so it is played twice, with the colors swapped.
"""

import argparse
import math

import jax
import jax.numpy as jnp
import numpy as np

from play.agent import Agent

RANDOM_MOVES = 2  # by each side, at the start of every game


def random_openings(env, step, number):
    """Positions after a few random moves. They are the same in every match."""
    first_key, *keys = jax.random.split(jax.random.PRNGKey(0), 1 + 2 * RANDOM_MOVES)
    states = jax.vmap(env.init)(jax.random.split(first_key, number))
    for key in keys:
        odds = jnp.where(states.legal_action_mask, 0.0, -jnp.inf)  # the same for all legal moves
        states = step(states, jax.random.categorical(key, odds))
    return states


def play_games(white, black, states, step, simulations):
    """Play all games to the end, at the same time. Returns White's points: 1, 0.5 or 0."""
    games = jnp.arange(len(states.current_player))
    white_player = states.current_player  # pgx numbers the players, and it is White's turn now
    result = jnp.zeros(len(games))
    move = RANDOM_MOVES
    while not states.terminated.all():
        move += 1
        for side in (white, black):
            states = step(states, side.choose(states, simulations))  # finished games stand still
            result += states.rewards[games, white_player]  # only the last move has a reward
        over = states.terminated.sum()
        print(f"Move {move}: {over} of {len(games)} games are over", end="\r", flush=True)
    return (1 + np.asarray(result)) / 2  # from -1, 0 or 1 to points


def play_match(first, second, openings, simulations):
    """The points of the first network: with White in each opening, and then with Black."""
    env = first.board.env
    step = jax.jit(jax.vmap(env.step))
    states = random_openings(env, step, openings)
    with_white = play_games(first, second, states, step, simulations)
    print("Half of the match is over. Now with the colors swapped.")
    with_black = 1 - play_games(second, first, states, step, simulations)
    return with_white, with_black


def chance_of_luck(better, worse):
    """How often two equal networks would split the openings at least this unevenly.

    For them, doing better or worse in an opening is like flipping a coin. Openings in which both
    did equally well say nothing about who is stronger, so they are left out. This is a sign test.
    """
    flips = better + worse
    uneven = sum(math.comb(flips, heads) for heads in range(max(better, worse), flips + 1))
    return min(1, 2 * uneven / 2**flips)  # twice, because either network could be the lucky one


def main():
    parser = argparse.ArgumentParser(description="Play two checkpoints against each other.")
    parser.add_argument("first", help="a .ckpt file from train.py, or from baselines/")
    parser.add_argument("second", help="its opponent")
    parser.add_argument("--openings", type=int, default=50, help="each one is played twice")
    parser.add_argument("--simulations", type=int, default=32,
                        help="how many times both look ahead before each move")
    args = parser.parse_args()

    first, second = Agent.load(args.first), Agent.load(args.second)
    if first.board.size != second.board.size:
        raise SystemExit("One of these networks plays 5x5 chess and the other full chess.")
    print(f"{args.first} against {args.second}: {2 * args.openings} games.")
    with_white, with_black = play_match(first, second, args.openings, args.simulations)

    points = np.concatenate([with_white, with_black])
    won, drawn, lost = (points == 1).sum(), (points == 0.5).sum(), (points == 0).sum()
    print(f"The first network won {won}, drew {drawn} and lost {lost}. "
          f"That is {points.mean():.0%} of the points.")

    both_games = with_white + with_black  # out of 2, so more than 1 is better than the opponent
    better, worse = int((both_games > 1).sum()), int((both_games < 1).sum())
    luck = chance_of_luck(better, worse)
    percent = math.ceil(100 * luck)
    print(f"Of the {args.openings} openings, it did better in {better} and worse in {worse}. "
          f"Equal networks would differ this much or more in at most {percent}% of matches.")
    if luck > 0.05:
        print("So this does not show which network is stronger.")
    else:
        print(f"So the {'first' if better > worse else 'second'} network is stronger.")


if __name__ == "__main__":
    main()
