# Chess-AlphaGO

Play 5×5 chess against a network that learned by playing itself, and see what it was thinking.

After every reply the page shows two things: the move the network wanted at first glance, and the
move it settled on after looking ahead. Sometimes they are the same. When they are not, you can
put both on the board and see what it nearly did.

## Play

```bash
conda env create -f environment-pgx.yml
conda activate pgx
cd src
uvicorn play.server:app
```

Then open <http://127.0.0.1:8000>. Click or drag a piece, or use the arrow keys and Enter.

| To play | Run this from `src/` |
|---|---|
| the trained 5×5 network | `uvicorn play.server:app` |
| a network you trained | `CHESS_CKPT=checkpoints/<run>/000400.ckpt uvicorn play.server:app` |
| full 8×8 chess, untrained | `CHESS_BOARD=8 uvicorn play.server:app` |
| in the terminal | `python -m play.cli_play` (add `--help` for the options) |

The trained network is the 5×5 baseline [published with pgx](https://github.com/sotetsuk/pgx). It is
the one to beat.

## Why 5×5

One GPU will not get you a strong full chess player. A 5×5 board is small enough to have a real
chance, and 5×5 chess has something full chess does not: a known answer. It was
[solved in 2013](https://arxiv.org/pdf/1307.7118), and with perfect play it is a draw.

That makes a question you can test: **does a network that has only ever played itself find out that
the game is a draw, and when?** The baseline gets close. Its first instinct about the opening
position is that White is a little ahead (+0.13, where +1 is a win). After looking at 400 positions
it says +0.02.

## Train your own

```bash
cd src
python train.py              # 5x5, evaluated against the pgx baseline
python train_chess.py        # full 8x8, evaluated against random moves
```

`train.py` logs to Weights & Biases. Put `WANDB_MODE=disabled` in front to run it without an account.
On a GPU machine, replace `jax` in `environment-pgx.yml` with the matching build, such as
`jax[cuda12]`, before you create the environment.

Each run writes a folder in `src/checkpoints/` with a checkpoint every few iterations, a `timing.csv`
with speed and losses, and a picture of one final position. Settings go on the command line. This
tiny run only checks that everything works, and takes a few minutes on a CPU:

```bash
python train_chess.py selfplay_batch_size=8 num_simulations=2 \
    max_num_steps=8 training_batch_size=8 max_num_iters=1 eval_interval=1
```

Full chess is extremely expensive to learn. Expect legal but weak play from a single GPU, and give
it more positions to look at per move when you play it.

## How it fits together

```text
src/
  train.py              5x5 trainer: self-play, search, learn, repeat
  train_chess.py        the same for full chess
  network.py            the network both trainers use
  baselines/            the trained 5x5 network that comes with pgx

  play/
    board.py            pgx's rules, translated into normal chess notation
    agent.py            loads a network, picks its move, and reports what it considered
    game.py             one game between you and the network
    server.py           lets the page talk to a game
    cli_play.py         the same game in the terminal
    frontend/           the page: board.js draws the board, app.js does the rest
                        pieces.svg is the piece set

  tests/                checked against python-chess, a separate implementation of the rules
```

The page knows no chess. It asks the server which moves are allowed and draws whatever comes back,
so the rules live in exactly one place.

```bash
cd src
python tests/test_board.py
python tests/test_agent.py
python tests/test_game.py
```

## Background

[Pgx](https://github.com/sotetsuk/pgx) provides board games written in JAX, so thousands of games can
run at once on a GPU (*Pgx: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning*,
NeurIPS 2023). `train.py` is pgx's own AlphaZero-style example, which searches with Gumbel MuZero from
[mctx](https://github.com/google-deepmind/mctx), with timing logs and a final picture added.
`train_chess.py` adapts it to full chess.

The other long-term goal here is to compare CPU and GPU performance, and how speed changes with batch
size and the number of simulations. That is what the timing logs are for.

The typeface is [Jost](https://indestructibletype.com/Jost.html), used under the SIL Open Font License.
