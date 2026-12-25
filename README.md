# Zero to Checkmate

Play chess against a neural network that started from zero and learned by playing itself, and see what
it was thinking. The project begins on a 5×5 board, and full 8×8 chess is next.

Made by [Hector Lugo](https://github.com/Wavy-Hec).

![A game in progress, with the network's printout and the score sheet next to the board](docs/page.jpg)

The printout shows the move the network wanted at first, the move it chose after looking ahead, and
the result it expects. When the two moves differ, you can show both on the board.

In 1997 Garry Kasparov asked for the printouts of the chess computer Deep Blue.
[IBM refused, and only published them later](https://en.wikipedia.org/wiki/Deep_Blue_(chess_computer)).
Here you get one after every move.

## Play

You need [conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html).

```bash
git clone https://github.com/Wavy-Hec/zero-to-checkmate.git
cd zero-to-checkmate
conda env create -f environment-pgx.yml
conda activate pgx
cd src
uvicorn play.server:app
```

Then open <http://127.0.0.1:8000>. Click or drag a piece, or use the arrow keys and Enter. You play on
a 5×5 board. The pieces move as in full chess, but there is no castling and pawns never move two
squares.

*New game* sets how many times the network looks ahead before each move, each time at one more
position. More makes it stronger, and slower.

Your opponent is the pgx baseline, a trained 5×5 network published with
[pgx](https://github.com/sotetsuk/pgx), the library this project is built on. For something else, run
one of these from `src/`:

| To play | Command |
|---|---|
| a network you trained | `CHESS_CKPT=checkpoints/<run>/000400.ckpt uvicorn play.server:app` |
| full 8×8 chess, untrained | `CHESS_BOARD=8 uvicorn play.server:app` |
| in the terminal | `python -m play.cli_play` (add `--help` for the options) |

## Why start with 5×5

One GPU is not enough to train a strong player of full chess, but 5×5 chess is small enough to try.
This game, Gardner's minichess, was [solved in 2013](https://arxiv.org/abs/1307.7118): with perfect
play it is a draw.

So there is a question to test: **does a network that has only ever played itself find out that the
game is a draw, and when?** The pgx baseline comes close. At first it expects White to score 56% from
the opening position, where 50% is a draw. After looking ahead 400 times it expects 51%.

## Train your own

```bash
cd src
python train.py                 # 5x5, measured against the pgx baseline
python train.py env_id=chess    # full 8x8, measured against random moves
```

Each run writes a folder in `src/checkpoints/`, with a checkpoint every few iterations, a `timing.csv`
with speed and losses, and a picture of one final position. `Config` in `train.py` lists all settings,
and you type them like `env_id`. `use_wandb=true` also logs to Weights & Biases.

This tiny run only checks that everything works, in about a minute:

```bash
python train.py selfplay_batch_size=8 num_simulations=2 max_num_steps=8 \
    training_batch_size=8 max_num_iters=1 eval_interval=1
```

### Use an NVIDIA GPU

On Ubuntu, install NVIDIA's driver, version 580 or later. A 50-series GPU needs a package whose name
ends in `-open`, such as `nvidia-driver-620-open`. Then add this to the environment once:

```bash
pip install "jax[cuda13]==0.12.2"
python -c "import jax; print(jax.devices())"    # should say CudaDevice, not CpuDevice
```

Before a long run, try the GPU with the [tests](#tests) and the tiny run above.

| Default settings | Iterations | GPU memory | RAM for the games |
|---|---|---|---|
| 5×5 | 400 | 6 GB | 9 GB |
| 8×8 | 2,000 | 5 GB | 7 GB |

The memory was calculated, not measured on a real GPU. For the time, multiply the iterations by
`iter_seconds` in `timing.csv`, but skip the first row, which includes compiling. The authors of pgx
needed 14.3 hours for the 5×5 run on four RTX A4000 GPUs ([table 23](https://arxiv.org/pdf/2303.17503)).

### Continue a stopped run

```bash
python train.py resume=checkpoints/<run>/000120.ckpt
```

Use the last checkpoint in the folder. The run goes on with its old settings, and ends as if it had
never stopped, apart from rounding on a GPU. Settings you type replace the old ones, so
`max_num_iters=4000` trains a finished run further. They are saved with the next checkpoint: if the
run stops before that, type them again. Only the game, the seed and the shape of the network cannot
change.

A crash costs at most `eval_interval` iterations: five for 5×5, ten for 8×8. On Weights & Biases, the
continued part is a run of its own.

### Compare two checkpoints

```bash
python match.py checkpoints/<run>/000400.ckpt checkpoints/<run>/000100.ckpt
```

The two networks play 100 games, looking ahead 32 times before every move. Every game starts with a few
random moves, because otherwise they would all be the same. Each of these openings is played twice,
with the colors swapped. On four CPU cores this takes a few minutes for 5×5, and up to half an hour for
full chess.

At the end you see the score, and whether it can be luck. One network only counts as stronger if two
equal ones would differ that much in at most 5% of matches. More `--openings` can settle a close match,
but choose the number beforehand. Adding more until one network counts as stronger makes a wrong
answer about three times as likely.

To see whether your 5×5 network beats the pgx baseline, let it play `baselines/gardner_chess_v0.ckpt`.

## How it fits together

```text
src/
  train.py               the trainer: self-play, search, learn, repeat
  checkpoint.py          saves a run, and continues a stopped one
  match.py               plays two checkpoints against each other
  network.py             the network
  baselines/             the pgx baseline, a trained 5x5 network

  play/
    board.py             pgx's rules, translated into normal chess notation
    agent.py             loads a network, picks its move, and reports what it considered
    game.py              one game between you and the network
    server.py            lets the page talk to a game
    cli_play.py          the same game in the terminal
    frontend/            the page: board.js is the board, page.js is everything else

  tests/                 full chess is checked against python-chess, 5x5 against positions
                         worked out by hand

art/
  pieces.py              the chess set, modeled in code
  render.py              photographs it for the page
  cloth.py               weaves the cloth on the table
```

The page does not know the rules of chess. It asks the server which moves are allowed.

One rule is added on top of the search, in `agent.py`: once the network has tried a move that is
checkmate, it plays it, and the printout shows that move at 100%. Left alone, the search sometimes
preferred to win more slowly.

### Tests

```bash
cd src
python -m pytest    # a few minutes, because they also train a little
```

## The chess set

![The same game, seen from your chair](docs/match.jpg)

The board and pieces are modeled in code and photographed in Blender. Like wooden ones, five of the
pieces are turned on a lathe and the knight is carved. To change them, edit the numbers in
`art/pieces.py` and run `art/render.py`, which says at the top what to install.

## Background

Pgx provides board games written in JAX, so thousands of games can run at once on a GPU
([*Pgx: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning*](https://arxiv.org/abs/2303.17503),
NeurIPS 2023). `train.py` began as its AlphaZero example, which searches with Gumbel MuZero from
[mctx](https://github.com/google-deepmind/mctx). Added here are full chess, continuing a stopped run,
the timing log and the final picture. `network.py` comes from the same example.

Another goal is to compare CPU and GPU performance, and how speed changes with batch size and the
number of simulations. That is what `timing.csv` is for.

## License

The code and the pictures are under the [Apache License 2.0](LICENSE), like pgx, whose AlphaZero example
`train.py` and `network.py` come from. The trained network in `src/baselines/` was published by the
authors of pgx. The typefaces, Libre Franklin, Nanum Pen Script and DotGothic16, are under the
[SIL Open Font License](src/play/frontend/fonts/OFL.txt).
