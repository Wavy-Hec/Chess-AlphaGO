# Zero to Checkmate

Play chess against a neural network that started from zero and learned by playing itself, the way
[AlphaZero](https://en.wikipedia.org/wiki/AlphaZero) did, and see what it was thinking. The project
begins on a 5×5 board, and full 8×8 chess is next.

Made by [Hector Lugo](https://github.com/Wavy-Hec) in Python, with JAX. The network you play today was
trained by the authors of [pgx](https://github.com/sotetsuk/pgx). Training one here
[comes next](#what-is-next).

![A game against the network. After every reply, a printout shows which moves it considered](docs/game.webp)

After every reply, a printout shows the move the network wanted at first, the move it chose after
looking ahead, and the result it expects. At the end of this clip it changes its mind, and a click on
*Show this on the board* draws both moves.

In 1997 Garry Kasparov asked for the printouts of the chess computer Deep Blue.
[IBM refused, and only published them later](https://en.wikipedia.org/wiki/Deep_Blue_(chess_computer)).
Here you get one after every move.

## Play

You need [conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html). A GPU is
only needed for training. The commands on this page are for Linux and for Macs with an Apple chip. On
Windows, run them in [WSL](https://learn.microsoft.com/en-us/windows/wsl/install).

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

*New game* lets you choose your color, and how many times the network looks ahead before each move: not
at all, 32, 128 or 400 times. Each time it tries one more position. More makes it stronger, and slower.

Your opponent is the pgx baseline, the trained 5×5 network that pgx publishes. For something else, stop
the server with Ctrl+C, stay in `src/`, and run one of these:

| To play | Command |
|---|---|
| a [network you trained](#train-your-own) | `CHESS_CKPT=checkpoints/<run>/000400.ckpt uvicorn play.server:app` |
| full 8×8 chess, untrained | `CHESS_BOARD=8 uvicorn play.server:app` |
| in the terminal | `python -m play.cli_play` (add `--help` for the options) |

## How it learns

The network gives two answers about a position: how good each move looks, and how it expects the game to
end. Papers call them the policy and the value. Before every move, a tree search tries the promising
moves, asks the network about each position it reaches, and comes back with a better answer. The printout
shows both: what the network wanted at first, and what it chose after the search.

To learn, it repeats three steps, as AlphaZero did:

1. Play many games against itself, with a search before every move.
2. Give every position the result of its game.
3. Learn to predict what the search chose, and who won.

It never sees a game played by people.

## Why start with 5×5

One GPU is not enough to train a strong player of full chess this way, but 5×5 chess is small enough to
try. This game, Gardner's minichess, was [solved in 2013](https://arxiv.org/abs/1307.7118): with perfect
play it is a draw.

So there is a question to test: **does a network that has only ever played itself find out that the
game is a draw, and when?** The pgx baseline comes close. At first it expects White to score 56% from
the opening position, where 50% is a draw. After looking ahead 400 times it expects 51%.

## What is next

1. Train a 5×5 network here, and see whether it finds the draw, and when.
2. Put the page online with that network, so that you can play without installing anything.
3. Move on to full 8×8 chess. The trainer and the page can do it already. One GPU will not make a strong
   player, so the question is how far it gets.
4. Compare the speed of CPUs and GPUs, with more games at once and more looks ahead. Every run already
   writes its speed to `timing.csv`.

No full training run has been done here yet. If you do one, or if you find a bug,
[open an issue](https://github.com/Wavy-Hec/zero-to-checkmate/issues).
[Compare two checkpoints](#compare-two-checkpoints) shows how to test your network against the pgx
baseline.

## What is new, and what comes from pgx

Pgx is a library of board games written in JAX, so thousands of games can run at once on a GPU
([paper](https://arxiv.org/abs/2303.17503), NeurIPS 2023). From pgx come the rules of the game, the
trained 5×5 network, `network.py`, and the AlphaZero example that `train.py` began as. The search comes
from [mctx](https://github.com/google-deepmind/mctx). It is
[Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO), a later version of AlphaZero's search
that learns better when it looks ahead only a few times.

New here are:

- the page with its printout and score sheet, and the game in the terminal
- the chess set, modeled in code
- in the trainer: full chess, continuing a stopped run, the timing log, and a picture of one final position
- matches between two checkpoints, which also say whether the result can be luck

## Train your own

Stay in `src/`. In a new terminal, go there and type `conda activate pgx` first.

```bash
python train.py                 # 5x5, measured against the pgx baseline
python train.py env_id=chess    # full 8x8, measured against random moves
```

Each run writes a folder in `src/checkpoints/`, named after the game and the time it started, such as
`gardner_chess_20261225071705`. Wherever this page says `<run>`, type that name. In the folder you find:

- a checkpoint every few iterations, which is the network saved at that point
- `timing.csv`, with the speed, the losses and how often the network won
- at the end, a picture of one final position

`Config` in `train.py` lists all settings, and you type them like `env_id`. `use_wandb=true` also logs to
Weights & Biases.

This tiny run only checks that everything works, in about a minute:

```bash
python train.py selfplay_batch_size=8 num_simulations=2 max_num_steps=8 \
    training_batch_size=8 max_num_iters=1 eval_interval=1
```

It worked if the last line looks like `Against the pgx baseline: 0% won, 25% drawn`. The network has
hardly learned anything yet, so do not expect it to win.

### Use an NVIDIA GPU

This is for a GTX 16, an RTX 20 or newer. For older ones, see
[JAX's installation page](https://docs.jax.dev/en/latest/installation.html). On Ubuntu, type
`sudo apt install nvidia-driver-620-open` and restart the computer. A driver that you already have is
fine too, if it is version 580 or later. Then add this to the environment once:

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
`iter_seconds` in `timing.csv`. Skip the first row, and the first one after you continue a run, because
those include compiling. The authors of pgx needed 14.3 hours for the 5×5 run on four RTX A4000 GPUs
([table 23](https://arxiv.org/pdf/2303.17503)).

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
but choose the number beforehand. If you keep adding more until one network counts as stronger, that
happens sooner or later even with two equal networks.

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
python -m pytest    # in src/. It takes a few minutes, because the tests also train a little
```

## The chess set

![The same game, seen from your chair](docs/match.jpg)

The board and pieces are modeled in code and photographed in Blender. Like wooden ones, five of the
pieces are turned on a lathe and the knight is carved. To change them, edit the numbers in
`art/pieces.py` and run `art/render.py`, which says at the top what to install.

## License

The code and the pictures are under the [Apache License 2.0](LICENSE), like pgx, whose AlphaZero example
`train.py` and `network.py` come from. The trained network in `src/baselines/` was published by the
authors of pgx. The typefaces, Libre Franklin, Nanum Pen Script and DotGothic16, are under the
[SIL Open Font License](src/play/frontend/fonts/OFL.txt).
