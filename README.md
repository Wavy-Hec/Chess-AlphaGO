# Chess-AlphaGO

Play 5×5 chess against a network that learned by playing itself, and read its printout after every move.

![A game in progress, with the network's printout and the score sheet next to the board](docs/page.jpg)

In 1997 Garry Kasparov asked to see the printouts of what Deep Blue had been thinking.
[IBM refused, and only published them later](https://en.wikipedia.org/wiki/Deep_Blue_(chess_computer)).
Here you get one after every move. It shows the move the network wanted at first, how it felt after
looking ahead, and the result it expects. Often those agree. When they do not, you can put both moves
on the board and see what it nearly did.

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
position is that White will score 56%, where 50% is a draw. After looking ahead 400 times it says 51%.

## Train your own

```bash
cd src
python train.py              # 5x5, evaluated against the pgx baseline
python train_chess.py        # full 8x8, evaluated against random moves
```

`train.py` logs to Weights & Biases. Put `WANDB_MODE=disabled` in front to run it without an account.

Each run writes a folder in `src/checkpoints/` with a checkpoint every few iterations, a `timing.csv`
with speed and losses, and a picture of one final position. Settings go on the command line. This
tiny run only checks that everything works:

```bash
WANDB_MODE=disabled python train.py selfplay_batch_size=8 num_simulations=2 \
    max_num_steps=8 training_batch_size=8 max_num_iters=1 eval_interval=1
```

Full chess is extremely expensive to learn. Expect legal but weak play from a single GPU, and let it
look ahead more often per move when you play it.

### Continue a stopped run

```bash
python train_chess.py resume=checkpoints/<run>/000120.ckpt
```

Use the trainer that started the run, and the last checkpoint in its folder. The run goes on in that
folder with the settings it was started with, and ends the same way as if it had never stopped, apart
from rounding on a graphics card. Settings you type now replace the old ones: `max_num_iters=4000`
trains a finished run further. Only the game, the seed and the size of the network cannot change.

A crash costs you the iterations since the last checkpoint, at most ten for 8×8 and five for 5×5.
Lower `eval_interval` to save more often. On Weights & Biases, the continued part is a run of its own.

### Train on an NVIDIA card

On Ubuntu, install NVIDIA's driver, version 580 or later. A 50-series card needs a package whose name
ends in `-open`, such as `nvidia-driver-620-open`. Then add this to the environment once:

```bash
pip install "jax[cuda13]==0.12.2"
python -c "import jax; print(jax.devices())"    # should say CudaDevice, not CpuDevice
```

Next, run the tests listed further down. The first three use the card now, so they check the chess
rules, the network and the random numbers on it before you spend hours on a run. The last one trains
on the processor.

| Default settings | Memory on the card | Ordinary memory | Hours for the whole run |
|---|---|---|---|
| `train.py`, 5×5 | 10 GB | 13 GB | 29,127 / `frames_per_sec` |
| `train_chess.py`, 8×8 | 8 GB | 10 GB | 36,409 / `frames_per_sec` |

`frames_per_sec` is a column in `timing.csv`. Let a run finish five iterations, and skip the first two
rows, because they include compiling. The memory figures were calculated by JAX's compiler, not
measured on a real card.

## How it fits together

```text
src/
  train.py               5x5 trainer: self-play, search, learn, repeat
  train_chess.py         the same for full chess
  network.py             the network both of them use
  checkpoint.py          saves a run, and picks a stopped one up again
  alpha_zero_gardner.py  an earlier 5x5 trainer without search, which also needs flax and tqdm.
                         It wrote the .msgpack checkpoints
  baselines/             the trained 5x5 network published with pgx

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
  pieces.py              the chess set, modelled in code
  render.py              takes the pictures of it that the page uses
```

The page knows no chess. It asks the server which moves are allowed and draws whatever comes back,
so the rules live in exactly one place.

One rule is added on top of the search, in `agent.py`: once the network has tried a move that is
checkmate, it plays it. Left alone, the search sometimes preferred to win more slowly.

```bash
cd src
python tests/test_board.py
python tests/test_agent.py
python tests/test_game.py
python tests/test_checkpoint.py    # trains a little, so it takes a minute or two
```

## The chess set

![The same game, seen from your chair](docs/match.jpg)

The board and pieces exist only as code. `art/pieces.py` turns five of the pieces on a lathe, the way
wooden ones are made, and carves the knight. `art/render.py` photographs them in Blender. Change a
number, run it again, and the page has a new chess set.

## Background

[Pgx](https://github.com/sotetsuk/pgx) provides board games written in JAX, so thousands of games can
run at once on a GPU (*Pgx: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning*,
NeurIPS 2023). `train.py` is pgx's own AlphaZero-style example, which searches with Gumbel MuZero from
[mctx](https://github.com/google-deepmind/mctx), with timing logs and a final picture added.
`train_chess.py` adapts it to full chess.

The other long-term goal here is to compare CPU and GPU performance, and how speed changes with batch
size and the number of simulations. That is what the timing logs are for.

The typefaces are Libre Franklin, Nanum Pen Script and DotGothic16, under the SIL Open Font License.
