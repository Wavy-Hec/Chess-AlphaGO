# Chess-AlphaGO: GPU-Accelerated AlphaZero-Style RL with Pgx

**Paper:** *Pgx: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning* (NeurIPS 2023)  
**Pgx Codebase:** <https://github.com/sotetsuk/pgx>

This project explores **GPU-accelerated reinforcement learning** using the Pgx framework for board games.  
We focus on **Gardner chess** (a 5×5 mini-chess variant) and use the **official Pgx AlphaZero-style trainer** as our baseline, with small modifications to:

- Run on **GPU** with JAX.
- Train an **AlphaZero-style agent with MCTS** (Gumbel MuZero policy).
- Log per-iteration timing and throughput to a CSV file.
- Render the **final Gardner chess board** as an SVG image.

The long-term goal is to compare **CPU vs GPU** performance and scaling behavior (batch size, simulations, steps/sec).

---

## Background: Pgx and AlphaZero-Style Training

Pgx provides **GPU-friendly board game environments** written in JAX, including Go, Chess, Shogi, and Gardner chess.  
It supports batched, JIT-compiled rollouts, making it a natural fit for AlphaZero-style self-play with Monte Carlo Tree Search (MCTS).

In this repository we:

1. Use `pgx.make("gardner_chess")` to create a compact but non-trivial chess environment.
2. Use the **PGx AlphaZero example network** (`AZNet` in `network.py`) implemented with **Haiku**.
3. Run the original PGX **Gumbel MuZero / AlphaZero training loop** (`train.py`) with:
   - Batched self-play on GPU.
   - MCTS via `mctx.gumbel_muzero_policy`.
   - Periodic evaluation vs the PGX baseline model.
4. Add:
   - **Timing CSV logs** per iteration.
   - **Final SVG rendering** of a completed Gardner chess game.

---

## Repository Structure

```text
Chess-AlphaGO/
  README.md
  environment-pgx.yml        # Conda environment (JAX + Pgx + Haiku + Optax + etc.)

  src/
    train.py                 # Gardner-chess AlphaZero trainer (5x5)
    train_chess.py           # FULL 8x8 chess trainer (baseline removed, vs-random eval)
    network.py               # AZNet definition used by both trainers

    play/                    # Human-vs-agent play layer (full chess)
      chess_encoding.py      # pgx action <-> UCI, state <-> FEN (verified vs python-chess)
      agent.py               # load checkpoint, pick move (greedy or MCTS)
      game_session.py        # in-memory web game sessions (pgx State = source of truth)
      server.py              # FastAPI backend + serves the frontend
      cli_play.py            # play in the terminal
      frontend/              # chessboard.js + chess.js browser UI (no build step)

    tests/
      test_encoding.py       # action<->uci round-trips; legal-move set == python-chess
      test_agent_smoke.py    # greedy + MCTS return legal moves; timing

  # Output artifacts (created at runtime; not necessarily committed)
  src/checkpoints/
    chess_YYYYMMDDHHMMSS/
      000000.ckpt            # Periodic model checkpoints (pickled dicts)
      timing.csv             # Per-iteration timing / loss / throughput / eval winrate
      chess_final.svg        # Final board rendering for a single game
```

---

## Play full 8×8 chess against the agent

Self-play (`train_chess.py`) is how the agent *learns*; the `src/play/` layer is how
*you* play the trained result. They are two phases of the same project, not
alternatives.

### Setup

```bash
conda env create -f environment-pgx.yml   # creates the "pgx" env (CPU JAX by default)
conda activate pgx
```

On a GPU box, replace `jax` in `environment-pgx.yml` with the matching CUDA wheel
(e.g. `jax[cuda12]`) before creating the env — full-chess training needs a GPU.

### Play in the terminal

```bash
cd src
python -m play.cli_play                          # untrained agent, you play White
python -m play.cli_play --checkpoint checkpoints/chess_XX…/000050.ckpt --simulations 200
python -m play.cli_play --color black            # play as Black
```

Enter moves in UCI (`e2e4`, `e7e8q`, `e1g1` for castling). `moves`/`fen`/`quit` help.

### Play in the browser

```bash
cd src
CHESS_CKPT=checkpoints/chess_XX…/000050.ckpt CHESS_SIMS=128 \
    uvicorn play.server:app --host 127.0.0.1 --port 8000
# then open http://127.0.0.1:8000/  (omit CHESS_CKPT to play an untrained agent)
```

The browser sends moves as UCI and renders the FEN the backend returns; the pgx
state is always the source of truth (chess.js is only for the draggable board).

### Train a full-chess model

```bash
cd src
python train_chess.py                            # single-GPU defaults
# quick CPU smoke test (a few minutes, just checks the pipeline runs):
python train_chess.py selfplay_batch_size=8 num_simulations=2 \
    max_num_steps=8 training_batch_size=8 max_num_iters=1 eval_interval=1
```

**Compute reality:** full-chess AlphaZero is extremely expensive — a single-GPU run
yields a network that plays *legal but weak* chess. The biggest practical strength
lever is **inference-time MCTS**: pass a high `--simulations` / `CHESS_SIMS` (200–800)
when playing. There is no pgx baseline for full chess, so `train_chess.py` evaluates
against a random-legal-move opponent (and reports win-rate to `timing.csv`).

### Tests

```bash
cd src
python tests/test_encoding.py        # encoding correctness vs python-chess
python tests/test_agent_smoke.py     # agent returns legal moves (greedy + MCTS)
