"""FastAPI backend for playing chess against the AlphaZero agent in a browser.

Run (inside the pgx conda env, from src/):
    uvicorn play.server:app --host 127.0.0.1 --port 8000
or:
    python -m play.server                 # uses CHESS_CKPT / CHESS_SIMS env vars

Environment variables:
    CHESS_CKPT  path to a trained .ckpt (omit -> untrained agent, legal but weak)
    CHESS_SIMS  default MCTS simulations for warm-up (default 64)

The frontend (static files in play/frontend) talks to this API: it sends moves as
UCI and renders whatever FEN the backend returns. pgx is the source of truth.
"""

from __future__ import annotations

import os
import sys

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from play.agent import Agent  # noqa: E402
from play.game_session import ALLOWED_SIMULATIONS, GameManager  # noqa: E402

_CKPT = os.environ.get("CHESS_CKPT") or None
_DEFAULT_SIMS = int(os.environ.get("CHESS_SIMS", "64"))


def _build_agent() -> Agent:
    if _CKPT:
        print(f"[server] loading checkpoint {_CKPT}")
        agent = Agent.from_checkpoint(_CKPT, num_simulations=_DEFAULT_SIMS)
        if agent.env_id != "chess":
            print(f"[server] WARNING: checkpoint env_id={agent.env_id!r}, expected 'chess'")
    else:
        print("[server] no CHESS_CKPT set -> UNTRAINED agent (legal but weak moves)")
        agent = Agent.fresh(env_id="chess", num_simulations=_DEFAULT_SIMS)
    return agent


agent = _build_agent()
manager = GameManager(agent)
app = FastAPI(title="Chess-AlphaGO")


@app.on_event("startup")
def _warm_up():
    # Compile the forward pass and the default MCTS depth so the first real move
    # isn't laggy. Wrapped in try/except so the server still starts if it fails.
    try:
        print(f"[server] warming up jit (sims={_DEFAULT_SIMS})...")
        agent.warm_up(num_simulations=_DEFAULT_SIMS)
        print("[server] warm-up done.")
    except Exception as e:  # pragma: no cover
        print(f"[server] warm-up skipped: {e}")


class NewGameRequest(BaseModel):
    human_color: str = "white"  # "white" | "black"
    num_simulations: int = _DEFAULT_SIMS


class MoveRequest(BaseModel):
    uci: str


def _clamp_sims(n: int) -> int:
    """Snap to the nearest allowed depth to bound the number of compilations."""
    return min(ALLOWED_SIMULATIONS, key=lambda x: abs(x - n))


@app.post("/api/new_game")
def new_game(req: NewGameRequest):
    human_color = 0 if req.human_color.lower().startswith("w") else 1
    sims = _clamp_sims(int(req.num_simulations))
    return manager.new_game(human_color, sims)


@app.get("/api/state/{gid}")
def get_state(gid: str):
    try:
        return manager.get(gid)
    except KeyError:
        return JSONResponse({"error": "unknown game id"}, status_code=404)


@app.post("/api/move/{gid}")
def move(gid: str, req: MoveRequest):
    try:
        result = manager.human_move(gid, req.uci.strip().lower())
    except KeyError:
        return JSONResponse({"error": "unknown game id"}, status_code=404)
    if "error" in result and result.get("turn") == "human":
        # Illegal move / game over: report 400 but still include current state.
        return JSONResponse(result, status_code=400)
    return result


@app.post("/api/resign/{gid}")
def resign(gid: str):
    try:
        return manager.resign(gid)
    except KeyError:
        return JSONResponse({"error": "unknown game id"}, status_code=404)


# Serve the static frontend at the root. Mounted last so /api/* takes precedence.
_FRONTEND = os.path.join(_HERE, "frontend")
app.mount("/", StaticFiles(directory=_FRONTEND, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
