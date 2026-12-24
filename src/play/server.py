"""The web server: a thin layer that lets the page talk to a Game.

Run it from src/, then open http://127.0.0.1:8000

    uvicorn play.server:app

That is 5x5 chess against the trained network in baselines/. For another opponent:

    CHESS_CKPT=checkpoints/<run>/000400.ckpt uvicorn play.server:app    # one you trained
    CHESS_BOARD=8 uvicorn play.server:app                               # full chess, untrained
"""

from __future__ import annotations

import os
import sys
import threading
import uuid
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # so this file can also be run directly

from play.agent import Agent  # noqa: E402
from play.game import Game  # noqa: E402


def _choose_opponent() -> Agent:
    if os.environ.get("CHESS_CKPT"):
        return Agent.load(os.environ["CHESS_CKPT"])
    if os.environ.get("CHESS_BOARD") == "8":
        return Agent.untrained("chess")
    return Agent.load()


agent = _choose_opponent()
print(f"Getting {agent.name} ready. This takes a few seconds.")
agent.think(agent.board.start())  # compiles the search now, so the first reply is not slow

games: dict[str, Game] = {}
lock = threading.Lock()  # one request at a time, so two quick clicks cannot trip each other up
app = FastAPI(title="Chess-AlphaGO")


class NewGame(BaseModel):
    you: Literal["white", "black"] = "white"
    # Every value here gets its own compiled search, so the list is short on purpose.
    # The page offers the same four, in frontend/index.html.
    simulations: Literal[0, 32, 128, 400] = 128


class Move(BaseModel):
    move: str


def _update(game_id: str, action: Callable[[Game], None] | None = None) -> dict:
    """Find a game, do something to it, and describe the whole game afterwards."""
    with lock:
        if game_id not in games:
            raise HTTPException(404, "That game is no longer on the server.")
        game = games[game_id]
        if action:
            try:
                action(game)
            except ValueError as problem:
                raise HTTPException(409, str(problem))
        return {"id": game_id, **game.view()}


@app.post("/api/games")
def new_game(request: NewGame) -> dict:
    game_id = uuid.uuid4().hex[:8]
    games[game_id] = Game(agent, request.you, request.simulations)
    return _update(game_id)


@app.get("/api/games/{game_id}")
def look(game_id: str) -> dict:
    return _update(game_id)


@app.post("/api/games/{game_id}/move")
def move(game_id: str, request: Move) -> dict:
    return _update(game_id, lambda game: game.play(request.move))


@app.post("/api/games/{game_id}/reply")
def reply(game_id: str) -> dict:
    return _update(game_id, Game.reply)


@app.post("/api/games/{game_id}/resign")
def resign(game_id: str) -> dict:
    return _update(game_id, Game.resign)


class Page(StaticFiles):
    """The files in frontend/. Browsers like to hold on to old copies, so tell them to check."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# Last, so that /api addresses are matched first.
app.mount("/", Page(directory=os.path.join(HERE, "frontend"), html=True))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
