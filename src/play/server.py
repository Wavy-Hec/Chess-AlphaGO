"""The web server. It lets the page talk to a Game.

Run it from src/, then open http://127.0.0.1:8000

    uvicorn play.server:app

That is 5x5 chess against the trained network in baselines/. For another opponent:

    CHESS_CKPT=checkpoints/<run>/000400.ckpt uvicorn play.server:app    # one you trained
    CHESS_BOARD=8 uvicorn play.server:app                               # full chess, untrained
"""

import os
import threading
import uuid
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from play.agent import Agent
from play.game import Game

FRONTEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")

if os.environ.get("CHESS_CKPT"):
    agent = Agent.load(os.environ["CHESS_CKPT"])
elif os.environ.get("CHESS_BOARD") == "8":
    agent = Agent.untrained("chess")
else:
    agent = Agent.load()

print(f"Getting {agent.name} ready. This takes a few seconds.")
# Compiles the search for the usual setting now, so the first reply is not slow.
agent.think(agent.board.start(), simulations=128)

games: dict[str, Game] = {}
lock = threading.Lock()  # one request at a time, so two quick clicks cannot trip each other up
app = FastAPI(title="Zero to Checkmate")


class NewGame(BaseModel):
    you: Literal["white", "black"] = "white"
    # Every value here gets its own compiled search, so the list is short on purpose.
    # The page offers the same four, in frontend/index.html.
    simulations: Literal[0, 32, 128, 400] = 128


class Move(BaseModel):
    move: str


def _answer(game_id: str, action: Callable[[Game], None] | None = None) -> dict:
    """Find a game, do something to it, and describe the whole game afterward."""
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
    return _answer(game_id)


@app.get("/api/games/{game_id}")
def look(game_id: str) -> dict:
    return _answer(game_id)


@app.post("/api/games/{game_id}/move")
def move(game_id: str, request: Move) -> dict:
    return _answer(game_id, lambda game: game.play(request.move))


@app.post("/api/games/{game_id}/reply")
def reply(game_id: str) -> dict:
    return _answer(game_id, Game.reply)


@app.post("/api/games/{game_id}/resign")
def resign(game_id: str) -> dict:
    return _answer(game_id, Game.resign)


class Page(StaticFiles):
    """The files in frontend/. Browsers like to hold on to old copies, so tell them to check."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# Last, so that /api addresses are matched first.
app.mount("/", Page(directory=FRONTEND, html=True))
