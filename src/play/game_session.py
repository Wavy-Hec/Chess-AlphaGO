"""In-memory game sessions for the web backend.

Each session holds a single pgx chess ``State`` -- the SINGLE SOURCE OF TRUTH for
legality and game-over. The browser's chess.js is only used for UX. A global lock
serialises moves because JAX/XLA calls must not be interleaved across threads.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field

import numpy as np

from play import chess_encoding as ce
from play.agent import Agent

# Allowed search depths -> keeps the number of jitted MCTS executables bounded
# (each distinct num_simulations triggers its own compilation).
ALLOWED_SIMULATIONS = (0, 32, 64, 128, 200, 400)


def _human_status(state, human_color: int) -> str:
    """Game status from the human's perspective."""
    s = ce.game_status(state)
    if s == "checkmate":
        r = float(np.asarray(state.rewards)[human_color])
        return "human_win" if r > 0 else ("agent_win" if r < 0 else "draw")
    return s  # in_progress / stalemate / draw


@dataclass
class GameSession:
    id: str
    state: object  # pgx.State (single, unbatched)
    human_color: int  # 0 = white, 1 = black
    num_simulations: int
    history: list[str] = field(default_factory=list)
    last_agent_move: str | None = None
    resigned: bool = False


class GameManager:
    def __init__(self, agent: Agent):
        self.agent = agent
        self.sessions: dict[str, GameSession] = {}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ #
    def payload(self, session: GameSession) -> dict:
        state = session.state
        if session.resigned:
            status = "agent_win"
            legal: list[str] = []
        else:
            status = _human_status(state, session.human_color)
            legal = ce.legal_uci_list(state) if status == "in_progress" else []
        return {
            "game_id": session.id,
            "fen": ce.state_to_fen(state),
            "legal_moves": legal,
            "status": status,
            "turn": "human" if int(state.current_player) == session.human_color else "agent",
            "human_color": "white" if session.human_color == 0 else "black",
            "num_simulations": session.num_simulations,
            "history": list(session.history),
            "last_agent_move": session.last_agent_move,
        }

    # ------------------------------------------------------------------ #
    def new_game(self, human_color: int, num_simulations: int) -> dict:
        with self.lock:
            gid = uuid.uuid4().hex[:12]
            session = GameSession(
                id=gid,
                state=ce.new_initial_state(),
                human_color=human_color,
                num_simulations=num_simulations,
            )
            self.sessions[gid] = session
            # If the human plays black, the agent (white) moves first.
            if human_color == 1:
                self._agent_reply(session)
            return self.payload(session)

    def get(self, gid: str) -> dict:
        with self.lock:
            return self.payload(self._require(gid))

    def human_move(self, gid: str, uci: str) -> dict:
        with self.lock:
            session = self._require(gid)
            if session.resigned or ce.game_status(session.state) != "in_progress":
                return {"error": "game is already over", **self.payload(session)}
            legal = ce.legal_uci_map(session.state)
            if uci not in legal:
                return {"error": f"illegal move {uci!r}", **self.payload(session)}
            session.state = ce.step(session.state, legal[uci])
            session.history.append(uci)
            session.last_agent_move = None
            if ce.game_status(session.state) == "in_progress":
                self._agent_reply(session)
            return self.payload(session)

    def resign(self, gid: str) -> dict:
        with self.lock:
            session = self._require(gid)
            session.resigned = True
            return self.payload(session)

    # ------------------------------------------------------------------ #
    def _agent_reply(self, session: GameSession) -> None:
        action = self.agent.select_move(session.state, num_simulations=session.num_simulations)
        uci = ce.action_to_uci(session.state, action)
        session.state = ce.step(session.state, action)
        session.history.append(uci)
        session.last_agent_move = uci

    def _require(self, gid: str) -> GameSession:
        session = self.sessions.get(gid)
        if session is None:
            raise KeyError(gid)
        return session
