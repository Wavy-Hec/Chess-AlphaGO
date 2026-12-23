"""One game between you and the network.

The server and the terminal version both use this. It keeps every move, the position
after it and what the network was thinking, so the page can go back to any of them.
"""

from __future__ import annotations

from play.agent import Agent


class Game:
    def __init__(self, agent: Agent, you: str = "white", simulations: int = 128):
        self.agent = agent
        self.board = agent.board
        self.you = you
        self.simulations = simulations
        self.state = self.board.start()
        self.moves = []
        self.result = None  # or {"winner": "white", "black" or None, "how": "checkmate", ...}

    @property
    def your_turn(self) -> bool:
        return self.result is None and self.board.turn(self.state) == self.you

    def play(self, move: str) -> None:
        """Your move, for example "b1c3"."""
        if not self.your_turn:
            raise ValueError("It is not your turn.")
        if move not in self.board.moves(self.state):
            raise ValueError(f"{move} is not a legal move here.")
        self._make(move, thinking=None)

    def reply(self) -> None:
        """The network's move."""
        if self.result or self.your_turn:
            raise ValueError("It is not the network's turn.")
        thinking = self.agent.think(self.state, self.simulations)
        self._make(thinking["move"], thinking)

    def resign(self) -> None:
        if self.result is None:
            self.result = {"winner": "black" if self.you == "white" else "white", "how": "resignation"}

    def _make(self, move: str, thinking: dict | None) -> None:
        before = self.state
        self.state = self.board.step(before, self.board.moves(before)[move])
        self.moves.append({
            "move": move,
            "notation": self.board.notation(before, move, self.state),
            "by": self.board.turn(before),
            "squares": self.board.squares(self.state),
            "check": self.board.king_in_check(self.state),
            "thinking": thinking,
        })
        self.result = self.board.ending(self.state)

    def view(self) -> dict:
        """Everything the page needs to draw this game."""
        return {
            "size": self.board.size,
            "opponent": self.agent.name,
            "you": self.you,
            "simulations": self.simulations,
            "start": self.board.squares(self.board.start()),
            "moves": self.moves,
            "legal": sorted(self.board.moves(self.state)) if self.your_turn else [],
            "result": self.result,
        }
