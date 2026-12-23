"""Is the translation between pgx and chess notation right?

Full chess is checked move by move against python-chess, a separate implementation of
the rules. 5x5 chess has no such referee installed, so it gets small positions whose
answer you can check by hand.

Run from src/:  python tests/test_board.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
from pgx.experimental.chess import from_fen as full_position
from pgx.gardner_chess import _from_fen as small_position

from play.board import Board

FIVE, EIGHT = Board("gardner_chess"), Board("chess")

TRICKY = {
    "opening": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "black to move": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "white castles": "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "black castles": "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
    "white en passant": "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    "black en passant": "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
    "promotion": "3r3k/P3P3/8/8/8/8/7K/8 w - - 0 1",
    "black promotes with check": "7k/8/8/8/8/8/p6K/8 b - - 0 1",
    "same piece, same square": "3k4/8/8/R6R/8/8/1N3N2/R3K2R w - - 0 1",
    "in check": "rnbqkbnr/ppppp1pp/8/5p1Q/8/4P3/PPPP1PPP/RNB1KBNR b KQkq - 1 2",
}


def play(board, state, *moves):
    for move in moves:
        state = board.step(state, board.moves(state)[move])
    return state


def test_full_chess_agrees_with_python_chess():
    for name, fen in TRICKY.items():
        state, referee = full_position(fen), chess.Board(fen)
        moves = EIGHT.moves(state)
        assert set(moves) == {move.uci() for move in referee.legal_moves}, name
        assert (EIGHT.king_in_check(state) is not None) == referee.is_check(), name
        assert EIGHT.squares(state) == {
            chess.square_name(square): piece.symbol() for square, piece in referee.piece_map().items()
        }, name
        for move, action in moves.items():
            written = EIGHT.notation(state, move, EIGHT.step(state, action))
            assert written == referee.san(chess.Move.from_uci(move)), (name, move, written)


def test_five_by_five_opening():
    state = FIVE.start()
    assert set(FIVE.moves(state)) == {"a2a3", "b2b3", "c2c3", "d2d3", "e2e3", "b1a3", "b1c3"}
    assert FIVE.squares(state)["e1"] == "K" and FIVE.squares(state)["e5"] == "k"


def test_blacks_moves_are_the_right_way_up():
    state = play(FIVE, FIVE.start(), "b1c3")
    assert FIVE.turn(state) == "black"
    # Either pawn or the knight can take on c3, or Black can push and develop instead.
    assert set(FIVE.moves(state)) == {"b4c3", "d4c3", "b5c3", "a4a3", "b4b3", "d4d3", "e4e3", "b5a3"}


def test_a_pawn_can_become_four_things():
    state = small_position("4k/P4/5/5/K4 w - - 0 1")
    promotions = {move: FIVE.notation(state, move, FIVE.step(state, action))
                  for move, action in FIVE.moves(state).items() if len(move) == 5}
    assert promotions == {"a4a5q": "a5=Q+", "a4a5r": "a5=R+", "a4a5b": "a5=B", "a4a5n": "a5=N"}


def test_every_way_a_game_can_end():
    def ending(fen, *moves):
        return FIVE.ending(play(FIVE, small_position(fen), *moves))

    assert ending("k4/5/1K3/5/5 w - - 0 1") is not None  # two bare kings is over at once
    assert ending("k4/4Q/1K3/5/5 w - - 0 1") is None
    assert ending("k4/4Q/1K3/5/5 w - - 0 1", "e4b4") == {"winner": "white", "how": "checkmate"}
    assert ending("5/5/1k3/4q/K4 b - - 0 1", "e2b2") == {"winner": "black", "how": "checkmate"}
    assert ending("k4/5/4Q/5/4K w - - 0 1", "e3b3") == {"winner": None, "how": "stalemate"}
    assert ending("k4/5/1n3/2K2/5 w - - 0 1", "c2b3") == {"winner": None, "how": "too few pieces"}
    assert ending("k2r1/5/5/5/1R2K w - - 99 60", "b1b2") == {"winner": None, "how": "fifty moves"}
    there_and_back = ["b1b2", "d5d4", "b2b1", "d4d5"]
    assert ending("k2r1/5/5/5/1R2K w - - 0 1", *there_and_back) is None
    assert ending("k2r1/5/5/5/1R2K w - - 0 1", *there_and_back * 2) == {"winner": None, "how": "repetition"}

    late = small_position("k2r1/5/5/5/1R2K w - - 0 1").replace(_step_count=FIVE.rules.move_limit - 1)
    assert FIVE.ending(play(FIVE, late, "b1b2")) == {"winner": None, "how": "move limit"}


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
