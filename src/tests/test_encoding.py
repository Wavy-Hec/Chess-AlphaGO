"""Correctness tests for src/play/chess_encoding.py.

The strongest guarantee: for a battery of positions (including castling, en
passant, promotions, and black-to-move cases that exercise pgx's flip frame),
the SET of legal UCI moves produced from pgx must equal python-chess's set of
legal moves. Plus action<->uci round-trips for every legal action.

Run directly:
    /home/hectorlugo02/anaconda3/envs/pgx/bin/python src/tests/test_encoding.py
or via pytest.
"""

from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import chess  # python-chess

from play import chess_encoding as ce

# A battery of FENs chosen to exercise the hard cases.
FENS = {
    "startpos": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "after_e4_black_to_move": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "white_castling_both": "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "black_castling_both": "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
    "white_en_passant": "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    "black_en_passant": "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
    "white_promotion": "8/P6k/8/8/8/8/7K/8 w - - 0 1",
    "black_promotion": "7k/8/8/8/8/8/p6K/8 b - - 0 1",
    "midgame_white": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "midgame_black": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
}


def _pychess_legal(fen: str) -> set[str]:
    return {m.uci() for m in chess.Board(fen).legal_moves}


def test_legal_move_sets_match_python_chess():
    failures = []
    for name, fen in FENS.items():
        state = ce.fen_to_state(fen)
        pgx_set = set(ce.legal_uci_list(state))
        ref_set = _pychess_legal(fen)
        if pgx_set != ref_set:
            failures.append(
                f"\n[{name}] {fen}\n"
                f"  only in pgx:        {sorted(pgx_set - ref_set)}\n"
                f"  only in python-chess: {sorted(ref_set - pgx_set)}"
            )
    assert not failures, "Legal-move set mismatch:" + "".join(failures)


def test_action_uci_roundtrip():
    for name, fen in FENS.items():
        state = ce.fen_to_state(fen)
        mapping = ce.legal_uci_map(state)
        for uci, action in mapping.items():
            assert ce.action_to_uci(state, action) == uci, f"{name}: {action}->{uci} not stable"
            assert ce.uci_to_action(state, uci) == action, f"{name}: {uci}->{action} not stable"


if __name__ == "__main__":
    print("Testing legal-move set equality vs python-chess...")
    test_legal_move_sets_match_python_chess()
    print("  OK: all positions match python-chess.")
    print("Testing action<->uci round-trips...")
    test_action_uci_roundtrip()
    print("  OK: all round-trips stable.")
    # Quick summary of counts.
    for name, fen in FENS.items():
        state = ce.fen_to_state(fen)
        print(f"  {name:28s} {len(ce.legal_uci_list(state)):3d} legal moves")
    print("ALL ENCODING TESTS PASSED")
