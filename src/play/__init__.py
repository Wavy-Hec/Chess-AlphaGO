"""Human-vs-agent play layer for the Chess-AlphaGO project.

Contains the inference/serving code that lets a human play full 8x8 chess
against a trained AlphaZero agent:

- chess_encoding: convert between pgx action indices and standard UCI/FEN.
- agent:          load a checkpoint and pick the agent's move (greedy or MCTS).
- game_session:   in-memory game state for the web backend.
- server:         FastAPI app serving the API and the static frontend.
- cli_play:       terminal play loop (no web).
"""
