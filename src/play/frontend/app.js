/* Frontend for Chess-AlphaGO.
 *
 * Contract with the backend: send moves as UCI ("e2e4", "e7e8q"), render whatever
 * FEN the backend returns. The pgx backend is the single source of truth for
 * legality and game-over; chess.js is used only for instant client-side UX
 * (draggable board, snapback on locally-illegal drops). After every backend
 * response we re-load the returned FEN so we never drift out of sync.
 */

const PIECE_THEME = 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png';

let board = null;
let game = new Chess();
let gameId = null;
let humanColor = 'white';
let busy = false;

const $status = document.getElementById('status');
const $moves = document.getElementById('moves');

function setStatus(text, cls) {
  $status.textContent = text;
  $status.className = 'status' + (cls ? ' ' + cls : '');
}

function squareClass(sq) { return 'square-' + sq; }

function clearHighlights() {
  document.querySelectorAll('.highlight-square').forEach(el =>
    el.classList.remove('highlight-square'));
}

function highlightMove(uci) {
  clearHighlights();
  if (!uci || uci.length < 4) return;
  const from = uci.slice(0, 2), to = uci.slice(2, 4);
  [from, to].forEach(sq => {
    const el = document.querySelector('.' + squareClass(sq));
    if (el) el.classList.add('highlight-square');
  });
}

function describeStatus(data) {
  switch (data.status) {
    case 'human_win': setStatus('Checkmate — you win! 🎉', 'win'); break;
    case 'agent_win': setStatus('Checkmate — the agent wins.', 'lose'); break;
    case 'stalemate': setStatus('Stalemate — draw.', 'draw'); break;
    case 'draw': setStatus('Draw.', 'draw'); break;
    default:
      setStatus(data.turn === 'human' ? 'Your move.' : 'Agent thinking…');
  }
}

function renderMoves(history) {
  if (!history || !history.length) { $moves.textContent = ''; return; }
  const out = [];
  for (let i = 0; i < history.length; i += 2) {
    const n = i / 2 + 1;
    const w = history[i] || '';
    const b = history[i + 1] || '';
    out.push(`${n}. ${w} ${b}`);
  }
  $moves.textContent = out.join('  ');
}

function applyState(data) {
  game.load(data.fen);
  board.position(data.fen);
  highlightMove(data.last_agent_move);
  renderMoves(data.history);
  describeStatus(data);
}

async function newGame() {
  humanColor = document.getElementById('color').value;
  const sims = parseInt(document.getElementById('sims').value, 10);
  setStatus('Starting…');
  busy = true;
  try {
    const res = await fetch('/api/new_game', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ human_color: humanColor, num_simulations: sims }),
    });
    const data = await res.json();
    gameId = data.game_id;
    board.orientation(humanColor);
    applyState(data);
  } catch (e) {
    setStatus('Failed to start game: ' + e);
  }
  busy = false;
}

function onDragStart(source, piece) {
  if (busy || !gameId || game.game_over()) return false;
  const turnColor = game.turn() === 'w' ? 'white' : 'black';
  if (turnColor !== humanColor) return false;
  // Only allow dragging your own color.
  if ((humanColor === 'white' && piece.search(/^b/) !== -1) ||
      (humanColor === 'black' && piece.search(/^w/) !== -1)) return false;
  return true;
}

function onDrop(source, target) {
  // Validate locally for snappy UX (auto-queen on promotion); backend re-checks.
  const move = game.move({ from: source, to: target, promotion: 'q' });
  if (move === null) return 'snapback';
  const uci = move.from + move.to + (move.promotion || '');
  game.undo(); // backend is authoritative; revert local until it responds
  submitMove(uci);
}

function onSnapEnd() { board.position(game.fen()); }

async function submitMove(uci) {
  busy = true;
  setStatus('Agent thinking…');
  try {
    const res = await fetch('/api/move/' + gameId, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ uci }),
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      // Re-sync to the authoritative position and report.
      if (data.fen) { game.load(data.fen); board.position(data.fen); }
      setStatus('Move rejected: ' + (data.error || res.status));
      busy = false;
      return;
    }
    applyState(data);
  } catch (e) {
    setStatus('Error: ' + e);
    if (gameId) board.position(game.fen());
  }
  busy = false;
}

async function resign() {
  if (!gameId) return;
  const res = await fetch('/api/resign/' + gameId, { method: 'POST' });
  applyState(await res.json());
}

document.addEventListener('DOMContentLoaded', () => {
  board = Chessboard('board', {
    draggable: true,
    pieceTheme: PIECE_THEME,
    position: 'start',
    onDragStart,
    onDrop,
    onSnapEnd,
  });
  document.getElementById('newGameBtn').addEventListener('click', newGame);
  document.getElementById('resignBtn').addEventListener('click', resign);
  window.addEventListener('resize', () => board && board.resize());
});
