// The page: asks the server about the game, draws the answer, and sends your moves back.
//
// Every answer is the whole game, so drawing always means "start again from what the
// server said". No rules of chess live here.

import { Board, nameOf, pictureOf } from "./board.js";

const SCORES = { white: "1-0", black: "0-1", draw: "1/2-1/2" };
const DRAWS = {
  "stalemate": "the side to move has no legal move",
  "repetition": "the same position came up three times",
  "too few pieces": "there are not enough pieces left to win",
  "fifty moves": "fifty moves went by without a capture or a pawn move",
  "move limit": "the game reached its move limit",
};

// A ring marks the network's first instinct, a disc where it settled after looking ahead. They
// also sit inside the sentences, which makes the sentences the legend.
const RING = '<i class="mark instinct"></i>';
const DISC = '<i class="mark settled"></i>';

const $ = (id) => document.getElementById(id);
const board = new Board($("board"), yourMove);
let game; // the game, as the server last described it
let lookingAt = null; // the number of the move you are looking back at, or null for the game itself

const itsTurn = () => !game.result && !game.legal.length;
// The number of the network's latest move, or -1 before its first. In JavaScript moves[-1] is
// undefined: it does not count from the end, as it does in Python.
const lastReply = () => game.moves.findLastIndex((move) => move.thinking);

// ---- Talking to the server ----

async function ask(path, body) {
  // With a body this is a POST, even when the body is an empty {}. Without one it is a GET.
  const request = body && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(`/api/games${path}`, request).catch(() => {
    throw new Error("The server is not answering. Check that it is still running, then reload.");
  });
  const answer = await response.json();
  if (response.ok) return answer;
  // The game refuses with a sentence. FastAPI refuses a value it does not accept with a list.
  const { detail } = answer;
  throw new Error(Array.isArray(detail) ? detail[0].msg : detail);
}

function report(error) {
  console.error(error);
  if (game) draw(); // go back to the last thing we know is true
  $("status").textContent = error.message;
}

// Ask the server to do something to this game. False if that went wrong, or if you started
// another game meanwhile.
async function change(action, body = {}) {
  const answer = await ask(`/${game.id}/${action}`, body).catch(report);
  if (answer?.id !== game.id) return false;
  game = answer;
  return true;
}

// ---- Playing ----

function openGame(answer) {
  game = answer;
  lookingAt = null;
  history.replaceState(null, "", `#${game.id}`); // so a reload finds the same game
  board.setUp(game.size, game.you);
  draw();
  reply();
}

async function yourMove(moves, { slide }) {
  const move = moves.length > 1 ? await promotion(moves) : moves[0];
  if (!move || !await change("move", { move })) return;
  draw({ slide });
  reply();
}

// Let the network move, if it is its turn.
async function reply() {
  if (!itsTurn() || !await change("reply")) return;
  draw({ slide: true });
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  // Feed the new printout out of the printer, one line at a time.
  $("printout").animate(
    { clipPath: ["inset(0 -2rem 100%)", "inset(0 -2rem -2rem)"] },
    { duration: 450, easing: "steps(12)" },
  );
}

// Ask what the pawn becomes. The answer is one of the moves, or nothing if you press Escape.
function promotion(moves) {
  const dialog = $("promote");
  dialog.querySelector("form").innerHTML = ["q", "r", "b", "n"].map((letter) => {
    const piece = game.you === "white" ? letter.toUpperCase() : letter;
    return `<button value="${letter}" aria-label="${nameOf(piece)}"
      style="background-image: url(${pictureOf(piece)})"></button>`;
  }).join("");
  dialog.returnValue = ""; // the button you press puts its value here
  dialog.showModal();
  return new Promise((done) => {
    // The fifth letter of a move says what the pawn becomes.
    dialog.onclose = () => done(moves.find((move) => move[4] === dialog.returnValue));
  });
}

// ---- Drawing ----

const percent = (share) => `${Math.round(share * 100)}%`;
// The network counts a loss as -1 and a win as +1. Chess players count 0 and 1, or 0% and 100%.
const points = (value) => (1 + value) / 2;

function draw({ slide = false } = {}) {
  const explained = lookingAt ?? lastReply();
  drawBoard(slide);
  drawPrintout(game.moves[explained]);
  drawSheet(explained);
  $("status").textContent = statusText();
  // Choosing a new game matters before the first move and after the last. Resigning, in between.
  const playing = game.moves.length > 0 && !game.result;
  $("new-game").open = !playing;
  $("resign").hidden = !playing;
}

function drawBoard(slide) {
  const { moves, start, legal } = game;
  if (lookingAt === null) {
    const { squares, move, check } = moves.at(-1) ?? { squares: start };
    board.draw({ position: squares, allowed: legal, last: move, check, slide });
    return;
  }
  // The position the network was looking at when it had to choose.
  const position = moves[lookingAt - 1]?.squares ?? start;
  const { options, simulations } = moves[lookingAt].thinking;
  // Without looking ahead, "settled" is only a copy of "instinct", so give it no disc.
  const ideas = contenders(options)
    .map((option) => (simulations ? option : { ...option, settled: 0 }));
  board.draw({ position, ideas });
}

function statusText() {
  if (lookingAt !== null) return `Looking back at ${game.moves[lookingAt].notation}.`;
  if (game.result) {
    const { winner, how } = game.result;
    if (!winner) return `Draw: ${DRAWS[how]}.`;
    if (how === "resignation") return "You resigned.";
    return winner === game.you ? "Checkmate. You win." : "Checkmate. It wins.";
  }
  if (itsTurn()) return "It is thinking.";
  const last = game.moves.at(-1);
  if (!last) return "Your move.";
  return `It played ${last.notation}. ${last.check ? "You are in check." : "Your move."}`;
}

function firstInstinct(options) {
  return options.reduce((best, option) => (option.instinct > best.instinct ? option : best));
}

// The moves worth showing: the one it played, its first instinct, and up to three others
// that it wanted at least a little.
function contenders(options) {
  const first = firstInstinct(options);
  const main = options.filter((option) => option.played || option === first);
  const others = options
    .filter((option) => !main.includes(option) && Math.max(option.instinct, option.settled) >= 0.05)
    .slice(0, 3);
  return [...main, ...others].sort((a, b) => b.settled - a.settled);
}

function drawPrintout(move) {
  const [verdict, reason] = move ? explain(move) : introduction();
  $("verdict").textContent = verdict;
  $("reason").innerHTML = reason;
  $("printout").classList.toggle("empty", !move);
  $("printout").classList.toggle("instinct-only", move?.thinking.simulations === 0);
  if (!move) return;

  const { options, simulations } = move.thinking;
  $("options").innerHTML = contenders(options).map((option) => {
    const { notation, instinct, settled, expects, played } = option;
    const later = simulations ? `, ${percent(settled)} after looking ahead` : "";
    // page.css turns the two shares into the places of the ring and the disc.
    return `
      <tr class="${played ? "played" : ""}" style="--instinct: ${instinct}; --settled: ${settled}">
        <th scope="row">${notation}</th>
        <td>
          <div class="shift">${RING}${DISC}</div>
          <span class="visually-hidden">${percent(instinct)} at first${later}</span>
        </td>
        <td>${expects === null ? "" : percent(points(expects))}</td>
      </tr>`;
  }).join("");
  $("look").textContent = lookingAt === null ? "Show this on the board" : "Back to the game";
}

// The headline and the sentence at the top of the printout, while there is no reply yet.
function introduction() {
  const later = game.simulations ? ` and${DISC} after looking ahead` : "";
  return ["What it was thinking", `After each reply you see which moves the network
    liked${RING} at first${later}.`];
}

// The same for a reply: how it got from its first instinct to the move it played.
function explain({ notation, thinking }) {
  const { options, simulations } = thinking;
  const first = firstInstinct(options);
  const favorite = options[0]; // they come sorted, the one it settled on most first
  const ahead = `looking ahead ${simulations} times${DISC}`;

  if (options.length === 1) {
    return ["It had no choice", `${notation} was the only legal move.`];
  }
  if (!simulations) {
    return ["It played on instinct", `You set it not to look ahead,
      so its first instinct${RING} decided.`];
  }
  if (notation.endsWith("#")) {
    return ["It saw checkmate", `After ${ahead} it found ${notation}, which ends the game.`];
  }
  if (!favorite.played) {
    return ["It skipped its favorite", `After ${ahead} it liked ${favorite.notation} best,
      but it had tried ${notation} more often and trusted that.`];
  }
  if (first.played) {
    return ["It trusted its instinct", `It liked ${notation} right away${RING}
      and after ${ahead} it still did.`];
  }
  return ["It changed its mind", `Its first instinct${RING} was ${first.notation}.
    After ${ahead} it played ${notation} instead.`];
}

// One line of the score sheet for each pair of moves. At the end of it, a bar that is white
// up to the share of the point the network gives White. Line by line, that makes a chart.
function drawSheet(explained) {
  const { size, you, opponent, moves, result } = game;
  $("game").textContent = `${size}×${size} chess`;
  $("white").textContent = you === "white" ? "you" : opponent;
  $("black").textContent = you === "black" ? "you" : opponent;
  $("result").textContent = result ? SCORES[result.winner ?? "draw"] : "";

  const rows = [];
  for (let number = 0; number < moves.length; number += 2) {
    const white = moves[number];
    const black = moves[number + 1];
    const its = white.thinking ? number : number + 1; // which of the two moves is the network's
    const thinking = moves[its]?.thinking;
    let bar = "";
    if (thinking) {
      // White's share. page.css paints the bar white up to there.
      const share = points(white.thinking ? thinking.expects : -thinking.expects);
      bar = `<span class="ahead" style="--white: ${share}">
        <span class="visually-hidden">${percent(share)} for White</span></span>`;
    }
    rows.push(`
      <li>
        <button type="button" value="${its}" ${thinking ? "" : "disabled"}
          aria-current="${its === explained}">
          <span>${number / 2 + 1}</span>
          <span class="written">${white.notation}</span>
          <span class="written">${black?.notation ?? ""}</span>
          ${bar}
        </button>
      </li>`);
  }
  // The rows are replaced, so whoever got here with the keyboard has to be put back.
  const buttons = () => [...$("moves").querySelectorAll("button")];
  const focused = buttons().indexOf(document.activeElement);
  $("moves").innerHTML = rows.join("");
  buttons()[focused]?.focus();
}

// Look back at a move, or return to the game if you were looking at it already.
function lookAt(number) {
  lookingAt = lookingAt === number ? null : number;
  draw();
  // On a phone the board may be off screen.
  document.querySelector(".playing-area").scrollIntoView({ block: "nearest", behavior: "smooth" });
}

// ---- Buttons ----

$("look").onclick = () => lookAt(lookingAt ?? lastReply());

$("moves").onclick = (event) => {
  const row = event.target.closest("button:enabled");
  if (row) lookAt(Number(row.value));
};

$("resign").onclick = async () => {
  if (!await change("resign")) return;
  lookingAt = null;
  draw();
  $("new-game").querySelector("summary").focus(); // this button is gone now, so move on to the next
};

$("setup").onsubmit = async (event) => {
  event.preventDefault();
  const choice = new FormData(event.target);
  const settings = { you: choice.get("you"), simulations: Number(choice.get("simulations")) };
  const answer = await ask("", settings).catch(report);
  if (!answer) return;
  openGame(answer);
  board.focus(); // this form folds away once the game is under way
};

// ---- First load: pick up the game in the address bar, or start a new one ----

const newGame = () => ask("", {}); // server.py fills in the usual settings
const found = location.hash ? ask(`/${location.hash.slice(1)}`).catch(newGame) : newGame();
found.then(openGame).catch(report);
