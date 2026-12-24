// The page: asks the server about the game, draws the answer, and sends your moves back.
//
// Every answer is the whole game, so drawing always means "start again from what the
// server said". No rules of chess live here.

import { Board, nameOf, pictureOf } from "./board.js";

const DRAWS = {
  "stalemate": "the side to move has no legal move",
  "repetition": "the same position came up three times",
  "too few pieces": "there are not enough pieces left to win",
  "fifty moves": "fifty moves went by without a capture or a pawn move",
  "move limit": "the game reached its move limit",
};

const $ = (id) => document.getElementById(id);
const board = new Board($("board"), yourMove);
let game; // the game, as the server last described it
let lookingAt = null; // the number of the move you are looking back at, or null for the game itself

// ---- Talking to the server ------------------------------------------------------------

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
  // The game's own refusals are a sentence. FastAPI's, for a value it does not accept, are a list.
  if (!response.ok) throw new Error(Array.isArray(answer.detail) ? answer.detail[0].msg : answer.detail);
  return answer;
}

function report(error) {
  console.error(error);
  if (game) draw(); // go back to the last thing we know is true
  $("status").textContent = error.message;
}

function open(answer) {
  game = answer;
  lookingAt = null;
  history.replaceState(null, "", `#${game.id}`); // so a reload finds the same game
  board.setUp(game.size, game.you);
  draw();
  return reply();
}

// Ask the server to do something to this game. False if you started another game meanwhile.
async function change(action, body = {}) {
  const answer = await ask(`/${game.id}/${action}`, body);
  if (answer.id !== game.id) return false;
  game = answer;
  return true;
}

async function yourMove(moves, { dragged = false } = {}) {
  const move = moves.length > 1 ? await promotion(moves) : moves[0];
  if (!move) return;
  try {
    if (!await change("move", { move })) return;
    draw({ slide: !dragged });
    await reply();
  } catch (error) {
    report(error);
  }
}

// Let the network move, if it is its turn.
async function reply() {
  if (game.result || game.legal.length || !await change("reply")) return;
  draw({ slide: true });
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  // Feed the new printout out of the printer, one line at a time.
  $("thinking").animate([{ clipPath: "inset(0 -2rem 100%)" }, { clipPath: "inset(0 -2rem -2rem)" }], {
    duration: 450,
    easing: "steps(12)",
  });
}

function promotion(moves) {
  const dialog = $("promote");
  // The last letter of each move says what the pawn becomes: q, r, b or n.
  dialog.firstElementChild.replaceChildren(...["q", "r", "b", "n"].map((letter) => {
    const piece = game.you === "white" ? letter.toUpperCase() : letter;
    const button = document.createElement("button");
    button.value = letter;
    button.setAttribute("aria-label", nameOf(piece));
    button.style.backgroundImage = `url("${pictureOf(piece)}")`;
    return button;
  }));
  dialog.returnValue = "";
  dialog.showModal();
  return new Promise((done) => {
    dialog.onclose = () => done(moves.find((move) => move[4] === dialog.returnValue)); // none if you press Escape
  });
}

// ---- Drawing --------------------------------------------------------------------------

const percent = (share) => `${Math.round(share * 100)}%`;
// The network counts a loss as -1 and a win as +1. Chess players count 0 and 1, or 0% and 100%.
const points = (value) => (1 + value) / 2;

// The number of the network's latest move, or -1 before its first. In JavaScript moves[-1] is
// undefined: it does not count from the end, as it does in Python.
const lastReply = () => game.moves.findLastIndex((move) => move.thinking);

function draw({ slide = false } = {}) {
  const { moves, start } = game;
  const last = moves.at(-1);
  const explained = lookingAt ?? lastReply();

  if (lookingAt === null) {
    board.draw({
      position: last?.squares ?? start,
      allowed: game.legal,
      last: last?.move,
      check: last?.check,
      slide: slide && last?.move,
    });
  } else {
    // The position the network was looking at when it had to choose.
    const { simulations } = moves[lookingAt].thinking;
    // Without looking ahead, "settled" is only a copy of "instinct", so give it no disc.
    const ideas = contenders(moves[lookingAt]).shown.map((option) => (simulations ? option : { ...option, settled: 0 }));
    board.draw({ position: moves[lookingAt - 1]?.squares ?? start, ideas });
  }

  $("game").textContent = `${game.size}×${game.size} chess`;
  $("white").textContent = game.you === "white" ? "you" : game.opponent;
  $("black").textContent = game.you === "white" ? game.opponent : "you";
  $("result").textContent = game.result ? { white: "1-0", black: "0-1" }[game.result.winner] ?? "1/2-1/2" : "";
  $("status").textContent = statusText(last);
  // Choosing a new game matters before the first move and after the last. Resigning, in between.
  const playing = moves.length > 0 && !game.result;
  $("new-game").open = !playing;
  $("resign").hidden = !playing;
  drawThinking(moves[explained]);
  drawSheet(explained);
}

function statusText(last) {
  if (lookingAt !== null) return `Looking back at ${game.moves[lookingAt].notation}.`;
  if (game.result) {
    const { winner, how } = game.result;
    if (!winner) return `Draw: ${DRAWS[how]}.`;
    if (how === "resignation") return "You resigned.";
    return winner === game.you ? "Checkmate. You win." : "Checkmate. The network wins.";
  }
  if (!game.legal.length) return "It is thinking.";
  if (!last) return "Your move.";
  return `It played ${last.notation}. ${last.check ? "You are in check." : "Your move."}`;
}

// The moves worth showing: the one it played, its first instinct, and up to three others
// that it wanted at least a little.
function contenders({ thinking }) {
  const first = thinking.options.reduce((best, option) => (option.instinct > best.instinct ? option : best));
  const main = thinking.options.filter((option) => option.played || option === first);
  const others = thinking.options
    .filter((option) => !main.includes(option) && Math.max(option.instinct, option.settled) >= 0.05)
    .slice(0, 3);
  const shown = [...main, ...others].sort((a, b) => b.settled - a.settled);
  return { first, shown };
}

function drawThinking(move) {
  $("thinking").className = !move ? "printout empty" : move.thinking.simulations ? "printout" : "printout instinct-only";
  if (!move) {
    explain("Watch it think", "After each reply you see how keen it was on each move. A ring", mark("instinct"),
      " shows its first instinct", ...(game.simulations
        ? [" and a disc", mark("settled"), " where it settled after looking ahead."] : ["."]));
    return;
  }
  const { notation, thinking } = move;
  const { first, shown } = contenders(move);
  const favourite = thinking.options[0]; // they come sorted, the one it settled on most first

  const ahead = `looking ahead ${thinking.simulations} times`;
  if (thinking.options.length === 1) {
    explain("It had no choice", `${notation} was the only legal move.`);
  } else if (!thinking.simulations) {
    explain("It played on instinct", "Its instinct", mark("instinct"), " decided, as you set it not to look ahead.");
  } else if (notation.endsWith("#")) {
    explain("It saw checkmate", `After ${ahead}`, mark("settled"), ` it found ${notation}, which ends the game.`);
  } else if (!favourite.played) {
    explain("It played safe", `After ${ahead}`, mark("settled"), ` it liked ${favourite.notation} best, but it had tried `,
      `${notation} more often and trusted that.`);
  } else if (first.played) {
    explain("It trusted its first instinct", `It liked ${notation} straight away`, mark("instinct"),
      ` and after ${ahead}`, mark("settled"), " it still did.");
  } else {
    explain("It changed its mind", "Its first instinct", mark("instinct"), ` was ${first.notation}. After ${ahead}`,
      mark("settled"), ` it played ${notation} instead.`);
  }

  $("options").replaceChildren(...shown.map((option) => {
    const row = document.createElement("tr");
    row.className = option.played ? "played" : "";
    // page.css turns these two shares into the places of the ring and the disc.
    row.style.setProperty("--instinct", option.instinct);
    row.style.setProperty("--settled", option.settled);
    row.innerHTML = `
      <th scope="row">${option.notation}</th>
      <td>
        <div class="shift"><i class="mark instinct"></i><i class="mark settled"></i></div>
        <span class="hidden">${percent(option.instinct)} at first${
          thinking.simulations ? `, ${percent(option.settled)} after looking ahead` : ""}</span>
      </td>
      <td>${option.expects === null ? "" : percent(points(option.expects))}</td>`;
    return row;
  }));
  $("look").textContent = lookingAt === null ? "Show this on the board" : "Back to the game";
}

function explain(verdict, ...reason) {
  $("verdict").textContent = verdict;
  $("reason").replaceChildren(...reason);
}

// The ring and the disc sit inside the sentence, which makes the sentence the legend.
function mark(kind) {
  const icon = document.createElement("i");
  icon.className = `mark ${kind}`;
  return icon;
}

// One line of the score sheet for each pair of moves. At the end of it, a bar that is white
// up to the share of the point the network gives White. Line by line, that makes a chart.
function drawSheet(explained) {
  const rows = [];
  for (let number = 0; number < game.moves.length; number += 2) {
    const [white, black] = [game.moves[number], game.moves[number + 1]];
    const its = white.thinking ? number : number + 1; // which of the two moves is the network's
    const thinking = game.moves[its]?.thinking;
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = !thinking;
    button.onclick = () => lookAt(its);
    if (its === explained) button.setAttribute("aria-current", "true");
    button.innerHTML = `
      <span>${number / 2 + 1}</span>
      <span class="written">${white.notation}</span>
      <span class="written">${black?.notation ?? ""}</span>`;
    if (thinking) {
      // White's share. page.css paints the bar white up to there.
      const share = points(white.thinking ? thinking.expects : -thinking.expects);
      button.insertAdjacentHTML("beforeend",
        `<span class="ahead" style="--white: ${share}"><span class="hidden">${percent(share)} for White</span></span>`);
    }
    const row = document.createElement("li");
    row.append(button);
    rows.push(row);
  }
  // The rows are replaced, so whoever got here with the keyboard has to be put back.
  const focused = [...$("moves").children].findIndex((row) => row.contains(document.activeElement));
  $("moves").replaceChildren(...rows);
  if (focused >= 0) rows[focused].firstChild.focus();
}

function lookAt(number) {
  lookingAt = lookingAt === number ? null : number;
  draw();
  // On a phone the board may be off screen.
  $("board").parentElement.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

// ---- Buttons --------------------------------------------------------------------------

$("look").onclick = () => lookAt(lookingAt ?? lastReply());

$("resign").onclick = async () => {
  try {
    if (!await change("resign")) return;
    lookingAt = null;
    draw();
    $("new-game").firstElementChild.focus(); // this button is gone now, so move on to the next
  } catch (error) {
    report(error);
  }
};

$("setup").onsubmit = (event) => {
  event.preventDefault();
  const choice = new FormData(event.target);
  ask("", { you: choice.get("you"), simulations: Number(choice.get("simulations")) })
    .then((answer) => {
      const underWay = open(answer);
      board.focus(); // this form folds away once the game is under way
      return underWay;
    })
    .catch(report);
};

// ---- First load: pick up the game in the address bar, or start a new one ---------------

const newGame = () => ask("", {}); // server.py fills in the usual settings
const found = location.hash ? ask(`/${location.hash.slice(1)}`).catch(newGame) : newGame();
found.then(open).catch(report);
