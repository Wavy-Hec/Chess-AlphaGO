// The page: asks the server about the game, draws the answer, and sends your moves back.
//
// Every answer is the whole game, so drawing always means "start again from what the
// server said". No rules of chess live here.

import { Board } from "./board.js";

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
  const request = body && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(`/api/games${path}`, request);
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.detail);
  return answer;
}

function report(error) {
  if (game) draw(); // go back to the last thing we know is true
  const offline = error instanceof TypeError; // what fetch throws when nothing answers
  $("status").textContent = offline
    ? "The server is not answering. Check that it is still running, then reload."
    : error.message;
}

function open(answer) {
  game = answer;
  lookingAt = null;
  history.replaceState(null, "", `#${game.id}`); // so a reload finds the same game
  board.setUp(game.size, game.you);
  draw();
  return reply();
}

async function yourMove(moves, { dragged = false } = {}) {
  const move = moves.length > 1 ? await promotion(moves) : moves[0];
  if (!move) return;
  try {
    game = await ask(`/${game.id}/move`, { move });
    draw({ slide: !dragged });
    await reply();
  } catch (error) {
    report(error);
  }
}

// Let the network move, if it is its turn.
async function reply() {
  if (game.result || game.legal.length) return;
  const slow = setTimeout(() => {
    $("status").textContent = "Thinking. The first move at a new setting takes a few seconds.";
  }, 1500);
  const answer = await ask(`/${game.id}/reply`, {}).finally(() => clearTimeout(slow));
  if (answer.id !== game.id) return; // you started another game in the meantime
  game = answer;
  draw({ slide: true });
}

function promotion(moves) {
  const dialog = $("promote");
  dialog.returnValue = "";
  dialog.showModal();
  return new Promise((done) => {
    // The buttons return q, r, b or n. Closing with Escape returns nothing.
    dialog.onclose = () => done(moves.find((move) => move[4] === dialog.returnValue));
  });
}

// ---- Drawing --------------------------------------------------------------------------

const percent = (share) => `${Math.round(share * 100)}%`;
const signed = (value) => (value < 0 ? "−" : "+") + Math.abs(value).toFixed(2);

function draw({ slide = false } = {}) {
  const { moves, start } = game;
  const last = moves.at(-1);
  const explained = lookingAt ?? moves.findLastIndex((move) => move.thinking);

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
    board.draw({
      position: moves[lookingAt - 1]?.squares ?? start,
      ideas: contenders(moves[lookingAt]).shown.map((option) => (simulations ? option : { ...option, settled: 0 })),
    });
  }

  $("opponent").textContent = `${game.size}×${game.size} chess against ${game.opponent}.`;
  $("status").textContent = statusText(last);
  $("resign").disabled = Boolean(game.result);
  $("new-game").open = !moves.length || Boolean(game.result);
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

function drawThinking(reply) {
  $("thinking").className = !reply ? "thinking empty" : reply.thinking.simulations ? "thinking" : "thinking instinct-only";
  if (!reply) {
    explain("Watch it think", "After each reply you see the move it wanted at first", mark("instinct"),
      " and the one it settled on after looking ahead", mark("settled"), ".");
    return;
  }
  const { notation, thinking } = reply;
  const { first, shown } = contenders(reply);

  const looked = `After looking at ${thinking.simulations} positions`;
  if (!thinking.simulations) {
    explain("It played on instinct", "You set it to move without looking ahead", mark("instinct"), ".");
  } else if (first.played) {
    explain("It trusted its first instinct", `It liked ${notation} straight away`, mark("instinct"), `. ${looked}`,
      mark("settled"), " it still did.");
  } else {
    explain("It changed its mind", "Its first instinct", mark("instinct"), ` was ${first.notation}. ${looked}`,
      mark("settled"), ` it played ${notation} instead.`);
  }

  $("options").replaceChildren(...shown.map((option) => {
    const row = document.createElement("tr");
    row.className = option.played ? "played" : "";
    row.style.setProperty("--instinct", option.instinct);
    row.style.setProperty("--settled", option.settled);
    row.innerHTML = `
      <th scope="row">${option.notation}</th>
      <td>
        <div class="shift"><i class="mark instinct"></i><i class="mark settled"></i></div>
        <span class="hidden">${percent(option.instinct)} at first, ${percent(option.settled)} after looking ahead</span>
      </td>
      <td>${option.expects === null ? "" : signed(option.expects)}</td>`;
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

// One row for each pair of moves. The bar is split where the network puts White's chances.
function drawSheet(explained) {
  $("sheet").hidden = !game.moves.length;
  const rows = [];
  for (let number = 0; number < game.moves.length; number += 2) {
    const [white, black] = [game.moves[number], game.moves[number + 1]];
    const reply = white.thinking ? number : number + 1; // which of the two the network played
    const thinking = game.moves[reply]?.thinking;
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = !thinking;
    button.onclick = () => lookAt(reply);
    if (reply === explained) button.setAttribute("aria-current", "true");
    button.innerHTML = `
      <span>${number / 2 + 1}</span><span>${white.notation}</span><span>${black?.notation ?? ""}</span>`;
    if (thinking) {
      // Its own expectation runs from -1 to +1. White's share runs from 0 to 1.
      const share = (1 + (white.thinking ? thinking.expects : -thinking.expects)) / 2;
      button.innerHTML += `
        <span class="ahead" style="--white: ${share}"><span class="hidden">White ${percent(share)}</span></span>`;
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
  $("board").scrollIntoView({ block: "nearest", behavior: "smooth" }); // on a phone it may be off screen
}

// ---- Buttons --------------------------------------------------------------------------

$("look").onclick = () => lookAt(lookingAt ?? game.moves.findLastIndex((move) => move.thinking));

$("resign").onclick = async () => {
  try {
    game = await ask(`/${game.id}/resign`, {});
    lookingAt = null;
    draw();
  } catch (error) {
    report(error);
  }
};

$("setup").onsubmit = (event) => {
  event.preventDefault();
  const choice = new FormData(event.target);
  ask("", { you: choice.get("you"), simulations: Number(choice.get("simulations")) }).then(open).catch(report);
};

// ---- First load: pick up the game in the address bar, or start a new one ---------------

const newGame = () => ask("", { you: "white", simulations: 128 });
const found = location.hash ? ask(`/${location.hash.slice(1)}`).catch(newGame) : newGame();
found.then(open).catch(report);
