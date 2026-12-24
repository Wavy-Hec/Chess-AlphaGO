// The board: draws a position, and turns clicks, drags and key presses into moves.
//
// It does not know the rules. The page gives it the list of allowed moves, each written as
// "b1c3", or "a4a5q" when a pawn becomes a queen, and you can only choose from that list.

const NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };

// "K" is the white king, "k" the black one.
export function nameOf(piece) {
  const color = piece === piece.toUpperCase() ? "white" : "black";
  return `${color} ${NAMES[piece.toLowerCase()]}`;
}

export function pictureOf(piece) {
  return `pictures/${nameOf(piece).replace(" ", "-")}.webp`;
}

// The two squares of a move. A promotion has a fifth letter, which is left out.
function squaresOf(move) {
  return [move.slice(0, 2), move.slice(2, 4)];
}

export class Board {
  // onMove(moves, { slide }) is called when you move. moves holds one move, or all four when a
  // pawn promotes. slide is false after a drag, because then the piece is there already.
  constructor(element, onMove) {
    this.element = element;
    this.onMove = onMove;
    this.allowed = [];
    this.picked = null; // the square you have picked a piece up from

    element.addEventListener("click", (event) => {
      const square = event.target.closest(".square");
      if (square) this.choose(square.dataset.square);
    });
    element.addEventListener("pointerdown", (event) => this.drag(event));
    element.addEventListener("keydown", (event) => {
      if (event.key === "Escape") this.pick(null);
      else this.walk(event);
    });
    // Tab stops at the board only once, on the square you were at last.
    element.addEventListener("focusin", (event) => {
      element.querySelector("[tabindex='0']").tabIndex = -1;
      event.target.tabIndex = 0;
    });
  }

  // Lay out the squares, with your side at the bottom.
  setUp(size, bottom) {
    if (this.size === size && this.bottom === bottom) return;
    this.size = size;
    this.bottom = bottom;
    const files = [..."abcdefgh".slice(0, size)];
    const ranks = files.map((_, i) => size - i);
    if (bottom === "black") {
      files.reverse();
      ranks.reverse();
    }

    const names = ranks.flatMap((rank) => files.map((file) => file + rank));
    const button = (name) =>
      `<button type="button" class="square" data-square="${name}" tabindex="-1"></button>`;
    const label = (text) => `<span>${text}</span>`;
    this.element.innerHTML = `
      ${names.map(button).join("")}
      <svg class="ideas" viewBox="0 0 ${size} ${size}" preserveAspectRatio="none"></svg>
      <div class="ranks" aria-hidden="true">${ranks.map(label).join("")}</div>
      <div class="files" aria-hidden="true">${files.map(label).join("")}</div>`;
    this.element.dataset.size = size; // picks the picture of the board
    document.documentElement.style.setProperty("--size", size);

    this.ideas = this.element.querySelector(".ideas");
    // From "a1" to its button, in reading order.
    this.squares = new Map(names.map((name, i) => [name, this.element.children[i]]));
    this.squares.get(files[0] + ranks.at(-1)).tabIndex = 0;
  }

  // position: {"a1": "R", ...}   last: the move to highlight   slide: whether to animate it
  draw({ position, allowed = [], last = "", check, slide = false, ideas = [] }) {
    const [from, to] = squaresOf(last);
    for (const [name, square] of this.squares) {
      const piece = position[name] ?? "";
      if (square.dataset.piece !== piece) {
        square.dataset.piece = piece;
        // No alt text: the square's label already says which piece it is.
        square.innerHTML = piece ? `<img class="piece" src="${pictureOf(piece)}" alt="">` : "";
      }
      square.classList.toggle("last", name === from || name === to);
      square.classList.toggle("check", name === check);
    }
    this.allowed = allowed;
    this.pick(null);
    if (slide) this.slide(last);
    this.drawIdeas(ideas);
  }

  // Pick up the piece on this square, or put it back down with null. Then show which pieces
  // can move, and where the one you picked up can go.
  pick(picked) {
    this.picked = picked;
    for (const [name, square] of this.squares) {
      const { piece } = square.dataset;
      const target = this.movesTo(name).length > 0;
      square.classList.toggle("movable", this.canMove(name));
      square.classList.toggle("picked", name === picked);
      square.classList.toggle("target", target);

      // For screen readers, for example "c3, empty, you can go here".
      let label = `${name}, ${piece ? nameOf(piece) : "empty"}`;
      if (name === picked) label += ", picked up";
      if (target) label += ", you can go here";
      square.setAttribute("aria-label", label);
    }
  }

  canMove(name) {
    return this.allowed.some((move) => move.startsWith(name));
  }

  // The moves that take the piece you picked up to this square.
  movesTo(name) {
    return this.picked ? this.allowed.filter((move) => move.startsWith(this.picked + name)) : [];
  }

  // A click or Enter: the first picks a piece up, the second puts it down.
  choose(name) {
    const moves = this.movesTo(name);
    this.pick(this.canMove(name) && name !== this.picked ? name : null);
    if (moves.length) this.onMove(moves, { slide: true });
  }

  drag(down) {
    const square = down.target.closest(".movable");
    if (!square || down.button !== 0 || !down.isPrimary) return; // one finger, or the left button
    const piece = square.firstChild;
    let held = false;

    const follow = (event) => {
      if (event.pointerId !== down.pointerId) return; // another finger
      const x = event.clientX - down.clientX;
      const y = event.clientY - down.clientY;
      if (!held) {
        if (Math.hypot(x, y) < 6) return; // still just a click
        held = true;
        this.pick(square.dataset.square);
        piece.classList.add("held");
      }
      piece.style.translate = `${x}px ${y}px`;
    };
    const drop = (event) => {
      if (event.pointerId !== down.pointerId) return;
      removeEventListener("pointermove", follow);
      removeEventListener("pointerup", drop);
      removeEventListener("pointercancel", drop);
      if (!held) return;
      piece.classList.remove("held");
      piece.style.translate = "";
      const under = document.elementFromPoint(event.clientX, event.clientY)?.closest(".square");
      const moves = under && event.type === "pointerup" ? this.movesTo(under.dataset.square) : [];
      this.pick(null);
      if (moves.length) this.onMove(moves, { slide: false });
    };
    addEventListener("pointermove", follow);
    addEventListener("pointerup", drop);
    addEventListener("pointercancel", drop);
  }

  // Arrow keys walk around the board, from the end of one row on to the next.
  walk(event) {
    const steps = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -this.size, ArrowDown: this.size };
    const step = steps[event.key];
    if (!step) return; // some other key
    const squares = [...this.squares.values()];
    const next = squares[squares.indexOf(event.target) + step];
    if (!next) return; // past the first or the last square
    event.preventDefault(); // or the page scrolls as well
    next.focus();
  }

  focus() {
    this.element.querySelector("[tabindex='0']").focus();
  }

  slide(move) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const [from, to] = squaresOf(move).map((name) => this.squares.get(name));
    const start = `${from.offsetLeft - to.offsetLeft}px ${from.offsetTop - to.offsetTop}px`;
    to.firstChild.animate({ translate: [start, "0 0"] }, { duration: 260, easing: "ease-in-out" });
  }

  // Where a square's center is, counted in squares from the top left corner.
  center(name) {
    const index = [...this.squares.keys()].indexOf(name);
    return [(index % this.size) + 0.5, Math.floor(index / this.size) + 0.5];
  }

  // Moves the network considered, each a line with two marks near its end: a ring sized
  // by its first instinct and a disc sized by how it felt after looking ahead.
  drawIdeas(ideas) {
    const radius = (share) => 0.24 * Math.sqrt(share); // so the area shows the share
    this.ideas.innerHTML = ideas.map(({ move, instinct, settled, played }) => {
      const [from, to] = squaresOf(move);
      const [x1, y1] = this.center(from);
      const [x2, y2] = this.center(to);
      // Stop short of the center, so moves to the same square keep their marks apart.
      const short = 0.4 / Math.hypot(x2 - x1, y2 - y1);
      const x = x2 - (x2 - x1) * short;
      const y = y2 - (y2 - y1) * short;
      return `
        <g class="idea ${played ? "played" : ""}">
          <line x1="${x1}" y1="${y1}" x2="${x}" y2="${y}"/>
          <circle class="settled" cx="${x}" cy="${y}" r="${radius(settled)}"/>
          <circle class="instinct" cx="${x}" cy="${y}" r="${radius(instinct)}"/>
        </g>`;
    }).join("");
  }
}
