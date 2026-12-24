// The board: draws a position, and turns clicks, drags and key presses into moves.
//
// It does not know the rules. The page hands it the list of allowed moves, each written
// as "b1c3", and everything here is a question about that list.

const NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };

// "K" is the white king, "k" the black one.
export const nameOf = (letter) => `${letter === letter.toUpperCase() ? "white" : "black"} ${NAMES[letter.toLowerCase()]}`;
export const pictureOf = (letter) => `pictures/${nameOf(letter).replace(" ", "-")}.webp`;

function pieceImage(letter) {
  const image = new Image();
  image.className = "piece";
  image.src = pictureOf(letter);
  image.alt = ""; // the square's label already says which piece it is
  image.draggable = false;
  return image;
}

// Make an SVG element: drawing("circle", { r: 1 }) is <circle r="1">.
function drawing(tag, attributes, children = []) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

// The numbers down the side of the frame, or the letters along the bottom.
function edge(name, labels) {
  const strip = document.createElement("div");
  strip.className = name;
  strip.ariaHidden = "true";
  strip.append(...labels.map((label) => Object.assign(document.createElement("span"), { textContent: label })));
  return strip;
}

export class Board {
  constructor(element, onMove) {
    this.element = element;
    this.onMove = onMove; // called with a list: the one move chosen, or all four when a pawn promotes
    this.allowed = [];
    this.picked = null; // the square you have picked a piece up from

    element.addEventListener("click", (event) => {
      const square = event.target.closest("[data-square]");
      if (square) this.choose(square.dataset.square);
    });
    element.addEventListener("pointerdown", (event) => this.drag(event));
    element.addEventListener("keydown", (event) => this.walk(event));
    // Tab stops at the board only once, on the square you were at last.
    element.addEventListener("focusin", (event) => {
      for (const square of this.squares.values()) square.tabIndex = square === event.target ? 0 : -1;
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

    this.squares = new Map(); // "a1" -> its button, in reading order
    for (const rank of ranks) {
      for (const file of files) {
        const square = document.createElement("button");
        square.type = "button";
        square.className = "square";
        square.dataset.square = file + rank;
        square.tabIndex = -1;
        this.squares.set(file + rank, square);
      }
    }
    this.squares.get(files[0] + ranks.at(-1)).tabIndex = 0;

    this.ideas = drawing("svg", { class: "ideas", viewBox: `0 0 ${size} ${size}`, preserveAspectRatio: "none" });
    document.documentElement.style.setProperty("--size", size);
    this.element.dataset.size = size; // picks the picture of the board
    this.element.replaceChildren(...this.squares.values(), this.ideas, edge("ranks", ranks), edge("files", files));
  }

  // position: {"a1": "R", ...}   last: the move to highlight   slide: a move to animate
  draw({ position, allowed = [], last = "", check = null, slide = null, ideas = [] }) {
    this.allowed = allowed;
    this.picked = null;
    for (const [name, square] of this.squares) {
      const piece = position[name] ?? "";
      if (square.dataset.piece !== piece) {
        square.dataset.piece = piece;
        square.replaceChildren(...(piece ? [pieceImage(piece)] : []));
      }
      square.classList.toggle("last", last.slice(0, 2) === name || last.slice(2, 4) === name);
      square.classList.toggle("check", name === check);
    }
    this.mark();
    if (slide) this.slide(slide);
    this.drawIdeas(ideas);
  }

  // Show which pieces can move, and where the one you picked up can go.
  mark() {
    for (const [name, square] of this.squares) {
      const { piece } = square.dataset;
      const picked = name === this.picked;
      const target = this.movesTo(name).length > 0;
      square.classList.toggle("movable", this.allowed.some((move) => move.startsWith(name)));
      square.classList.toggle("picked", picked);
      square.classList.toggle("target", target);
      // For screen readers, for example "c3, empty, you can go here".
      const note = picked ? ", picked up" : target ? ", you can go here" : "";
      square.setAttribute("aria-label", `${name}, ${piece ? nameOf(piece) : "empty"}${note}`);
    }
  }

  focus() {
    this.element.querySelector("[tabindex='0']")?.focus();
  }

  movesTo(name) {
    return this.picked ? this.allowed.filter((move) => move.startsWith(this.picked + name)) : [];
  }

  // A click or Enter: the first picks a piece up, the second puts it down.
  choose(name) {
    const moves = this.movesTo(name);
    const movable = this.allowed.some((move) => move.startsWith(name));
    this.picked = movable && name !== this.picked ? name : null;
    this.mark();
    if (moves.length) this.onMove(moves);
  }

  drag(down) {
    const square = down.target.closest(".movable");
    if (!square || down.button !== 0 || !down.isPrimary) return; // one finger, or the left button
    const piece = square.firstChild;
    let held = false;

    const follow = (event) => {
      if (event.pointerId !== down.pointerId) return; // another finger
      const [x, y] = [event.clientX - down.clientX, event.clientY - down.clientY];
      if (!held && Math.hypot(x, y) < 6) return; // still just a click
      if (!held) {
        held = true;
        this.picked = square.dataset.square;
        this.mark();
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
      const under = document.elementFromPoint(event.clientX, event.clientY)?.closest("[data-square]");
      const moves = under && event.type === "pointerup" ? this.movesTo(under.dataset.square) : [];
      this.picked = null;
      this.mark();
      if (moves.length) this.onMove(moves, { dragged: true });
    };
    addEventListener("pointermove", follow);
    addEventListener("pointerup", drop);
    addEventListener("pointercancel", drop);
  }

  // Arrow keys walk around the board, from the end of one row on to the next. Escape puts a
  // piece back down.
  walk(event) {
    if (event.key === "Escape") {
      this.picked = null;
      this.mark();
    }
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -this.size, ArrowDown: this.size }[event.key];
    if (!step) return; // some other key
    const squares = [...this.squares.values()];
    const next = squares[squares.indexOf(event.target) + step];
    if (!next) return; // past the first or the last square
    event.preventDefault();
    next.focus();
  }

  // Where a square's centre is, counted in squares from the top left corner.
  centre(name) {
    const index = [...this.squares.keys()].indexOf(name);
    return [(index % this.size) + 0.5, Math.floor(index / this.size) + 0.5];
  }

  slide(move) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const from = this.squares.get(move.slice(0, 2));
    const to = this.squares.get(move.slice(2, 4));
    const start = `${from.offsetLeft - to.offsetLeft}px ${from.offsetTop - to.offsetTop}px`;
    to.firstChild.animate([{ translate: start }, { translate: "0 0" }], { duration: 260, easing: "ease-in-out" });
  }

  // Moves the network considered, each a line with two marks near its end: a ring sized
  // by its first instinct and a disc sized by how it felt after looking ahead.
  drawIdeas(ideas) {
    this.ideas.replaceChildren(...ideas.map(({ move, instinct, settled, played }) => {
      const [x1, y1] = this.centre(move.slice(0, 2));
      const [x2, y2] = this.centre(move.slice(2, 4));
      // Stop short of the centre, so moves to the same square keep their marks apart.
      const short = 0.4 / Math.hypot(x2 - x1, y2 - y1);
      const [cx, cy] = [x2 - (x2 - x1) * short, y2 - (y2 - y1) * short];
      const size = (share) => 0.24 * Math.sqrt(share); // so the area shows the share
      return drawing("g", { class: played ? "idea played" : "idea" }, [
        drawing("line", { x1, y1, x2: cx, y2: cy }),
        drawing("circle", { class: "settled", cx, cy, r: size(settled) }),
        drawing("circle", { class: "instinct", cx, cy, r: size(instinct) }),
      ]);
    }));
  }
}
