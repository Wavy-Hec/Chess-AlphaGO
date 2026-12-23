// The board: draws a position, and turns clicks, drags and key presses into moves.
//
// It does not know the rules. The page hands it the list of allowed moves, each written
// as "b1c3", and everything here is a question about that list.

const NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };

const colorOf = (letter) => (letter === letter.toUpperCase() ? "white" : "black");

// Make an SVG element: drawing("circle", { r: 1 }) is <circle r="1">.
function drawing(tag, attributes, children = []) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

const pieceImage = (letter) => drawing("svg", { class: `piece ${colorOf(letter)}`, viewBox: "0 0 100 100" }, [
  drawing("use", { href: `pieces.svg#${NAMES[letter.toLowerCase()]}` }),
]);

export class Board {
  constructor(element, onMove) {
    this.element = element;
    this.onMove = onMove; // called with the chosen move, or all four when a pawn promotes
    this.allowed = [];
    this.picked = null; // the square you have picked a piece up from

    element.addEventListener("click", (event) => {
      const square = event.target.closest("[data-square]");
      if (square) this.choose(square.dataset.square);
    });
    element.addEventListener("pointerdown", (event) => this.drag(event));
    element.addEventListener("keydown", (event) => this.walk(event));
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
        square.dataset.square = file + rank;
        const dark = (file.charCodeAt(0) + rank) % 2 === 0; // a1 is dark
        square.className = dark ? "square dark" : "square light";
        if (file === files[0]) square.dataset.rank = rank; // labels for the board's edge
        if (rank === ranks.at(-1)) square.dataset.file = file;
        square.tabIndex = -1;
        this.squares.set(file + rank, square);
      }
    }
    this.squares.get(files[0] + ranks.at(-1)).tabIndex = 0;

    this.ideas = drawing("svg", { class: "ideas", viewBox: `0 0 ${size} ${size}` });
    this.element.style.setProperty("--size", size);
    this.element.replaceChildren(...this.squares.values(), this.ideas);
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
      const contents = piece ? `${colorOf(piece)} ${NAMES[piece.toLowerCase()]}` : "empty";
      square.setAttribute("aria-label", `${name}, ${contents}`);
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
      square.classList.toggle("movable", this.allowed.some((move) => move.startsWith(name)));
      square.classList.toggle("picked", name === this.picked);
      square.classList.toggle("target", this.movesTo(name).length > 0);
    }
  }

  movesTo(name) {
    return this.picked ? this.allowed.filter((move) => move.startsWith(this.picked + name)) : [];
  }

  // A click or Enter: the first picks a piece up, the second puts it down.
  choose(name) {
    const moves = this.movesTo(name);
    const movable = this.allowed.some((move) => move.startsWith(name));
    this.picked = movable && !moves.length && name !== this.picked ? name : null;
    this.mark();
    if (moves.length) this.onMove(moves);
  }

  drag(down) {
    const square = down.target.closest(".movable");
    if (!square || down.button !== 0) return;
    const piece = square.firstChild;
    let held = false;

    const follow = (event) => {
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

  // Arrow keys walk around the board, so Tab only has to stop here once.
  walk(event) {
    const steps = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -this.size, ArrowDown: this.size };
    const squares = [...this.squares.values()];
    const here = squares.indexOf(event.target);
    const next = squares[here + steps[event.key]];
    if (event.key === "Escape") this.choose(this.picked);
    if (!next) return;
    event.preventDefault();
    event.target.tabIndex = -1;
    next.tabIndex = 0;
    next.focus();
  }

  // Where a square's centre is, counted in squares from the top left corner.
  centre(name) {
    const index = [...this.squares.keys()].indexOf(name);
    return [(index % this.size) + 0.5, Math.floor(index / this.size) + 0.5];
  }

  slide(move) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const [fromX, fromY] = this.centre(move.slice(0, 2));
    const [toX, toY] = this.centre(move.slice(2, 4));
    const step = 100; // a piece fills its square, so one square is 100% of its own width
    this.squares.get(move.slice(2, 4)).firstChild.animate(
      [{ translate: `${(fromX - toX) * step}% ${(fromY - toY) * step}%` }, { translate: "0 0" }],
      { duration: 180, easing: "ease-out" },
    );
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
      const size = (share) => 0.3 * Math.sqrt(share); // so the area shows the share
      return drawing("g", { class: played ? "idea played" : "idea" }, [
        drawing("line", { x1, y1, x2: cx, y2: cy }),
        drawing("circle", { class: "settled", cx, cy, r: size(settled) }),
        drawing("circle", { class: "instinct", cx, cy, r: size(instinct) }),
      ]);
    }));
  }
}
