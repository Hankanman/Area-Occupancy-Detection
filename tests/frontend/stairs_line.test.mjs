// The sketch's line naming what's up or down the stairs (#1013).
import assert from "node:assert/strict";
import { test } from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const panel = "../../custom_components/area_occupancy/frontend/panel";
const { layoutTiles } = await import(`${panel}/floor-plan-labels.js`);
const { renderSketch } = await import(`${panel}/floor-plan-sketch.js`);

/**
 * A tile `width` px wide whose text is 6 px a letter: on one line, or wrapped
 * between words, where it takes `height` px and a line more for each one over.
 */
function fit(names, width, height = 200) {
  const [full, first, more] = [names.join(", "), names[0], String(names.length - 1)];
  let wrap = false;
  const lines = () => {
    if (!wrap) return 1;
    let count = 1;
    let used = 0;
    for (const word of text.textContent.split(" ")) {
      if (used && used + 6 * (word.length + 1) > width) [count, used] = [count + 1, 0];
      used += 6 * (word.length + 1);
    }
    return count;
  };
  const text = {
    textContent: full,
    dataset: { full, first, more },
    clientWidth: width,
    get scrollWidth() {
      const words = wrap ? this.textContent.split(" ") : [this.textContent];
      return Math.max(width, ...words.map((w) => w.length * 6));
    },
  };
  const line = {
    querySelector: () => text,
    classList: { add: () => (wrap = true), remove: () => (wrap = false) },
  };
  const tile = {
    querySelector: (selector) => (selector === ".stairs" ? line : null),
    clientHeight: height,
    get scrollHeight() {
      return 60 + 14 * lines();
    },
  };
  layoutTiles({ shadowRoot: { querySelectorAll: () => [tile] } });
  return [text.textContent, wrap];
}

const TWO = ["Back Bedroom", "Bathroom"];

test("names that fit stay on one line", () => {
  assert.deepEqual(fit(TWO, 200), ["Back Bedroom, Bathroom", false]);
});

test("names too long for one line wrap", () => {
  assert.deepEqual(fit(TWO, 90), ["Back Bedroom, Bathroom", true]);
});

test("with no height to wrap in, the first name and how many more", () => {
  assert.deepEqual(fit([...TWO, "Office"], 100, 74), ["Back Bedroom +2", false]);
});

test("a long word is never broken: the first name and how many more", () => {
  assert.deepEqual(fit(["Office", "Waschmaschinenraum"], 70), ["Office +1", false]);
});

test("where not even that fits, the icon alone", () => {
  assert.deepEqual(fit(["Waschmaschinenraum"], 60), ["", false]);
  assert.deepEqual(fit(["Waschmaschinenraum", "Office"], 60), ["", false]);
});

test("the tile is described with every name, and the line takes its own direction", () => {
  const area = (area_id, area_name, floor_id, neighbours) => ({ area_id, area_name, floor_id, neighbours, purpose: "social" });
  const el = {
    _plan: {
      floors: [{ floor_id: "g", level: 0 }, { floor_id: "up", level: 1 }],
      areas: [area("hall", "Hall", "g", ["a", "b"]), area("a", "Attic", "up", ["hall"]), area("b", "Box room", "up", ["hall"])],
      rooms: {},
    },
    _origin: {},
    _walls: {},
    _fit() {},
    _update() {},
    shadowRoot: { querySelector: () => null, querySelectorAll: () => [] },
  };
  renderSketch(el);
  const html = el.shadowRoot.innerHTML;
  const hall = html.slice(html.indexOf('data-area-id="hall"'), html.indexOf("</div>", html.indexOf('data-area-id="hall"')));
  assert.match(hall, /aria-description="Next to Attic, Box room on another floor"/);
  assert.match(html, /<span dir="auto" data-full="Attic, Box room"/);
});
