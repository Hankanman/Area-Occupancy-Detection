// The floor below, faint under the one being edited (#940).
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (v) => v };
globalThis.HTMLElement ??= class {};
globalThis.requestAnimationFrame ??= (run) => setImmediate(run);
let css = "";
globalThis.CSSStyleSheet ??= class {
  replaceSync(text) {
    css += text.replace(/\/\*[\s\S]*?\*\//g, "");
  }
};
const { renderDrawn } = await import(`${PANEL}/floor-plan-drawn.js`);
await import(`${PANEL}/floor-plan-styles.js`);

const box = (x, z, w = 4, h = 3) => [[x, z], [x + w, z], [x + w, z + h], [x, z + h]];
const room = (id, x, extra = {}) => ({ id, area_id: null, name: `Name of ${id}`, points: box(x, 0), ...extra });
const floor = (id, elevation, rooms, extra = {}) => ({ id, name: id, elevation, rooms, openings: [], ...extra });

/** Each floor's `.floor-below` markup ("" for none), by floor id. */
function below(floors, state = {}) {
  const node = () => ({ innerHTML: "", dataset: {}, style: {}, setAttribute() {}, toggleAttribute() {}, addEventListener() {}, focus() {}, querySelector: () => null, querySelectorAll: () => [] });
  const wrap = node();
  const el = {
    _outlines: true, _frames: {}, _live: new Map(), _saveSeq: 0, _fit() {}, _hass: { states: {}, user: { is_admin: true }, callWS: async () => ({}) },
    _plan: { source: "aod", neighbours: {}, placements: [], floors: [], areas: [], building: { floors } },
    shadowRoot: { activeElement: null, contains: () => false, querySelector: (s) => (s === ".wrap" ? wrap : null), querySelectorAll: () => [] },
    ...state,
  };
  renderDrawn(el);
  const html = wrap.innerHTML || el.shadowRoot.innerHTML;
  return Object.fromEntries(
    html
      .split('<div class="plan')
      .slice(1)
      .map((part) => [part.match(/data-floor="([^"]*)"/)[1], part.match(/<path class="floor-below"[^>]*>/)?.[0] ?? ""])
  );
}

// Listed out of order: the page's order, by height, is what counts.
const HOUSE = [
  floor("ground", 0, [room("hall", 0), room("lawn", 20, { outdoor: true })]),
  floor("attic", 6, [room("loft", 2)]),
  floor("first", 3, [room("bed", 1)]),
];
/** Where a path starts, across, in metres from the hall's left side. */
const starts = (path, ground) => [...path.matchAll(/M(-?[\d.]+)/g)].map((m) => (Number(m[1]) - ground) / 72);

test("each floor edited has the walls of the floor next under it, and the lowest has none", () => {
  const shown = below(HOUSE);
  assert.equal(shown.ground, "");
  const hall = Number(shown.first.match(/M(-?[\d.]+)/)[1]);
  assert.deepEqual(starts(shown.first, hall), [0], "the ground floor's hall, not its garden");
  assert.deepEqual(starts(shown.attic, hall), [1], "the first floor's bedroom");
});

test("it's only walls: no name, room or way to press or focus it", () => {
  const path = below(HOUSE).first;
  assert.match(path, /^<path class="floor-below" d="[MLZ0-9 .,-]+" aria-hidden="true">$/);
});

test("nothing outside editing: the plain plan, and placing devices", () => {
  assert.deepEqual(Object.values(below(HOUSE, { _outlines: false })), ["", "", ""]);
  assert.deepEqual(Object.values(below(HOUSE, { _outlines: false, devices: true })), ["", "", ""]);
});

test("a floor with a picture and no rooms yet is passed over for the walls under it", () => {
  const picture = { media_content_id: "media-source://x/a.svg", x: 0, z: 0, scale: 0.02, rotation: 0 };
  const shown = below([HOUSE[0], floor("first", 3, [], { plan_image: picture }), HOUSE[1]]);
  assert.notEqual(shown.first, "");
  assert.equal(shown.attic, shown.first);
});

test("a press goes through it to what's under", () => {
  assert.match(css, /\.floor-below \{[^}]*pointer-events: none;[^}]*\}/);
});

test("floors at one height aren't under each other", () => {
  const level = [floor("a", 0, [room("hall", 0)]), floor("b", 0, [room("bed", 1)])];
  assert.deepEqual(Object.values(below(level)), ["", ""]);
  // The one that is lower is found, past one at the same height.
  const shown = below([...level, floor("cellar", -3, [room("store", 2)])]);
  assert.notEqual(shown.a, "");
  assert.equal(shown.a, shown.b);
});
