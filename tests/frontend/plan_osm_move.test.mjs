// Lining the house outline up with the rooms (frontend/panel/floor-plan-osm-move.js, #948).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const keys = new Set();
globalThis.addEventListener = (type, fn, capture) => type === "keydown" && capture && keys.add(fn);
globalThis.removeEventListener = (type, fn) => keys.delete(fn);
const panel = "../../custom_components/area_occupancy/frontend/panel";
const { moveBar, moved, moving, osmMoveLayer: layer, startMoving } = await import(`${panel}/floor-plan-osm-move.js`);
const { osmLayer, shownOutline } = await import(`${panel}/floor-plan-osm.js`);
const { drawnEvent } = await import(`${panel}/floor-plan-drawn.js`);

const box = (x, z, w, d) => [[x, z], [x + w, z], [x + w, z + d], [x, z + d]];
const HOUSE = box(1, 1, 8, 6);

/** A plan with a room on each of two floors, drawn at 72 px a metre. */
const element = (more = {}) => {
  const listeners = {};
  const frame = { x: -2, z: -2, width: 1440, height: 1440 };
  const el = {
    sent: [],
    listeners,
    drawn: 0,
    _outlines: true,
    _saveSeq: 0,
    _osmMove: false,
    _osmDraft: null,
    _pic: {},
    _trace: null,
    _frames: { g: frame, up: frame },
    _plan: {
      areas: [],
      building: {
        osm_outline: { points: HOUSE },
        floors: [
          { id: "g", openings: [], rooms: [{ id: "a", points: box(0, 0, 3, 3) }] },
          { id: "up", openings: [], rooms: [{ id: "b", points: box(2.5, 2.5, 3, 3) }] },
        ],
      },
    },
    _renderDrawn: () => (el.drawn += 1),
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    setPointerCapture() {},
    addEventListener: (type, fn) => (listeners[type] = fn),
    removeEventListener: (type) => delete listeners[type],
    shadowRoot: {
      activeElement: null,
      querySelector: () => ({ dataset: { width: 1440 }, getBoundingClientRect: () => ({ left: 0, top: 0, width: 1440 }) }),
    },
    ...more,
  };
  return el;
};

/** Something under the pointer: the selectors `closest` finds of it. */
const plan = (floor = "g", ...more) => Object.assign([".plan", ...more], { floor });
const target = (list) => ({ closest: (s) => (list.includes(s) ? { dataset: { floor: list.floor, osmMove: list.action } } : null) });
const at = (x, y, list = plan("g", ".osm-hit"), more = {}) => ({ clientX: x, clientY: y, button: 0, pointerId: 1, pointerType: "mouse", preventDefault() {}, target: target(list), ...more });
const up = { pointerId: 1 };
const drag = (el, from, to, list, more = {}) => {
  layer.pointerdown(el, at(...from, list));
  el.listeners.pointermove?.(at(...to, list, more));
  el.listeners.pointerup?.(up);
};
const key = (el, name, more = {}) => {
  let held = false;
  const taken = layer.key(el, { key: name, preventDefault: () => (held = true), target: { matches: () => false }, ...more });
  return { taken, held };
};

test("the line drags the outline on any floor, lined up with that floor's walls", () => {
  const el = element();
  // 1 m right and 1.95 m down: its top wall meets the ground floor room's 3 m.
  drag(el, [100, 100], [172, 240], plan("g", ".osm-hit"));
  const [[type, detail]] = el.sent;
  assert.equal(type, "outline-move");
  assert.deepEqual(detail, { points: HOUSE, dx: 1, dz: 2, turns: 0, seq: detail.seq });
  assert.deepEqual(shownOutline(el), box(2, 3, 8, 6));
  // Upstairs the walls are at 2.5 and 5.5, so the same drag lands there.
  const other = element();
  drag(other, [100, 100], [100 + 1.45 * 72, 100], plan("up", ".osm-hit"));
  assert.equal(other.sent[0][1].dx, 1.5);
  // Shift moves it freely, to the centimetre.
  const free = element();
  drag(free, [100, 100], [172, 240], plan("g", ".osm-hit"), { shiftKey: true });
  assert.deepEqual([free.sent[0][1].dx, free.sent[0][1].dz], [1, 1.94]);
});

test("only its line drags it, unless the mode is on", () => {
  const el = element();
  assert.equal(layer.pointerdown(el, at(100, 100, plan())), false);
  assert.deepEqual(el.listeners, {});
  assert.equal(layer.click(el, { target: target(plan()) }), false);
  assert.equal(layer.click(el, { target: target(plan("g", ".osm-hit")) }), true);
  el._osmMove = true;
  assert.equal(layer.click(el, { target: target(plan()) }), true);
  drag(el, [100, 100], [172, 100], plan());
  assert.equal(el.sent[0][1].dx, 1);
  // The bar and the card under the plan keep their own.
  assert.equal(layer.pointerdown(el, at(0, 0, [])), false);
  assert.equal(layer.click(el, { target: target([]) }), false);
  const plainView = element({ _outlines: false });
  assert.equal(layer.pointerdown(plainView, at(100, 100)), false);
  assert.equal(layer.click(plainView, { target: target(plan("g", ".osm-hit")) }), false);
  const right = element();
  layer.pointerdown(right, at(100, 100, plan("g", ".osm-hit"), { button: 2 }));
  assert.deepEqual(right.listeners, {});
});

test("Escape during a drag puts it back, and sends nothing", () => {
  const el = element({ _osmMove: true });
  layer.pointerdown(el, at(100, 100));
  el.listeners.pointermove(at(300, 300));
  assert.notDeepEqual(shownOutline(el), HOUSE);
  for (const fn of [...keys]) fn({ key: "Escape", preventDefault() {}, stopPropagation() {} });
  assert.deepEqual([shownOutline(el), el.sent, el._dragging, el._osmMove], [HOUSE, [], false, true]);
  // A press that goes nowhere sends nothing either.
  layer.pointerdown(el, at(100, 100));
  el.listeners.pointerup(up);
  assert.deepEqual(el.sent, []);
});

test("a move refused during a drag isn't put back by Escape, nor moved on from", async () => {
  globalThis.HTMLElement ??= class {};
  globalThis.CSSStyleSheet ??= class {
    replaceSync() {}
  };
  const defined = new Map();
  globalThis.customElements ??= { get: (n) => defined.get(n), define: (n, c) => defined.set(n, c), whenDefined: () => new Promise(() => {}) };
  await import(`${panel}/floor-plan.js`);
  const refuse = customElements.get("aod-floor-plan").prototype.outlineRefused;
  const during = () => {
    const el = element({ _osmMove: true, _kept: new Map(), _render() {} });
    key(el, "ArrowRight");
    layer.pointerdown(el, at(100, 100));
    el.listeners.pointermove(at(300, 100));
    refuse.call(el, "No.", el.sent[0][1].seq);
    return el;
  };
  const escaped = during();
  for (const fn of [...keys]) fn({ key: "Escape", preventDefault() {}, stopPropagation() {} });
  assert.deepEqual([shownOutline(escaped), escaped._note], [HOUSE, "No."]);
  const dropped = during();
  dropped.listeners.pointerup(up);
  assert.deepEqual(dropped.sent[1][1].points, HOUSE);
});

test("arrow keys move it 5 cm, 1 cm with Shift, and Escape ends the mode", () => {
  const el = element();
  assert.equal(key(el, "ArrowLeft").taken, false);
  el._osmMove = true;
  assert.deepEqual(key(el, "ArrowLeft"), { taken: true, held: true });
  key(el, "ArrowDown", { shiftKey: true });
  assert.deepEqual(el.sent.map(([, d]) => [d.dx, d.dz]), [[-0.05, 0], [0, 0.01]]);
  // Each says what it moved from: what the one before it left.
  assert.deepEqual(el.sent[1][1].points, box(0.95, 1, 8, 6));
  assert.deepEqual(shownOutline(el), box(0.95, 1.01, 8, 6));
  // Delete doesn't reach a room; Enter still presses a button.
  assert.deepEqual(key(el, "Delete"), { taken: true, held: false });
  assert.equal(key(el, "ArrowUp", { target: { matches: () => true } }).taken, false);
  assert.deepEqual(key(el, "Escape"), { taken: true, held: true });
  assert.equal(el._osmMove, false);
  assert.equal(el.sent.length, 2);
});

test("Turn is a quarter about the middle, as the server does it, and Done ends the mode", () => {
  const el = element({ _osmMove: true });
  layer.click(el, { target: target(Object.assign(["[data-osm-move]"], { action: "turn" })) });
  assert.deepEqual([el.sent[0][1].turns, el.sent[0][1].dx, el.sent[0][1].dz], [1, 0, 0]);
  assert.deepEqual(shownOutline(el), [[8, 0], [8, 8], [2, 8], [2, 0]]);
  // An odd millimetre rounds as the server's does, and turns never creep.
  assert.deepEqual(moved([[0, 0], [8, 0], [8, 5.001], [0, 5.001]], 0, 0, 1), [[6.501, -1.499], [6.501, 6.501], [1.5, 6.501], [1.5, -1.499]]);
  for (const [w, d] of [[8, 5.001], [8.001, 5], [8.001, 5.001], [8, 5]]) {
    const was = moved(box(-3, 1, w, d), 0, 0);
    let now = was;
    for (let i = 0; i < 40; i += 1) now = moved(now, 0, 0, 1);
    assert.deepEqual(now, was);
    assert.deepEqual(moved(was, 0, 0, 2), moved(moved(was, 0, 0, 1), 0, 0, 1));
  }
  layer.click(el, { target: target(Object.assign(["[data-osm-move]"], { action: "done" })) });
  assert.equal(el._osmMove, false);
});

test("it stays on the plan", () => {
  const el = element({ _osmMove: true });
  el._plan.building.osm_outline = { points: box(990, -999.99, 9.99, 6) };
  key(el, "ArrowRight");
  key(el, "ArrowUp");
  assert.deepEqual(el.sent.map(([, d]) => [d.dx, d.dz]), [[0.01, 0], [0, -0.01]]);
});

test("the mode drops what was picked, and drawing a room or a picture ends it", () => {
  const el = element({ _outlineRoom: "a", _opening: "d", _trace: {}, _pic: { open: "g" } });
  startMoving(el);
  assert.deepEqual([el._osmMove, el._outlineRoom, el._opening, el._trace, el._pic, el._focusAfter], [true, null, null, null, {}, ".editor"]);
  assert.equal(moving(el), true);
  assert.match(moveBar(el), /data-osm-move="turn".*data-osm-move="done"/s);
  for (const change of [{ _trace: {} }, { _pic: { open: "g" } }, { _outlines: false }]) assert.equal(moving({ ...el, ...change }), false);
  const none = element();
  none._plan.building.osm_outline = null;
  startMoving(none);
  assert.equal(none._osmMove, false);
  // A button of the bar keeps the keys across a redraw.
  el.shadowRoot.activeElement = { closest: () => ({}), dataset: { osmMove: "turn" } };
  assert.equal(layer.focus(el), '[data-osm-move="turn"]');
  el.shadowRoot.activeElement = null;
  assert.equal(layer.focus(el), null);
});

test("the line is there to grab only while shapes are edited, and not in the mode", () => {
  const svg = (more, editing = true) => osmLayer.svg(element(more), { floor: { id: "g" }, origin: { x: 0, z: 0 }, editing });
  assert.match(svg({}), /class="osm-hit".*class="osm-guide"/s);
  for (const off of [svg({}, false), svg({ _osmMove: true }), svg({ _trace: { floor: "up" } }), svg({ _pic: { open: "g" } })]) {
    assert.match(off, /osm-guide/);
    assert.doesNotMatch(off, /osm-hit/);
  }
  assert.match(svg({ _pic: { open: "up" } }), /osm-hit/);
});

test("the plan lets a finger drag it, and the line is wider for one", () => {
  const read = (name) => readFileSync(new URL(`${panel}/${name}`, import.meta.url), "utf8");
  assert.match(read("floor-plan.js"), /DRAG_HANDLES = "\.osm-hit, \.osm-moving,/);
  const styles = read("floor-plan-styles.js");
  assert.match(styles, /\.osm-hit \{[^}]*calc\(12px \* var\(--unzoom, 1\)\)[^}]*cursor: move/);
  assert.match(styles, /pointer: coarse\) \{ \.drawn \.osm-hit \{ stroke-width: calc\(28px/);
  assert.match(styles, /\.osm-hit:hover \+ \.osm-guide/);
  assert.equal(drawnEvent(element(), "pointerdown", at(100, 100)), true);
});
