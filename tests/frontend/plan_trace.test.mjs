// "Draw a room" (#942): the corners, the choice and what is sent.
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
const { choicesFor, ended, nextCorner, tracedRoom, traceLayer } = await import(`${PANEL}/floor-plan-trace.js`);
const none = { xs: [], zs: [] };

globalThis.CSS = { escape: (v) => v };
globalThis.CustomEvent ??= class {
  constructor(type, options) {
    Object.assign(this, { type }, options);
  }
};

const room = (id, area_id, points, more = {}) => ({ id, area_id, name: id, points, ...more });
const square = [[0, 0], [2, 0], [2, 2], [0, 2]];

const PLAN = () => ({
  source: "aod",
  areas: [{ area_id: "a", area_name: "Attic" }, { area_id: "k", area_name: "Kitchen" }, { area_id: "s", area_name: "Study", floor_id: "up" }],
  other_areas: [{ area_id: "o", area_name: "<Office>" }],
  floors: [],
  building: { floors: [{ id: "g", ha_floor: "ground", name: "Ground", rooms: [room("k", "k", square), room("m", "m", [[5, 0], [6, 0], [6, 1]], { measured: true })] }] },
});

/** The element as the layer sees it: 1 m is 72 px, the floor's corner at (0, 0). */
function element(trace = null) {
  const found = {};
  const el = {
    _outlines: true,
    _plan: PLAN(),
    _trace: trace,
    _frames: { g: { x: 0, z: 0, width: 720, height: 720 } },
    _saveSeq: 0,
    drawn: 0,
    sent: [],
    said: found,
    _renderDrawn() {
      this.drawn += 1;
    },
    dispatchEvent(event) {
      this.sent.push(event.detail);
    },
    shadowRoot: {
      querySelector(selector) {
        if (selector.startsWith(".plan")) return { dataset: { width: "720", scale: "1" }, getBoundingClientRect: () => ({ left: 0, top: 0, width: 720 }) };
        return (found[selector] ??= { attributes: {}, setAttribute(k, v) { this.attributes[k] = v; } });
      },
    },
  };
  return el;
}

const on = (selectors, extra = {}) => ({ target: { closest: (s) => selectors[s] ?? null, matches: () => false }, preventDefault() {}, detail: 1, ...extra });
const SURFACE = '[data-trace="surface"]';
let clock = 0;
const press = (el, x, z, extra = {}) => traceLayer.click(el, on({ [SURFACE]: {} }, { clientX: x * 72, clientY: z * 72, timeStamp: (clock += 1000), ...extra }));
const button = (el, action, floorId = "g") => traceLayer.click(el, on({ "[data-trace]": { dataset: { trace: action, floorId } } }));
const key = (el, k, extra = {}) => traceLayer.key(el, on({ [SURFACE]: {} }, { key: k, ...extra }));
const fresh = () => {
  const el = element();
  button(el, "start");
  return el;
};

test("a corner keeps square to the last one, unless Shift", () => {
  assert.deepEqual(nextCorner([[1, 1]], [3.02, 1.31], none), [3, 1]);
  assert.deepEqual(nextCorner([[1, 1]], [1.2, 3.02], none), [1, 3]);
  assert.deepEqual(nextCorner([[1, 1]], [3.02, 1.31], none, true), [3.02, 1.31]);
});

test("a corner snaps to other rooms' walls, and to its own first corner", () => {
  assert.deepEqual(nextCorner([], [1.93, 4.08], { xs: [2], zs: [4] }), [2, 4]);
  // The last corner of a rectangle lines up with the first.
  assert.deepEqual(nextCorner([[0.03, 0], [3, 0], [3, 2]], [0.1, 2.02], none), [0.03, 2]);
  assert.deepEqual(nextCorner([[0, 0.03], [3, 1]], [1.52, 0.08], none, true), [1.52, 0.03]);
});

test("pressing the first corner again closes the room", () => {
  const el = fresh();
  for (const [x, z] of [[0, 3], [2, 3], [2, 5], [0, 5]]) press(el, x, z);
  assert.equal(el._trace.closed, false);
  press(el, 0.1, 3.05);
  assert.deepEqual([el._trace.closed, el._trace.points], [true, [[0, 3], [2, 3], [2, 5], [0, 5]]]);
});

test("a double-click places its corner and closes", () => {
  const el = fresh();
  press(el, 0, 3);
  press(el, 2, 3);
  const at = { timeStamp: (clock += 1000) };
  press(el, 2, 5, at);
  press(el, 2, 5, { timeStamp: at.timeStamp + 200 });
  assert.deepEqual([el._trace.closed, el._trace.points.length], [true, 3]);
});

test("fewer than three corners don't close, and the same corner isn't placed twice", () => {
  const el = fresh();
  press(el, 0, 3);
  press(el, 0, 3);
  press(el, 2, 3);
  key(el, "Enter");
  assert.deepEqual([el._trace.closed, el._trace.points.length], [false, 2]);
  assert.match(el._trace.note, /three corners/);
  press(el, 2, 5);
  assert.equal(el._trace.note, "");
  key(el, "Enter");
  assert.equal(el._trace.closed, true);
});

test("Backspace takes back a corner, Escape stops", () => {
  const el = fresh();
  press(el, 0, 3);
  press(el, 2, 3);
  key(el, "Backspace");
  assert.deepEqual(el._trace.points, [[0, 3]]);
  // Not while a name is being typed.
  traceLayer.key(el, on({}, { key: "Backspace", target: { closest: () => null, matches: () => true } }));
  assert.equal(el._trace.points.length, 1);
  key(el, "Escape");
  assert.equal(el._trace, null);
});

test("by keyboard the arrows move a crosshair and Enter places, then closes", () => {
  const el = fresh();
  const step = (k, n) => Array.from({ length: n }, () => key(el, k));
  const place = () => key(el, "Enter");
  step("ArrowRight", 1);
  place();
  const [x, z] = el._trace.points[0];
  step("ArrowRight", 20);
  assert.match(el.said["[data-trace-says]"].textContent, /Wall 2\.00 m/);
  place();
  step("ArrowDown", 10);
  step("ArrowLeft", 1); // squared off
  place();
  assert.deepEqual(el._trace.points.slice(1), [[x + 2, z], [x + 2, z + 1]]);
  place(); // again on the last corner
  assert.equal(el._trace.closed, true);
});

test("offered: areas with no room that belong on the floor, and sketched rooms to redraw", () => {
  const { off, redraw } = choicesFor(PLAN(), "g");
  assert.deepEqual(off.map((a) => a.area_id), ["a", "o"]);
  assert.deepEqual(redraw.map((r) => [r.id, r.name]), [["k", "Kitchen"]]);
});

const outline = [[0, 3], [2, 3], [2, 5]];
const closed = (more = {}) => ({ floor: "g", rooms: ["k", "m"], points: outline, closed: true, what: "", name: "", ...more });

test("what is sent for an area, a redrawn room and a named one", () => {
  const base = { floor_id: "g", points: outline, measured: true };
  assert.deepEqual(tracedRoom(closed({ what: "area:a" }), PLAN()).fields, { ...base, area_id: "a", add: true });
  assert.deepEqual(tracedRoom(closed({ what: "room:k" }), PLAN()).fields, { ...base, room_id: "k" });
  assert.deepEqual(tracedRoom(closed({ name: " Pantry " }), PLAN()).fields, { ...base, name: "Pantry", add: true });
  assert.match(tracedRoom(closed(), PLAN()).missing, /Choose an area/);
  // A choice that has gone meanwhile isn't sent.
  assert.ok(tracedRoom(closed({ what: "room:m" }), PLAN()).missing);
});

test("it's sent once by the outline editor's event, and says what a redraw replaces", () => {
  const el = element(closed({ what: "room:k" }));
  const html = traceLayer.below(el, { id: "g", name: "Ground" });
  assert.match(html, /Kitchen already has a room here, from the sketch\. This outline replaces it/);
  assert.match(html, /&lt;Office&gt;/);
  button(el, "add");
  button(el, "add");
  assert.equal(el.sent.length, 1);
  assert.deepEqual(el.sent[0], { floor_id: "g", points: outline, measured: true, room_id: "k", traced: true, seq: el._trace.seq });
  // The plan fetched again: it can be sent again.
  el._plan = PLAN();
  button(el, "add");
  assert.equal(el.sent.length, 2);
});

test("back to drawing reopens the outline", () => {
  const el = element(closed());
  button(el, "back");
  assert.deepEqual([el._trace.closed, el._trace.points], [false, outline]);
});

test("a re-sketch of the floor, a room gone or NeonPlan ends it; an edit doesn't", () => {
  const plan = PLAN();
  assert.equal(ended(closed(), plan), "");
  plan.building.floors[0].rooms[0].points = [[9, 9], [10, 9], [10, 10]];
  assert.equal(ended(closed(), plan), "");
  plan.building.floors[0].rooms.pop();
  assert.match(ended(closed(), plan), /removed/);
  assert.match(ended(closed(), { ...PLAN(), source: "neonplan" }), /NeonPlan/);
  assert.match(ended(closed(), { ...plan, building: { floors: [] } }), /removed/);
  const el = element(closed());
  assert.equal(traceLayer.click(el, on({ '[data-resketch="go"]': { dataset: { floorId: "g" } } })), false);
  assert.equal(el._trace, null);
  assert.match(el._note, /re-sketched/);
});

test("no drawing on NeonPlan's plan, and the drawing shows only on its own floor", () => {
  const el = element(closed());
  const view = (id) => ({ floor: { id }, px: (p) => p, origin: el._frames.g });
  assert.match(traceLayer.svg(el, view("g")), /polygon class="t-walls closed"/);
  assert.equal(traceLayer.svg(el, view("up")), "");
  assert.equal(traceLayer.below(el, { id: "up" }), "");
  el._plan.source = "neonplan";
  assert.equal(traceLayer.title(el, { id: "g" }), "");
  assert.equal(traceLayer.svg(el, view("g")), "");
});

test("the floor's frame has room to draw beside its rooms, and holds still", () => {
  const el = element(closed({ points: [[40, 40]] }));
  const floor = PLAN().building.floors[0];
  assert.deepEqual(traceLayer.points(el, floor), [[-3, -3], [9, 5]]);
});

/** The floor plan element over a stand-in DOM. */
async function elements() {
  const defined = new Map();
  globalThis.HTMLElement ??= class {
    attachShadow() {
      this.shadowRoot = { addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], innerHTML: "" };
      return this.shadowRoot;
    }
    addEventListener() {}
    toggleAttribute() {}
  };
  globalThis.CSSStyleSheet ??= class {
    replaceSync() {}
  };
  globalThis.ResizeObserver ??= class {
    observe() {}
  };
  globalThis.window ??= globalThis;
  const registry = (globalThis.customElements ??= { get: (n) => defined.get(n), define: (n, c) => defined.set(n, c), whenDefined: () => new Promise(() => {}) });
  await import(`${PANEL}/floor-plan.js`);
  return registry.get("aod-floor-plan");
}

test("the corners survive a new element and a new plan; a refusal keeps them and says why", async () => {
  const Plan = await elements();
  const make = () => Object.assign(new Plan(), { _render() {}, _outlines: true });
  const [from, to] = [make(), make()];
  from._trace = closed({ seq: 7, sent: {} });
  to.selection = from.selection;
  to.plan = PLAN();
  assert.deepEqual(to._trace.points, outline);
  to.outlineRefused("Overlaps Kitchen", 7);
  assert.deepEqual([to._trace.note, to._trace.sent, to._trace.points], ["Overlaps Kitchen", null, outline]);
  to.plan = { ...PLAN(), source: "neonplan" };
  assert.equal(to._trace, null);
  assert.match(to._note, /NeonPlan/);
  to._trace = closed({ seq: 8 });
  to.roomSaved("x", 8);
  assert.equal(to._trace, null);
});
