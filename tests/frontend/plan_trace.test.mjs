// "Draw a room" (#942): the corners, the choice and what is sent.
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
const { choicesFor, crosses, ended, kept, leftOutside, nextCorner, recheck, slanted, squared, tracedRoom, traceLayer } = await import(`${PANEL}/floor-plan-trace.js`);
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
  assert.match(html, /Kitchen already has a room here\. This outline replaces it/);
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
  assert.match(ended(closed(), { ...PLAN(), source: "neonplan" }), /^NeonPlan 3D now draws/);
  assert.match(ended(closed(), { ...PLAN(), source: "nextfloor" }), /^NextFloor now draws/);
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

// --- From the review (#942) ---

test("closing slides the last corner along its wall to square the closing one", () => {
  const found = [[7, 0], [9, 0], [9, 1.5], [7.2, 1.5]];
  assert.deepEqual(squared(found).at(-1), [7, 1.5]);
  // Not a corner placed with Shift, nor one more than half a metre out.
  assert.equal(squared(found, true), found);
  const far = [[7, 0], [9, 0], [9, 1.5], [7.6, 1.5]];
  assert.equal(squared(far), far);
  // An upright own wall slides the other way.
  assert.deepEqual(squared([[0, 0], [0, 2], [2, 2], [2, 0.3]]).at(-1), [2, 0]);
  const el = element(closed({ points: far }));
  assert.match(traceLayer.below(el, { id: "g" }), /The last wall is slanted/);
  el._trace.points = [[7, 0], [9, 0], [9, 1.5], [7, 1.5]];
  assert.doesNotMatch(traceLayer.below(el, { id: "g" }), /slanted/);
  assert.equal(slanted(el._trace.points), false);
});

test("pressed closed, the last corner slides, unless it was placed with Shift", () => {
  for (const [shiftKey, x] of [[false, 0], [true, 0.3]]) {
    const el = fresh();
    for (const [a, b] of [[0, 3], [2, 3], [2, 5]]) press(el, a, b);
    press(el, 0.3, 5, { shiftKey });
    press(el, 0, 3);
    assert.deepEqual([el._trace.closed, el._trace.points.at(-1)], [true, [x, 5]]);
  }
});

test("a corner on any earlier one is refused, and there are 200 at most", () => {
  const el = fresh();
  for (const [x, z] of [[0, 3], [2, 3], [2, 5]]) press(el, x, z);
  press(el, 2, 3);
  assert.equal(el._trace.points.length, 3);
  assert.match(el._trace.note, /already/);
  el._trace.points = Array.from({ length: 200 }, (_, i) => [i, 3]);
  press(el, 5, 9);
  assert.equal(el._trace.points.length, 200);
  assert.match(el._trace.note, /at most 200 corners/);
});

test("a chosen area another admin takes goes back to none, with the name box and why", () => {
  const plan = PLAN();
  const trace = closed({ what: "area:a" });
  recheck(trace, plan);
  assert.equal(trace.what, "area:a");
  plan.building.floors[0].rooms.push(room("a", "a", [[20, 0], [21, 0], [21, 1]]));
  recheck(trace, plan);
  assert.equal(trace.what, "");
  assert.match(trace.note, /isn't free any more/);
  const el = element(trace);
  el._plan = plan;
  assert.match(traceLayer.below(el, { id: "g" }), /name="trace-name"/);
});

test("replacing a room says how many of its devices will be outside", () => {
  const placements = [
    { floor_id: "g", x: 0.5, z: 0.5 }, // stays inside
    { floor_id: "g", x: 1.8, z: 1.8 }, // left out
    { floor_id: "g", x: 2, z: 1 }, // on its wall, left out
    { floor_id: "g", x: 9, z: 9 }, // never in it
    { floor_id: "up", x: 1.8, z: 1.8 },
  ];
  const now = [[0, 0], [1, 0], [1, 1], [0, 1]];
  assert.equal(leftOutside(placements, "g", square, now), 2);
  const el = element(closed({ what: "room:k", points: now }));
  el._plan.placements = placements;
  assert.match(traceLayer.below(el, { id: "g" }), /2 devices will be outside it, and no longer count as in this room\./);
  el._plan.placements = placements.slice(0, 2);
  assert.match(traceLayer.below(el, { id: "g" }), /1 device will be outside it, and no longer counts as in this room\./);
  el._plan.placements = [];
  assert.doesNotMatch(traceLayer.below(el, { id: "g" }), /outside it/);
});

test("while it's saving, neither Stop, Escape nor another drawing drops it", () => {
  const el = element(closed({ what: "area:a" }));
  button(el, "add");
  assert.match(traceLayer.below(el, { id: "g" }), /data-trace="stop" disabled/);
  assert.match(traceLayer.title(el, { id: "up" }), / disabled>/);
  const sent = el._trace;
  button(el, "stop");
  button(el, "back");
  button(el, "start", "up");
  key(el, "Escape");
  assert.equal(el._trace, sent);
  assert.equal(sent.closed, true);
});

test("a drawing's reply that found no one is read off the plan", () => {
  const plan = PLAN();
  const trace = closed({ sent: {}, points: square });
  assert.equal(kept(trace, plan).id, "k");
  assert.equal(kept({ ...trace, sent: null }, plan), undefined);
  assert.equal(kept({ ...trace, points: outline }, plan), undefined);
});

test("a late reply never touches a newer drawing", async () => {
  const Plan = await elements();
  const el = Object.assign(new Plan(), { _render() {}, _outlines: true, _saveSeq: 3 });
  el._trace = closed({ seq: undefined });
  el.roomSaved("x", 3);
  assert.equal(el._trace.floor, "g");
  assert.equal(el._selectAfter, null);
});

test("nothing under the drawing takes a key or a press, and Tab passes it by", () => {
  const el = fresh();
  const list = ".room, .o-wall, .o-corner, .o-reach, .o-opening";
  const under = (extra) => on({ [list]: {}, [`${SURFACE}, ${list}`]: {} }, extra);
  for (const k of ["Enter", " ", "ArrowLeft", "Backspace", "Delete"]) assert.equal(traceLayer.key(el, under({ key: k })), true);
  assert.equal(traceLayer.key(el, under({ key: "Tab" })), false);
  assert.equal(traceLayer.click(el, under()), true);
  assert.equal(traceLayer.pointerdown(el, under()), true);
  const gone = [];
  el.shadowRoot.querySelectorAll = () => [{ removeAttribute: (name) => gone.push(name) }];
  traceLayer.update(el);
  assert.deepEqual(gone, ["tabindex"]);
});

test("a lost connection is said in words to whoever shows the refusal", async () => {
  await elements();
  const Page = (globalThis.customElements.get("area-occupancy-panel") ?? (await import(`${PANEL}/area-occupancy-panel.js`), globalThis.customElements.get("area-occupancy-panel")));
  let said;
  const page = {
    _plan: {},
    _hass: { callWS: async () => Promise.reject({ type: "result", success: false, error: { code: 3 } }) },
    _planElement: () => ({ outlineRefused: (text) => (said = text) }),
    _fetchPlan() {},
  };
  await Page.prototype._changePlan.call(page, { type: "x" }, 1);
  assert.match(said, /connection to Home Assistant dropped/);
});

// --- Breakages the review found unproved (#942) ---

test("another save's refusal isn't taken as the drawing's, and Done ends it", async () => {
  const Plan = await elements();
  const el = Object.assign(new Plan(), { _render() {}, _outlines: true });
  el._trace = closed({ seq: 7, sent: {} });
  el.outlineRefused("No", 8);
  assert.deepEqual([el._trace.note, el._trace.sent], [undefined, {}]);
  el.outlines = false;
  assert.equal(el._trace, null);
});

test("a redrawn room closes the drawing too, and `traced` doesn't reach the server", async () => {
  await elements();
  await import(`${PANEL}/area-occupancy-panel.js`);
  const Page = globalThis.customElements.get("area-occupancy-panel");
  const [saved, sent] = [[], []];
  const page = {
    _plan: {},
    _planElement: () => ({ roomSaved: (...args) => saved.push(args) }),
    _changePlan: async (message, seq, keep) => (sent.push(message), keep({ room_id: "k" })),
  };
  await Page.prototype._saveOutline.call(page, { room_id: "k", points: square, traced: true, seq: 3 });
  assert.deepEqual(saved, [["k", 3]]);
  assert.ok(!("traced" in sent[0]));
  // A shape dragged in the editor keeps its own selection and focus.
  await Page.prototype._saveOutline.call(page, { room_id: "k", points: square, seq: 4 });
  assert.equal(saved.length, 1);
});

test("a corner pressed near another room's wall goes onto it", () => {
  const el = fresh();
  press(el, 2.08, 4);
  assert.deepEqual(el._trace.points, [[2, 4]]);
});

test("a closed outline takes no more corners, and a key's click places none", () => {
  const el = element(closed());
  press(el, 8, 8);
  assert.equal(el._trace.points.length, 3);
  const open = fresh();
  press(open, 8, 8, { detail: 0 });
  assert.equal(open._trace.points.length, 0);
});

test("a typed name survives a redraw, and a press on the drawing stops at it", () => {
  const el = element(closed({ name: "" }));
  const field = { value: "Pant", getAttribute: () => "trace-name" };
  const event = on({ '[name="trace-name"]': field });
  assert.equal(traceLayer.input(el, event), true);
  assert.match(traceLayer.below(el, { id: "g" }), /value="Pant"/);
  const list = ".room, .o-wall, .o-corner, .o-reach, .o-opening";
  assert.equal(traceLayer.pointerdown(el, on({ [`${SURFACE}, ${list}`]: {} })), true);
  assert.equal(traceLayer.pointerdown(el, on({})), false);
});

test("Enter held down does nothing more", () => {
  const el = fresh();
  key(el, "ArrowRight");
  key(el, "Enter", { repeat: true });
  assert.equal(el._trace.points.length, 0);
});

test("the first corner catches a press only from three corners up", () => {
  const el = fresh();
  press(el, 0, 3);
  press(el, 2, 5, { shiftKey: true });
  press(el, 0.12, 3.12, { shiftKey: true });
  assert.deepEqual([el._trace.closed, el._trace.points.at(-1)], [false, [0.12, 3.12]]);
});

test("how near the first corner closes follows the zoom", () => {
  for (const [scale, closes] of [["1", false], ["0.5", true]]) {
    const el = fresh();
    const find = el.shadowRoot.querySelector;
    el.shadowRoot.querySelector = (s) => {
      const node = find(s);
      if (s.startsWith(".plan")) node.dataset.scale = scale;
      return node;
    };
    for (const [x, z] of [[0, 3], [2, 3], [2, 5]]) press(el, x, z);
    press(el, 0.3, 3.0, { shiftKey: true });
    assert.equal(el._trace.closed, closes, scale);
  }
});

// --- Second pass of the review (#942) ---

test("a corner put on a neighbour's wall line isn't slid off it", () => {
  const found = [[6.8, 0], [9, 0], [9, 2], [6.43, 2]];
  assert.deepEqual(squared(found).at(-1), [6.8, 2]);
  const kitchen = [[3, 0], [6.43, 0], [6.43, 4], [3, 4]];
  assert.equal(squared(found, false, [kitchen]), found);
  // By its own axis: a line the other way doesn't hold it.
  assert.deepEqual(squared(found, false, [[[1, 2], [2, 2], [2, 3]]]).at(-1), [6.8, 2]);
});

test("a slide that would cross a wall or a room isn't made", () => {
  const u = [[7, 0], [5, 0], [5, 1], [7.1, 1], [7.1, 1.5], [5, 1.5], [5, 2], [7.3, 2]];
  assert.equal(crosses(u), false);
  assert.equal(squared(u), u);
  const notch = [[7, 0], [9, 0], [9, 2], [7.4, 2]];
  const inTheWay = [[7.02, 1.5], [7.1, 1.5], [7.1, 1.7]];
  assert.equal(squared(notch, false, [inTheWay]), notch);
  assert.deepEqual(squared(notch, false, [[[20, 20], [21, 20], [21, 21]]]).at(-1), [7, 2]);
});

test("walls that cross, touch or run back are told from ones that don't", () => {
  assert.equal(crosses([[0, 0], [2, 0], [2, 2], [0, 2]]), false);
  assert.equal(crosses([[0, 0], [2, 2], [2, 0], [0, 2]]), true);
  assert.equal(crosses([[0, 0], [2, 0], [1, 0]]), true); // back over itself
  assert.equal(crosses([[1, 0], [0, 0], [2, 0]]), true); // flat, the first corner in the middle
  assert.equal(crosses([[0, 0], [4, 0], [4, 2], [2, 0], [0, 2]]), true); // a corner on a wall
});

test("closing looks at the floor's rooms, and Back to drawing gives the corner back", () => {
  const el = fresh();
  for (const [x, z] of [[3, 3], [5, 3], [5, 5]]) press(el, x, z);
  press(el, 3.3, 5);
  press(el, 3, 3);
  assert.deepEqual(el._trace.points.at(-1), [3, 5]);
  button(el, "back");
  assert.deepEqual([el._trace.closed, el._trace.points.at(-1)], [false, [3.3, 5]]);
  // The last corner on a neighbour's line: k ends at x = 2.
  const next = fresh();
  for (const [x, z] of [[2.3, 3], [4, 3], [4, 5]]) press(next, x, z);
  press(next, 2.02, 5);
  press(next, 2.3, 3);
  assert.deepEqual([next._trace.closed, next._trace.points.at(-1)], [true, [2, 5]]);
});

/** The page's side of a dropped connection: its socket, and what a fetch brings. */
async function dropped({ saved }) {
  const Plan = await elements();
  await import(`${PANEL}/area-occupancy-panel.js`);
  const Page = globalThis.customElements.get("area-occupancy-panel");
  const el = Object.assign(new Plan(), { _render() {}, _renderDrawn() {}, _outlines: true });
  el.plan = PLAN();
  el._trace = closed({ what: "", name: "Pantry", seq: 5, sent: el._plan });
  const socket = {};
  const page = Object.create(Page.prototype);
  Object.assign(page, {
    _plan: {},
    _hass: { connection: { addEventListener: (_t, f) => (socket.ready = f), removeEventListener: () => (socket.ready = null) }, callWS: async () => Promise.reject({ error: { code: 3 } }) },
    _planElement: () => el,
    _fetchPlan: async () => {
      if (!socket.back) return;
      const data = PLAN();
      if (saved) data.building.floors[0].rooms.push(room("p", null, outline));
      el.plan = data;
    },
  });
  await page._saveOutline({ floor_id: "g", points: outline, name: "Pantry", add: true, traced: true, seq: 5 });
  return { el, socket };
}

test("a lost connection holds the drawing until the plan is looked at again", async () => {
  const { el, socket } = await dropped({ saved: true });
  assert.equal(el._trace.sent, "lost");
  assert.match(el._trace.note, /Checking whether the room was saved/);
  assert.match(traceLayer.below(el, { id: "g" }), /data-trace="add" disabled/);
  socket.back = true;
  await socket.ready();
  // It was saved: finished as if the reply had come, the room picked.
  assert.deepEqual([el._trace, el._outlineRoom, el._note], [null, "p", ""]);
  assert.equal(socket.ready, null);
});

test("only a room that isn't there is offered again", async () => {
  const { el, socket } = await dropped({ saved: false });
  socket.back = true;
  await socket.ready();
  assert.match(el._trace.note, /isn't on the plan\. Try again/);
  assert.doesNotMatch(traceLayer.below(el, { id: "g" }), /data-trace="add" disabled/);
  assert.deepEqual(el._trace.points, outline);
});
