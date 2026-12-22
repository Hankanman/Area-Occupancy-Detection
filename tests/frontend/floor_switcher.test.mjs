// One floor at a time (#940): the switcher, the one frame every floor shares,
// and what waits on a floor that's out of sight.
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (v) => v };
globalThis.HTMLElement ??= class {};
globalThis.requestAnimationFrame ??= (run) => setImmediate(run);
const { STORE, chooseFloor, fitScale, floorKey, floorsUpdate, hideElsewhere, placeView, showFloor, viewScrolled } = await import(`${PANEL}/floor-plan-floors.js`);
const { renderDrawn } = await import(`${PANEL}/floor-plan-drawn.js`);
const { traceLayer } = await import(`${PANEL}/floor-plan-trace.js`);

const floor = (id, level, more = {}) => ({ id, ha: id, name: id, level, areas: [], ...more });
const HOUSE = [floor("loft", 2), floor("first", 1), floor("ground", 0), floor("cellar", -1)];

test("first the ground floor, else the lowest; then the one remembered", () => {
  assert.equal(chooseFloor(HOUSE, null, []), "ground");
  assert.equal(chooseFloor([floor("first", 1), floor("half", 0.5)], null, []), "half");
  assert.equal(chooseFloor([floor("cellar", -1), floor("deep", -2)], null, []), "deep");
  // No levels at all: they're listed top floor first, "No floor" last.
  assert.equal(chooseFloor([floor("a", null), floor("b", null), floor("__no_floor__", null)], null, []), "b");
  assert.equal(chooseFloor(HOUSE, null, ["first", "first"]), "first");
  // The sketch knows a floor by Home Assistant's id, the drawn plan by its own.
  assert.equal(chooseFloor([floor("f1", 1, { ha: "first" }), floor("f0", 0, { ha: "ground" })], null, ["first", "first"]), "f1");
  assert.equal(chooseFloor(HOUSE, null, ["f1", "first"]), "first");
  // Gone: as the first time. Shown already: it stays.
  assert.equal(chooseFloor(HOUSE, null, ["attic", "attic"]), "ground");
  assert.equal(chooseFloor(HOUSE, "cellar", ["first", "first"]), "cellar");
});

test("as large as the column and the window allow, within reading sizes", () => {
  assert.equal(fitScale(1000, 500, 800, 1000), 0.8);
  assert.equal(fitScale(500, 800, 1000, 1080), 0.95);
  assert.equal(fitScale(200, 100, 1000, 1000), 1.5);
  // Never too small to read: it scrolls instead.
  assert.equal(fitScale(2000, 500, 330, 844), 0.55);
  assert.equal(fitScale(500, 2000, 1000, 700), 0.85);
});

const square = (x, z, w = 4, d = 3) => [[x, z], [x + w, z], [x + w, z + d], [x, z + d]];
const room = (id, points, more = {}) => ({ id, area_id: id, name: id, points, ...more });
const BUILDING = {
  floors: [
    { id: "g", ha_floor: "ground", elevation: 0, name: "Ground", rooms: [room("kitchen", square(0, 0)), room("garden", square(-6, 3, 16, 9), { outdoor: true })], openings: [] },
    { id: "u", ha_floor: "first", elevation: 2.5, name: "First", rooms: [room("bedroom", square(1, 0, 3, 3))], openings: [] },
  ],
};
const AREAS = ["kitchen", "garden", "bedroom", "shed"].map((id) => ({ area_id: id, area_name: id, neighbours: [], floor_id: id === "bedroom" ? "first" : "ground" }));

/** The whole drawn plan of a two-floor home, as the element would make it. */
function drawn(state = {}, building = BUILDING) {
  const el = {
    _plan: { source: "aod", neighbours: {}, placements: [], floors: [], areas: AREAS, building },
    _outlines: false, _drawn: true, _frames: {}, _live: new Map(), _saveSeq: 0, _fit() {}, _hass: { states: {}, user: { is_admin: true } },
    shadowRoot: { activeElement: null, contains: () => false, querySelector: () => null, querySelectorAll: () => [] },
    ...state,
  };
  renderDrawn(el);
  return { el, html: el.shadowRoot.innerHTML };
}

test("every floor is drawn in one frame, the top one's tab first, one shown", () => {
  for (const state of [{}, { _outlines: true }, { devices: true }]) {
    const { el, html } = drawn(state);
    assert.deepEqual(el._frames.g, el._frames.u);
    const sizes = [...html.matchAll(/data-floor="(\w)" data-width="([\d.]+)" data-height="([\d.]+)"/g)];
    assert.deepEqual(sizes.map((s) => s[1]), ["u", "g"]);
    assert.equal(sizes[0].slice(2).join(), sizes[1].slice(2).join());
    assert.deepEqual([...html.matchAll(/data-floor-tab="(\w)"/g)].map((m) => m[1]), ["u", "g"]);
    assert.match(html, /role="tablist"/);
    assert.match(html, /data-floor-panel="u"[^>]*aria-labelledby="floor-tab-0" hidden>/);
    assert.match(html, /data-floor-panel="g"[^>]*aria-labelledby="floor-tab-1">/);
  }
  // The garden is the ground floor's, and in every floor's frame.
  assert.ok(drawn().el._frames.u.width >= 16 * 72);
});

test("one floor has no switcher", () => {
  const { html } = drawn({}, { floors: [BUILDING.floors[0]] });
  assert.doesNotMatch(html, /floor-tab|tabpanel| hidden>/);
});

test("the frame stays put during a drag", () => {
  const { el } = drawn({ _outlines: true });
  const was = el._frame;
  el._dragging = true;
  el._plan = { ...el._plan, building: { floors: [{ ...BUILDING.floors[0], rooms: [room("kitchen", square(20, 20))] }, BUILDING.floors[1]] } };
  renderDrawn(el);
  assert.equal(el._frames.g, was);
  assert.equal(el._frames.u, was);
});

test("a tab says who's on its floor, areas not drawn there included", () => {
  const { el } = drawn();
  const tab = (id) => {
    const says = {};
    return { dataset: { floorTab: id }, says, toggleAttribute: (name, on) => (says.on = on), querySelector: () => says };
  };
  const tabs = [tab("u"), tab("g")];
  el.shadowRoot.querySelectorAll = (selector) => (selector === ".floor-tab" ? tabs : []);
  el._live = new Map([["shed", { occupied: true }], ["bedroom", { occupied: false }]]);
  floorsUpdate(el);
  assert.deepEqual(tabs.map((t) => [t.says.on, t.says.textContent]), [[false, ", nobody here"], [true, ", someone here"]]);
});

/** Stand-ins for the tabs, panels and bar of a two-floor card. */
function card() {
  const node = (dataset, more = {}) => ({
    dataset, attributes: {}, style: {}, hidden: false,
    setAttribute(name, value) { this.attributes[name] = value; },
    focus() { this.focused = true; },
    closest(selector) { return selector === ".floor-tab" && dataset.floorTab ? this : null; },
    ...more,
  });
  const tabs = [node({ floorTab: "u" }), node({ floorTab: "g" })];
  const panels = [node({ floorPanel: "u" }), node({ floorPanel: "g" })];
  const bar = node({});
  const scrollers = { u: { scrollLeft: 0, clientWidth: 300 }, g: { scrollLeft: 120, clientWidth: 300 } };
  const el = {
    _floors: [floor("u", 1, { ha: "first" }), floor("g", 0, { ha: "ground" })],
    _floor: "g",
    _view: { x: 120, y: 0, free: false, width: 300 },
    _drawn: true,
    _outlines: true,
    _outlineRoom: "kitchen",
    _plan: { building: BUILDING },
    shadowRoot: {
      querySelectorAll: (selector) => (selector === ".floor-tab" ? tabs : selector === "[data-floor-panel]" ? panels : selector.startsWith(".editor") ? [bar] : []),
      querySelector: (selector) => (selector.endsWith(".scroller") ? scrollers[panels.find((p) => !p.hidden).dataset.floorPanel] : null),
    },
  };
  return { el, tabs, panels, bar, scrollers };
}

test("arrow keys, Home and End flip, keep the scroll and leave the bar with its floor", () => {
  const { el, tabs, panels, bar, scrollers } = card();
  panels[0].hidden = true;
  const press = (tab, key) => {
    const event = { key, target: tabs[tab], preventDefault() { this.done = true; } };
    assert.equal(floorKey(el, event), true);
    return event;
  };
  assert.equal(press(1, "ArrowUp").done, true);
  assert.equal(el._floor, "u");
  assert.deepEqual(panels.map((p) => p.hidden), [false, true]);
  assert.deepEqual(tabs.map((t) => [t.attributes["aria-selected"], t.tabIndex]), [["true", 0], ["false", -1]]);
  assert.equal(tabs[0].focused, true);
  assert.equal(scrollers.u.scrollLeft, 120);
  // The room picked is downstairs: its bar is out of sight, and still picked.
  assert.equal(bar.style.visibility, "hidden");
  press(0, "End");
  assert.equal(el._floor, "g");
  assert.equal(bar.style.visibility, "");
  assert.equal(el._outlineRoom, "kitchen");
  press(1, "Home");
  assert.equal(el._floor, "u");
  press(0, "ArrowDown");
  assert.equal(el._floor, "g");
  // A tab's other keys are never the plan's (Delete would remove a corner).
  assert.equal(press(1, "Delete").done, undefined);
  // Not under a drag.
  el._dragging = true;
  press(1, "ArrowUp");
  assert.equal(el._floor, "g");
});

test("the floor picked is remembered, and a refused storage is no harm", () => {
  const kept = {};
  globalThis.localStorage = { setItem: (k, v) => (kept[k] = v), getItem: (k) => kept[k] ?? null };
  const { el } = card();
  showFloor(el, "u");
  assert.deepEqual(JSON.parse(kept[STORE]), ["u", "first"]);
  assert.equal(chooseFloor(el._floors, null), "u");
  const refuse = () => {
    throw new Error("refused");
  };
  globalThis.localStorage = { setItem: refuse, getItem: refuse };
  showFloor(el, "g");
  assert.equal(chooseFloor(el._floors, null), "g");
  delete globalThis.localStorage;
  hideElsewhere(el);
});

test("a room drawn on another floor isn't lost to a second drawing", () => {
  let drawnAgain = 0;
  const { el } = card();
  Object.assign(el, { _outlines: true, _trace: { floor: "g", points: square(0, 0), rooms: [] }, _renderDrawn: () => (drawnAgain += 1) });
  el.shadowRoot.querySelector = () => null;
  const begin = { closest: (selector) => (selector === "[data-trace]" ? { dataset: { trace: "start", floorId: "u" } } : null) };
  traceLayer.click(el, { target: begin });
  assert.equal(el._trace.floor, "g");
  assert.equal(el._trace.points.length, 4);
  assert.match(el._note, /Finish or stop the room/);
  assert.equal(el._floor, "g");
  assert.equal(drawnAgain, 1);
});

/** A shown scroller 300 wide over a plan 700, its indoor room from 400 to 600. */
function scrolling(more = {}) {
  let left = 0;
  const box = (x, w) => ({ left: x - left, right: x + w - left, top: 0, bottom: 100 });
  const scroller = {
    clientWidth: 300,
    scrollTop: 0,
    get scrollLeft() {
      return left;
    },
    set scrollLeft(v) {
      left = Math.max(0, Math.min(400, v));
    },
    querySelectorAll: () => [{ getBoundingClientRect: () => box(400, 200) }],
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 300, height: 100 }),
  };
  const el = { _view: null, shadowRoot: { querySelector: () => scroller }, ...more };
  return { el, scroller };
}

test("a plan too wide opens on the house, and stays where the user scrolls it", () => {
  const { el, scroller } = scrolling();
  placeView(el);
  assert.equal(scroller.scrollLeft, 350);
  // A redraw makes a new scroller at the start: it's put back.
  scroller.scrollLeft = 0;
  placeView(el);
  assert.equal(scroller.scrollLeft, 350);
  scroller.scrollLeft = 20;
  viewScrolled(el, { target: scroller });
  assert.equal(el._view.free, false);
  scroller.clientWidth = 280;
  scroller.scrollLeft = 0;
  placeView(el);
  assert.equal(scroller.scrollLeft, 20);
});

test("the card's own scrolling isn't the user's, and nothing is centred mid-edit", () => {
  const { el, scroller } = scrolling();
  placeView(el);
  viewScrolled(el, { target: scroller });
  assert.equal(el._view.free, true);
  el._outlines = true;
  scroller.clientWidth = 200;
  scroller.scrollLeft = 0;
  placeView(el);
  assert.equal(scroller.scrollLeft, 350);
});
