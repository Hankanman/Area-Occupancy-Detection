// The zoom (#940) as the page and the element carry it: kept when the card or
// its element is replaced, forgotten on leaving the tab.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.ResizeObserver ??= class {
  observe() {}
  disconnect() {}
};
globalThis.HTMLElement = class {
  attachShadow() {
    this.shadowRoot = { addEventListener() {}, querySelector: () => null, querySelectorAll: () => [] };
    return this.shadowRoot;
  }
};
const defined = new Map();
globalThis.customElements = { get: (name) => defined.get(name), define: (name, type) => defined.set(name, type), whenDefined: () => new Promise(() => {}) };
globalThis.window = globalThis;
window.customCards = [];
globalThis.CSS ??= { escape: (s) => String(s) };

const panel = "../../custom_components/area_occupancy/frontend/panel";
await import(`${panel}/area-occupancy-panel.js`);
await import(`${panel}/floor-plan.js`);
const { sketchPointerDown } = await import(`${panel}/floor-plan-sketch.js`);
const Panel = defined.get("area-occupancy-panel");
const Plan = defined.get("aod-floor-plan");

const LOOKED = { scale: 1.2, x: 3, z: 2 };

test("the card drawn anew keeps what was looked at", () => {
  const state = { data: null, coverageDraft: {} };
  const old = { zoomed: { ...LOOKED }, removed: false, remove: () => (old.removed = true) };
  const page = Object.assign(Object.create(Panel.prototype), { _tab: "plan", _plan: state, _planElement: () => (old.removed ? null : old), _renderContent() {} });
  page._renderPlanFrame();
  assert.deepEqual(state.zoomed, LOOKED);
  const made = new Plan();
  made.style = {};
  made.toggleAttribute = () => {};
  page._data = { areas: [] };
  page._fillPlan(made, null);
  assert.deepEqual(made.zoomed, LOOKED);
  // A copy: the new element's gestures aren't the old state's.
  assert.notEqual(made.zoomed, state.zoomed);
});

test("an arrange drag is given back to a second finger", () => {
  const on = {};
  const tile = {
    dataset: { areaId: "a" }, style: {}, classList: { add() {}, remove() {} },
    focus() {}, setPointerCapture() {},
    addEventListener: (type, fn) => (on[type] = fn),
    removeEventListener: (type) => delete on[type],
    closest: (s) => (s === ".plan" ? { dataset: { scale: "1" }, getBoundingClientRect: () => ({ left: 0, top: 0, right: 0 }) } : s.startsWith(".tile") ? tile : null),
  };
  globalThis.getComputedStyle = () => ({ direction: "ltr" });
  const el = {
    _editing: true,
    _rects: { a: { x: 1, y: 1, w: 2, h: 2 } },
    _floorOf: new Map([["a", "g"]]),
    _origin: { g: { x: 0, y: 0 } },
    shadowRoot: { querySelector: () => null },
  };
  sketchPointerDown(el, { button: 0, pointerId: 1, clientX: 10, clientY: 10, target: tile, preventDefault() {} });
  const home = tile.style.insetInlineStart;
  tile.style.insetInlineStart = "999px";
  el._cancelDrag();
  assert.notEqual(tile.style.insetInlineStart, "999px");
  assert.equal(tile.style.insetInlineStart.endsWith("px"), true, home);
  assert.deepEqual([Object.keys(on), el._cancelDrag], [[], null]);
});

test("a wall drag is given back to a second finger too", () => {
  const window = {};
  const [add, remove] = [globalThis.addEventListener, globalThis.removeEventListener];
  globalThis.addEventListener = (type, fn) => (window[type] = fn);
  globalThis.removeEventListener = (type) => delete window[type];
  globalThis.getComputedStyle = () => ({ direction: "ltr" });
  const plan = { dataset: { floor: "g", scale: "1" } };
  const handle = { closest: () => plan, classList: { add() {} }, dataset: { wall: "0" } };
  const start = {};
  let drawn = 0;
  const el = {
    _editing: true,
    _walls: { g: [{ vertical: true }] },
    _plan: { areas: [] },
    _floorOf: new Map(),
    _layouts: new Map([["g", start]]),
    _render: () => (drawn += 1),
  };
  try {
    sketchPointerDown(el, { button: 0, clientX: 0, clientY: 0, preventDefault() {}, target: { closest: (s) => (s.startsWith(".handle") ? handle : null) } });
    el._cancelDrag();
    assert.deepEqual([el._layouts.get("g") === start, drawn, Object.keys(window), el._cancelDrag], [true, 1, [], null]);
  } finally {
    [globalThis.addEventListener, globalThis.removeEventListener] = [add, remove];
  }
});
