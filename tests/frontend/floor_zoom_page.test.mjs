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
const { layoutTiles } = await import(`${panel}/floor-plan-labels.js`);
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

test("a zoom dismissed stays dismissed, and leaving the tab forgets it", () => {
  const state = { data: null, coverageDraft: {}, zoomed: { ...LOOKED } };
  const shown = { zoomed: null, remove() {} };
  const page = Object.assign(Object.create(Panel.prototype), { _tab: "plan", _plan: state, _planElement: () => shown, _renderContent() {} });
  // The element is unzoomed: what the page held before is not brought back.
  page._renderPlanFrame();
  assert.equal(state.zoomed, null);
  // A redraw of the whole page, with the element there and after it's gone.
  const content = () => {
    state.zoomed = { ...LOOKED };
    try {
      page._renderContent = Panel.prototype._renderContent;
      page._renderContent();
    } catch {
      // Only the line that carries the zoom is under test.
    }
    return state.zoomed;
  };
  Object.assign(page, { _content: { style: {} }, _body: {}, _data: {}, _renderNotice: () => "", _planFrameKey: () => "", _focusedControl: () => null });
  Object.defineProperty(page, "shadowRoot", { value: { activeElement: null } });
  assert.equal(content(), null);
  page._planElement = () => null;
  assert.deepEqual(content(), LOOKED);
  page._tab = "overview";
  assert.equal(content(), null);
});

test("the element's keys reach the zoom", () => {
  const made = new Plan();
  made._drawn = false;
  made._fitted = 0.5;
  const looked = { dataset: { scale: "0.5", floor: "g" }, getBoundingClientRect: () => ({ left: 0, top: 0 }) };
  const box = { querySelector: () => looked, getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) };
  made.shadowRoot.querySelector = (s) => (s.endsWith(".scroller") ? box : null);
  let scaled = 0;
  Object.assign(made, { _applyScale: (s) => (scaled = s), _settleZoom() {}, toggleAttribute() {}, hasAttribute: () => false, _origin: {} });
  Object.assign(looked, { style: {} });
  Object.assign(box, { style: {} });
  made._onKey({ key: "+", target: { closest: (s) => (s === ".floors" ? {} : null) }, preventDefault() {} });
  assert.equal(scaled, 0.8);
});

test("a sketch tile too small to read on a phone drops its name too", () => {
  const name = { hidden: false, scrollWidth: 80, clientWidth: 20 };
  const tile = {
    scrollHeight: 10, clientHeight: 40,
    querySelector: (s) => (s === ".name" ? name : null),
    closest: () => ({ style: { getPropertyValue: () => "1" } }),
  };
  const el = { hasAttribute: (a) => a === "stacked", shadowRoot: { querySelectorAll: () => [tile] } };
  layoutTiles(el);
  assert.equal(name.hidden, true);
  // Cut short but readable, it stays; so does any name on a desktop.
  name.clientWidth = 60;
  layoutTiles(el);
  assert.equal(name.hidden, false);
  name.clientWidth = 20;
  el.hasAttribute = () => false;
  layoutTiles(el);
  assert.equal(name.hidden, false);
});

test("an arrange drag holds the zoom and the card until it is let go", () => {
  const on = {};
  const listen = (target) =>
    Object.assign(target, {
      addEventListener: (type, fn) => (on[type] = fn),
      removeEventListener: (type) => delete on[type],
    });
  const plan = { dataset: { floor: "g", scale: "1" }, getBoundingClientRect: () => ({ left: 0, top: 0, right: 0 }) };
  const tile = listen({
    dataset: { areaId: "a" }, style: {}, classList: { add() {}, remove() {} }, focus() {}, setPointerCapture() {},
    closest: (s) => (s === ".plan" ? plan : s.startsWith(".tile") ? tile : null),
  });
  const handle = { closest: () => plan, classList: { add() {} }, dataset: { wall: "0" } };
  const [add, remove] = [globalThis.addEventListener, globalThis.removeEventListener];
  listen(globalThis);
  globalThis.getComputedStyle = () => ({ direction: "ltr" });
  const el = {
    _editing: true, _rects: { a: { x: 1, y: 1, w: 2, h: 2 } }, _floorOf: new Map([["a", "g"]]), _origin: { g: { x: 0, y: 0 } },
    _walls: { g: [{ vertical: true }] }, _plan: { areas: [] }, _layouts: new Map([["g", {}]]), _render() {},
    shadowRoot: { querySelector: () => null },
  };
  try {
    for (const target of [tile, { closest: (s) => (s.startsWith(".handle") ? handle : null) }]) {
      sketchPointerDown(el, { button: 0, pointerId: 1, clientX: 0, clientY: 0, preventDefault() {}, target });
      assert.equal(el._dragging, true);
      el._cancelDrag();
      assert.equal(el._dragging, false);
    }
  } finally {
    [globalThis.addEventListener, globalThis.removeEventListener] = [add, remove];
  }
});
