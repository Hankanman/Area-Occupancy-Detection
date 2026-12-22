// The dialog of a held device (frontend/panel/device-dialog.js, #937) as it
// behaves: what its controls ask for, and when it closes, over a stand-in DOM.
import assert from "node:assert/strict";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { liveLayer } = await import(`${panel}/floor-plan-live.js`);
const { beside, closeDialog, dialogHtml, dialogModel, openDialog, updateDialog } = await import(`${panel}/device-dialog.js`);

/** Something that keeps its listeners, as the document and elements do. */
const target = (more = {}) => {
  const heard = new Map();
  return {
    heard,
    addEventListener: (type, fn) => heard.set(type, [...(heard.get(type) ?? []), fn]),
    removeEventListener: (type, fn) => heard.set(type, (heard.get(type) ?? []).filter((f) => f !== fn)),
    fire: (type, event) => (heard.get(type) ?? []).forEach((fn) => fn(event)),
    count: (type) => (heard.get(type) ?? []).length,
    ...more,
  };
};

const PLUG = { id: "p", device_id: "d", kind: "other", name: "Plug" };

/** A plan element with one plug, and a document for its dialog. */
function setup() {
  const calls = [];
  const sent = [];
  const world = { calls, sent };
  const control = (name, value) => ({
    name,
    hidden: false,
    hasAttribute: (a) => a === name,
    getAttribute: () => value,
    focus() {
      world.root.activeElement = this;
    },
  });
  globalThis.CSS = { escape: (s) => String(s) };
  globalThis.CSSStyleSheet = class {
    replaceSync() {}
  };
  globalThis.requestAnimationFrame = (fn) => (world.frame = fn);
  globalThis.innerWidth = 1600;
  globalThis.innerHeight = 900;
  globalThis.document = target({
    createElement: () => {
      const error = { innerHTML: "" };
      const toggle = control("data-toggle", "switch.plug");
      const state = { textContent: "" };
      const row = {
        dataset: { entity: "switch.plug" },
        querySelector: (s) => ({ ".state": state, "ha-state-icon": {}, "[data-toggle]": toggle })[s] ?? null,
      };
      const close = control("data-close", "");
      const root = target({
        activeElement: null,
        innerHTML: "",
        querySelector: (s) => (s === ".error" ? error : s === "[data-close]" ? close : s.startsWith("[data-toggle") ? toggle : null),
        querySelectorAll: (s) => (s === "li[data-entity]" ? [row] : [close, toggle]),
      });
      const host = target({ style: {}, offsetHeight: 200, setAttribute() {}, attachShadow: () => root, remove: () => (world.removed = true) });
      Object.assign(world, { root, host, error, toggle, close, row, state });
      return host;
    },
    body: { append() {} },
  });
  const icon = { isConnected: true, focus: () => (world.refocused = true), getBoundingClientRect: () => ({ left: 100, top: 100, right: 132, bottom: 132 }) };
  const el = {
    isConnected: true,
    _plan: { placements: [{ ...PLUG }] },
    _hass: {
      devices: { d: { name: "Plug" } },
      entities: { "switch.plug": { entity_id: "switch.plug", device_id: "d" } },
      states: { "switch.plug": { entity_id: "switch.plug", state: "off", attributes: {} } },
      callService: (...args) => calls.push(args),
    },
    shadowRoot: { querySelector: () => icon },
    getRootNode: () => ({ append() {} }),
    dispatchEvent: (e) => sent.push(e.type),
  };
  openDialog(el, "p");
  return Object.assign(world, { el, icon });
}

const key = (name, more = {}) => ({
  key: name,
  prevented: false,
  preventDefault() {
    this.prevented = true;
  },
  stopPropagation() {},
  ...more,
});
const tick = () => new Promise((resolve) => setTimeout(resolve, 5));

test("a switch turns the way it was flipped", async () => {
  const w = setup();
  for (const checked of [true, false]) {
    w.toggle.checked = checked;
    w.root.fire("change", { target: { closest: () => ({ dataset: { toggle: "switch.plug" }, checked }) } });
  }
  await tick();
  assert.deepEqual(w.calls.map((c) => c.slice(0, 2)), [["switch", "turn_on"], ["switch", "turn_off"]]);
  closeDialog();
});

test("a refusal is shown escaped, and the switch goes back", async () => {
  const w = setup();
  w.el._hass.callService = () => Promise.reject({ message: "<b>no</b>" });
  w.toggle.checked = true;
  w.root.fire("change", { target: { closest: () => ({ dataset: { toggle: "switch.plug" }, checked: true }) } });
  await tick();
  assert.match(w.error.innerHTML, /&lt;b&gt;no&lt;\/b&gt;/);
  assert.doesNotMatch(w.error.innerHTML, /<b>/);
  assert.equal(w.toggle.checked, false);
  closeDialog();
});

test("the heading and rows are escaped, and a switch is named for its input", () => {
  const html = dialogHtml({ name: "<img>", message: "", groups: [{ title: "", rows: [{ id: "switch.a", name: "<i>" }] }] });
  assert.doesNotMatch(html, /<img>|<i>/);
  assert.match(html, /<ha-switch data-toggle="switch.a"><span class="sr">&lt;i&gt;<\/span><\/ha-switch>/);
});

test("an unavailable entity has no control, and loses the focus to Close", () => {
  const w = setup();
  assert.equal(w.toggle.hidden, false);
  w.toggle.focus();
  w.el._hass = { ...w.el._hass, states: { "switch.plug": { entity_id: "switch.plug", state: "unavailable", attributes: {} } } };
  updateDialog(w.el);
  assert.equal(w.toggle.hidden, true);
  assert.equal(w.root.activeElement, w.close);
  closeDialog();
});

test("a redraw keeps the focus on the same control, else on Close", async () => {
  const w = setup();
  // As a browser does: new markup drops the focus.
  let html = w.root.innerHTML;
  Object.defineProperty(w.root, "innerHTML", {
    get: () => html,
    set: (value) => ((html = value), (w.root.activeElement = null)),
  });
  w.toggle.focus();
  w.el._hass = { ...w.el._hass, devices: { d: { name: "Renamed" } } };
  w.el._plan = { placements: [{ ...PLUG, name: "Renamed" }] };
  updateDialog(w.el);
  assert.equal(w.root.activeElement, w.toggle);
  // A new ha-switch can't take the focus until it has drawn.
  let drawn;
  w.toggle.updateComplete = new Promise((resolve) => (drawn = resolve));
  w.el._hass = { ...w.el._hass, devices: { d: { name: "Again" } } };
  w.el._plan = { placements: [{ ...PLUG, name: "Again" }] };
  updateDialog(w.el);
  assert.equal(w.root.activeElement, null);
  drawn();
  await tick();
  assert.equal(w.root.activeElement, w.toggle);
  closeDialog();
});

test("disabled while open, it says so", () => {
  const w = setup();
  w.el._hass = { ...w.el._hass, devices: { d: { name: "Plug", disabled_by: "user" } }, entities: {}, states: {} };
  updateDialog(w.el);
  assert.match(w.root.innerHTML, /disabled in Home Assistant/);
  assert.match(dialogModel(w.el._hass, PLUG).message, /disabled/);
  closeDialog();
});

test("a held key doesn't repeat a control", () => {
  const w = setup();
  for (const name of ["Enter", " "]) {
    const once = key(name, { repeat: false });
    w.root.fire("keydown", once);
    assert.equal(once.prevented, false);
    const again = key(name, { repeat: true });
    w.root.fire("keydown", again);
    assert.equal(again.prevented, true);
  }
  closeDialog();
});

test("Tab past either end closes, back to the icon; inside it moves on", () => {
  for (const shiftKey of [false, true]) {
    const w = setup();
    w.root.activeElement = shiftKey ? w.toggle : w.close;
    const inner = key("Tab", { shiftKey });
    w.root.fire("keydown", inner);
    assert.equal(w.removed, undefined);
    w.root.activeElement = shiftKey ? w.close : w.toggle;
    const out = key("Tab", { shiftKey });
    w.root.fire("keydown", out);
    assert.deepEqual([out.prevented, w.removed, w.refocused], [true, true, true]);
  }
});

test("focus taken elsewhere closes it", () => {
  const w = setup();
  w.host.fire("focusout", { relatedTarget: null });
  w.host.fire("focusout", { relatedTarget: w.el });
  assert.equal(w.removed, undefined, "nor into its plan, where a touch hold's focus goes");
  w.host.fire("focusout", { relatedTarget: {} });
  assert.equal(w.removed, true);
});

test("closing removes every listener on the document, and Escape refocuses", () => {
  const w = setup();
  assert.equal(document.count("pointerdown"), 1);
  document.fire("keydown", key("a"));
  assert.equal(w.removed, undefined);
  document.fire("keydown", key("Escape"));
  assert.deepEqual([w.removed, w.refocused], [true, true]);
  assert.equal(document.count("pointerdown") + document.count("keydown"), 0);
});

test("a press outside on the plan closes it and its click goes nowhere", async () => {
  const w = setup();
  document.fire("pointerdown", { button: 0, composedPath: () => [w.host] });
  assert.equal(w.removed, undefined, "its own press");
  document.fire("pointerdown", { button: 0, composedPath: () => [w.el] });
  assert.equal(w.removed, true);
  let stopped = 0;
  const click = { detail: 1, stopPropagation: () => (stopped += 1), preventDefault() {} };
  document.fire("click", click);
  assert.equal(stopped, 1);
  document.fire("click", click);
  assert.equal(stopped, 1, "that one only");
  await tick();
  assert.equal(document.count("pointerdown"), 0);
});

test("leaving the plain view closes it, as does the plan going", () => {
  for (const mode of ["devices", "_outlines"]) {
    const w = setup();
    w.el[mode] = true;
    liveLayer.states(w.el);
    assert.equal(w.removed, true, mode);
  }
  for (const change of [{ isConnected: false }, { devices: true }]) {
    const w = setup();
    Object.assign(w.el, change);
    w.frame();
    assert.equal(w.removed, true, JSON.stringify(change));
  }
});

test("scrolled out of sight, its icon takes it along", () => {
  let seen;
  globalThis.IntersectionObserver = class {
    constructor(fn) {
      seen = fn;
    }
    observe() {}
    disconnect() {}
  };
  const w = setup();
  seen([{ isIntersecting: true }]);
  assert.equal(w.removed, undefined);
  seen([{ isIntersecting: false }]);
  assert.equal(w.removed, true);
  delete globalThis.IntersectionObserver;
});

test("wherever the icon has gone, the box stays in the window", () => {
  const size = { width: 340, height: 300 };
  const at = (left, top) => ({ left, top, right: left + 32, bottom: top + 32 });
  for (const view of [{ width: 390, height: 844 }, { width: 1600, height: 900 }]) {
    for (const [x, y] of [[180, -300], [180, 1400], [2000, 300], [-500, 300]]) {
      const spot = beside(at(x, y), size, view);
      const height = Math.min(size.height, spot.maxHeight);
      assert.ok(spot.left >= 0 && spot.left + size.width <= view.width, `${x} ${y}: ${spot.left}`);
      assert.ok(spot.top >= 0 && spot.top + height <= view.height, `${x} ${y}: ${spot.top}`);
    }
  }
});
