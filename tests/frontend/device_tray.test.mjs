// The column beside the plan (frontend/panel/device-tray.js and plan-
// devices.js, #936): what each control asks for, what a refresh may draw over,
// and what the page saves.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
let css = "";
globalThis.CSSStyleSheet ??= class {
  replaceSync(text) {
    css += text.replace(/\/\*[\s\S]*?\*\//g, "");
  }
};
const windowListeners = {};
globalThis.addEventListener = (type, fn) => (windowListeners[type] ??= new Set()).add(fn);
globalThis.removeEventListener = (type, fn) => windowListeners[type]?.delete(fn);
globalThis.HTMLElement = class {
  attachShadow() {
    this.listeners = {};
    this.hosts = {};
    this.shadowRoot = {
      found: new Map(),
      activeElement: null,
      querySelector: (selector) => this.shadowRoot.found.get(selector) ?? null,
      addEventListener: (type, fn) => (this.listeners[type] = fn),
    };
    return this.shadowRoot;
  }
  dispatchEvent(e) {
    this.sent.push(e.detail);
  }
  addEventListener(type, fn) {
    this.hosts[type] = fn;
  }
  removeEventListener(type) {
    delete this.hosts[type];
  }
  setPointerCapture() {}
};
let Tray;
globalThis.customElements = { get: () => undefined, define: (_, cls) => (Tray = cls) };

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { holdFocus, onPlanDevice, planState, syncDevices } = await import(`${panel}/plan-devices.js`);

const SQUARE = [[0, 0], [4, 0], [4, 4], [0, 4]];
const PIR = { id: "p1", device_id: "d1", floor_id: "g", x: 2, z: 2, y: null, room_id: "r", name: "Hall PIR", kind: "motion", kind_default: true, fov: 110, fov_default: true, reach: 7, reach_default: true, rotation: null };
const DATA = { areas: [], building: { floors: [{ id: "g", height: 2.5, rooms: [{ id: "r", area_id: "hall", points: SQUARE }] }] }, placements: [PIR] };
const LAMP = { device_id: "d9", area_id: "hall", kind: "light", name: "Lamp" };

const tray = (more = {}) => {
  const el = new Tray();
  el.sent = [];
  return Object.assign(el, { data: DATA, picked: "p1", unplaced: [LAMP] }, more);
};

const field = (name, value, id = "p1") => ({ value, defaultValue: "", dataset: { device: id }, type: "text", getAttribute: () => name, closest: () => null });
const change = (el, name, value) => {
  const node = field(name, value);
  el.listeners.change({ target: node });
  return node;
};
const click = (el, name, more = {}) => {
  const button = { dataset: {}, classList: { contains: () => false }, getAttribute: () => name, ...more };
  el.listeners.click({ target: { closest: () => button } });
};

test("a field saves only itself, 1.5 or 1,5, and only emptied is it forgotten", () => {
  const el = tray({ render() {} });
  change(el, "y", "1,5");
  change(el, "y", " 2.4 ");
  change(el, "rotation", "-90");
  change(el, "fov", "");
  change(el, "kind", "presence");
  change(el, "kind", "");
  change(el, "tap", "switch.a");
  change(el, "tap", "");
  assert.deepEqual(el.sent.map((d) => d.placement), [
    { id: "p1", y: 1.5 },
    { id: "p1", y: 2.4 },
    { id: "p1", rotation: 270 },
    { id: "p1", fov: null },
    { id: "p1", kind: "presence" },
    { id: "p1", kind: null },
    { id: "p1", tap: "switch.a" },
    { id: "p1", tap: null },
  ]);
});

test("what isn't a number, or is out of range, is refused with why and nothing sent", () => {
  const el = tray({ render() {} });
  for (const typed of ["--3", "1e", "3e0", "1.5.2", "2 m", "0x10", "Infinity", "."]) {
    const node = change(el, "y", typed);
    assert.equal(el.refused, "Height takes a number, such as 1.5. It hasn't been changed.", typed);
    assert.equal(node.value, typed);
  }
  change(el, "fov", "5");
  assert.equal(el.refused, "Field of view goes from 10 to 360.");
  change(el, "y", "21");
  change(el, "y", "-1");
  change(el, "reach", "51");
  assert.deepEqual(el.sent, []);
});

test("a saved field is clean again, so a refresh may draw over it", () => {
  const el = tray({ render() {} });
  const node = change(el, "rotation", "-90");
  assert.deepEqual([node.value, node.defaultValue], ["270", "270"]);
  assert.equal(el._holds({ querySelector: () => node }), false);
  assert.equal(el._holds({ querySelector: () => ({ value: "2", defaultValue: "" }) }), true);
  const focused = { value: "", defaultValue: "" };
  el.shadowRoot.activeElement = focused;
  assert.equal(el._holds({ querySelector: () => focused }), true);
  assert.equal(el._holds({ querySelector: () => null }), false);
});

/** The bar as the tray draws it: each part's slot, its field as typed in. */
function bar(el) {
  const slots = new Map();
  const panelNode = {
    contains: () => false,
    set innerHTML(html) {
      slots.clear();
      for (const part of html.split('<div data-slot="').slice(1)) {
        const name = part.slice(0, part.indexOf('"'));
        const slot = {
          typed: null,
          innerHTML: part.slice(part.indexOf(">") + 1),
          contains: () => false,
          querySelector: () => slot.typed,
        };
        slots.set(name, slot);
      }
    },
    querySelector: (selector) => slots.get(selector.match(/data-slot="(\w+)"/)?.[1]) ?? null,
  };
  el.shadowRoot.found.set(".panel", panelNode);
  return slots;
}

test("a slow reply never replaces the field being typed in, but the rest follows", () => {
  const el = tray();
  const slots = bar(el);
  el._renderPanel();
  const typed = { value: "270", defaultValue: "" };
  slots.get("rotation").typed = typed;
  const before = slots.get("rotation").innerHTML;
  el.data = { ...DATA, placements: [{ ...PIR, rotation: 205, y: 2, name: "Renamed" }] };
  el._renderPanel();
  assert.equal(slots.get("rotation").innerHTML, before);
  assert.match(slots.get("what").innerHTML, /Renamed/);
  assert.match(slots.get("y").innerHTML, /value="2"/);
  // Saved: the next draw brings it up to date.
  typed.defaultValue = "270";
  el._renderPanel();
  assert.match(slots.get("rotation").innerHTML, /value="205"/);
  // Another device is another bar.
  el.picked = null;
  el._renderPanel();
  assert.deepEqual([...slots.keys()], ["note", "hint"]);
});

test("what's assumed shows as assumed, never as a value", () => {
  const el = tray();
  const html = (p) => el._deviceParts(p).map(([, part]) => part).join("");
  assert.match(html(PIR), /name="fov"[^>]*value="" placeholder="110, assumed"/);
  assert.match(html(PIR), /name="reach"[^>]*value="" placeholder="7, assumed"/);
  assert.match(html(PIR), /name="y"[^>]*value="" placeholder="not said"/);
  assert.match(html(PIR), /Motion \(assumed\)/);
  assert.match(html(PIR), /data-height="2.2">Use the usual 2.2 m/);
  assert.doesNotMatch(html(PIR), /type="number"/);
  const said = html({ ...PIR, y: 2, fov: 90, fov_default: false, kind_default: false });
  assert.match(said, /name="fov"[^>]*value="90"/);
  assert.doesNotMatch(said, /Use the usual|\(assumed\)/);
  assert.doesNotMatch(html({ ...PIR, kind: "light", fov: null, reach: null }), /name="rotation"/);
});

const HOSTILE = '<img src=x onerror=alert(1)>';

test("names are escaped everywhere they are drawn", () => {
  const el = tray({ areaName: () => HOSTILE, holding: { ...LAMP, name: HOSTILE } });
  const device = { ...LAMP, name: HOSTILE, manufacturer: HOSTILE, device_id: '"d' };
  const slots = bar(el);
  el.note = HOSTILE;
  el.holding = null;
  el.data = { ...DATA, placements: [{ ...PIR, name: HOSTILE, orphaned: true }] };
  el._renderPanel();
  const drawn = [
    el._listHtml([device], new Map()),
    ((el.holding = device), el._placeControls()),
    slots.get("note").innerHTML,
    slots.get("what").innerHTML,
  ];
  for (const html of drawn) {
    assert.doesNotMatch(html, /<img/);
    assert.match(html, /&lt;img/);
  }
});

test("what's on the plan, or on its way there, is off the list even if the list is older", () => {
  const unplaced = [{ device_id: "d1" }, { device_id: "d9" }, { device_id: "d8" }, { device_id: "d7" }];
  const data = { ...DATA, placements: [PIR, { id: "p2", device_id: "d7", entity_id: "light.one" }] };
  const el = tray({ data, unplaced, placing: [{ device: { device_id: "d8" } }] });
  // One entity of a device placed leaves the device to place.
  assert.deepEqual(el.available().map((d) => d.device_id), ["d9", "d7"]);
});

test("the usual height, Remove, Close and Place in room ask for just that", () => {
  const el = tray();
  click(el, "usual", { dataset: { height: "2.2" } });
  click(el, "remove");
  click(el, "close");
  el.holding = LAMP;
  el.putInRoom("r");
  const [usual, remove, close, place] = el.sent;
  assert.deepEqual(usual, { do: "save", placement: { id: "p1", y: 2.2 } });
  assert.deepEqual(remove, { do: "delete", id: "p1" });
  assert.deepEqual(close, { do: "close" });
  assert.deepEqual([place.do, place.device.device_id, place.at.floor_id], ["place", "d9", "g"]);
  assert.ok(Math.hypot(place.at.x - 2, place.at.z - 2) > 1);
});

test("no free spot in the room is said, and nothing sent", () => {
  const data = { ...DATA, building: { floors: [{ id: "g", rooms: [{ id: "r", area_id: "hall", points: [[0, 0], [0.001, 0], [0.001, 0.001]] }] }] }, placements: [] };
  const el = tray({ data, holding: LAMP, render() {} });
  data.placements = Array.from({ length: 4 }, () => ({ floor_id: "g", x: 0.001, z: 0 })).concat({ floor_id: "g", x: 0, z: 0 });
  const said = [];
  el.say = (text) => said.push(text);
  el.putInRoom("r");
  assert.deepEqual(el.sent, []);
  assert.match(el.refused, /no free spot/);
  assert.deepEqual(said, [el.refused]);
});

const row = (id) => ({ dataset: { device: id }, classList: { contains: (c) => c === "row" } });

test("a key picks a row even after a mouse press; a followed press's click doesn't", () => {
  const el = tray({ _pressed: true });
  const press = (detail) => el.listeners.click({ detail, target: { closest: () => row("d9") } });
  press(1);
  assert.deepEqual(el.sent, []);
  press(0);
  assert.deepEqual(el.sent, [{ do: "hold", device: LAMP }]);
  el.holding = LAMP;
  press(0);
  assert.deepEqual(el.sent.at(-1), { do: "hold", device: null });
});

/** A press on a row, through the plan's own drag helper. */
function press(el, more = {}) {
  el.listeners.pointerdown({ pointerType: "mouse", button: 0, pointerId: 1, clientX: 0, clientY: 0, preventDefault() {}, target: { closest: (s) => (s === ".row" ? row("d9") : null) }, ...more });
}

test("pressing a row picks it, dragging it places it, and Escape or a second finger cancels", () => {
  globalThis.document = { createElement: () => ({ style: {}, classList: { toggle() {} }, remove() {} }) };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.innerHeight = 1000;
  const el = tray({ render() {}, at: () => ({ floor_id: "g", x: 1, z: 3 }) });
  el.shadowRoot.append = () => {};
  press(el);
  el.hosts.pointerup({ pointerId: 1 });
  assert.deepEqual(el.sent.pop(), { do: "hold", device: LAMP });

  press(el);
  el.hosts.pointermove({ pointerId: 1, clientX: 300, clientY: 300 });
  el.hosts.pointerup({ pointerId: 1 });
  assert.deepEqual(el.sent.pop(), { do: "place", device: LAMP, at: { floor_id: "g", x: 1, z: 3 } });

  for (const cancel of [
    () => [...windowListeners.keydown].at(-1)({ key: "Escape", preventDefault() {}, stopPropagation() {} }),
    () => press(el),
    () => el.disconnectedCallback(),
  ]) {
    press(el);
    el.hosts.pointermove({ pointerId: 1, clientX: 300, clientY: 300 });
    cancel();
    assert.equal(el._cancelDrag, null);
    assert.equal(el.hosts.pointerup, undefined);
    assert.deepEqual(el.sent, []);
  }
  delete globalThis.requestAnimationFrame;
});

test("Escape stops Placing wherever the focus is, and only while placing", () => {
  const el = tray();
  el.connectedCallback();
  const escape = () => [...windowListeners.keydown].at(-1)({ key: "Escape", preventDefault() {} });
  escape();
  assert.deepEqual(el.sent, []);
  el.holding = LAMP;
  escape();
  assert.deepEqual(el.sent, [{ do: "hold", device: null }]);
  el.disconnectedCallback();
  assert.equal(windowListeners.keydown.has(el._escape), false);
});

/** The page, its saves and listings caught. */
const page = (state = {}) => {
  const listed = [];
  const slot = { append: (t) => (t.parentElement = slot), previousElementSibling: null };
  const p = {
    _plan: { devices: true, data: DATA, ...state },
    changes: [],
    listed,
    _planElement: () => null,
    _content: { querySelector: () => slot },
    _hass: { areas: {}, callWS: () => new Promise((resolve) => listed.push(resolve)) },
    _changePlan: (message, seq, kept, refused) => p.changes.push({ message, kept, refused }),
  };
  const el = tray();
  el.render = () => {};
  el.said = [];
  el.say = (text) => el.said.push(text);
  el.focused = 0;
  el.focusSearch = () => (el.focused += 1);
  p._plan.tray = el;
  return p;
};

test("the column is below the plan when the frame is stacked", () => {
  const below = (stacked) => {
    const p = page();
    p._planElement = () => ({ hasAttribute: () => stacked });
    p._plan.tray.toggleAttribute = (name, on) => (p.below = on);
    syncDevices(p);
    return p.below;
  };
  assert.equal(below(true), true);
  assert.equal(below(false), false);
});

/** The rules of the column's own stylesheet that a selector has. */
const rule = (selector) => css.split("}").find((r) => r.split("{")[0].trim().endsWith(selector))?.split("{")[1] ?? "";

test("the column scrolls to the bar of a device picked on the plan, unless it is below", () => {
  assert.match(rule(".panel"), /order: -1/);
  const el = tray();
  const at = (top) => ({ getBoundingClientRect: () => ({ top }) });
  const column = { scrollHeight: 900, clientHeight: 400, scrollTop: 300, ...at(100) };
  el.shadowRoot.found.set(".panel", at(-150));
  el.parentNode = column;
  globalThis.getComputedStyle = () => ({ overflowY: "auto" });
  el.hasAttribute = () => false;
  el.showBar();
  assert.equal(column.scrollTop, 50);
  el.hasAttribute = () => true;
  el.showBar();
  assert.equal(column.scrollTop, 50);
  delete globalThis.getComputedStyle;
});

test("a device put down shows as on its way until the plan has it, or it is refused", async () => {
  const p = page();
  const at = { floor_id: "g", x: 1, z: 2 };
  onPlanDevice(p, { do: "place", device: LAMP, at });
  assert.deepEqual(p.changes[0].message, { type: "area_occupancy/floor_plan/save_placement", placement: { device_id: "d9", ...at } });
  assert.equal(p._plan.placing.length, 1);
  assert.equal(p._plan.holding, null);
  assert.equal(p._plan.tray.focused, 1);
  p.changes[0].kept({ placement: { id: "new" } });
  assert.deepEqual([p._plan.picked, p._plan.focus, p._plan.say], ["new", "new", "Lamp placed."]);
  syncDevices(p);
  assert.equal(p._plan.placing.length, 1);
  p._plan.data = { ...DATA, placements: [PIR, { id: "new", device_id: "d9" }] };
  syncDevices(p);
  assert.equal(p._plan.placing.length, 0);

  onPlanDevice(p, { do: "place", device: LAMP, at });
  p.changes[1].refused("That device is disabled");
  assert.deepEqual([p._plan.placing.length, p._plan.note], [0, "That device is disabled"]);
});

test("the list is fetched once for each plan, and an old reply is dropped", async () => {
  const p = page();
  syncDevices(p);
  syncDevices(p);
  assert.equal(p.listed.length, 1);
  p._plan.data = { ...DATA };
  syncDevices(p);
  p.listed[1]({ devices: ["new"] });
  p.listed[0]({ devices: ["old"] });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(p._plan.unplaced, ["new"]);
});

test("a picked device that's gone is dropped, but not while a save is on its way", () => {
  const p = page({ picked: "new", saving: 1 });
  syncDevices(p);
  assert.equal(p._plan.picked, "new");
  p._plan.saving = 0;
  syncDevices(p);
  assert.equal(p._plan.picked, null);
});

test("moves, removals and Placing are said; a refusal shows why", () => {
  const p = page({ picked: "p1" });
  onPlanDevice(p, { do: "hold", device: LAMP });
  assert.match(p._plan.tray.said.at(-1), /^Placing Lamp\./);
  onPlanDevice(p, { do: "save", placement: { id: "p1", x: 3, z: 1, floor_id: "g" } });
  p.changes[0].kept({});
  assert.equal(p._plan.say, "Hall PIR moved.");
  p._plan.say = "";
  onPlanDevice(p, { do: "save", placement: { id: "p1", y: 2 } });
  p.changes[1].kept({});
  assert.equal(p._plan.say, "");
  onPlanDevice(p, { do: "delete", id: "p1" });
  assert.deepEqual(p.changes[2].message, { type: "area_occupancy/floor_plan/delete_placement", placement_id: "p1" });
  p.changes[2].kept({});
  assert.equal(p._plan.say, "Hall PIR removed from the plan.");
  assert.equal(p._plan.tray.focused, 1);
  p.changes[1].refused("That height isn't possible");
  assert.equal(p._plan.note, "That height isn't possible");
  onPlanDevice(p, { do: "pick", id: null });
  assert.equal(p._plan.note, "");
});

test("Close keeps the keyboard on the device closed", () => {
  const p = page({ picked: "p1" });
  let focused = "";
  p._planElement = () => ({ style: {}, _renderDrawn() {}, shadowRoot: { querySelector: (s) => ({ focus: () => (focused = s) }) } });
  p._plan.tray.shadowRoot.activeElement = { type: "search" };
  onPlanDevice(p, { do: "close" });
  assert.equal(p._plan.picked, null);
  assert.match(focused, /data-device="p1"/);
});

test("focus held before the card is replaced goes back to the same controls", () => {
  const p = page();
  let count = 0;
  const node = { isConnected: true, focus: () => (count += 1) };
  p._plan.tray.shadowRoot.activeElement = node;
  p._planElement = () => ({ shadowRoot: { activeElement: { dataset: { device: "p1" } } } });
  holdFocus(p);
  assert.deepEqual([p._plan.trayFocus, p._plan.focus], [node, "p1"]);
  p._planElement = () => null;
  syncDevices(p);
  assert.equal(count, 1);
  assert.equal(p._plan.trayFocus, null);
});

test("the plan is told what is picked, held and on its way only while placing", () => {
  const state = { devices: true, picked: "p1", holding: LAMP, placing: [1] };
  const plan = { style: {} };
  planState(state, plan);
  assert.deepEqual([plan.devices, plan.picked, plan.holding, plan.placing, plan.style.cursor], [true, "p1", LAMP, [1], "crosshair"]);
  planState({ ...state, devices: false }, plan);
  assert.deepEqual([plan.devices, plan.picked, plan.holding, plan.placing, plan.style.cursor], [false, null, null, [], ""]);
});

test("what's on its way to the plan leaves the page's own fetch alone", () => {
  // The page keeps its plan request in flight as `pending`.
  const fetch = Promise.resolve();
  const p = page({ pending: fetch });
  onPlanDevice(p, { do: "place", device: LAMP, at: { floor_id: "g", x: 1, z: 2 } });
  assert.equal(p._plan.pending, fetch);
  const plan = { style: {} };
  planState(p._plan, plan);
  assert.ok(Array.isArray(plan.placing) && plan.placing.length === 1);
});

test("a refusal stays through a refresh, and goes with the next change or device", () => {
  const el = tray({ _renderList() {}, _renderAuto() {} });
  const slots = bar(el);
  el._renderPanel();
  change(el, "y", "1e");
  el.note = ""; // what each refresh hands over
  el._renderPanel();
  assert.match(slots.get("note").innerHTML, /takes a number/);
  change(el, "y", "2");
  el._renderPanel();
  assert.equal(slots.get("note").innerHTML.includes("warn"), false);
  change(el, "y", "1e");
  el.picked = null;
  el._renderPanel();
  assert.equal(el.refused, "");
});

test("a refused save puts the field back, though the plan hasn't changed", () => {
  const el = tray({ _renderList() {} });
  const slots = bar(el);
  el._renderPanel();
  // Typed and committed with Tab: the field holds what was refused.
  slots.get("y").innerHTML = "4.4";
  const p = page({ picked: "p1" });
  p._plan.tray = el;
  onPlanDevice(p, { do: "save", placement: { id: "p1", y: 4.4 } });
  assert.equal(slots.get("y").innerHTML, "4.4");
  p.changes[0].refused("Not saved");
  assert.match(slots.get("y").innerHTML, /name="y"[^>]*value=""/);
});

test("a device picked on the plan shows its bar; one placed from the list doesn't scroll it away", () => {
  const p = page({});
  p._plan.tray.showBar = () => (p.bars = (p.bars ?? 0) + 1);
  p._plan.tray.focusBar = () => (p.focused = true);
  onPlanDevice(p, { do: "pick", id: "p1" });
  assert.equal(p.bars, 1);
  onPlanDevice(p, { do: "pick", id: null });
  onPlanDevice(p, { do: "place", device: LAMP, at: { floor_id: "g", x: 1, z: 1 } });
  p.changes.at(-1).kept({ placement: { id: "p9" } });
  assert.equal(p.bars, 1);
  onPlanDevice(p, { do: "edit" });
  assert.equal(p.focused, true);
});

test("a note is read out once, not at every refresh", () => {
  const p = page({ note: "That device is disabled" });
  syncDevices(p);
  syncDevices(p);
  assert.deepEqual(p._plan.tray.said, ["That device is disabled"]);
});

const AUTO = { device_id: "d9", floor_id: "g", x: 1, z: 2 };

/** The auto row's two buttons and hint. */
function autoRow(el) {
  const node = () => ({ hidden: false, attrs: {}, focused: 0, setAttribute(k, v) { this.attrs[k] = v; }, focus() { this.focused += 1; } });
  const [auto, guesses, hint] = [node(), node(), node()];
  el.shadowRoot.found.set('.auto [name="auto"]', auto).set('.auto [name="guesses"]', guesses).set(".auto p", hint);
  return { auto, guesses, hint };
}

test("auto-place says how many it will place, without looking for spots", () => {
  const el = tray({ filter: { search: "", kind: "light" }, unplaced: [LAMP, { device_id: "amp", area_id: "hall", kind: "media" }, { device_id: "shed", area_id: "shed", kind: "light" }] });
  const { auto, guesses, hint } = autoRow(el);
  el._renderAuto();
  assert.equal(auto.textContent, "Auto-place 1 device");
  assert.match(hint.textContent, /1 device shown has no room/);
  assert.equal(guesses.hidden, true);
  el.unplaced = Array.from({ length: 1200 }, (_, i) => ({ device_id: `l${i}`, area_id: "hall", kind: "light" }));
  el._renderAuto();
  assert.equal(auto.textContent, "Auto-place 1000 of 1200 devices");
});

test("busy buttons are marked and ask nothing; a hidden one hands on the focus", () => {
  const el = tray({ busy: true, data: { ...DATA, placements: [{ ...PIR, estimated: true }] } });
  const { auto, guesses } = autoRow(el);
  el._renderAuto();
  assert.deepEqual([auto.textContent, auto.attrs["aria-disabled"], guesses.attrs["aria-disabled"]], ["Working…", "true", "true"]);
  click(el, "auto", { getAttribute: (name) => (name === "aria-disabled" ? "true" : "auto") });
  assert.deepEqual(el.sent, []);
  Object.assign(el, { busy: false, unplaced: [] });
  el.shadowRoot.activeElement = auto;
  el._renderAuto();
  assert.equal(auto.hidden, true);
  assert.equal(guesses.textContent, "Remove 1 guess");
  assert.equal(guesses.focused, 1);
});

test("the buttons ask to auto-place what's shown, remove guesses, or keep one", () => {
  const el = tray({ render() {}, unplaced: [LAMP, { device_id: "there", area_id: "hall", kind: "light" }], data: { ...DATA, placements: [{ ...PIR, device_id: "there", estimated: true }] } });
  click(el, "auto");
  click(el, "guesses");
  assert.equal(el.sent.length, 1, "asked about first");
  click(el, "guesses-go");
  click(el, "confirm");
  const [auto, guesses, confirm] = el.sent;
  assert.deepEqual(auto.places.map((p) => p.device_id), ["d9"]);
  assert.equal(auto.note, "");
  assert.deepEqual(guesses, { do: "remove-guesses" });
  assert.deepEqual(confirm, { do: "save", placement: { id: "p1", estimated: false } });
});

test("removing guesses is asked about, with what goes and what stays", () => {
  const guessed = (id) => ({ ...PIR, id, device_id: id, estimated: true });
  const el = tray({ data: { ...DATA, placements: [guessed("a"), guessed("b"), PIR] } });
  const { auto, guesses, hint } = autoRow(el);
  const [says, keep] = [{}, { focused: 0, focus() { this.focused += 1; } }];
  const ask = { hidden: true, contains: () => false, querySelector: () => says };
  el.shadowRoot.found.set(".auto .ask", ask).set('.auto [name="guesses-keep"]', keep);
  el.render = () => el._renderAuto();
  el.render();
  assert.equal(ask.hidden, true);
  click(el, "guesses");
  assert.deepEqual(el.sent, []);
  assert.deepEqual([ask.hidden, auto.hidden, guesses.hidden, hint.hidden, keep.focused], [false, true, true, true, 1]);
  assert.equal(says.textContent, "Remove 2 guesses? Those devices come off the plan and back to the list. Devices you've placed, changed or marked as right stay. This can't be undone.");
  // Escape keeps them, and what asked has the focus back.
  let stopped = false;
  el.listeners.keydown({ key: "Escape", preventDefault: () => (stopped = true), target: { closest: () => null } });
  assert.deepEqual([stopped, ask.hidden, guesses.hidden, guesses.focused, el.sent], [true, true, false, 1, []]);
  // So does Keep.
  click(el, "guesses");
  click(el, "guesses-keep");
  assert.deepEqual([ask.hidden, guesses.focused, el.sent], [true, 2, []]);
  click(el, "guesses");
  click(el, "guesses-go");
  assert.deepEqual(el.sent, [{ do: "remove-guesses" }]);
  assert.equal(ask.hidden, true);
  // The guesses gone from under the question: it goes too.
  click(el, "guesses");
  el.data = DATA;
  el.render();
  assert.deepEqual([el.asking, ask.hidden], [false, true]);
});

test("place in room saves its spot as a guess", () => {
  const el = tray({ holding: LAMP, picked: null });
  el.putInRoom("r");
  assert.equal(el.sent[0].at.estimated, true);
});

test("auto-place stays busy until the plan saved after it and its list are in", async () => {
  const p = page();
  onPlanDevice(p, { do: "auto", places: [AUTO], note: "1 left." });
  assert.deepEqual(p.changes[0].message, { type: "area_occupancy/floor_plan/save_placements", placements: [{ ...AUTO, estimated: true }] });
  // A second click while it runs sends nothing.
  onPlanDevice(p, { do: "auto", places: [AUTO] });
  onPlanDevice(p, { do: "remove-guesses" });
  assert.equal(p.changes.length, 1);
  p.changes[0].kept({ ids: ["n1"], refused: [{ reason: "That device is disabled" }] });
  assert.equal(p._plan.note, "1 left. 1 couldn't be placed: That device is disabled.");
  syncDevices(p);
  assert.equal(p._plan.tray.busy, true);
  p._plan.data = { ...DATA };
  syncDevices(p);
  assert.equal(p._plan.tray.busy, true, "the list isn't in yet");
  p.listed.at(-1)({ devices: [] });
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(p._plan.tray.busy, false);
  onPlanDevice(p, { do: "remove-guesses" });
  assert.deepEqual(p.changes[1].message, { type: "area_occupancy/floor_plan/remove_guesses" });
});

test("a refused auto-place can be tried again", () => {
  const p = page();
  onPlanDevice(p, { do: "auto", places: [AUTO] });
  p.changes[0].refused("No");
  assert.equal(p._plan.auto, null);
  assert.equal(p._plan.tray.busy, false);
});

test("after a redraw, focus on a button that has gone moves to the next one", () => {
  const gone = { isConnected: true, hidden: true, focus: () => assert.fail("a hidden button takes no focus") };
  const p = page({ trayFocus: gone });
  let focused = 0;
  p._plan.tray.shadowRoot.found.set(".auto button:not([hidden])", { focus: () => (focused += 1) });
  syncDevices(p);
  assert.equal(focused, 1);
  p._plan.tray.shadowRoot.found.clear();
  p._plan.trayFocus = gone;
  syncDevices(p);
  assert.equal(p._plan.tray.focused, 1);
});

test("a refused choice is drawn again even while its select has the focus", () => {
  const el = tray();
  const select = { value: "switch.a", focus() {} };
  const made = {};
  const slot = (name) =>
    (made[name] ??= { innerHTML: "", contains: (n) => n === select && name === "tap", querySelector: () => (name === "tap" ? select : null) });
  const panelNode = { set innerHTML(_) {}, contains: () => true, querySelector: (s) => slot(/data-slot="(\w+)"/.exec(s)?.[1] ?? s) };
  el.shadowRoot.found.set(".panel", panelNode);
  el.shadowRoot.activeElement = select;
  el._renderPanel();
  slot("tap").innerHTML = "the refused choice";
  el._renderPanel();
  assert.equal(slot("tap").innerHTML, "the refused choice", "left alone while focused");
  el.forget(["tap"]);
  el._renderPanel();
  assert.notEqual(slot("tap").innerHTML, "the refused choice");
});

const TWO_FLOORS = {
  areas: [],
  floors: [],
  building: {
    floors: [
      { id: "g", name: "Ground", rooms: DATA.building.floors[0].rooms },
      { id: "u", name: "Upstairs", elevation: 2.5, rooms: [{ id: "b", area_id: "bed", points: SQUARE }] },
      // Only a picture, hidden: the plan doesn't show it.
      { id: "a", name: "Attic", elevation: 5, rooms: [], plan_image: { hidden: true } },
    ],
  },
  placements: [PIR],
};

test("the Floor choice offers only floors the plan shows", () => {
  const html = (data) => tray({ data })._deviceParts(PIR).map(([, part]) => part).join("");
  const choice = html(TWO_FLOORS);
  assert.match(choice, /<select name="floor_id"[\s\S]*Upstairs[\s\S]*Ground/);
  assert.doesNotMatch(choice, /Attic/);
  // With one floor to show there's nothing to choose.
  const [ground, , attic] = TWO_FLOORS.building.floors;
  assert.doesNotMatch(html({ ...TWO_FLOORS, building: { floors: [ground, attic] } }), /name="floor_id"/);
});

test("placing or moving a device to another floor shows it, and a move is said", () => {
  const p = page({ picked: "p1", data: TWO_FLOORS });
  const shown = [];
  p._planElement = () => ({ style: {}, _renderDrawn() {}, showFloor: (id) => shown.push(id), shadowRoot: { querySelector: () => null } });
  onPlanDevice(p, { do: "place", device: LAMP, at: { floor_id: "u", x: 1, z: 2 } });
  assert.deepEqual(shown, ["u"]);
  onPlanDevice(p, { do: "save", placement: { id: "p1", floor_id: "u", estimated: false } });
  p.changes[1].kept({});
  assert.deepEqual([shown, p._plan.say], [["u", "u"], "Hall PIR moved to Upstairs."]);
});

test("the Floor choice shows where the device is, even on a floor the plan doesn't draw", () => {
  const floors = [...TWO_FLOORS.building.floors.slice(0, 2), { id: "x", name: "Cellar", elevation: -2.5, rooms: [] }];
  const el = tray({ data: { ...TWO_FLOORS, building: { floors } } });
  const html = el._deviceParts({ ...PIR, floor_id: "x" }).map(([, part]) => part).join("");
  assert.match(html, /<option value="x" selected>Cellar<\/option>/);
  // It isn't offered to a device that isn't there.
  assert.doesNotMatch(el._deviceParts(PIR).map(([, part]) => part).join(""), /Cellar/);
});

test("choosing a floor sends the floor and that the position is meant, nothing else", () => {
  const el = tray({ render() {} });
  change(el, "floor_id", "u");
  assert.deepEqual(el.sent, [{ do: "save", placement: { id: "p1", floor_id: "u", estimated: false } }]);
});

test("the column beside the plan has one scroller, the hint above the list", () => {
  assert.doesNotMatch(css, /min-height: 440px/);
  assert.doesNotMatch(css, /(^|\n)\.(list|tray|panel) \{[^}]*overflow-y: auto/);
  assert.match(css, /\.panel \{[^}]*order: -1/);
});

test("a CO2 sensor's row has CO2's icon, not the thermometer", () => {
  const el = tray();
  el.hass = {
    entities: { "sensor.c": { entity_id: "sensor.c", device_id: "c" }, "sensor.t": { entity_id: "sensor.t", device_id: "t" } },
    states: { "sensor.c": { attributes: { device_class: "carbon_dioxide" } }, "sensor.t": { attributes: { device_class: "temperature" } } },
  };
  assert.equal(el._rowIcon({ device_id: "c", kind: "environment" }), "mdi:molecule-co2");
  assert.equal(el._rowIcon({ device_id: "t", kind: "environment" }), "mdi:thermometer");
});

test("the hidden kind headings stay inside the list", () => {
  assert.match(css, /(^|\n)\.list \{ position: relative; \}/);
});

test("a second device placed before the first is saved gets a spot of its own", () => {
  const el = tray({ data: { ...DATA, placements: [] }, holding: LAMP, render() {} });
  el.putInRoom("r");
  el.placing = [{ device: LAMP, at: el.sent[0].at }];
  el.holding = { ...LAMP, device_id: "d8" };
  el.putInRoom("r");
  const [one, two] = el.sent.map((d) => d.at);
  assert.notDeepEqual([two.x, two.z], [one.x, one.z]);
});

test("a list lost with the connection says so in words", async () => {
  const p = page();
  p._hass.callWS = () => Promise.reject({ type: "result", error: { code: 3, message: "Connection lost" } });
  syncDevices(p);
  await new Promise((resolve) => setTimeout(resolve));
  assert.equal(p._plan.note, "Couldn't list the devices: Connection lost");
});
