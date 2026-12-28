// Bermuda's receivers on the floor plan (#1076): which are still to place, how
// each is picked, and what is said of one in the wrong area.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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
await import(`${panel}/device-tray.js`);
const { describe, missingReceivers } = await import(`${panel}/placement-edit.js`);
const { receiverNote } = await import(`${panel}/bermuda-plan-notes.js`);
const { placementsLayer } = await import(`${panel}/floor-plan-placements.js`);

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

const WRONG = "Drawn in the Study, but its area is Hallway. Bermuda goes by the area.";
const RECEIVERS = [
  { device_id: "d1", name: "Landing proxy", area_id: "hall" },
  { device_id: "d7", name: "Hall proxy", area_id: "hall" },
  { device_id: "d8", name: "Study <plug>", area_id: null },
];
const HALL = { device_id: "d7", area_id: "hall", kind: "bluetooth_proxy", name: "Hall proxy" };

test("missing is what has nothing on the plan, or on its way", () => {
  const data = { ...DATA, receivers: RECEIVERS };
  assert.deepEqual(missingReceivers(data).map((r) => r.device_id), ["d7", "d8"]);
  assert.deepEqual(missingReceivers(data, [{ device: { device_id: "d7" } }]).map((r) => r.device_id), ["d8"]);
  assert.deepEqual(missingReceivers(DATA), []);
  // A part of it isn't it, unless the backend says so.
  const part = { ...PIR, id: "p7", device_id: "d7", entity_id: "sensor.probe" };
  const ids = (placement) => missingReceivers({ ...data, placements: [PIR, placement] }).map((r) => r.device_id);
  assert.deepEqual(ids(part), ["d7", "d8"]);
  assert.deepEqual(ids({ ...part, receiver: "d7" }), ["d8"]);
  assert.deepEqual(ids({ ...part, device_id: "other", receiver: "d7" }), ["d8"]);
  assert.deepEqual(ids({ ...part, entity_id: null }), ["d8"]);
});

const listing = (more) => {
  const node = { innerHTML: "" };
  const el = tray({ data: { ...DATA, receivers: RECEIVERS }, unplaced: [HALL], ...more });
  el.shadowRoot.found.set(".receivers", node);
  el._renderReceivers();
  return { el, node };
};

test("the tray says which distance sensors to turn on", () => {
  const off = [{ device_id: "phone", name: "Robin's phone", sensors: ["Distance to Hall proxy"] }];
  const { node } = listing({ data: { ...DATA, distance_sensors: off } });
  assert.match(node.innerHTML, /turn on: Distance to Hall proxy\./);
});

test("each missing receiver that can be placed is a button, picked as a row is", () => {
  const { el, node } = listing();
  const odd = listing({ unplaced: [{ device_id: "d7" }], data: { ...DATA, receivers: [{ device_id: "d7", name: "<b>" }] } });
  assert.match(odd.node.innerHTML, /data-device="d7">&lt;b&gt;<\/button>/);
  assert.match(node.innerHTML, /Bluetooth receivers not on the plan: <button type="button" name="receiver" data-device="d7">Hall proxy<\/button> <span>Study &lt;plug&gt;<\/span>/);
  let scrolled = 0;
  el.shadowRoot.found.set(".place", { scrollIntoView: () => (scrolled += 1) });
  click(el, "receiver", { dataset: { device: "d7" } });
  assert.deepEqual(el.sent, [{ do: "hold", device: HALL }]);
  assert.equal(scrolled, 1);
});

test("the tray offers the guide only where Bermuda is installed", () => {
  assert.doesNotMatch(listing().node.innerHTML, /Set up Bermuda/);
  assert.match(listing({ data: { ...DATA, receivers: RECEIVERS, bermuda: true } }).node.innerHTML, /name="bermuda">Set up Bermuda/);
});

test("with none missing nothing is said", () => {
  assert.equal(listing({ data: DATA }).node.innerHTML, "");
});

test("a receiver in the wrong area is the placement's problem, gone and disabled first", () => {
  assert.equal(describe({ ...PIR, bermuda_problem: WRONG }).problem, WRONG);
  assert.equal(describe({ ...PIR, bermuda_problem: WRONG, disabled: true }).problem, "Disabled");
  assert.equal(describe(PIR).problem, null);
});

test("it's marked while placing only, and keeps its live state", () => {
  const view = { floor: { id: "g" }, px: (p) => p };
  const data = { placements: [{ ...PIR, bermuda_problem: WRONG }] };
  const html = (devices) => placementsLayer.html({ _plan: data, devices }, view);
  assert.match(html(true), /class="device warn"/);
  assert.match(html(true), /aria-label="[^"]*Bermuda goes by the area/);
  assert.doesNotMatch(html(false), /Bermuda/);
  assert.doesNotMatch(html(false), /warn|gone/);
  assert.doesNotMatch(html(true), /gone/);
});

test("the bar says it and links to the device's page, without offering removal", () => {
  const el = tray();
  const bar = (p) => Object.fromEntries(el._deviceParts(p)).problem;
  assert.match(bar({ ...PIR, bermuda_problem: WRONG }), /by the area\. <a href="\/config\/devices\/device\/d1" data-navigate>Open its device page<\/a>/);
  assert.match(bar({ ...PIR, disabled: true }), /Disabled\. It stays here until you remove it\./);
});

test("the link navigates as Home Assistant does", () => {
  const el = tray();
  const went = [];
  globalThis.history = { pushState: (...args) => went.push(args[2]) };
  globalThis.dispatchEvent = (e) => went.push(e.type);
  const link = { getAttribute: () => "/config/devices/device/d1" };
  el.listeners.click({ target: { closest: (s) => (s === "a[data-navigate]" ? link : null) }, preventDefault: () => went.push("kept") });
  assert.deepEqual(went, ["kept", "/config/devices/device/d1", "location-changed"]);
});

test("another tool's plan says what's missing and wrong, with no way to place", () => {
  const note = receiverNote({ placements: [{ ...PIR, bermuda_problem: WRONG }], receivers: RECEIVERS });
  assert.match(note, /Bluetooth receivers not on the plan: Hall proxy, Study &lt;plug&gt;<\/p>/);
  assert.match(note, /Hall PIR: Drawn in the Study.*Open its device page<\/a>/);
  assert.doesNotMatch(note, /<button/);
  assert.equal(receiverNote(DATA), "");
});

test("the page shows that note to admins, on another tool's plan alone, and redraws it", () => {
  const source = readFileSync(new URL(`${panel}/area-occupancy-panel.js`, import.meta.url), "utf8");
  assert.match(source, /const note = tool && admin \? receiverNote\(state\.data\) : "";/);
  assert.match(source, /drawnBy\(data\) \? receiverNote\(data\) : "", guideWanted\(data\)\]\)/);
});

test("the tray takes focus back to its button, or on a phone to its bar", () => {
  const el = tray();
  const focused = [];
  el.shadowRoot.found.set('button[name="bermuda"]', { focus: () => focused.push("button") });
  el.focusBermuda();
  Object.assign(el, { _sheet: {}, _dock: { querySelector: () => ({ focus: () => focused.push("bar") }) } });
  el.focusBermuda();
  assert.deepEqual(focused, ["button", "bar"]);
});

test("closing the guide goes back to the tray it was opened from", async () => {
  let Panel;
  const { get, define } = globalThis.customElements;
  Object.assign(globalThis.customElements, { get: () => undefined, define: (name, cls) => name === "area-occupancy-panel" && (Panel = cls), whenDefined: () => new Promise(() => {}) });
  globalThis.window ??= globalThis;
  window.customCards ??= [];
  await import(`${panel}/area-occupancy-panel.js`);
  Object.assign(globalThis.customElements, { get, define });
  const heard = {};
  globalThis.document = { createElement: () => ({ addEventListener: (type, fn) => (heard[type] = fn), remove() {}, focusDialog() {}, open() {} }) };
  let back = 0;
  const page = Object.assign(Object.create(Panel.prototype), {
    shadowRoot: { append() {} },
    _appBar: {},
    _body: { querySelector: () => null },
    _fetchHome() {},
    _refreshPlan() {},
  });
  page._openBermuda({ focusBermuda: () => (back += 1) });
  heard["setup-close"]();
  assert.equal(back, 1);
  const source = readFileSync(new URL(`${panel}/area-occupancy-panel.js`, import.meta.url), "utf8");
  assert.match(source, /"aod-bermuda", \(event\) => this\._openBermuda\(event\.composedPath\(\)\[0\]\)/);
});
