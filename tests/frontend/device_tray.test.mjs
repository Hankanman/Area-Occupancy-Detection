// The column beside the plan (frontend/panel/device-tray.js, #936): what each
// control asks for, and what the page then saves.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
const nodes = () => new Map();
globalThis.HTMLElement = class {
  attachShadow() {
    const found = nodes();
    this.listeners = {};
    this.shadowRoot = {
      found,
      activeElement: null,
      querySelector: (selector) => found.get(selector) ?? null,
      addEventListener: (type, fn) => (this.listeners[type] = fn),
    };
    return this.shadowRoot;
  }
  dispatchEvent(e) {
    this.sent.push(e.detail);
  }
};
let Tray;
globalThis.customElements = { get: () => undefined, define: (_, cls) => (Tray = cls) };

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { onPlanDevice } = await import(`${panel}/device-tray.js`);

const SQUARE = [[0, 0], [4, 0], [4, 4], [0, 4]];
const PIR = { id: "p1", floor_id: "g", x: 2, z: 2, y: null, room_id: "r", kind: "motion", kind_default: true, fov: 110, fov_default: true, reach: 7, reach_default: true, rotation: null };
const DATA = { areas: [], building: { floors: [{ id: "g", height: 2.5, rooms: [{ id: "r", area_id: "hall", points: SQUARE }] }] }, placements: [PIR] };

const tray = (more = {}) => {
  const el = new Tray();
  el.sent = [];
  return Object.assign(el, { data: DATA, picked: "p1", unplaced: [{ device_id: "d9", area_id: "hall", kind: "light" }] }, more);
};

const change = (el, name, value, id = "p1") => el.listeners.change({ target: { value, dataset: { device: id }, type: "number", getAttribute: () => name, closest: () => null } });
const click = (el, name, more = {}) => {
  const button = { dataset: {}, classList: { contains: () => false }, getAttribute: () => name, ...more };
  el.listeners.click({ target: { closest: () => button } });
};

test("a field saves only itself, and emptied it is forgotten", () => {
  const el = tray({ render() {} });
  change(el, "y", "2,4");
  change(el, "rotation", "-90");
  change(el, "fov", "");
  change(el, "kind", "presence");
  change(el, "kind", "");
  assert.deepEqual(el.sent.map((d) => d.placement), [
    { id: "p1", y: 2.4 },
    { id: "p1", rotation: 270 },
    { id: "p1", fov: null },
    { id: "p1", kind: "presence" },
    { id: "p1", kind: null },
  ]);
});

test("a number out of range is refused with why, and nothing sent", () => {
  const el = tray({ render() {} });
  change(el, "fov", "5");
  assert.equal(el.note, "Field of view goes from 10 to 360.");
  assert.deepEqual(el.sent, []);
});

test("what's assumed shows as assumed, never as a value", () => {
  const el = tray();
  const html = el._devicePanel(PIR);
  assert.match(html, /name="fov"[^>]*value="" placeholder="110, assumed"/);
  assert.match(html, /name="reach"[^>]*value="" placeholder="7, assumed"/);
  assert.match(html, /name="y"[^>]*value="" placeholder="not said"/);
  assert.match(html, /Motion \(assumed\)/);
  assert.match(html, /data-height="2.2">Use the usual 2.2 m/);
  // Said by the user, it is a value and nothing is suggested.
  const said = el._devicePanel({ ...PIR, y: 2, fov: 90, fov_default: false, kind_default: false });
  assert.match(said, /name="fov"[^>]*value="90"/);
  assert.doesNotMatch(said, /Use the usual|\(assumed\)/);
  // A light faces no way.
  assert.doesNotMatch(el._devicePanel({ ...PIR, kind: "light", fov: null, reach: null }), /name="rotation"/);
});

test("the usual height, Remove and Place in room ask for just that", () => {
  const el = tray();
  click(el, "usual", { dataset: { height: "2.2" } });
  click(el, "remove");
  el.holding = el.unplaced[0];
  el.putInRoom("r");
  const [usual, remove, place] = el.sent;
  assert.deepEqual(usual, { do: "save", placement: { id: "p1", y: 2.2 } });
  assert.deepEqual(remove, { do: "delete", id: "p1" });
  assert.deepEqual([place.do, place.device.device_id, place.at.floor_id], ["place", "d9", "g"]);
  // Not on the device already in the middle.
  assert.ok(Math.hypot(place.at.x - 2, place.at.z - 2) > 1);
});

test("a row picks by key even straight after a drag, not by the drag's own click", () => {
  const el = tray({ _dragged: true });
  const row = { dataset: { device: "d9" }, classList: { contains: (c) => c === "row" } };
  const press = (detail) => el.listeners.click({ detail, target: { closest: () => row } });
  press(1);
  assert.deepEqual(el.sent, []);
  press(0);
  assert.deepEqual(el.sent, [{ do: "hold", device: el.unplaced[0] }]);
});

/** The page, its saves caught: `reply` settles each. */
const page = () => {
  const p = {
    _plan: { devices: true, data: DATA },
    changes: [],
    _planElement: () => null,
    _content: { querySelector: () => null },
    _changePlan: (message, seq, kept, refused) => p.changes.push({ message, kept, refused }),
  };
  return p;
};

test("the page saves a placing as the device and where it was put, no more", () => {
  const p = page();
  onPlanDevice(p, { do: "hold", device: { device_id: "d9" } });
  onPlanDevice(p, { do: "place", device: { device_id: "d9", kind: "light" }, at: { floor_id: "g", x: 1, z: 2 } });
  assert.deepEqual(p.changes[0].message, { type: "area_occupancy/floor_plan/save_placement", placement: { device_id: "d9", floor_id: "g", x: 1, z: 2 } });
  assert.equal(p._plan.holding, null);
  p.changes[0].kept({ placement: { id: "new" } });
  // Picked, so its bar shows once the plan holding it arrives.
  assert.equal(p._plan.picked, "new");
});

test("the page sends a move and a removal, and shows why one was refused", () => {
  const p = page();
  onPlanDevice(p, { do: "save", placement: { id: "p1", y: 2 } });
  onPlanDevice(p, { do: "delete", id: "p1" });
  assert.deepEqual(p.changes.map((c) => c.message), [
    { type: "area_occupancy/floor_plan/save_placement", placement: { id: "p1", y: 2 } },
    { type: "area_occupancy/floor_plan/delete_placement", placement_id: "p1" },
  ]);
  p.changes[0].refused("That height isn't possible");
  assert.equal(p._plan.note, "That height isn't possible");
  onPlanDevice(p, { do: "pick", id: null });
  assert.equal(p._plan.note, "");
});
