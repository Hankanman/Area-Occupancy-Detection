// The door and window editor's layer (frontend/panel/floor-plan-opening-edit.js,
// #933): what it asks the page to save for each press, key and choice.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const panel = "../../custom_components/area_occupancy/frontend/panel";
const { openingEditLayer: layer, withDraft } = await import(`${panel}/floor-plan-opening-edit.js`);

const DOOR = { id: "d", room_id: "a", edge: 1, offset: 1.5, width: 0.8, type: "door", contact: "binary_sensor.d", note: "kept" };

/** The element, holding one 4 x 3 m room; `sent` is what the page was asked. */
const element = (openings = [{ ...DOOR }], points = [[0, 0], [4, 0], [4, 3], [0, 3]]) => {
  const listeners = {};
  const el = {
    sent: [],
    listeners,
    _outlines: true,
    _outlineRoom: "a",
    _outlineWall: null,
    _outlineCorner: null,
    _opening: null,
    _openingDraft: null,
    _frames: { g: { x: 0, z: 0 } },
    _plan: { areas: [{ area_id: "hall", area_name: "Hall" }], building: { floors: [{ id: "g", rooms: [{ id: "a", area_id: "hall", points }], openings }] } },
    draws: 0,
    _renderDrawn: () => (el.draws += 1),
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    setPointerCapture() {},
    addEventListener: (type, fn) => (listeners[type] = fn),
    removeEventListener: (type) => delete listeners[type],
    // The plan drawn at 72 px a metre, unzoomed.
    shadowRoot: { querySelectorAll: () => [], querySelector: () => ({ dataset: { width: 288 }, getBoundingClientRect: () => ({ left: 0, top: 0, width: 288 }) }) },
  };
  return el;
};

const target = (matches) => ({
  matches: () => false,
  closest: (selector) => Object.entries(matches).find(([s]) => selector.split(", ").includes(s))?.[1] ?? null,
});
const onDoor = { ".o-opening": { dataset: { opening: "d" }, classList: { add() {} } }, ".plan": { dataset: { floor: "g" } } };
const press = (key, matches = onDoor, more = {}) => ({ key, target: target(matches), preventDefault() {}, ...more });
const change = (el, name, value) => layer.change(el, { target: target({ ".openings-editor select": { name, value } }) });
const add = (el, kind) => layer.click(el, { target: target({ "[data-opening-add]": { dataset: { openingAdd: kind } } }) });
const savedBy = (el) => el.sent.map(([type, detail]) => [type, detail.opening ?? detail.opening_id]);

test("a choice in the bar sends only what changed, and shows at once", () => {
  const el = element();
  el._opening = "d";
  assert.equal(change(el, "hinge", "right"), true);
  assert.equal(change(el, "contact", ""), true);
  assert.equal(change(el, "kind", "passage"), true);
  assert.deepEqual(savedBy(el), [
    ["opening-save", { id: "d", hinge: "right" }],
    ["opening-save", { id: "d", contact: null }],
    ["opening-save", { id: "d", type: "door", style: "passage" }],
  ]);
  // Drawn with every change so far, and the fields the editor doesn't know.
  const [floor] = withDraft(el, el._plan.building.floors);
  assert.deepEqual(floor.openings, [{ ...DOOR, hinge: "right", contact: null, style: "passage" }]);
});

test("arrow keys move a door the way they point, Delete removes it", () => {
  const el = element();
  layer.key(el, press("ArrowDown")); // edge 1 runs down the plan
  layer.key(el, press("ArrowUp", onDoor, { shiftKey: true }));
  assert.deepEqual(savedBy(el), [
    ["opening-save", { id: "d", offset: 1.55 }],
    ["opening-save", { id: "d", offset: 1.54 }],
  ]);
  el.sent.length = 0;
  layer.key(el, press("ArrowLeft")); // across the wall
  assert.deepEqual(el.sent, []);
  layer.key(el, press("Delete"));
  assert.deepEqual(savedBy(el), [["opening-delete", "d"]]);
  assert.equal(el._opening, null);
});

test("typing in the bar never moves or deletes the door", () => {
  const el = element();
  el._opening = "d";
  for (const key of ["Delete", "Backspace", "ArrowUp"]) assert.equal(layer.key(el, press(key, { ".openings-editor": {} })), true);
  assert.deepEqual(el.sent, []);
});

test("a new door goes on the picked wall, no wider than it", () => {
  const el = element([], [[0, 0], [4, 0], [4, 0.655], [0, 0.655]]);
  el._outlineWall = 1;
  assert.equal(add(el, "door"), true);
  const [[type, opening]] = savedBy(el);
  assert.equal(type, "opening-save");
  assert.equal(opening.width, 0.65);
  assert.equal(opening.edge, 1);
  assert.equal("id" in opening, false);
});

test("a second one, added before the first is back, goes beside it", () => {
  const el = element([]);
  for (const _ of [1, 2]) {
    el._outlineWall = 1;
    add(el, "door");
  }
  const [first, second] = savedBy(el).map(([, o]) => o.offset);
  assert.ok(Math.abs(first - second) >= 0.8 - 1e-9, `${first} ${second}`);
});

test("with no room on the wall it says so and saves nothing", () => {
  const el = element([{ ...DOOR, width: 2.8 }]);
  el._outlineWall = 1;
  add(el, "door");
  assert.deepEqual(el.sent, []);
  assert.match(el._note, /no room/);
});

test("a press picks a door; only a real drag moves it", () => {
  // Away from the wall's middle, which would pull a small move back.
  const el = element([{ ...DOOR, offset: 1 }]);
  const at = (y, more) => ({ clientX: 288, clientY: y, button: 0, pointerId: 1, ...press(null), ...more });
  layer.pointerdown(el, at(72));
  el.listeners.pointermove(at(74)); // two pixels: a shaky press
  el.listeners.pointerup(at(74));
  assert.equal(el._opening, "d");
  assert.deepEqual(el.sent, []);
  layer.pointerdown(el, at(72));
  el.listeners.pointermove(at(144)); // a metre down
  el.listeners.pointerup(at(144));
  assert.deepEqual(savedBy(el), [["opening-save", { id: "d", offset: 2 }]]);
});

test("a press doesn't redraw the plan: that would end a finger's drag", () => {
  const el = element();
  layer.pointerdown(el, { clientX: 288, clientY: 72, button: 0, pointerId: 1, ...press(null) });
  assert.equal(el.draws, 0);
});

test("a press that isn't a move keeps the change still being saved", () => {
  const el = element();
  layer.key(el, press("ArrowDown"));
  const at = { clientX: 288, clientY: 108, button: 0, pointerId: 1, ...press(null) };
  layer.pointerdown(el, at);
  el.listeners.pointerup(at);
  layer.key(el, press("ArrowDown"));
  assert.deepEqual(savedBy(el).map(([, o]) => o.offset), [1.55, 1.6]);
});

test("Escape lets go of the door before the room", () => {
  const el = element();
  el._opening = "d";
  assert.equal(layer.key(el, press("Escape", { ".room": {} })), true);
  assert.deepEqual([el._opening, el._outlineRoom], [null, "a"]);
  assert.equal(layer.key(el, press("Escape", { ".room": {} })), false); // the room's turn
});

test("a second door changed before the first is saved leaves the first as it is", () => {
  const second = { ...DOOR, id: "e", edge: 3 };
  const el = element([{ ...DOOR }, second]);
  el._opening = "d";
  change(el, "hinge", "right");
  el._opening = "e";
  change(el, "hinge", "right");
  const [floor] = withDraft(el, el._plan.building.floors);
  assert.deepEqual(floor.openings.map((o) => [o.id, o.hinge]), [["d", "right"], ["e", "right"]]);
});
