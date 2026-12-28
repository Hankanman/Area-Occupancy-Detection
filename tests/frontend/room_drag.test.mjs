// Dragging a whole room on the plan (frontend/panel/floor-plan-outline.js, #930).
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
// The window's key listeners, as a drag adds and removes them.
const keys = new Set();
globalThis.addEventListener = (type, fn, capture) => type === "keydown" && capture && keys.add(fn);
globalThis.removeEventListener = (type, fn) => keys.delete(fn);
const press = (key) => {
  const seen = [];
  for (const fn of [...keys]) fn({ key, preventDefault: () => seen.push("prevented"), stopPropagation: () => seen.push("stopped") });
  return seen;
};
const { keptFloors } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-editing.js");
const { outlineLayer: layer, outlineTarget } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-outline.js");
const { drawnEvent } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-drawn.js");

const square = (x, z) => [[x, z], [x + 3, z], [x + 3, z + 3], [x, z + 3]];

/** Two 3 m rooms, 2 m apart, drawn at 72 px a metre from the plan's corner. */
const element = () => {
  const listeners = {};
  const el = {
    sent: [],
    listeners,
    _outlines: true,
    _outlineRoom: null,
    _outlinePoints: null,
    _opening: null,
    _openingDraft: null,
    _frames: { g: { x: 0, z: 0, width: 720, height: 720 } },
    _saveSeq: 0,
    _plan: {
      areas: [],
      building: { floors: [{ id: "g", openings: [], rooms: [{ id: "a", area_id: "a", points: square(0, 0) }, { id: "b", area_id: "b", points: square(5, 0) }] }] },
    },
    _renderDrawn() {},
    dispatchEvent: (e) => el.sent.push(e.detail),
    setPointerCapture() {},
    addEventListener: (type, fn) => (listeners[type] = fn),
    removeEventListener: (type) => delete listeners[type],
    shadowRoot: { querySelector: () => ({ dataset: { width: 720 }, getBoundingClientRect: () => ({ left: 0, top: 0, width: 720 }) }) },
  };
  return el;
};
const up = { pointerId: 1 };
const at = (id, x, y, more = {}) => ({
  clientX: x, clientY: y, button: 0, pointerId: 1, pointerType: "mouse", preventDefault() {}, ...more,
  target: { closest: (s) => (s === ".room[data-room-id]" ? { dataset: { roomId: id } } : s === ".plan" ? { dataset: { floor: "g" } } : null) },
});

test("a press selects a room; dragging it saves where it lands", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100));
  el.listeners.pointermove(at("a", 102, 101));
  el.listeners.pointerup(up);
  assert.equal(el._outlineRoom, "a");
  assert.deepEqual(el.sent, []);
  layer.pointerdown(el, at("a", 100, 100));
  el.listeners.pointermove(at("a", 100, 172));
  el.listeners.pointerup(up);
  assert.deepEqual([el.sent[0].room_id, el.sent[0].points], ["a", square(0, 1)]);
  assert.equal(el._dragging, false);
});

test("Escape, wherever the focus is, or losing the pointer puts a dragged room back", () => {
  for (const end of [() => assert.deepEqual(press("Escape"), ["prevented", "stopped"]), (el) => el.listeners.pointercancel(up), (el) => el.listeners.lostpointercapture(up)]) {
    const el = element();
    layer.pointerdown(el, at("a", 100, 100));
    el.listeners.pointermove(at("a", 316, 100)); // onto the other room
    assert.equal(el._outlineBad, true);
    assert.deepEqual(press("a"), []); // another key is nobody's
    end(el);
    assert.deepEqual([el.sent, el._outlinePoints, el._outlineBad, el._dragging], [[], null, false, false]);
    assert.deepEqual([el.listeners, keys.size, el._cancelDrag], [{}, 0, null]);
  }
});

test("no other key does anything mid-drag", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100));
  let held = 0;
  assert.equal(layer.key(el, { key: "ArrowRight", preventDefault: () => (held += 1), target: { closest: () => null } }), true);
  assert.deepEqual([held, el.sent], [1, []]);
  el.listeners.pointerup(up);
});

test("only the left button drags", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100, { button: 2 }));
  assert.deepEqual(el.listeners, {});
});

test("a shaky press isn't a drag, and a finger shakes more than a mouse", () => {
  for (const [pointerType, still, goes] of [["mouse", 3, 4], ["touch", 9, 10]]) {
    const el = element();
    el._outlineRoom = "a";
    layer.pointerdown(el, at("a", 100, 100, { pointerType }));
    el.listeners.pointermove(at("a", 100 + still, 100, { pointerType }));
    assert.equal(el._outlinePoints, null);
    el.listeners.pointermove(at("a", 100 + goes, 100, { pointerType }));
    assert.notEqual(el._outlinePoints, null);
    el.listeners.pointercancel(up);
  }
});

test("a second finger puts the room back, and moves nothing", () => {
  const el = element();
  el._outlineRoom = "a";
  const finger = { pointerType: "touch" };
  layer.pointerdown(el, at("a", 100, 100, finger));
  el.listeners.pointermove(at("a", 100, 172, finger));
  const points = el._outlinePoints;
  el.listeners.pointermove(at("a", 400, 400, { ...finger, pointerId: 2 }));
  el.listeners.pointerup({ pointerId: 2 });
  el.listeners.pointercancel({ pointerId: 2 });
  el.listeners.lostpointercapture({ pointerId: 2 });
  assert.deepEqual([el._outlinePoints, el._dragging], [points, true]);
  assert.equal(drawnEvent(el, "pointerdown", at("a", 200, 200, { ...finger, pointerId: 2 })), true);
  assert.deepEqual([el.sent, el._outlinePoints, el._dragging, el.listeners], [[], null, false, {}]);
});

test("pressing or dragging a room lets go of a wall or a door, and gives it the keys", () => {
  for (const drag of [false, true]) {
    const el = element();
    [el._outlineRoom, el._outlineWall, el._opening, el._openingDraft] = ["a", 1, "door", { id: "door" }];
    layer.pointerdown(el, at("a", 100, 100));
    if (drag) el.listeners.pointermove(at("a", 100, 172));
    el.listeners.pointerup(up);
    assert.deepEqual([el._outlineRoom, el._outlineWall, el._outlineCorner, el._opening, el._openingDraft], ["a", null, null, null, null]);
    assert.equal(el._focusAfter, '.room[data-room-id="a"]');
  }
});

test("a room can't be dragged out of its floor's frame", () => {
  const el = element();
  layer.pointerdown(el, at("a", 72, 72));
  el.listeners.pointermove(at("a", 5000, -5000));
  assert.deepEqual(el._outlinePoints, square(8.5, -1.5)); // its middle stops at 10, 0
  el.listeners.pointercancel(up);
  // The same, whichever end it's held by.
  for (const x of [5, 210]) {
    layer.pointerdown(el, at("a", x, 72));
    el.listeners.pointermove(at("a", -5000, 5000));
    assert.deepEqual(el._outlinePoints, square(-1.5, 8.5));
    el.listeners.pointercancel(up);
  }
});

test("a room lines up with the others' walls, and Shift moves it finely", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100));
  el.listeners.pointermove(at("a", 100 + 72 * 1.93, 100));
  assert.equal(el._outlinePoints[1][0], 5);
  el.listeners.pointermove(at("a", 100 + 72 * 1.93, 100, { shiftKey: true }));
  assert.equal(el._outlinePoints[1][0], 4.93);
  el.listeners.pointercancel(up);
});

test("while a save is on its way, its room is where it was put", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100));
  el.listeners.pointermove(at("a", 100, 100 + 72 * 4));
  el.listeners.pointerup(up);
  assert.deepEqual(keptFloors(el)[0].rooms.map((r) => r.points), [square(0, 4), square(5, 0)]);
  // The other room, dragged over where it was, touches nothing...
  layer.pointerdown(el, at("b", 400, 100));
  el.listeners.pointermove(at("b", 400 - 72 * 5, 100));
  assert.equal(el._outlineBad, false);
  // ...but over where it is, it does.
  el.listeners.pointermove(at("b", 400 - 72 * 5, 100 + 72 * 3));
  assert.equal(el._outlineBad, true);
  el.listeners.pointercancel(up);
  // Dragged again and let off with Escape, it goes back to there too.
  layer.pointerdown(el, at("a", 100, 400));
  el.listeners.pointermove(at("a", 200, 400));
  press("Escape");
  assert.deepEqual(outlineTarget(el).points, square(0, 4));
  assert.equal(el.sent.length, 1);
});

test("the arrow keys move the selected room: 5 cm, or 1 with Shift", () => {
  const ways = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  for (const [key, [x, z]] of Object.entries(ways)) {
    for (const [shiftKey, step] of [[false, 0.05], [true, 0.01]]) {
      const el = element();
      el._outlineRoom = "b";
      layer.key(el, { ...at("a", 0, 0), key, shiftKey }); // focused, not selected
      assert.deepEqual(el.sent, []);
      layer.key(el, { ...at("b", 0, 0), key, shiftKey });
      assert.deepEqual([el.sent[0].room_id, el.sent[0].points[0]], ["b", [5 + x * step, z * step]]);
      assert.equal(el._focusAfter, '.room[data-room-id="b"]');
    }
  }
});

test("by touch, only the selected room is dragged: the rest still scroll", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100, { pointerType: "touch" }));
  assert.deepEqual(el.listeners, {});
  el._outlineRoom = "a";
  layer.pointerdown(el, at("a", 100, 100, { pointerType: "touch" }));
  assert.ok(el.listeners.pointermove);
});

test("a wall's length just typed keeps the room measured when it's moved", () => {
  const el = element();
  el._outlineRoom = "a";
  el._kept = new Map([["a", { points: square(0, 0), measured: true, seq: 1 }]]);
  layer.pointerdown(el, at("a", 100, 100));
  el.listeners.pointermove(at("a", 100, 172));
  el.listeners.pointerup(up);
  assert.equal(el.sent[0].measured, true);
  assert.equal(outlineTarget(el).room.measured, true);
});

test("dragged back to where it was, a room is drawn as the plan has it by then", () => {
  const el = element();
  el._kept = new Map([["a", { points: square(0, 4), measured: false, seq: 1 }]]);
  layer.pointerdown(el, at("a", 100, 400));
  el.listeners.pointermove(at("a", 100, 472));
  el._kept.clear(); // that save was refused meanwhile
  el.listeners.pointermove(at("a", 100, 400));
  el.listeners.pointerup(up);
  assert.deepEqual([el.sent, el._outlinePoints, outlineTarget(el).points], [[], null, square(0, 0)]);
});

test("no layer hears a key mid-drag, a door's included", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100));
  let held = 0;
  const door = { closest: (s) => (s === ".o-opening" ? { dataset: { opening: "d" } } : null) };
  assert.equal(drawnEvent(el, "key", { key: "Delete", preventDefault: () => (held += 1), target: door }), true);
  assert.deepEqual([held, el.sent, el._dragging], [1, [], true]);
  el.listeners.pointercancel(up);
});
