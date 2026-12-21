// Dragging a whole room on the plan (frontend/panel/floor-plan-outline.js, #930).
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const { outlineLayer: layer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-outline.js");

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
    _frames: { g: { x: 0, z: 0 } },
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
const at = (id, x, y, more = {}) => ({
  clientX: x, clientY: y, button: 0, pointerId: 1, pointerType: "mouse", preventDefault() {}, ...more,
  target: { closest: (s) => (s === ".room[data-room-id]" ? { dataset: { roomId: id } } : s === ".plan" ? { dataset: { floor: "g" } } : null) },
});

test("a press selects a room; dragging it saves where it lands", () => {
  const el = element();
  layer.pointerdown(el, at("a", 100, 100));
  el.listeners.pointermove(at("a", 102, 101));
  el.listeners.pointerup();
  assert.equal(el._outlineRoom, "a");
  assert.deepEqual(el.sent, []);
  layer.pointerdown(el, at("a", 100, 100));
  el.listeners.pointermove(at("a", 100, 172));
  el.listeners.pointerup();
  assert.deepEqual([el.sent[0].area_id, el.sent[0].points], ["a", square(0, 1)]);
  assert.equal(el._dragging, false);
});

test("Escape, or losing the pointer, puts a dragged room back", () => {
  for (const end of [(el) => layer.key(el, { key: "Escape", preventDefault() {} }), (el) => el.listeners.pointercancel()]) {
    const el = element();
    layer.pointerdown(el, at("a", 100, 100));
    el.listeners.pointermove(at("a", 316, 100)); // onto the other room
    assert.equal(el._outlineBad, true);
    end(el);
    assert.deepEqual([el.sent, el._outlinePoints, el._outlineBad, el._dragging], [[], null, false, false]);
    assert.deepEqual(el.listeners, {});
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
