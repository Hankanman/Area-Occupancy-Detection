// Rooms line up with the house outline as their shapes are edited (#1016):
// drawing by corners, moving a room, and dragging a corner or a wall.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
globalThis.CustomEvent ??= class {
  constructor(type, options) {
    Object.assign(this, { type }, options);
  }
};
const PANEL = "../../custom_components/area_occupancy/frontend/panel";
const { outlineLayer } = await import(`${PANEL}/floor-plan-outline.js`);
const { squared, traceLayer } = await import(`${PANEL}/floor-plan-trace.js`);
const { moveRoom, snapTo } = await import(`${PANEL}/outline-edit.js`);

const box = (x0, z0, x1, z1) => [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
/** Walls at x -0.5 and 9, z -0.5 and 4.2: none on the grid's or a room's. */
const HOUSE = box(-0.5, -0.5, 9, 4.2);

/** Two floors, 72 px a metre from the plan's corner, shown `zoom` times as big. */
function element({ outline = HOUSE, rooms = [], zoom = 1 } = {}) {
  const listeners = {};
  const floor = (id) => ({ id, openings: [], rooms: [{ id: "a", area_id: "a", points: box(0, 0, 3, 3) }, ...rooms] });
  const el = {
    sent: [],
    listeners,
    zoom,
    _outlines: true,
    _outlineRoom: "a",
    _outlinePoints: null,
    _frames: { g: { x: 0, z: 0, width: 720, height: 720 }, u: { x: 0, z: 0, width: 720, height: 720 } },
    _saveSeq: 0,
    _plan: { areas: [], building: { floors: [floor("g"), floor("u")], ...(outline ? { osm_outline: { points: outline } } : {}) } },
    _renderDrawn() {},
    dispatchEvent: (e) => el.sent.push(e.detail),
    setPointerCapture() {},
    addEventListener: (type, fn) => (listeners[type] = fn),
    removeEventListener: (type) => delete listeners[type],
    shadowRoot: {
      querySelector: (s) =>
        s.startsWith(".plan") ? { dataset: { width: "720", scale: "1" }, getBoundingClientRect: () => ({ left: 0, top: 0, width: 720 * zoom }) } : null,
    },
  };
  return el;
}

/** A pointer at [x, z] metres, over what `over` names. */
const pointer = (el, [x, z], over, { floor = "g", ...more } = {}) => ({
  clientX: x * 72 * el.zoom,
  clientY: z * 72 * el.zoom,
  button: 0,
  pointerId: 1,
  pointerType: "mouse",
  timeStamp: 1000,
  detail: 1,
  preventDefault() {},
  ...more,
  target: { matches: () => false, closest: (s) => (s === ".plan" ? { dataset: { floor } } : (over[s] ?? null)) },
});

const ROOM = { ".room[data-room-id]": { dataset: { roomId: "a" } } };
const CORNER = { ".o-corner, .o-reach[data-corner]": {} };
const wall = (i) => ({ ".o-wall": { dataset: { wall: String(i) } } });

/** Press at `from`, drag to `to`, let go: the corners saved. */
function drag(el, over, from, to, more) {
  outlineLayer.pointerdown(el, pointer(el, from, over, more));
  el.listeners.pointermove(pointer(el, to, over, more));
  el.listeners.pointerup({ pointerId: 1 });
  return el.sent.at(-1).points;
}

const moveDown = (el, to, more) => drag(el, ROOM, [1, 1], [1, 1 + to - 3], more);
const cornerTo = (el, to, more) => drag(el, CORNER, [3, 3], to, more);
const wallDown = (el, to, more) => drag(el, wall(2), [1, 3], [1, to], more);

/** Corners pressed one by one on a floor: where they went. */
function draw(el, presses, more) {
  el._trace = { floor: more?.floor ?? "g", rooms: ["a"], points: [], free: [], cursor: null, closed: false };
  presses.forEach((at, i) => traceLayer.click(el, pointer(el, at, { '[data-trace="surface"]': {} }, { ...more, timeStamp: 1000 * (i + 1) })));
  return el._trace.points;
}

for (const pointerType of ["mouse", "touch"]) {
  const by = { pointerType };

  test(`${pointerType}: a moved room lines up with the outline`, () => {
    assert.deepEqual(moveDown(element(), 4.14, by), box(0, 1.2, 3, 4.2));
  });

  test(`${pointerType}: a dragged corner lines up with the outline`, () => {
    assert.deepEqual(cornerTo(element(), [8.93, 4.14], by), box(0, 0, 9, 4.2));
  });

  test(`${pointerType}: a dragged wall lines up with the outline, level or upright`, () => {
    assert.deepEqual(wallDown(element(), 4.14, by), box(0, 0, 3, 4.2));
    assert.deepEqual(drag(element(), wall(1), [3, 1], [8.93, 1], by), box(0, 0, 9, 3));
  });

  test(`${pointerType}: a corner of a room being drawn lines up with the outline`, () => {
    assert.deepEqual(draw(element(), [[8.93, 4.14]], by), [[9, 4.2]]);
  });
}

test("Shift ignores the outline", () => {
  const shift = { shiftKey: true };
  assert.deepEqual(moveDown(element(), 4.14, shift), box(0, 1.14, 3, 4.14));
  assert.deepEqual(cornerTo(element(), [8.93, 4.14], shift)[2], [8.93, 4.14]);
  assert.deepEqual(wallDown(element(), 4.14, shift), box(0, 0, 3, 4.14));
  assert.deepEqual(draw(element(), [[8.93, 4.14]], shift), [[8.93, 4.14]]);
});

test("another floor lines up with the same outline", () => {
  const up = { floor: "u" };
  assert.deepEqual(moveDown(element(), 4.14, up), box(0, 1.2, 3, 4.2));
  assert.deepEqual(cornerTo(element(), [8.93, 4.14], up)[2], [9, 4.2]);
  assert.deepEqual(wallDown(element(), 4.14, up), box(0, 0, 3, 4.2));
  assert.deepEqual(draw(element(), [[8.93, 4.14]], up), [[9, 4.2]]);
});

test("without an outline everything goes to the grid, as before", () => {
  const bare = () => element({ outline: null });
  assert.deepEqual(moveDown(bare(), 4.14), box(0, 1.15, 3, 4.15));
  assert.deepEqual(cornerTo(bare(), [8.93, 4.14])[2], [8.95, 4.15]);
  assert.deepEqual(wallDown(bare(), 4.14), box(0, 0, 3, 4.15));
  assert.deepEqual(draw(bare(), [[8.93, 4.14]]), [[8.95, 4.15]]);
});

test("the nearer of a room's wall and the outline wins, and a tie goes to the room", () => {
  // Another room's top wall at z 4.1, the outline's at 4.2.
  const near = () => element({ rooms: [{ id: "b", area_id: "b", points: box(5, 4.1, 7, 6) }] });
  for (const [to, onto] of [[4.17, 4.2], [4.13, 4.1], [4.15, 4.1]]) {
    assert.equal(moveDown(near(), to)[2][1], onto, `move to ${to}`);
    assert.equal(cornerTo(near(), [3, to])[2][1], onto, `corner to ${to}`);
    assert.equal(wallDown(near(), to)[2][1], onto, `wall to ${to}`);
    assert.equal(draw(near(), [[4, to]])[0][1], onto, `drawn at ${to}`);
  }
});

test("a tie goes to the room's wall whichever side of the moved room meets it", () => {
  const none = { xs: [], zs: [] };
  // The near edge is 0.05 from the outline, the far one 0.05 from a room.
  const moved = moveRoom(box(0, 0, 3, 3), [0, 1], { ...none, zs: [3.95] }, false, { ...none, zs: [1.05] });
  assert.equal(moved[0][1], 0.95);
  assert.equal(snapTo(4.15, [4.1], 0.05, [4.2]), 4.1);
});

// The house turned: no wall level or upright.
const TURNED = [[4, 4], [8, 6], [6, 10], [2, 8]];

test("a turned outline gives its corners' lines, as a room does, and nothing along a slanted wall", () => {
  const turned = () => element({ outline: TURNED });
  assert.deepEqual(draw(turned(), [[7.93, 6.07]]), [[8, 6]]);
  assert.deepEqual(cornerTo(turned(), [7.93, 6.07])[2], [8, 6]);
  // Just off the wall from [4, 4] to [8, 6]: left on the grid, not pulled onto it.
  assert.deepEqual(draw(turned(), [[5.02, 4.53]]), [[5, 4.55]]);
});

test("the outline is read where it is drawn, moved and not yet confirmed", () => {
  const moved = () => Object.assign(element(), { _osmDraft: box(-0.5, -0.5, 9.3, 4.5) });
  assert.deepEqual(moveDown(moved(), 4.44)[2], [3, 4.5]);
  assert.deepEqual(cornerTo(moved(), [9.23, 4.44])[2], [9.3, 4.5]);
  assert.deepEqual(wallDown(moved(), 4.44)[2], [3, 4.5]);
  assert.deepEqual(draw(moved(), [[9.23, 4.44]]), [[9.3, 4.5]]);
});

test("zoomed in, the outline is reached from as near as a room's wall is", () => {
  const zoomed = () => element({ zoom: 3 });
  assert.equal(moveDown(zoomed(), 4.14)[2][1], 4.2);
  assert.equal(moveDown(zoomed(), 4.04)[2][1], 4.05);
  assert.equal(cornerTo(zoomed(), [3, 4.14])[2][1], 4.2);
  assert.equal(wallDown(zoomed(), 4.14)[2][1], 4.2);
  assert.deepEqual(draw(zoomed(), [[8.93, 4.14]]), [[9, 4.2]]);
});

test("closing doesn't slide the last corner off the outline", () => {
  const points = [[8.7, 1], [6, 1], [6, 3], [9, 3]];
  assert.deepEqual(squared(points)[3], [8.7, 3]);
  assert.deepEqual(squared(points, false, [], { xs: [9], zs: [] })[3], [9, 3]);
  // And the drawing passes the outline along.
  const el = element();
  draw(el, points);
  traceLayer.click(el, pointer(el, points[0], { '[data-trace="surface"]': {} }, { timeStamp: 9000 }));
  assert.deepEqual([el._trace.closed, el._trace.points[3]], [true, [9, 3]]);
});
