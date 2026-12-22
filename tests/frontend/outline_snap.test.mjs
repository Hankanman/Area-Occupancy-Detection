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
const { slanted, traceLayer } = await import(`${PANEL}/floor-plan-trace.js`);
const { houseLines, moveRoom, snapTo } = await import(`${PANEL}/outline-edit.js`);

const mm = (v) => Math.round(v * 1000) / 1000;
const box = (x0, z0, x1, z1) => [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
/** Walls at x -0.5 and 9, z -0.5 and 4.2: none on the grid's or a room's. */
const HOUSE = box(-0.5, -0.5, 9, 4.2);

/** Two floors, 72 px a metre from the plan's corner, shown `zoom` times as big. */
function element({ outline = HOUSE, rooms = [], zoom = 1, bare = false } = {}) {
  const listeners = {};
  const floor = (id) => ({ id, openings: [], rooms: bare ? [] : [{ id: "a", area_id: "a", points: box(0, 0, 3, 3) }, ...rooms] });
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
  // The near edge is 0.05 from the outline, the far one 0.05 from a room.
  const moved = moveRoom(box(0, 0, 3, 3), [0, 1], { xs: [], zs: [3.95] }, false, box(-1, 1.05, 9, 9));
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

// The house's walls x = 9 and z = 4.2 end at z -0.5..4.2 and x -0.5..9: out
// here, well past both, they are nobody's business.
test("a far corner of the outline pulls nothing", () => {
  assert.deepEqual(draw(element(), [[8.93, 6.04]]), [[8.95, 6.05]]);
  assert.deepEqual(cornerTo(element(), [8.93, 6.04])[2], [8.95, 6.05]);
  assert.deepEqual(draw(element(), [[9.83, 4.14]]), [[9.85, 4.15]]);
  // A room, and a wall, that are clear of the wall's end.
  const low = { rooms: [] };
  const house = box(5, -0.5, 9, 4.2);
  assert.deepEqual(moveDown(element({ ...low, outline: house }), 4.14), box(0, 1.15, 3, 4.15));
  assert.deepEqual(wallDown(element({ ...low, outline: house }), 4.14), box(0, 0, 3, 4.15));
});

test("a wall running alongside the outline's lines up, though no corner is near", () => {
  // Only the last half metre of the room's wall is beside the house's.
  const house = box(3.4, -0.5, 9, 4.2);
  assert.deepEqual(moveDown(element({ outline: house }), 4.14), box(0, 1.2, 3, 4.2));
  assert.deepEqual(wallDown(element({ outline: house }), 4.14), box(0, 0, 3, 4.2));
});

/** A house whose 12 m bottom wall leans `degrees`, from z = 5 at x = 0. */
const leaning = (degrees) => [[0, -3], [12, -3], [12, 5 + 12 * Math.tan((degrees * Math.PI) / 180)], [0, 5]];
/** Where that wall is at `x`, to the centimetre. */
const wallAt = (degrees, x) => Math.round((5 + x * Math.tan((degrees * Math.PI) / 180)) * 100) / 100;
const nothing = { xs: [], zs: [] };

test("a long wall a little off level is caught all along, where it is beside the room", () => {
  for (const degrees of [0.48, 1.9, -1.9]) {
    const house = leaning(degrees);
    for (const x of [0.3, 5, 9.7]) {
      const on = wallAt(degrees, x + 1);
      // A room 2 m wide, its bottom edge let go 6 cm short: level, on the wall.
      const moved = moveRoom(box(x, 1, x + 2, on - 0.06), [0, 0], nothing, false, house);
      assert.deepEqual(moved, box(x, mm(1.06), x + 2, on), `${degrees} deg moved at ${x}`);
      assert.equal(snapTo(on - 0.06, [], 0.05, houseLines(house, 1, x, x + 2)), on, `${degrees} deg wall at ${x}`);
      assert.equal(snapTo(wallAt(degrees, x) - 0.06, [], 0.05, houseLines(house, 1, x)), wallAt(degrees, x), `${degrees} deg corner at ${x}`);
    }
  }
});

test("a wall leaning more than 2 degrees is slanted: nothing along it", () => {
  for (const degrees of [2.1, -2.1]) {
    for (const x of [0.6, 6, 11.4]) // Only the level wall at the top answers.
      assert.deepEqual(houseLines(leaning(degrees), 1, x), [-3], `${degrees} deg at ${x}`);
  }
});

test("a room slid along a leaning wall follows it one way, level, and comes back where it was", () => {
  const el = element({ outline: leaning(1.9), bare: true });
  const from = box(1, 1, 3, 5.1);
  const slide = (dx) => moveRoom(from, [dx, 0], nothing, false, el._plan.building.osm_outline.points);
  let last = slide(0);
  for (let step = 1; step <= 400; step += 1) {
    const now = slide(step / 100);
    assert.equal(now[2][1], now[3][1], "level");
    assert.ok(now[2][1] >= last[2][1] && now[2][1] - last[2][1] <= 0.0101, `at ${step} cm: ${last[2][1]} to ${now[2][1]}`);
    // A millimetre of shake doesn't shake the room's edge back.
    assert.ok(slide(step / 100 + 0.001)[2][1] >= now[2][1]);
    last = now;
  }
  assert.ok(last[2][1] > slide(0)[2][1], "it follows the wall");
});

test("a slanted wall's corner pulls only from right by it", () => {
  const turned = () => element({ outline: TURNED });
  assert.deepEqual(draw(turned(), [[7.93, 6.07]]), [[8, 6]]);
  // In line with the corner at [8, 6] one way only.
  assert.deepEqual(draw(turned(), [[7.93, 6.37]]), [[7.95, 6.35]]);
  assert.deepEqual(cornerTo(turned(), [7.93, 6.37])[2], [7.95, 6.35]);
  assert.deepEqual(draw(turned(), [[8.34, 6.07]]), [[8.35, 6.05]]);
  // A moved room's wall passing the corner takes it; one short of it doesn't.
  const none = { xs: [], zs: [] };
  assert.equal(moveRoom(box(5, 5, 7.93, 7), [0, 0], none, false, TURNED)[1][0], 8);
  assert.equal(moveRoom(box(5, 2, 7.93, 4), [0, 0], none, false, TURNED)[1][0], 7.93);
});

test("the room being drawn stays square, though the outline is nearer", () => {
  const el = element({ outline: box(1.12, -0.5, 9, 4.2) });
  assert.deepEqual(draw(el, [[1, 1], [3, 1], [3, 3], [1.07, 3]]), [[1, 1], [3, 1], [3, 3], [1, 3]]);
});

test("closing squares up as it always has, on the outline or off it", () => {
  const el = element();
  draw(el, [[8.7, 1], [6, 1], [6, 3], [9, 3]]);
  traceLayer.click(el, pointer(el, [8.7, 1], { '[data-trace="surface"]': {} }, { timeStamp: 9000 }));
  assert.deepEqual([el._trace.closed, el._trace.points[3]], [true, [8.7, 3]]);
});

/** Seeded, so a failure can be run again. */
function random(seed) {
  let s = seed;
  return () => {
    s = (s * 48271) % 2147483647;
    return s / 2147483647;
  };
}

/** A 12 m by 9 m house of 40 corners, each up to 10 cm out, turned `degrees`. */
function noisy(degrees = 0) {
  const next = random(7);
  const side = (from, to) => Array.from({ length: 10 }, (_, i) => from.map((v, axis) => v + ((to[axis] - v) * i) / 10));
  const c = box(0, 0, 12, 9);
  const [cos, sin] = [Math.cos((degrees * Math.PI) / 180), Math.sin((degrees * Math.PI) / 180)];
  return c.flatMap((p, i) => side(p, c[(i + 1) % 4])).map(([x, z]) => {
    const [u, v] = [x + (next() - 0.5) * 0.2, z + (next() - 0.5) * 0.2];
    return [Math.round((u * cos - v * sin) * 1000) / 1000, Math.round((u * sin + v * cos) * 1000) / 1000];
  });
}

test("hand-drawn rectangles close square on a noisy outline as often as without one", () => {
  for (const degrees of [0, 3, 30]) {
    const next = random(11 + degrees);
    const house = noisy(degrees);
    // Drawn on an empty floor, and closed by pressing the first corner again.
    const skew = (outline, presses) => {
      const el = element({ outline, bare: true });
      draw(el, [...presses, presses[0]]);
      assert.equal(el._trace.closed, true);
      return slanted(el._trace.points);
    };
    let [with_, without] = [0, 0];
    for (let n = 0; n < 2000; n += 1) {
      const a = house[Math.floor(next() * house.length)];
      const [w, h] = [1 + next() * 4, 1 + next() * 4];
      // Each press up to 15 cm from where it was meant.
      const presses = box(a[0], a[1], a[0] + w, a[1] + h).map((p) => p.map((v) => v + (next() - 0.5) * 0.3));
      with_ += skew(house, presses);
      without += skew(null, presses);
    }
    assert.ok(with_ <= without, `${degrees}°: ${with_} slanted with the outline, ${without} without`);
  }
});
