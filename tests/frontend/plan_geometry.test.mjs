// Drawing the stored plan (frontend/panel/plan-geometry.js, #970).
import assert from "node:assert/strict";
import test from "node:test";

import {
  bounds,
  contains,
  drawnFloors,
  edgeDistance,
  isDrawn,
  labelPoint,
  notOnPlan,
  placeOpenings,
  pathOf,
  planBounds,
  polygonArea,
} from "../../custom_components/area_occupancy/frontend/panel/plan-geometry.js";

// An L: 4 m wide along the top, its lower-right quarter missing.
const L = [
  [-0.01, -0.04],
  [4, -0.04],
  [4, 2.5],
  [2.5, 2.5],
  [2.5, 4],
  [-0.01, 4],
];
const SQUARE = [
  [0, 0],
  [3, 0],
  [3, 3],
  [0, 3],
];

test("bounds and area of an outline", () => {
  assert.deepEqual(bounds(L), { minX: -0.01, minZ: -0.04, maxX: 4, maxZ: 4 });
  assert.equal(polygonArea(SQUARE), 9);
  // Either way round.
  assert.equal(polygonArea([...SQUARE].reverse()), 9);
  // The L is its box less the missing quarter.
  assert.ok(Math.abs(polygonArea(L) - (4.01 * 4.04 - 1.5 * 1.5)) < 1e-9);
});

test("inside an L, but not in the corner it doesn't have", () => {
  assert.ok(contains(L, 1, 1));
  assert.ok(contains(L, 1, 3.5));
  assert.ok(!contains(L, 3.5, 3.5));
  assert.ok(!contains(L, 5, 1));
  assert.equal(edgeDistance(SQUARE, 1.5, 1.5), 1.5);
  assert.equal(edgeDistance(SQUARE, 1.5, 0.25), 0.25);
});

test("a label sits deep inside the room, for an L too", () => {
  const [x, z] = labelPoint(SQUARE);
  assert.ok(Math.abs(x - 1.5) < 0.05 && Math.abs(z - 1.5) < 0.05);
  const [lx, lz] = labelPoint(L);
  assert.ok(contains(L, lx, lz));
  // Far from every wall: at least as deep as the L's arms allow.
  assert.ok(edgeDistance(L, lx, lz) > 1.1);
  // The bounding box's centre would have been close to the missing corner.
  assert.ok(edgeDistance(L, lx, lz) > edgeDistance(L, 2, 2));
});

test("a path in pixels from the plan's top left", () => {
  assert.equal(pathOf(SQUARE, { x: -1, z: 0 }, 10), "M10.0,0.0 L40.0,0.0 L40.0,30.0 L10.0,30.0 Z");
});

const AREAS = [
  { area_id: "living_room", area_name: "Lounge" },
  { area_id: "bedroom", area_name: "Bedroom" },
  { area_id: "garage", area_name: "Garage" },
];
const BUILDING = {
  floors: [
    {
      id: "ground",
      name: "Ground",
      elevation: 0,
      ha_floor: "ground",
      rooms: [
        { id: "r_1", name: "Living room", area_id: "living_room", points: L },
        { id: "r_2", name: "Stairs", area_id: null, points: [[4.07, 0], [5, 0], [5, 2.5], [4.07, 2.5]] },
        { id: "r_3", name: "Utility", area_id: "utility", points: [[0, 4.1], [2, 4.1], [2, 5], [0, 5]] },
      ],
    },
    { id: "first", name: "First", elevation: 2.62, ha_floor: "first_floor", rooms: [{ id: "r_4", name: "Bed", area_id: "bedroom", points: SQUARE }] },
    { id: "loft", name: "Loft", elevation: 5.2, ha_floor: null, rooms: [] },
  ],
};

test("floors are drawn top first, each room tied to its AOD area when it has one", () => {
  const floors = drawnFloors(BUILDING, AREAS, [{ floor_id: "first_floor", name: "Upstairs", icon: "mdi:home-floor-1" }]);
  // An empty floor isn't drawn.
  assert.deepEqual(
    floors.map((f) => [f.id, f.name, f.icon]),
    [
      ["first", "Upstairs", "mdi:home-floor-1"],
      ["ground", "Ground", null],
    ]
  );
  const [lounge, stairs, utility] = floors[1].rooms;
  // An AOD area's room goes by the area's name.
  assert.equal(lounge.name, "Lounge");
  assert.equal(lounge.area.area_id, "living_room");
  assert.ok(contains(L, ...lounge.label));
  // A room on no area, or on an area AOD doesn't track, has no live state.
  assert.equal(stairs.area, null);
  assert.equal(utility.area, null);
  assert.equal(utility.area_id, "utility");
  assert.equal(utility.name, "Utility");
});

test("every floor shares one box, and areas missing from the plan are listed", () => {
  const floors = drawnFloors(BUILDING, AREAS);
  assert.deepEqual(planBounds(floors), { minX: -0.01, minZ: -0.04, maxX: 5, maxZ: 5 });
  assert.deepEqual(
    notOnPlan(BUILDING, AREAS).map((a) => a.area_id),
    ["garage"]
  );
});

test("the stored plan is drawn when the sketch can't hold it", () => {
  const rect = { id: "r", area_id: "lounge", points: SQUARE };
  const own = {
    source: "aod",
    areas: [{ area_id: "lounge" }, { area_id: "hall" }],
    rooms: { lounge: [0, 0, 300, 300] },
    building: { floors: [{ rooms: [rect] }] },
  };
  // AOD's own rectangles: the sketch, with its editor.
  assert.equal(isDrawn(own), false);
  assert.equal(isDrawn({ ...own, building: undefined }), false);
  // NeonPlan's plan, a room on no area, or one the editor doesn't hold.
  assert.equal(isDrawn({ ...own, source: "neonplan" }), true);
  assert.equal(isDrawn({ ...own, source: "nextfloor" }), true);
  assert.equal(isDrawn({ ...own, building: { floors: [{ rooms: [rect, { id: "s", area_id: null, points: SQUARE }] }] } }), true);
  assert.equal(isDrawn({ ...own, rooms: {} }), true);
  // A room of an area AOD doesn't track: the sketch would hide it.
  const hall = { id: "g", area_id: "hallway", points: SQUARE };
  assert.equal(isDrawn({ ...own, building: { floors: [{ rooms: [rect, hall] }] } }), true);
  // A second room of a held area, or an area id that is an Object name.
  assert.equal(isDrawn({ ...own, building: { floors: [{ rooms: [rect, { ...rect, id: "r2" }] }] } }), true);
  const odd = { ...own, areas: [{ area_id: "constructor" }], rooms: {} };
  assert.equal(isDrawn({ ...odd, building: { floors: [{ rooms: [{ ...rect, area_id: "constructor" }] }] } }), true);
});

test("a label lands inside an L with arms too thin for the first grid", () => {
  const ell = [[0, 0], [30, 0], [30, 0.9], [0.9, 0.9], [0.9, 30], [0, 30]];
  assert.ok(contains(ell, ...labelPoint(ell)));
});

// Two rooms 4 m by 3 m, side by side with a 0.1 m wall between them.
const twoRooms = (openings) => ({
  rooms: [
    { id: "a", points: [[0, 0], [4, 0], [4, 3], [0, 3]] },
    { id: "b", points: [[4.1, 0], [8, 0], [8, 3], [4.1, 3]] },
  ],
  openings,
});
const near = (actual, expected) => actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 1e-9, `${actual} != ${expected}`));

test("a door sits on its room's edge, facing into the room", () => {
  // Edge 1 runs (4,0) to (4,3): the wall shared with room b.
  const [door] = placeOpenings(twoRooms([{ id: "d", room_id: "a", edge: 1, offset: 1.5, width: 0.8, type: "door", hinge: "left" }]), 0.35);
  near(door.c, [4, 1.5]);
  near(door.u, [0, 1]);
  near(door.n, [-1, 0]); // into room a
  // Through the wall to room b: about 0.1 m, not the outside wall's 0.35.
  assert.ok(door.depth > 0.09 && door.depth < 0.12, String(door.depth));
  // Facing the wall from room a (east), the left hand is north: up the plan.
  near(door.toHinge, [0, -1]);
  assert.equal(door.swing, "in");
  assert.equal(door.leaves, 1);
});

test("a hinge on the right, and a window in an outside wall", () => {
  const placed = placeOpenings(
    twoRooms([
      { id: "d", room_id: "a", edge: 1, offset: 1.5, width: 0.8, type: "door", hinge: "right", swing: "out", leaves: 2 },
      { id: "w", room_id: "a", edge: 0, offset: 2, width: 1.2, type: "window" },
    ]),
    0.35
  );
  near(placed[0].toHinge, [0, 1]);
  assert.equal(placed[0].swing, "out");
  assert.equal(placed[0].leaves, 2);
  const window = placed[1];
  near(window.c, [2, 0]);
  near(window.n, [0, 1]);
  assert.equal(window.type, "window");
  assert.equal(window.depth, 0.35); // nothing beyond: an outside wall
});

test("openings it can't place are left out, and a sensor must be an entity id", () => {
  const placed = placeOpenings(
    twoRooms([
      { id: "free", room_id: "a", edge: 0, offset: 1, width: 0.8, type: "door", wall: "w1" },
      { id: "no-room", room_id: "zz", edge: 0, offset: 1, width: 0.8, type: "door" },
      { id: "no-edge", room_id: "a", edge: 9, offset: 1, width: 0.8, type: "door" },
      { id: "no-width", room_id: "a", edge: 0, offset: 1, width: 0, type: "door" },
      { id: "ok", room_id: "a", edge: 0, offset: 9, width: 0.8, type: "door", contact: "none" },
      { id: "linked", room_id: "b", edge: 0, offset: 1, width: 0.8, type: "door", contact: "binary_sensor.front_door" },
    ]),
    0.35
  );
  assert.deepEqual(placed.map((o) => o.id), ["ok", "linked"]);
  near(placed[0].c, [3.6, 0]); // past the edge's end: the whole opening stays on its wall
  assert.equal(placed[0].contact, null);
  assert.equal(placed[1].contact, "binary_sensor.front_door");
});

test("a door in a corner faces into its room, whichever way the outline runs", () => {
  const clockwise = [[0, 0], [4, 0], [4, 3], [0, 3]];
  const anticlockwise = [...clockwise].reverse();
  for (const points of [clockwise, anticlockwise]) {
    const floor = {
      rooms: [
        { id: "a", points },
        { id: "b", points: [[4.1, 0], [8, 0], [8, 3], [4.1, 3]] },
      ],
      // On the wall shared with b (x = 4), pushed to each end.
      openings: [0, 99].map((offset, i) => {
        const edge = points.findIndex(([x], j) => x === 4 && points[(j + 1) % 4][0] === 4);
        return { id: `d${i}`, room_id: "a", edge, offset, width: 0.8, type: "door" };
      }),
    };
    for (const door of placeOpenings(floor, 0.35)) {
      near(door.n, [-1, 0]); // into room a
      assert.ok(door.depth > 0.09 && door.depth < 0.12, String(door.depth)); // through to b
      assert.ok(door.c[1] >= 0.4 - 1e-9 && door.c[1] <= 2.6 + 1e-9, String(door.c)); // on its wall
    }
  }
});

test("two leaves, however the plan spells it", () => {
  const [door] = placeOpenings(
    { rooms: [{ id: "a", points: [[0, 0], [4, 0], [4, 3], [0, 3]] }], openings: [{ id: "d", room_id: "a", edge: 0, offset: 2, width: 1.6, type: "door", leaves: "2" }] },
    0.35
  );
  assert.equal(door.leaves, 2);
  assert.equal(door.room_id, "a");
});
