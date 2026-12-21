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
  assert.equal(isDrawn({ ...own, building: { floors: [{ rooms: [rect, { id: "s", area_id: null, points: SQUARE }] }] } }), true);
  assert.equal(isDrawn({ ...own, rooms: {} }), true);
  // A room of an area AOD no longer has doesn't take the editor away.
  const gone = { id: "g", area_id: "old_area", points: SQUARE };
  assert.equal(isDrawn({ ...own, building: { floors: [{ rooms: [rect, gone] }] } }), false);
  // A second room of a held area, or an area id that is an Object name.
  assert.equal(isDrawn({ ...own, building: { floors: [{ rooms: [rect, { ...rect, id: "r2" }] }] } }), true);
  const odd = { ...own, areas: [{ area_id: "constructor" }], rooms: {} };
  assert.equal(isDrawn({ ...odd, building: { floors: [{ rooms: [{ ...rect, area_id: "constructor" }] }] } }), true);
});

test("a label lands inside an L with arms too thin for the first grid", () => {
  const ell = [[0, 0], [30, 0], [30, 0.9], [0.9, 0.9], [0.9, 30], [0, 30]];
  assert.ok(contains(ell, ...labelPoint(ell)));
});
