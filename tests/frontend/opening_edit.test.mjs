// Placing doors and windows on the plan's walls
// (frontend/panel/opening-edit.js, #933).
import assert from "node:assert/strict";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { alongWall, contactChoices, freePlace, kindOf, partedDoors, slide } = await import(`${panel}/opening-edit.js`);
const { isDrawn, placeOpenings } = await import(`${panel}/plan-geometry.js`);

const A = { id: "a", area_id: "hall", points: [[0, 0], [4, 0], [4, 3], [0, 3]] };
const B = { id: "b", area_id: "study", points: [[4, 0], [8, 0], [8, 3], [4, 3]] };
const door = (more) => ({ id: "d", room_id: "a", edge: 1, offset: 1.5, width: 0.8, type: "door", ...more });
const free = (openings, { room = A, edge = 1, width = 0.8 } = {}) =>
  freePlace(room, edge, width, placeOpenings({ rooms: [A, B], openings }, 0.24), 0.24);

test("a new opening goes in the middle of its wall, or beside what's there", () => {
  assert.equal(free([]), 1.5);
  const beside = free([door()]);
  assert.ok(beside === 0.7 || beside === 2.3, String(beside));
});

test("an opening on the wall's other side is in the way too", () => {
  // Room b's edge 3 is the same wall, run the other way.
  assert.equal(free([door({ room_id: "b", edge: 3, offset: 1.2 })]) === 1.5, false);
  // One on another wall isn't.
  assert.equal(free([door({ edge: 0, offset: 3.5 }), door({ id: "e", room_id: "b", edge: 1 })]), 1.5);
});

test("there may be no room at all", () => {
  assert.equal(free([door({ width: 2.4 })]), null);
  assert.equal(free([], { width: 3.2 }), null);
  assert.equal(free([], { width: 3 }), 1.5); // exactly the wall
});

test("a dragged opening keeps to its wall, the grid and the wall's middle", () => {
  assert.equal(slide(3, 0.8, -5), 0.4);
  assert.equal(slide(3, 0.8, 9), 2.6);
  assert.equal(slide(3, 0.8, 0.83), 0.85);
  assert.equal(slide(3.13, 0.8, 1.6), 1.565);
  assert.equal(slide(3.13, 0.8, 1.6, 0.01), 1.6); // Shift: no pull to the middle
});

test("arrow keys move an opening the way they point, whichever way its wall runs", () => {
  assert.equal(alongWall("ArrowRight", [1, 0]), 1);
  assert.equal(alongWall("ArrowRight", [-1, 0]), -1);
  assert.equal(alongWall("ArrowDown", [0, 1]), 1);
  assert.equal(alongWall("ArrowDown", [1, 0]), 0);
  assert.equal(alongWall("ArrowDown", [0.98, 0.2]), 0); // nearly across it
  assert.equal(alongWall("Tab", [1, 0]), 0);
});

test("a doorless opening is told from a door", () => {
  assert.equal(kindOf({ type: "door", style: "passage" }), "passage");
  assert.equal(kindOf({ type: "door", style: null }), "door");
  assert.equal(kindOf({ type: "garage" }), "garage");
});

test("sensors in the room's own area come first, and the linked one is never lost", () => {
  const contact = (name, device_class = "door") => ({ attributes: { friendly_name: name, device_class } });
  const hass = {
    states: {
      "binary_sensor.back": contact("Back door"),
      "binary_sensor.hall": contact("Hall door"),
      "binary_sensor.motion": contact("Motion", "motion"),
      "cover.garage": contact("Garage", "garage"),
      "sensor.door": contact("Not one"),
    },
    entities: { "binary_sensor.hall": { device_id: "dev" }, "binary_sensor.back": { area_id: "garden" } },
    devices: { dev: { area_id: "hall" } },
  };
  const ids = (list) => list.map((c) => c.id);
  const { near, rest } = contactChoices(hass, "hall", null);
  assert.deepEqual(ids(near), ["binary_sensor.hall"]);
  assert.deepEqual(ids(rest), ["binary_sensor.back", "cover.garage"]);
  assert.deepEqual(ids(contactChoices(hass, "hall", "binary_sensor.motion").rest), ["binary_sensor.back", "cover.garage", "binary_sensor.motion"]);
  assert.deepEqual(ids(contactChoices(hass, "hall", "binary_sensor.gone").near), ["binary_sensor.gone", "binary_sensor.hall"]);
});

const plan = (rooms, openings) => ({
  building: { floors: [{ id: "g", rooms, openings }] },
  areas: [{ area_id: "hall", area_name: "Hall" }, { area_id: "study", area_name: "Study" }],
  rooms: { hall: [], study: [] },
});
const away = { ...B, points: B.points.map(([x, z]) => [x + 1, z]) };

test("a door whose wall is no longer shared is told of, once it leads nowhere", () => {
  const before = plan([A, B], [door()]);
  assert.match(partedDoors(before, plan([A, away], [door()])), /door from Hall no longer leads to Study/);
  assert.equal(partedDoors(before, before), "");
  // Windows lead nowhere anyway, and a deleted door or room was meant.
  assert.equal(partedDoors(plan([A, B], [door({ type: "window" })]), plan([A, away], [door({ type: "window" })])), "");
  assert.equal(partedDoors(before, plan([A, away], [])), "");
  assert.equal(partedDoors(before, plan([A], [door()])), "");
  // One that already led outside.
  assert.equal(partedDoors(plan([A, away], [door()]), plan([A, { ...away, points: B.points.map(([x, z]) => [x + 2, z]) }], [door()])), "");
});

test("sliding a door along its wall is no surprise to its mover", () => {
  const short = { ...B, points: [[4, 0], [7, 0], [7, 1.6], [4, 1.6]] };
  assert.equal(partedDoors(plan([A, short], [door({ offset: 1 })]), plan([A, short], [door({ offset: 2.4 })])), "");
});

test("a sketch with a door on one of its rooms is drawn, so the door shows", () => {
  assert.equal(isDrawn(plan([A, B], [])), false);
  assert.equal(isDrawn(plan([A, B], [door()])), true);
  // One that can't be drawn doesn't count: nobody could pick it to delete it.
  assert.equal(isDrawn(plan([A, B], [door({ room_id: "gone" })])), false);
  assert.equal(isDrawn(plan([A, B], [door({ edge: 9 })])), false);
});

test("a room a whole wall's thickness away is still through the wall", () => {
  for (const [gap, wall] of [[0.235, 0.24], [0.24, 0.24], [0.3, 0.3], [0.6, 0.6]]) {
    const far = { ...B, points: B.points.map(([x, z]) => [x + gap, z]) };
    assert.equal(placeOpenings({ rooms: [A, far], openings: [door()] }, wall)[0].beyond, "b", `${gap} in ${wall}`);
  }
});

test("only what is on the same wall is in a new opening's way", () => {
  // Beyond a wall's thickness; and on another wall of the same room, level with it.
  const apart = { ...B, points: B.points.map(([x, z]) => [x + 0.5, z]) };
  const place = (rooms, openings) => freePlace(A, 1, 0.8, placeOpenings({ rooms, openings }, 0.24), 0.24);
  assert.equal(place([A, apart], [door({ room_id: "b", edge: 3 })]), 1.5);
  assert.equal(place([A, B], [door({ edge: 3 })]), 1.5);
  // Just behind it, but in the wall square to it: a full-width one still fits.
  const square = placeOpenings({ rooms: [A, B], openings: [door({ room_id: "b", edge: 2, offset: 3.85, width: 0.3 })] }, 0.24);
  assert.equal(freePlace(A, 1, 3, square, 0.24), 1.5);
});

test("a place beside another opening doesn't round into it", () => {
  // The other starts at 1.3735: 0.874 would overlap it by half a millimetre.
  const wall = { id: "a", points: [[0, 0], [2.6, 0], [2.6, 3], [0, 3]] };
  const placed = placeOpenings({ rooms: [wall], openings: [{ id: "o", room_id: "a", edge: 0, offset: 1.974, width: 1.201, type: "door" }] }, 0.24);
  assert.equal(freePlace(wall, 0, 1, placed, 0.24), 0.873);
});
