// Editing the floor plan (frontend/panel/floor-layout.js): moving walls,
// measured rooms, and saving to the centimetre.
import assert from "node:assert/strict";
import test from "node:test";

import {
  MIN_ROOM_SIDE,
  apart,
  kinds,
  layoutHome,
  moveWall,
  overlaps,
  resizeRoom,
  sharedWall,
  swapRooms,
  toSaved,
  walls,
} from "../../custom_components/area_occupancy/frontend/panel/floor-layout.js";
import { DETACHED } from "./homes.mjs";

const ground = DETACHED[1].rooms;
const fresh = () => layoutHome(DETACHED).get("ground");
const area = (r) => r.w * r.h;
const near = (a, b, tolerance = 0.006) => Math.abs(a - b) <= tolerance;
const indoor = (rects) => ground.filter((r) => kinds(ground).get(r.area_id) === "indoor").map((r) => rects[r.area_id]);
const solid = (rects) => {
  const inside = indoor(rects);
  for (let i = 0; i < inside.length; i += 1) for (let j = i + 1; j < inside.length; j += 1) assert.ok(!overlaps(inside[i], inside[j]));
};
/** The wall between two rooms, as walls() gives it. */
const wallBetween = (rects, a, b) => {
  const shared = sharedWall(rects[a], rects[b]);
  return walls(ground, rects).find((w) => w.vertical === shared.vertical && near(w.at, shared.at) && w.from <= shared.from + 0.01 && w.to >= shared.to - 0.01);
};

test("a saved plan keeps every shared wall, to the centimetre", () => {
  const layouts = layoutHome(DETACHED);
  const again = layoutHome(DETACHED, toSaved(layouts));
  for (const f of DETACHED) assert.deepEqual(apart(f.rooms, again.get(f.floor_id)), [], f.floor_id);
  // And saving it again changes nothing.
  assert.deepEqual(toSaved(again), toSaved(layouts));
});

test("every wall between two rooms is one the user can move", () => {
  const rects = fresh();
  for (const r of ground) {
    for (const n of r.neighbours) {
      if (kinds(ground).get(n) !== "indoor" || kinds(ground).get(r.area_id) !== "indoor") continue;
      assert.ok(wallBetween(rects, r.area_id, n), `${r.area_id} | ${n}`);
    }
  }
});

test("moving a wall resizes the rooms either side and keeps the house solid", () => {
  const rects = fresh();
  const wall = wallBetween(rects, "kitchen", "dining_room");
  const total = indoor(rects).reduce((s, r) => s + area(r), 0);
  // A little way, so no door is lost.
  const result = moveWall(ground, rects, wall, 0.2);
  assert.ok(result.rects, JSON.stringify(result));
  solid(result.rects);
  assert.ok(near(indoor(result.rects).reduce((s, r) => s + area(r), 0), total), "the house is the same size");
  assert.ok(!near(area(result.rects.kitchen), area(rects.kitchen)) || !near(area(result.rects.dining_room), area(rects.dining_room)));
});

test("a wall can't make a room thinner than a doorway", () => {
  const rects = fresh();
  const wall = wallBetween(rects, "kitchen", "dining_room");
  const result = moveWall(ground, rects, wall, 50);
  assert.ok(result.refused, "refused");
  assert.ok(["thin", "parted", "overlap"].includes(result.refused));
  assert.ok(MIN_ROOM_SIDE > 0.5);
});

test("a wall that would part neighbours is refused, naming them", () => {
  // A beside B over C; A and C share a metre of wall at x = 2, from y 1 to 2.
  const room = (area_id, neighbours) => ({ area_id, area_name: area_id, purpose: "social", neighbours });
  const rooms = [room("a", ["b", "c", "d"]), room("b", ["a", "c"]), room("c", ["a", "b", "d"]), room("d", ["a", "c"])];
  const rects = { a: { x: 0, y: 0, w: 2, h: 2 }, b: { x: 2, y: 0, w: 2, h: 1 }, c: { x: 2, y: 1, w: 2, h: 3 }, d: { x: 0, y: 2, w: 2, h: 2 } };
  const wall = walls(rooms, rects).find((w) => !w.vertical && near(w.at, 1));
  // Down 0.1 m leaves 0.9 m for the door: fine. Down 0.4 m leaves 0.6 m.
  assert.ok(moveWall(rooms, rects, wall, 0.1).rects);
  const result = moveWall(rooms, rects, wall, 0.4);
  assert.equal(result.refused, "parted");
  assert.deepEqual(result.pairs, [["a", "c"]]);
});

test("moving the front wall moves the driveway and garage with it", () => {
  const rects = fresh();
  const front = Math.max(...indoor(rects).map((r) => r.y + r.h));
  const wall = walls(ground, rects).find((w) => !w.vertical && near(w.at, front));
  const result = moveWall(ground, rects, wall, 0.5);
  assert.ok(result.rects, JSON.stringify(result));
  assert.ok(near(result.rects.driveway.y, rects.driveway.y + 0.5));
  assert.ok(near(result.rects.garage.y, rects.garage.y + 0.5));
  assert.ok(near(result.rects.hallway.y + result.rects.hallway.h, front + 0.5), "the hall still reaches the front");
});

test("a room takes its measured size, and its neighbours give way", () => {
  const rects = fresh();
  const width = Math.round((rects.kitchen.w + 0.3) * 100) / 100;
  const depth = Math.round((rects.kitchen.h - 0.2) * 100) / 100;
  const result = resizeRoom(ground, rects, "kitchen", width, depth);
  assert.ok(result.rects, JSON.stringify(result));
  assert.ok(near(result.rects.kitchen.w, width) && near(result.rects.kitchen.h, depth));
  solid(result.rects);
  assert.deepEqual(apart(ground, result.rects), []);
});

test("a measured room keeps its size: walls, swaps and other measurements go round it", () => {
  const rects = fresh();
  const measured = new Set(["kitchen"]);
  const wall = wallBetween(rects, "kitchen", "dining_room");
  assert.deepEqual(moveWall(ground, rects, wall, 0.2, measured), { refused: "measured", ids: ["kitchen"] });
  assert.deepEqual(swapRooms(ground, rects, "kitchen", "dining_room", measured).measured, ["kitchen"]);
  // Re-measuring the kitchen itself is allowed.
  assert.ok(resizeRoom(ground, rects, "kitchen", rects.kitchen.w, rects.kitchen.h + 0.1, measured).rects);
});
