// The floor plan's layout (frontend/panel/floor-layout.js), run with
// `node --test tests/frontend` (tests/test_frontend.py runs it under pytest).
import assert from "node:assert/strict";
import test from "node:test";

import {
  apart,
  kinds,
  layoutHome,
  mainBedrooms,
  overlaps,
  sharedWall,
  swapRooms,
  targetAreas,
  toSaved,
} from "../../custom_components/area_occupancy/frontend/panel/floor-layout.js";

const room = (area_id, purpose, neighbours, area_name = area_id) => ({ area_id, area_name, purpose, neighbours });

// A detached family house: hall, three reception rooms, kitchen and utility,
// a WC off the hall; four rooms upstairs off the landing, one with an en
// suite; a garden behind with an annex, a driveway in front with a garage.
const ground = [
  room("hallway", "passageway", ["living_room", "kitchen", "wc", "driveway", "landing"]),
  room("living_room", "social", ["hallway", "dining_room"]),
  room("dining_room", "eating", ["living_room", "kitchen"]),
  room("kitchen", "food_prep", ["hallway", "dining_room", "utility", "garden"]),
  room("utility", "utility", ["kitchen"]),
  room("wc", "bathroom", ["hallway"], "WC"),
  room("driveway", "driveway", ["hallway", "garage"]),
  room("garage", "garage", ["driveway"]),
  room("garden", "garden", ["kitchen", "annex"]),
  room("annex", "sleeping", ["garden"]),
];
const first = [
  room("landing", "passageway", ["hallway", "main_bedroom", "bedroom_2", "bedroom_3", "bathroom"]),
  room("main_bedroom", "sleeping", ["landing", "ensuite"]),
  room("ensuite", "bathroom", ["main_bedroom"]),
  room("bedroom_2", "sleeping", ["landing"]),
  room("bedroom_3", "sleeping", ["landing"]),
  room("bathroom", "bathroom", ["landing"]),
];
const HOUSE = [
  { floor_id: "first", level: 1, rooms: first },
  { floor_id: "ground", level: 0, rooms: ground },
];

const area = (r) => r.w * r.h;
const near = (a, b, tolerance = 0.01) => Math.abs(a - b) <= tolerance;
/** The house's indoor rooms on a floor and the rectangle around them. */
const house = (rooms, rects) => {
  const kindOf = kinds(rooms);
  const inside = rooms.filter((r) => kindOf.get(r.area_id) === "indoor").map((r) => rects[r.area_id]);
  const x0 = Math.min(...inside.map((r) => r.x));
  const y0 = Math.min(...inside.map((r) => r.y));
  const x1 = Math.max(...inside.map((r) => r.x + r.w));
  const y1 = Math.max(...inside.map((r) => r.y + r.h));
  return { inside, outline: { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } };
};

const layouts = layoutHome(HOUSE);

test("what each area is: outdoors, an outbuilding, or the house", () => {
  const kindOf = kinds(ground);
  assert.equal(kindOf.get("garden"), "outdoor");
  assert.equal(kindOf.get("driveway"), "outdoor");
  assert.equal(kindOf.get("garage"), "outbuilding");
  assert.equal(kindOf.get("annex"), "outbuilding");
  assert.equal(kindOf.get("kitchen"), "indoor");
  // A garage with a door into the house is part of it.
  assert.equal(kinds([room("garage", "garage", ["hall"]), room("hall", "passageway", ["garage"])]).get("garage"), "indoor");
});

test("rooms are the usual size for what they are for", () => {
  const areas = targetAreas([...ground, ...first]);
  assert.deepEqual([...mainBedrooms(first)], ["main_bedroom"]);
  assert.ok(areas.get("main_bedroom") > areas.get("bedroom_2"));
  assert.ok(areas.get("ensuite") < areas.get("bathroom"));
  assert.ok(areas.get("wc") < areas.get("ensuite"));
  assert.ok(areas.get("living_room") > areas.get("kitchen"));
});

test("every pair of neighbours shares a wall a door fits in", () => {
  for (const f of HOUSE) assert.deepEqual(apart(f.rooms, layouts.get(f.floor_id)), [], f.floor_id);
});

test("each floor's house is solid: no overlaps, no gaps, the same outline on every floor", () => {
  const outlines = HOUSE.map((f) => {
    const { inside, outline } = house(f.rooms, layouts.get(f.floor_id));
    for (let i = 0; i < inside.length; i += 1) {
      for (let j = i + 1; j < inside.length; j += 1) assert.ok(!overlaps(inside[i], inside[j]), `${f.floor_id}: rooms overlap`);
    }
    // Rooms that don't overlap and fill the outline's area leave no gap.
    assert.ok(near(inside.reduce((s, r) => s + area(r), 0), area(outline)), `${f.floor_id}: gaps in the house`);
    return outline;
  });
  for (const key of ["x", "y", "w", "h"]) assert.ok(near(outlines[0][key], outlines[1][key]), `outline ${key} differs`);
});

test("rooms are near their usual sizes, and the main bedroom is the biggest bedroom", () => {
  const all = { ...layouts.get("ground"), ...layouts.get("first") };
  const areas = targetAreas([...ground, ...first]);
  // The ground floor is the larger, so its rooms aren't scaled up: each is
  // within a third of its usual size either way (the plan gives a little
  // so that rooms fit together).
  for (const id of ["living_room", "kitchen", "dining_room", "utility", "wc", "hallway"]) {
    const ratio = area(all[id]) / areas.get(id);
    assert.ok(ratio > 0.6 && ratio < 1.5, `${id}: ${area(all[id]).toFixed(1)} m² for ${areas.get(id)}`);
  }
  for (const id of ["bedroom_2", "bedroom_3"]) assert.ok(area(all.main_bedroom) >= area(all[id]) - 0.5, `main bedroom smaller than ${id}`);
  assert.ok(area(all.living_room) > area(all.wc) * 4);
});

test("the hall is in the middle of the house, not down one side", () => {
  const rects = layouts.get("ground");
  const { outline } = house(ground, rects);
  const hall = rects.hallway;
  assert.ok(hall.x > outline.x + 0.5 && hall.x + hall.w < outline.x + outline.w - 0.5, `hall at x ${hall.x.toFixed(1)}`);
});

test("the garden is behind the house and the driveway in front, outbuildings beyond", () => {
  const rects = layouts.get("ground");
  const { outline } = house(ground, rects);
  assert.ok(near(rects.garden.y + rects.garden.h, outline.y), "garden along the back");
  assert.ok(near(rects.driveway.y, outline.y + outline.h), "driveway along the front");
  assert.ok(near(rects.kitchen.y, outline.y), "the kitchen opens on to the garden");
  assert.ok(near(rects.hallway.y + rects.hallway.h, outline.y + outline.h), "the front door is on the front");
  assert.ok(rects.annex.y + rects.annex.h <= rects.garden.y + 1e-6, "annex beyond the garden");
  assert.ok(rects.garage.y >= rects.driveway.y + rects.driveway.h - 1e-6, "garage beyond the driveway");
  // Outbuildings never touch the house.
  for (const r of house(ground, rects).inside) {
    assert.equal(sharedWall(r, rects.annex), null);
    assert.equal(sharedWall(r, rects.garage), null);
  }
});

test("the landing is above the hall", () => {
  const up = layouts.get("first").landing;
  const down = layouts.get("ground").hallway;
  const ox = Math.min(up.x + up.w, down.x + down.w) - Math.max(up.x, down.x);
  const oy = Math.min(up.y + up.h, down.y + down.h) - Math.max(up.y, down.y);
  assert.ok(ox > 0.5 && oy > 0.5, "the stairs land on the landing");
});

test("halls are corridors and rooms aren't slivers", () => {
  const all = { ...layouts.get("ground"), ...layouts.get("first") };
  // Both have the stairs: a flight and a way past, about two metres.
  for (const id of ["hallway", "landing"]) {
    const r = all[id];
    assert.ok(Math.min(r.w, r.h) <= 2.4, `${id} is ${r.w.toFixed(1)} x ${r.h.toFixed(1)} m`);
  }
  for (const id of ["living_room", "kitchen", "dining_room", "main_bedroom", "bedroom_2", "bedroom_3"]) {
    const r = all[id];
    assert.ok(Math.max(r.w, r.h) / Math.min(r.w, r.h) <= 2.5, `${id} is ${r.w.toFixed(1)} x ${r.h.toFixed(1)} m`);
    assert.ok(Math.min(r.w, r.h) >= 2.2, `${id} is ${r.w.toFixed(1)} x ${r.h.toFixed(1)} m`);
  }
});

test("the same home always gives the same plan", () => {
  assert.deepEqual(toSaved(layoutHome(HOUSE)), toSaved(layouts));
});

test("a saved plan is drawn as saved, in centimetres", () => {
  const saved = toSaved(layouts);
  assert.ok(Object.values(saved).every((r) => r.length === 4 && r.every(Number.isInteger) && r[2] > 0 && r[3] > 0));
  assert.ok(Object.values(saved).every((r) => r[0] >= 0 && r[1] >= 0));
  // A measured room (say the kitchen is really 4.6 m by 3.4 m) is drawn so.
  saved.kitchen = [saved.kitchen[0], saved.kitchen[1], 460, 340];
  const again = layoutHome(HOUSE, saved);
  assert.deepEqual(again.get("ground").kitchen, { x: saved.kitchen[0] / 100, y: saved.kitchen[1] / 100, w: 4.6, h: 3.4 });
  assert.deepEqual(toSaved(again), saved);
});

test("a room added since the plan was saved goes below it", () => {
  const saved = toSaved(layouts);
  const extra = [{ ...HOUSE[1], rooms: [...ground, room("study", "working", ["hallway"])] }, HOUSE[0]];
  const rects = layoutHome(extra, saved).get("ground");
  const lowest = Math.max(...ground.map((r) => rects[r.area_id].y + rects[r.area_id].h));
  assert.ok(rects.study.y >= lowest);
});

test("rooms with no neighbours, or a home of one room, still get a plan", () => {
  const loose = layoutHome([{ floor_id: "x", level: 0, rooms: [room("a", "social", []), room("b", "sleeping", [])] }]).get("x");
  assert.ok(loose.a && loose.b && !overlaps(loose.a, loose.b));
  const one = layoutHome([{ floor_id: "x", level: 0, rooms: [room("a", "social", [])] }]).get("x");
  assert.ok(one.a.w > 0 && one.a.h > 0);
});

test("a swap that parts neighbours is refused, one that doesn't is made", () => {
  const rects = layouts.get("first");
  // The en suite only opens into the main bedroom; swapping it away parts them.
  const far = ["bedroom_2", "bedroom_3"].find((id) => !sharedWall(rects[id], rects.main_bedroom, 0.8));
  if (far) assert.ok(swapRooms(first, rects, "ensuite", far).refused?.length);
  // Two bedrooms both off the landing can always change places.
  const swapped = swapRooms(first, rects, "bedroom_2", "bedroom_3");
  assert.deepEqual(swapped.rects.bedroom_2, rects.bedroom_3);
  assert.deepEqual(swapped.rects.bedroom_3, rects.bedroom_2);
});
