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
  planPurpose,
  sharedWall,
  swapRooms,
  targetAreas,
  toSaved,
} from "../../custom_components/area_occupancy/frontend/panel/floor-layout.js";
import { DETACHED, HOMES, NO_PURPOSES, OPEN_PLAN, TERRACE } from "./homes.mjs";

const room = (area_id, purpose, neighbours, area_name = area_id) => ({ area_id, area_name, purpose, neighbours });

// The detached house (homes.mjs) is checked closely; every home is checked
// for the rules that hold in all of them.
const HOUSE = DETACHED;
const first = DETACHED[0].rooms;
const ground = DETACHED[1].rooms;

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

test("a detached house's hall isn't a passage down one side, and its doors aren't in corners", () => {
  const rects = layouts.get("ground");
  const { outline } = house(ground, rects);
  const hall = rects.hallway;
  const alongSide = near(hall.x, outline.x) || near(hall.x + hall.w, outline.x + outline.w);
  assert.ok(!(alongSide && hall.h > outline.h * 0.7), `hall ${hall.w.toFixed(1)} x ${hall.h.toFixed(1)} m down a side`);
  // Every door off the hall has wall either side of it.
  for (const n of ground.find((r) => r.area_id === "hallway").neighbours) {
    if (!rects[n] || kinds(ground).get(n) !== "indoor") continue;
    const wall = sharedWall(hall, rects[n]);
    assert.ok(wall.to - wall.from >= 1.2, `the door to ${n} is in ${(wall.to - wall.from).toFixed(1)} m of wall`);
  }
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

// The harness's family house (#824): every room upstairs opens off the hall
// downstairs, with no landing of its own, and the loft is one room.
const STAIRS_ONLY = [
  {
    floor_id: "ground",
    level: 0,
    rooms: [
      room("living", "social", ["hall", "kitchen"]),
      room("kitchen", "food_prep", ["living", "hall"]),
      room("hall", "passageway", ["living", "kitchen", "study", "bath", "bed1", "bed2", "loft"]),
      room("study", "working", ["hall"]),
    ],
  },
  {
    floor_id: "first",
    level: 1,
    rooms: [room("bath", "bathroom", ["hall"]), room("bed1", "sleeping", ["hall"]), room("bed2", "sleeping", ["hall"])],
  },
  { floor_id: "loft", level: 2, rooms: [room("loft", "relaxing", ["hall"])] },
];

test("a floor reached only by the stairs is still one house, not loose rooms", () => {
  const layout = layoutHome(STAIRS_ONLY);
  const up = house(STAIRS_ONLY[1].rooms, layout.get("first"));
  const down = house(STAIRS_ONLY[0].rooms, layout.get("ground"));
  // Solid, with no gaps, and the same outline as the floor below.
  assert.ok(near(up.inside.reduce((s, r) => s + area(r), 0), area(up.outline)), "gaps upstairs");
  for (const k of ["x", "y", "w", "h"]) assert.ok(near(up.outline[k], down.outline[k]), `outline ${k} differs`);
});

test("a lone room up the stairs keeps its own size, over the stairs", () => {
  const layout = layoutHome(STAIRS_ONLY);
  const loft = layout.get("loft").loft;
  const hall = layout.get("ground").hall;
  const usual = targetAreas(STAIRS_ONLY.flatMap((f) => f.rooms)).get("loft");
  assert.ok(area(loft) < usual * 1.5, `loft ${area(loft).toFixed(1)} m² for ${usual}`);
  const { outline } = house(STAIRS_ONLY[0].rooms, layout.get("ground"));
  assert.ok(loft.x >= outline.x - 1e-6 && loft.x + loft.w <= outline.x + outline.w + 1e-6, "inside the house");
  const ox = Math.min(loft.x + loft.w, hall.x + hall.w) - Math.max(loft.x, hall.x);
  assert.ok(ox > 0, "over the hall");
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

// --- Every home ---------------------------------------------------------------

/** Each home laid out once, for the tests below. */
const homeLayouts = Object.fromEntries(Object.entries(HOMES).map(([name, floors]) => [name, layoutHome(floors)]));

for (const [name, floors] of Object.entries(HOMES)) {
  test(`${name}: neighbours have doors, floors are solid and share one outline, outside doors face out`, () => {
    const layout = homeLayouts[name];
    let outline = null;
    for (const f of floors) {
      const rects = layout.get(f.floor_id);
      assert.deepEqual(apart(f.rooms, rects), [], `${f.floor_id}: neighbours without a door`);
      const here = house(f.rooms, rects);
      // Every rectangle, outside too: two garages can overlap off their gardens.
      const every = Object.entries(rects);
      for (let i = 0; i < every.length; i += 1) {
        for (let j = i + 1; j < every.length; j += 1) {
          assert.ok(!overlaps(every[i][1], every[j][1]), `${f.floor_id}: ${every[i][0]} and ${every[j][0]} overlap`);
        }
      }
      assert.ok(near(here.inside.reduce((s, r) => s + area(r), 0), area(here.outline)), `${f.floor_id}: gaps in the house`);
      if (outline) for (const k of ["x", "y", "w", "h"]) assert.ok(near(outline[k], here.outline[k]), `${f.floor_id}: outline ${k} differs`);
      outline = here.outline;
      // A room with a garden door is on the back; one with a front door
      // (the driveway, the street) on the front.
      const purposeOf = new Map(f.rooms.map((r) => [r.area_id, planPurpose(r)]));
      for (const r of f.rooms) {
        if (kinds(f.rooms).get(r.area_id) !== "indoor") continue;
        const rect = rects[r.area_id];
        if (r.neighbours.some((n) => purposeOf.get(n) === "garden")) assert.ok(near(rect.y, here.outline.y), `${r.area_id} reaches the garden`);
        if (r.neighbours.some((n) => purposeOf.get(n) === "driveway"))
          assert.ok(near(rect.y + rect.h, here.outline.y + here.outline.h), `${r.area_id} reaches the front`);
      }
    }
  });

  test(`${name}: rooms are believable sizes and shapes`, () => {
    for (const f of floors) {
      const rects = homeLayouts[name].get(f.floor_id);
      for (const r of f.rooms) {
        if (kinds(f.rooms).get(r.area_id) !== "indoor") continue;
        const rect = rects[r.area_id];
        const [short, long] = [Math.min(rect.w, rect.h), Math.max(rect.w, rect.h)];
        assert.ok(short >= 0.8, `${r.area_id} is ${rect.w.toFixed(1)} x ${rect.h.toFixed(1)} m`);
        const limit = planPurpose(r) === "garage" ? 3.2 : 2.8;
        if (planPurpose(r) !== "passageway" && area(rect) >= 8) assert.ok(long / short <= limit, `${r.area_id} is ${rect.w.toFixed(1)} x ${rect.h.toFixed(1)} m`);
        if (planPurpose(r) === "bathroom" || planPurpose(r) === "utility") assert.ok(area(rect) <= 7.5, `${r.area_id} is ${area(rect).toFixed(1)} m²`);
      }
    }
  });
}

test("a terrace is narrow and deep, its hall down one side", () => {
  const rects = homeLayouts.TERRACE.get("downstairs");
  const { outline } = house(TERRACE[1].rooms, rects);
  assert.ok(outline.w < outline.h, `${outline.w.toFixed(1)} wide, ${outline.h.toFixed(1)} deep`);
  const hall = rects.hall;
  assert.ok(near(hall.x, outline.x) || near(hall.x + hall.w, outline.x + outline.w), "the hall is along a side");
  // Named front and back, they are.
  const up = homeLayouts.TERRACE.get("upstairs");
  assert.ok(up.front_bedroom.y > up.back_bedroom.y);
});

test("a detached house is wider than deep", () => {
  const { outline } = house(ground, homeLayouts.DETACHED.get("ground"));
  assert.ok(outline.w > outline.h);
});

test("a floor smaller than the one above gives its spare room to the main rooms", () => {
  const rects = homeLayouts.OPEN_PLAN.get("ground");
  const areas = targetAreas(OPEN_PLAN.flatMap((f) => f.rooms));
  assert.ok(area(rects.utility) < areas.get("utility") * 1.3, `utility ${area(rects.utility).toFixed(1)} m²`);
  assert.ok(area(rects.kitchen_living) > areas.get("kitchen_living") * 1.3, "the open-plan room grows");
});

test("an area left on the default purpose is laid out by its name", () => {
  assert.equal(planPurpose(room("x", "social", [], "WC")), "bathroom");
  assert.equal(planPurpose(room("x", "social", [], "Back garden")), "garden");
  assert.equal(planPurpose(room("x", "social", [], "Landing")), "passageway");
  assert.equal(planPurpose(room("en_suite", "social", [])), "bathroom");
  // Its own purpose, when set, wins; a living space stays social.
  assert.equal(planPurpose(room("x", "working", [], "Garden office")), "working");
  assert.equal(planPurpose(room("x", "social", [], "Kitchen / living")), "social");
  assert.equal(planPurpose(room("x", "social", [], "Snug")), "social");
  // So a new install's plan reads as the house it is.
  const named = homeLayouts.NO_PURPOSES;
  assert.deepEqual([...kinds(NO_PURPOSES[1].rooms)], [...kinds(ground)]);
  assert.ok(area(named.get("first").ensuite) < 6);
});

test("garages off two narrow garden strips don't overlap", () => {
  const rooms = [
    { area_id: "room", area_name: "Room", purpose: "social", neighbours: ["g1", "g2"] },
    { area_id: "g1", area_name: "Garden 1", purpose: "garden", neighbours: ["room", "c1"] },
    { area_id: "g2", area_name: "Garden 2", purpose: "garden", neighbours: ["room", "c2"] },
    { area_id: "c1", area_name: "Garage 1", purpose: "garage", neighbours: ["g1"] },
    { area_id: "c2", area_name: "Garage 2", purpose: "garage", neighbours: ["g2"] },
  ];
  const rects = layoutHome([{ floor_id: "f", level: 0, rooms }]).get("f");
  assert.ok(!overlaps(rects.c1, rects.c2));
});

test("forty loose rooms stay within what a plan can save", () => {
  const rooms = Array.from({ length: 40 }, (_, i) => ({ area_id: `r${i}`, area_name: `Room ${i}`, purpose: "social", neighbours: [] }));
  const rects = Object.values(layoutHome([{ floor_id: "f", level: 0, rooms }]).get("f"));
  const xs = rects.flatMap((r) => [r.x, r.x + r.w]);
  const ys = rects.flatMap((r) => [r.y, r.y + r.h]);
  assert.ok(Math.max(...xs) - Math.min(...xs) < 200 && Math.max(...ys) - Math.min(...ys) < 200);
});

test("an area id that is an Object property isn't taken as saved", () => {
  const rooms = [{ area_id: "constructor", area_name: "Constructor", purpose: "social", neighbours: [] }];
  const rects = layoutHome([{ floor_id: "f", level: 0, rooms }], {}).get("f");
  assert.ok(rects.constructor.w > 0);
});

test("the same home is searched once, and each answer is the caller's own", () => {
  let searches = 0;
  const floors = HOUSE.map((f) => ({ ...f, rooms: f.rooms.map((r) => ({ ...r, area_name: `${r.area_name} again` })) }));
  // The search starts by mapping the floors; telling two homes apart doesn't.
  floors.map = (fn) => (searches++, Array.prototype.map.call(floors, fn));
  const first = layoutHome(floors);
  const second = layoutHome(floors);
  assert.equal(searches, 1);
  assert.deepEqual(second, first);
  const [floor, rects] = [...second][0];
  Object.values(rects)[0].x += 1;
  second.set(floor, {});
  assert.deepEqual(layoutHome(floors), first);
});
