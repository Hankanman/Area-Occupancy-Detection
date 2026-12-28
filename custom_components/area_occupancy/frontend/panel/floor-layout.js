// The floor plan's layout: where each room goes, in metres.
//
// AOD knows which areas are next to each other and what each is for, not
// their shapes or sizes, so this sketches a plausible home from that: every
// room gets the size a room of its kind usually has, and each floor's house
// is one rectangle (the same for every floor, as floors stack) divided up
// into the rooms. Nothing here touches the page, so it can be tested alone.
//
// How a floor is divided: a slicing floorplan. The outline is cut in two,
// side by side or front and back, and each part again, until every part is
// one room; each cut shares the space by the sizes of the rooms on either
// side, so every room gets exactly its size and the house is always solid.
// Which cuts, and in which order, is searched for (simulated annealing over
// the cuts written as a Polish expression, after Wong and Liu, 1986), scored
// on what makes it read as a home: neighbours share a wall long enough for
// a door, the room with the front door is on the front, the stairs are above
// the stairs, halls are corridors and rooms aren't slivers. The search is
// seeded from the rooms, so the same home always gives the same plan.
//
// Everything is in metres, and a saved plan in centimetres, so a plan
// measured from the real home later is the same thing with true numbers.

// Purposes (data/purpose.py) that are open ground, not a room.
export const OUTDOOR_PURPOSES = new Set(["garden", "driveway"]);
// Rooms usually at the back of a house, by the garden.
const BACK_PURPOSES = new Set(["food_prep", "eating", "utility"]);

// Usual sizes, in square metres, by purpose: a typical UK home's rooms.
const AREA_BY_PURPOSE = {
  social: 18,
  food_prep: 12,
  eating: 11,
  relaxing: 14,
  working: 9,
  sleeping: 10,
  bathroom: 5,
  utility: 4,
  garage: 18,
};
const MAIN_BEDROOM_M2 = 14;
const EN_SUITE_M2 = 3.5;
const WC_M2 = 1.8;
const DEFAULT_M2 = 10;

// Open ground drawn around the house, front to back in metres. Not to scale
// (gardens vary far more than rooms), so only deep enough to read as a strip:
// the house is the point of the plan.
const GARDEN_DEPTH = 3;
const DRIVEWAY_DEPTH = 2.5;
// Space between separate buildings, and under the plan for loose rooms.
const APART = 1;

// The shortest wall a door fits in, in metres.
export const DOOR_WIDTH = 0.8;
// The wall a door looks right in, with a little either side of it.
const COMFORTABLE_DOOR_WALL = 1.4;
const EPS = 1e-6;

// What a room's name says it is, for an area left on the default purpose
// ("social", which a new area gets): most homes name their rooms plainly.
// Only the plan reads this; the area's own purpose is never changed. A
// name that also says it's a living space ("Kitchen / living") stays social.
const DEFAULT_PURPOSE = "social";
const SOCIAL_NAME = /\b(living|lounge|sitting|family|snug|reception|tv|play)/;
const NAMED_PURPOSES = [
  [/\b(garden|yard|patio|lawn|terrace|back ?yard)/, "garden"],
  [/\b(drive|street|parking|front ?path)/, "driveway"],
  [/\b(garage|car ?port)/, "garage"],
  [/\b(hall|landing|corridor|stair|entrance|porch|foyer|passage)/, "passageway"],
  [/\b(en.?suite|bath|shower|wc|toilet|loo|cloak)/, "bathroom"],
  [/\b(utility|laundry|boot ?room|pantry|larder|plant ?room)/, "utility"],
  [/\b(kitchen|galley)/, "food_prep"],
  [/\b(dining|breakfast)/, "eating"],
  [/\b(bed|nursery|guest ?room|master)/, "sleeping"],
  [/\b(office|study|den|workshop)/, "working"],
];

/** The purpose the plan lays a room out by: its own, or its name's when left on the default. */
export function planPurpose(room) {
  const purpose = room.purpose || DEFAULT_PURPOSE;
  if (purpose !== DEFAULT_PURPOSE) return purpose;
  const name = String(room.area_name || room.area_id || "")
    .toLowerCase()
    .replace(/_/g, " ");
  if (SOCIAL_NAME.test(name)) return purpose;
  return NAMED_PURPOSES.find(([pattern]) => pattern.test(name))?.[1] ?? purpose;
}

/** The group for areas on no floor. */
export const NO_FLOOR = "__no_floor__";

/** The areas by floor, as the sketch lays them out. */
export function floorsOf(plan) {
  const groups = new Map();
  for (const f of plan.floors) groups.set(f.floor_id, { ...f, rooms: [] });
  for (const r of plan.areas) {
    const id = r.floor_id && groups.has(r.floor_id) ? r.floor_id : NO_FLOOR;
    if (!groups.has(id)) groups.set(id, { floor_id: NO_FLOOR, name: plan.floors.length ? "No floor" : "", icon: null, level: null, rooms: [] });
    groups.get(id).rooms.push(r);
  }
  return [...groups.values()].filter((g) => g.rooms.length);
}

/** The rooms with the purposes the plan lays them out by. */
const resolved = (rooms) => rooms.map((r) => ({ ...r, purpose: planPurpose(r) }));

/** The floor's neighbours, both ways, within the rooms given. */
function neighbourMap(rooms) {
  const ids = new Set(rooms.map((r) => r.area_id));
  const nbrs = new Map(rooms.map((r) => [r.area_id, new Set()]));
  for (const r of rooms) {
    for (const n of r.neighbours) {
      if (!ids.has(n) || n === r.area_id) continue;
      nbrs.get(r.area_id).add(n);
      nbrs.get(n).add(r.area_id);
    }
  }
  return nbrs;
}

/**
 * What each room is on the plan: "outdoor" (a garden or driveway, by its
 * purpose), "outbuilding" (a room whose only neighbours are outdoors: a
 * garage off the driveway, an annex at the bottom of the garden), or
 * "indoor" (the house). A garage with a door into the house is indoor.
 */
export function kinds(given) {
  const rooms = resolved(given);
  const nbrs = neighbourMap(rooms);
  const outdoor = new Set(rooms.filter((r) => OUTDOOR_PURPOSES.has(r.purpose)).map((r) => r.area_id));
  const out = new Map();
  for (const r of rooms) {
    const near = [...nbrs.get(r.area_id)];
    if (outdoor.has(r.area_id)) out.set(r.area_id, "outdoor");
    else if (near.length && near.every((n) => outdoor.has(n))) out.set(r.area_id, "outbuilding");
    else out.set(r.area_id, "indoor");
  }
  return out;
}

/** The bedrooms with an en suite: a sleeping room beside a bathroom whose only door is into it. */
export function mainBedrooms(given) {
  const rooms = resolved(given);
  const nbrs = neighbourMap(rooms);
  const purposeOf = new Map(rooms.map((r) => [r.area_id, r.purpose]));
  const out = new Set();
  for (const r of rooms) {
    if (r.purpose !== "bathroom") continue;
    const only = [...nbrs.get(r.area_id)];
    if (only.length === 1 && purposeOf.get(only[0]) === "sleeping") out.add(only[0]);
  }
  return out;
}

/**
 * Each room's usual size in square metres. Its purpose decides, with a
 * few refinements from the plan itself: the bedroom with an en suite is
 * the main one (and larger), an en suite and a WC (a bathroom named so, or
 * off a hall alone) are small, and a hall grows with the doors off it.
 */
export function targetAreas(given) {
  const rooms = resolved(given);
  const nbrs = neighbourMap(rooms);
  const purposeOf = new Map(rooms.map((r) => [r.area_id, r.purpose]));
  const main = mainBedrooms(rooms);
  const out = new Map();
  for (const r of rooms) {
    const near = [...nbrs.get(r.area_id)];
    let area = AREA_BY_PURPOSE[r.purpose] ?? DEFAULT_M2;
    if (main.has(r.area_id)) area = MAIN_BEDROOM_M2;
    if (r.purpose === "bathroom") {
      const name = String(r.area_name || "").toLowerCase();
      if (near.length === 1 && main.has(near[0])) area = EN_SUITE_M2;
      else if (/\b(wc|toilet|cloak)/.test(name)) area = WC_M2;
      else if (/en.?suite/.test(name)) area = EN_SUITE_M2;
    }
    if (r.purpose === "passageway") {
      // A metre-wide corridor, a little longer for every door off it.
      const doors = near.filter((n) => purposeOf.get(n) && !OUTDOOR_PURPOSES.has(purposeOf.get(n))).length;
      area = 2.5 + 0.9 * Math.max(doors, 2);
    }
    out.set(r.area_id, area);
  }
  return out;
}

/**
 * The wall two rooms share, or null: rooms are rectangles in metres
 * ({x, y, w, h}). Returns {vertical, at, from, to}: a vertical wall at x
 * `at` from y `from` to `to`, or a horizontal one at y `at`. Only walls at
 * least `min` long count.
 */
export function sharedWall(a, b, min = EPS) {
  // Within half a centimetre: saved plans are in whole centimetres.
  const near = (p, q) => Math.abs(p - q) < 0.005;
  if (near(a.x + a.w, b.x) || near(b.x + b.w, a.x)) {
    const from = Math.max(a.y, b.y);
    const to = Math.min(a.y + a.h, b.y + b.h);
    if (to - from >= min) return { vertical: true, at: near(a.x + a.w, b.x) ? b.x : a.x, from, to };
  }
  if (near(a.y + a.h, b.y) || near(b.y + b.h, a.y)) {
    const from = Math.max(a.x, b.x);
    const to = Math.min(a.x + a.w, b.x + b.w);
    if (to - from >= min) return { vertical: false, at: near(a.y + a.h, b.y) ? b.y : a.y, from, to };
  }
  return null;
}

/** The neighbour pairs (each once) without a wall long enough for a door. */
export function apart(rooms, rects) {
  const out = [];
  for (const r of rooms) {
    for (const n of r.neighbours) {
      if (!rects[n] || !rects[r.area_id] || n <= r.area_id) continue;
      if (!sharedWall(rects[r.area_id], rects[n], DOOR_WIDTH - EPS)) out.push([r.area_id, n]);
    }
  }
  return out;
}

/** Whether two rectangles overlap (more than touch). */
export const overlaps = (a, b) =>
  a.x < b.x + b.w - EPS && b.x < a.x + a.w - EPS && a.y < b.y + b.h - EPS && b.y < a.y + a.h - EPS;

// --- The search -------------------------------------------------------------

/** A small seeded generator (mulberry32): the same rooms, the same plan. */
function random(seedText) {
  let h = 2166136261;
  for (const ch of seedText) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  let a = h >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// In the expression a room is its area_id and a cut is {cut, shift}: "V"
// puts its two parts side by side, "H" front and back. Each cut shares the
// space by the sizes of the rooms either side, moved by `shift` (in log
// odds, up to MAX_SHIFT either way): real rooms aren't their usual size to
// the inch, and a little give lets a WC tuck in beside a hall rather than
// become a sliver.
const isCut = (t) => typeof t === "object";
const MAX_SHIFT = 0.6;
const cutOf = (cut, shift = 0) => ({ cut, shift });

/** Whether a Polish expression is well formed (every cut has two parts before it). */
function valid(expr) {
  let operands = 0;
  for (const t of expr) {
    if (isCut(t)) {
      if (operands < 2) return false;
      operands -= 1;
    } else {
      operands += 1;
    }
  }
  return operands === 1;
}

/** The rooms' rectangles from a Polish expression, cutting the outline by area. */
function slice(expr, areas, W, H) {
  const stack = [];
  for (const t of expr) {
    if (isCut(t)) {
      const b = stack.pop();
      const a = stack.pop();
      stack.push({ cut: t.cut, shift: t.shift, a, b, area: a.area + b.area });
    } else {
      stack.push({ id: t, area: areas.get(t) });
    }
  }
  const rects = {};
  const place = (n, x, y, w, h) => {
    if (n.id) {
      rects[n.id] = { x, y, w, h };
      return;
    }
    const share = n.a.area / n.area;
    const f = 1 / (1 + ((1 - share) / share) * Math.exp(-n.shift));
    if (n.cut === "V") {
      place(n.a, x, y, w * f, h);
      place(n.b, x + w * f, y, w * (1 - f), h);
    } else {
      place(n.a, x, y, w, h * f);
      place(n.b, x, y + h * f, w, h * (1 - f));
    }
  };
  place(stack[0], 0, 0, W, H);
  return rects;
}

/** A nearby expression: one of Wong and Liu's moves, or a swap of any two rooms. */
function nudge(expr, rng) {
  for (let tries = 0; tries < 20; tries += 1) {
    const e = expr.slice();
    const operands = e.map((t, i) => (isCut(t) ? -1 : i)).filter((i) => i >= 0);
    const cuts = e.map((t, i) => (isCut(t) ? i : -1)).filter((i) => i >= 0);
    const move = Math.floor(rng() * 6);
    if (move >= 4) {
      // A dividing line moves a little.
      if (!cuts.length) continue;
      const i = cuts[Math.floor(rng() * cuts.length)];
      const shift = Math.max(-MAX_SHIFT, Math.min(MAX_SHIFT, e[i].shift + (rng() - 0.5) * 0.4));
      e[i] = cutOf(e[i].cut, shift);
      return e;
    }
    if (move === 0 && operands.length > 1) {
      // Two rooms next to each other in the expression change places.
      const k = Math.floor(rng() * (operands.length - 1));
      [e[operands[k]], e[operands[k + 1]]] = [e[operands[k + 1]], e[operands[k]]];
    } else if (move === 1 && operands.length > 1) {
      // Any two rooms change places.
      const i = operands[Math.floor(rng() * operands.length)];
      const j = operands[Math.floor(rng() * operands.length)];
      if (i === j) continue;
      [e[i], e[j]] = [e[j], e[i]];
    } else if (move === 2) {
      // A run of cuts turns: side by side becomes front and back.
      if (!cuts.length) continue;
      let i = cuts[Math.floor(rng() * cuts.length)];
      while (i < e.length && isCut(e[i])) {
        e[i] = cutOf(e[i].cut === "V" ? "H" : "V", e[i].shift);
        i += 1;
      }
    } else {
      // A room and a cut next to each other change places.
      const i = Math.floor(rng() * (e.length - 1));
      if (isCut(e[i]) === isCut(e[i + 1])) continue;
      [e[i], e[i + 1]] = [e[i + 1], e[i]];
      if (!valid(e)) continue;
    }
    return e;
  }
  return expr;
}

/**
 * What makes a floor's division read badly, as a number (smaller is
 * better): neighbours without a door, the front or back door on the wrong
 * side, stairs not over stairs, halls that aren't corridors, rooms too
 * narrow or too long.
 */
function costOf(rects, ctx) {
  let cost = 0;
  for (const [a, b] of ctx.pairs) {
    const wall = sharedWall(rects[a], rects[b]);
    const length = wall ? wall.to - wall.from : 0;
    if (length < DOOR_WIDTH - EPS) cost += 1000 + 200 * (DOOR_WIDTH - length);
    // A door squeezed into a corner doesn't read as one: a little wall
    // either side of it does.
    else if (length < COMFORTABLE_DOOR_WALL) cost += 250 * (COMFORTABLE_DOOR_WALL - length);
  }
  // A hall that many rooms open off is the middle of the house, rooms either
  // side, not a passage down one edge.
  for (const id of ctx.hubs) {
    const r = rects[id];
    const across = r.w < r.h ? Math.abs(r.x + r.w / 2 - ctx.W / 2) / ctx.W : Math.abs(r.y + r.h / 2 - ctx.H / 2) / ctx.H;
    cost += 1200 * across;
  }
  // The main bedroom is the biggest bedroom.
  for (const [main, other] of ctx.larger) {
    const short = rects[other].w * rects[other].h - rects[main].w * rects[main].h;
    if (short > 0) cost += 60 * short;
  }
  // Kitchens, dining rooms and utilities are at the back, by the garden;
  // the hall's rooms (a WC, a study) at the front.
  for (const [id, side] of ctx.zones) {
    const r = rects[id];
    const depth = (r.y + r.h / 2) / ctx.H; // 0 at the back, 1 at the front
    cost += 600 * Math.max(0, side === "back" ? depth - 0.5 : 0.5 - depth);
  }
  // A door outside is a door like any other: the room must reach that side.
  for (const id of ctx.back) if (rects[id].y > EPS) cost += 1000;
  for (const id of ctx.front) if (Math.abs(rects[id].y + rects[id].h - ctx.H) > EPS) cost += 1000;
  for (const [id, below] of ctx.stairs) {
    const r = rects[id];
    const ox = Math.min(r.x + r.w, below.x + below.w) - Math.max(r.x, below.x);
    const oy = Math.min(r.y + r.h, below.y + below.h) - Math.max(r.y, below.y);
    const shared = Math.max(0, ox) * Math.max(0, oy);
    const fraction = shared / Math.min(r.w * r.h, below.w * below.h);
    cost += 300 * (1 - Math.min(1, fraction * 2));
  }
  for (const [id, r] of Object.entries(rects)) {
    const short = Math.min(r.w, r.h);
    const long = Math.max(r.w, r.h);
    const shape = ctx.shape.get(id);
    // Off its usual size: a little is fine, a room half or twice it isn't.
    // Small rooms (a WC, an en suite) mind more: double a WC and it reads
    // as a bathroom.
    const off = Math.abs(Math.log((r.w * r.h) / ctx.target.get(id)));
    const care = ctx.target.get(id) <= 4 ? 2 : 1;
    cost += care * (60 * off + 200 * off * off);
    if (short < shape.minSide) cost += 300 * (shape.minSide - short);
    if (shape.corridor) {
      // Halls: long and narrow, about a metre and a bit across.
      if (long / short < 2) cost += 40 * (2 - long / short);
      if (short > shape.maxWidth) cost += 200 * (short - shape.maxWidth);
      // A hall runs from the door to the rooms off it, not the length of
      // the house.
      if (long > 5.5) cost += 120 * (long - 5.5);
    } else {
      // Rooms: near square reads as a room, a stripe doesn't.
      const over = long / short - shape.maxRatio;
      if (over > 0) cost += 150 * over + 150 * over * over;
      cost += 10 * (long / short - 1);
    }
  }
  return cost;
}

/** Search for the best division of one floor's house; returns {rects, cost}. */
function divide(rooms, areas, W, H, ctx, seed) {
  const ids = rooms.map((r) => r.area_id).sort();
  if (ids.length === 1) {
    const rects = { [ids[0]]: { x: 0, y: 0, w: W, h: H } };
    return { rects, cost: costOf(rects, ctx) };
  }
  const rng = random(seed);
  let best = null;
  let restartBest = null;
  const finalists = [];
  // About a third of a second for a sixteen-room home, once per page load
  // (layoutHome keeps the answer until the rooms change).
  // Many short searches find a good division more surely than a few long
  // ones: a search that settles on a poor arrangement early rarely leaves it.
  const RESTARTS = 16;
  const STEPS = 2500;
  for (let restart = 0; restart < RESTARTS; restart += 1) {
    // A start: the rooms in a shuffled order, cut alternately.
    const order = ids.slice();
    for (let i = order.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    let expr = [order[0]];
    for (let i = 1; i < order.length; i += 1) expr.push(order[i], cutOf(i % 2 ? "V" : "H"));
    let cost = costOf(slice(expr, areas, W, H), ctx);
    let temperature = 400;
    for (let step = 0; step < STEPS; step += 1) {
      const next = nudge(expr, rng);
      const nextCost = costOf(slice(next, areas, W, H), ctx);
      if (nextCost <= cost || rng() < Math.exp((cost - nextCost) / temperature)) {
        expr = next;
        cost = nextCost;
        if (!best || cost < best.cost) best = { expr, cost };
        if (!restartBest || cost < restartBest.cost) restartBest = { expr, cost };
      }
      temperature *= 0.997;
    }
    if (!best) best = { expr, cost };
    // Each restart's best, its dividing lines settled, competes.
    finalists.push(polish(restartBest ?? { expr, cost }, areas, W, H, ctx));
    restartBest = null;
  }
  best = finalists.reduce((a, b) => (b.cost < a.cost ? b : a), best);
  return { rects: slice(best.expr, areas, W, H), cost: best.cost };
}

/**
 * Settle a division's dividing lines: move each in turn, keeping what
 * scores better, until none helps. The search moves one line a little at a
 * time; this finds where they all sit best together.
 */
function polish(found, areas, W, H, ctx) {
  let { expr, cost } = found;
  for (const step of [0.3, 0.15, 0.06, 0.02]) {
    let improved = true;
    for (let round = 0; improved && round < 8; round += 1) {
      improved = false;
      for (let i = 0; i < expr.length; i += 1) {
        if (!isCut(expr[i])) continue;
        for (const delta of [step, -step]) {
          const shift = Math.max(-MAX_SHIFT, Math.min(MAX_SHIFT, expr[i].shift + delta));
          if (shift === expr[i].shift) continue;
          const next = expr.slice();
          next[i] = cutOf(expr[i].cut, shift);
          const nextCost = costOf(slice(next, areas, W, H), ctx);
          if (nextCost < cost - 1e-9) {
            expr = next;
            cost = nextCost;
            improved = true;
          }
        }
      }
    }
  }
  return { expr, cost };
}

/** How narrow or long each room may be before it reads wrong. */
function shapes(rooms, areas, stairs = new Set()) {
  return new Map(
    rooms.map((r) => {
      const area = areas.get(r.area_id);
      // A hall is about a metre and a half across; one with the stairs in
      // it (a 0.9 m flight and a way past) about two.
      if (r.purpose === "passageway")
        return [r.area_id, { corridor: true, minSide: 0.9, maxRatio: Infinity, maxWidth: stairs.has(r.area_id) ? 2.2 : 1.6 }];
      if (area <= 4) return [r.area_id, { corridor: false, minSide: 0.9, maxRatio: 2.6 }];
      // A garage is as long as a car and a bit: about 2.6 by 5.5 m.
      if (r.purpose === "garage") return [r.area_id, { corridor: false, minSide: 2.4, maxRatio: 3 }];
      return [r.area_id, { corridor: false, minSide: Math.min(2.4, Math.sqrt(area) * 0.75), maxRatio: 1.9 }];
    })
  );
}

// --- Around the house ---------------------------------------------------------

/**
 * Open ground and outbuildings around a floor's house (0..W across, 0..H
 * front to back): gardens along the back, driveways along the front, each
 * as wide as the house (shared when a side has more than one), and each
 * outbuilding beyond the ground it opens on to, centred on it.
 */
function grounds(rooms, kindOf, house, W, H, areas) {
  const nbrs = neighbourMap(rooms);
  const rects = {};
  const along = (id) => {
    const xs = [...nbrs.get(id)].filter((n) => house[n]).map((n) => house[n].x + house[n].w / 2);
    return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : Infinity;
  };
  const sides = { back: [], front: [] };
  for (const r of rooms) {
    if (kindOf.get(r.area_id) === "outdoor") (r.purpose === "garden" ? sides.back : sides.front).push(r.area_id);
  }
  const purposeOf = new Map(rooms.map((r) => [r.area_id, r.purpose]));
  // An outbuilding's footprint: a garage is long (cars are), others square.
  const footprint = (id) => {
    if (purposeOf.get(id) === "garage") return { w: 3.2, h: 5.6 };
    const side = Math.max(2.5, Math.sqrt(areas.get(id) ?? DEFAULT_M2));
    return { w: side, h: side };
  };
  for (const [side, list] of Object.entries(sides)) {
    list.sort((a, b) => along(a) - along(b) || (a < b ? -1 : 1));
    const depth = side === "back" ? GARDEN_DEPTH : DRIVEWAY_DEPTH;
    const y = side === "back" ? -depth : H;
    // Outbuildings share the whole side: one never starts before the last
    // ends, so two off narrow strips sit side by side, not on top.
    let free = -Infinity;
    list.forEach((id, i) => {
      const x = (W * i) / list.length;
      const g = { x, y, w: W / list.length, h: depth };
      rects[id] = g;
      const sheds = [...nbrs.get(id)].filter((n) => kindOf.get(n) === "outbuilding" && !rects[n]).sort();
      const sizes = sheds.map(footprint);
      const total = sizes.reduce((s, f) => s + f.w, 0) + APART * Math.max(0, sheds.length - 1);
      let sx = Math.max(g.x + (g.w - total) / 2, free);
      sheds.forEach((s, k) => {
        const f = sizes[k];
        rects[s] = { x: sx, y: side === "back" ? g.y - f.h : g.y + g.h, w: f.w, h: f.h };
        sx += f.w + APART;
      });
      if (sheds.length) free = sx;
    });
  }
  return rects;
}

/** How wide a row of loose rooms grows before it wraps, in metres. */
const ROW_WRAP_M = 60;

/** Rooms laid in a row below everything else (no neighbours on the floor, or no room for them). */
function row(ids, rects, areas) {
  const all = Object.values(rects);
  let y = all.length ? Math.max(...all.map((r) => r.y + r.h)) + APART : 0;
  let x = all.length ? Math.min(...all.map((r) => r.x)) : 0;
  const left = x;
  let tallest = 0;
  const out = {};
  for (const id of ids) {
    const side = Math.max(2.5, Math.sqrt(areas.get(id) ?? DEFAULT_M2));
    // Wrap well inside the 200 m a saved plan may span.
    if (x > left && x + side - left > ROW_WRAP_M) {
      x = left;
      y += tallest + APART;
      tallest = 0;
    }
    out[id] = { x, y, w: side, h: side };
    x += side + APART;
    tallest = Math.max(tallest, side);
  }
  return out;
}

// --- The home ---------------------------------------------------------------

/**
 * Lay out the whole home: every floor's rooms as rectangles in metres, all
 * floors in the same coordinates (the house is the same rectangle on each,
 * so stairs above stairs are at the same place). Floors are laid out from
 * the lowest up, so each knows where the stairs below it are.
 *
 * Saved rooms (centimetres, as the Store keeps them) are drawn where they
 * were put; on a floor that has any, rooms with none (added since) go in a
 * row below it.
 *
 * @param floors [{floor_id, level, rooms: [{area_id, area_name, purpose, neighbours}]}]
 * @param saved {area_id: [x, y, w, h]} in centimetres
 * @returns {Map<string, Record<string, {x, y, w, h}>>} floor_id -> rooms
 */
export function layoutHome(given, saved = {}) {
  const key = JSON.stringify([given, saved]);
  let layouts = searched.get(key);
  if (!layouts) {
    layouts = search(given, saved);
    searched.set(key, layouts);
    if (searched.size > SEARCHES_KEPT) searched.delete(searched.keys().next().value);
  }
  // A copy: the sketch changes its own as rooms are dragged about.
  return new Map([...layouts].map(([floor, rects]) => [floor, Object.fromEntries(Object.entries(rects).map(([id, r]) => [id, { ...r }]))]));
}

// The search takes a third of a second for a large home, and the page replaces
// the element that asks, so its answers are kept here: enough for the sketch
// and a re-sketch question side by side.
const searched = new Map();
const SEARCHES_KEPT = 8;

function search(given, saved) {
  const floors = given.map((f) => ({ ...f, rooms: resolved(f.rooms) }));
  const everyone = floors.flatMap((f) => f.rooms);
  const homeIds = new Set(everyone.map((r) => r.area_id));
  const areas = targetAreas(everyone);
  const out = new Map();
  const fromSaved = (id) => {
    const [x, y, w, h] = saved[id];
    return { x: x / 100, y: y / 100, w: w / 100, h: h / 100 };
  };

  // Each floor's house: the indoor rooms with a neighbour on the floor. A
  // floor whose rooms only meet the rest of the home by the stairs (every
  // bedroom off a hall downstairs) is still one house, not loose rooms in a
  // row (#824); a lone room reached by the stairs (a loft) keeps its own
  // size over them, rather than filling the outline of the floor below.
  const houseOf = new Map();
  const loneOf = new Map();
  for (const f of floors) {
    const kindOf = kinds(f.rooms);
    const nbrs = neighbourMap(f.rooms);
    const indoor = f.rooms.filter((r) => kindOf.get(r.area_id) === "indoor");
    const linked = indoor.filter((r) => [...nbrs.get(r.area_id)].length);
    const onFloor = new Set(f.rooms.map((r) => r.area_id));
    const byStairs = indoor.filter((r) => r.neighbours.some((n) => homeIds.has(n) && !onFloor.has(n)));
    let house = linked;
    if (!house.length && byStairs.length > 1) house = byStairs;
    else if (!house.length && byStairs.length === 1 && floors.length > 1) loneOf.set(f.floor_id, byStairs[0]);
    else if (!house.length && indoor.length === 1) house = indoor;
    houseOf.set(f.floor_id, house);
  }
  // One outline for every floor, as big as the biggest floor's rooms.
  const biggest = Math.max(0, ...[...houseOf.values()].map((h) => h.reduce((s, r) => s + areas.get(r.area_id), 0)));

  const order = floors.slice().sort((a, b) => (a.level ?? 0) - (b.level ?? 0));
  let outline = null; // {W, H}, chosen on the first floor laid out
  const placed = {}; // every room so far, for the stairs above
  for (const f of order) {
    // Own keys only: an area id like "constructor" mustn't find Object's.
    const has = (id) => Object.hasOwn(saved, id);
    if (f.rooms.some((r) => has(r.area_id))) {
      const rects = {};
      for (const r of f.rooms) if (has(r.area_id)) rects[r.area_id] = fromSaved(r.area_id);
      Object.assign(rects, row(f.rooms.filter((r) => !rects[r.area_id]).map((r) => r.area_id), rects, areas));
      out.set(f.floor_id, rects);
      Object.assign(placed, rects);
      continue;
    }
    const house = houseOf.get(f.floor_id);
    const kindOf = kinds(f.rooms);
    const nbrs = neighbourMap(f.rooms);
    let rects = {};
    if (house.length) {
      // A floor smaller than the outline grows to fill it: its main rooms
      // take the extra, as real ones would; halls, bathrooms and the like
      // keep their usual size (all grow if there are no main rooms).
      const sum = house.reduce((s, r) => s + areas.get(r.area_id), 0);
      const main = house.filter((r) => r.purpose !== "passageway" && areas.get(r.area_id) >= 8);
      const growing = main.length ? main : house;
      const growingSum = growing.reduce((s, r) => s + areas.get(r.area_id), 0);
      const grows = new Set(growing.map((r) => r.area_id));
      const scaled = new Map(
        house.map((r) => {
          const area = areas.get(r.area_id);
          return [r.area_id, grows.has(r.area_id) ? area + ((biggest - sum) * area) / growingSum : area];
        })
      );
      const doorTo = (purpose) =>
        house
          .filter((r) => [...nbrs.get(r.area_id)].some((n) => f.rooms.find((o) => o.area_id === n)?.purpose === purpose))
          .map((r) => r.area_id);
      const stairs = [];
      for (const r of house) {
        for (const n of r.neighbours) if (placed[n] && !f.rooms.some((o) => o.area_id === n)) stairs.push([r.area_id, placed[n]]);
      }
      const inHouse = new Set(house.map((r) => r.area_id));
      const mains = mainBedrooms(f.rooms);
      const pairs = [];
      for (const r of house) for (const n of nbrs.get(r.area_id)) if (inHouse.has(n) && r.area_id < n) pairs.push([r.area_id, n]);
      const ctxFor = (W, H) => ({
        W,
        H,
        pairs,
        back: doorTo("garden"),
        front: doorTo("driveway"),
        stairs,
        target: scaled,
        larger: house
          .filter((r) => mains.has(r.area_id))
          .flatMap((m) => house.filter((r) => r.purpose === "sleeping" && !mains.has(r.area_id)).map((r) => [m.area_id, r.area_id])),
        // Halls with four or more doors (rooms, outside, the stairs).
        hubs: house.filter((r) => r.purpose === "passageway" && r.neighbours.length >= 4).map((r) => r.area_id),
        // Only where the floor has a garden or a front door to face.
        zones: house.flatMap((r) => {
          // The name says so ("Front bedroom", "Rear porch"), on any floor:
          // every floor's front is the same side.
          const name = String(r.area_name || r.area_id).toLowerCase().replace(/_/g, " ");
          if (/\bfront\b/.test(name)) return [[r.area_id, "front"]];
          if (/\b(back|rear)\b/.test(name)) return [[r.area_id, "back"]];
          if (!doorTo("garden").length && !doorTo("driveway").length) return [];
          if (BACK_PURPOSES.has(r.purpose)) return [[r.area_id, "back"]];
          if (r.purpose === "bathroom" && [...nbrs.get(r.area_id)].every((n) => f.rooms.find((o) => o.area_id === n)?.purpose === "passageway"))
            return [[r.area_id, "front"]];
          return [];
        }),
        shape: shapes(
          house,
          scaled,
          new Set(house.filter((r) => r.neighbours.some((n) => homeIds.has(n) && !f.rooms.some((o) => o.area_id === n))).map((r) => r.area_id))
        ),
      });
      const seed = house.map((r) => r.area_id).sort().join("|");
      let best = null;
      // The first floor laid out chooses the outline's shape; the rest share it.
      // Its shape follows its size, as houses' do: a small floor is a
      // terrace's (narrow and deep, the hall down one side), a middling one
      // a semi's, a large one a detached house's (wider than deep, room for
      // a hall in the middle with rooms either side).
      const usual = biggest < 42 ? 0.55 : biggest < 50 ? 0.85 : 1.3;
      const ratios = outline ? [outline.W / outline.H] : [usual * 0.85, usual, usual * 1.2];
      for (const ratio of ratios) {
        const W = outline ? outline.W : Math.sqrt(biggest * ratio);
        const H = outline ? outline.H : biggest / W;
        const found = divide(house, scaled, W, H, ctxFor(W, H), `${seed}#${ratio}`);
        if (!best || found.cost < best.cost) best = { ...found, W, H };
      }
      outline = outline ?? { W: best.W, H: best.H };
      rects = { ...best.rects };
      Object.assign(rects, grounds(f.rooms, kindOf, rects, outline.W, outline.H, areas));
    } else if (loneOf.has(f.floor_id)) {
      // Its usual size, over the room its stairs come up from where that's
      // been placed, and inside the outline.
      const lone = loneOf.get(f.floor_id);
      const side = Math.max(2.5, Math.sqrt(areas.get(lone.area_id) ?? DEFAULT_M2));
      const below = lone.neighbours.map((n) => placed[n]).find(Boolean);
      const W = outline?.W ?? side;
      const H = outline?.H ?? side;
      const w = Math.min(side, W);
      const h = Math.min(side, H);
      const x = below ? Math.min(Math.max(0, below.x), W - w) : 0;
      const y = below ? Math.min(Math.max(0, below.y), H - h) : 0;
      rects[lone.area_id] = { x, y, w, h };
      Object.assign(rects, grounds(f.rooms, kindOf, rects, W, H, areas));
    } else {
      Object.assign(rects, grounds(f.rooms, kindOf, {}, outline?.W ?? 8, 0, areas));
    }
    Object.assign(rects, row(f.rooms.filter((r) => !rects[r.area_id]).map((r) => r.area_id), rects, areas));
    out.set(f.floor_id, rects);
    Object.assign(placed, rects);
  }
  return out;
}

/**
 * Whether the sketch puts a door in the wall two of a floor's rooms share:
 * they are neighbours, it is long enough, and nobody has decided about that
 * door on the drawn plan (`decided`, pairs of area ids).
 */
export function sketchDoor(rooms, a, b, wall, decided = []) {
  const next = (p, q) => rooms.find((r) => r.area_id === p)?.neighbours.includes(q);
  return (
    Boolean(next(a, b) || next(b, a)) &&
    wall.to - wall.from >= DOOR_WIDTH - 1e-6 &&
    !decided.some((pair) => pair.includes(a) && pair.includes(b))
  );
}

/**
 * The doors the sketch shows, on the rectangles as saved (`toSaved`), for the
 * drawn plan: {areas, x, z, width} in metres. The first area, the smaller
 * room, has the door in its wall: doors mostly open off a hall. `gap` is what
 * the sketch leaves at a wall's two ends together, in metres.
 */
export function savedDoors(floors, saved, gap, decided = []) {
  const rects = {};
  for (const [id, [x, y, w, h]] of Object.entries(saved)) rects[id] = { x: x / 100, y: y / 100, w: w / 100, h: h / 100 };
  const size = (id) => rects[id].w * rects[id].h;
  const doors = [];
  for (const { rooms } of floors) {
    const kindOf = kinds(rooms);
    const ids = rooms.map((r) => r.area_id).filter((id) => rects[id]);
    for (const a of ids) {
      for (const b of ids) {
        const wall = a < b ? sharedWall(rects[a], rects[b]) : null;
        if (!wall || (kindOf.get(a) === "outdoor" && kindOf.get(b) === "outdoor")) continue;
        if (!sketchDoor(rooms, a, b, wall, decided)) continue;
        const middle = (wall.from + wall.to) / 2;
        doors.push({
          areas: size(b) < size(a) ? [b, a] : [a, b],
          x: wall.vertical ? wall.at : middle,
          z: wall.vertical ? middle : wall.at,
          width: Math.round(Math.min(DOOR_WIDTH, wall.to - wall.from - gap) * 1000) / 1000,
        });
      }
    }
  }
  return doors;
}

/** A plan's rooms in centimetres from 0,0 (what the Store keeps). */
export function toSaved(layouts) {
  const all = [...layouts.values()].flatMap((rects) => Object.values(rects));
  if (!all.length) return {};
  const minX = Math.min(...all.map((r) => r.x));
  const minY = Math.min(...all.map((r) => r.y));
  const out = {};
  // Each edge is rounded, not each size: two rooms sharing a wall keep
  // sharing it to the centimetre.
  const cm = (m) => Math.round(m * 100);
  for (const rects of layouts.values()) {
    for (const [id, r] of Object.entries(rects)) {
      const [x0, y0] = [cm(r.x - minX), cm(r.y - minY)];
      const [x1, y1] = [cm(r.x + r.w - minX), cm(r.y + r.h - minY)];
      out[id] = [x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0)];
    }
  }
  return out;
}

// --- Editing ----------------------------------------------------------------

// The thinnest a room can be dragged to, in metres.
export const MIN_ROOM_SIDE = 0.8;

/**
 * The walls of a floor's house that can be moved: each straight run of wall
 * where indoor rooms meet (or meet the outside), as {vertical, at, from, to}
 * in metres. A run is one wall however many rooms line it: moving it moves
 * every room along it, so the house stays solid.
 */
export function walls(rooms, rects) {
  const kindOf = kinds(rooms);
  const lines = new Map(); // "V|x" or "H|y" -> [[from, to], ...]
  const add = (vertical, at, from, to) => {
    const key = `${vertical ? "V" : "H"}|${Math.round(at * 1000)}`;
    if (!lines.has(key)) lines.set(key, { vertical, at, spans: [] });
    lines.get(key).spans.push([from, to]);
  };
  for (const r of rooms) {
    if (kindOf.get(r.area_id) !== "indoor" || !rects[r.area_id]) continue;
    const { x, y, w, h } = rects[r.area_id];
    add(true, x, y, y + h);
    add(true, x + w, y, y + h);
    add(false, y, x, x + w);
    add(false, y + h, x, x + w);
  }
  const out = [];
  for (const { vertical, at, spans } of lines.values()) {
    spans.sort((a, b) => a[0] - b[0]);
    let [from, to] = spans[0];
    for (const [a, b] of spans.slice(1)) {
      if (a <= to + WALL_EPS) to = Math.max(to, b);
      else {
        out.push({ vertical, at, from, to });
        [from, to] = [a, b];
      }
    }
    out.push({ vertical, at, from, to });
  }
  return out;
}

const WALL_EPS = 0.005;

/**
 * Move a wall (one of walls()) by `delta` metres: rooms on its near side
 * (left or behind) grow or shrink with it, rooms on its far side the
 * other way. A wall on the outside of the house moves the outside too:
 * open ground and outbuildings beyond it keep their place against it.
 *
 * Refused, with why, if a room would get thinner than MIN_ROOM_SIDE, a
 * measured room would change size, rooms would overlap, or neighbours
 * would lose their door.
 *
 * @returns {{rects} | {refused: string, ids?: string[]}}
 */
export function moveWall(rooms, rects, wall, delta, measured = new Set()) {
  const kindOf = kinds(rooms);
  const { vertical, at, from, to } = wall;
  const lo = (r) => (vertical ? r.y : r.x);
  const hi = (r) => (vertical ? r.y + r.h : r.x + r.w);
  const start = (r) => (vertical ? r.x : r.y);
  const end = (r) => (vertical ? r.x + r.w : r.y + r.h);
  const along = (r) => Math.min(hi(r), to) - Math.max(lo(r), from) > WALL_EPS;
  const near = [];
  const far = [];
  for (const r of rooms) {
    const rect = rects[r.area_id];
    if (!rect || kindOf.get(r.area_id) !== "indoor" || !along(rect)) continue;
    if (Math.abs(end(rect) - at) < WALL_EPS) near.push(r.area_id);
    else if (Math.abs(start(rect) - at) < WALL_EPS) far.push(r.area_id);
  }
  const changed = [...near, ...far].filter((id) => measured.has(id));
  if (changed.length) return { refused: "measured", ids: changed };
  const next = { ...rects };
  for (const id of near) {
    const r = rects[id];
    next[id] = vertical ? { ...r, w: r.w + delta } : { ...r, h: r.h + delta };
  }
  for (const id of far) {
    const r = rects[id];
    next[id] = vertical ? { ...r, x: r.x + delta, w: r.w - delta } : { ...r, y: r.y + delta, h: r.h - delta };
  }
  // An outside wall: what stands beyond it (a garden, a garage) moves with it.
  if (!near.length || !far.length) {
    const outward = near.length ? 1 : -1;
    for (const r of rooms) {
      const rect = rects[r.area_id];
      if (!rect || kindOf.get(r.area_id) === "indoor") continue;
      const beyond = outward > 0 ? start(rect) >= at - WALL_EPS : end(rect) <= at + WALL_EPS;
      if (beyond) next[r.area_id] = vertical ? { ...rect, x: rect.x + delta } : { ...rect, y: rect.y + delta };
    }
  }
  const thin = [...near, ...far].filter((id) => Math.min(next[id].w, next[id].h) < MIN_ROOM_SIDE - 1e-9);
  if (thin.length) return { refused: "thin", ids: thin };
  const ids = Object.keys(next);
  for (let i = 0; i < ids.length; i += 1) {
    for (let j = i + 1; j < ids.length; j += 1) {
      if (overlaps(next[ids[i]], next[ids[j]])) return { refused: "overlap", ids: [ids[i], ids[j]] };
    }
  }
  const before = apart(rooms, rects);
  const after = apart(rooms, next);
  // By pair, not count: trading one door for another still parts neighbours.
  const parted = after.filter(([p, q]) => !before.some(([c, d]) => c === p && d === q));
  if (parted.length) return { refused: "parted", ids: parted.flat(), pairs: parted };
  return { rects: next };
}

/**
 * Give a room its measured width and depth by moving its walls: for each
 * direction, a wall inside the house where there is one (the room's right
 * or front, else its left or back), else an outside wall.
 *
 * @returns {{rects} | {refused, ids}} as moveWall
 */
export function resizeRoom(rooms, rects, id, width, depth, measured = new Set()) {
  const others = new Set([...measured].filter((m) => m !== id));
  let current = rects;
  for (const vertical of [true, false]) {
    const r = current[id];
    const want = vertical ? width : depth;
    const have = vertical ? r.w : r.h;
    const delta = want - have;
    if (Math.abs(delta) < 0.0005) continue;
    const all = walls(rooms, current);
    const wallAt = (at) =>
      all.find((w) => w.vertical === vertical && Math.abs(w.at - at) < WALL_EPS && w.from <= (vertical ? r.y : r.x) + WALL_EPS && w.to >= (vertical ? r.y + r.h : r.x + r.w) - WALL_EPS);
    const farWall = wallAt(vertical ? r.x + r.w : r.y + r.h);
    const nearWall = wallAt(vertical ? r.x : r.y);
    // Try the far wall, then the near one (moving it the other way), and
    // keep the first that works.
    let result = null;
    for (const [wall, d] of [
      [farWall, delta],
      [nearWall, -delta],
    ]) {
      if (!wall) continue;
      result = moveWall(rooms, current, wall, d, others);
      if (result.rects) break;
    }
    if (!result?.rects) return result ?? { refused: "stuck", ids: [id] };
    current = result.rects;
  }
  return { rects: current };
}

/**
 * Two rooms on a floor change places (each takes the other's rectangle).
 * Returns the new rooms, or why not: a swap that parts neighbours (more than
 * are parted now) is refused, and so is one that moves a measured room (it
 * would take the other's size).
 */
export function swapRooms(rooms, rects, a, b, measured = new Set()) {
  const fixed = [a, b].filter((id) => measured.has(id));
  if (fixed.length) return { refused: [], measured: fixed };
  const next = { ...rects, [a]: rects[b], [b]: rects[a] };
  const before = apart(rooms, rects);
  const after = apart(rooms, next);
  const parted = after.filter(([p, q]) => !before.some(([c, d]) => c === p && d === q));
  if (parted.length) return { refused: parted };
  return { rects: next };
}
