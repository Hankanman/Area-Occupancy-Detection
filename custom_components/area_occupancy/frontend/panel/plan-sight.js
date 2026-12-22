// What a sensor on the floor plan can see (#938): its cone, cut off by walls.
// Pure: no DOM, so it is tested under node. The cases it must answer are in
// tests/fixtures/plan_sight.json, so a Python version can be held to them.
//
// The plan is taken flat: a wall of any height blocks, and a door is open
// whether or not it's shut. Coordinates are metres, x right and z down the
// plan, as stored. Angles are the plan's: 0 faces down (+z), turning clockwise.

import { contains, placeOpenings } from "./plan-geometry.js";

// Lengths in metres.
const ARC_SAG = 0.01; // how far a chord may fall inside the reach's curve
const OFF_WALL = 0.001; // how far off a wall a sensor in it looks from
const ON_LINE = 0.005; // this near a wall's line is on it
const IN_WALL = 0.05; // drawn this near a wall from inside a room, it is in it
const SLACK = 0.01; // drawing slop between two walls meant to be one
// A heading within 20 degrees of a wall runs along it, not into or out of it.
const ALONG = Math.sin((20 * Math.PI) / 180);
// Two walls this near parallel (3 degrees) can be the two faces of one.
const PARALLEL = Math.sin((3 * Math.PI) / 180);
// Angles (radians) closer than this are one.
const SAME_ANGLE = 1e-9;

// Only a camera sees through glass. A passive infrared sensor reads heat at
// about 10 micrometres, which window glass stops. An mmWave radar does get some
// signal through, but how much depends on the pane (metal coatings on modern
// glazing reflect most of it), so nothing behind a window can be counted on.
// A kind not known to see through it doesn't.
const SEES_THROUGH_GLASS = new Set(["camera"]);

const cross = (ax, az, bx, bz) => ax * bz - az * bx;
const finite = (v) => typeof v === "number" && Number.isFinite(v);

/** A wall from a to b: its direction and length, or null when it has none. */
function segment(a, b) {
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return length > 1e-9 ? { a, b, length, u: [(b[0] - a[0]) / length, (b[1] - a[1]) / length] } : null;
}

const pointOn = (s, t) => [s.a[0] + s.u[0] * t, s.a[1] + s.u[1] * t];
const alongOf = (s, p) => (p[0] - s.a[0]) * s.u[0] + (p[1] - s.a[1]) * s.u[1];
// Signed distance of a point from the wall's line.
const sideOf = (s, p) => cross(s.u[0], s.u[1], p[0] - s.a[0], p[1] - s.a[1]);

function distanceTo(s, p) {
  const t = Math.max(0, Math.min(s.length, alongOf(s, p)));
  const q = pointOn(s, t);
  return Math.hypot(p[0] - q[0], p[1] - q[1]);
}

/** What is left of a wall once the spans [from, to] along it are taken out. */
function without(s, spans) {
  const out = [];
  let at = 0;
  for (const [from, to] of [...spans].sort((x, y) => x[0] - y[0])) {
    if (from > at + 1e-6) out.push(segment(pointOn(s, at), pointOn(s, Math.min(from, s.length))));
    at = Math.max(at, to);
  }
  if (at < s.length - 1e-6) out.push(at ? segment(pointOn(s, at), s.b) : s);
  return out.filter(Boolean);
}

/** The floor's walls before any door is cut: rooms' outlines, then free-standing ones. */
function wallsOf(floor) {
  const rooms = (floor?.rooms || []).filter((r) => (r.points || []).length >= 3);
  // An outdoor room (a garden) has an outline but no walls.
  const indoor = rooms.filter((r) => r.outdoor !== true);
  const edges = [];
  for (const room of indoor) {
    const pts = room.points;
    // +1 when the outline runs clockwise on the plan: the room is on the
    // positive side of each wall.
    let twice = 0;
    for (let i = 0; i < pts.length; i += 1) twice += cross(...pts[i], ...pts[(i + 1) % pts.length]);
    for (let i = 0; i < pts.length; i += 1) {
      const s = segment(pts[i], pts[(i + 1) % pts.length]);
      if (s) edges.push({ ...s, room: room.id, edge: i, turn: twice > 0 ? 1 : -1, spans: [] });
    }
  }
  // NeonPlan's free-standing walls: from `a` to `b`, on no room's edge.
  const free = [];
  for (const w of floor?.walls || []) {
    if (!w?.a?.every?.(finite) || !w?.b?.every?.(finite)) continue;
    const s = segment(w.a, w.b);
    if (s) free.push({ ...s, id: w.id, spans: [] });
  }
  return { indoor, edges, free };
}

/** The walls sight stops at, with the doors (and windows, if `glass`) cut out. */
function cutWalls(floor, { edges, free }, wall, glass) {
  const passes = (o) => o.type !== "window" || glass;
  for (const w of [...edges, ...free]) w.spans = [];
  const holes = [];
  // No wall thickness, so it doesn't look for the room beyond (slow, and every
  // face behind the opening is found here).
  for (const o of placeOpenings(floor, 0).filter(passes)) {
    const half = o.width / 2;
    const ends = [-half, half].map((d) => [o.c[0] + o.u[0] * d, o.c[1] + o.u[1] * d]);
    // How far through the wall the opening goes: to the furthest face behind it.
    let depth = 0;
    for (const e of edges) {
      if (Math.abs(cross(...e.u, ...o.u)) > PARALLEL) continue;
      // How far behind the opening's own wall this one is, and which way it faces.
      const behind = (o.c[0] - e.a[0]) * o.n[0] + (o.c[1] - e.a[1]) * o.n[1];
      const inward = [-e.turn * e.u[1], e.turn * e.u[0]];
      const back = inward[0] * o.n[0] + inward[1] * o.n[1] < 0;
      // Its own wall, the same line, or the next room's face of this wall.
      if (Math.abs(behind) > SLACK && !(back && behind > 0 && behind <= wall + ON_LINE)) continue;
      const [from, to] = ends.map((p) => alongOf(e, p)).sort((a, b) => a - b);
      if (to <= 0 || from >= e.length) continue;
      e.spans.push([from, to]);
      if (back) depth = Math.max(depth, behind);
    }
    holes.push({ ...o, ends, depth });
  }
  for (const o of floor?.openings || []) {
    const s = free.find((w) => o.wall && w.id === o.wall);
    const width = Number(o.width);
    if (!s || !(width > 0) || !passes(o)) continue;
    const middle = Number(o.offset) || 0;
    s.spans.push([middle - width / 2, middle + width / 2]);
  }
  // Where the two faces stand apart, the sides of the opening, so sight goes
  // through it and not along the inside of the wall. None where another
  // opening carries on.
  const jambs = [];
  for (const h of holes) {
    if (h.depth <= ON_LINE) continue;
    for (const end of h.ends) {
      const open = holes.some((other) => {
        // Only one on the same wall: not the door round the corner.
        if (other === h || Math.abs(cross(...other.u, ...h.u)) > PARALLEL) return false;
        if (Math.hypot(other.c[0] - h.c[0], other.c[1] - h.c[1]) <= SLACK) return false;
        const dx = end[0] - other.c[0];
        const dz = end[1] - other.c[1];
        const across = Math.abs(dx * other.n[0] + dz * other.n[1]);
        return Math.abs(dx * other.u[0] + dz * other.u[1]) <= other.width / 2 + SLACK && across <= wall + ON_LINE;
      });
      if (!open) jambs.push(segment(end, [end[0] - h.n[0] * h.depth, end[1] - h.n[1] * h.depth]));
    }
  }
  return [...edges, ...free].flatMap((w) => without(w, w.spans)).concat(jambs.filter(Boolean));
}

/**
 * Where the sensor looks from. Sensors are mounted on walls, so one on a wall
 * or within it is moved just clear, to the side it faces: it sees into that
 * room and not out behind. "Within" is a few centimetres of an outline for a
 * point inside a room, or the wall's whole thickness for a point in no room
 * (the gap between two rooms, or the outer half of an outside wall).
 *
 * Only a wall it's mounted on (the nearest) can move it from inside one room
 * to another: a sensor beside a corner, turned towards the other wall, stays
 * in its room.
 */
function viewpoint({ indoor, edges, free }, at, heading, full, wall) {
  const inRoom = (p) => indoor.some((r) => contains(r.points, p[0], p[1]));
  const walls = [...edges, ...free];
  const onNone = (p, list) => list.every((s) => distanceTo(s, p) > ON_LINE);
  const clear = inRoom(at) && onNone(at, walls);
  const reach = (clear ? Math.min(IN_WALL, wall / 2) : wall) + ON_LINE;
  const near = walls
    .filter((s) => distanceTo(s, at) <= reach)
    // How squarely it faces each; all round, it faces none.
    .map((s) => ({ s, facing: full ? 0 : cross(...s.u, ...heading), away: distanceTo(s, at), now: sideOf(s, at) }));
  if (!near.length) return at;
  const closest = Math.min(...near.map((w) => w.away));
  // Of the nearest, the one it faces most squarely.
  const [mount] = near.filter((w) => w.away <= closest + ON_LINE).sort((x, y) => Math.abs(y.facing) - Math.abs(x.facing));
  // Its own line: the mounted wall and any drawn along it.
  const inLine = (s) => Math.abs(cross(...s.u, ...mount.s.u)) <= PARALLEL && Math.abs(sideOf(mount.s, s.a)) <= SLACK;
  const others = walls.filter((s) => !inLine(s));
  let v = at;
  // In a room and already facing away from one of its nearest walls, it's
  // mounted on that one: nothing takes it out of the room.
  const nearest = (w) => w.away <= closest + ON_LINE;
  const stays = clear && near.some((w) => nearest(w) && Math.abs(w.facing) > ALONG && w.facing * w.now > 0);
  const move = (s, side) => {
    const short = OFF_WALL - side * sideOf(s, v);
    if (short > 0) v = [v[0] - s.u[1] * side * short, v[1] + s.u[0] * side * short];
  };
  const unsettled = [];
  for (const w of [mount, ...near.filter((x) => x !== mount)]) {
    const { s, facing, away, now } = w;
    const on = Math.abs(now) <= ON_LINE;
    // A mounted wall is crossed if it faces that way, along with the walls
    // drawn on the same line. Dead on any other, the heading doesn't say.
    const mounted = !stays && (inLine(s) || (!on && away <= closest + ON_LINE));
    // Out in no room (outside, or in a gap), any wall ahead can be crossed.
    const loose = !inRoom(v) && onNone(v, others);
    if (Math.abs(facing) > ALONG && (mounted || loose)) move(s, Math.sign(facing));
    else if (!on) move(s, Math.sign(now));
    else unsettled.push(w);
  }
  // Dead on a wall the heading doesn't settle: the side with a room.
  for (const { s, facing } of unsettled) {
    const has = [1, -1].map((k) => inRoom([v[0] - s.u[1] * k * SLACK, v[1] + s.u[0] * k * SLACK]));
    move(s, has[0] !== has[1] ? (has[0] ? 1 : -1) : facing >= 0 ? 1 : -1);
  }
  return v;
}

/** The distance along a ray (unit `d` from `v`) to a wall, or Infinity. */
function hit(v, d, s) {
  const ex = s.b[0] - s.a[0];
  const ez = s.b[1] - s.a[1];
  const denom = cross(d[0], d[1], ex, ez);
  if (Math.abs(denom) < 1e-12) return Infinity;
  const ax = s.a[0] - v[0];
  const az = s.a[1] - v[1];
  const along = cross(ax, az, d[0], d[1]) / denom;
  const t = cross(ax, az, ex, ez) / denom;
  return along >= -1e-9 && along <= 1 + 1e-9 && t > 0 ? t : Infinity;
}

/** Where walls cross part-way along: free-standing ones, and rooms drawn overlapping. */
function crossings(walls) {
  const out = [];
  for (let i = 0; i < walls.length; i += 1) {
    const s = walls[i];
    for (let j = i + 1; j < walls.length; j += 1) {
      const o = walls[j];
      const denom = s.u[0] * o.u[1] - s.u[1] * o.u[0];
      if (Math.abs(denom) < 1e-9) continue;
      const dx = o.a[0] - s.a[0];
      const dz = o.a[1] - s.a[1];
      const t = (dx * o.u[1] - dz * o.u[0]) / denom;
      const k = (dx * s.u[1] - dz * s.u[0]) / denom;
      if (t > 1e-9 && t < s.length - 1e-9 && k > 1e-9 && k < o.length - 1e-9) out.push(pointOn(s, t));
    }
  }
  return out;
}

/** Drop points that repeat, or lie on the straight line through their neighbours. */
function tidy(points) {
  const out = points.filter((p, i) => {
    const q = points[(i + points.length - 1) % points.length];
    return Math.hypot(p[0] - q[0], p[1] - q[1]) > 1e-6;
  });
  for (let i = 0; out.length > 3 && i < out.length; i += 1) {
    const a = out[(i + out.length - 1) % out.length];
    const p = out[i];
    const b = out[(i + 1) % out.length];
    const dx = b[0] - a[0];
    const dz = b[1] - a[1];
    const length = Math.hypot(dx, dz);
    const between = (p[0] - a[0]) * (b[0] - p[0]) + (p[1] - a[1]) * (b[1] - p[1]) >= 0;
    if (between && length > 0 && Math.abs(cross(dx, dz, p[0] - a[0], p[1] - a[1])) / length < 1e-7) {
      out.splice(i, 1);
      i -= 1;
    }
  }
  return out;
}

/** The first place in a sorted list not below `x`. */
function firstFrom(list, x) {
  let lo = 0;
  let hi = list.length;
  while (lo < hi) {
    const middle = (lo + hi) >> 1;
    if (list[middle] < x) lo = middle + 1;
    else hi = middle;
  }
  return lo;
}

/** The area seen from `v`: from angle `start`, `span` radians clockwise, out to `range`. */
function sweep(v, walls, crossed, start, span, range) {
  const turn = 2 * Math.PI;
  const angleTo = (p) => (((Math.atan2(p[1] - v[1], p[0] - v[0]) - start) % turn) + turn) % turn;
  const angles = [0, span];
  const add = (a) => {
    if (a > 0 && a < span) angles.push(a);
  };
  // The nearest wall can change at a wall's end, where two cross, and where
  // one leaves the reach. Note the arc each wall takes up as seen from `v`.
  const near = [];
  for (const s of walls) {
    if (distanceTo(s, v) >= range) continue;
    let lo = angleTo(s.a);
    let hi = angleTo(s.b);
    add(lo);
    add(hi);
    if ((((hi - lo) % turn) + turn) % turn > Math.PI) [lo, hi] = [hi, lo];
    near.push({ s, lo, hi });
    const from = sideOf(s, v);
    const half = Math.sqrt(range * range - from * from);
    const middle = alongOf(s, v);
    for (const t of [middle - half, middle + half]) if (t > 0 && t < s.length) add(angleTo(pointOn(s, t)));
  }
  for (const p of crossed) add(angleTo(p));
  angles.sort((a, b) => a - b);
  const cuts = [0];
  for (const a of angles) if (a - cuts[cuts.length - 1] > SAME_ANGLE) cuts.push(a);

  // Between two cuts one wall is nearest all the way, so one ray down the
  // middle finds it; each wall only tries the rays in its own arc.
  const mids = cuts.slice(1).map((a, i) => (a + cuts[i]) / 2);
  const rays = mids.map((a) => [Math.cos(start + a), Math.sin(start + a)]);
  const best = mids.map(() => range);
  const nearest = mids.map(() => null);
  for (const { s, lo, hi } of near) {
    for (const [from, to] of lo <= hi ? [[lo, hi]] : [[lo, turn], [0, hi]]) {
      for (let i = firstFrom(mids, from - SAME_ANGLE); i < mids.length && mids[i] <= to + SAME_ANGLE; i += 1) {
        const t = hit(v, rays[i], s);
        if (t < best[i]) {
          best[i] = t;
          nearest[i] = s;
        }
      }
    }
  }

  const out = span >= turn ? [] : [v];
  const at = (angle, t) => [v[0] + Math.cos(start + angle) * t, v[1] + Math.sin(start + angle) * t];
  const arcStep = 2 * Math.acos(Math.max(-1, 1 - ARC_SAG / range));
  for (let i = 0; i < mids.length; i += 1) {
    const [from, to] = [cuts[i], cuts[i + 1]];
    const s = nearest[i];
    if (s) {
      // Where that wall's line is, along each side of the slice.
      const height = sideOf(s, v);
      for (const a of [from, to]) {
        const t = -height / cross(s.u[0], s.u[1], Math.cos(start + a), Math.sin(start + a));
        out.push(at(a, Math.min(range, Math.max(0, t))));
      }
    } else {
      const steps = Math.ceil((to - from) / arcStep);
      for (let k = 0; k <= steps; k += 1) out.push(at(from + ((to - from) * k) / steps, range));
    }
  }
  return tidy(out);
}

/**
 * What each of a floor's sensors can see: for each, its polygon as [x, z]
 * points in metres, running clockwise on the plan, or null when there's no
 * cone to draw. A cone narrower than 360 degrees starts at the point the
 * sensor looks from (see `viewpoint`), which is within the wall's thickness
 * of where it was put; a full circle has no such point.
 *
 * - `floor`: a floor of the stored plan (`plan.building.floors[i]`), with its
 *   `rooms`, `openings` and any `walls`. Not drawnFloors()'s copy, which drops
 *   `walls` and a room's `outdoor`.
 * - `sensor`: {x, z, rotation, fov, reach, kind}, as a placement is read.
 *   With no rotation (or no fov or reach) there is no cone: never a guess.
 *   One that sees all round needs no rotation.
 * - `wall`: the outside walls' thickness, wallThickness(plan.building).
 *
 * One call does the floor's walls once for all its sensors.
 */
export function coverages(floor, sensors, wall = 0.24) {
  const plan = wallsOf(floor);
  const cut = new Map(); // the walls, by whether windows are open to the sensor
  return sensors.map((sensor) => {
    const { x, z, rotation, fov, reach, kind } = sensor || {};
    if (![x, z, fov, reach].every(finite) || !(fov > 0) || !(reach > 0)) return null;
    const full = fov >= 360;
    if (!full && !finite(rotation)) return null;
    const glass = SEES_THROUGH_GLASS.has(kind);
    if (!cut.has(glass)) {
      const walls = cutWalls(floor, plan, wall, glass);
      cut.set(glass, [walls, crossings(walls)]);
    }
    const facing = (((finite(rotation) ? rotation : 0) + 90) * Math.PI) / 180;
    const v = viewpoint(plan, [x, z], [Math.cos(facing), Math.sin(facing)], full, wall);
    const span = full ? 2 * Math.PI : (fov * Math.PI) / 180;
    return sweep(v, ...cut.get(glass), facing - span / 2, span, reach);
  });
}

/** What one sensor on a floor can see: see coverages(). */
export function coverage(floor, sensor, wall = 0.24) {
  return coverages(floor, [sensor], wall)[0];
}
