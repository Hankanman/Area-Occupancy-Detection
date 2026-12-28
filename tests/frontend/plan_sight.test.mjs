// What a sensor on the floor plan can see (frontend/panel/plan-sight.js, #938):
// the shared cases, then made-up plans checked against a slow method that
// shares no code with it.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { contains, edgeDistance, polygonArea } from "../../custom_components/area_occupancy/frontend/panel/plan-geometry.js";
import { coverages } from "../../custom_components/area_occupancy/frontend/panel/plan-sight.js";

const coverage = (floor, sensor, wall = 0.24) => coverages(floor, [sensor], wall)[0];

const shared = JSON.parse(readFileSync(new URL("../fixtures/plan_sight.json", import.meta.url), "utf8"));

/** Whether two rings have the same corners in the same order, from any start. */
function sameRing(got, want, tolerance) {
  const near = (p, q) => Math.abs(p[0] - q[0]) <= tolerance && Math.abs(p[1] - q[1]) <= tolerance;
  return got.length === want.length && want.some((_, k) => got.every((p, i) => near(p, want[(i + k) % want.length])));
}

for (const c of shared.cases) {
  test(`shared case: ${c.name}`, () => {
    const floor = shared.floors[c.floor];
    const got = coverage(floor, c.sensor, c.wall);
    const e = c.expect;
    if (e.none) return assert.equal(got, null);
    if (e.polygon) assert.ok(sameRing(got, e.polygon, shared.tolerance.point), JSON.stringify(got));
    if (e.area) assert.ok(Math.abs(polygonArea(got) - e.area) <= shared.tolerance.area, `area ${polygonArea(got)}`);
    for (const p of e.inside || []) assert.ok(contains(got, ...p), `${p} should be seen`);
    for (const p of e.outside || []) assert.ok(!contains(got, ...p), `${p} shouldn't be seen`);
    // Which way round each room was drawn makes no difference.
    const turned = {
      ...floor,
      rooms: floor.rooms.map((r) => ({ ...r, points: [...r.points].reverse() })),
      openings: (floor.openings || []).map((o) => {
        if (o.wall) return o;
        const pts = floor.rooms.find((r) => r.id === o.room_id).points;
        const [a, b] = [pts[o.edge], pts[(o.edge + 1) % pts.length]];
        const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
        const middle = Math.min(length - o.width / 2, Math.max(o.width / 2, o.offset));
        return { ...o, edge: (2 * pts.length - 2 - o.edge) % pts.length, offset: length - middle };
      }),
    };
    assert.ok(sameRing(coverage(turned, c.sensor, c.wall), got, 1e-6), "reversed rooms");
  });
}

test("a full circle where nothing is in the way, to a centimetre", () => {
  const got = coverage({ rooms: [] }, { x: 0, z: 0, rotation: 0, fov: 360, reach: 10 });
  for (let i = 0; i < got.length; i += 1) {
    const [ax, az] = got[i];
    const [bx, bz] = got[(i + 1) % got.length];
    assert.ok(Math.abs(Math.hypot(ax, az) - 10) < 1e-9);
    assert.ok(10 - Math.hypot((ax + bx) / 2, (az + bz) / 2) <= 0.0101);
  }
});

test("one call for many sensors gives each the same answer", () => {
  const floor = shared.floors.window;
  const sensors = ["motion", "camera", "presence"].map((kind) => ({ x: 2, z: 1, rotation: 0, fov: 90, reach: 8, kind }));
  assert.deepEqual(
    coverages(floor, sensors),
    sensors.map((s) => coverage(floor, s))
  );
});

// --- Made-up plans against the slow method ---

/** A small repeatable random number generator (mulberry32). */
function random(seed) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** How far along its way (0 to 1) the step p to q crosses the line a to b, or null. */
function crossing(p, q, a, b) {
  const d = (q[0] - p[0]) * (b[1] - a[1]) - (q[1] - p[1]) * (b[0] - a[0]);
  if (!d) return null;
  const t = ((a[0] - p[0]) * (b[1] - a[1]) - (a[1] - p[1]) * (b[0] - a[0])) / d;
  const u = ((a[0] - p[0]) * (q[1] - p[1]) - (a[1] - p[1]) * (q[0] - p[0])) / d;
  return t > 0 && t <= 1 && u >= 0 && u <= 1 ? t : null;
}

/**
 * March out from `v` in 2 cm steps until a step crosses a wall where no door is,
 * or strays into the inside of a thick wall. `doors` are rectangles in the plan's
 * own frame: {o: a corner, u, n, w: along, d: through}.
 */
function march(v, angle, reach, lines, doors, solid) {
  const open = (p) =>
    doors.some((r) => {
      const along = (p[0] - r.o[0]) * r.u[0] + (p[1] - r.o[1]) * r.u[1];
      const through = (p[0] - r.o[0]) * r.n[0] + (p[1] - r.o[1]) * r.n[1];
      return along > 1e-6 && along < r.w - 1e-6 && through >= -1e-6 && through <= r.d + 1e-6;
    });
  const at = (t) => [v[0] + Math.cos(angle) * t, v[1] + Math.sin(angle) * t];
  for (let t = 0; t < reach; t += 0.02) {
    const p = at(t);
    const q = at(Math.min(reach, t + 0.02));
    let stop = Infinity;
    for (const [a, b] of lines) {
      const k = crossing(p, q, a, b);
      if (k !== null && k < stop && !open([p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k])) stop = k;
    }
    // Into a thick wall before that line, or with no line at all?
    let to = t + 0.02 * Math.min(1, stop) - 1e-6;
    const inside = (d) => solid?.(at(d)) && !open(at(d));
    if (inside(to)) {
      // Close in on where it began.
      let from = t;
      for (let i = 0; i < 12; i += 1) {
        const middle = (from + to) / 2;
        if (inside(middle)) to = middle;
        else from = middle;
      }
      return to;
    }
    if (stop <= 1) return t + 0.02 * stop;
  }
  return reach;
}

/** How far the polygon goes from `v` at an angle, or 0 outside its cone. */
function extent(polygon, v, angle) {
  const far = [v[0] + Math.cos(angle) * 100, v[1] + Math.sin(angle) * 100];
  let best = Infinity;
  for (let i = 0; i < polygon.length; i += 1) {
    const k = crossing(v, far, polygon[i], polygon[(i + 1) % polygon.length]);
    // The polygon's own sides start at v.
    if (k !== null && k > 1e-6) best = Math.min(best, k * 100);
  }
  return best === Infinity ? 0 : best;
}

/** Compare a sensor's polygon with marching, at angles across its cone and beyond. */
function check(name, floor, sensor, { lines, doors = [], solid }) {
  const polygon = coverage(floor, sensor);
  const v = [sensor.x, sensor.z];
  const facing = ((sensor.rotation + 90) * Math.PI) / 180;
  const half = (Math.min(360, sensor.fov) * Math.PI) / 360;
  // A ray this close to a wall's end can pass either side of it.
  const corner = (r, along, through) => [
    r.o[0] + r.u[0] * along + r.n[0] * through,
    r.o[1] + r.u[1] * along + r.n[1] * through,
  ];
  const ends = lines.flat().concat(doors.flatMap((r) => [corner(r, 0, 0), corner(r, r.w, 0), corner(r, 0, r.d), corner(r, r.w, r.d)]));
  let tried = 0;
  for (let i = 0; i < 180; i += 1) {
    const angle = facing - Math.PI + ((i + 0.5) / 180) * 2 * Math.PI;
    const off = Math.abs(((angle - facing + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
    if (Math.abs(off - half) < 0.01) continue;
    const grazes = ends.some(([x, z]) => {
      const dx = x - v[0];
      const dz = z - v[1];
      const across = Math.abs(Math.cos(angle) * dz - Math.sin(angle) * dx);
      return across < 0.008 && Math.cos(angle) * dx + Math.sin(angle) * dz > 0;
    });
    if (grazes) continue;
    const want = off > half ? 0 : march(v, angle, sensor.reach, lines, doors, solid);
    const got = extent(polygon, v, angle);
    assert.ok(Math.abs(got - want) < 0.015, `${name}: at ${angle.toFixed(4)} sees ${got.toFixed(3)} m, marching ${want.toFixed(3)} m`);
    tried += 1;
  }
  assert.ok(tried > 120, `${name}: only ${tried} angles tried`);
}

const edgesOf = (points) => points.map((p, i) => [p, points[(i + 1) % points.length]]);

/** Turn and shift every corner, so no wall is square to the plan. */
function turner(angle, shift) {
  return ([x, z]) => [x * Math.cos(angle) - z * Math.sin(angle) + shift, x * Math.sin(angle) + z * Math.cos(angle) - shift];
}

/**
 * A made-up house: a grid of rooms `gap` apart, one of them perhaps an L,
 * turned on the plan, each drawn either way round, with doors between them.
 */
function house(next, gap) {
  const between = (lo, hi) => lo + next() * (hi - lo);
  const widths = [between(2, 5), between(2, 5), between(2, 5)];
  const depths = [between(2, 4), between(2, 4)];
  const turn = turner(between(0, Math.PI / 2), between(-5, 5));
  const rooms = [];
  const openings = [];
  const doors = [];
  const outlines = [];
  let x = 0;
  for (let i = 0; i < 3; x += widths[i] + gap, i += 1) {
    let z = 0;
    for (let j = 0; j < 2; z += depths[j] + gap, j += 1) {
      const [x2, z2] = [x + widths[i], z + depths[j]];
      let flat = [[x, z], [x2, z], [x2, z2], [x, z2]];
      // An L: the last room's outer corner bitten out.
      if (i === 2 && j === 1) flat = [[x, z], [x2, z], [x2, z2 - 1], [x2 - 1, z2 - 1], [x2 - 1, z2], [x, z2]];
      outlines.push(flat);
      // Doors on the walls to the right and below, on either room of the pair.
      const walls = [];
      if (i < 2) walls.push({ along: [0, 1], across: [1, 0], from: [x2, z], length: depths[j] });
      if (j < 1) walls.push({ along: [1, 0], across: [0, 1], from: [x, z2], length: widths[i] });
      for (const w of walls) {
        if (next() < 0.2) continue;
        const width = between(0.7, 1.4);
        // Often hard against a corner.
        const pick = next();
        const middle = pick < 0.2 ? width / 2 : pick < 0.4 ? w.length - width / 2 : between(width / 2, w.length - width / 2);
        const o = [w.from[0] + w.along[0] * (middle - width / 2), w.from[1] + w.along[1] * (middle - width / 2)];
        const far = next() < 0.5;
        openings.push({ wall2: w, far, i, j, width, at: [w.from[0] + w.along[0] * middle + (far ? w.across[0] * gap : 0), w.from[1] + w.along[1] * middle + (far ? w.across[1] * gap : 0)] });
        const end = turn([o[0] + w.along[0] * width, o[1] + w.along[1] * width]);
        const start = turn(o);
        const beyond = turn([o[0] + w.across[0], o[1] + w.across[1]]);
        doors.push({
          o: start,
          u: [(end[0] - start[0]) / width, (end[1] - start[1]) / width],
          n: [beyond[0] - start[0], beyond[1] - start[1]],
          w: width,
          d: gap,
        });
      }
    }
  }
  outlines.forEach((flat, k) => {
    const points = (next() < 0.5 ? [...flat].reverse() : flat).map(turn);
    rooms.push({ id: `r${k}`, points });
  });
  const placed = openings.map((o, n) => {
    // The room it is stored on: this one, or the one across the wall.
    const across = o.wall2.across;
    const k = o.i * 2 + o.j + (o.far ? (across[0] ? 2 : 1) : 0);
    const spot = turn(o.at);
    const pts = rooms[k].points;
    const miss = ([a, b]) => Math.hypot(a[0] - spot[0], a[1] - spot[1]) + Math.hypot(b[0] - spot[0], b[1] - spot[1]) - Math.hypot(b[0] - a[0], b[1] - a[1]);
    const edge = edgesOf(pts).map(miss).reduce((best, v, i, all) => (v < all[best] ? i : best), 0);
    const offset = Math.hypot(spot[0] - pts[edge][0], spot[1] - pts[edge][1]);
    return { id: `d${n}`, type: "door", room_id: `r${k}`, edge, offset, width: o.width };
  });
  // The inside of a thick wall: between two rooms' faces, in neither.
  const total = [widths[0] + widths[1] + widths[2] + 2 * gap, depths[0] + depths[1] + gap];
  const solid = gap
    ? (p) => {
        const [x3, z3] = turnBack(p);
        const within = x3 >= 0 && x3 <= total[0] && z3 >= 0 && z3 <= total[1];
        return within && !outlines.some((o) => contains(o, x3, z3));
      }
    : null;
  const origin = turn([0, 0]);
  const unit = turn([1, 0]).map((v, i) => v - origin[i]);
  function turnBack(p) {
    const [dx, dz] = [p[0] - origin[0], p[1] - origin[1]];
    return [dx * unit[0] + dz * unit[1], dz * unit[0] - dx * unit[1]];
  }
  // A sensor well inside a room, clear of its walls.
  const room = Math.floor(next() * 5);
  const [[ax, az], [bx, bz]] = [outlines[room][0], outlines[room][2]];
  const [sx, sz] = turn([between(ax + 0.3, bx - 0.3), between(az + 0.3, bz - 0.3)]);
  const sensor = { x: sx, z: sz, rotation: between(0, 360), fov: next() < 0.2 ? 360 : between(40, 200), reach: between(3, 12), kind: "motion" };
  // The outside wall runs on across the slot between two rooms.
  const slots = [];
  if (gap) {
    for (const gx of [widths[0], widths[0] + gap + widths[1]]) {
      for (const gz of [0, total[1]]) slots.push([turn([gx, gz]), turn([gx + gap, gz])]);
    }
    for (const gx of [0, total[0]]) slots.push([turn([gx, depths[0]]), turn([gx, depths[0] + gap])]);
  }
  const lines = rooms.flatMap((r) => edgesOf(r.points)).concat(slots);
  return { floor: { rooms, openings: placed }, sensor, truth: { lines, doors, solid } };
}

for (const [name, gap] of [
  ["rooms sharing walls", 0],
  ["rooms drawn apart", 0.2],
]) {
  test(`made-up houses, ${name}: the same as marching`, () => {
    const next = random(938);
    for (let n = 0; n < 60; n += 1) {
      const { floor, sensor, truth } = house(next, gap);
      check(`${name} ${n}`, floor, sensor, truth);
    }
  });
}

test("made-up outlines and walls that cross: the same as marching", () => {
  const next = random(2938);
  for (let n = 0; n < 60; n += 1) {
    // A ragged room round the sensor, any way round, and walls across it.
    const corners = 5 + Math.floor(next() * 8);
    const points = Array.from({ length: corners }, (_, i) => {
      const a = ((i + next() * 0.8) / corners) * 2 * Math.PI;
      const r = 1 + next() * 5;
      return [Math.cos(a) * r, Math.sin(a) * r];
    });
    if (next() < 0.5) points.reverse();
    const walls = Array.from({ length: 3 }, (_, i) => ({
      id: `w${i}`,
      a: [next() * 8 - 4, next() * 8 - 4],
      b: [next() * 8 - 4, next() * 8 - 4],
    }));
    const lines = [...edgesOf(points), ...walls.map((w) => [w.a, w.b])];
    const sensor = { x: 0.02, z: -0.03, rotation: next() * 360, fov: next() < 0.3 ? 360 : 30 + next() * 300, reach: 1 + next() * 7 };
    // Too near a wall it would be moved clear of it: covered by the shared cases.
    const clear = lines.every(([a, b]) => {
      const [dx, dz] = [b[0] - a[0], b[1] - a[1]];
      const t = Math.max(0, Math.min(1, ((sensor.x - a[0]) * dx + (sensor.z - a[1]) * dz) / (dx * dx + dz * dz)));
      return Math.hypot(sensor.x - a[0] - t * dx, sensor.z - a[1] - t * dz) > 0.3;
    });
    if (clear) check(`outline ${n}`, { rooms: [{ id: "a", points }], walls }, sensor, { lines });
  }
});

test("wherever it's mounted on a wall, it sees into the room it faces and no other", () => {
  const next = random(4938);
  for (let n = 0; n < 40; n += 1) {
    const gap = n % 2 ? 0.2 : 0;
    const { floor } = house(next, gap);
    const bare = { rooms: floor.rooms };
    for (const room of floor.rooms) {
      const pts = room.points;
      for (let i = 0; i < pts.length; i += 1) {
        const [a, b, c] = [pts[i], pts[(i + 1) % pts.length], pts[(i + 2) % pts.length]];
        const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
        const u = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
        const inward = contains(pts, (a[0] + b[0]) / 2 - u[1] * 0.01, (a[1] + b[1]) / 2 + u[0] * 0.01) ? [-u[1], u[0]] : [u[1], -u[0]];
        // Anywhere along the wall, the corners too; on it, or 3 cm either side.
        // By a corner not beyond it: that is on the next room's wall, not this.
        const along = [0, 0.03, 0.1 + next() * (length - 0.2), length][Math.floor(next() * 4)];
        const beyond = along > 0.1 && along < length - 0.1 ? 0.03 : 0;
        const depth = [0, beyond, -0.03][Math.floor(next() * 3)];
        // At a corner, face between its two walls; else within 60 degrees of straight in.
        let way = Math.atan2(inward[1], inward[0]) + ((next() - 0.5) * 2 * Math.PI) / 3;
        if (along === length) {
          const l2 = Math.hypot(c[0] - b[0], c[1] - b[1]);
          const [p, q] = [[-u[0], -u[1]], [(c[0] - b[0]) / l2, (c[1] - b[1]) / l2]];
          way = Math.atan2(p[1] + q[1], p[0] + q[0]);
          // A corner that turns outwards (an L's): the bisector points the other way.
          if (!contains(pts, b[0] + Math.cos(way) * 0.01, b[1] + Math.sin(way) * 0.01)) way += Math.PI;
        }
        if (along === 0) way = Math.atan2(inward[1] + u[1], inward[0] + u[0]);
        const sensor = {
          x: a[0] + u[0] * along - inward[0] * depth,
          z: a[1] + u[1] * along - inward[1] * depth,
          rotation: (way * 180) / Math.PI - 90,
          fov: 110,
          reach: 7,
          kind: "motion",
        };
        const got = coverage(bare, sensor);
        const where = `house ${n}, ${room.id} wall ${i}, ${along.toFixed(2)} along, ${depth} deep`;
        // Turned at a wall 3 cm off it sees little, but never nothing.
        assert.ok(polygonArea(got) > (along === 0.03 || (along > 0.05 && Math.min(along, length - along) < 0.5) ? 0.001 : 0.5), `${where}: sees only ${polygonArea(got)}`);
        for (const [x, z] of got) {
          assert.ok(contains(pts, x, z) || edgeDistance(pts, x, z) < 0.002, `${where}: leaks to ${x}, ${z}`);
        }
      }
    }
  }
});

test("beside a corner and turned towards the other wall, it stays in its room", () => {
  const floor = shared.floors["pair, no door"];
  // On the right-hand room's left wall, 3 cm below the top, turned 30 degrees up.
  const got = coverage(floor, { x: 4, z: 0.03, rotation: 240, fov: 90, reach: 10, kind: "motion" });
  assert.ok(got.every(([x, z]) => x >= 4 && z >= 0), JSON.stringify(got));
});
