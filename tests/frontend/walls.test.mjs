// The drawn plan's walls (plan-geometry.js wallStrokes, #1013).
import assert from "node:assert/strict";
import { test } from "node:test";

import { DRAWN_LAYERS } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-drawn.js";
import { joined, wallStrokes } from "../../custom_components/area_occupancy/frontend/panel/plan-geometry.js";

const sq = (x, z, w, h) => [[x, z], [x + w, z], [x + w, z + h], [x, z + h]];

/** Each line as its corners, leaving out the points it goes straight through. */
const corners = (line) => {
  const { points, closed } = line;
  return points
    .filter((p, i) => {
      if (!closed && (i === 0 || i === points.length - 1)) return true;
      const [a, b] = [points.at(i - 1), points[(i + 1) % points.length]];
      return Math.abs((p[0] - a[0]) * (b[1] - p[1]) - (p[1] - a[1]) * (b[0] - p[0])) > 1e-9;
    })
    .map((p) => p.join(","))
    .sort()
    .join(" ");
};
const lines = (...rooms) => wallStrokes(rooms).map((l) => `${l.closed ? "loop" : "open"} ${corners(l)}`);

test("two rooms side by side have one outline, with no corner where they meet on it", () => {
  assert.deepEqual(lines(sq(0, 0, 4, 4), sq(4, 0, 3, 4)), ["loop 0,0 0,4 7,0 7,4", "open 4,0 4,4"]);
});

test("the winding of a room makes no difference", () => {
  assert.deepEqual(lines(sq(0, 0, 4, 4).reverse(), sq(4, 0, 3, 4)), ["loop 0,0 0,4 7,0 7,4", "open 4,0 4,4"]);
});

test("a slanted wall turns where the house does, not as each room does", () => {
  const bay = [[4, 0], [7, 1.6], [7, 4], [4, 4]];
  assert.equal(lines(sq(0, 0, 4, 4), bay)[0], "loop 0,0 0,4 4,0 7,1.6 7,4");
});

test("a smaller room against a longer wall leaves the wall between them inside", () => {
  assert.deepEqual(lines(sq(0, 0, 4, 4), sq(4, 1, 2, 2)), ["loop 0,0 0,4 4,0 4,1 4,3 4,4 6,1 6,3", "open 4,1 4,3"]);
});

test("inner walls that turn a corner are one line, so the corner is filled", () => {
  const ell = [[0, 0], [6, 0], [6, 6], [3, 6], [3, 3], [0, 3]];
  assert.deepEqual(lines(ell, sq(0, 3, 3, 3)).slice(1), ["open 0,3 3,3 3,6"]);
});

test("rooms touching at a corner, or not quite touching, keep their own outlines", () => {
  assert.deepEqual(lines(sq(0, 0, 2, 2), sq(2, 2, 2, 2)), ["loop 0,0 0,2 2,0 2,2", "loop 2,2 2,4 4,2 4,4"]);
  assert.deepEqual(lines(sq(0, 0, 2, 2), sq(2.05, 0, 2, 2)), ["loop 0,0 0,2 2,0 2,2", "loop 2.05,0 2.05,2 4.05,0 4.05,2"]);
});

test("overlapping rooms are outlined together", () => {
  assert.equal(lines(sq(0, 0, 4, 4), sq(2, 2, 4, 4))[0], "loop 0,0 0,4 2,4 2,6 4,0 4,2 6,2 6,6");
});

test("a floor's walls are a single path, so overlaps don't darken their edges", () => {
  const floor = { rooms: [{ points: sq(0, 0, 4, 4) }, { points: sq(4, 0, 3, 4) }, { points: sq(0, -3, 7, 3), outdoor: true }] };
  const layer = DRAWN_LAYERS.find((l) => l.svg?.({}, { floor: { rooms: [], openings: [] }, origin: { x: 0, z: 0 }, wall: 0.2 })?.includes('class="walls"'));
  const svg = layer.svg({}, { floor, origin: { x: 0, z: 0 }, wall: 0.2 });
  assert.equal(svg.match(/<path/g).length, 1);
  assert.equal(svg.match(/Z/g).length, 1, "one loop, and the open wall between");
  assert.ok(!/[ML,]-/.test(svg), "no walls round open ground");
});

test("inner walls meeting on the outside wall don't mitre out of it", () => {
  const rooms = [[[0, 0], [4, 0], [2, 3]], [[0, 0], [2, 3], [0, 3]], [[4, 0], [4, 3], [2, 3]]];
  assert.deepEqual(lines(...rooms).slice(1).sort(), ["open 0,0 2,3", "open 2,3 4,0"]);
});

/** A seeded run of numbers in [0, 1), the same every time. */
const seeded = (seed) => () => (seed = (seed * 48271) % 2147483647) / 2147483647;

/** The distance from a point to the segment a-b. */
const away = ([x, z], [a, b]) => {
  const [dx, dz] = [b[0] - a[0], b[1] - a[1]];
  const t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz || 1)));
  return Math.hypot(x - a[0] - t * dx, z - a[1] - t * dz);
};
const sides = (points, closed = true) => points.slice(closed ? 0 : 1).map((q, i) => (closed ? [q, points[(i + 1) % points.length]] : [points[i], q]));
/** Whether every point along each of `from` is within `most` of one of `to`. */
const covered = (from, to, most) =>
  from.every(([a, b]) =>
    Array.from({ length: 21 }, (_, i) => [a[0] + ((b[0] - a[0]) * i) / 20, a[1] + ((b[1] - a[1]) * i) / 20]).every((p) => to.some((s) => away(p, s) <= most))
  );

for (const jitter of [0.0001, 0.001, 0.003]) {
  test(`houses whose corners are ${jitter * 1000} mm out keep their walls whole`, () => {
    const random = seeded(Math.round(jitter * 1e6));
    const one = (n) => Math.floor(random() * n);
    for (let house = 0; house < 300; house += 1) {
      const unit = [0.5, 1, 1.234567][one(3)];
      const turned = random() < 0.5 ? 0 : random() * 6.283;
      const rooms = Array.from({ length: 2 + one(7) }, () => {
        const [x, z, w, h] = [one(6), one(6), 1 + one(3), 1 + one(3)].map((v) => v * unit);
        const slant = random() < 0.2 ? unit / 3 : 0;
        const points = [[x, z], [x + w, z + slant], [x + w, z + h], [x, z + h]];
        if (random() < 0.5) points.reverse();
        return points.map(([px, pz]) => {
          const [jx, jz] = [px + (random() - 0.5) * 2 * jitter, pz + (random() - 0.5) * 2 * jitter];
          return [jx * Math.cos(turned) - jz * Math.sin(turned), jx * Math.sin(turned) + jz * Math.cos(turned)];
        });
      });
      const lines = wallStrokes(rooms);
      const say = `house ${house}: ${JSON.stringify(rooms)}`;
      assert.ok(lines.every((l) => !rooms.includes(l.points)), `fell back, ${say}`);
      const drawn = lines.flatMap((l) => sides(l.points, l.closed));
      const edges = rooms.flatMap((r) => sides(r));
      // A welded corner (5 mm) with a corner cut into its wall comes to a
      // hair over 5 mm at worst here.
      assert.ok(covered(edges, drawn, 0.006), `a wall is missing, ${say}`);
      assert.ok(covered(drawn, edges, 0.006), `a wall has moved, ${say}`);
    }
  });
}

test("four rooms a millimetre out turn each outer corner as a join", () => {
  const random = seeded(7);
  const house = [[0, 0, 4, 4], [4, 0, 3, 4], [0, 4, 3, 3], [3, 4, 4, 3]];
  for (let run = 0; run < 300; run += 1) {
    const lines = wallStrokes(house.map((r) => sq(...r).map((p) => p.map((v) => v + (random() - 0.5) * 0.006))));
    const loops = lines.filter((l) => l.closed);
    for (const corner of [[0, 0], [7, 0], [7, 7], [0, 7]]) {
      assert.ok(loops.some((l) => l.points.some((p) => Math.hypot(p[0] - corner[0], p[1] - corner[1]) < 0.007)), `run ${run}, ${corner}`);
    }
  }
});

test("corners join however the rooms are ordered", () => {
  assert.deepEqual(lines(sq(0, 0, 4, 4), sq(4.004, 0, 3, 4)).map((l) => l.split(" ")[0]), ["loop", "open"], "one outline, one wall between");
  const rooms = [sq(0, 0, 4, 4), sq(4.004, 0.001, 3, 4), sq(0.002, 4.003, 7, 3)];
  const sorted = (all) => wallStrokes(all).map(corners).sort();
  assert.deepEqual(sorted(rooms), sorted([...rooms].reverse()));
});

test("a room's own short wall is kept, however short", () => {
  const stepped = [[0, 0], [2, 0], [2, 0.003], [4, 0.003], [4, 3], [0, 3]];
  const [outline] = wallStrokes([stepped]);
  assert.ok(outline.closed);
  for (const step of [[2, 0], [2, 0.003]]) assert.ok(outline.points.some((p) => p[0] === step[0] && p[1] === step[1]), `${step}`);
});

test("a gap over 5 mm still shows", () => {
  assert.equal(wallStrokes([sq(0, 0, 2, 2), sq(2.006, 0, 2, 2)]).length, 2);
});

test("where the way round doesn't close, each room is outlined instead", () => {
  const rooms = [sq(0, 0, 4, 4), sq(4, 0, 3, 4)];
  const [shut, open] = [{ points: sq(0, 0, 1, 1), closed: true }, { points: [[0, 0], [1, 0]], closed: false }];
  assert.deepEqual(joined(rooms, [shut], [open]), [shut, open]);
  assert.deepEqual(joined(rooms, [shut, open], [open]), rooms.map((points) => ({ points, closed: true })));
});
