// The drawn plan's walls (plan-geometry.js wallLines, #1013).
import assert from "node:assert/strict";
import { test } from "node:test";

import { DRAWN_LAYERS } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-drawn.js";
import { wallLines } from "../../custom_components/area_occupancy/frontend/panel/plan-geometry.js";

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
const lines = (...rooms) => wallLines(rooms).map((l) => `${l.closed ? "loop" : "open"} ${corners(l)}`);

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
