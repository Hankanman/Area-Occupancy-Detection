// Editing a room's outline (frontend/panel/outline-edit.js, #931).
import assert from "node:assert/strict";
import test from "node:test";

import {
  deleteCorner,
  insertCorner,
  isRectangle,
  lShape,
  moveCorner,
  moveOutlineWall,
  moveRoom,
  newRoom,
  overlaps,
  setWallLength,
  snapTo,
  wallLengths,
  wallLines,
} from "../../custom_components/area_occupancy/frontend/panel/outline-edit.js";

const RECT = [
  [0, 0],
  [4, 0],
  [4, 3],
  [0, 3],
];

test("corners snap to the grid, or line up with a wall close by", () => {
  assert.equal(snapTo(1.234), 1.25);
  assert.equal(snapTo(1.234, [], 0.01), 1.23);
  // Within 10 cm of another room's wall: on its line, not the grid.
  assert.equal(snapTo(4.07, [4.02]), 4.02);
  assert.equal(snapTo(4.2, [4.02]), 4.2);
  // The nearest of several.
  assert.equal(snapTo(3.0, [2.93, 3.04]), 3.04);
  assert.deepEqual(wallLines([RECT]), { xs: [0, 4], zs: [0, 3] });
});

test("dragging a rectangle's corner resizes it, square", () => {
  const moved = moveCorner(RECT, 2, [5, 3.5]);
  assert.deepEqual(moved, [
    [0, 0],
    [5, 0],
    [5, 3.5],
    [0, 3.5],
  ]);
  assert.ok(isRectangle(moved));
  // Free: only that corner moves.
  assert.deepEqual(moveCorner(RECT, 2, [5, 3.5], true), [
    [0, 0],
    [4, 0],
    [5, 3.5],
    [0, 3],
  ]);
  // The input is left alone.
  assert.deepEqual(RECT[2], [4, 3]);
});

test("a corner partway along a straight wall moves on its own", () => {
  const withCorner = insertCorner(RECT, 0, [1.98, 0.3]);
  assert.deepEqual(withCorner[1], [2, 0]);
  const moved = moveCorner(withCorner, 1, [2, -1]);
  assert.deepEqual(moved, [
    [0, 0],
    [2, -1],
    [4, 0],
    [4, 3],
    [0, 3],
  ]);
});

test("dragging a wall moves it straight out, and steps square from a straight run", () => {
  // The right wall of the rectangle, out by a metre: the room grows.
  assert.deepEqual(moveOutlineWall(RECT, 1, 1), {
    points: [
      [0, 0],
      [5, 0],
      [5, 3],
      [0, 3],
    ],
    wall: 1,
  });
  // Two corners on the top wall, and the bit between pulled up: a bay.
  let bay = insertCorner(RECT, 0, [1, 0]);
  bay = insertCorner(bay, 1, [3, 0]);
  const { points, wall } = moveOutlineWall(bay, 1, -1);
  assert.deepEqual(points, [
    [0, 0],
    [1, 0],
    [1, -1],
    [3, -1],
    [3, 0],
    [4, 0],
    [4, 3],
    [0, 3],
  ]);
  assert.deepEqual([points[wall], points[wall + 1]], [
    [1, -1],
    [3, -1],
  ]);
});

test("a wall running straight on past the list's end still steps square", () => {
  // The last wall (bottom-left to top-left) and the first (along the top)
  // meet at corner 0; the first runs on from a corner added on the left.
  const shape = [
    [0, 0],
    [4, 0],
    [4, 3],
    [0, 3],
    [0, 1],
  ];
  // Wall 4 runs from (0, 1) up to (0, 0); moving it left by a metre keeps
  // (0, 1) on the straight run below and steps out from it.
  const { points, wall } = moveOutlineWall(shape, 4, -1);
  assert.deepEqual(points, [
    [-1, 0],
    [4, 0],
    [4, 3],
    [0, 3],
    [0, 1],
    [-1, 1],
  ]);
  assert.deepEqual([points[wall], points[(wall + 1) % points.length]], [
    [-1, 1],
    [-1, 0],
  ]);
});

test("review fixes: runs move together, lines a hair over 10 cm, corners kept on their wall", () => {
  // A corner added partway along the top wall: the whole top moves together.
  assert.deepEqual(moveCorner([[0, 0], [2, 0], [4, 0], [4, 3], [0, 3]], 2, [4, 0.5]), [
    [0, 0.5],
    [2, 0.5],
    [4, 0.5],
    [4, 3],
    [0, 3],
  ]);
  // 0.4 - 0.3 is a hair over 0.1 in floating point: still lines up.
  assert.equal(snapTo(0.4, [0.3]), 0.3);
  // Snapped past the wall's end, or onto a corner: nothing is added.
  const short = [
    [0.01, 0],
    [0.04, 0],
    [0.04, 2],
  ];
  assert.deepEqual(insertCorner(short, 0, [0.03, 0]), short);
  // Snapped near the end of a longer wall: kept on it.
  assert.deepEqual(insertCorner([[0, 0], [1.02, 0], [1.02, 2], [0, 2]], 0, [1.01, 0])[1], [1, 0]);
});

test("a corner is deleted, but a room keeps three", () => {
  const five = insertCorner(RECT, 0, [2, 0]);
  assert.deepEqual(deleteCorner(five, 1), RECT);
  const three = [
    [0, 0],
    [4, 0],
    [0, 3],
  ];
  assert.deepEqual(deleteCorner(three, 0), three);
});

test("a rectangle becomes an L, its lower right corner cut out", () => {
  const ell = lShape(RECT);
  assert.deepEqual(ell, [
    [0, 0],
    [4, 0],
    [4, 1.8],
    [2.4, 1.8],
    [2.4, 3],
    [0, 3],
  ]);
  assert.ok(!isRectangle(ell));
  assert.ok(isRectangle(RECT));
});

test("typing a wall's length moves its far corner, and keeps the next wall square", () => {
  assert.deepEqual(wallLengths(RECT), [4, 3, 4, 3]);
  // The top wall made 5 m: the right wall goes with it.
  assert.deepEqual(setWallLength(RECT, 0, 5), [
    [0, 0],
    [5, 0],
    [5, 3],
    [0, 3],
  ]);
  // Nonsense lengths change nothing.
  assert.deepEqual(setWallLength(RECT, 0, 0), RECT);
  assert.deepEqual(setWallLength(RECT, 0, Number.NaN), RECT);
});

test("a new room goes just right of the floor's rooms", () => {
  assert.deepEqual(newRoom([RECT]), [
    [4.5, 0],
    [7.5, 0],
    [7.5, 3],
    [4.5, 3],
  ]);
  assert.deepEqual(newRoom([])[0], [0, 0]);
});

const shifted = (points, dx, dz) => points.map(([x, z]) => [x + dx, z + dz]);

test("a dragged room lines its walls up with the rooms around it", () => {
  const lines = { xs: [10], zs: [0, 3] };
  // Its right wall comes within 10 cm of x = 10, its top is 4 cm off z = 0.
  assert.deepEqual(moveRoom(RECT, [5.93, 0.04], lines), shifted(RECT, 6, 0));
  // Shift: exactly where it's put, to the centimetre.
  assert.deepEqual(moveRoom(RECT, [5.93, 0.04], lines, true), [[5.93, 0.04], [9.93, 0.04], [9.93, 3.04], [5.93, 3.04]]);
  // Nothing near: its near edge goes to the grid.
  assert.deepEqual(moveRoom(RECT, [1.234, 1.52], { xs: [], zs: [] })[0], [1.25, 1.5]);
});

test("a room moved one way keeps its odd place the other way", () => {
  const odd = shifted(RECT, 0.013, 0.027);
  assert.deepEqual(moveRoom(odd, [1, 0.004], { xs: [], zs: [] })[0], [1, 0.027]);
});

test("rooms overlap only when one is inside the other's walls", () => {
  assert.equal(overlaps(RECT, shifted(RECT, 4, 0)), false); // side by side
  assert.equal(overlaps(RECT, shifted(RECT, 4, 1)), false); // sharing part of a wall
  assert.equal(overlaps(RECT, shifted(RECT, 4, 3)), false); // corner to corner
  assert.equal(overlaps(RECT, shifted(RECT, 3.9, 0)), true); // level, slightly in
  assert.equal(overlaps(RECT, shifted(RECT, 2, 1)), true); // corners across
  assert.equal(overlaps(RECT, shifted(RECT, 3.99, 0)), true); // a centimetre in, level: Shift's step
  assert.equal(overlaps(RECT, shifted(RECT, 3.9995, 0)), false); // a rounding error isn't one
  assert.equal(overlaps(RECT, RECT), true);
  assert.equal(overlaps(RECT, [...RECT].reverse()), true); // whichever way round it's listed
  const small = [[1, 1], [2, 1], [2, 2], [1, 2]];
  assert.equal(overlaps(RECT, small), true);
  assert.equal(overlaps(small, RECT), true);
  // In the notch of an L, not in the L.
  const ell = [[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]];
  assert.equal(overlaps(ell, [[1, 1], [4, 1], [4, 3], [1, 3]]), false);
  assert.equal(overlaps(ell, [[0.9, 1], [4, 1], [4, 3], [0.9, 3]]), true);
});
