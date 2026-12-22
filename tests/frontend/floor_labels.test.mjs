import assert from "node:assert/strict";
import { test } from "node:test";

import { freeSpot } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-labels.js";

const ROOM = [[0, 0], [200, 0], [200, 200], [0, 200]];

test("a label no icon covers stays where it was", () => {
  assert.deepEqual(freeSpot(ROOM, [100, 100], 80, 30, [{ x: 20, y: 20, r: 18 }]), [100, 100]);
});

test("a covered label moves up or down before across, and stays in its room", () => {
  const [x, y] = freeSpot(ROOM, [100, 100], 80, 30, [{ x: 100, y: 100, r: 18 }]);
  assert.ok(Math.abs(x - 100) < 4, `moved across to ${x}`);
  assert.ok(Math.abs(y - 100) >= 33, `still under the icon at ${y}`);
  assert.ok(y >= 15 && y <= 185);
});

test("there is no place in a room too small for both", () => {
  const tiny = [[0, 0], [90, 0], [90, 40], [0, 40]];
  assert.equal(freeSpot(tiny, [45, 20], 80, 30, [{ x: 45, y: 20, r: 18 }]), null);
});
