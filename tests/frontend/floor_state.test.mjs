import assert from "node:assert/strict";
import { test } from "node:test";

import { roomState, stateLegend, updateLegend } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-shared.js";

const model = (moving, occupied = true) => ({ method: "whole_home", occupied, whole_home: { moving }, tracker: { belief: { empty: 1 } } });

test("with the whole-home model, a motion sensor makes a room moving", () => {
  assert.deepEqual(roomState(model(true)), { key: "active", label: "Moving" });
  assert.deepEqual(roomState(model(false)), { key: "occupied", label: "Occupied" });
  assert.deepEqual(roomState(model(false, false)), { key: "clear", label: "Clear" });
});

test("the key has distrusted motion only where a room can show it", () => {
  assert.match(stateLegend, /<span data-key="phantom">.*doesn't trust/);
  const entry = {};
  const el = { shadowRoot: { querySelector: () => entry } };
  updateLegend({ ...el, _live: new Map([["a", model(true)]]) });
  assert.equal(entry.hidden, true);
  updateLegend({ ...el, _live: new Map([["a", { method: "tracker" }]]) });
  assert.equal(entry.hidden, false);
});
