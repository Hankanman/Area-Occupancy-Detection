// The 24 h timeline's ticks stay on round local hours across a clock
// change (frontend/panel/timeline.js, #886).
import assert from "node:assert/strict";
import test from "node:test";

// timeline.js builds a stylesheet on import.
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};

const { axisTicks } = await import(
  "../../custom_components/area_occupancy/frontend/panel/timeline.js"
);

// Europe/London: GMT until 01:00 UTC on 29 Mar 2026, then BST (UTC+1).
// getTimezoneOffset() is minutes behind UTC, so BST is -60.
const CHANGE = Date.parse("2026-03-29T01:00:00Z");
const london = (t) => (t >= CHANGE ? -60 : 0) * 60e3;
const localHour = (t) => new Date(t - london(t)).getUTCHours();
const H = 3600e3;

test("3-hourly ticks keep to 00, 03, 06 … across the spring change", () => {
  const start = Date.parse("2026-03-28T12:00:00Z");
  const ticks = axisTicks(start, start + 24 * H, 3 * H, london);
  // 24 h later is 13:00 BST: the window holds a 12:00 tick at its end.
  assert.deepEqual(ticks.map(localHour), [12, 15, 18, 21, 0, 3, 6, 9, 12]);
});

test("3-hourly ticks keep to round hours across the autumn change", () => {
  const back = Date.parse("2026-10-25T01:00:00Z");
  const autumn = (t) => (t < back ? -60 : 0) * 60e3;
  const hour = (t) => new Date(t - autumn(t)).getUTCHours();
  const start = Date.parse("2026-10-24T11:00:00Z"); // 12:00 BST
  const ticks = axisTicks(start, start + 24 * H, 3 * H, autumn);
  assert.ok(ticks.every((t) => hour(t) % 3 === 0), ticks.map(hour).join(","));
  assert.equal(new Set(ticks).size, ticks.length);
});

test("without a change the ticks are evenly spaced", () => {
  const start = Date.parse("2026-06-01T00:30:00Z");
  const ticks = axisTicks(start, start + 6 * H, H, () => 0);
  assert.deepEqual(
    ticks.map((t) => new Date(t).getUTCHours()),
    [1, 2, 3, 4, 5, 6]
  );
});
