// Zooming the timeline (frontend/panel/timeline.js, #788): a 15-minute range,
// and a window that keeps the moment in view when it zooms.
import assert from "node:assert/strict";
import test from "node:test";

// timeline.js builds a stylesheet on import.
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};

const { RANGES, centredEnd, windowStart, zoomInRange } = await import(
  "../../custom_components/area_occupancy/frontend/panel/timeline.js"
);

const at = (hhmm) => Date.parse(`2026-12-12T${hhmm}:00Z`);

test("ranges run shortest first, from 15 minutes", () => {
  assert.equal(RANGES[0].key, "15m");
  assert.equal(RANGES[0].ms, 15 * 60e3);
  const lengths = RANGES.map((r) => r.ms);
  assert.deepEqual(lengths, [...lengths].sort((a, b) => a - b));
});

test("zooming in steps to the next shorter range, and stops at the shortest", () => {
  assert.equal(zoomInRange("24h"), "6h");
  assert.equal(zoomInRange("6h"), "1h");
  assert.equal(zoomInRange("1h"), "15m");
  assert.equal(zoomInRange("15m"), null);
  assert.equal(zoomInRange("nonsense"), null);
});

test("a zoomed window is centred on the moment, to the minute", () => {
  const now = at("23:00");
  const end = centredEnd(at("16:20") + 20e3, "15m", now);
  assert.equal(end, at("16:28"));
  assert.equal(windowStart("15m", end), at("16:13"));
  // Six hours centred on 10:00 end at 13:00, not now.
  assert.equal(centredEnd(at("10:00"), "6h", now), at("13:00"));
});

test("a centred 24 h window stays 24 h long when it would end on a clock-change midnight", () => {
  // Whatever the zone running the test, a centred window's start is 24 h
  // before its end and the centre within a minute of the moment asked for.
  const now = Date.parse("2027-01-01T00:00:00Z");
  for (let day = 0; day < 365; day += 1) {
    const midnight = new Date(2026, 0, 1 + day).getTime(); // local midnight
    const centre = midnight - 12 * 3600e3;
    const end = centredEnd(centre, "24h", now);
    const start = windowStart("24h", end);
    assert.equal(end - start, 24 * 3600e3, new Date(midnight).toString());
    assert.ok(Math.abs((start + end) / 2 - centre) <= 60e3);
  }
});

test("off a clock-change midnight, the end minute is chosen by its midpoint", () => {
  // CodeRabbit's case (#829): centred on 11:59:30 the day before a clock
  // change, the rounded end is midnight. 23:59 keeps the midpoint 30 s off,
  // 00:01 would put it 90 s off.
  const now = Date.parse("2027-01-01T00:00:00Z");
  for (let day = 0; day < 365; day += 1) {
    const midnight = new Date(2026, 0, 1 + day).getTime();
    const centre = midnight - 12 * 3600e3 - 30e3;
    const end = centredEnd(centre, "24h", now);
    const mid = (windowStart("24h", end) + end) / 2;
    assert.ok(Math.abs(mid - centre) <= 30e3, new Date(midnight).toString());
  }
});

test("a window that would reach now is the live one", () => {
  const now = at("23:00");
  assert.equal(centredEnd(at("22:55"), "15m", now), null);
  assert.equal(centredEnd(at("22:00"), "6h", now), null);
});
