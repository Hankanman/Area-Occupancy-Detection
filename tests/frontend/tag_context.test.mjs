// The tag editor's context (frontend/panel/tags.js, #788): snapping a tag's
// ends to detected changes and to other tags' edges, and the clashes the
// backend would refuse.
import assert from "node:assert/strict";
import test from "node:test";

// tags.js builds a stylesheet and defines its editor element on import.
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.HTMLElement ??= class {};
globalThis.customElements ??= { get: () => undefined, define: () => {} };

const {
  clashingTags, contextBandHtml, fromLocalValue, microseconds, msBounds,
  nearbyPoints, nearestPoint, overlapOptions, shortSpan, snapPoints,
} = await import("../../custom_components/area_occupancy/frontend/panel/tags.js");
const { localValue } = await import("../../custom_components/area_occupancy/frontend/panel/format.js");

test("the editor keeps seconds, so a visit of a few seconds can be tagged (#841)", () => {
  const start = Date.parse("2026-12-12T18:00:05Z");
  assert.equal(fromLocalValue(localValue(start)), start);
  assert.match(shortSpan(start, start + 15e3), /:05–\d\d:00:20$/);
  assert.match(shortSpan(start, start + 30 * 60e3), /^\d\d:\d\d–\d\d:\d\d$/);
});

const at = (hhmm) => Date.parse(`2026-12-12T${hhmm}:00Z`);
const iso = (hhmm) => new Date(at(hhmm)).toISOString();
const tag = (id, from, to, extra = {}) => ({
  id,
  start: iso(from),
  end: to === null ? null : iso(to),
  occupied: true,
  activities: [],
  ...extra,
});

test("a time kept to the microsecond snaps a start after it and an end before it", () => {
  const [floor, ceil] = msBounds("2026-12-12T18:00:00.123456+00:00");
  assert.equal(floor, Date.parse("2026-12-12T18:00:00.123Z"));
  assert.equal(ceil, floor + 1);
  // Whole milliseconds (or trailing zeros) need no nudge.
  assert.deepEqual(msBounds("2026-12-12T18:00:00.123000+00:00"), [floor, floor]);
  assert.deepEqual(msBounds("2026-12-12T18:00:00+00:00"), [at("18:00"), at("18:00")]);
});

test("snap points are the suggestions' and tags' edges, one per instant, without the tag being edited", () => {
  const suggestions = [
    { start: iso("18:00"), end: iso("19:00"), occupied: true, activities: ["cooking"] },
    { start: iso("19:00"), end: iso("20:00"), occupied: false, activities: [] },
  ];
  const tags = [tag("a", "20:00", "21:00"), tag("b", "21:30", "22:00")];
  const points = snapPoints(tags, suggestions, "b");
  assert.deepEqual(
    points.map((p) => p.t),
    [at("18:00"), at("19:00"), at("20:00"), at("21:00")]
  );
  // 19:00 is where one suggestion ends and the next starts: both are named.
  const seven = points.find((p) => p.t === at("19:00"));
  assert.equal(seven.what.length, 2);
  assert.match(seven.what.join(" "), /Cooking ends/);
  assert.match(seven.what.join(" "), /Clear starts/);
});

test("edges less than a second apart are one change, keeping a start after both and an end before both", () => {
  const tags = [
    { id: "a", start: iso("16:00"), end: "2026-12-12T16:26:25.720301+00:00", occupied: true },
    { id: "b", start: "2026-12-12T16:26:25.721000+00:00", end: iso("16:40"), occupied: true },
  ];
  const points = snapPoints(tags, []);
  assert.equal(points.length, 3);
  const edge = points[1];
  assert.equal(edge.floor, Date.parse("2026-12-12T16:26:25.720Z"));
  assert.equal(edge.ceil, Date.parse("2026-12-12T16:26:25.721Z"));
  assert.equal(edge.what.length, 2);
});

test("a drag snaps only within the tolerance, to the nearest point", () => {
  const points = snapPoints([], [{ start: iso("18:00"), end: iso("18:30"), occupied: true }]);
  assert.equal(nearestPoint(at("18:02"), points, 5 * 60e3).t, at("18:00"));
  assert.equal(nearestPoint(at("18:27"), points, 5 * 60e3).t, at("18:30"));
  assert.equal(nearestPoint(at("18:10"), points, 5 * 60e3), null);
});

test("nearby points leave out the time itself and come back in time order", () => {
  const points = snapPoints([tag("a", "17:00", "17:30"), tag("b", "18:30", "19:00")], []);
  const near = nearbyPoints(at("18:30"), points, 3600e3, 4);
  assert.deepEqual(near.map((p) => p.t), [at("17:30"), at("19:00")]);
  assert.deepEqual(nearbyPoints(null, points), []);
});

test("clashes follow the backend's overlap rules", () => {
  const tags = [tag("a", "18:00", "19:00"), tag("m", "20:00", "20:00")];
  const ids = (draft) => clashingTags(tags, draft, at("23:00")).map((t) => t.id);
  // Touching ends don't overlap; sharing time does.
  assert.deepEqual(ids({ start: at("19:00"), end: at("19:30") }), []);
  assert.deepEqual(ids({ start: at("18:30"), end: at("19:30") }), ["a"]);
  // A moment overlaps a period it falls strictly inside, not one it touches.
  assert.deepEqual(ids({ start: at("19:30"), end: at("20:30") }), ["m"]);
  assert.deepEqual(ids({ start: at("20:00"), end: at("20:30") }), []);
  // The tag being edited never clashes with itself.
  assert.deepEqual(ids({ tag_id: "a", start: at("18:15"), end: at("18:45") }), []);
  // An open draft may have no tag after it.
  assert.deepEqual(ids({ start: at("19:30"), end: null }), ["m"]);
});

test("an open tag that started earlier is ended by the draft, an open one after it is not", () => {
  const now = at("23:00");
  const earlier = [tag("open", "17:00", null)];
  assert.deepEqual(clashingTags(earlier, { start: at("18:00"), end: at("19:00") }, now), []);
  const later = [tag("open", "20:00", null)];
  assert.deepEqual(
    clashingTags(later, { start: at("18:00"), end: at("21:00") }, now).map((t) => t.id),
    ["open"]
  );
  assert.deepEqual(clashingTags(later, { start: at("18:00"), end: at("20:00") }, now), []);
});

test("clashes are judged at the backend's microsecond precision", () => {
  const tags = [{ id: "a", start: iso("17:00"), end: "2026-12-12T18:00:00.000456+00:00", occupied: true }];
  const now = at("23:00");
  // A draft typed at 18:00:00.000 starts inside the tag's last 456 µs.
  assert.deepEqual(clashingTags(tags, { start: at("18:00"), end: at("18:30") }, now).map((t) => t.id), ["a"]);
  // Snapped to the millisecond after, or saved at the tag's own time (an
  // untouched suggestion), it only touches.
  assert.deepEqual(clashingTags(tags, { start: at("18:00") + 1, end: at("18:30") }, now), []);
  assert.deepEqual(
    clashingTags(tags, { start: at("18:00"), startIso: "2026-12-12T18:00:00.000456+00:00", end: at("18:30") }, now),
    []
  );
  assert.equal(microseconds("2026-12-12T18:00:00.000456+00:00"), at("18:00") * 1000 + 456);
});

test("a snap point is offered while its bound for that end would change the time", () => {
  const points = snapPoints([{ id: "a", start: iso("17:00"), end: "2026-12-12T18:00:00.000456+00:00", occupied: true }], []);
  const edge = points.find((p) => p.floor === at("18:00"));
  // A start at 18:00:00.000 still needs the ceil (.001): offered.
  assert.ok(nearbyPoints(at("18:00"), points, 3600e3, 4, "start").includes(edge));
  // An end at 18:00:00.000 is already at the floor: not offered.
  assert.ok(!nearbyPoints(at("18:00"), points, 3600e3, 4, "end").includes(edge));
});

test("what can be done with a clash follows what the backend allows", () => {
  const closed = [tag("a", "18:00", "19:00")];
  const period = { start: at("18:30"), end: at("19:30"), occupied: true };
  assert.deepEqual(overlapOptions(closed, period), { combine: true, why: "" });
  // Occupied over a clear tag, or a moment: replace only.
  assert.equal(overlapOptions(closed, { ...period, occupied: false }).combine, false);
  assert.equal(overlapOptions(closed, { start: at("18:30"), end: at("18:30"), occupied: true }).combine, false);
  // An open tag in the way, or an open draft: neither.
  assert.equal(overlapOptions([tag("open", "18:00", null)], period), null);
  assert.equal(overlapOptions(closed, { ...period, end: null }), null);
  assert.equal(overlapOptions([], period), null);
});

test("the context band outlines the draft and marks a clashing neighbour", () => {
  const html = contextBandHtml(
    [tag("a", "18:00", "19:00"), tag("far", "08:00", "09:00")],
    { start: at("18:30"), end: at("19:30") },
    at("23:00")
  );
  assert.match(html, /class="ctx-draft"/);
  assert.equal((html.match(/class="ctx-tag /g) || []).length, 1, "a tag far outside the band isn't drawn");
  assert.match(html, /ctx-tag occupied clash/);
  assert.equal(contextBandHtml([], { start: at("19:00"), end: at("18:00") }), "", "no band for an end before the start");
});
