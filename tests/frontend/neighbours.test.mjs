// The neighbouring rooms' strips under an area's timeline (#838,
// frontend/panel/neighbours.js): which rooms are drawn, what each strip says
// was occupied, clear or unknown, and that they share the graph's window.
import assert from "node:assert/strict";
import test from "node:test";

// The modules build stylesheets on import.
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};

const { neighbourHtml, neighbourRequest, neighbourRooms, roomRuns, roomSummary } = await import(
  "../../custom_components/area_occupancy/frontend/panel/neighbours.js"
);
const { windowStart } = await import("../../custom_components/area_occupancy/frontend/panel/timeline.js");

const end = Date.parse("2026-12-16T12:00:00Z");
const start = end - 3600e3;
const ms = (hhmm) => Date.parse(`2026-12-16T${hhmm}:00Z`);
const row = (hhmm, s) => ({ lu: ms(hhmm) / 1000, s });
const model = { start, end };

const areas = [
  { area_name: "Office", occupancy_entity_id: "binary_sensor.office" },
  { area_name: "Hall", occupancy_entity_id: "binary_sensor.hall" },
  { area_name: "Attic", occupancy_entity_id: null },
];
const detail = {
  area_name: "Office",
  adjacency: { neighbours: ["Hall", "removed_area_id", "Attic", "Office", "Hall"] },
};
const rooms = neighbourRooms(detail, areas);

test("only configured rooms that still exist, once each, in name order", () => {
  assert.deepEqual(rooms, [
    { name: "Attic", entity_id: null },
    { name: "Hall", entity_id: "binary_sensor.hall" },
  ]);
  assert.deepEqual(neighbourRooms({ area_name: "Office", adjacency: { neighbours: [] } }, areas), []);
  assert.deepEqual(neighbourRooms({ area_name: "Office" }, undefined), []);
});

test("the history asked for covers the graph's own window", () => {
  const request = neighbourRequest(rooms, "1h", end);
  assert.deepEqual(request.entity_ids, ["binary_sensor.hall"]);
  assert.equal(request.start_time, new Date(windowStart("1h", end)).toISOString());
  assert.equal(request.end_time, new Date(end).toISOString());
  assert.equal(neighbourRequest([rooms[0]], "1h", end), null);
});

test("a window is covered by occupied, clear and no-data runs", () => {
  const runs = roomRuns(
    [row("11:10", "off"), row("11:20", "on"), row("11:30", "unavailable"), row("11:40", "off")],
    start,
    end
  );
  assert.deepEqual(
    runs.map((r) => [r.from, r.to, r.kind]),
    [
      [start, ms("11:10"), "none"],
      [ms("11:10"), ms("11:20"), "clear"],
      [ms("11:20"), ms("11:30"), "occupied"],
      [ms("11:30"), ms("11:40"), "none"],
      [ms("11:40"), end, "clear"],
    ]
  );
  assert.deepEqual(roomRuns([], start, end), [{ from: start, to: end, kind: "none" }]);
  assert.deepEqual(roomRuns(undefined, start, end), [{ from: start, to: end, kind: "none" }]);
});

test("history held after a failed refresh stops where it was fetched", () => {
  const runs = roomRuns([row("10:00", "on"), row("11:50", "off")], start, end, ms("11:30"));
  assert.deepEqual(
    runs.map((r) => [r.from, r.to, r.kind]),
    [
      [start, ms("11:30"), "occupied"],
      [ms("11:30"), end, "none"],
    ]
  );
});

test("the summary tells occupied, clear and no data apart", () => {
  const say = (rows) => roomSummary("Hall", roomRuns(rows, start, end), "en-GB");
  assert.match(say([row("10:00", "off"), row("11:20", "on"), row("11:30", "off")]), /occupied for 10 min in all: .*20.* to .*30/);
  assert.equal(say([row("10:00", "off")]), "Hall: clear throughout.");
  assert.equal(say([]), "Hall: no data for this period.");
  assert.equal(say([row("11:30", "off")]), "Hall: not occupied in what was recorded. No data for 30 min.");
  const often = [];
  for (let m = 0; m < 14; m++) often.push(row(`11:${String(m).padStart(2, "0")}`, m % 2 ? "off" : "on"));
  assert.match(say(often), /2 earlier, then /);
});

test("no neighbours, no section", () => {
  assert.equal(neighbourHtml([], null, model, "1h"), "");
});

test("strips are placed on the graph's time axis and names open the room", () => {
  const history = { "binary_sensor.hall": [row("10:00", "off"), row("11:15", "on"), row("11:45", "off")] };
  const html = neighbourHtml(rooms, { history, at: end, error: null }, model, "1h", end);
  assert.match(html, /data-neighbour-area="Hall"/);
  assert.match(html, /neighbour-run occupied" title="Occupied [^"]*"\s+style="inset-inline-start: 25\.000%; width: max\(1px, 50\.000%\)"/);
  // The room with no occupancy sensor is all "no data".
  assert.match(html, /neighbour-run none"[^>]*\s+style="inset-inline-start: 0\.000%; width: max\(1px, 100\.000%\)"/);
});

test("loading and failure are not shown as clear", () => {
  const waiting = neighbourHtml([rooms[1]], null, model, "1h");
  assert.match(waiting, /neighbour-strip pending/);
  assert.match(waiting, /Hall: loading/);
  const failed = neighbourHtml([rooms[1]], { history: null, at: 0, error: "<timeout>" }, model, "1h");
  assert.match(failed, /neighbour-strip pending/);
  assert.match(failed, /history not loaded/);
  assert.match(failed, /&lt;timeout&gt;/);
});

test("room names are escaped", () => {
  const html = neighbourHtml([{ name: `<b>"Den"`, entity_id: null }], null, model, "1h");
  assert.ok(!html.includes("<b>"));
  assert.match(html, /data-neighbour-area="&lt;b&gt;&quot;Den&quot;"/);
});
