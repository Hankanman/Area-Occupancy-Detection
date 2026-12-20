// What the timeline shades as active (frontend/panel/timeline.js): a door or
// window binary sensor records on/off, but AOD's active states for it are
// open/closed, so on reads as open the way utils.map_binary_state_to_semantic
// reads it.
import assert from "node:assert/strict";
import test from "node:test";

// timeline.js builds a stylesheet on import.
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};

const { buildModel, readout } = await import(
  "../../custom_components/area_occupancy/frontend/panel/timeline.js"
);

const now = Date.parse("2026-12-16T12:00:00Z");
const sec = (hhmm) => Date.parse(`2026-12-16T${hhmm}:00Z`) / 1000;

function series(sensor, rows) {
  const detail = { probability_entity_id: "sensor.p", sensors: [sensor] };
  const model = buildModel({ [sensor.entity_id]: rows }, detail, "1h", now);
  return model.series[0];
}

const door = {
  entity_id: "binary_sensor.office_door_contact",
  name: "Office door",
  input_type: "door",
  active_states: ["open"],
};

test("a door binary sensor is shaded while on (open)", () => {
  const s = series(door, [
    { s: "off", lu: sec("11:00") },
    { s: "on", lu: sec("11:20") },
    { s: "off", lu: sec("11:30") },
  ]);
  assert.deepEqual(
    s.segments.map((r) => [r.from, r.to]),
    [[sec("11:20") * 1000, sec("11:30") * 1000]],
  );
  assert.equal(readout(s, "on"), "active");
  assert.equal(readout(s, "off"), "off");
});

test("a door whose active state is closed is shaded while off", () => {
  const s = series({ ...door, active_states: ["closed"] }, [
    { s: "on", lu: sec("11:00") },
    { s: "off", lu: sec("11:40") },
  ]);
  assert.deepEqual(
    s.segments.map((r) => [r.from, r.to]),
    [[sec("11:40") * 1000, now]],
  );
});

test("a cover used as a door keeps its own open/closed states", () => {
  const s = series({ ...door, entity_id: "cover.garage" }, [
    { s: "closed", lu: sec("11:00") },
    { s: "open", lu: sec("11:10") },
    { s: "closing", lu: sec("11:50") },
  ]);
  assert.deepEqual(
    s.segments.map((r) => [r.from, r.to]),
    [[sec("11:10") * 1000, sec("11:50") * 1000]],
  );
});

test("sensors without open/closed active states are not remapped", () => {
  const s = series(
    { entity_id: "binary_sensor.motion", name: "Motion", input_type: "motion", active_states: ["on"] },
    [
      { s: "off", lu: sec("11:00") },
      { s: "on", lu: sec("11:15") },
      { s: "off", lu: sec("11:25") },
    ],
  );
  assert.deepEqual(
    s.segments.map((r) => [r.from, r.to]),
    [[sec("11:15") * 1000, sec("11:25") * 1000]],
  );
});
