// Auto setup walks room by room (frontend/panel/auto.js), then reviews.
import assert from "node:assert/strict";
import test from "node:test";

// The modules register their sheets as custom elements on import.
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.HTMLElement ??= class {};
globalThis.customElements ??= { get: () => undefined, define: () => {} };

const { additionsByArea, chosen, pages } = await import("../../custom_components/area_occupancy/frontend/panel/auto.js");

const found = {
  new_areas: [
    { area_id: "home", name: "Home", purpose: "social", sensors: { motion_sensors: ["binary_sensor.phone"] } },
    { area_id: "den", name: "Den", purpose: "social", sensors: { motion_sensors: ["binary_sensor.den"] } },
  ],
  additions: [
    { entity_id: "binary_sensor.bath_door", area_id: "bath", area_name: "Bathroom", label: "Doors", reason: "area" },
    { entity_id: "binary_sensor.bath_motion", area_id: "bath", area_name: "Bathroom", label: "Motion", reason: "area" },
    { entity_id: "binary_sensor.garage_door", area_id: "garage", area_name: "Garage", label: "Doors", reason: "name" },
  ],
};

test("one page per new room, then the existing rooms, then a review", () => {
  assert.deepEqual(pages(found), [
    { kind: "room", area_id: "home" },
    { kind: "room", area_id: "den" },
    { kind: "additions" },
    { kind: "review" },
  ]);
});

test("no sensors for existing rooms means no page for them", () => {
  assert.deepEqual(pages({ new_areas: found.new_areas, additions: [] }).map((p) => p.kind), ["room", "room", "review"]);
  assert.deepEqual(pages({ new_areas: [], additions: found.additions }).map((p) => p.kind), ["additions", "review"]);
});

test("sensors for existing rooms are grouped by room", () => {
  const groups = additionsByArea(found.additions);
  assert.deepEqual(groups.map((g) => [g.name, g.items.length]), [["Bathroom", 2], ["Garage", 1]]);
});

test("the review shows only what is ticked", () => {
  const ticked = {
    areas: new Set(["den"]),
    additions: new Set(["binary_sensor.garage_door"]),
    purposes: { den: "working" },
  };
  const plan = chosen(found, ticked);
  assert.deepEqual(plan.areas.map((a) => [a.area_id, a.purpose]), [["den", "working"]]);
  assert.deepEqual(plan.additions.map((a) => a.entity_id), ["binary_sensor.garage_door"]);
});

const two = {
  new_areas: [
    { area_id: "den", name: "Den", purpose: "social", sensors: { motion_sensors: ["binary_sensor.a", "binary_sensor.b"], door_sensors: ["binary_sensor.d"] } },
  ],
  additions: [],
};

test("a new room keeps only the sensors left ticked", () => {
  const ticked = { areas: new Set(["den"]), additions: new Set(), purposes: {}, sensors: { den: new Set(["binary_sensor.b"]) } };
  assert.deepEqual(chosen(two, ticked).areas[0].sensors, { motion_sensors: ["binary_sensor.b"] });
});

test("an untouched room keeps every sensor", () => {
  const ticked = { areas: new Set(["den"]), additions: new Set(), purposes: {}, sensors: {} };
  assert.deepEqual(chosen(two, ticked).areas[0].sensors, two.new_areas[0].sensors);
});

test("a room with no motion sensor left is skipped", () => {
  const ticked = { areas: new Set(["den"]), additions: new Set(), purposes: {}, sensors: { den: new Set(["binary_sensor.d"]) } };
  assert.deepEqual(chosen(two, ticked).areas, []);
});
