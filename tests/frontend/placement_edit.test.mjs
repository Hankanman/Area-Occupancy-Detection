// What placing devices needs that isn't drawing
// (frontend/panel/placement-edit.js, #936): places in a room, the tray's list,
// and which entity's icon a device shows.
import assert from "node:assert/strict";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { filterDevices, freeSpots, groupDevices, kindInfo, mainEntity, mm, parseNumber, usualHeight } = await import(`${panel}/placement-edit.js`);
const { contains, edgeDistance } = await import(`${panel}/plan-geometry.js`);
const { isDrawn } = await import(`${panel}/plan-geometry.js`);

const SQUARE = [[0, 0], [4, 0], [4, 4], [0, 4]];
// An L: the top right quarter isn't the room's.
const L_SHAPE = [[0, 0], [2, 0], [2, 2], [4, 2], [4, 4], [0, 4]];

const gaps = (spots) => spots.flatMap((a, i) => spots.slice(i + 1).map((b) => Math.hypot(a[0] - b[0], a[1] - b[1])));

test("the first device in an empty room goes to its middle", () => {
  const [[x, z]] = freeSpots(SQUARE, [], 1);
  assert.ok(Math.hypot(x - 2, z - 2) < 0.2, `${x}, ${z}`);
});

test("places are inside the room, off its walls and apart, L-shaped or not", () => {
  for (const [points, count, apart] of [[SQUARE, 12, 0.7], [L_SHAPE, 9, 0.6], [L_SHAPE, 60, 0.2]]) {
    const spots = freeSpots(points, [], count);
    assert.equal(spots.length, count);
    for (const [x, z] of spots) {
      assert.ok(contains(points, x, z), `${x}, ${z} is outside`);
      assert.ok(edgeDistance(points, x, z) >= 0.07, `${x}, ${z} is on a wall`);
    }
    assert.ok(Math.min(...gaps(spots)) >= apart, `too close: ${Math.min(...gaps(spots))}`);
  }
});

test("places keep clear of what is already there", () => {
  const taken = [[2, 2], [0.5, 0.5]];
  for (const spot of freeSpots(SQUARE, taken, 4)) {
    for (const t of taken) assert.ok(Math.hypot(spot[0] - t[0], spot[1] - t[1]) > 1, `${spot} is on ${t}`);
  }
});

test("a crowd in a tiny room still has no two in one place", () => {
  const wc = [[0, 0], [0.9, 0], [0.9, 1.2], [0, 1.2]];
  const spots = freeSpots(wc, [], 200);
  assert.equal(spots.length, 200);
  assert.equal(new Set(spots.map(String)).size, 200);
  assert.ok(spots.every(([x, z]) => contains(wc, x, z)));
});

const DEVICES = [
  { device_id: "1", name: "Ceiling", area_id: "lounge", kind: "light", manufacturer: "Acme", model: "L1" },
  { device_id: "2", name: "PIR", area_id: "lounge", kind: "motion" },
  { device_id: "3", name: "Spare plug", area_id: null, kind: "other" },
  { device_id: "4", name: "Shed light", area_id: "shed", kind: "light" },
  { device_id: "5", name: "Alcove", area_id: "lounge", kind: "light" },
];
const name = (id) => ({ lounge: "Lounge", shed: "Back shed" })[id] ?? "";

test("the search takes every word, in any of a device's details", () => {
  const ids = (filter) => filterDevices(DEVICES, filter, name).map((d) => d.device_id);
  assert.deepEqual(ids({ search: "acme lounge" }), ["1"]);
  assert.deepEqual(ids({ search: "LIGHT shed" }), ["4"]);
  assert.deepEqual(ids({ kind: "light", search: "lounge" }), ["1", "5"]);
  assert.deepEqual(ids({}), ["1", "2", "3", "4", "5"]);
});

test("the tray lists areas with a room first, no area last, then kind and name", () => {
  const groups = groupDevices(DEVICES, name, (id) => id === "lounge");
  assert.deepEqual(
    groups.map((g) => [g.name, g.onPlan, g.kinds.map((k) => [k.kind, k.devices.map((d) => d.name)])]),
    [
      ["Lounge", true, [["light", ["Alcove", "Ceiling"]], ["motion", ["PIR"]]]],
      ["Back shed", false, [["light", ["Shed light"]]]],
      ["No area", false, [["other", ["Spare plug"]]]],
    ]
  );
});

test("a device shows its main entity for its kind, never a setting", () => {
  const states = {
    "sensor.lux": { attributes: { device_class: "illuminance" } },
    "binary_sensor.tamper": { attributes: { device_class: "tamper" } },
    "binary_sensor.motion": { attributes: { device_class: "motion" } },
    "binary_sensor.config": { attributes: { device_class: "motion" } },
    "light.hall": { attributes: {} },
  };
  const entry = (entity_id, more) => [entity_id, { entity_id, device_id: "d", ...more }];
  const entities = Object.fromEntries([
    entry("binary_sensor.config", { entity_category: "config" }),
    entry("sensor.lux"),
    entry("binary_sensor.tamper"),
    entry("binary_sensor.motion"),
  ]);
  const hass = { states, entities };
  assert.equal(mainEntity(hass, { device_id: "d", kind: "motion" }), "binary_sensor.motion");
  assert.equal(mainEntity(hass, { device_id: "d", kind: "light" }), null);
  // One entity placed is that one, while it has a state.
  assert.equal(mainEntity(hass, { device_id: "d", entity_id: "light.hall", kind: "motion" }), "light.hall");
  assert.equal(mainEntity(hass, { device_id: "d", entity_id: "light.gone", kind: "light" }), null);
});

test("the usual height goes by kind: a light's is the ceiling", () => {
  assert.equal(usualHeight("motion", { height: 3 }), 2.2);
  assert.equal(usualHeight("light", { height: 3 }), 3);
  assert.equal(usualHeight("environment", {}), 1.5);
  assert.equal(usualHeight("camera", { height: 3 }), null);
});

test("a sketch with a device placed is drawn, or the device couldn't be seen", () => {
  const plan = {
    building: { floors: [{ id: "g", rooms: [{ id: "a", area_id: "hall", points: SQUARE }], openings: [] }] },
    areas: [{ area_id: "hall" }],
    rooms: { hall: [0, 0, 400, 400] },
  };
  assert.equal(isDrawn(plan), false);
  assert.equal(isDrawn({ ...plan, placements: [{ id: "p" }] }), true);
});

test("a slanted sliver and a huge room are both quick, and nothing is outside", () => {
  const turn = (points, a) => points.map(([x, z]) => [mm(x * Math.cos(a) - z * Math.sin(a)), mm(x * Math.sin(a) + z * Math.cos(a))]);
  const rect = (w, h) => [[0, 0], [w, 0], [w, h], [0, h]];
  for (const [points, count] of [[turn(rect(12, 0.03), Math.PI / 4), 10], [rect(500, 500), 500], [turn(rect(60, 40), 0.3), 3]]) {
    const start = performance.now();
    const spots = freeSpots(points, [], count);
    assert.ok(performance.now() - start < 1500, `${performance.now() - start} ms`);
    assert.equal(spots.length, count);
    assert.ok(spots.every(([x, z]) => contains(points, x, z) || edgeDistance(points, x, z) < 0.002));
  }
});

test("a number is digits with one point or comma, or nothing", () => {
  assert.deepEqual(["1.5", "1,5", " -90 ", "2", "", ".5", ",5", "5.", "-.5"].map(parseNumber), [1.5, 1.5, -90, 2, null, 0.5, 0.5, 5, -0.5]);
  for (const typed of ["1e3", "--3", "1e", "1,5,0", ".", "-", "abc", "NaN"]) assert.equal(parseNumber(typed), undefined, typed);
});

test("a kind named like an object's own property is just an unknown kind", () => {
  const hass = { states: {}, entities: { a: { device_id: "d", entity_id: "light.a" } } };
  for (const kind of ["constructor", "__proto__", "toString"]) {
    assert.equal(mainEntity(hass, { device_id: "d", kind }), null);
    assert.equal(typeof kindInfo(kind).label, "string");
    assert.equal(usualHeight(kind, {}), null);
  }
});
