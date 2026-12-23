// Carried devices on the floor plan (frontend/panel/floor-plan-carried.js,
// #1076), in a made-up home: who is where, the row in a room, "+N" and the
// line about those with no marker.
import assert from "node:assert/strict";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (s) => String(s) };
const { carriedAway, carriedLayer, carriedNote, carriedNow, carriedSpot, layoutCarried } = await import(`${panel}/floor-plan-carried.js`);

const ROWS = [
  { device_id: "a", name: "Sam's phone", area_sensor: "sensor.a", people: ["person.sam"] },
  { device_id: "b", name: "Sam's watch", area_sensor: "sensor.b", people: [] },
];

const at = (area, more = {}) => ({ state: area ? area.toUpperCase() : "unknown", attributes: { area_id: area, ...more } });

const hass = (states) => ({
  areas: { kitchen: { name: "Kitchen" }, garage: { name: "Garage" } },
  states: { "person.sam": { state: "home", attributes: { friendly_name: "Sam" } }, ...states },
});

/** A plan of one 6 x 4 m kitchen at 100 px to the metre, and a study. */
const page = (states, rows = ROWS, more = {}) => {
  const layer = { innerHTML: "", querySelector: () => null };
  const note = { textContent: "" };
  const kitchen = { dataset: { room: "k" }, _box: { x: 300, y: 100, w: 80, h: 34 } };
  const plan = {
    dataset: { width: "600", height: "400", scale: "1" },
    _icons: [],
    querySelector: () => layer,
    querySelectorAll: () => [kitchen],
  };
  const el = {
    _plan: { carried: rows },
    _hass: hass(states),
    _views: [
      {
        floor: { id: "g", openings: [], rooms: [{ id: "k", area_id: "kitchen", label: [3, 1], size: 24, points: [[0, 0], [6, 0], [6, 4], [0, 4]] }] },
        px: ([x, z]) => [x * 100, z * 100],
        wall: 0.1,
      },
    ],
    shadowRoot: { querySelector: (s) => (s === ".carried-away" ? note : plan), activeElement: null },
    sent: [],
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    ...more,
  };
  return { el, layer, note, plan };
};

const shown = (layer) => [...layer.innerHTML.matchAll(/data-carried="([^"]*)"/g)].map((m) => m[1]);
const rowAt = (layer) => layer.innerHTML.match(/class="carried-row" style="left:([\d.]+)px;top:([\d.]+)px/).slice(1).map(Number);

test("one owner names the marker, else the device does; no room, no area", () => {
  const rows = [...ROWS, { device_id: "c", name: "Tablet", area_sensor: "sensor.c", people: ["person.sam", "person.alex"] }];
  const found = carriedNow(hass({ "sensor.a": at("kitchen"), "sensor.b": at("garage"), "sensor.c": at("kitchen") }), rows);
  assert.deepEqual(
    found.map((d) => [d.label, d.areaId, d.area]),
    [
      ["Sam", "kitchen", "Kitchen"],
      ["Sam's watch", "garage", "Garage"],
      ["Tablet", "kitchen", "Kitchen"],
    ]
  );
});

test("a sensor that can't say leaves nothing in the last room", () => {
  for (const state of [undefined, at(null), { state: "unavailable", attributes: { area_id: "kitchen" } }, at("kitchen", { restored: true })]) {
    assert.equal(carriedNow(hass({ "sensor.a": state }), [ROWS[0]])[0].areaId, null);
  }
  assert.equal(carriedNow(hass({}), [{ ...ROWS[0], area_sensor: null }])[0].areaId, null);
});

test("the line says who isn't found and who is off the plan, else nothing", () => {
  const devices = carriedNow(hass({ "sensor.a": at("garage") }), ROWS);
  assert.equal(carriedAway(devices, new Set(["kitchen"])), "Not found: Sam's watch · Not on the plan: Sam's phone (Garage)");
  assert.equal(carriedAway(carriedNow(hass({ "sensor.a": at("kitchen") }), [ROWS[0]]), new Set(["kitchen"])), "");
});

test("a room's devices sit side by side under its name", () => {
  const { el, layer, note } = page({ "sensor.a": at("kitchen"), "sensor.b": at("kitchen") });
  layoutCarried(el);
  assert.deepEqual(shown(layer), ["a", "b"]);
  assert.equal(layer.innerHTML.match(/carried-row/g).length, 1);
  const [x, y] = rowAt(layer);
  assert.equal(x, 300);
  // Below the name's box, which ends at 117.
  assert.ok(y - 14 >= 117 && y < 150, `at ${y}`);
  assert.equal(note.textContent, "");
});

test("the row keeps off devices and doors", () => {
  const { el, layer, plan } = page({ "sensor.a": at("kitchen") }, [ROWS[0]]);
  plan._icons = [{ x: 300, y: 133, r: 18 }];
  layoutCarried(el);
  const [x, y] = rowAt(layer);
  assert.ok(Math.abs(x - 300) >= 40 || Math.abs(y - 133) >= 32, `at ${x}, ${y}`);

  const door = page({ "sensor.a": at("kitchen") }, [ROWS[0]]);
  door.plan.querySelectorAll = () => [{ dataset: { room: "k" }, _box: { x: 300, y: 340, w: 80, h: 34 } }];
  // A wide door in the south wall, swinging in: 1.5 m of floor is its.
  door.el._views[0].floor.openings = [{ id: "d", type: "door", room_id: "k", edge: 2, offset: 3, width: 1.5, swing: "in" }];
  layoutCarried(door.el);
  const [dx, dy] = rowAt(door.layer);
  assert.ok(Math.abs(dx - 300) >= 75 || dy + 14 <= 250, `in the doorway at ${dx}, ${dy}`);
});

test("it follows the sensor without a new plan, and leaves when it can't be placed", () => {
  const { el, layer, note } = page({ "sensor.a": at("kitchen") }, [ROWS[0]]);
  layoutCarried(el);
  assert.deepEqual(shown(layer), ["a"]);
  el._hass = hass({ "sensor.a": at("garage") });
  carriedLayer.states(el);
  assert.deepEqual(shown(layer), []);
  assert.equal(note.textContent, "Not on the plan: Sam's phone (Garage)");
  el._hass = hass({ "sensor.a": at(null) });
  carriedLayer.states(el);
  assert.equal(note.textContent, "Not found: Sam's phone");
});

test("too many to fit: the first ones and +N, with all of them on tap", () => {
  const rows = Array.from({ length: 9 }, (_, i) => ({ device_id: `d${i}`, name: `Phone number ${i}`, area_sensor: `sensor.${i}`, people: [] }));
  const { el, layer } = page(Object.fromEntries(rows.map((r) => [r.area_sensor, at("kitchen")])), rows);
  layoutCarried(el);
  const first = shown(layer);
  assert.ok(first.length > 0 && first.length < 9);
  assert.match(layer.innerHTML, new RegExp(`>\\s*\\+${9 - first.length}</button>`));
  assert.ok(!layer.innerHTML.includes("carried-list"));
  const button = { dataset: { carriedMore: "g:kitchen" } };
  const click = { target: { closest: (s) => (s === "button.carried" ? button : null) } };
  assert.equal(carriedLayer.click(el, click), true);
  assert.equal(shown(layer).length, first.length + 9);
  assert.match(layer.innerHTML, /carried-list[^>]*style="left:[\d.]+px;top:[\d.]+px;max-height:\d+px"/);
  // Escape closes it.
  assert.equal(carriedLayer.key(el, { key: "Escape", preventDefault() {} }), true);
  assert.equal(shown(layer).length, first.length);
});

test("in a narrow room a name is cut before it's left out", () => {
  const rows = [{ ...ROWS[0], people: [], name: "Blue rucksack" }];
  const room = (width) => {
    const { el, layer } = page({ "sensor.a": at("kitchen") }, rows);
    const x = width / 100;
    el._views[0].floor.rooms[0].points = [[0, 0], [x, 0], [x, 4], [0, 4]];
    layoutCarried(el);
    return layer.innerHTML;
  };
  assert.ok(room(200).includes("Blue rucksack</span>") && !room(200).includes("max-width"));
  assert.ok(room(90).includes("Blue rucksack</span>") && room(90).includes("max-width:74px"));
  // No room for any of it: the icon, still labelled.
  assert.ok(!room(60).includes("</span>") && room(60).includes('aria-label="Blue rucksack, in Kitchen"'));
});

test("a tap on a marker opens its Area sensor", () => {
  const { el } = page({});
  const button = { dataset: { carried: "a", entity: "sensor.a" } };
  assert.equal(carriedLayer.click(el, { target: { closest: (s) => (s === "button.carried" ? button : null) } }), true);
  assert.deepEqual(el.sent, [["hass-more-info", { entityId: "sensor.a" }]]);
});

test("every name is escaped", () => {
  const bad = `<img src=x onerror="a()">`;
  const { el, layer } = page({ "sensor.a": at("kitchen") }, [{ ...ROWS[0], name: bad, people: [] }]);
  layoutCarried(el);
  assert.ok(!layer.innerHTML.includes("<img"));
  assert.match(layer.innerHTML, /&lt;img src=x onerror=&quot;/);
});

test("nothing ticked, rooms edited or devices placed: nothing is added", () => {
  for (const more of [{ _plan: {} }, { _outlines: true }, { devices: true }]) {
    const el = { _plan: { carried: ROWS }, ...more };
    assert.equal(carriedLayer.html(el, { floor: { id: "g" } }), "");
    assert.equal(carriedNote(el), "");
  }
  const { el, layer } = page({ "sensor.a": at("kitchen") }, undefined, { _plan: {} });
  layoutCarried(el);
  assert.equal(layer.innerHTML, "");
});

test("a spot is wholly in the room, and there is none in a tiny one", () => {
  const room = [[0, 0], [200, 0], [200, 100], [0, 100]];
  assert.deepEqual(carriedSpot(room, [100, 50], 80, 28, []), [100, 50]);
  const [x, y] = carriedSpot(room, [10, 95], 80, 28, []);
  assert.ok(x >= 40 && y <= 86);
  assert.equal(carriedSpot([[0, 0], [30, 0], [30, 20], [0, 20]], [15, 10], 80, 28, []), null);
});
