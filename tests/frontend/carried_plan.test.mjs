// Carried devices on the floor plan (frontend/panel/floor-plan-carried.js,
// #1076), in a made-up home: who is where, the row in a room, "+N" and the
// line about those with no marker.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (s) => String(s) };
globalThis.localStorage ??= { getItem: () => null, setItem() {} };
const { carriedAway, carriedLayer, carriedNote, carriedNow, carriedSpot, focusedCarried, layoutCarried } = await import(`${panel}/floor-plan-carried.js`);
const { showFloor } = await import(`${panel}/floor-plan-floors.js`);
const { layoutLabels } = await import(`${panel}/floor-plan-labels.js`);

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
    shadowRoot: { querySelector: (s) => (s === ".carried-away" ? note : s.startsWith(".plan") ? plan : null), activeElement: null },
    sent: [],
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    ...more,
  };
  return { el, layer, note, plan };
};

const shown = (layer) => [...layer.innerHTML.matchAll(/data-carried="([^"]*)"/g)].map((m) => m[1]);
const rowAt = (layer) => layer.innerHTML.match(/class="carried-row" style="left:([\d.]+)px;top:([\d.]+)px/).slice(1).map(Number);

test("one owner names the marker, else the device does; no room, no area", () => {
  const rows = [...ROWS, { device_id: "c", name: "Tablet", area_sensor: "sensor.c", people: ["person.kim", "person.alex"] }];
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

/** Nine phones in the kitchen, its list open. */
const crowd = (more = {}) => {
  const rows = Array.from({ length: 9 }, (_, i) => ({ device_id: `d${i}`, name: `Phone number ${i}`, area_sensor: `sensor.${i}`, people: [] }));
  const states = Object.fromEntries(rows.map((r) => [r.area_sensor, at("kitchen")]));
  const made = page(states, rows, more);
  made.states = states;
  layoutCarried(made.el);
  press(made.el, { carriedMore: "g:kitchen" });
  return made;
};

/** A click on a marker or "+N" with `dataset`, or with none, on the bare plan. */
const press = (el, dataset) => {
  const button = dataset && { dataset };
  return carriedLayer.click(el, { target: { closest: (s) => (s === "button.carried" ? button : null) } });
};

const escape = (el) => carriedLayer.key(el, { key: "Escape", preventDefault() {} });

/** A focusable stand-in for a marker, in the list or the row. */
const control = (dataset, inList) => ({ dataset, closest: (s) => (inList && s === ".carried-list" ? {} : null) });

/** The layer's controls by selector, noting which was focused. */
const focusable = (layer, el) => {
  const focused = [];
  layer.contains = () => true;
  layer.querySelector = (s) => (s === ".carried-list" ? null : { focus: () => focused.push(s) });
  const find = el.shadowRoot.querySelector;
  el.shadowRoot.querySelector = (s) => (s.startsWith("[data-carried") ? layer.querySelector(s) : find(s));
  return focused;
};

test("Escape puts focus on the room's +N", () => {
  const { el, layer } = crowd();
  const focused = focusable(layer, el);
  el.shadowRoot.activeElement = control({ carried: "d8" }, true);
  assert.equal(escape(el), true);
  assert.equal(focused.at(-1), '[data-carried-more="g:kitchen"]');
});

test("a redraw keeps focus on the same control, in the list or the row", () => {
  for (const [inList, where] of [[true, ".carried-list"], [false, ".carried-row"]]) {
    const { el, layer, states } = crowd();
    const focused = focusable(layer, el);
    el.shadowRoot.activeElement = control({ carried: "d0" }, inList);
    assert.equal(focusedCarried(el), `${where} [data-carried="d0"]`);
    el._hass = hass({ ...states, "sensor.8": at("garage") });
    layoutCarried(el);
    assert.deepEqual(focused, [`${where} [data-carried="d0"]`]);
  }
  // Focus elsewhere, on another floor's marker say, is left alone.
  const { el, layer, states } = crowd();
  const focused = focusable(layer, el);
  layer.contains = () => false;
  el.shadowRoot.activeElement = control({ carried: "d0" }, false);
  el._hass = hass({ ...states, "sensor.8": at("garage") });
  layoutCarried(el);
  assert.deepEqual(focused, []);
});

test("a redraw, or a whole new plan, keeps the list's scroll", () => {
  const { el, layer, states } = crowd();
  let list = { scrollTop: 90 };
  layer.querySelector = (s) => (s === ".carried-list" ? list : null);
  let html = "";
  // New markup is a new list, at its top.
  Object.defineProperty(layer, "innerHTML", { get: () => html, set: (v) => ([html, list] = [v, { scrollTop: 0 }]) });
  el._hass = hass({ ...states, "sensor.8": at("garage") });
  layoutCarried(el);
  assert.equal(list.scrollTop, 90);
  // The plan refetched: the old list is read before it goes, the new layer is bare.
  const find = el.shadowRoot.querySelector;
  el.shadowRoot.querySelector = (s) => (s === ".carried-list" ? list : find(s));
  carriedLayer.html(el, { floor: { id: "g" } });
  list = null;
  layer._laid = null;
  Object.defineProperty(layer, "innerHTML", { get: () => html, set: (v) => ([html, list] = [v, { scrollTop: 0 }]) });
  layoutCarried(el);
  assert.equal(list.scrollTop, 90);
});

test("the plan's redraw asks for the focused marker back", () => {
  const source = readFileSync(new URL(`${panel}/floor-plan-drawn.js`, import.meta.url), "utf8");
  assert.match(source, /focusedDevice\(el\) \?\? focusedCarried\(el\)/);
});

test("placed devices lie over the markers, names over those, and the list over all", () => {
  const css = readFileSync(new URL(`${panel}/floor-plan-live-styles.js`, import.meta.url), "utf8");
  assert.match(css, /\.plan:has\(\.carried-markers\) :is\(\.devices, svg\.names\) \{ z-index: 1; \}/);
  assert.doesNotMatch(css.match(/\.carried-row \{[^}]*\}/)[0], /z-index/);
  assert.match(css.match(/\.carried-list \{[^}]*\}/)[0], /z-index: 2/);
});

test("someone with two ticked devices has both called by their own names", () => {
  const rows = [ROWS[0], { ...ROWS[1], people: ["person.sam"] }];
  assert.deepEqual(carriedNow(hass({}), rows).map((d) => d.label), ["Sam's phone", "Sam's watch"]);
});

/** The kitchen `width` px wide, with these names in it. */
const narrow = (width, names) => {
  const rows = names.map((name, i) => ({ device_id: `d${i}`, name, area_sensor: `sensor.${i}`, people: [] }));
  const { el, layer } = page(Object.fromEntries(rows.map((r) => [r.area_sensor, at("kitchen")])), rows);
  el._views[0].floor.rooms[0].points = [[0, 0], [width / 100, 0], [width / 100, 4], [0, 4]];
  layoutCarried(el);
  return layer.innerHTML;
};

test("everyone at a narrower cut beats fewer at a wider one; else the most", () => {
  const names = ["Blue rucksack one", "Blue rucksack two"];
  // Two at 130 need 266px; at 100, 206.
  const all = narrow(220, names);
  assert.ok(all.includes('data-carried="d1"') && all.includes("max-width:100px") && !all.includes("carried-more"));
  // Three: none holds all. At 130, one and +2; at 74, two and +1.
  const most = narrow(225, [...names, "Blue rucksack three"]);
  assert.ok(most.includes('data-carried="d1"') && most.includes("max-width:74px") && />\s*\+1<\/button>/.test(most));
});

test("wide characters are counted as such", () => {
  // Eight of them need 130px; at 7px each they'd seem to need 90.
  assert.ok(!narrow(110, ["携帯電話携帯電話"]).includes("max-width:130"));
  assert.ok(narrow(110, ["携帯電話携帯電話"]).includes("max-width:100px"));
  assert.ok(!narrow(110, ["Telefons"]).includes("max-width"));
});

test("the whole row is in the room, not just its corners", () => {
  // A U: two arms and a floor, the notch between them from x 80 to 120.
  const u = [[0, 0], [80, 0], [80, 70], [120, 70], [120, 0], [200, 0], [200, 140], [0, 140]];
  const [x, y] = carriedSpot(u, [100, 40], 160, 28, []);
  assert.ok(y - 14 >= 70, `across the notch at ${x}, ${y}`);
});

test("two rooms' rows don't overlap", () => {
  for (const width of [600, 40]) {
    const { el, layer, plan } = page({ "sensor.a": at("kitchen"), "sensor.b": at("garage") });
    // The same floor space under both, as a garden under a house can be.
    const points = [[0, 0], [width / 100, 0], [width / 100, 4], [0, 4]];
    el._views[0].floor.rooms = ["kitchen", "garage"].map((area, i) => ({ id: "kg"[i], area_id: area, label: [width / 200, 1], size: 24, points }));
    plan.querySelectorAll = () => [];
    layoutCarried(el);
    const [a, b] = [...layer.innerHTML.matchAll(/carried-row" style="left:([\d.]+)px;top:([\d.]+)px/g)].map((m) => m.slice(1).map(Number));
    assert.ok(Math.abs(a[1] - b[1]) >= 28 || Math.abs(a[0] - b[0]) >= 74, `${a} and ${b}`);
  }
});

test("in rooms too small for a marker, each is still on its own room", () => {
  const rows = ["a", "b", "c"].map((id) => ({ device_id: id, name: id, area_sensor: `sensor.${id}`, people: [] }));
  const { el, layer, plan } = page(Object.fromEntries(rows.map((r) => [r.area_sensor, at(r.device_id)])), rows);
  // Three cupboards of 0.5 by 0.5 m in a line, their names under them.
  el._views[0].floor.rooms = ["a", "b", "c"].map((id, i) => ({
    id, area_id: id, label: [i / 2 + 0.25, 0.25], size: 24,
    points: [[i / 2, 0], [i / 2 + 0.5, 0], [i / 2 + 0.5, 0.5], [i / 2, 0.5]],
  }));
  plan.querySelectorAll = () => ["a", "b", "c"].map((id, i) => ({ dataset: { room: id }, _box: { x: i * 50 + 25, y: 25, w: 60, h: 34 } }));
  layoutCarried(el);
  const spots = [...layer.innerHTML.matchAll(/carried-row" style="left:([\d.]+)px;top:([\d.]+)px/g)].map((m) => m.slice(1).map(Number));
  assert.equal(spots.length, 3);
  for (const [i, [x, y]] of spots.entries()) assert.ok(x >= i * 50 && x <= i * 50 + 50 && y >= 0 && y <= 50, `${"abc"[i]} at ${x}, ${y}`);
});

test("focus goes from the list to the row when the list closes itself", () => {
  const { el, layer, states } = crowd();
  const focused = [];
  // Only the row has it now.
  layer.contains = () => true;
  layer.querySelector = (s) => (s.startsWith(".carried-row") ? { focus: () => focused.push(s) } : null);
  el.shadowRoot.activeElement = control({ carried: "d0" }, true);
  el._hass = hass({ ...states, "sensor.8": at("garage") });
  layoutCarried(el);
  assert.deepEqual(focused, ['.carried-row [data-carried="d0"]']);
});

test("switching floor closes the list", () => {
  const { el, layer } = crowd();
  Object.assign(el, { _floors: [{ id: "g" }, { id: "up" }], _floor: "g" });
  el.shadowRoot.querySelectorAll = () => [];
  carriedLayer.html(el, { floor: { id: "g" } });
  showFloor(el, "g");
  assert.ok(layer.innerHTML.includes("carried-list"));
  showFloor(el, "up");
  assert.ok(!layer.innerHTML.includes("carried-list"));
});

test("a list whose room now fits everyone, or has emptied, stays closed", () => {
  for (const now of ["fits", "empty"]) {
    const { el, layer, states } = crowd();
    el._hass = hass(Object.fromEntries(Object.keys(states).map((id, i) => [id, at(now === "fits" && i < 2 ? "kitchen" : "garage")])));
    layoutCarried(el);
    assert.equal(el._carriedOpen, null);
    el._hass = hass(states);
    layoutCarried(el);
    assert.ok(!layer.innerHTML.includes("carried-list"));
  }
});

test("a tap on the bare plan closes the list, one in the list doesn't", () => {
  const { el, layer } = crowd();
  carriedLayer.click(el, { target: { closest: (s) => (s === ".carried-list" ? {} : null) } });
  assert.ok(layer.innerHTML.includes("carried-list"));
  assert.equal(press(el, null), false);
  assert.ok(!layer.innerHTML.includes("carried-list"));
});

test("markers follow the names as they are laid out again, as on a zoom", () => {
  const { el, layer, plan } = page({ "sensor.a": at("kitchen") }, [ROWS[0]]);
  const kitchen = { ...plan.querySelectorAll()[0], querySelector: () => null };
  plan.querySelectorAll = (s) => (s === ".room" ? [kitchen] : []);
  plan.querySelector = (s) => (s === ".carried-markers" ? layer : null);
  el.hasAttribute = () => false;
  carriedLayer.html(el, { floor: { id: "g" } });
  layoutLabels(el);
  const [, first] = rowAt(layer);
  plan.dataset.scale = "2";
  layoutLabels(el);
  const [, zoomed] = rowAt(layer);
  assert.ok(zoomed < first, `${first} then ${zoomed}`);
});

test("nothing is redrawn while nothing has changed", () => {
  const { el, layer } = page({ "sensor.a": at("kitchen") }, [ROWS[0]]);
  layoutCarried(el);
  layer.innerHTML = "as it was";
  layoutCarried(el);
  assert.equal(layer.innerHTML, "as it was");
  el._hass = hass({ "sensor.a": at("garage") });
  layoutCarried(el);
  assert.equal(layer.innerHTML, "");
});

test("an area indoors and out has its markers indoors", () => {
  const { el, layer, plan } = page({ "sensor.a": at("kitchen") }, [ROWS[0]]);
  el._views[0].floor.rooms = [
    { id: "out", area_id: "kitchen", outdoor: true, label: [5, 1], size: 90, points: [[4, 0], [6, 0], [6, 4], [4, 4]] },
    { id: "in", area_id: "kitchen", outdoor: false, label: [1, 1], size: 8, points: [[0, 0], [2, 0], [2, 4], [0, 4]] },
  ];
  plan.querySelectorAll = () => [];
  layoutCarried(el);
  assert.ok(rowAt(layer)[0] < 200);
});

test("the list stays inside the plan, scrolling if it's taller", () => {
  const { el, layer, plan } = crowd();
  // A plan no taller than half the list, the room in its bottom right corner.
  Object.assign(plan.dataset, { width: "600", height: "220" });
  el._views[0].floor.rooms[0].points = [[3, 1], [6, 1], [6, 2.2], [3, 2.2]];
  plan.querySelectorAll = () => [];
  layer._laid = null;
  layoutCarried(el);
  const [, left, top, tall] = layer.innerHTML.match(/carried-list[^>]*style="left:([\d.]+)px;top:([\d.]+)px;max-height:(\d+)px/).map(Number);
  assert.equal(tall, 220);
  assert.equal(top, 110);
  assert.ok(left <= 600 - 75, `${left}`);
});

test("an area's name is escaped in the list's label", () => {
  const { el, layer } = crowd();
  el._hass.areas.kitchen.name = `"><img>`;
  layer._laid = null;
  press(el, { carriedMore: "g:kitchen" });
  press(el, { carriedMore: "g:kitchen" });
  assert.match(layer.innerHTML, /class="carried-list" role="group" aria-label="Carried devices in &quot;&gt;&lt;img&gt;"/);
});
