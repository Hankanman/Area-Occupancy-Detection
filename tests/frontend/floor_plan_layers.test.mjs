// The drawn plan's layers (frontend/panel/floor-plan-drawn.js, #927): their
// stacking order, and who is offered an event first.
import assert from "node:assert/strict";
import test from "node:test";

const { traceLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-trace.js");
const { DRAWN_LAYERS, drawnEvent, drawnStates } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-drawn.js");
const { openingsLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-openings.js");
const { openingEditLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-opening-edit.js");
const { placementsLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-placements.js");
const { liveLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-live.js");
const { carriedLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-carried.js");
const { outlineLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-outline.js");
const { roomEditLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-rooms.js");
const { resketchLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-resketch.js");
const { pictureEditLayer, pictureLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-picture.js");
const { osmLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-osm.js");
const { osmMoveLayer } = await import("../../custom_components/area_occupancy/frontend/panel/floor-plan-osm-move.js");

/** A target whose closest() finds `match` for the one selector given. */
const on = (selector, match) => ({ closest: (s) => (s === selector ? match : null) });

/** A stand-in for the element: what it dispatched. */
const element = (more = {}) => {
  const sent = [];
  return { sent, _outlines: false, dispatchEvent: (e) => sent.push([e.type, e.detail]), ...more };
};

test("openings are drawn over the rooms, the editors over them, devices on top", () => {
  // The floor's picture, the house's outline, open ground, walls, rooms, the floor below's walls, then what's on the walls.
  assert.equal(DRAWN_LAYERS.indexOf(pictureLayer), 0);
  assert.equal(DRAWN_LAYERS.indexOf(osmLayer), 1);
  assert.equal(DRAWN_LAYERS.indexOf(openingsLayer), 6);
  // The room and floor controls take their own keys before the shape editor,
  // a picture being placed takes its presses before any of them, and devices
  // are offered theirs first of all. Using them (#937) is over placing them,
  // and a room being drawn (#942) is over both.
  // Moving the house outline (#948) takes every press on the plan while on.
  assert.deepEqual(DRAWN_LAYERS.slice(-10, -1), [outlineLayer, openingEditLayer, roomEditLayer, resketchLayer, pictureEditLayer, placementsLayer, liveLayer, carriedLayer, osmMoveLayer]);
  assert.equal(DRAWN_LAYERS.at(-1), traceLayer);
});

test("an event goes to the top layer first and stops at the one that takes it", () => {
  const seen = [];
  const lower = { click: () => seen.push("lower") > 0 };
  const upper = { click: () => seen.push("upper") > 0 };
  DRAWN_LAYERS.push(lower, upper);
  try {
    assert.equal(drawnEvent(element(), "click", { target: on() }), true);
    assert.deepEqual(seen, ["upper"]);
  } finally {
    DRAWN_LAYERS.splice(-2);
  }
});

test("a door with a sensor opens its details, by click or by key", () => {
  const event = (more) => ({ target: on(".opening[data-entity]", { dataset: { entity: "binary_sensor.door" } }), ...more });
  const el = element();
  assert.equal(drawnEvent(el, "click", event()), true);
  let prevented = false;
  assert.equal(drawnEvent(el, "key", event({ key: "Enter", preventDefault: () => (prevented = true) })), true);
  assert.ok(prevented);
  assert.deepEqual(el.sent, Array(2).fill(["hass-more-info", { entityId: "binary_sensor.door" }]));
  assert.equal(drawnEvent(el, "key", event({ key: "ArrowUp" })), false);
});

test("the shape editor takes every key and press only while it is on", () => {
  const event = { key: "a", button: 0, target: on() };
  assert.equal(drawnEvent(element(), "key", event), false);
  assert.equal(drawnEvent(element(), "pointerdown", event), false);
  const editing = element({ _outlines: true, _outlineRoom: null });
  assert.equal(drawnEvent(editing, "key", event), true);
  assert.equal(drawnEvent(editing, "pointerdown", event), true);
});

test("a door says whether it is open from its sensor", () => {
  const classes = new Map();
  const attrs = {};
  const door = {
    dataset: { entity: "binary_sensor.door", name: "Door, Hall" },
    classList: { toggle: (name, value) => classes.set(name, value) },
    setAttribute: (name, value) => (attrs[name] = value),
  };
  const el = element({ _hass: { states: { "binary_sensor.door": { state: "on" } } } });
  el.shadowRoot = { querySelectorAll: (s) => (s === ".opening[data-entity]" ? [door] : []) };
  drawnStates(el);
  assert.equal(classes.get("is-open"), true);
  assert.equal(attrs["aria-label"], "Door, Hall: open");
});
