// Sensor coverage on the drawn plan (frontend/panel/floor-plan-coverage.js,
// #938): which devices get a cone, how it's kept, lit, turned and sized.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const panel = "../../custom_components/area_occupancy/frontend/panel";
const cones = await import(`${panel}/floor-plan-coverage.js`);
const { placementsLayer: layer, focusedDevice } = await import(`${panel}/floor-plan-placements.js`);
const { liveLayer } = await import(`${panel}/floor-plan-live.js`);
const { DRAWN_LAYERS } = await import(`${panel}/floor-plan-drawn.js`);

const floor = () => ({ id: "g", rooms: [{ id: "r", points: [[0, 0], [4, 0], [4, 4], [0, 4]] }], openings: [] });
const PIR = { id: "p1", floor_id: "g", x: 2, z: 1, kind: "motion", name: "Hall PIR", rotation: 0, fov: 90, reach: 2, fov_default: false, reach_default: false };
const ORIGIN = { x: -1, z: -1, width: 432, height: 432 };
const ROOM = { id: "r", name: "Hall", label: [2, 2], area: {}, size: 16 };
const view = { floor: { id: "g", rooms: [ROOM] }, px: ([x, z]) => [(x + 1) * 72, (z + 1) * 72], origin: ORIGIN, wall: 0.24, editing: false };

/** A plan element holding these placements, with cones shown while placing. */
const element = (placements = [PIR], more = {}) => {
  const listeners = {};
  const el = {
    sent: [],
    listeners,
    draws: 0,
    devices: true,
    coverage: true,
    holding: null,
    picked: null,
    nodes: [],
    _wall: 0.24,
    _plan: { building: { floors: [floor()] }, placements: placements.map((p) => ({ ...p })) },
    _frames: { g: ORIGIN },
    _renderDrawn: () => (el.draws += 1),
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    setPointerCapture() {},
    addEventListener: (type, fn) => (listeners[type] = fn),
    removeEventListener: (type) => delete listeners[type],
    shadowRoot: {
      activeElement: null,
      querySelectorAll: () => el.nodes,
      querySelector: () => el.plan ?? null,
    },
  };
  return Object.assign(el, more);
};

// metres() reads the plan's box: 72 px a metre, its corner at ORIGIN.
const planNode = () => ({
  dataset: { floor: "g", width: 432 },
  getBoundingClientRect: () => ({ left: 0, top: 0, right: 432, bottom: 432, width: 432 }),
  querySelector: () => null,
});
const screen = (x, z) => ({ clientX: (x + 1) * 72, clientY: (z + 1) * 72, pointerId: 1 });
const up = { pointerId: 1 };

const handleNode = (field, id = "p1") => {
  const node = { dataset: { for: id, handle: field }, focused: false, focus: () => (node.focused = true) };
  node.closest = (selector) => (selector === ".cone-handle" ? node : null);
  return node;
};
const event = (node, more = {}) => ({ target: node, button: 0, pointerId: 1, preventDefault() {}, ...more });
const asked = (el) => el.sent.map(([, detail]) => detail);
const saves = (el) => asked(el).filter((d) => d.do === "save").map((d) => d.placement);
const paths = (html) => [...html.matchAll(/<path class="([^"]*)" data-for="([^"]*)"/g)].map((m) => [m[2], m[1]]);

test("no heading, no cone; one that sees all round needs none", () => {
  const el = element([{ ...PIR, rotation: null }]);
  assert.deepEqual(paths(cones.conesSvg(el, view)), []);
  const round = element([{ ...PIR, rotation: null, fov: 360 }]);
  assert.deepEqual(paths(cones.conesSvg(round, view)), [["p1", "cone"]]);
});

test("only motion, presence and camera devices that are still there have cones", () => {
  const list = ["motion", "presence", "camera", "media"].map((kind) => ({ ...PIR, id: kind, kind }));
  list.push({ ...PIR, id: "gone", orphaned: true }, { ...PIR, id: "off", disabled: true });
  assert.deepEqual(paths(cones.conesSvg(element(list), view)).map(([id]) => id), ["motion", "presence", "camera"]);
});

test("an assumed field of view or range is drawn as assumed, and the legend says so", () => {
  const el = element([PIR, { ...PIR, id: "a", fov_default: true }, { ...PIR, id: "b", reach_default: true }]);
  assert.deepEqual(paths(cones.conesSvg(el, view)), [["p1", "cone"], ["a", "cone assumed"], ["b", "cone assumed"]]);
  const legend = cones.coverageLegend(el);
  assert.match(legend, /k-cone"/);
  assert.match(legend, /k-cone assumed/);
  assert.doesNotMatch(legend, /heading not said/);
  assert.match(cones.coverageLegend(element([{ ...PIR, rotation: null }])), /heading not said/);
});

test("the toggle: on while placing, off in the plain view, each remembered", () => {
  const state = { devices: true };
  assert.equal(cones.coverageOn(state), true);
  assert.equal(cones.toggleCoverage(state), false);
  state.devices = false;
  assert.equal(cones.coverageOn(state), false);
  assert.equal(cones.toggleCoverage(state), true);
  state.devices = true;
  assert.equal(cones.coverageOn(state), false);
  state.devices = false;
  assert.equal(cones.coverageOn(state), true);
  const hidden = element([PIR], { coverage: false, picked: "p1" });
  assert.equal(cones.conesSvg(hidden, view), "");
  assert.equal(cones.coverageLegend(hidden), "");
  assert.equal(cones.handlesHtml(hidden, "g"), "");
  assert.equal(cones.conesSvg(element(), { ...view, editing: true }), "");
});

test("ids and names are escaped", () => {
  const el = element([{ ...PIR, id: `a"><b`, name: `<img src=x "y">` }], { picked: `a"><b` });
  const html = cones.conesSvg(el, view) + cones.handlesHtml(el, "g");
  assert.doesNotMatch(html, /<img|<b"|a"></);
  assert.match(html, /data-for="a&quot;&gt;&lt;b"/);
});

test("cones are worked out again only when what they depend on changes", () => {
  const list = Array.from({ length: 150 }, (_, i) => ({ ...PIR, id: `d${i}`, x: 0.5 + (i % 10) * 0.3, rotation: i }));
  const a = floor();
  const first = cones.conesOf(a, 0.24, list);
  assert.equal(first.length, 150);
  // The same floor, and the same floor fetched again: every cone is kept.
  for (const next of [cones.conesOf(a, 0.24, list), cones.conesOf(floor(), 0.24, list)]) {
    assert.equal(next.every((c, i) => c.points === first[i].points), true);
  }
  const turned = cones.conesOf(a, 0.24, list.map((p) => (p.id === "d3" ? { ...p, rotation: 200 } : p)));
  assert.deepEqual(turned.filter((c, i) => c.points !== first[i].points).map((c) => c.placement.id), ["d3"]);
  const walled = { ...floor(), walls: [{ id: "w", a: [0, 2], b: [4, 2] }] };
  const cut = cones.conesOf(walled, 0.24, list);
  assert.equal(cut.some((c, i) => c.points === turned[i].points), false);
});

test("a state change only changes classes, and unavailable is neither", () => {
  const classes = new Set(["cone"]);
  const node = { dataset: { for: "p1" }, classList: { toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)) } };
  const el = element([{ ...PIR, entity_id: "binary_sensor.pir" }], { nodes: [node] });
  const before = cones.conesOf(el._plan.building.floors[0], 0.24, el._plan.placements)[0].points;
  const set = (state) => {
    el._hass = { states: { "binary_sensor.pir": { state, attributes: {} } } };
    cones.coneStates(el);
    return [...classes].sort().join(" ");
  };
  assert.equal(set("on"), "active cone");
  assert.equal(set("off"), "cone");
  assert.equal(set("unavailable"), "cone unknown");
  assert.equal(set("unknown"), "cone unknown");
  assert.equal(el.draws, 0);
  assert.equal(cones.conesOf(el._plan.building.floors[0], 0.24, el._plan.placements)[0].points, before);
});

test("a camera lights by its motion sensor if it has one, else while recording", () => {
  const camera = { ...PIR, kind: "camera", device_id: "c", entity_id: null };
  const hass = (ids) => ({
    entities: Object.fromEntries(Object.keys(ids).map((id) => [id, { entity_id: id, device_id: "c" }])),
    states: ids,
  });
  const motion = { state: "on", attributes: { device_class: "motion" } };
  assert.equal(cones.activity(hass({ "binary_sensor.cam": motion, "camera.cam": { state: "idle", attributes: {} } }), camera), "active");
  assert.equal(cones.activity(hass({ "camera.cam": { state: "recording", attributes: {} } }), camera), "active");
  assert.equal(cones.activity(hass({ "camera.cam": { state: "idle", attributes: {} } }), camera), "idle");
  assert.equal(cones.activity(hass({}), camera), "unknown");
});

test("which handles there are", () => {
  const fields = (p) => cones.handleSpots({ ...PIR, ...p }, ORIGIN).map((s) => s.field);
  assert.deepEqual(fields({}), ["rotation", "fov", "reach"]);
  assert.deepEqual(fields({ rotation: null }), ["rotation"]);
  assert.deepEqual(fields({ rotation: null, fov: 360 }), ["reach"]);
  assert.deepEqual(fields({ kind: "door" }), []);
  // Only for the picked device, while placing, and not one being held.
  assert.equal(cones.handlesHtml(element(), "g"), "");
  assert.equal(cones.handlesHtml(element([PIR], { picked: "p1", devices: false }), "g"), "");
  assert.equal(cones.handlesHtml(element([PIR], { picked: "p1", holding: {} }), "g"), "");
  const unsaid = cones.handlesHtml(element([{ ...PIR, rotation: null }], { picked: "p1" }), "g");
  assert.match(unsaid, /cone-handle unsaid/);
  assert.match(unsaid, /aria-valuetext="not said"/);
  assert.doesNotMatch(unsaid, /aria-valuenow/);
});

test("limits are the bar's", () => {
  assert.equal(cones.limited("rotation", -90), 270);
  assert.equal(cones.limited("rotation", 360), 0);
  assert.equal(cones.limited("fov", 3), 10);
  assert.equal(cones.limited("fov", 400), 360);
  assert.equal(cones.limited("reach", 0.1), 0.5);
  assert.equal(cones.limited("reach", 80), 50);
});

test("what each handle's drag says", () => {
  // Heading: where the pointer is from the device; 90 is left.
  assert.equal(cones.draggedValue(PIR, "rotation", [2, 2], [1, 1]), 90);
  assert.equal(cones.draggedValue(PIR, "rotation", [2, 2], [3, 1]), 270);
  assert.equal(cones.draggedValue(PIR, "rotation", [2, 2], [2, 1]), undefined);
  // Field of view and range: by how far the pointer moved, not where it is.
  assert.equal(cones.draggedValue(PIR, "fov", [1, 2], [1, 1]), 180);
  assert.equal(cones.draggedValue(PIR, "reach", [2, 2.5], [2, 3]), 2.5);
});

const drag = (field, to, more = {}) => {
  const el = element([{ ...PIR, ...more }], { picked: "p1", plan: planNode() });
  const node = handleNode(field);
  cones.conePointerDown(el, event(node, screen(2, 2)));
  el.listeners.pointermove(screen(...to));
  return { el, node };
};

test("each handle saves its own field, once, on release", () => {
  for (const [field, to, value] of [["rotation", [1, 1], 90], ["fov", [3, 2], 180], ["reach", [2, 3.5], 3.5]]) {
    const { el, node } = drag(field, to);
    assert.equal(node.focused, true);
    el.listeners.pointermove(screen(...to));
    assert.deepEqual(saves(el), [], "nothing is saved while dragging");
    assert.deepEqual(asked(el).at(-1), { do: "preview", id: "p1", field, value });
    el.listeners.pointerup(up);
    assert.deepEqual(saves(el), [{ id: "p1", [field]: value }]);
  }
});

test("a press that goes nowhere saves nothing", () => {
  const el = element([PIR], { picked: "p1", plan: planNode() });
  cones.conePointerDown(el, event(handleNode("reach"), screen(2, 3)));
  el.listeners.pointerup(up);
  assert.deepEqual(asked(el), []);
});

test("cancelled (Escape, a second finger), the drag saves nothing and the box goes back", () => {
  const { el } = drag("fov", [3, 2], { fov_default: true });
  el._cancelDrag();
  assert.deepEqual(saves(el), []);
  assert.deepEqual(asked(el).at(-1), { do: "preview", id: "p1", field: "fov", value: null });
  assert.equal(el._drafts.at.has("p1"), false);

  let escape = null;
  globalThis.addEventListener = (type, fn) => (escape = fn);
  globalThis.removeEventListener = () => {};
  try {
    const second = drag("rotation", [1, 1]).el;
    escape({ key: "Escape", preventDefault() {}, stopPropagation() {} });
    assert.deepEqual(saves(second), []);
    assert.deepEqual(asked(second).at(-1), { do: "preview", id: "p1", field: "rotation", value: 0 });
  } finally {
    delete globalThis.addEventListener;
    delete globalThis.removeEventListener;
  }
});

test("arrow keys turn and size, finer with Shift", () => {
  const press = (field, key, more = {}, shiftKey = false) => {
    const el = element([{ ...PIR, ...more }]);
    assert.equal(cones.coneKey(el, event(handleNode(field), { key, shiftKey })), true);
    return saves(el)[0];
  };
  assert.deepEqual(press("rotation", "ArrowRight"), { id: "p1", rotation: 5 });
  assert.deepEqual(press("rotation", "ArrowLeft", {}, true), { id: "p1", rotation: 359 });
  assert.deepEqual(press("fov", "ArrowUp"), { id: "p1", fov: 95 });
  assert.deepEqual(press("reach", "ArrowDown", {}, true), { id: "p1", reach: 1.95 });
  assert.equal(press("reach", "ArrowDown", { reach: 0.5 }), undefined);
  // With no heading, the arrow says the way it points.
  assert.deepEqual(press("rotation", "ArrowLeft", { rotation: null }), { id: "p1", rotation: 90 });
  assert.deepEqual(press("rotation", "ArrowDown", { rotation: null }), { id: "p1", rotation: 0 });
});

test("focus comes back to the handle, and pressing one doesn't put the device down", () => {
  const el = element([PIR], { picked: "p1" });
  el.shadowRoot.activeElement = { dataset: { for: "p1", handle: "fov" } };
  assert.equal(focusedDevice(el), '.cone-handle[data-for="p1"][data-handle="fov"]');
  assert.equal(layer.click(el, event(handleNode("fov"))), true);
  assert.deepEqual(asked(el), []);
});

test("no cone is drawn behind a room's name or figures", () => {
  const html = cones.conesSvg(element(), view);
  const holes = [...html.matchAll(/<rect fill="#000" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="(\d+)"/g)].map((m) => m.slice(1).map(Number));
  // The name, centred on the room's label (216, 216), and the figures under it.
  assert.deepEqual(holes, [[196, 200, 40, 18], [160, 220, 112, 16]]);
  assert.match(html, /<g class="cones" mask="url\(#cone-mask-g\)">/);
  const small = cones.conesSvg(element(), { ...view, floor: { id: "g", rooms: [{ ...ROOM, size: 2 }] } });
  assert.equal(small.match(/fill="#000"/g).length, 1);
});

test("handles only while placing, taps only in the plain view: neither takes the other's press", () => {
  assert.equal(DRAWN_LAYERS.indexOf(liveLayer), DRAWN_LAYERS.indexOf(layer) + 1);
  const icon = { dataset: { device: "p1" } };
  icon.closest = (selector) => (selector === "button.device" ? icon : null);
  const tapped = [];
  const view_ = element([{ ...PIR, entity_id: "binary_sensor.pir" }], {
    devices: false,
    picked: "p1",
    _hass: { states: { "binary_sensor.pir": { state: "on", attributes: {} } } },
    dispatchEvent: (e) => tapped.push(e.type),
  });
  // Plain view, cones shown: the icon's tap is the device's, and there's no handle.
  assert.equal(cones.handlesHtml(view_, "g"), "");
  assert.equal(layer.pointerdown(view_, event(handleNode("fov"))), false);
  assert.equal(layer.click(view_, event(icon)), false);
  assert.equal(layer.key(view_, event(handleNode("fov"), { key: "ArrowUp" })), false);
  assert.equal(liveLayer.click(view_, event(icon)), true);
  assert.deepEqual(tapped, ["hass-more-info"]);
  // Placing: the layer above lets a handle's presses through to it.
  const placing = element([PIR], { picked: "p1" });
  for (const type of ["pointerdown", "click", "contextmenu", "key"]) {
    assert.equal(liveLayer[type](placing, event(handleNode("fov"), { key: "Enter" })), false, type);
    assert.equal(liveLayer[type](placing, event(icon, { key: "Enter" })), false, type);
  }
});

test("a camera that streams is active, as its icon is", () => {
  const hass = { states: { "camera.c": { state: "streaming", attributes: {} } } };
  assert.equal(cones.activity(hass, { ...PIR, kind: "camera", entity_id: "camera.c" }), "active");
});
