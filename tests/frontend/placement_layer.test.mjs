// Devices on the drawn plan (frontend/panel/floor-plan-placements.js, #936):
// what each press, drag and key asks the page to do.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const panel = "../../custom_components/area_occupancy/frontend/panel";
const { placementsLayer: layer, planPoint } = await import(`${panel}/floor-plan-placements.js`);

const PIR = { id: "p1", floor_id: "g", x: 1, z: 1, kind: "motion", name: "Hall PIR" };

/** The plan element: two floors drawn at 72 px a metre, one above the other. */
const element = (more = {}) => {
  const listeners = {};
  // Icons sit in their plan's layer; re-attaching one takes its focus, as a browser does.
  const layerOf = () => {
    const devices = {
      append(node) {
        node.parentElement = devices;
        node.focused = false;
      },
    };
    return devices;
  };
  const plan = (floor, top, devices = layerOf()) => ({
    devices,
    querySelector: () => devices,
    dataset: { floor, width: 288 },
    getBoundingClientRect: () => ({ left: 0, right: 288, top, bottom: top + 288, width: 288 }),
    parentElement: { getBoundingClientRect: () => ({ left: 0, right: 288 }) },
  });
  const plans = [plan("g", 0), plan("up", 400)];
  const el = {
    sent: [],
    listeners,
    plans,
    draws: 0,
    devices: true,
    holding: null,
    picked: null,
    _plan: { placements: [{ ...PIR }] },
    _frames: { g: { x: 0, z: 0 }, up: { x: 0, z: 0 } },
    _renderDrawn: () => (el.draws += 1),
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    setPointerCapture() {},
    addEventListener: (type, fn) => (listeners[type] = fn),
    removeEventListener: (type) => delete listeners[type],
    shadowRoot: {
      activeElement: null,
      querySelectorAll: (selector) => (selector === ".plan" ? plans : []),
      querySelector: (selector) => plans.find((p) => selector.includes(`"${p.dataset.floor}"`)) ?? null,
    },
  };
  return Object.assign(el, more);
};

const marker = (el) => ({
  dataset: { device: "p1" },
  style: { left: "72px", top: "72px" },
  classList: { add() {}, toggle() {} },
  setAttribute() {},
  focus() {
    this.focused = true;
  },
  parentElement: el.plans[0].devices,
});

const target = (matches) => ({ closest: (selector) => Object.entries(matches).find(([s]) => selector.split(", ").includes(s))?.[1] ?? null });

const event = (matches, more = {}) => ({
  target: target(matches),
  button: 0,
  pointerId: 1,
  prevented: false,
  preventDefault() {
    this.prevented = true;
  },
  ...more,
});

const asked = (el) => el.sent.map(([, detail]) => detail);
const press = (el, node, x = 72, y = 72) => layer.pointerdown(el, event({ "button.device": node }, { clientX: x, clientY: y }));
const at = (clientX, clientY) => ({ clientX, clientY, pointerId: 1 });
const up = { pointerId: 1 };

test("a press picks a device without redrawing; a jog of a few pixels saves nothing", () => {
  const el = element();
  assert.equal(press(el, marker(el)), true);
  el.listeners.pointermove(at(75, 74));
  el.listeners.pointerup(up);
  assert.deepEqual(asked(el), [{ do: "pick", id: "p1" }]);
  assert.equal(el.draws, 0);
  assert.equal(el._dragging, false);
});

test("a drag saves where the device was dropped, held where it was taken", () => {
  const el = element();
  const node = marker(el);
  press(el, node, 80, 72); // 8 px right of its middle
  el.listeners.pointermove(at(152, 144));
  // Followed without redrawing what the finger is on.
  assert.equal(el.draws, 0);
  assert.equal(node.style.left, "144px");
  el.listeners.pointerup(up);
  assert.deepEqual(asked(el).at(-1), { do: "save", placement: { id: "p1", floor_id: "g", x: 2, z: 2 } });
});

test("a drag let go off every plan puts the device back and saves nothing", () => {
  const el = element();
  const node = marker(el);
  el.plans[0].getBoundingClientRect = () => ({ left: 0, right: 288, top: 0, bottom: 288, width: 288 });
  press(el, node);
  el.listeners.pointermove(at(152, 144));
  el.listeners.pointermove(at(1000, 1000));
  assert.equal(node.style.left, "72px");
  el.listeners.pointerup(up);
  assert.deepEqual(asked(el).filter((d) => d.do !== "pick"), []);
  assert.equal(el.draws, 1);
});

test("over something that covers the plan is off it", () => {
  const el = element();
  el.shadowRoot.elementFromPoint = (x) => (x > 100 ? { closest: () => null } : { closest: () => el.plans[0] });
  assert.equal(planPoint(el, 152, 144), null);
  assert.equal(planPoint(el, 72, 72).floor_id, "g");
});

test("a place is on the floor shown, not on a hidden one lying in the same place", () => {
  const el = element({ _floor: "up" });
  // Hidden first in the page, and scrolled elsewhere.
  el.plans[0].getBoundingClientRect = () => ({ left: 40, right: 328, top: 400, bottom: 688, width: 288 });
  const { floor_id, x, z } = planPoint(el, 72, 472);
  assert.deepEqual({ floor_id, x, z }, { floor_id: "up", x: 1, z: 1 });
});

test("a drag cancelled saves nothing", () => {
  const el = element();
  press(el, marker(el));
  el.listeners.pointermove(at(144, 144));
  el.listeners.pointercancel(up);
  assert.deepEqual(asked(el).filter((d) => d.do !== "pick"), []);
  assert.equal(el._cancelDrag, null);
});

test("the icon is focused before the bar is asked to change", () => {
  const el = element();
  const node = marker(el);
  el.dispatchEvent = (e) => el.sent.push([e.type, { ...e.detail, focused: Boolean(node.focused) }]);
  press(el, node);
  assert.equal(asked(el)[0].focused, true);
});

test("a device on its way is drawn faded until the plan has it", () => {
  const view = { floor: { id: "g" }, px: ([x, z]) => [x * 72, z * 72] };
  const placing = [{ id: "new", device: { kind: "light" }, at: { floor_id: "g", x: 1, z: 2 } }];
  const el = element({ placing });
  assert.match(layer.html(el, view), /class="device pending" style="left:72.0px;top:144.0px"/);
  el._plan = { placements: [{ ...PIR, id: "new" }] };
  assert.doesNotMatch(layer.html(el, view), /pending/);
});

test("arrow keys move a device 5 cm, 1 with Shift; Delete takes it off", () => {
  const el = element();
  const node = marker(el);
  const key = (k, more) => layer.key(el, event({ "button.device": node }, { key: k, ...more }));
  key("ArrowRight");
  // The next press starts from where the last one put it, saved or not.
  key("ArrowRight");
  key("ArrowUp", { shiftKey: true });
  key("Delete");
  assert.deepEqual(asked(el).filter((d) => d.do !== "pick"), [
    { do: "save", placement: { id: "p1", floor_id: "g", x: 1.05, z: 1 } },
    { do: "save", placement: { id: "p1", floor_id: "g", x: 1.1, z: 1 } },
    { do: "save", placement: { id: "p1", floor_id: "g", x: 1.1, z: 0.99 } },
    { do: "delete", id: "p1" },
  ]);
  // A plan fetched again is the truth.
  el._plan = { placements: [{ ...PIR }] };
  el.sent.length = 0;
  el.picked = "p1";
  key("ArrowDown");
  assert.deepEqual(asked(el), [{ do: "save", placement: { id: "p1", floor_id: "g", x: 1, z: 1.05 } }]);
});

test("Enter on the device already picked goes on to its bar, once", () => {
  const el = element();
  const node = marker(el);
  let stopped = 0;
  const enter = (more) => layer.key(el, event({ "button.device": node }, { key: "Enter", preventDefault: () => (stopped += 1), ...more }));
  // Not picked yet: the button's own click picks it.
  assert.equal(enter(), true);
  assert.deepEqual([asked(el), stopped], [[], 0]);
  el.picked = "p1";
  enter();
  enter({ repeat: true });
  assert.deepEqual([asked(el), stopped], [[{ do: "edit" }], 2]);
});

test("a held device goes where the plan is pressed, not where a key is", () => {
  const held = { device_id: "d9" };
  const el = element({ holding: held });
  const click = (more) => layer.click(el, event({ ".plan": el.plans[0] }, more));
  assert.equal(click({ clientX: 108, clientY: 216, detail: 1 }), true);
  click({ clientX: 0, clientY: 0, detail: 0 });
  assert.deepEqual(asked(el), [{ do: "place", device: held, at: { floor_id: "g", x: 1.5, z: 3 } }]);
});

test("a guessed position is marked, until it's moved", () => {
  const view = { floor: { id: "g" }, px: ([x, z]) => [x * 72, z * 72] };
  const el = element({ _plan: { placements: [{ ...PIR, estimated: true }] } });
  assert.match(layer.html(el, view), /class="device estimated"[^]*position guessed/);
  layer.key(el, event({ "button.device": marker(el) }, { key: "ArrowRight" }));
  assert.doesNotMatch(layer.html(el, view), /estimated|guessed/);
});

test("off the editor, the layer leaves every event to the plan beneath", () => {
  const el = element({ devices: false, _outlines: true });
  const node = marker(el);
  assert.equal(press(el, node), false);
  assert.equal(layer.click(el, event({ "button.device": node })), false);
  assert.equal(layer.key(el, event({ "button.device": node }, { key: "Delete" })), false);
  assert.deepEqual(el.sent, []);
});

test("placing devices, a press on a room doesn't leave for its area", () => {
  const el = element();
  assert.equal(layer.click(el, event({ ".plan": el.plans[0] }, { detail: 1 })), true);
  assert.equal(layer.click(el, event({}, { detail: 1 })), false);
});

test("what's gone or disabled says so, and only the user's heading is drawn", () => {
  const view = { floor: { id: "g" }, px: ([x, z]) => [x * 72, z * 72] };
  const el = element({
    _plan: {
      placements: [
        { ...PIR, rotation: null },
        { ...PIR, id: "p2", orphaned: true, rotation: 90 },
        { ...PIR, id: "p3", disabled: true, name: "<img>" },
        { ...PIR, id: "p4", floor_id: "up" },
      ],
    },
  });
  const html = layer.html(el, view);
  assert.equal(html.match(/data-device=/g).length, 3);
  assert.match(html, /Hall PIR, Motion: no longer in Home Assistant/);
  assert.match(html, /&lt;img&gt;, Motion: disabled/);
  assert.doesNotMatch(html, /<img/);
  assert.equal(html.match(/class="facing"/g).length, 1);
  // With no name left, what it was.
  const lost = element({ _plan: { placements: [{ ...PIR, name: null, kind: null, orphaned: true, entity_id: "sensor.old" }] } });
  assert.match(layer.html(lost, view), /aria-label="sensor.old, Unknown kind: no longer/);
  // In the plain view a button to use it (#937); while rooms are edited, neither.
  assert.match(layer.html(element({ devices: false }), view), /<button class="device" type="button"/);
  assert.match(layer.html(element({ devices: false, _outlines: true }), view), /<span class="device" role="img"/);
});

test("a finger on an icon drags it, except when it says where a held device goes", async () => {
  globalThis.CSSStyleSheet ??= class {
    replaceSync() {}
  };
  globalThis.HTMLElement ??= class {
    attachShadow() {
      this.listeners = {};
      return (this.shadowRoot = { addEventListener: (type, fn) => (this.listeners[type] = fn) });
    }
  };
  globalThis.ResizeObserver ??= class {};
  let Plan;
  globalThis.customElements ??= { get: () => undefined, define: (_, cls) => (Plan = cls) };
  await import(`${panel}/floor-plan.js`);
  const el = new Plan();
  const touch = () => {
    let held = false;
    el.listeners.touchstart({ target: { closest: (s) => (s.includes(".device") ? {} : null) }, preventDefault: () => (held = true) });
    return held;
  };
  assert.equal(touch(), false); // reading the plan, a finger scrolls
  el.devices = true;
  assert.equal(touch(), true);
  el.holding = { device_id: "d9" };
  assert.equal(touch(), false);
});
