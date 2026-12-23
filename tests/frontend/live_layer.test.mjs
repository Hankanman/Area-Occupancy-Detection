// Using devices on the plan (frontend/panel/floor-plan-live.js and
// device-dialog.js, #937): taps, holds, keys, and what never runs.
import assert from "node:assert/strict";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { HOLD_MS, liveLayer: layer } = await import(`${panel}/floor-plan-live.js`);
const { beside, dialogHtml, dialogModel } = await import(`${panel}/device-dialog.js`);

/** Window listeners, as the hold timer uses them. */
const heard = new Map();
globalThis.addEventListener = (type, fn) => heard.set(type, fn);
globalThis.removeEventListener = (type) => heard.delete(type);
globalThis.CSS ??= { escape: (s) => String(s) };

const PLUG = { id: "p", floor_id: "g", device_id: "d", kind: "other", name: "Plug" };

const element = (more = {}) => {
  const calls = [];
  const sent = [];
  const el = {
    calls,
    sent,
    devices: false,
    _outlines: false,
    isConnected: true,
    _plan: { placements: [{ ...PLUG }] },
    _hass: {
      entities: { "switch.plug": { entity_id: "switch.plug", device_id: "d" } },
      states: { "switch.plug": { entity_id: "switch.plug", state: "off", attributes: {} } },
      callService: (...args) => calls.push(args),
    },
    dispatchEvent: (e) => sent.push([e.type, e.detail]),
    shadowRoot: { querySelector: () => null, querySelectorAll: () => [] },
  };
  return Object.assign(el, more);
};

const icon = () => ({ dataset: { device: "p" }, isConnected: true, getBoundingClientRect: () => ({ left: 10, top: 10 }) });

const event = (node, more = {}) => ({
  target: { closest: (s) => (s === "button.device" ? node : null) },
  button: 0,
  isPrimary: true,
  pointerId: 1,
  clientX: 20,
  clientY: 20,
  detail: 1,
  prevented: false,
  preventDefault() {
    this.prevented = true;
  },
  ...more,
});

/** openDialog needs a document: it stops at a plan with no states. */
const opened = (el) => {
  let count = 0;
  const plan = el._plan;
  Object.defineProperty(el, "_plan", {
    get() {
      // Only openDialog looks a placement up without states to act on.
      count += 1;
      return plan;
    },
  });
  return () => count;
};

const TOGGLED = [["switch", "toggle", { entity_id: "switch.plug" }, undefined, false]];
const tick = () => new Promise((resolve) => setImmediate(resolve));

test("a tap runs the default action, and is the icon's alone", async () => {
  const el = element();
  const node = icon();
  assert.equal(layer.pointerdown(el, event(node)), true);
  heard.get("pointerup")({});
  // True: the room beneath isn't opened.
  assert.equal(layer.click(el, event(node)), true);
  await tick();
  assert.deepEqual(el.calls, TOGGLED);
});

test("Home Assistant's refusal is said", async () => {
  const el = element();
  el._hass.callService = () => Promise.reject({ message: "Unauthorized" });
  layer.click(el, event(icon(), { detail: 0 }));
  await tick();
  assert.deepEqual(el.sent, [["hass-notification", { message: "Couldn't control switch.plug: Unauthorized" }]]);
});

test("a hold opens the dialog, and letting go doesn't tap too", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const el = element();
  const node = icon();
  const states = el._hass;
  el._hass = null; // openDialog leaves off here, without a document
  layer.pointerdown(el, event(node));
  t.mock.timers.tick(HOLD_MS);
  el._hass = states;
  assert.equal(el._swallow, true);
  heard.get("pointerup")?.({});
  assert.equal(layer.click(el, event(node)), true);
  assert.deepEqual(el.calls, []);
  // The next tap is a tap again, as is a key after a hold that sent no click.
  el._swallow = true;
  layer.click(el, event(node, { detail: 0 }));
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(el.calls.length, 1);
});

test("a press that drifts, scrolls or gains a second finger neither holds nor taps", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const end of [
    () => heard.get("pointermove")({ pointerId: 1, clientX: 30, clientY: 20 }),
    () => heard.get("pointercancel")({ pointerId: 1 }),
    () => heard.get("wheel")({}),
    () => heard.get("pointerdown")({ pointerId: 2 }),
  ]) {
    const el = element();
    const node = icon();
    layer.pointerdown(el, event(node));
    end();
    assert.equal(heard.size, 0);
    t.mock.timers.tick(HOLD_MS);
    layer.click(el, event(node));
    await Promise.resolve();
    await Promise.resolve();
    assert.deepEqual(el.calls, []);
  }
});

test("another pointer's movement, and letting go in time, leave a tap a tap", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const el = element();
  layer.pointerdown(el, event(icon()));
  heard.get("pointermove")({ pointerId: 9, clientX: 300, clientY: 20 });
  assert.ok(heard.size);
  heard.get("pointerup")({ pointerId: 1 });
  assert.equal(heard.size, 0);
  t.mock.timers.tick(HOLD_MS);
  assert.ok(!el._swallow);
});

test("the secondary button, or a second finger's own press, isn't timed", () => {
  for (const more of [{ button: 2 }, { button: 1 }, { isPrimary: false }]) {
    assert.equal(layer.pointerdown(element(), event(icon(), more)), true);
    assert.equal(heard.size, 0);
  }
});

test("a context menu mid-press, or a redraw, leaves no tap and no dialog behind", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const el = element({ _hass: null });
  layer.pointerdown(el, event(icon()));
  layer.contextmenu(el, event(icon()));
  assert.equal(el._swallow, true);
  assert.equal(heard.size, 0);
  // Redrawn mid-press: the icon pressed is gone.
  const redrawn = element();
  const node = icon();
  const looked = opened(redrawn);
  layer.pointerdown(redrawn, event(node));
  node.isConnected = false;
  t.mock.timers.tick(HOLD_MS);
  assert.equal(looked(), 0);
});

test("an icon is painted again when its state changes, and only then", () => {
  const classes = new Set();
  let writes = 0;
  const attributes = { "aria-label": "Plug, Other" };
  const node = {
    dataset: { device: "p" },
    classList: { toggle: (name, on) => ((writes += 1), on ? classes.add(name) : classes.delete(name)) },
    style: { setProperty() {}, removeProperty() {} },
    querySelector: () => null,
    getAttribute: (k) => attributes[k],
    setAttribute: (k, v) => (attributes[k] = v),
  };
  const el = element({ shadowRoot: { querySelector: () => null, querySelectorAll: () => [node] } });
  const set = (state) => (el._hass = { ...el._hass, states: { "switch.plug": { entity_id: "switch.plug", state, attributes: {} } } });
  layer.states(el);
  assert.equal(classes.has("on"), false);
  set("on");
  layer.states(el);
  assert.equal(classes.has("on"), true);
  assert.equal(attributes["aria-label"], "Plug, Other: on");
  const before = writes;
  el._hass = { ...el._hass, states: { ...el._hass.states } };
  layer.states(el);
  assert.equal(writes, before);
  set("off");
  layer.states(el);
  assert.equal(classes.has("on"), false);
});

test("a jog of a few pixels is still a hold; an icon scrolled from under it isn't", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const el = element({ _hass: null });
  let top = 10;
  const node = { ...icon(), getBoundingClientRect: () => ({ left: 10, top }) };
  layer.pointerdown(el, event(node));
  heard.get("pointermove")({ pointerId: 1, clientX: 24, clientY: 23 });
  t.mock.timers.tick(HOLD_MS);
  assert.equal(el._swallow, true);
  const looked = opened(el);
  layer.pointerdown(el, event(node));
  top = 60;
  t.mock.timers.tick(HOLD_MS);
  assert.equal(looked(), 0, "not held");
  assert.equal(el._swallow, true, "nor tapped");
});

test("nothing runs while rooms are edited or devices placed", () => {
  for (const mode of [{ devices: true }, { _outlines: true }]) {
    const el = element(mode);
    const node = icon();
    for (const [type, more] of [
      ["pointerdown", {}],
      ["click", {}],
      ["contextmenu", {}],
      ["key", { key: "Enter", shiftKey: true }],
    ]) {
      const e = event(node, more);
      assert.equal(layer[type](el, e), false, type);
      assert.equal(e.prevented, false, type);
    }
    assert.deepEqual([el.calls, el.sent, heard.size], [[], [], 0]);
  }
});

test("Shift+Enter, the menu key and a right-click open the dialog; Enter is the button's click", () => {
  for (const [type, more] of [
    ["key", { key: "Enter", shiftKey: true }],
    ["key", { key: "ContextMenu" }],
    ["contextmenu", {}],
  ]) {
    const el = element({ _hass: null });
    const looked = opened(el);
    const e = event(icon(), more);
    assert.equal(layer[type](el, e), true);
    assert.equal(e.prevented, true);
    assert.equal(looked(), 0, "no states, so nothing to show");
    assert.deepEqual(el.calls, []);
  }
  const enter = event(icon(), { key: "Enter" });
  assert.equal(layer.key(element(), enter), true);
  assert.equal(enter.prevented, false);
  const held = event(icon(), { key: "Enter", repeat: true });
  layer.key(element(), held);
  assert.equal(held.prevented, true);
});

test("the dialog lists what there is, config and diagnostic apart, escaped", () => {
  const hass = element()._hass;
  hass.devices = { d: { name: "Plug" } };
  const add = (id, entry, name) => {
    hass.entities[id] = { entity_id: id, device_id: "d", ...entry };
    hass.states[id] = { entity_id: id, state: "off", attributes: { friendly_name: name } };
  };
  add("switch.plug", {}, "Plug <b>");
  add("media_player.plug", {}, "Plug speaker");
  add("number.delay", { entity_category: "config" }, "Plug delay");
  add("sensor.rssi", { entity_category: "diagnostic" }, "Plug signal");
  add("lock.plug", {}, "Plug lock");
  const model = dialogModel(hass, PLUG);
  assert.deepEqual(
    model.groups.map((g) => [g.title, g.rows.map((r) => r.id)]),
    [
      ["", ["switch.plug", "media_player.plug", "lock.plug"]],
      ["Configuration", ["number.delay"]],
      ["Diagnostic", ["sensor.rssi"]],
    ]
  );
  const html = dialogHtml(model);
  assert.match(html, /&lt;b&gt;/);
  assert.doesNotMatch(html, /<b>/);
  assert.equal(html.match(/<ha-switch/g).length, 1, "only the switch is switched");
  assert.match(html, /data-play="media_player.plug"/);
  assert.doesNotMatch(html, /data-(toggle|play)="lock/);
});

test("a device that's gone, or disabled, says so", () => {
  const hass = { ...element()._hass, devices: {} };
  assert.match(dialogModel(hass, PLUG).message, /no longer in Home Assistant/);
  assert.match(dialogModel(hass, { ...PLUG, device_id: null, orphaned: true }).message, /no longer/);
  hass.devices = { d: {} };
  hass.entities = { "switch.plug": { entity_id: "switch.plug", device_id: "d" } };
  const off = dialogModel(hass, { ...PLUG, disabled: true });
  assert.match(off.message, /disabled/);
  assert.deepEqual(off.groups, []);
});

test("the dialog goes beside the icon, never over it when there's room", () => {
  const size = { width: 340, height: 300 };
  const view = { width: 1920, height: 1080 };
  const at = (left, top) => ({ left, top, right: left + 32, bottom: top + 32 });
  const clear = (anchor, spot, s, v) => {
    const height = Math.min(s.height, spot.maxHeight);
    const over =
      spot.left < anchor.right && spot.left + s.width > anchor.left && spot.top < anchor.bottom && spot.top + height > anchor.top;
    assert.equal(over, false, JSON.stringify({ anchor, spot }));
    assert.ok(spot.left >= 0 && spot.left + s.width <= v.width && spot.top >= 0 && spot.top + height <= v.height);
  };
  for (const [x, y] of [[100, 100], [1880, 100], [100, 1040], [1880, 1040], [960, 540]]) {
    clear(at(x, y), beside(at(x, y), size, view), size, view);
  }
  // A phone: no room at the sides, so below or above, shortened to fit.
  const phone = { width: 390, height: 844 };
  const tall = { width: 340, height: 700 };
  for (const [x, y] of [[20, 60], [340, 420], [180, 780]]) clear(at(x, y), beside(at(x, y), tall, phone), tall, phone);
});
