// What the Bermuda guide changes (#1109): the device choice through Bermuda's
// options flow, and its distance sensors in the entity registry.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
const node = () => ({
  innerHTML: "",
  textContent: "",
  attrs: new Set(),
  setAttribute() {},
  removeAttribute() {},
  toggleAttribute() {},
  focus() {},
});
globalThis.HTMLElement = class {
  sent = [];
  attachShadow() {
    const parts = new Map();
    this.shadowRoot = {
      addEventListener() {},
      querySelectorAll: () => [],
      querySelector: (selector) => parts.get(selector) ?? parts.set(selector, node()).get(selector),
    };
  }
  addEventListener(type, handler) {
    (this.handlers ??= {})[type] = handler;
  }
  dispatchEvent(event) {
    this.sent.push(event.type);
  }
};
const defined = new Map();
globalThis.customElements = { get: (tag) => defined.get(tag), define: (tag, type) => defined.set(tag, type) };

const panel = "../../custom_components/area_occupancy/frontend/panel";
const actions = await import(`${panel}/bermuda-actions.js`);
const { STEPS } = await import(`${panel}/bermuda-steps.js`);
await import(`${panel}/bermuda-guide.js`);

const OPTIONS = [
  { value: "AA:01", label: "[AA:01] Bulb <1>" },
  { value: "AA:02", label: "[AA:02] Watch (Random MAC)" },
  { value: "AA:03", label: "[AA:03] (saved)" },
];
const form = (changed = {}) => ({
  type: "form",
  step_id: "selectdevices",
  data_schema: [
    { name: "configured_devices", default: ["aa:03"], selector: { select: { multiple: true, options: OPTIONS } }, ...changed },
  ],
});
const MENU = { type: "menu", flow_id: "f1", menu_options: { selectdevices: "Select Devices" } };

/** A Home Assistant that answers the flow with these, and notes every call. */
const fake = ({ menu = MENU, choose = form(), save = { type: "create_entry" }, ws } = {}) => {
  const calls = [];
  const reply = (value) => {
    if (value instanceof Error) throw value;
    return value;
  };
  return {
    calls,
    states: {},
    areas: {},
    callApi: async (method, path, body) => {
      calls.push([method, path, body]);
      if (method === "DELETE") return {};
      if (body?.handler) return reply(menu);
      return reply(body?.next_step_id ? choose : save);
    },
    callWS: async (message) => {
      calls.push(["WS", message.type, message]);
      return ws(message);
    },
  };
};
const aborted = (hass) => hass.calls.filter(([method]) => method === "DELETE").map(([, path]) => path);

test("the choices are Home Assistant's, and what is saved stays ticked", async () => {
  const hass = fake();
  const chooser = await actions.openChooser(hass, "entry");
  assert.deepEqual(chooser.chosen, ["AA:03"]);
  assert.deepEqual(chooser.options, OPTIONS);
  const out = actions.chooserHtml(chooser, chooser.chosen, "watch");
  assert.match(out, /data-choice="AA:03"[^>]* checked/);
  // Ticked ones first, and the search only hides.
  assert.ok(out.indexOf('data-choice="AA:03"') < out.indexOf('data-choice="AA:01"'));
  assert.match(out, /hidden data-label="\[AA:01\] Bulb &lt;1&gt;"/);
  assert.doesNotMatch(out, /hidden data-label="\[AA:02\]/);
  assert.deepEqual(aborted(hass), []);
});

for (const [why, parts] of [
  ["no menu", { menu: { type: "form", flow_id: "f1" } }],
  ["no Select Devices", { menu: { ...MENU, menu_options: ["globalopts"] } }],
  ["another step", { choose: { ...form(), step_id: "other" } }],
  ["another field beside it", { choose: { ...form(), data_schema: [form().data_schema[0], { name: "extra" }] } }],
  ["another field name", { choose: form({ name: "devices" }) }],
  ["not many at once", { choose: form({ selector: { select: { options: OPTIONS } } }) }],
  ["no saved list", { choose: form({ default: undefined }) }],
  ["a saved device not offered", { choose: form({ default: ["AA:09"] }) }],
  ["an error on the way", { choose: new Error("boom") }],
]) {
  test(`the flow is aborted and refused: ${why}`, async () => {
    const hass = fake(parts);
    await assert.rejects(actions.openChooser(hass, "entry"));
    assert.deepEqual(aborted(hass), ["config/config_entries/options/flow/f1"]);
  });
}

test("a second device is added without losing the first", async () => {
  const hass = fake();
  const chooser = await actions.openChooser(hass, "entry");
  await actions.saveChooser(hass, chooser, [...chooser.chosen, "AA:02"]);
  assert.deepEqual(hass.calls.at(-1)[2], { configured_devices: ["AA:03", "AA:02"] });
});

test("a save that doesn't finish aborts its flow", async () => {
  for (const save of [new Error("boom"), { type: "form", errors: { base: "x" } }]) {
    const hass = fake({ save });
    const chooser = await actions.openChooser(hass, "entry");
    await assert.rejects(actions.saveChooser(hass, chooser, []));
    assert.equal(aborted(hass).length, 1);
  }
});

const sensor = (n, by = "integration") => ({ entity_id: `sensor.d${n}`, name: `D${n}`, disabled_by: by });
const distances = (...off) => ({ distances: { devices: [{ off }] } });

test("only sensors still off by default are turned on, and failures are told", async () => {
  const listed = [sensor(1), sensor(2), sensor(3), sensor(4, "user"), sensor(5, "device")];
  const hass = fake({
    ws: ({ entity_id }) => {
      if (entity_id === "sensor.d2") throw { message: "no" };
      return { reload_delay: 30 };
    },
  });
  // d3 was turned off by hand after the step listed it.
  const now = distances(sensor(1), sensor(2), sensor(3, "user"), sensor(4, "user"), sensor(6));
  const result = await actions.enableSensors(hass, actions.enableable(distances(...listed)), now);
  assert.deepEqual(
    hass.calls.map(([, , m]) => [m.entity_id, m.disabled_by]),
    [["sensor.d1", null], ["sensor.d2", null]]
  );
  assert.deepEqual(result, { on: 1, failed: ["D2 (no)"], delay: 30 });
  assert.match(actions.enabledText(result), /Turned on 1 sensor[\s\S]*30 seconds[\s\S]*Couldn't turn on: D2 \(no\)/);
});

// The guide itself: a chooser open on the Devices step.
const DATA = {
  bermuda: { state: "ready", entry_id: "e" },
  receivers: [],
  rooms_without_receiver: [],
  devices: [],
  plan: { source: "aod" },
  distances: { devices: [] },
  steps: Object.fromEntries(STEPS.map((s) => [s.key, "todo"])),
};
const opened = async (parts = {}) => {
  const hass = fake({ ws: () => structuredClone(DATA), ...parts });
  const guide = new (defined.get("aod-bermuda-guide"))();
  await guide.open(hass);
  guide._go(2);
  return { guide, hass };
};
const press = (guide, selector, more = {}) =>
  guide._onClick({ target: { closest: (s) => (s === selector ? { dataset: {}, ...more } : null) } });
const body = (guide) => guide.shadowRoot.querySelector(".body").innerHTML;

for (const [how, leave] of [
  ["a step change", (guide) => press(guide, "[data-step]", { dataset: { step: "0" } })],
  ["Cancel", (guide) => press(guide, "[data-cancel]")],
  ["Check again", (guide) => press(guide, "[data-refresh]")],
  // Close and Escape take the guide off the page.
  ["closing", (guide) => guide.disconnectedCallback()],
]) {
  test(`${how} aborts the flow`, async () => {
    const { guide, hass } = await opened();
    await press(guide, "[data-choose]");
    assert.match(body(guide), /data-choice/);
    await leave(guide);
    assert.equal(aborted(hass).length, 1);
    assert.equal(guide._chooser, null);
  });
}

test("a flow that arrives after the step was left is aborted", async () => {
  const { guide, hass } = await opened();
  const opening = press(guide, "[data-choose]");
  guide._go(0);
  await opening;
  assert.equal(aborted(hass).length, 1);
  assert.equal(guide._chooser, null);
});

test("coming back to the window leaves the choices alone", async () => {
  const { guide, hass } = await opened();
  await press(guide, "[data-choose]");
  const before = hass.calls.length;
  await guide.refresh();
  assert.equal(hass.calls.length, before);
});

test("focus follows the chooser, so Escape still reaches the guide", async () => {
  const { guide } = await opened();
  const focused = [];
  for (const selector of ["[data-filter]", "[data-choose]"]) {
    guide.shadowRoot.querySelector(selector).focus = () => focused.push(selector);
  }
  await press(guide, "[data-choose]");
  await press(guide, "[data-cancel]");
  assert.deepEqual(focused, ["[data-filter]", "[data-choose]"]);
  // A redraw that takes the focused control away hands focus to the step.
  let body = 0;
  guide.shadowRoot.querySelector(".body").focus = () => body++;
  guide.shadowRoot.activeElement = null;
  guide._render();
  assert.equal(body, 1);
});

test("saving stays on the step and says Bermuda is restarting", async () => {
  const { guide, hass } = await opened();
  await press(guide, "[data-choose]");
  guide._onChange({ target: { dataset: { choice: "AA:02" }, checked: true } });
  await press(guide, "[data-save]");
  assert.equal(guide._current, 2);
  assert.match(body(guide), /Saved\. Bermuda is restarting/);
  // Nothing has come back yet: don't say it follows nothing.
  assert.doesNotMatch(body(guide), /isn't following|Just after Bermuda/);
  assert.deepEqual(hass.calls.find(([, , b]) => b?.configured_devices)[2].configured_devices, ["AA:03", "AA:02"]);
  assert.deepEqual(aborted(hass), []);
});

test("a flow that fails shows the old directions", async () => {
  const { guide } = await opened({ menu: new Error("500") });
  await press(guide, "[data-choose]");
  assert.match(body(guide), /Choosing here didn't work: 500[\s\S]*Open Bermuda/);
  assert.doesNotMatch(body(guide), /data-choose/);
});

test("the server's own words are shown when a flow fails", async () => {
  const err = Object.assign(new Error(), { message: "", body: { message: "Flow gone" } });
  const { guide } = await opened({ menu: err });
  await press(guide, "[data-choose]");
  assert.match(body(guide), /didn't work: Flow gone/);
});

test("the button turns on what the step lists", async () => {
  const data = { ...DATA, distances: { devices: [{ device_id: "w", found: 3, off: [sensor(1)] }] } };
  const hass = fake({ ws: (m) => (m.type.startsWith("area") ? structuredClone(data) : { reload_delay: 30 }) });
  const guide = new (defined.get("aod-bermuda-guide"))();
  await guide.open(hass);
  guide._go(5);
  await press(guide, "[data-enable]");
  assert.equal(hass.calls.filter(([, type]) => type === "config/entity_registry/update").length, 1);
  assert.match(body(guide), /Turned on 1 sensor/);
});

test("the chooser's save keeps the step inert until it's read back", async () => {
  for (const button of ["[data-save]", "[data-next]"]) {
    const { guide, hass } = await opened();
    await press(guide, "[data-choose]");
    guide._onChange({ target: { dataset: { choice: "AA:02" }, checked: true } });
    const step = guide.shadowRoot.querySelector(".body");
    const read = hass.callWS;
    let during;
    hass.callWS = (message) => {
      during = step.inert;
      return read(message);
    };
    let focused = 0;
    step.focus = () => !step.inert && focused++; // as a browser does
    guide.shadowRoot.activeElement = null;
    await press(guide, button);
    assert.deepEqual([during, step.inert], [true, false]);
    // Inert takes the focus in a browser: it goes back to the step after.
    assert.ok(focused > 0);
  }
});
