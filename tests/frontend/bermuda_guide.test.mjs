// The step-by-step Bermuda setup (#1109): which step it opens on, what each
// says, and what it saves.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
// Just enough of an element to run the guide's own handlers.
const node = () => ({
  innerHTML: "",
  textContent: "",
  attrs: new Set(),
  removeAttribute(name) {
    this.attrs.delete(name);
  },
  toggleAttribute(name, on) {
    this.attrs[on ? "add" : "delete"](name);
  },
  focus() {},
});
globalThis.HTMLElement = class {
  sent = [];
  attachShadow() {
    const parts = new Map();
    this.shadowRoot = {
      addEventListener() {},
      querySelector: (selector) => parts.get(selector) ?? parts.set(selector, node()).get(selector),
    };
  }
  addEventListener() {}
  dispatchEvent(event) {
    this.sent.push([event.type, event.detail]);
  }
};
const defined = new Map();
globalThis.customElements = { get: (tag) => defined.get(tag), define: (tag, type) => defined.set(tag, type) };

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { STEPS, firstUnfinished, roomsReady, listHtml, stepHtml } = await import(`${panel}/bermuda-steps.js`);
await import(`${panel}/bermuda-guide.js`);
const { receiverNote } = await import(`${panel}/bermuda-plan-notes.js`);

const steps = (text) => Object.fromEntries(STEPS.map((s, i) => [s.key, text.split(" ")[i]]));
const DATA = {
  bermuda: { state: "ready", entry_id: "e" },
  bluetooth: true,
  receivers: [
    { device_id: "p1", name: "Hall <proxy>", area_id: "hall", known_from: ["bermuda", "bluetooth"], on_plan: true, problem: null },
    { device_id: "p2", name: "Spare", area_id: null, known_from: ["bermuda"], on_plan: false, problem: null },
  ],
  rooms_without_receiver: [{ name: "Attic & loft" }],
  devices: [
    { device_id: "w", name: "Sam's watch", status: "present", ticked: true, people: ["person.sam"], area_id: "hall" },
    { device_id: "t", name: "", status: "present", ticked: false, people: [], area_id: null },
  ],
  plan: { source: "aod", editable: true },
  distances: { receivers: ["p1"], devices: [{ device_id: "w", found: 3, off: [{ entity_id: "sensor.x", name: "Distance to <x>", disabled_by: "integration" }] }] },
  steps: steps("done todo done done todo todo open"),
};
const CTX = { app: false, ticks: ["w"], area: (id) => (id ? "Hall" : ""), name: () => "Sam" };
const html = (key, changed = {}, ctx = CTX) => stepHtml(key, { ...DATA, ...changed }, ctx);

test("it opens on the first step still to do, else the first", () => {
  assert.equal(firstUnfinished(steps("done todo blocked blocked blocked blocked")), 1);
  assert.equal(firstUnfinished(steps("done done done done todo blocked")), 4);
  assert.equal(firstUnfinished(steps("done done done done done done")), 0);
});

test("the two extras aren't needed for rooms to work", () => {
  assert.ok(roomsReady(steps("done done done done todo blocked")));
  assert.ok(!roomsReady(steps("done done done todo done done")));
  assert.match(html("placement", { steps: steps("done done done done todo todo") }), /Room detection is set up/);
  assert.match(html("distances"), /Optional/);
  assert.doesNotMatch(html("placement"), /Room detection is set up/);
});

test("the list names each step and its state, and marks the one on screen", () => {
  const list = listHtml(DATA.steps, 2);
  assert.equal(list.match(/<button/g).length, 7);
  assert.match(list, /aria-label="3\. Devices: Done" aria-current="step"/);
  assert.match(list, /aria-label="5\. Placement: To do, optional"/);
  assert.match(listHtml(steps("done todo blocked blocked blocked blocked"), 0), /3\. Devices: Later/);
});

test("each state of Bermuda says what to do, with a link", () => {
  const at = (state) => html("bermuda", { bermuda: { state } });
  assert.match(at("not_installed"), /href="\/marketplace" target="_blank"/);
  assert.match(at("not_set_up"), /integrations\/dashboard\/add\?domain=bermuda/);
  for (const state of ["disabled", "failed"]) assert.match(at(state), /integrations\/integration\/bermuda/);
  assert.match(at("starting"), /Check again/);
  assert.match(at("ready"), /set up and running/);
});

test("the companion app has no tabs, so its links go there in place", () => {
  const link = html("bermuda", { bermuda: { state: "failed" } }, { ...CTX, app: true });
  assert.match(link, /data-navigate/);
  assert.doesNotMatch(link, /_blank/);
});

test("a proxy with no area gets a link to set one, and missing rooms are advice", () => {
  const out = html("receivers");
  assert.ok(out.includes("Hall &lt;proxy&gt;"));
  assert.match(out, /\/config\/devices\/device\/p2"[^>]*>Set its area/);
  assert.doesNotMatch(out, /device\/p1"/);
  assert.match(out, /Spare<\/strong> <span class="hint">No area · not listening now/);
  assert.match(out, /Attic &amp; loft\. That&#39;s normal|Attic &amp; loft\. That's normal/);
  assert.doesNotMatch(out, /ha-alert/);
  assert.match(html("receivers", { receivers: [] }), /None found yet/);
});

test("people are ticked from the edits, escaped, and a phone isn't a person", () => {
  const out = html("people", {}, { ...CTX, ticks: ["t"] });
  assert.match(out, /data-carried="t"[^>]* checked/);
  assert.doesNotMatch(out, /data-carried="w"[^>]* checked/);
  assert.match(out, /A phone isn't a person/);
  assert.match(out, /Sam · In Hall/);
  assert.match(out, /No person linked/);
  assert.match(out, /Unknown device/);
  assert.match(html("people", { devices: [] }), /nothing to tick/);
});

test("devices says what is in the way", () => {
  assert.match(html("devices", { devices: [], bermuda: { state: "failed" } }), /Bermuda step first/);
  assert.match(html("devices", { devices: [], steps: steps("done todo blocked blocked blocked blocked") }), /Add a Bluetooth proxy first/);
  assert.match(html("devices"), /data-choose/);
  assert.match(html("devices", {}, { ...CTX, chooserFailed: "<no>" }), /didn't work: &lt;no&gt;[\s\S]*Select Devices[\s\S]*Open Bermuda/);
});

test("placement depends on whose plan is drawn", () => {
  const at = (source) => html("placement", { plan: { source } });
  assert.match(at("aod"), /<ha-button data-place/);
  assert.match(at("nextfloor"), /sensor pack[\s\S]*under <strong>State from/);
  for (const [source, name] of [["nextfloor", "NextFloor"], ["neonplan", "NeonPlan 3D"]]) {
    assert.ok(at(source).includes(`In <strong>${name}</strong>`));
    assert.doesNotMatch(at(source), /data-place/);
  }
  assert.match(at("none"), /We recommend <strong>NextFloor[\s\S]*works-well-with\/#nextfloor-or-neonplan-3d/);
  // No drawn plan is no bar to placing: there's the page's own layout.
  assert.match(at("none"), /<ha-button[^>]* data-place/);
  assert.doesNotMatch(at("none"), /add your rooms/);
});

test("an unplaced proxy is optional once enough are placed", () => {
  assert.match(html("placement"), /Not placed yet[\s\S]*At least three/);
  const done = html("placement", { steps: steps("done done done done done todo") });
  assert.match(done, /Not placed \(optional\)[\s\S]*Enough proxies are placed/);
});

test("a device not seen yet says Bermuda may be starting, and stays listed", () => {
  const gone = { devices: [{ ...DATA.devices[0], status: "missing" }] };
  for (const key of ["devices", "people"]) {
    assert.match(html(key, gone), /Sam(&#39;|')s watch[\s\S]*Not seen yet[\s\S]*Just after Bermuda starts/);
    assert.doesNotMatch(html(key), /Just after Bermuda starts/);
  }
  assert.match(html("devices", { devices: [] }), /Just after Bermuda starts/);
  assert.match(html("distances", { ...gone, steps: steps("done done done done todo blocked") }), /aren(&#39;|')t seen yet/);
});

test("distance sensors are named to turn on, or what comes first is", () => {
  assert.match(html("distances"), /Off: Distance to &lt;x&gt;[\s\S]*Open its page[\s\S]*Turn on 1 sensor/);
  const blocked = { steps: steps("done done done todo blocked blocked") };
  assert.match(html("distances", { ...blocked, devices: [] }), /Tick a carried device first/);
  assert.match(html("distances", blocked), /three proxies on one floor/);
  const on = (found) => html("distances", { distances: { devices: [{ device_id: "w", found, off: [] }] } });
  assert.match(on(3), /All on/);
  assert.match(on(1), /hasn&#39;t made them yet|hasn't made them yet/);
});

const guide = (calls, data = DATA) => {
  const el = new (defined.get("aod-bermuda-guide"))();
  el.isConnected = true;
  el._hass = {
    states: {},
    areas: {},
    callWS: async (message) => {
      calls.push(message);
      return structuredClone(data);
    },
  };
  return el;
};
const press = (el, selector, more = {}) => el._onClick({ target: { closest: (s) => (s === selector ? { dataset: {}, ...more } : null) } });

test("it opens where there is work, and a step can be picked", async () => {
  const el = guide([]);
  await el.open(el._hass);
  assert.equal(el._current, 1);
  await press(el, "[data-step]", { dataset: { step: "3" } });
  assert.equal(el._current, 3);
  await press(el, "[data-back]");
  assert.equal(el._current, 2);
  await el.refresh();
  assert.equal(el._current, 2);
});

test("ticks are saved by the existing command on the way on, and survive a refresh", async () => {
  const calls = [];
  const el = guide(calls);
  el._withDistances = false;
  await el.open(el._hass);
  el._go(3);
  el._onChange({ target: { dataset: { carried: "t" }, checked: true } });
  assert.equal(el.shadowRoot.querySelector("[data-next]").textContent, "Save and next");
  await el.refresh();
  assert.deepEqual(el._ticks, ["w", "t"]);
  await press(el, "[data-next]");
  assert.deepEqual(calls.at(-2), { type: "area_occupancy/house/save", carried_devices: ["w", "t"] });
  assert.equal(calls.at(-1).type, "area_occupancy/bermuda_setup");
  assert.equal(el._current, 4);
});

test("a command not loaded yet is asked again", async () => {
  const el = guide([]);
  let tries = 0;
  el._hass.callWS = async () => {
    if (++tries < 3) throw { code: "not_loaded" };
    return 1;
  };
  assert.equal(await el._call({ type: "x" }, 0), 1);
  assert.equal(tries, 3);
});

test("Place devices and Done hand back to the page", async () => {
  const el = guide([]);
  await el.open(el._hass);
  await press(el, "[data-place]");
  el._go(6);
  await press(el, "[data-next]");
  assert.deepEqual(el.sent, [["setup-place", null], ["setup-close", null]]);
});

test("another tool's plan note offers the guide only when it has something to say", () => {
  const data = { bermuda: true, placements: [], receivers: [{ device_id: "p", name: "Hall" }] };
  assert.match(receiverNote(data), /<ha-button[^>]* data-bermuda>Set up Bermuda/);
  assert.equal(receiverNote({ ...data, receivers: [] }), "");
  // Without Bermuda there's nothing to set up.
  assert.match(receiverNote({ ...data, bermuda: false }), /Hall/);
  assert.doesNotMatch(receiverNote({ ...data, bermuda: false }), /Set up Bermuda/);
});

test("a placed scanner Bermuda doesn't know says why it doesn't count", () => {
  const receivers = [{ ...DATA.receivers[0], known_from: ["bluetooth"] }];
  assert.match(html("placement", { receivers }), /doesn(&#39;|')t count until Bermuda knows it/);
  assert.doesNotMatch(html("placement"), /count until/);
});

/** The People step with a tick changed, ready to save. */
const ticked = async (step = 3) => {
  const el = guide([]);
  await el.open(el._hass);
  el._go(step);
  el._onChange({ target: { dataset: { carried: "t" }, checked: true } });
  return el;
};
const body = (el) => el.shadowRoot.querySelector(".body");

test("the step takes no ticks until what was saved is read back", async () => {
  const el = await ticked();
  el._withDistances = false;
  const seen = [];
  el._hass.callWS = async () => {
    seen.push(body(el).inert);
    return structuredClone(DATA);
  };
  await press(el, "[data-next]");
  assert.deepEqual(seen, [true, true]);
  assert.equal(body(el).inert, false);
});

test("a save or a read that fails leaves the step usable", async () => {
  for (const failing of ["area_occupancy/house/save", "area_occupancy/bermuda_setup"]) {
    const el = await ticked();
    el._hass.callWS = async ({ type }) => {
      if (type === failing) throw new Error("no");
      return structuredClone(DATA);
    };
    await press(el, "[data-next]");
    assert.equal(body(el).inert, false);
    assert.equal(el._busy, false);
  }
});

test("saving on the last step closes the guide", async () => {
  const el = await ticked(6);
  assert.equal(el.shadowRoot.querySelector("[data-next]").textContent, "Save and close");
  await press(el, "[data-next]");
  assert.deepEqual(el.sent, [["setup-close", null]]);
  assert.equal(el._current, 6);
});

test("a guide closed while its last step saves asks for nothing more", async () => {
  const el = await ticked(6);
  el.isConnected = false;
  await press(el, "[data-next]");
  assert.deepEqual(el.sent, []);
});

test("the guide lies over the floor plan's bar and docked dialog", async () => {
  const { readFileSync } = await import("node:fs");
  const read = (name) => readFileSync(new URL(`${panel}/${name}`, import.meta.url), "utf8");
  const level = (source, rule) => Number(source.match(new RegExp(`^${rule}[^}]*?z-index: (\\d+)`, "m"))[1]);
  const guide = level(read("bermuda-guide-styles.js"), ":host \\{");
  const tray = read("device-tray.js");
  for (const rule of ["\\.dock \\{", ":host\\(\\[below\\]\\) \\.place \\{"]) assert.ok(guide > level(tray, rule), rule);
});

const ALL_ON = { ...DATA, distances: { receivers: ["p1"], devices: [{ device_id: "w", found: 3, off: [] }] } };
const HAND = { ...DATA, distances: { receivers: ["p1"], devices: [{ device_id: "w", found: 3, off: [{ entity_id: "sensor.h", name: "H", disabled_by: "user" }] }] } };
const types = (calls) => calls.map((c) => c.type.replace("area_occupancy/", ""));
const updated = (calls) => calls.filter((c) => c.type === "config/entity_registry/update");

test("People offers the distance sensors only where a position is possible", () => {
  assert.match(html("people", {}, { ...CTX, withDistances: true }), /data-with-distances[^>]* checked/);
  assert.doesNotMatch(html("people", {}, { ...CTX, withDistances: false }), /data-with-distances[^>]* checked/);
  assert.doesNotMatch(html("people", { distances: { receivers: [], devices: [] } }), /data-with-distances/);
});

test("saving new ticks turns their distance sensors on, and the next step says so", async () => {
  const calls = [];
  const el = guide(calls);
  await el.open(el._hass);
  el._go(3);
  el._onChange({ target: { dataset: { carried: "t" }, checked: true } });
  calls.length = 0;
  await press(el, "[data-next]");
  // Ticks first: what may be turned on is only known once they are saved.
  assert.deepEqual(types(calls), ["house/save", "bermuda_setup", "config/entity_registry/update", "bermuda_setup"]);
  assert.deepEqual(updated(calls), [{ type: "config/entity_registry/update", entity_id: "sensor.x", disabled_by: null }]);
  assert.equal(el._current, 4);
  assert.match(el.shadowRoot.querySelector(".body").innerHTML, /Turned on 1 sensor/);
});

test("a device ticked before has them turned on without saving the ticks again", async () => {
  const calls = [];
  const el = guide(calls);
  await el.open(el._hass);
  el._go(3);
  assert.equal(el.shadowRoot.querySelector("[data-next]").textContent, "Save and next");
  await press(el, "[data-next]");
  assert.ok(!types(calls).includes("house/save"));
  assert.equal(updated(calls).length, 1);
});

test("unticking the offer, all on, or off by hand changes no sensor", async () => {
  for (const [data, wanted] of [[DATA, false], [ALL_ON, true], [HAND, true]]) {
    const calls = [];
    const el = guide(calls, data);
    await el.open(el._hass);
    el._go(3);
    el._onChange({ target: { dataset: { withDistances: "" }, checked: wanted } });
    assert.equal(el.shadowRoot.querySelector("[data-next]").textContent, "Next");
    await press(el, "[data-next]");
    assert.deepEqual(updated(calls), []);
    assert.equal(el._current, 4);
  }
});

test("other steps' saves leave the sensors alone", async () => {
  const el = await ticked(6);
  const calls = [];
  el._hass.callWS = async (message) => (calls.push(message), structuredClone(DATA));
  await press(el, "[data-next]");
  assert.deepEqual(types(calls), ["house/save"]);
});

test("ticks stay saved when the sensors can't be read, and it says so", async () => {
  const el = guide([]);
  await el.open(el._hass);
  el._go(3);
  el._onChange({ target: { dataset: { carried: "t" }, checked: true } });
  let reads = 0;
  el._hass.callWS = async ({ type }) => {
    if (type.endsWith("bermuda_setup") && !reads++) throw new Error("no");
    return structuredClone(DATA);
  };
  await press(el, "[data-next]");
  assert.equal(el._current, 4);
  assert.match(el.shadowRoot.querySelector(".body").innerHTML, /Saved, but the distance sensors couldn/);
});

test("it opens on the step it was asked for, else the first unfinished", async () => {
  for (const [step, at] of [["distances", 5], ["", 1], [undefined, 1], ["nonsense", 1]]) {
    const el = guide([]);
    await el.open(el._hass, step);
    assert.equal(el._current, at);
  }
});

test("what Devices said isn't told again after People", async () => {
  const el = guide([], ALL_ON);
  await el.open(el._hass);
  el._go(3);
  el._notice = "Saved. Bermuda is restarting";
  el._onChange({ target: { dataset: { carried: "t" }, checked: true } });
  await press(el, "[data-next]");
  assert.equal(el._current, 4);
  assert.doesNotMatch(el.shadowRoot.querySelector(".body").innerHTML, /restarting/);
});
