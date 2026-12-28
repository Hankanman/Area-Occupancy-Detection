// Naming a Bluetooth device as it is ticked in the Bermuda guide (#1127): the
// name waits until Bermuda has registered the device. Everything is made up.
import assert from "node:assert/strict";
import test, { afterEach } from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
const node = () => ({ innerHTML: "", textContent: "", removeAttribute() {}, toggleAttribute() {}, setAttribute() {}, focus() {} });
globalThis.HTMLElement = class {
  isConnected = true;
  attachShadow() {
    const parts = new Map();
    this.shadowRoot = {
      addEventListener() {},
      querySelectorAll: () => [],
      querySelector: (selector) => parts.get(selector) ?? parts.set(selector, node()).get(selector),
    };
  }
  addEventListener(type, heard) {
    (this.heard ??= {})[type] = heard;
  }
  dispatchEvent(event) {
    (this.sent ??= []).push(event.type);
  }
};
const defined = new Map();
globalThis.customElements = { get: (tag) => defined.get(tag), define: (tag, type) => defined.set(tag, type) };
globalThis.document = { hidden: false, addEventListener() {}, removeEventListener() {} };

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { firstName, nameField, nameWhenThere, namingSays, namingSeen } = await import(`${panel}/bermuda-names.js`);
const { foundHtml } = await import(`${panel}/bermuda-list.js`);
const { STEPS } = await import(`${panel}/bermuda-steps.js`);
await import(`${panel}/bermuda-guide.js`);

const now = () => Promise.resolve();
const device = (address, more = {}) => ({ device_id: `id-${address}`, address, name: address, named: false, status: "present", people: [], ticked: false, ...more });
const registry = (fails = []) => {
  const calls = [];
  return {
    calls,
    callWS: async (message) => {
      calls.push([message.type, message.device_id, message.name_by_user]);
      if (fails.includes(message.device_id)) throw new Error("no such device");
    },
  };
};
const typed = (name) => ({ name, typed: true });

test("a name waits for its device, and nothing else is touched", async () => {
  const hass = registry();
  const replies = [[device("bb")], new Error("not loaded"), [device("bb"), device("aa")]];
  const setup = async () => {
    const reply = replies.shift();
    if (reply instanceof Error) throw reply;
    return { devices: reply };
  };
  const done = nameWhenThere(hass, setup, new Map([["aa", typed("Keys")]]), ["aa"], now);
  assert.match(namingSays(), /^Naming Keys once Bermuda has added it/);
  await done;
  assert.equal(namingSays(), "");
  assert.deepEqual(hass.calls, [["config/device_registry/update", "id-aa", "Keys"]]);
  assert.equal(replies.length, 0);
});

test("only a typed name replaces one given before", async () => {
  const hass = registry();
  const setup = async () => ({ devices: [device("aa", { named: true }), device("bb", { named: true }), device("cc"), device("dd", { name: "Same" })] });
  const names = new Map([["aa", { name: "Phone", typed: false }], ["bb", typed("Mine")], ["cc", { name: "Phone 2", typed: false }], ["dd", typed("Same")]]);
  await nameWhenThere(hass, setup, names, [...names.keys()], now);
  assert.deepEqual(hass.calls.map((c) => c.slice(1)), [["id-bb", "Mine"], ["id-cc", "Phone 2"]]);
});

test("a refusal, and a device that never comes, are both told", async () => {
  let asked = 0;
  const setup = async () => (asked++, { devices: [device("aa")] });
  await nameWhenThere(registry(["id-aa"]), setup, new Map([["aa", typed("Keys")], ["zz", typed("Watch")]]), ["aa", "zz"], now);
  assert.match(namingSays(), /Keys \(no such device\), Watch \(Bermuda hasn't added it yet\)/);
  assert.ok(asked > 10 && asked < 100);
  namingSeen();
  assert.equal(namingSays(), "");
});

test("a later save replaces and drops the names still waiting", async () => {
  const hass = registry();
  let there = [];
  const rounds = [];
  const wait = () => new Promise((resolve) => rounds.push(resolve));
  const setup = async () => ({ devices: there });
  const first = nameWhenThere(hass, setup, new Map([["aa", typed("Keys")], ["bb", typed("Bag")]]), ["aa", "bb"], wait);
  // The bag was unticked and the keys ticked again under a new name.
  await nameWhenThere(hass, setup, new Map([["aa", typed("Car keys")]]), ["aa"], wait);
  assert.equal(rounds.length, 1);
  assert.match(namingSays(), /^Naming Car keys once/);
  there = [device("aa"), device("bb")];
  rounds.shift()();
  await first;
  assert.deepEqual(hass.calls.map((c) => c.slice(1)), [["id-aa", "Car keys"]]);
  assert.equal(namingSays(), "");
});

test("only a phone starts with a name, and the box is escaped", () => {
  assert.equal(firstName({ kind: "phone", name: "Sam's phone" }), "Sam's phone");
  assert.equal(firstName({ kind: "other", name: "LE-Audio" }), "");
  assert.equal(firstName(undefined), "");
  assert.match(nameField("AA", "<b>", '"x"'), /aria-label="Name for &lt;b&gt;"[\s\S]*value="&quot;x&quot;"/);
});

test("the box is there for what was just ticked, not for what was saved", () => {
  const chooser = { options: ["AA", "BB", "CC"].map((v) => ({ value: v, label: `[${v}] ` })), chosen: ["BB"] };
  const ctx = { area: () => "", receiver: () => "", name: () => "", names: new Map([["AA", typed("Keys")]]) };
  const html = foundHtml(chooser, ["AA", "BB"], new Map(), { filter: "", all: true }, ctx);
  assert.deepEqual([...html.matchAll(/data-naming="(\w+)"/g)].map((m) => m[1]), ["AA"]);
  assert.match(html, /value="Keys"/);
});

const DATA = {
  bermuda: { state: "ready", entry_id: "e" },
  receivers: [],
  rooms_without_receiver: [],
  devices: [],
  plan: { source: "aod" },
  distances: { receivers: [], devices: [] },
  steps: Object.fromEntries(STEPS.map((s) => [s.key, "todo"])),
};
const made = [];
afterEach(() => made.splice(0).forEach((guide) => guide.disconnectedCallback()));
const settle = () => new Promise((resolve) => setImmediate(resolve));

test("in the guide: what was just ticked is named after the save, even once closed", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const updates = [];
  let devices = [];
  const hass = {
    states: {},
    areas: {},
    callApi: async (method, path, body) => {
      if (method === "DELETE") return {};
      if (body?.configured_devices) return { type: "create_entry" };
      if (body?.handler) return { type: "menu", flow_id: "f", menu_options: ["selectdevices"] };
      const options = ["AA", "BB", "CC"].map((v) => ({ value: v, label: `[${v}] ` }));
      return { type: "form", step_id: "selectdevices", data_schema: [{ name: "configured_devices", default: ["BB"], selector: { select: { multiple: true, options } } }] };
    },
    callWS: async (message) => {
      if (message.type === "config/device_registry/update") return updates.push([message.device_id, message.name_by_user]);
      if (message.type === "area_occupancy/bermuda_devices") return { devices: [{ value: "AA", kind: "other", signals: [], people: [] }] };
      return { ...structuredClone(DATA), devices };
    },
  };
  const guide = new (defined.get("aod-bermuda-guide"))();
  made.push(guide);
  const press = (selector) => guide._onClick({ target: { closest: (s) => (s === selector ? {} : null) } });
  await guide.open(hass);
  guide._go(2);
  await press("[data-choose]");
  const tick = (choice, checked = true) => guide._onChange({ target: { dataset: { choice }, checked } });
  const type = (naming, value) => guide._onFilter({ target: { dataset: { naming }, value } });
  tick("AA");
  type("AA", " Keys ");
  // Unticked again: its name goes too. Spaces are no name.
  tick("CC");
  type("CC", "Tag");
  tick("CC", false);
  assert.equal(guide._names.has("CC"), false);
  // As when Check again finds Bermuda no longer offers a ticked one.
  guide._names.set("CC", typed("Gone"));
  // "Save and next" goes on to another step, where it still says so.
  guide.connectedCallback();
  await guide._saveAndShow(() => guide._saveChoices(), {});
  assert.equal(guide._current, 3);
  const line = guide.shadowRoot.querySelector(".naming-now");
  assert.match(line.textContent, /^Naming Keys once.*keep this page open/);
  assert.equal(line.hidden, false);
  // Closed meanwhile, and what went wrong is told by the next one opened.
  guide.disconnectedCallback();
  devices = [device("aa"), device("bb"), device("cc")];
  t.mock.timers.tick(5000);
  await settle();
  assert.deepEqual(updates, [["id-aa", "Keys"]]);
});

test("a problem is told by the guide opened next, once", async () => {
  await nameWhenThere(registry(), async () => ({ devices: [] }), new Map([["zz", typed("Watch")]]), ["zz"], now);
  const guide = new (defined.get("aod-bermuda-guide"))();
  const line = guide.shadowRoot.querySelector(".naming-now");
  guide.connectedCallback();
  assert.match(line.textContent, /Couldn't name Watch/);
  guide.disconnectedCallback();
  guide.connectedCallback();
  assert.equal(line.hidden, true);
  guide.disconnectedCallback();
});

globalThis.CSS ??= { escape: (text) => String(text) };

/** The guide on the Devices step, with what it sends to Home Assistant. */
const renamer = async (fails = false) => {
  const sent = [];
  const devices = [device("aa"), device("bb", { name: "Old <name>" }), device("cc", { status: "missing" }), device("dd", { status: "sensor_off" })];
  const guide = new (defined.get("aod-bermuda-guide"))();
  made.push(guide);
  await guide.open({
    states: {},
    areas: {},
    callWS: async (message) => {
      if (message.type !== "config/device_registry/update") return { ...structuredClone(DATA), devices: structuredClone(devices) };
      if (fails) throw new Error("no");
      sent.push([message.device_id, message.name_by_user]);
      devices.find((d) => d.device_id === message.device_id).name = message.name_by_user;
    },
  });
  guide._go(2);
  return {
    guide,
    sent,
    press: (key, dataset = {}) => guide._onClick({ target: { closest: (s) => (s === `[data-${key}]` ? { dataset } : null) } }),
    type: (value) => guide._onFilter({ target: { dataset: { renameText: "" }, value } }),
    html: () => guide.shadowRoot.querySelector(".body").innerHTML,
  };
};

test("a followed device is renamed in its row, and only that one", async () => {
  const { guide, sent, press, type, html } = await renamer();
  // One that isn't there can't be, and one with its sensor off needs its page.
  assert.deepEqual([...html().matchAll(/data-rename="([^"]+)"/g)].map((m) => m[1]), ["id-aa", "id-bb"]);
  await press("rename", { rename: "id-bb" });
  assert.match(html(), /data-rename-text[^>]*value="Old &lt;name&gt;"/);
  type(" Keys ");
  // Back from another window it reads again: what was typed stays.
  await guide.refresh();
  assert.match(html(), /data-rename-text[^>]*value=" Keys "/);
  await press("rename-save");
  assert.deepEqual(sent, [["id-bb", "Keys"]]);
  assert.match(html(), /Renamed to Keys\./);
  assert.match(html(), /<strong>Keys<\/strong>/);
  assert.doesNotMatch(html(), /data-rename-text/);
});

test("no name, the same name, cancel or another step rename nothing", async () => {
  const { guide, sent, press, type, html } = await renamer();
  for (const text of ["  ", "Old <name>"]) {
    await press("rename", { rename: "id-bb" });
    type(text);
    await press("rename-save");
    assert.doesNotMatch(html(), /data-rename-text/);
  }
  await press("rename", { rename: "id-bb" });
  type("Keys");
  await press("rename-cancel");
  assert.doesNotMatch(html(), /data-rename-text/);
  await press("rename", { rename: "id-bb" });
  guide._go(3);
  assert.equal(guide._renaming, null);
  assert.deepEqual(sent, []);
});

test("a refused name stays in its box, and says why", async () => {
  const { guide, press, type } = await renamer(true);
  await press("rename", { rename: "id-aa" });
  type("Keys");
  await press("rename-save");
  assert.equal(guide._renaming.text, "Keys");
  assert.match(guide.shadowRoot.querySelector(".error").textContent, /Couldn't rename it \(no\)/);
  assert.equal(guide._busy, false);
});

/** With a followed device on screen in the finder, or in the list again. */
const finding = async (fails = false) => {
  const it = await renamer(fails);
  const { guide } = it;
  guide._chooser = { flowId: "f", options: [{ value: "BB", label: "[BB] " }], chosen: ["BB"] };
  guide._choices = ["BB"];
  guide._names = new Map();
  guide._found = new Map([["bb", { value: "BB", kind: "other", age: 1, signals: [{ device_id: "p", rssi: -40 }], people: [] }]]);
  guide._find = { stage: "close", away: new Map(), rises: new Map([["bb", { rise: 40 }]]), order: ["bb"], readings: 5 };
  const saved = [];
  guide._hass.callApi = async (method, path, body) => (body?.configured_devices ? (saved.push(body.configured_devices), { type: "create_entry" }) : {});
  return { ...it, saved, name: (value) => guide._onFilter({ target: { dataset: { naming: "BB" }, value } }) };
};

test("a device found that is followed already is named at once, and the choice isn't saved again", async () => {
  const { guide, sent, saved, name } = await finding();
  assert.equal(guide._dirty(), false);
  name(" Tag ");
  assert.equal(guide._dirty(), true);
  assert.equal(await guide._saveChoices(), true);
  assert.deepEqual(sent, [["id-bb", "Tag"]]);
  assert.deepEqual(saved, []);
  assert.equal(namingSays(), "");
});

test("a refused name keeps the finder, and says why", async () => {
  const { guide, name } = await finding(true);
  name("Tag");
  assert.equal(await guide._saveChoices(), false);
  assert.ok(guide._chooser);
  assert.equal(guide._names.get("BB").name, "Tag");
  assert.match(guide.shadowRoot.querySelector(".error").textContent, /Couldn't rename it \(no\)/);
  assert.equal(guide._busy, false);
});

test("a name typed for the wrong device goes with its box", async () => {
  const { guide, sent, name, press, html } = await finding();
  guide._render();
  assert.match(html(), /data-naming="BB"/);
  name("Wrong");
  // Drawn again with its box, it stays.
  guide._render();
  assert.match(html(), /value="Wrong"/);
  await press("find-back");
  assert.doesNotMatch(html(), /data-naming/);
  assert.equal(guide._dirty(), false);
  assert.equal(await guide._saveChoices(), true);
  assert.deepEqual(sent, []);
});

test("in the finder a followed device's box comes back when it is ticked again", async () => {
  const { guide } = await finding();
  const added = [];
  const row = { nextElementSibling: null, querySelector: () => ({ textContent: "It" }), insertAdjacentHTML: (at, html) => added.push(html) };
  const tick = (checked) => guide._onChange({ target: { dataset: { choice: "BB" }, checked, closest: () => row } });
  tick(false);
  assert.equal(added.length, 0);
  tick(true);
  assert.match(added[0], /data-naming="BB"/);
  // In the list it has none.
  guide._find = null;
  tick(false);
  tick(true);
  assert.equal(added.length, 1);
});

test("Escape leaves a name's box before the guide, and never while it reads", async () => {
  const { guide, press, sent } = await renamer();
  const key = (name, dataset = {}, more = {}) => {
    guide.shadowRoot.activeElement = { dataset };
    const done = guide.heard.keydown({ key: name, ...more });
    guide.shadowRoot.activeElement = null;
    return done;
  };
  const closed = () => (guide.sent ?? []).includes("setup-close");
  const text = { key: "rename-text" };
  await press("rename", { rename: "id-bb" });
  guide._renaming.text = "Keys";
  guide._busy = true;
  key("Escape", text);
  assert.equal(guide._renaming.text, "Keys");
  guide._busy = false;
  // Choosing the characters of a word isn't saving it, nor leaving.
  key("Enter", text, { isComposing: true });
  key("Escape", text, { isComposing: true });
  assert.equal(guide._renaming.text, "Keys");
  assert.deepEqual(sent, []);
  key("Escape", text);
  assert.equal(guide._renaming, null);
  key("Escape", { naming: "BB" });
  assert.equal(closed(), false);
  await press("rename", { rename: "id-bb" });
  guide._renaming.text = "Keys";
  await key("Enter", text);
  assert.deepEqual(sent, [["id-bb", "Keys"]]);
  key("Escape");
  assert.equal(closed(), true);
});

test("coming back to the window reads nothing under a name being typed", async () => {
  const { guide, press } = await renamer();
  let reads = 0;
  guide.refresh = async () => reads++;
  guide._onFocus();
  await press("rename", { rename: "id-bb" });
  guide._onFocus();
  assert.equal(reads, 1);
});

test("a new name is shown even if it can't be read back", async () => {
  const { guide, press, type, html } = await renamer();
  await press("rename", { rename: "id-bb" });
  type("Keys");
  const { callWS } = guide._hass;
  guide._hass.callWS = async (message) => {
    if (message.type !== "config/device_registry/update") throw new Error("gone");
    return callWS(message);
  };
  await press("rename-save");
  assert.match(html(), /Renamed to Keys\.[\s\S]*<strong>Keys<\/strong>/);
  assert.doesNotMatch(html(), /data-rename-text/);
});

test("a redraw keeps what was selected", async () => {
  const { guide, press } = await renamer();
  await press("rename", { rename: "id-bb" });
  const kept = [];
  guide.shadowRoot.querySelector('[data-key="rename-text"]').setSelectionRange = (...range) => kept.push(range);
  guide.shadowRoot.activeElement = { dataset: { key: "rename-text" }, selectionStart: 0, selectionEnd: 10 };
  guide._render();
  assert.deepEqual(kept, [[0, 10]]);
});

test("the choice is saved before the names, so closing the guide loses neither", async () => {
  const { guide, sent, saved, name } = await finding();
  name("Tag");
  guide._choices = ["BB", "CC"];
  const { callWS } = guide._hass;
  let savedFirst;
  guide._hass.callWS = async (message) => {
    savedFirst ??= saved.length;
    guide.disconnectedCallback();
    return callWS(message);
  };
  assert.equal(await guide._saveChoices(), true);
  assert.equal(savedFirst, 1);
  assert.deepEqual(saved, [["BB", "CC"]]);
  assert.deepEqual(sent, [["id-bb", "Tag"]]);
  // Done, so it isn't waited for as a new one is.
  assert.equal(namingSays(), "");
});

test("a name refused after the choice was saved is tried again with the new ones", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guide, sent, name } = await finding();
  const { callWS } = guide._hass;
  let refuse = true;
  guide._hass.callWS = async (message) => {
    if (refuse && message.type === "config/device_registry/update") throw new Error("no");
    return callWS(message);
  };
  name("Tag");
  guide._choices = ["BB", "CC"];
  assert.equal(await guide._saveChoices(), true);
  assert.equal(guide._busy, false);
  assert.match(namingSays(), /^Naming Tag/);
  refuse = false;
  t.mock.timers.tick(5000);
  await settle();
  assert.deepEqual(sent, [["id-bb", "Tag"]]);
  assert.equal(namingSays(), "");
});

test("with one of two names refused, the other stays shown and can be put back", async () => {
  const { guide, sent, name } = await finding();
  guide._chooser.options.unshift({ value: "AA", label: "[AA] " });
  guide._chooser.chosen = ["AA", "BB"];
  guide._choices = ["AA", "BB"];
  const { callWS } = guide._hass;
  let refuse = true;
  guide._hass.callWS = async (message) => {
    if (refuse && message.device_id === "id-bb") throw new Error("no");
    return callWS(message);
  };
  const first = (value) => guide._onFilter({ target: { dataset: { naming: "AA" }, value } });
  first("New");
  name("Tag");
  assert.equal(await guide._saveChoices(), false);
  assert.deepEqual(guide._names.get("AA"), { name: "New", typed: false });
  assert.equal(guide._data.devices.find((d) => d.address === "aa").name, "New");
  refuse = false;
  first("aa");
  assert.equal(await guide._saveChoices(), true);
  assert.deepEqual(sent, [["id-aa", "New"], ["id-aa", "aa"], ["id-bb", "Tag"]]);
});

test("saving another step's ticks shuts the box as it moves on", async () => {
  const { guide, press } = await renamer();
  await press("rename", { rename: "id-bb" });
  await guide._saveAndShow(async () => true, {});
  assert.equal(guide._current, 3);
  assert.equal(guide._renaming, null);
});
