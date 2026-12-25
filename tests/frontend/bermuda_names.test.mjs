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
  addEventListener() {}
  dispatchEvent() {}
};
const defined = new Map();
globalThis.customElements = { get: (tag) => defined.get(tag), define: (tag, type) => defined.set(tag, type) };
globalThis.document = { hidden: false, addEventListener() {}, removeEventListener() {} };

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { firstName, nameField, nameWhenThere, namingSays, namingSeen } = await import(`${panel}/bermuda-names.js`);
const { foundHtml } = await import(`${panel}/bermuda-list.js`);
const { STEPS } = await import(`${panel}/bermuda-guide.js`);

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
  distances: { devices: [] },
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
