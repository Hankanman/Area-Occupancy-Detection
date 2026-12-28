// "Which one is this?" in the Bermuda guide (#1127): the device whose signal
// rises when it is held next to a proxy. Everything here is made up.
import assert from "node:assert/strict";
import test, { afterEach } from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
const node = () => ({ innerHTML: "", textContent: "", removeAttribute() {}, toggleAttribute() {}, setAttribute() {}, focus() {} });
globalThis.HTMLElement = class {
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
const listeners = {};
globalThis.document = { hidden: false, addEventListener: (type, f) => (listeners[type] = f), removeEventListener() {} };

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { AWAY_READINGS, findHtml, findSays, matches, newFind, startFind, takeReading } = await import(`${panel}/bermuda-find.js`);
const { STEPS } = await import(`${panel}/bermuda-steps.js`);
await import(`${panel}/bermuda-guide.js`);

const heard = (value, signals, more = {}) => ({
  value,
  kind: "other",
  name: null,
  maker: null,
  likely: null,
  age: 2,
  changes: false,
  beacon: null,
  people: [],
  ...more,
  signals: Object.entries(signals).map(([device_id, rssi]) => ({ device_id, area_id: device_id, rssi })),
});
const map = (...rows) => new Map(rows.map((d) => [d.value.toLowerCase(), d]));
const CTX = { area: (id) => id, name: () => "Sam", receiver: () => "a proxy" };
const CHOOSER = { options: ["AA", "BB", "CC"].map((v) => ({ value: v, label: `[${v}] ` })), chosen: [] };
const html = (find, found = map(), ticks = []) => findHtml(find, CHOOSER, ticks, found, CTX);
/** Listened to `found` with the device away, and ready for it to come close. */
const afterAway = (...rows) => {
  const find = startFind();
  for (let i = 0; i < AWAY_READINGS; i++) takeReading(find, map(...rows));
  return find;
};

const afterFound = () => {
  const find = afterAway(heard("AA", { hall: -85 }));
  const found = map(heard("AA", { hall: -45 }));
  takeReading(find, found);
  return { find, found };
};

test("nothing is taken in before Start, then it listens away before close", () => {
  const find = newFind();
  assert.equal(takeReading(find, map(heard("AA", { hall: -40 }))), false);
  assert.match(html(find), /at least 3 metres[\s\S]*data-find-start/);
  const started = startFind();
  assert.match(html(started), /Stay there/);
  const drawn = Array.from({ length: AWAY_READINGS }, () => takeReading(started, map()));
  assert.deepEqual(drawn, [...Array(AWAY_READINGS - 1).fill(false), true]);
  assert.match(html(started), /hold it right next to a proxy[\s\S]*Listening/);
});

test("the one that rose most comes first, not the strongest", () => {
  const find = afterAway(heard("AA", { hall: -80 }), heard("BB", { hall: -45 }), heard("CC", { hall: -72 }));
  const found = map(heard("AA", { hall: -45 }), heard("BB", { hall: -40 }), heard("CC", { hall: -55 }));
  assert.equal(takeReading(find, found), true);
  assert.deepEqual(matches(find), ["aa", "cc"]);
  const out = html(find, found, ["AA"]);
  assert.match(out, /The first one is probably it/);
  assert.match(out, /data-choice="AA"[^>]* checked[\s\S]*data-choice="CC"/);
  assert.doesNotMatch(out, /data-choice="BB"/);
});

test("the rise is on one proxy, and one that didn't hear it before counts", () => {
  const find = afterAway(heard("AA", { hall: -50 }), heard("BB", { hall: -50 }));
  takeReading(find, map(heard("AA", { hall: -75, study: -48 }), heard("BB", { hall: -50, study: -78 })));
  assert.deepEqual(matches(find), ["aa"]);
});

test("the strongest of the readings away is the one to beat", () => {
  const find = startFind();
  for (const rssi of [-85, -60, -85]) takeReading(find, map(heard("AA", { hall: rssi })));
  takeReading(find, map(heard("AA", { hall: -50 })));
  assert.deepEqual(matches(find), []);
});

test("weak, old and beacon-sending rows never match", () => {
  const find = afterAway();
  takeReading(
    find,
    map(heard("AA", { hall: -71 }), heard("BB", { hall: -40 }, { age: 21 }), heard("CC", { hall: -40 }, { beacon: "BEEF_1_2" }), heard("DD", { hall: -40 }, { age: null }))
  );
  assert.deepEqual(matches(find), []);
});

test("a match stays once its device is taken away again, and only news is drawn", () => {
  const find = afterAway(heard("AA", { hall: -80 }));
  assert.equal(takeReading(find, map(heard("AA", { hall: -45 }))), true);
  assert.equal(takeReading(find, map(heard("AA", { hall: -44 }))), false);
  assert.equal(takeReading(find, map(heard("AA", { hall: -80 }))), false);
  assert.deepEqual(matches(find), ["aa"]);
});

test("a dip in the signal doesn't change the order", () => {
  const find = afterAway();
  takeReading(find, map(heard("AA", { hall: -40 }), heard("BB", { hall: -55 })));
  assert.equal(takeReading(find, map(heard("AA", { hall: -68 }), heard("BB", { hall: -55 }))), false);
  assert.deepEqual(matches(find), ["aa", "bb"]);
});

test("a stranger that takes a new address beside a proxy isn't named over yours", () => {
  const find = afterAway(heard("AA", { hall: -80 }));
  const stranger = heard("DD", { hall: -50 }, { changes: true });
  const found = map(stranger, heard("AA", { hall: -45 }));
  takeReading(find, map(stranger));
  assert.match(html(find, map(stranger)), /keeps changing its address/);
  assert.equal(takeReading(find, found), true);
  assert.deepEqual(matches(find), ["aa"]);
  assert.match(html(find, found), /This is probably it/);
});

test("a match nothing is heard of any more leaves no claim without a row", () => {
  const find = afterAway();
  takeReading(find, map(heard("EE", { hall: -40 })));
  assert.match(html(find, map()), /Listening/);
  assert.doesNotMatch(html(find, map()), /probably it/);
});

test("a screen reader is told each stage and the result", () => {
  const says = (find, found = map()) => findSays(find, CHOOSER, [], found, CTX);
  assert.equal(says(null), "");
  assert.equal(says(newFind()), "");
  assert.match(says(startFind()), /Stay there/);
  const find = afterAway();
  assert.match(says(find), /hold it right next to a proxy/);
  const found = map(heard("AA", { hall: -40 }, { name: "Watch" }));
  takeReading(find, found);
  assert.match(says(find, found), /probably it.*Watch/);
});

test("one Bermuda follows already is said to be, with a box for its name", () => {
  const { find, found } = afterFound();
  const show = (chosen, ticks) => findHtml(find, { ...CHOOSER, chosen }, ticks, found, { ...CTX, find });
  assert.match(show(["AA"], ["AA"]), /probably it\. Bermuda follows it already[\s\S]*data-naming="AA"/);
  assert.match(show([], []), /Tick it to have Bermuda follow it/);
  assert.doesNotMatch(show([], []), /data-naming/);
  // Ticked a moment ago isn't followed yet.
  assert.match(show([], ["AA"]), /Tick it to have Bermuda follow it[\s\S]*data-naming="AA"/);
});

test("two that rose alike aren't called certain", () => {
  const find = afterAway();
  const found = map(heard("AA", { hall: -45 }), heard("BB", { hall: -50 }));
  takeReading(find, found);
  assert.match(html(find, found), /More than one came closer/);
});

test("no match for a while says what may be wrong, once", () => {
  const find = afterAway();
  const drawn = Array.from({ length: 10 }, () => takeReading(find, map()));
  assert.equal(drawn.filter(Boolean).length, 1);
  assert.match(html(find), /Nothing has come closer yet/);
});

test("one Bermuda doesn't offer is shown and says so, and names are escaped", () => {
  const find = afterAway();
  const found = map(heard("EE", { hall: -40 }, { name: "<b>Tag" }));
  takeReading(find, found);
  const out = html(find, found);
  assert.match(out, /&lt;b&gt;Tag/);
  assert.match(out, /type="checkbox" disabled/);
  assert.match(out, /doesn&#39;t offer it yet|doesn't offer it yet/);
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
const fake = () => {
  const hass = {
    rssi: -85,
    states: {},
    areas: {},
    callApi: async (method, path, body) => {
      if (method === "DELETE") return {};
      if (body?.handler) return { type: "menu", flow_id: "f", menu_options: ["selectdevices"] };
      return { type: "form", step_id: "selectdevices", data_schema: [{ name: "configured_devices", default: [], selector: { select: { multiple: true, options: CHOOSER.options } } }] };
    },
    callWS: async (message) =>
      message.type === "area_occupancy/bermuda_devices" ? { devices: [heard("AA", { hall: hass.rssi }), heard("BB", { hall: -50 })] } : structuredClone(DATA),
  };
  return hass;
};
const press = (guide, selector) => guide._onClick({ target: { closest: (s) => (s === selector ? { dataset: {} } : null) } });
const body = (guide) => guide.shadowRoot.querySelector(".body").innerHTML;
const made = [];
afterEach(() => made.splice(0).forEach((guide) => guide.disconnectedCallback()));

test("in the guide: found by its rise, ticked, and still ticked back in the list", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const wait = async (ms) => {
    t.mock.timers.tick(ms);
    await new Promise((resolve) => setImmediate(resolve));
  };
  const hass = fake();
  const guide = new (defined.get("aod-bermuda-guide"))();
  made.push(guide);
  await guide.open(hass);
  guide._go(2);
  await press(guide, "[data-choose]");
  assert.match(body(guide), /data-find[\s>]/);
  await press(guide, "[data-find]");
  await press(guide, "[data-find-start]");
  // Read more often than the list is.
  for (let i = 0; i < AWAY_READINGS; i++) await wait(2000);
  assert.match(body(guide), /Listening/);
  hass.rssi = -45;
  await wait(2000);
  assert.match(body(guide), /This is probably it[\s\S]*data-choice="AA"/);
  guide._onChange({ target: { dataset: { choice: "AA" }, checked: true } });
  await press(guide, "[data-find-back]");
  assert.match(body(guide), /<h4>Chosen<\/h4>[\s\S]*data-choice="AA"[^>]* checked/);
  // Leaving the step forgets it.
  await press(guide, "[data-find]");
  guide._go(2);
  assert.equal(guide._find, null);
});

test("in the guide: hidden while listening away, it starts listening afresh", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const guide = new (defined.get("aod-bermuda-guide"))();
  made.push(guide);
  guide.connectedCallback();
  await guide.open(fake());
  guide._go(2);
  await press(guide, "[data-choose]");
  await press(guide, "[data-find]");
  await press(guide, "[data-find-start]");
  assert.match(guide.shadowRoot.querySelector(".say").textContent, /Stay there/);
  t.mock.timers.tick(2000);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(guide._find.readings, 1);
  globalThis.document.hidden = true;
  listeners.visibilitychange();
  globalThis.document.hidden = false;
  listeners.visibilitychange();
  assert.deepEqual([guide._find.stage, guide._find.readings, guide._find.away.size], ["away", 0, 0]);
  // Check again and saving both keep the options flow and the ticks right.
  guide._onChange({ target: { dataset: { choice: "AA" }, checked: true } });
  await press(guide, "[data-refresh]");
  assert.deepEqual([guide._find.stage, guide._choices], ["away", ["AA"]]);
  await guide._saveChoices();
  assert.deepEqual([guide._find, guide._chooser], [null, null]);
});
