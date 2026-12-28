// The Bermuda guide's device list (#1127): how choices are joined with what is
// heard, ordered, hidden and kept up to date. Everything here is made up.
import assert from "node:assert/strict";
import test, { afterEach } from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
const node = () => ({ innerHTML: "", textContent: "", removeAttribute() {}, toggleAttribute() {}, setAttribute() {}, focus() {} });
let onScreen = [];
globalThis.HTMLElement = class {
  attachShadow() {
    const parts = new Map();
    this.shadowRoot = {
      addEventListener() {},
      querySelectorAll: () => onScreen,
      querySelector: (selector) => parts.get(selector) ?? parts.set(selector, node()).get(selector),
    };
  }
  addEventListener() {}
  dispatchEvent() {}
};
const defined = new Map();
globalThis.customElements = { get: (tag) => defined.get(tag), define: (tag, type) => defined.set(tag, type) };
const listeners = {};
globalThis.document = {
  hidden: false,
  addEventListener: (type, f) => (listeners[type] = f),
  removeEventListener: (type) => delete listeners[type],
};

const panel = "../../custom_components/area_occupancy/frontend/panel";
const list = await import(`${panel}/bermuda-list.js`);
const { STEPS } = await import(`${panel}/bermuda-steps.js`);
await import(`${panel}/bermuda-guide.js`);

const CTX = {
  area: (id) => ({ kit: "Kitchen", hall: "Hall" })[id] ?? id,
  name: () => "Sam",
  receiver: () => "Spare proxy",
};
const signal = (rssi, area_id = "kit", device_id = `p-${area_id}`) => ({ device_id, area_id, rssi });
const heard = (value, more = {}) => ({
  value,
  kind: "other",
  name: null,
  area_id: null,
  maker: null,
  maker_certain: false,
  type: null,
  likely: null,
  signals: [signal(-60)],
  age: 3,
  changes: false,
  beacon: null,
  people: [],
  transmitting: null,
  power: null,
  ...more,
});
const option = (value, name = "") => ({ value, label: `[${value}] ${name}` });
const phone = (value, more = {}) => heard(value, { kind: "phone", name: "Sam's phone", people: ["person.sam"], transmitting: true, power: "medium", ...more });

const FOUND = [
  heard("AA:01", { signals: [signal(-70, "hall")] }),
  heard("AA:02", { signals: [signal(-50)] }),
  heard("AA:03", { kind: "known", name: "Scales", area_id: "hall" }),
  heard("AA:04", { signals: [signal(-90)] }),
  heard("AA:05", { age: 500, signals: [] }),
  heard("AA:06", { changes: true, type: "Google or Android device" }),
  heard("AA:07", { changes: true, type: "Google or Android device" }),
  heard("AA:08", { maker: "Espressif chip", maker_certain: true, likely: { name: "Lounge <Soundbar>", strong: true, reason: "name" } }),
  phone("BEEF_1_2"),
];
const OPTIONS = ["AA:01", "AA:02", "AA:03", "AA:04", "AA:05", "AA:06", "AA:07", "AA:08", "AA:09"].map((v) => option(v));
const map = (rows) => new Map(rows.map((d) => [d.value.toLowerCase(), d]));
const chooser = (chosen = [], options = OPTIONS) => ({ options, chosen });
const html = (ticks = [], view = { filter: "", all: false }, found = FOUND, options = OPTIONS) =>
  list.foundHtml(chooser(ticks, options), ticks, map(found), view, CTX);
/** Each row's value and whether it starts hidden, in order. */
const order = (text) => [...text.matchAll(/<label class="check carried found"( hidden)?[^>]*data-value="([^"]*)"/g)].map((m) => `${m[2]}${m[1] ? " (hidden)" : ""}`);

test("chosen, then phones, known, probable, then by the proxy that hears best", () => {
  const out = html(["AA:04"]);
  assert.deepEqual(order(out), [
    "AA:04",
    "BEEF_1_2",
    "AA:03",
    "AA:08",
    "AA:02",
    "AA:01",
    "AA:05 (hidden)",
    "AA:09 (hidden)",
    "AA:06 (hidden)",
    "AA:07 (hidden)",
  ]);
  const headings = [...out.matchAll(/<h4>([^<]*)<\/h4>/g)].map((m) => m[1]);
  assert.deepEqual(headings, ["Chosen", "Phones", "In Home Assistant", "Probably in Home Assistant", "Heard best in Kitchen", "Heard best in Hall", "Not heard now", "Changing address"]);
  assert.match(out, /2 Google or Android devices that keep changing address/);
  // Changing rows stay shut in their groups, so they aren't "more".
  assert.match(out, />Show 2 more</);
  assert.match(out, /Weak and quiet devices are hidden, and 2 that keep changing address\./);
});

test("a ticked row is never hidden, and searching and Show more reach all", () => {
  const ticked = order(html(["AA:04", "AA:05", "AA:06"]));
  assert.ok(["AA:04", "AA:05", "AA:06"].every((v) => ticked.includes(v)));
  assert.ok(order(html([], { filter: "", all: true })).every((v) => !v.endsWith("(hidden)")));
  const searched = order(html([], { filter: "google", all: false })).filter((v) => !v.endsWith("(hidden)"));
  assert.deepEqual(searched, ["AA:06", "AA:07"]);
});

test("what each row says, with no label empty and no stand-in names", () => {
  const rows = list.joinRows(
    chooser([], [option("AA:09", "bermuda_aa_09"), option("AA:05", "made_up_aa_05"), option("AA:0A", "Kettle (Random MAC)"), { value: "BEEF_9_9", label: "iBeacon: BEEF_9_9 [AA:0B] " }]),
    [],
    map([heard("AA:05", { maker: "Made-up", maker_certain: false })]),
    CTX
  );
  assert.deepEqual(rows.map((r) => r.title), ["Unnamed device", "Unnamed device", "Kettle", "Unnamed device"]);
  // Bermuda marks fixed addresses "(Random MAC)" too, so its mark isn't taken.
  assert.deepEqual(rows.map((r) => r.changing), [false, false, false, false]);
  assert.match(rows[1].notes.join(" "), /Maybe Made-up, going by its address/);
  const said = (data, under = "") => Object.values(list.signalParts(data, under, CTX)).join("|");
  assert.equal(said(FOUND[1], "p-kit"), "strong|Strong|-50 dBm|just now");
  assert.equal(said(FOUND[0], "p-kit"), "fair|Fair|-70 dBm|in Hall · just now");
  assert.equal(said(heard("x", { signals: [signal(-81, null)], age: 70 })), "weak|Weak|-81 dBm|by Spare proxy · 1 minute ago");
  assert.equal(said(undefined), "|||Not heard now");
  // The word goes with the colour, so colour isn't the only sign.
  assert.match(html(), /data-level="strong">Strong <span class="chip">-50 dBm<\/span> just now/);
});

test("a phone is listed even when Bermuda doesn't offer it, and can't be ticked", () => {
  const out = html([], undefined, [phone("BEEF_1_2", { signals: [], age: null, transmitting: false, power: "ultraLow" })]);
  const row = out.slice(out.indexOf('data-value="BEEF_1_2"'), out.indexOf("</label>", out.indexOf('data-value="BEEF_1_2"')));
  assert.match(row, /<input type="checkbox" disabled>/);
  // Quiet as it is, it isn't hidden.
  assert.deepEqual(order(out).filter((v) => v.startsWith("BEEF")), ["BEEF_1_2"]);
  assert.match(row, /Sam&#39;s phone[\s\S]*Not heard now[\s\S]*Carried by Sam\.[\s\S]*doesn&#39;t offer it yet[\s\S]*transmitter is off[\s\S]*uses more battery/);
  assert.doesNotMatch(html([], undefined, [phone("BEEF_1_2")]), /battery|transmitter is off/);
});

test("broadcast names are never markup", () => {
  const nasty = '<img src=x onerror=1>"';
  const out = html([], undefined, [heard("AA:01", { name: nasty, type: nasty, likely: { name: nasty, strong: true, reason: "name" } })]);
  assert.doesNotMatch(out, /<img/);
  assert.match(out, /&lt;img src=x onerror=1&gt;&quot;/);
});

test("painting changes the words where they are", () => {
  const signalNode = { innerHTML: "old", dataset: {} };
  const nameNode = { textContent: "old" };
  const row = { dataset: { value: "AA:02", under: "p-kit" }, hidden: false, querySelector: (s) => (s === ".signal" ? signalNode : nameNode) };
  list.paint({ querySelectorAll: () => [row] }, map([heard("AA:02", { name: "Lamp", signals: [signal(-55)] })]), CTX);
  assert.deepEqual([signalNode.innerHTML, signalNode.dataset.level, nameNode.textContent, row.hidden], ['Strong <span class="chip">-55 dBm</span> just now', "strong", "Lamp", false]);
  list.paint({ querySelectorAll: () => [row] }, map([]), CTX);
  assert.deepEqual([signalNode.innerHTML, signalNode.dataset.level], ["Not heard now", ""]);
  // A guess for a title isn't painted over with the device's own name.
  row.dataset.guess = "";
  list.paint({ querySelectorAll: () => [row] }, map([heard("AA:02", { name: "Other" })]), CTX);
  assert.equal(nameNode.textContent, "Lamp");
});

test("a strong guess is the title, a weak one a note", () => {
  const likely = (reason, strong = true) => ({ name: "Lounge Soundbar", area_id: "hall", strong, reason });
  const rows = list.joinRows(
    chooser([], [option("AA:01"), option("AA:02", "lounge  soundbar"), option("AA:03", "XY-200"), option("AA:04")]),
    [],
    map([
      heard("AA:01", { maker: "Made-up", maker_certain: true, likely: likely("address") }),
      heard("AA:02", { likely: likely("name") }),
      heard("AA:03", { likely: likely("address") }),
      heard("AA:04", { maker: "Made-up", maker_certain: true, likely: likely("maker", false) }),
    ]),
    CTX
  );
  assert.deepEqual(rows.map((r) => [r.title, r.notes.join(" ")]), [
    ["Probably Lounge Soundbar", "Made-up · their network addresses are close."],
    ["Probably Lounge Soundbar", "The same name."],
    ["Probably Lounge Soundbar", "XY-200 · their network addresses are close."],
    ["Made-up", "Could be Lounge Soundbar: the only Made-up device in Hall."],
  ]);
});

test("sorted by strength or by when heard, everything is one list", () => {
  const found = [
    heard("AA:01", { signals: [signal(-70)], age: 1 }),
    heard("AA:02", { signals: [signal(-40)], age: 500 }),
    heard("AA:03", { signals: [signal(-50)], age: 30 }),
    heard("AA:04", { signals: [signal(-60)], age: 9, changes: true }),
  ];
  const sorted = (sort) => order(html([], { filter: "", all: true, sort }, found, ["AA:01", "AA:02", "AA:03", "AA:04", "AA:05"].map((v) => option(v))));
  // A strength from long ago says nothing about now.
  assert.deepEqual(sorted("signal"), ["AA:03", "AA:04", "AA:01", "AA:02", "AA:05"]);
  assert.deepEqual(sorted("heard"), ["AA:01", "AA:04", "AA:03", "AA:02", "AA:05"]);
});

test("the help follows the list, and the intro is one line", async () => {
  const { guide } = await opened();
  assert.match(body(guide), /<p>Tick the devices Bermuda should follow, then save\. Bermuda restarts\.<\/p>\s*<div class="choose-bar">[\s\S]*<\/label>[\s\S]*data-none hidden[\s\S]*Phone or watch not listed/);
});

test("the dialog is big only while choosing, and sorting waits to be chosen", async () => {
  const { guide } = await opened();
  const marks = [];
  guide.shadowRoot.querySelector(".sheet").toggleAttribute = (name, on) => marks.push(`${name} ${on}`);
  guide._onChange({ target: { dataset: { sort: "" }, value: "signal" } });
  assert.match(body(guide), /<option value="signal" selected>[\s\S]*<h4>Strongest signal<\/h4>/);
  await press(guide, "[data-refresh]");
  assert.match(body(guide), /<h4>Strongest signal<\/h4>/);
  await press(guide, "[data-cancel]");
  assert.deepEqual(marks, ["data-choosing true", "data-choosing true", "data-choosing false"]);
  await press(guide, "[data-choose]");
  assert.doesNotMatch(body(guide), /<h4>Strongest signal/);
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
const fake = ({ fails = false } = {}) => {
  const hass = {
    asked: 0,
    flows: [],
    options: OPTIONS,
    failFlow: false,
    held: null,
    states: {},
    areas: {},
    callApi: async (method, path, body) => {
      hass.flows.push(method);
      if (method === "DELETE") return {};
      if (body?.configured_devices) return { type: "create_entry" };
      if (hass.failFlow) throw new Error("Bermuda is away");
      if (body?.handler) return { type: "menu", flow_id: "f", menu_options: ["selectdevices"] };
      return { type: "form", step_id: "selectdevices", data_schema: [{ name: "configured_devices", default: [], selector: { select: { multiple: true, options: hass.options } } }] };
    },
    callWS: async (message) => {
      if (message.type !== "area_occupancy/bermuda_devices") return structuredClone(DATA);
      hass.asked++;
      await hass.held;
      if (fails) throw new Error("no");
      return { devices: FOUND };
    },
  };
  return hass;
};
const press = (guide, selector) => guide._onClick({ target: { closest: (s) => (s === selector ? { dataset: { step: "0" } } : null) } });
const body = (guide) => guide.shadowRoot.querySelector(".body").innerHTML;
const settle = () => new Promise((resolve) => setImmediate(resolve));
const made = [];
afterEach(() => made.splice(0).forEach((guide) => guide.disconnectedCallback()));
const opened = async (parts) => {
  const hass = fake(parts);
  const guide = new (defined.get("aod-bermuda-guide"))();
  made.push(guide);
  guide.connectedCallback();
  await guide.open(hass);
  guide._go(2);
  await press(guide, "[data-choose]");
  return { guide, hass };
};
const tick = async (t, hass) => {
  const before = hass.asked;
  t.mock.timers.tick(5000);
  await settle();
  return hass.asked - before;
};

test("the signals are read only while the list is on screen", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const leave of [
    (guide) => press(guide, "[data-step]"),
    (guide) => press(guide, "[data-cancel]"),
    (guide) => guide.disconnectedCallback(),
  ]) {
    const { guide, hass } = await opened();
    assert.equal(await tick(t, hass), 1);
    assert.equal(await tick(t, hass), 1);
    await leave(guide);
    assert.equal(await tick(t, hass), 0);
  }
  const { guide, hass } = await opened();
  globalThis.document.hidden = true;
  listeners.visibilitychange();
  assert.equal(await tick(t, hass), 0);
  globalThis.document.hidden = false;
  listeners.visibilitychange();
  assert.equal(await tick(t, hass), 1);
});

test("a reading leaves the list, ticks and search alone", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guide, hass } = await opened();
  guide._onChange({ target: { dataset: { choice: "AA:02" }, checked: true } });
  const drawn = body(guide);
  await tick(t, hass);
  assert.equal(body(guide), drawn);
  assert.deepEqual(guide._choices, ["AA:02"]);
});

test("Check again redraws with the ticks and search kept", async () => {
  const { guide, hass } = await opened();
  guide._onChange({ target: { dataset: { choice: "AA:02" }, checked: true } });
  guide._filter = "aa";
  await press(guide, "[data-refresh]");
  assert.deepEqual([guide._choices, guide._filter], [["AA:02"], "aa"]);
  assert.match(body(guide), /<h4>Chosen<\/h4>[\s\S]*data-choice="AA:02"[^>]* checked/);
  // The old flow is dropped, not the new one.
  assert.equal(hass.flows.filter((m) => m === "DELETE").length, 1);
});

test("without the command it is Bermuda's own list", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { guide, hass } = await opened({ fails: true });
  assert.match(body(guide), /data-choice="AA:01"/);
  assert.doesNotMatch(body(guide), /found|<h4>/);
  assert.equal(await tick(t, hass), 0);
});

const hold = (hass) => {
  let release;
  hass.held = new Promise((resolve) => (release = resolve));
  return async () => {
    hass.held = null;
    release();
    await settle();
  };
};
const deleted = (hass) => hass.flows.filter((m) => m === "DELETE").length;

test("why nothing is in view, and what Show more will show", () => {
  const weak = [heard("AA:01", { signals: [signal(-90)] })];
  const one = [option("AA:01")];
  const quiet = html([], undefined, weak, one);
  assert.match(quiet, /data-none>Only weak, quiet or changing devices were found\.<\/p>\s*<p class="hint" data-more-note>[\s\S]*>Show 1 more</);
  assert.match(html([], { filter: "zzz", all: false }, weak, one), /data-none>Nothing matches your search\.</);
  assert.match(html([], { filter: "", all: true }, weak, one), /data-none hidden>[\s\S]*hidden data-more-note>/);
  const moving = html([], undefined, [heard("AA:01", { changes: true })], one);
  assert.match(moving, /1 device that keeps changing address is hidden\./);
  assert.match(moving, />Show changing devices</);
});

test("a broadcast name keeps its capitals", () => {
  const rows = list.joinRows(
    chooser([], [option("AA:01", "iPhone")]),
    [],
    map([heard("AA:01", { likely: { name: "Lamp", strong: true, reason: "name" } })]),
    CTX
  );
  assert.deepEqual(rows[0].notes, ["iPhone · the same name."]);
});

/** Just enough of the drawn list for applyView. */
const drawn = () => {
  const row = (label, { ticked = false, hide = false } = {}) => {
    const box = { checked: ticked };
    return { box, hidden: hide, dataset: { label, ...(hide ? { hide: "" } : {}) }, querySelector: () => box };
  };
  const group = (localName, rows) => ({
    localName,
    open: false,
    hidden: false,
    dataset: {},
    querySelector: (s) => (s === "input:checked" ? rows.find((r) => r.box.checked) : rows.find((r) => !r.hidden)) ?? null,
  });
  const rows = [row("Lamp"), row("Weak thing", { hide: true }), row("Rover", { hide: true })];
  const groups = [group("section", rows.slice(0, 2)), group("details", rows.slice(2))];
  const nodes = { "[data-more]": { dataset: { count: "1" } }, "[data-more-note]": {}, "[data-none]": {} };
  const root = { querySelectorAll: (s) => (s === ".found" ? rows : groups), querySelector: (s) => nodes[s] };
  return { root, rows, groups, nodes, view: (filter = "", all = false) => list.applyView(root, { filter, all }) };
};
const shownRows = ({ rows }) => rows.filter((r) => !r.hidden).map((r) => r.dataset.label);

test("searching and Show more change what is in view", () => {
  const at = drawn();
  const { nodes, view } = at;
  view("rov");
  assert.deepEqual(shownRows(at), ["Rover"]);
  assert.deepEqual([nodes["[data-more]"].hidden, nodes["[data-more-note]"].hidden, at.groups[0].hidden], [true, true, true]);
  view("zzz");
  assert.deepEqual([nodes["[data-none]"].hidden, nodes["[data-none]"].textContent], [false, "Nothing matches your search."]);
  view();
  assert.deepEqual(shownRows(at), ["Lamp"]);
  assert.deepEqual([nodes["[data-none]"].hidden, nodes["[data-more-note]"].hidden, nodes["[data-more]"].textContent], [true, false, "Show 1 more"]);
  view("", true);
  assert.deepEqual(shownRows(at), ["Lamp", "Weak thing", "Rover"]);
  assert.deepEqual([nodes["[data-more-note]"].hidden, nodes["[data-more]"].textContent], [true, "Show fewer"]);
});

test("a group never closes over a tick, nor one opened by hand", () => {
  const { rows, groups, view } = drawn();
  const details = groups[1];
  view("rov");
  assert.equal(details.open, true);
  view();
  assert.equal(details.open, false);
  view("rov");
  rows[2].box.checked = true;
  view();
  assert.deepEqual([details.open, rows[2].hidden, details.hidden], [true, false, false]);
  rows[2].box.checked = false;
  details.open = true;
  delete details.dataset.auto;
  view("rov");
  view();
  assert.equal(details.open, true);
});

test("a group opened by hand stays open through a redraw", async () => {
  const { guide } = await opened();
  onScreen = [{ dataset: { sum: "Google or Android device" } }];
  guide._render();
  onScreen = [];
  assert.match(body(guide), /data-sum="Google or Android device" open/);
});

test("Check again names the ticks Bermuda no longer offers", async () => {
  const { guide, hass } = await opened();
  for (const choice of ["AA:02", "AA:03"]) guide._onChange({ target: { dataset: { choice }, checked: true } });
  hass.options = OPTIONS.filter((o) => o.value !== "AA:03");
  await press(guide, "[data-refresh]");
  assert.deepEqual(guide._choices, ["AA:02"]);
  assert.match(body(guide), /Bermuda no longer offers Scales, so it isn&#39;t ticked now\./);
});

test("a failed Check again says so, keeps the ticks, and Save still works", async () => {
  const { guide, hass } = await opened();
  const error = guide.shadowRoot.querySelector(".error");
  guide._onChange({ target: { dataset: { choice: "AA:02" }, checked: true } });
  hass.failFlow = true;
  await press(guide, "[data-refresh]");
  assert.equal(error.textContent, "Couldn't check again (Bermuda is away). Your ticks are kept.");
  assert.deepEqual([guide._choices, deleted(hass)], [["AA:02"], 0]);
  hass.failFlow = false;
  guide._all = true;
  await press(guide, "[data-save]");
  assert.deepEqual([guide._chooser, guide._all], [null, false]);
  assert.match(body(guide), /Saved\. Bermuda is restarting/);
});

test("a reply that comes after the guide has gone is dropped", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  // While it opens.
  const late = fake();
  let release = hold(late);
  const guide = new (defined.get("aod-bermuda-guide"))();
  made.push(guide);
  await guide.open(late);
  guide._go(2);
  const opening = press(guide, "[data-choose]");
  await settle();
  guide.disconnectedCallback();
  await release();
  await opening;
  assert.deepEqual([guide._chooser, guide._found, deleted(late)], [null, null, 1]);
  // While it checks again.
  const again = await opened();
  release = hold(again.hass);
  const checking = press(again.guide, "[data-refresh]");
  await settle();
  again.guide.disconnectedCallback();
  await release();
  await checking;
  assert.deepEqual([again.guide._chooser, again.guide._found, deleted(again.hass)], [null, null, 2]);
  // While it reads the signals.
  const polled = await opened();
  release = hold(polled.hass);
  assert.equal(await tick(t, polled.hass), 1);
  polled.guide.disconnectedCallback();
  await release();
  assert.equal(polled.guide._found, null);
  assert.equal(await tick(t, polled.hass), 0);
});

test("there is only ever one reading at a time", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { hass } = await opened();
  // Shown while already reading on a timer: no second timer.
  listeners.visibilitychange();
  const release = hold(hass);
  assert.equal(await tick(t, hass), 1);
  // Hidden and shown while the reply is slow: no second request.
  for (const hidden of [true, false]) {
    globalThis.document.hidden = hidden;
    listeners.visibilitychange();
  }
  assert.equal(await tick(t, hass), 0);
  await release();
  assert.equal(await tick(t, hass), 1);
});

test("a list opened on a hidden page isn't read until it shows", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  globalThis.document.hidden = true;
  const { hass } = await opened();
  assert.equal(await tick(t, hass), 0);
  globalThis.document.hidden = false;
  listeners.visibilitychange();
  assert.equal(await tick(t, hass), 1);
});

test("Bermuda's own list says when a search finds nothing", async () => {
  const { guide } = await opened({ fails: true });
  assert.match(body(guide), /data-none hidden/);
  guide._filter = "zzz";
  guide._render();
  assert.match(body(guide), /data-none>Nothing matches your search\.</);
  const node = guide.shadowRoot.querySelector("[data-none]");
  onScreen = [{ dataset: { label: "Lamp" } }];
  guide._onFilter({ target: { dataset: { filter: "" }, value: "zzz" } });
  assert.equal(node.hidden, false);
  guide._onFilter({ target: { dataset: { filter: "" }, value: "lam" } });
  onScreen = [];
  assert.equal(node.hidden, true);
});

test("a device out of range says when it was last heard", () => {
  assert.equal(list.signalParts({ signals: [], age: 300 }, "", CTX).rest, "Last heard 5 minutes ago");
});
