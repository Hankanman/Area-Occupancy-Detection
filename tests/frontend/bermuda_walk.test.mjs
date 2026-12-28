// The walk test (#1109): the room Bermuda gives now, the rooms it has given,
// and that it only listens while its step is on screen.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
const node = () => ({
  innerHTML: "",
  textContent: "",
  writes: 0,
  removeAttribute() {},
  toggleAttribute() {},
  setAttribute() {},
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
const { follow, newWalk, walkDevices, walkHtml, walkNow } = await import(`${panel}/bermuda-walk.js`);
const { walkDuration } = await import(`${panel}/format.js`);
const { firstUnfinished, listHtml } = await import(`${panel}/bermuda-steps.js`);
await import(`${panel}/bermuda-guide.js`);

const AT = Date.parse("2026-01-01T12:00:00Z");
const at = (s) => new Date(AT + s * 1000).toISOString();
/** An "Area" sensor's state: the text is a name, the attribute says which. */
const sensor = (area, s = 0, state = area ? `The ${area}` : "unknown") => ({ state, last_changed: at(s), attributes: area ? { area_id: area } : {} });
const DEVICE = { device_id: "w", name: "<Watch>", status: "present", ticked: true, area_sensor: "sensor.w_area" };
const DATA = {
  bermuda: { state: "ready", entry_id: "e" },
  settle_seconds: 10,
  receivers: [{ area_id: "hall" }, { area_id: "kitchen" }, { area_id: "study" }, { area_id: null }],
  devices: [DEVICE],
  steps: { bermuda: "done", receivers: "done", devices: "done", people: "done", placement: "done", distances: "done", walk: "open" },
};
const CTX = { area: (id) => id[0].toUpperCase() + id.slice(1), now: AT };

test("a walk never makes a finished setup look unfinished", () => {
  assert.equal(firstUnfinished(DATA.steps), 0);
  assert.equal(firstUnfinished({ ...DATA.steps, walk: "blocked" }), 0);
  assert.match(listHtml(DATA.steps, 0), /7\. Walk test: Any time, optional/);
});

test("only ticked devices with an Area sensor that is there can be walked", () => {
  const others = [{ ...DEVICE, ticked: false }, { ...DEVICE, area_sensor: null }, { ...DEVICE, status: "missing" }];
  assert.deepEqual(walkDevices({ devices: [DEVICE, ...others] }), [DEVICE]);
});

test("the room comes from the attribute, and each one left is a visit", () => {
  const walk = newWalk("w");
  assert.ok(follow(walk, sensor("hall", 0, "kitchen"), AT));
  assert.equal(walk.area, "hall");
  // The same room again, however its other attributes move, is the same visit.
  assert.ok(!follow(walk, sensor("hall", 5), AT));
  assert.ok(follow(walk, sensor("kitchen", 90), AT));
  assert.ok(follow(walk, sensor("study", 93), AT));
  assert.deepEqual(walk.visits, [{ area: "kitchen", ms: 3000 }, { area: "hall", ms: 90000 }]);
});

test("unknown, unavailable, gone or without an area is can't tell, and no visit", () => {
  for (const state of [sensor(null, 20), sensor("hall", 20, "unavailable"), sensor("hall", 20, "unknown"), undefined, { state: "Hall", attributes: {} }]) {
    const walk = newWalk("w");
    follow(walk, sensor("hall"), AT);
    assert.ok(follow(walk, state, AT + 20000));
    assert.equal(walk.area, null);
    assert.equal(walk.visits.length, 1);
    assert.equal(walkNow(walk, DATA, CTX, AT).room, "Bermuda can't tell right now");
    assert.equal(walkNow(walk, DATA, CTX, AT).time, "");
    // Back again: the gap isn't listed as somewhere it was.
    follow(walk, sensor("study", 30), AT);
    assert.equal(walk.visits.length, 1);
  }
});

test("a visit shorter than the backend's settle time is brief", () => {
  const walk = newWalk("w");
  for (const [area, s] of [["hall", 0], ["kitchen", 9], ["study", 19]]) follow(walk, sensor(area, s), AT);
  const items = (data) => walkNow(walk, data, CTX, AT).log.match(/<li>.*?<\/li>/g);
  const [kitchen, hall] = items(DATA);
  assert.match(kitchen, /Kitchen[\s\S]*10 s(?! · brief)/);
  assert.match(hall, /Hall[\s\S]*9 s · brief/);
  assert.match(items({ ...DATA, settle_seconds: 30 })[0], /brief/);
  assert.match(walkNow(walk, DATA, CTX, AT).log, /after 10 seconds/);
});

test("rooms Bermuda can name and hasn't are listed, and the list is kept short", () => {
  const walk = newWalk("w");
  follow(walk, sensor("hall"), AT);
  assert.match(walkNow(walk, DATA, CTX, AT).log, /Not visited yet: Kitchen, Study/);
  for (let i = 1; i <= 20; i++) follow(walk, sensor(i % 2 ? "kitchen" : "study", i * 20), AT);
  const { log } = walkNow(walk, DATA, CTX, AT);
  assert.equal(log.match(/<li>/g).length, 8);
  assert.doesNotMatch(log, /Not visited|brief/);
});

test("times read as seconds, then minutes, then hours", () => {
  assert.deepEqual([-500, 9999, 65000, 7440000].map(walkDuration), ["0 s", "9 s", "1 min 5 s", "2 h 4 min"]);
});

test("the step says what comes first", () => {
  const blocked = (changed) => walkHtml({ ...DATA, steps: { ...DATA.steps, walk: "blocked" }, ...changed }, CTX);
  assert.match(blocked({ bermuda: { state: "failed" } }), /Bermuda step first/);
  assert.match(blocked({ devices: [{ ...DEVICE, ticked: false }] }), /Tick a carried device first/);
  assert.match(blocked({ receivers: [{ area_id: null }] }), /Give a proxy an area first/);
  assert.match(blocked({ devices: [{ ...DEVICE, status: "sensor_off" }] }), /Area sensor first/);
  assert.match(blocked({ devices: [{ ...DEVICE, status: "missing" }] }), /aren't seen yet/);
});

test("one device needs no choice; with more, one is chosen", () => {
  const two = { ...DATA, devices: [DEVICE, { ...DEVICE, device_id: "p", name: "Phone" }] };
  assert.doesNotMatch(walkHtml(DATA, { ...CTX, walk: null }), /data-walk/);
  assert.match(walkHtml(DATA, { ...CTX, walk: null }), /&lt;Watch&gt;/);
  const choose = walkHtml(two, { ...CTX, walk: null });
  assert.equal(choose.match(/data-walk/g).length, 2);
  assert.doesNotMatch(choose, /walk-room/);
  const walk = newWalk("p");
  follow(walk, sensor("hall"), AT);
  const out = walkHtml(two, { ...CTX, walk });
  assert.match(out, /data-walk="p" data-key="walk-p" aria-pressed="true"/);
  assert.match(out, /class="walk-room" role="status">Hall</);
  assert.match(out, /Wrong room\?/);
});

const hassWith = (state) => ({ states: { "sensor.w_area": state }, areas: {}, callWS: async () => structuredClone(DATA) });
/** The guide on the walk step, with its timer under the test's control. */
const walking = async (t, data = DATA) => {
  t.mock.timers.enable({ apis: ["setInterval", "Date"], now: AT });
  const guide = new (defined.get("aod-bermuda-guide"))();
  await guide.open({ ...hassWith(sensor("hall")), callWS: async () => structuredClone(data) });
  guide._go(6);
  const part = (selector) => guide.shadowRoot.querySelector(selector);
  // Count what is written, as a live region would read it out.
  for (const selector of [".walk-room", ".walk-for", ".walk-log"]) {
    const el = part(selector);
    const key = selector === ".walk-log" ? "innerHTML" : "textContent";
    let value = "";
    Object.defineProperty(el, key, { get: () => value, set: (v) => ((value = v), el.writes++) });
  }
  return { guide, part };
};
const press = (guide, selector, more = {}) =>
  guide._onClick({ target: { closest: (s) => (s === selector ? { dataset: {}, ...more } : null) } });

test("a new state changes only the walk, and only a new room is read out", async (t) => {
  const { guide, part } = await walking(t);
  const body = part(".body").innerHTML;
  guide.hass = hassWith(sensor("hall"));
  t.mock.timers.tick(3000);
  assert.equal(part(".walk-room").writes, 1); // the counter's first write
  assert.equal(part(".walk-for").textContent, "for 3 s");
  guide.hass = hassWith(sensor("kitchen", 3));
  assert.equal(part(".walk-room").textContent, "kitchen");
  assert.equal(part(".walk-room").writes, 2);
  assert.match(part(".walk-log").innerHTML, /hall/);
  t.mock.timers.tick(5000);
  assert.equal(part(".walk-room").writes, 2);
  assert.equal(part(".walk-log").writes, 1);
  assert.equal(part(".body").innerHTML, body);
});

test("leaving the step or the guide stops it and forgets the walk", async (t) => {
  for (const leave of [(guide) => guide._go(0), (guide) => guide.disconnectedCallback()]) {
    const { guide, part } = await walking(t);
    leave(guide);
    const writes = part(".walk-for").writes;
    guide.hass = hassWith(sensor("kitchen", 3));
    t.mock.timers.tick(5000);
    assert.equal(part(".walk-for").writes, writes);
    assert.equal(guide._walk, null);
    assert.equal(guide._ticking, undefined);
    let ticks = 0;
    guide._paintWalk = () => ticks++;
    t.mock.timers.tick(5000);
    assert.equal(ticks, 0);
    t.mock.timers.reset();
  }
});

test("Check again keeps the walk; Start again clears its list", async (t) => {
  const { guide } = await walking(t);
  guide.hass = hassWith(sensor("kitchen", 20));
  await guide.refresh();
  assert.equal(guide._walk.visits.length, 1);
  const body = guide.shadowRoot.querySelector(".body");
  const before = body.innerHTML;
  body.innerHTML = "left alone";
  await press(guide, "[data-again]");
  assert.deepEqual([guide._walk.visits.length, guide._walk.area], [0, "kitchen"]);
  // Only the list changes, so the button that was pressed keeps the focus.
  assert.equal(body.innerHTML, "left alone");
  assert.doesNotMatch(guide.shadowRoot.querySelector(".walk-log").innerHTML, /<li>/);
  assert.match(before, /<li>/);
});

test("a redraw gives focus back to a button once it has drawn itself", async (t) => {
  const { guide } = await walking(t);
  const events = [];
  const button = { updateComplete: Promise.resolve().then(() => events.push("drawn")), focus: () => events.push("focus") };
  guide.shadowRoot.activeElement = { dataset: { key: "again" } };
  guide.shadowRoot.querySelector('[data-key="again"]');
  const find = guide.shadowRoot.querySelector;
  guide.shadowRoot.querySelector = (s) => (s === '[data-key="again"]' ? button : find(s));
  guide._render();
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(events, ["drawn", "focus"]);
});

test("picking another device starts its own walk", async (t) => {
  const two = { ...DATA, devices: [DEVICE, { ...DEVICE, device_id: "p", area_sensor: "sensor.p_area" }] };
  const { guide } = await walking(t, two);
  assert.equal(guide._walk, null);
  await press(guide, "[data-walk]", { dataset: { walk: "p" } });
  assert.equal(guide._walk.device, "p");
  assert.equal(guide._walk.area, null);
});

test("the page passes its states on to the open guide", () => {
  const source = readFileSync(new URL(`${panel}/area-occupancy-panel.js`, import.meta.url), "utf8");
  assert.match(source, /if \(this\._sheet\?\.localName === "aod-bermuda-guide"\) this\._sheet\.hass = hass;/);
});

test("a reading that lands after the guide is closed starts no walk", async (t) => {
  const { guide } = await walking(t);
  let reply;
  guide._hass = { ...hassWith(sensor("hall")), callWS: () => new Promise((resolve) => (reply = resolve)) };
  const reading = guide.refresh();
  Object.defineProperty(guide, "isConnected", { value: false });
  guide.disconnectedCallback();
  reply(structuredClone(DATA));
  await reading;
  assert.equal(guide._ticking, undefined);
});
