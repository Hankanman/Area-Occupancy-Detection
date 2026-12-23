// The carried-devices checklist in the home settings sheet (#1075).
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
// Just enough of an element to run the sheet's own handlers.
const parts = new Map();
const part = (selector) => {
  if (!parts.has(selector)) parts.set(selector, { removeAttribute() {}, focus() {} });
  return parts.get(selector);
};
globalThis.HTMLElement = class {
  sent = [];
  attachShadow() {
    this.shadowRoot = { addEventListener() {}, querySelector: part };
  }
  addEventListener() {}
  dispatchEvent(event) {
    this.sent.push([event.type, event.detail]);
  }
};
const defined = new Map();
globalThis.customElements = { get: (tag) => defined.get(tag), define: (tag, type) => defined.set(tag, type) };

const { carriedHtml, changedHouse, tickCarried } = await import("../../custom_components/area_occupancy/frontend/panel/house.js");

const areas = [{ value: "kitchen", label: "Kitchen" }];
const phone = { device_id: "aa", name: "Sam's <phone>", area_id: "kitchen", people: ["person.sam"], status: "present" };
const tag = { device_id: "bb", name: "Tag", area_id: "", people: [], status: "present" };
const gone = { device_id: "cc", name: "", area_id: "", people: [], status: "missing" };

test("no device, no section", () => {
  assert.equal(carriedHtml([], [], areas), "");
  assert.equal(carriedHtml(undefined, [], areas), "");
});

test("a row says whose it is and where, escaped, and nothing is ticked at first", () => {
  const html = carriedHtml([phone, tag], [], areas, () => "Sam & co");
  assert.ok(html.includes("Sam&#39;s &lt;phone&gt;") || html.includes("Sam's &lt;phone&gt;"));
  assert.ok(!html.includes("<phone>"));
  assert.ok(html.includes("Sam &amp; co · Kitchen"));
  assert.ok(html.includes("Not found"));
  assert.ok(!html.includes(" checked"));
});

test("a ticked device that is missing stays listed, to be unticked", () => {
  const html = carriedHtml([gone], ["cc"], areas);
  assert.match(html, /data-carried="cc" checked/);
  assert.ok(html.includes("Unknown device"));
  assert.ok(html.includes("Missing"));
});

test("only a real change to the ticks is saved", () => {
  const before = { carried_devices: ["aa", "bb"] };
  const again = tickCarried(tickCarried(before.carried_devices, "aa", false), "aa", true);
  assert.deepEqual(changedHouse(before, { carried_devices: again }), {});
  assert.deepEqual(changedHouse(before, { carried_devices: tickCarried(again, "bb", false) }), { carried_devices: ["aa"] });
});

test("everyone using a device is named", () => {
  const shared = { ...tag, people: ["person.alex", "person.sam"] };
  assert.ok(carriedHtml([shared], [], areas, (id) => id.slice(7)).includes("alex, sam · Not found"));
});

test("a turned-off sensor is said to be off, and nothing is said while starting", () => {
  const off = carriedHtml([{ ...tag, status: "sensor_off" }], [], areas);
  assert.ok(off.includes("turned off in Home Assistant"));
  assert.ok(!off.includes("Not found"));
  const waiting = carriedHtml([{ ...tag, status: "waiting" }], [], areas);
  assert.ok(!/Not found|Missing|<small/.test(waiting));
});

test("the sheet starts from the stored ticks and saves a new one with them", () => {
  const sheet = new (defined.get("aod-house-setup"))();
  const setup = {
    sleep_start: "23:00:00",
    sleep_end: "07:00:00",
    away_mode_entity: "",
    people: [],
    carried_devices: ["aa"],
    devices: [phone, tag],
    areas,
    candidates: { away_mode_entity: [] },
  };
  sheet.open(setup, { states: {} });
  assert.match(part(".body").innerHTML, /data-carried="aa" checked/);

  sheet._onChange({ target: { dataset: { carried: "bb" }, checked: true } });
  sheet._onClick({ target: { closest: (selector) => selector === "[data-save]" } });
  assert.deepEqual(sheet.sent, [["setup-save", { carried_devices: ["aa", "bb"] }]]);
});
