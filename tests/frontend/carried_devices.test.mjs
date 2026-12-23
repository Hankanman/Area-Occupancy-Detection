// The carried-devices checklist in the home settings sheet (#1075).
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.HTMLElement ??= class {};
globalThis.customElements ??= { get: () => undefined, define: () => {} };

const { carriedHtml, changedHouse, tickCarried } = await import("../../custom_components/area_occupancy/frontend/panel/house.js");

const areas = [{ value: "kitchen", label: "Kitchen" }];
const phone = { device_id: "aa", name: "Sam's <phone>", area_id: "kitchen", person: "person.sam", missing: false };
const tag = { device_id: "bb", name: "Tag", area_id: "", person: "", missing: false };
const gone = { device_id: "cc", name: "", area_id: "", person: "", missing: true };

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
