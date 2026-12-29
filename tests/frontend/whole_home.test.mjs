// What the page says while the experimental whole-home model decides (#1235).
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.HTMLElement ??= class {};
const defined = new Map();
globalThis.customElements = {
  get: (name) => defined.get(name),
  define: (name, type) => defined.set(name, type),
  whenDefined: () => new Promise(() => {}),
};
globalThis.window = globalThis;
window.customCards = [];

const base = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${base}area-occupancy-panel.js`);
const { changedHouse } = await import(`${base}house.js`);
const { holding, levels } = await import(`${base}format.js`);
const Panel = defined.get("area-occupancy-panel");
const panel = (whole_home) =>
  Object.assign(Object.create(Panel.prototype), { _hass: { states: {} }, _open: new Set(), _data: { whole_home, areas: [] } });

const tracker = { in_use: true, engaged: true, on_threshold: 0.6, clear_threshold: 0.2, holding: true };
const area = {
  area_name: "Study",
  probability: 0.02,
  threshold: 0.7,
  occupied: true,
  drivers: [{ entity_id: "binary_sensor.m", name: "Motion", input_type: "motion", evidence: 1 }],
  method: "whole_home",
  whole_home: { on_threshold: 0.5, clear_threshold: 0.05, holding: true },
  tracker: { ...tracker, holding: false },
};

test("an area shows the model's levels, not the tracker's or its threshold", () => {
  assert.deepEqual(levels(area), { threshold: 0.5, clear: 0.05 });
  assert.equal(holding(area), true);
  assert.deepEqual(levels({ ...area, method: "tracker" }), { threshold: 0.6, clear: 0.2 });
  assert.deepEqual(levels({ ...area, method: "decay" }), { threshold: 0.7, clear: null });
  assert.equal(holding({ ...area, method: "decay", tracker }), false);
  assert.equal(holding(undefined), false);
});

test("the area's card says what decides and that its sensors are the usual calculation's", () => {
  const html = panel("on")._areaCard(area);
  assert.match(html, /Whole-home model</);
  assert.match(html, /On 50% · clear 5%/);
  assert.match(html, /Clearing</);
  assert.match(panel("on")._areaCard({ ...area, probability: 0.2 }), /until the probability falls below 5%[^>]*>.*Holding</s);
  assert.match(html, /usual calculation counts/);
  const usual = panel("off")._areaCard({ ...area, method: "decay", whole_home: null });
  assert.doesNotMatch(usual, /hole-home|usual calculation/);
});

test("the overview says how the model stands, and nothing while it is off", () => {
  assert.equal(panel("off")._wholeHomeNotice(), "");
  assert.equal(panel(undefined)._wholeHomeNotice(), "");
  assert.match(panel("on")._wholeHomeNotice(), /decided by the experimental/);
  assert.match(panel("starting")._wholeHomeNotice(), /Until then the usual calculation/);
  assert.match(panel("failed")._wholeHomeNotice(), /alert-type="warning"/);
});

test("the month's agreement is said to be the usual calculation's", () => {
  const summary = (whole_home) => {
    const p = panel(whole_home);
    p._insights = { accuracy: { data: { areas: [{ last_month: { days: 3, agreement: 0.9 } }] } }, health: {} };
    p._toCheckLine = () => "";
    return p._homeSummary([area]);
  };
  assert.match(summary("on"), /this month \(usual calculation\)/);
  assert.doesNotMatch(summary("off"), /usual calculation/);
});

test("the switch is saved only when it changes", () => {
  assert.deepEqual(changedHouse({ whole_home_model: false }, { whole_home_model: false }), {});
  assert.deepEqual(changedHouse({ whole_home_model: false }, { whole_home_model: true }), { whole_home_model: true });
});
