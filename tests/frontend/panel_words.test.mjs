// What the page says (#1023): icons lit only when likely, learning reasons in
// plain words, names without their room, "usually" only for a learned hour, and
// no titles the tabs already say.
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

await import("../../custom_components/area_occupancy/frontend/panel/area-occupancy-panel.js");
const Panel = defined.get("area-occupancy-panel");

const panel = () =>
  Object.assign(Object.create(Panel.prototype), {
    _hass: { user: { is_admin: false }, states: {} },
    _open: new Set(),
    _backfillState: { running: null, area: null, result: null, error: null },
    _detail: null,
  });

const area = (extra = {}) => ({
  area_name: "Study",
  area_id: "study",
  probability: 0.1,
  threshold: 0.5,
  occupied: false,
  prior: 0.01,
  drivers: [],
  ...extra,
});

const sensor = (extra = {}) => ({
  entity_id: "media_player.study_speaker",
  name: "Study Speaker",
  input_type: "media",
  available: true,
  active: false,
  decaying: false,
  evidence: 0,
  weight: 0.5,
  learned_weight: null,
  prob_given_true: 0.5,
  prob_given_false: 0.1,
  analysis_error: null,
  ...extra,
});

test("usual occupancy is said only for a learned hour", () => {
  const p = panel();
  for (const html of [p._areaTile(area()), p._areaCard(area(), false)]) {
    assert.doesNotMatch(html, /Usually/);
  }
  const learned = area({ prior_learned: true });
  assert.match(p._areaTile(learned), /Usually 1% occupied at this time/);
  assert.match(p._areaCard(learned, false), /Usually 1% occupied/);
});

test("the area's own card says its name to screen readers only", () => {
  const html = panel()._areaCard(area(), false);
  assert.doesNotMatch(html, /card-header/);
  assert.match(html, /<h2 class="visually-hidden">Study<\/h2>/);
});

test("moving and still are lit only when likely", () => {
  const lit = (belief) =>
    panel()
      ._trackerCard({ area_id: "study", area_name: "Study", sensors: [], tracker_detail: { belief, channels: {}, stuck_share: 0.9 } }, { method: "tracker" })
      .match(/class="driver active"/g)?.length ?? 0;
  assert.equal(lit({ active: 0, still: 0, empty: 1 }), 0);
  assert.equal(lit({ active: 0.1, still: 0.8, empty: 0.1 }), 1);
});

test("why a sensor isn't learned is said in words", () => {
  const row = (analysis_error) => panel()._sensorRow(sensor({ analysis_error }), "Study");
  assert.match(row("no_active_during_occupied"), /not learned: never on while the room was occupied/);
  assert.match(row("no_correlation"), /doesn&#39;t follow occupancy|doesn't follow occupancy/);
  assert.match(row("something_new"), /not learned yet/);
  assert.doesNotMatch(row("something_new"), /something/);
  assert.match(row("analyzed"), /· learned</);
});

test("a sensor drops its room's name, keeping it in the tooltip", () => {
  const html = panel()._sensorRow(sensor(), "Study");
  assert.match(html, /<div class="driver-name" title="Study Speaker">Speaker<\/div>/);
});

test("a click outside closes a help for good, one inside doesn't", () => {
  const p = panel();
  const help = { open: true, dataset: { key: "help-week" } };
  p._content = { querySelectorAll: () => (help.open ? [help] : []) };
  p._open.add("help-week");
  p._closeHelp({ composedPath: () => [help] });
  assert.equal(help.open, true);
  p._closeHelp({ composedPath: () => [] });
  assert.equal(help.open, false);
  assert.ok(!p._open.has("help-week"), "a redraw before `toggle` mustn't reopen it");
});

test("a card's help stays open across a refresh", () => {
  const p = panel();
  const detail = { weekly: {} };
  assert.doesNotMatch(p._weekCard(detail), /data-key="help-week" open/);
  p._open.add("help-week");
  assert.match(p._weekCard(detail), /data-key="help-week" open/);
});
