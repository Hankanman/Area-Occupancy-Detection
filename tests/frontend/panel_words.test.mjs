// What the page says (#1023): icons lit only when likely, learning reasons in
// plain words, names without their room, "usually" only for a learned hour, and
// no titles the tabs already say.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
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
  assert.match(html, /<h1 class="visually-hidden">Study<\/h1>/);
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
  p._section = "week";
  assert.doesNotMatch(p._sectionHelp({}), /data-key="help-week" open/);
  p._open.add("help-week");
  assert.match(p._sectionHelp({}), /data-key="help-week" open/);
});

/** A node that keeps its listeners and takes any child. */
function node() {
  const listeners = {};
  return { listeners, dataset: {}, style: {}, classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener: (type, fn) => (listeners[type] ??= []).push(fn), setAttribute() {}, toggleAttribute() {}, append() {}, prepend() {}, remove() {},
    querySelector: () => node(), querySelectorAll: () => [] };
}

/** An open help with a focusable inside, on a panel with its listeners wired. */
function helped() {
  const focused = [];
  const summary = { focus: () => focused.push("summary") };
  const inside = { closest: () => help, contains: () => false };
  const help = {
    open: true,
    dataset: { key: "help-week" },
    contains: (el) => el === help || el === inside,
    querySelector: () => summary,
  };
  const p = panel();
  p._open.add("help-week");
  const root = node();
  const content = node();
  content.querySelectorAll = () => (help.open ? [help] : []);
  p.shadowRoot = { ...root, querySelector: (s) => (s === ".content" ? content : node()), activeElement: null };
  globalThis.document = { createElement: () => node(), body: {} };
  p._renderContent = () => {};
  p._renderFrame();
  content.querySelectorAll = () => (help.open ? [help] : []);
  p._content = content;
  const fire = (type, event) => root.listeners[type].forEach((fn) => fn(event));
  return { p, help, inside, focused, fire };
}

/** Press Escape as the window hears it, then let the panel look again. */
async function escape(p, { from = [p], prevented = false } = {}) {
  const event = { key: "Escape", defaultPrevented: false, composedPath: () => from };
  p._escapeHelp(event);
  event.defaultPrevented = prevented; // a later listener taking the key
  await new Promise((done) => setTimeout(done));
}

test("the page listens for clicks outside a help", () => {
  const { help, fire } = helped();
  fire("click", { composedPath: () => [] });
  assert.equal(help.open, false);
});

test("focus leaving a help closes it; a redraw or its own text don't", () => {
  const { help, inside, fire } = helped();
  fire("focusout", { target: inside, relatedTarget: null }); // redrawn
  fire("focusout", { target: inside, relatedTarget: { contains: (el) => el === help } }); // its holder
  fire("focusout", { target: inside, relatedTarget: inside });
  assert.equal(help.open, true);
  fire("focusout", { target: inside, relatedTarget: { contains: () => false } });
  assert.equal(help.open, false);
});

test("Tab out of a help to nowhere closes it; Tab within it doesn't", async () => {
  for (const [where, open] of [["inside", true], [null, false]]) {
    const h = helped();
    h.p.shadowRoot.activeElement = where && h.inside;
    h.fire("keydown", { key: "Tab", target: h.inside });
    await new Promise((done) => setTimeout(done));
    assert.equal(h.help.open, open, String(where));
  }
});

test("Escape closes a help from anywhere in the panel, focusing it only from inside or nowhere", async () => {
  for (const [active, focused] of [["inside", 1], [null, 1], ["elsewhere", 0]]) {
    const h = helped();
    h.p.shadowRoot.activeElement = active === "inside" ? h.inside : active && {};
    await escape(h.p);
    assert.equal(h.help.open, false);
    assert.ok(!h.p._open.has("help-week"));
    assert.equal(h.focused.length, focused, String(active));
  }
});

test("Escape is left to dialogs, to whatever takes it, and to the rest of HA", async () => {
  for (const [dialog, options] of [["_sheet"], ["_tagEditor"], [null, { prevented: true }], [null, { from: [{}] }]]) {
    const h = helped();
    if (dialog) h.p[dialog] = { isConnected: true };
    await escape(h.p, options);
    assert.equal(h.help.open, true, JSON.stringify([dialog, options]));
  }
});

test("Escape is heard on the window while the panel is shown", () => {
  const heard = new Map();
  globalThis.addEventListener = (type, fn) => heard.set(type, fn);
  globalThis.removeEventListener = (type, fn) => heard.get(type) === fn && heard.delete(type);
  const p = panel();
  p._subscribe = () => {};
  p.connectedCallback();
  assert.ok(heard.has("keydown"));
  p.disconnectedCallback();
  assert.ok(!heard.has("keydown"));
});

test("a redraw finds a help's link again", () => {
  globalThis.CSS ??= { escape: (s) => String(s) };
  const p = panel();
  const link = {
    hasAttribute: () => false,
    matches: (s) => s === "a[href]",
    getAttribute: () => "/config/repairs",
    parentElement: { closest: (s) => (s === "details[data-key]" ? { dataset: { key: "help-learning" } } : null) },
  };
  p.shadowRoot = { activeElement: link };
  p._content = { contains: () => true };
  assert.equal(p._focusedControl(), 'details[data-key="help-learning"] a[href="/config/repairs"]');
  assert.match(p._learningCard([]), /<a href="\/config\/repairs" data-navigate>Repairs<\/a>/);
});

test("a card header escapes its title", () => {
  const p = Object.assign(panel(), { _timeline: {}, _tags: { suggestions: [] }, _range: "1d", _promptsCard: () => "" });
  const html = p._timelineCard({ name: "Study", detail: { area_id: "study" } }, { title: "<img src=x>" });
  assert.match(html, /&lt;img src=x&gt;/);
  assert.doesNotMatch(html, /<img/);
});

test("editing the plan warns there is no undo", () => {
  const data = { source: "aod", drawn: false, areas: [], rooms: {}, measured: [], building: { floors: [] } };
  const p = panel();
  p._hass = { user: { is_admin: true }, areas: {} };
  p._plan = { data, outlines: true };
  assert.match(p._renderPlan(), /with no undo/);
});

test("every heading closes as the level it opened", () => {
  const folder = new URL("../../custom_components/area_occupancy/frontend/panel/", import.meta.url);
  const source = readdirSync(folder)
    .filter((file) => file === "area-occupancy-panel.js" || file.startsWith("page-"))
    .map((file) => readFileSync(new URL(file, folder), "utf8"))
    .join("\n");
  const headings = [...source.matchAll(/<h([1-6])\b[^`]*?<\/h([1-6])>/g)];
  assert.ok(headings.length > 10);
  for (const [text, open, close] of headings) assert.equal(open, close, text);
});
