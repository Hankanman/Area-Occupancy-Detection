// The page's side of placing devices (#936): who is offered it, what it hears,
// and what it says when the sketch turns into the drawn plan.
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
globalThis.CSS ??= { escape: (s) => String(s) };

const panelDir = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${panelDir}area-occupancy-panel.js`);
const Panel = defined.get("area-occupancy-panel");

const SQUARE = [[0, 0], [3, 0], [3, 3], [0, 3]];
const DATA = { source: "aod", drawn: true, areas: [{ area_id: "a", neighbours: [] }], building: { floors: [{ rooms: [{ id: "a", area_id: "a", points: SQUARE }] }] }, placements: [] };

const page = (state, admin = true) =>
  Object.assign(Object.create(Panel.prototype), { _tab: "plan", _plan: state, _hass: { user: { is_admin: admin }, areas: {} }, _planElement: () => null, _renderContent() {} });

test("only an admin, on AOD's own plan, is offered to place devices", () => {
  assert.match(page({ data: DATA })._renderPlan(), /data-plan-action="devices">Place devices</);
  assert.doesNotMatch(page({ data: DATA }, false)._renderPlan(), /data-plan-action="devices"/);
  const neon = { data: { ...DATA, source: "neonplan" }, devices: true };
  const html = page(neon)._renderPlan();
  assert.doesNotMatch(html, /data-plan-action="devices"|data-device-tray/);
  assert.equal(neon.devices, false);
  const other = { data: DATA, devices: true };
  assert.doesNotMatch(page(other, false)._renderPlan(), /data-device-tray/);
  assert.match(page({ data: DATA, devices: true })._renderPlan(), /data-device-tray/);
});

/** A node that takes any listener and any child. */
function node() {
  const listeners = {};
  return {
    listeners,
    dataset: {},
    style: {},
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener: (type, fn) => (listeners[type] ??= []).push(fn),
    setAttribute() {},
    toggleAttribute() {},
    append() {},
    prepend() {},
    remove() {},
    querySelector: () => node(),
    querySelectorAll: () => [],
  };
}

test("what the plan and the column ask for is heard", () => {
  const panel = page({ data: DATA, devices: true });
  const changes = [];
  panel._changePlan = (message) => changes.push(message);
  const content = node();
  content.querySelector = () => null;
  panel.shadowRoot = { ...node(), querySelector: (s) => (s === ".content" ? content : node()) };
  globalThis.document = { createElement: () => node() };
  panel._renderFrame();
  for (const fn of content.listeners["plan-device"]) fn({ detail: { do: "delete", id: "p1" } });
  assert.deepEqual(changes, [{ type: "area_occupancy/floor_plan/delete_placement", placement_id: "p1" }]);
});

test("the first device placed says once why the plan is now drawn", async () => {
  const sketch = { source: "aod", areas: [{ area_id: "a" }], rooms: { a: [0, 0, 300, 300] }, building: DATA.building, placements: [] };
  const panel = page({ devices: true, data: { ...sketch, drawn: false } });
  let reply = { ...sketch, placements: [{ id: "p" }] };
  panel._hass.callWS = async () => structuredClone(reply);
  await panel._fetchPlanOnce();
  assert.match(panel._plan.data.notice, /now drawn/);
  assert.equal(panel._plan.note, panel._plan.data.notice);
  panel._plan.note = "";
  await panel._fetchPlanOnce();
  assert.equal(panel._plan.note, "");
  assert.equal(panel._plan.data.notice, undefined);
});

test("going into or out of placing forgets what was picked and on its way", async () => {
  const state = { data: DATA, devices: true, picked: "p", holding: {}, placing: [1], unplaced: [1], focus: "p" };
  const panel = page(state);
  panel._renderPlanFrame = () => {};
  await panel._toggleOutlines("devices");
  assert.deepEqual([state.devices, state.picked, state.holding, state.placing, state.unplaced, state.focus], [false, null, null, [], null, null]);
});

test("an open page fetches the plan again when it is saved, due or seen, but not under typing", async () => {
  const fetched = [];
  let answer = DATA;
  let renders = 0;
  const state = { data: null };
  const el = page(state);
  el._renderContent = () => (renders += 1);
  el._hass.callWS = async () => (fetched.push(1), structuredClone(answer));
  Object.assign(el, { _fetchHome() {}, _fetchTimeline() {}, _fetchInsight() {}, _fetchPromptSummary() {} });
  await el._fetchPlan();
  const settle = () => new Promise((resolve) => setTimeout(resolve, 5));
  const overview = async (plan_revision) => {
    el._onOverview({ areas: [], plan_revision });
    await settle();
  };
  const first = state.data;
  renders = 0;
  await overview(1);
  await overview(1);
  assert.equal(fetched.length, 1, "nothing saved");
  renders = 0;
  await overview(2);
  assert.equal(fetched.length, 2);
  assert.equal(state.data, first, "the same plan is left alone");
  assert.equal(renders, 1, "only the overview's own");
  answer = { ...DATA, placements: [{ id: "p", tap: "info" }] };
  await overview(3);
  assert.equal(state.data.placements[0].tap, "info");
  // Typing in the column: it waits, then takes it.
  state.tray = { shadowRoot: { activeElement: { value: "2", defaultValue: "" } } };
  answer = DATA;
  await overview(4);
  assert.deepEqual([fetched.length, state.stale], [3, true]);
  state.tray = null;
  await overview(4);
  assert.deepEqual([fetched.length, state.data.placements.length], [4, 0]);
  // A drag, a room editor, another tab.
  for (const [key, value] of [["outlines", true], ["editing", true]]) {
    state[key] = value;
    await overview(state.savedAs + 1);
    assert.equal(fetched.length, 4, key);
    state[key] = false;
    state.stale = false;
  }
  el._planElement = () => ({ busy: true });
  await overview(9);
  assert.equal(fetched.length, 4, "mid-drag");
  el._planElement = () => null;
  state.stale = false;
  // Due anyway (NeonPlan's plan, the registry), and on being seen again.
  state.fetchedAt = Date.now() - 61000;
  await overview(9);
  assert.equal(fetched.length, 5);
  let heard;
  globalThis.document = { visibilityState: "visible", addEventListener: (type, fn) => (heard = fn), removeEventListener: () => (heard = null) };
  el._subscribe = () => {};
  el.connectedCallback();
  heard();
  await settle();
  assert.equal(fetched.length, 6);
  el.disconnectedCallback();
  assert.equal(heard, null);
  delete globalThis.document;
});

test("leaving the sketch saves its doors with its rooms, and only then", async () => {
  const doors = [{ areas: ["a", "b"], x: 3, z: 1.5, width: 0.8 }];
  const rooms = { a: [0, 0, 300, 300] };
  for (const mode of ["outlines", "devices"]) {
    for (const drawn of [false, true]) {
      const panel = page({ data: { ...DATA, drawn, rooms } });
      const sent = [];
      panel._hass.callWS = async (message) => (sent.push(message), structuredClone(DATA));
      panel._planElement = () => ({ rooms, doors });
      panel._renderPlanFrame = () => {};
      await panel._toggleOutlines(mode);
      const saves = sent.filter((m) => m.type === "area_occupancy/floor_plan/save");
      assert.deepEqual(saves.map((m) => m.doors), drawn ? [] : [doors], `${mode}, ${drawn}`);
    }
  }
});
