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
