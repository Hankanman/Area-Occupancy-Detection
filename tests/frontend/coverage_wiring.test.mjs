// Sensor coverage (#938) as the page, the column and the plan element wire it:
// the button, the previewed box, and that cones take no presses.
import assert from "node:assert/strict";
import test from "node:test";

const styles = [];
globalThis.CSSStyleSheet ??= class {
  replaceSync(text) {
    styles.push(text);
  }
};
globalThis.ResizeObserver ??= class {
  disconnect() {}
};
globalThis.HTMLElement = class {
  attachShadow() {
    const listeners = (this.listeners = {});
    this.shadowRoot = { addEventListener: (type, fn) => (listeners[type] = fn), querySelector: () => null, querySelectorAll: () => [] };
    return this.shadowRoot;
  }
};
const defined = new Map();
globalThis.customElements = { get: (name) => defined.get(name), define: (name, type) => defined.set(name, type), whenDefined: () => new Promise(() => {}) };
globalThis.window = globalThis;
window.customCards = [];
globalThis.CSS ??= { escape: (s) => String(s) };

const panel = "../../custom_components/area_occupancy/frontend/panel";
await import(`${panel}/area-occupancy-panel.js`);
await import(`${panel}/floor-plan.js`);
const { onPlanDevice } = await import(`${panel}/plan-devices.js`);
const Panel = defined.get("area-occupancy-panel");

const PIR = { id: "p1", floor_id: "g", x: 1, z: 1, kind: "motion" };
const DATA = { source: "aod", drawn: true, areas: [{ area_id: "a", neighbours: [] }], building: { floors: [] }, placements: [PIR] };
const page = (state) =>
  Object.assign(Object.create(Panel.prototype), { _tab: "plan", _plan: state, _hass: { user: { is_admin: true }, areas: {} }, _planElement: () => null, _renderContent() {} });

test("the coverage button says what it will do, and follows its own press", () => {
  const state = { data: DATA };
  const p = page(state);
  assert.match(p._renderPlan(), />Show coverage</);
  const element = { draws: 0, _renderDrawn: () => (element.draws += 1) };
  p._planElement = () => element;
  const button = { dataset: { planAction: "coverage" }, textContent: "Show coverage" };
  const press = () => p._onClick({ type: "click", target: { closest: (s) => (s === "[data-plan-action]" ? button : null) } });
  press();
  assert.deepEqual([button.textContent, element.coverage, element.draws], ["Hide coverage", true, 1]);
  press();
  assert.deepEqual([button.textContent, element.coverage, element.draws], ["Show coverage", false, 2]);
});

test("no coverage button while rooms are edited", () => {
  assert.match(page({ data: DATA })._renderPlan(), /data-plan-action="coverage"/);
  assert.doesNotMatch(page({ data: DATA, outlines: true })._renderPlan(), /data-plan-action="coverage"/);
});

test("a previewed value goes to the box, not the save path", () => {
  const changes = [];
  const previews = [];
  const state = { data: DATA, note: "Kept.", tray: { preview: (...args) => previews.push(args) } };
  onPlanDevice({ _plan: state, _changePlan: (m) => changes.push(m) }, { do: "preview", id: "p1", field: "fov", value: 100 });
  assert.deepEqual([previews, changes, state.note], [[["p1", "fov", 100]], [], "Kept."]);
});

test("a previewed box isn't taken for typing, which a refresh would leave", () => {
  const input = { value: "", defaultValue: "" };
  const tray = { shadowRoot: { querySelector: () => input } };
  defined.get("aod-device-tray").prototype.preview.call(tray, "p1", "fov", 100);
  assert.deepEqual(input, { value: "100", defaultValue: "100" });
});

test("cones take no presses, and a finger on a handle doesn't scroll", () => {
  assert.ok(styles.some((css) => css.includes(".coverage { pointer-events: none; }")));
  const Plan = defined.get("aod-floor-plan");
  const el = new Plan();
  el.devices = true;
  let prevented = false;
  const target = { closest: (selector) => (selector.split(", ").includes(".cone-handle") ? {} : null) };
  el.listeners.touchstart({ target, preventDefault: () => (prevented = true) });
  assert.equal(prevented, true);
});
