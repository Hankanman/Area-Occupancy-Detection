// The floor plan element's own state while rooms are edited
// (frontend/panel/floor-plan.js): saves on their way, refusals, and its fit.
import assert from "node:assert/strict";
import test from "node:test";

let Plan = null;
globalThis.CSS ??= { escape: (s) => String(s) };
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.ResizeObserver ??= class {
  disconnect() {}
};
globalThis.HTMLElement = class {
  attachShadow() {
    this.shadowRoot = { addEventListener() {}, querySelector: () => null, querySelectorAll: () => [] };
    return this.shadowRoot;
  }
};
globalThis.customElements = { get: () => undefined, define: (name, cls) => name === "aod-floor-plan" && (Plan = cls) };
await import("../../custom_components/area_occupancy/frontend/panel/floor-plan.js");

test("taken off the page, it stops listening for rough positions", async () => {
  const el = element();
  let stopped = false;
  el._resize = { disconnect() {} };
  el._watching = Promise.resolve(() => (stopped = true));
  el.disconnectedCallback();
  await Promise.resolve();
  assert.equal(stopped, true);
});

const element = () => {
  const el = new Plan();
  el.renders = 0;
  el._render = () => (el.renders += 1);
  el.outlines = true;
  el._plan = { areas: [], building: { floors: [] } };
  return el;
};

test("a refusal puts back the room it was about, even after another was moved", () => {
  const el = element();
  el._kept.set("a", { points: [[0, 0]], seq: 1 });
  el._kept.set("b", { points: [[1, 1]], seq: 2 });
  el._saveSeq = 2;
  el.outlineRefused("It overlaps Hall.", 1);
  assert.deepEqual([[...el._kept.keys()], el._note], [["b"], "It overlaps Hall."]);
});

test("a refusal of a room moved again since is moot", () => {
  const el = element();
  el._kept.set("a", { points: [[0, 0]], seq: 2 });
  el._saveSeq = 2;
  el.outlineRefused("It overlaps Hall.", 1);
  assert.deepEqual([[...el._kept.keys()], el._note], [["a"], ""]);
});

test("the plan fetched after the saves replaces what was kept, and leaving forgets it", () => {
  const el = element();
  el._kept.set("a", { points: [[0, 0]], seq: 1 });
  el.plan = el._plan; // the same one again: nothing new
  assert.equal(el._kept.size, 1);
  el.plan = { ...el._plan };
  assert.equal(el._kept.size, 0);
  el._kept.set("a", { points: [[0, 0]], seq: 1 });
  el.outlines = false;
  assert.equal(el._kept.size, 0);
});

test("the size stays while something is dragged", () => {
  const el = element();
  const plan = { dataset: { width: 600, height: 400 }, style: { setProperty() {} } };
  el.shadowRoot.querySelectorAll = (selector) => (selector === ".plan" ? [plan] : []);
  el.clientWidth = 600;
  el._fit();
  assert.equal(plan.dataset.scale, "1");
  el.clientWidth = 450;
  el._dragging = true;
  el._fit();
  assert.equal(plan.dataset.scale, "1");
  el._dragging = false;
  el._fit();
  assert.equal(plan.dataset.scale, "0.75");
});

test("taken off the page mid-drag, it lets go", () => {
  const el = element();
  let letGo = 0;
  el._cancelDrag = () => (letGo += 1);
  el.disconnectedCallback();
  el._cancelDrag = null;
  el.disconnectedCallback();
  assert.equal(letGo, 1);
});
