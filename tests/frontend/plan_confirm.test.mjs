// Auto arrange asks before it forgets (#1013): only when there is something to
// lose, saying what, and Keep or Escape loses none of it.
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
// The focus waits two frames for the card's slot; here they are now.
globalThis.requestAnimationFrame = (run) => run();

const panelDir = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${panelDir}area-occupancy-panel.js`);
const Panel = defined.get("area-occupancy-panel");

const rect = [0, 0, 300, 300];
const DATA = { source: "aod", drawn: false, areas: [{ area_id: "a", neighbours: [] }, { area_id: "b", neighbours: [] }], rooms: { a: rect, b: rect }, measured: ["a"], building: { floors: [] } };

/** A node that takes any listener and any child. */
function node() {
  const listeners = {};
  return { listeners, dataset: {}, style: {}, classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener: (type, fn) => (listeners[type] ??= []).push(fn), setAttribute() {}, toggleAttribute() {}, append() {}, prepend() {}, remove() {},
    querySelector: () => node(), querySelectorAll: () => [] };
}

/** The panel on its Floor plan tab, with the events of its content. */
function page(data = DATA) {
  const sent = [];
  const focused = [];
  const says = {};
  const panel = Object.assign(Object.create(Panel.prototype), {
    _tab: "plan",
    _plan: { data: structuredClone(data) },
    _hass: { user: { is_admin: true }, areas: {}, callWS: async (message) => sent.push(message) },
    _planElement: () => null,
  });
  const content = node();
  panel.shadowRoot = { ...node(), querySelector: (s) => (s === ".content" ? content : node()) };
  globalThis.document = { createElement: () => node() };
  let html = "";
  panel._renderContent = () => (html = panel._renderPlan());
  panel._renderFrame();
  content.querySelector = (selector) => (selector === "#plan-ask-says" ? says : { focus: () => focused.push(selector) });
  const press = (action) => {
    const button = { dataset: { planAction: action } };
    panel._onClick({ type: "click", target: { closest: (s) => (s === "[data-plan-action]" ? button : null) } });
  };
  const escape = () => content.listeners.keydown.forEach((fn) => fn({ key: "Escape", preventDefault() {}, target: { closest: () => null } }));
  const changed = (rooms, measured) => content.listeners["rooms-changed"].forEach((fn) => fn({ detail: { rooms, measured } }));
  return { panel, sent, focused, says, press, escape, changed, html: () => html };
}

const at = (action) => `[data-plan-action="${action}"]`;

test("Auto arrange asks first, counting what goes and saying what stays", () => {
  const p = page();
  p.press("auto");
  assert.deepEqual(p.sent, []);
  assert.match(p.html(), /role="alertdialog"/);
  assert.match(p.html(), /You&#39;ll lose 1 measurement and the saved places of 2 rooms\. Your areas, their floors and neighbours stay as they are\./);
  assert.doesNotMatch(p.html(), /data-plan-action="(auto|arrange|outlines|devices)"/);
  assert.deepEqual(p.focused, [at("auto-keep")]);
});

test("Keep and Escape lose nothing, and give the button its focus back", () => {
  for (const keep of [(p) => p.press("auto-keep"), (p) => p.escape()]) {
    const p = page();
    p.press("auto");
    keep(p);
    assert.deepEqual(p.sent, []);
    assert.deepEqual([p.panel._plan.data.rooms, p.panel._plan.data.measured], [DATA.rooms, DATA.measured]);
    assert.doesNotMatch(p.html(), /alertdialog/);
    assert.deepEqual(p.focused.at(-1), at("auto"));
  }
});

test("saying yes forgets the arrangement", async () => {
  const p = page();
  p.press("auto");
  p.press("auto-go");
  await new Promise((done) => setImmediate(done));
  assert.deepEqual(p.sent, [{ type: "area_occupancy/floor_plan/save", rooms: {}, measured: [] }]);
  assert.doesNotMatch(p.html(), /alertdialog/);
  assert.equal(p.focused.at(-1), at("auto"));
});

test("starting afresh, the sketch shows the deleted assumed doors again at once", async () => {
  for (const refused of [false, true]) {
    const p = page({ ...DATA, decided_doors: [["a", "b"]] });
    if (refused) p.panel._hass.callWS = async () => Promise.reject({ message: "refused" });
    p.panel._fetchPlan = async () => {};
    p.press("auto");
    p.press("auto-go");
    await new Promise((done) => setImmediate(done));
    assert.equal("decided_doors" in p.panel._plan.data, refused);
  }
});

test("with nothing arranged or measured there's nothing to ask", async () => {
  const p = page({ ...DATA, rooms: {}, measured: [] });
  p.press("auto");
  await new Promise((done) => setImmediate(done));
  assert.equal(p.sent.length, 1);
  assert.doesNotMatch(p.html(), /alertdialog/);
});

test("a room moved under the question is counted", () => {
  const p = page({ ...DATA, rooms: { a: rect }, measured: [] });
  p.press("auto");
  assert.match(p.html(), /the saved place of 1 room\./);
  p.changed({ a: rect, b: rect }, ["a", "b"]);
  assert.match(p.says.textContent, /2 measurements and the saved places of 2 rooms/);
});

test("a question redrawn with a new count gives the focus back to the safe answer", () => {
  const { panel } = page();
  for (const inside of [true, false]) {
    const button = { hasAttribute: () => false, matches: () => false, closest: (s) => (inside && s === ".plan-ask" ? {} : null) };
    panel.shadowRoot.activeElement = button;
    panel._content = { contains: () => true };
    assert.equal(panel._focusedControl(), inside ? `${at("auto-keep")}, ${at("auto")}` : null);
  }
});
