// The page's side of adding and removing rooms (#932): what the floor plan's
// events send, and what survives the card being replaced.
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
const Plan = defined.get("aod-floor-plan");

/** A node that takes any listener and any child. */
function node() {
  const listeners = {};
  const self = {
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
  return self;
}

function page(reply = {}) {
  const panel = Object.create(Panel.prototype);
  const element = { saved: [], refused: [], roomSaved: (...a) => element.saved.push(a), outlineRefused: (...a) => element.refused.push(a) };
  const calls = [];
  Object.assign(panel, {
    calls,
    element,
    _tab: "plan",
    _plan: { data: { rooms: { a: [0, 0, 300, 300] }, measured: ["a"] } },
    _planElement: () => element,
    _fetchPlan: async () => {},
    _renderPlanFrame() {},
    _renderContent() {},
    _hass: {
      user: { is_admin: true },
      callWS: async (message) => {
        calls.push(message);
        if (reply.error) throw new Error(reply.error);
        return reply;
      },
    },
  });
  return panel;
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

/** The panel's frame, built on fake nodes: its content's listeners. */
function listening(panel) {
  const content = node();
  const body = node();
  content.querySelector = () => body;
  panel.shadowRoot = { ...node(), querySelector: (s) => (s === ".content" ? content : node()) };
  globalThis.document = { createElement: () => node() };
  panel._renderFrame();
  return content;
}

test("removing a room is heard and sent", async () => {
  const panel = page();
  const content = listening(panel);
  for (const fn of content.listeners["room-delete"]) fn({ detail: { room_id: "r", seq: 1 } });
  await settle();
  assert.deepEqual(panel.calls, [{ type: "area_occupancy/floor_plan/delete_room", room_id: "r" }]);
});

test("a new room's id goes back to the plan, a changed one's doesn't", async () => {
  const panel = page({ room_id: "new" });
  await panel._saveOutline({ seq: 3, points: [], name: "Shed", add: true });
  assert.deepEqual(panel.element.saved, [["new", 3]]);
  await panel._saveOutline({ seq: 4, points: [], room_id: "r" });
  assert.equal(panel.element.saved.length, 1);
});

test("a refused add is still news after a later change", async () => {
  const panel = page({ error: "Den already has a room on the plan" });
  await panel._saveOutline({ seq: 1, points: [], area_id: "den", add: true });
  await panel._saveOutline({ seq: 2, points: [], room_id: "r" });
  assert.deepEqual(panel.element.refused.map((r) => r[2]), [true, false]);
});

test("after a removal the page offers the sketch back, and keeps the arrangement", async () => {
  const panel = page();
  const data = { source: "aod", areas: [{ area_id: "a", neighbours: [] }], rooms: { a: [0, 0, 300, 300] }, measured: ["a"], areas_removed: true, building: { floors: [{ rooms: [{ id: "a", area_id: "a", points: [[0, 0], [3, 0], [3, 3], [0, 3]] }] }] } };
  panel._plan = { data: { ...data, drawn: true } };
  assert.match(panel._renderPlan(), /data-plan-action="sketch"/);
  panel._onClick({ type: "click", target: { closest: (s) => (s === "[data-plan-action]" ? { dataset: { planAction: "sketch" } } : null) } });
  await settle();
  assert.deepEqual(panel.calls, [{ type: "area_occupancy/floor_plan/save", rooms: data.rooms, measured: ["a"], forget_removed: true }]);

  // Not offered when the plan would be drawn anyway, or to anyone else.
  panel._plan = { data: { ...data, drawn: true, rooms: {} } };
  assert.doesNotMatch(panel._renderPlan(), /data-plan-action="sketch"/);
  panel._plan = { data: { ...data, drawn: true } };
  panel._hass.user.is_admin = false;
  assert.doesNotMatch(panel._renderPlan(), /data-plan-action="sketch"/);
});

test("an add on its way is carried to the element that replaces this one", () => {
  const plan = {};
  const make = () => Object.assign(Object.create(Plan.prototype), { _plan: plan, shadowRoot: { activeElement: null } });
  const [old, next] = [make(), make()];
  Object.assign(old, { _addingTo: plan, _addName: "Sh", _addFloor: "loft", _areaFloor: "cellar", _removing: "r" });
  next.selection = old.selection;
  assert.deepEqual([next._addingTo, next._addName, next._addFloor, next._areaFloor, next._removing], [plan, "Sh", "loft", "cellar", "r"]);
});

test("redrawing the card keeps what the editor had picked and typed", () => {
  const panel = page();
  delete panel._renderPlanFrame;
  panel._plan.outlines = true;
  panel.element.selection = { adding: ["Pant"] };
  panel.element.remove = () => {};
  panel._renderPlanFrame();
  assert.deepEqual(panel._plan.selection, { adding: ["Pant"] });
});

test("focus still owed goes to the element that replaces this one", () => {
  const old = Object.assign(Object.create(Plan.prototype), { _owed: '[name="outdoor"]', shadowRoot: { activeElement: null } });
  assert.equal(old.selection.focus, '[name="outdoor"]');
});

test("re-sketching a floor sends what was counted, and is asked again if there's more", async () => {
  const detail = { floor_id: "g", rooms: { a: [[0, 0], [1, 0], [1, 1]] }, openings: ["d"], measured: ["a"], doors: [], seq: 7 };
  const run = async (failure) => {
    const panel = page();
    let fetched = 0;
    const asked = [];
    panel.element.askAgain = (...args) => asked.push([fetched, ...args]);
    panel._fetchPlan = async () => (fetched += 1);
    const callWS = panel._hass.callWS;
    panel._hass.callWS = async (message) => {
      const reply = await callWS(message);
      if (failure) throw failure;
      return reply;
    };
    for (const fn of listening(panel).listeners["floor-resketch"]) fn({ detail });
    await settle();
    return { panel, asked };
  };
  const kept = await run(null);
  const { seq: _, ...message } = detail;
  assert.deepEqual(kept.panel.calls, [{ type: "area_occupancy/floor_plan/resketch_floor", ...message }]);
  // The next fetch says which doors on other rooms now lead outside.
  assert.equal(kept.panel._plan.reshaped, true);
  assert.deepEqual([kept.asked, kept.panel.element.refused], [[], []]);
  const more = await run({ code: "more_to_lose", message: "More would be lost." });
  assert.equal(more.panel.element.refused[0][1], 7);
  assert.equal(more.panel._plan.reshaped, false);
  // Asked once the plan has been fetched again.
  assert.deepEqual(more.asked, [[2, "g", 7]]);
  const other = await run({ code: "invalid_format", message: "No." });
  assert.equal(other.panel.element.refused[0][1], 7);
  assert.deepEqual(other.asked, []);
});

test("an area on another floor now is offered the move, and told where it went (#1194)", async () => {
  globalThis.requestAnimationFrame ??= () => {};
  const offer = { kind: "floor", key: "floor:den|first", areas: ["den"], area_name: "Den <1>", from: "Ground Floor", to: "First Floor" };
  const plan = (drawn) => ({ data: { source: "aod", drawn, areas: [], building: { floors: [] }, neighbour_suggestions: [offer] } });
  for (const aside of [false, true]) {
    const panel = page({ area_id: "den", aside });
    panel._plan = plan(true);
    const html = panel._renderPlanSuggestions();
    assert.match(html, /<b>Den &lt;1&gt;<\/b> is on First Floor in Home Assistant, but drawn on Ground Floor\./);
    assert.match(html, />Move room</);
    await panel._actOnSuggestion("apply", offer.key);
    assert.deepEqual(panel.calls, [{ type: "area_occupancy/floor_plan/move_area", area_id: "den" }]);
    const after = panel._renderPlanSuggestions();
    if (aside) {
      assert.match(after, /beside the other rooms on First Floor/);
      // Gone once the plan is changed: the room may be too.
      await panel._deleteRoom({ room_id: "den", seq: 1 });
      assert.equal(panel._renderPlanSuggestions(), "");
    } else assert.equal(after, "");
  }
  // The sketch is laid out by Home Assistant's floors: nothing to move.
  const panel = page();
  panel._plan = plan(false);
  assert.equal(panel._renderPlanSuggestions(), "");
});
