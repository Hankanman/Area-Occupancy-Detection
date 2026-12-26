// Where the page offers Bermuda's guide (#1109): only with Bermuda installed,
// to admins, and on the floor plan until a carried device is ticked.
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

await import("../../custom_components/area_occupancy/frontend/panel/area-occupancy-panel.js");
const Panel = defined.get("area-occupancy-panel");
const House = defined.get("aod-house-setup");

const GUIDE = /data-bermuda>Set up Bermuda</g;
const count = (html) => (html.match(GUIDE) ?? []).length;

const page = (extra = {}, admin = true) =>
  Object.assign(Object.create(Panel.prototype), {
    _hass: { user: { is_admin: admin }, states: {} },
    _open: new Set(),
    _data: { areas: [] },
    _home: { error: null },
    _homeSummary: () => "",
    _timelineSource: () => null,
    ...extra,
  });

test("the Overview has it with Bermuda installed, for admins", () => {
  assert.equal(count(page({ _bermuda: true })._renderOverview()), 1);
  assert.equal(count(page({ _bermuda: false })._renderOverview()), 0);
  assert.equal(count(page({ _bermuda: true }, false)._renderOverview()), 0);
});

const ROOM = { id: "r", area_id: "hall", points: [[0, 0], [4, 0], [4, 4], [0, 4]] };
const plan = (data = {}, state = {}, admin = true) =>
  page({ _plan: { data: { areas: [], rooms: {}, building: { floors: [{ id: "g", rooms: [ROOM] }] }, placements: [], source: "nextfloor", drawn: true, bermuda: true, ...data }, ...state } }, admin)._renderPlan();

test("the floor plan has it whichever tool drew the plan, until a device is ticked", () => {
  for (const source of ["nextfloor", "neonplan", "aod"]) assert.equal(count(plan({ source })), 1, source);
  assert.equal(count(plan({ bermuda: false })), 0);
  assert.equal(count(plan({}, {}, false)), 0);
  assert.equal(count(plan({ carried: [{ id: "phone" }] })), 0);
  assert.equal(count(plan({ source: "aod" }, { outlines: true })), 0);
});

test("a note about receivers brings the only button, ticked or not", () => {
  const receivers = [{ device_id: "p", name: "Hall proxy" }];
  assert.equal(count(plan({ receivers })), 1);
  assert.equal(count(plan({ receivers, carried: [{ id: "phone" }] })), 1);
  assert.equal(count(plan({ receivers, bermuda: false })), 0);
});

test("the house settings have it with Bermuda installed, and say what it is without", () => {
  const settings = (bermuda) => {
    const body = { scrollTop: 0, innerHTML: "" };
    const setup = { bermuda, sleep_start: "", sleep_end: "", away_mode_entity: "", people: [], areas: [], candidates: { away_mode_entity: [] }, carried_devices: [] };
    const el = Object.assign(Object.create(House.prototype), { shadowRoot: { querySelector: () => body }, _before: setup, _draft: setup, _hass: { states: {} } });
    el._render();
    return body.innerHTML;
  };
  assert.equal(count(settings(true)), 1);
  assert.equal(count(settings(false)), 0);
  assert.match(settings(false), /Bermuda, a free integration/);
});

test("what the page was registered with is taken in, and drawn if it changed", () => {
  let drawn = 0;
  const el = page({ _plan: { data: {} }, _renderContent: () => (drawn += 1) });
  el.panel = { config: { bermuda: true } };
  el.panel = { config: { bermuda: true } };
  assert.equal(drawn, 1);
  assert.equal(el._plan.data.bermuda, true);
  el.panel = {};
  assert.equal(el._bermuda, false);
});

test("a fetched plan and the house settings are told whether Bermuda is there", async () => {
  const el = page({ _tab: "overview", _bermuda: true, _plan: {} });
  el._hass.callWS = async () => ({ areas: [], rooms: {}, building: { floors: [] }, placements: [], source: "aod" });
  await el._fetchPlanOnce();
  assert.equal(el._plan.data.bermuda, true);

  let shown;
  el._openSheet = (_tag, _opener, { show }) => show({ open: (setup) => (shown = setup) }, { people: [] });
  el._openHouse();
  assert.deepEqual(shown, { people: [], bermuda: true });
});

test("focus stays with the button, or goes to the plan's card once it has gone", () => {
  const el = page();
  const button = { hasAttribute: (name) => name === "data-bermuda", getAttribute: () => "", closest: () => null };
  Object.assign(el, { shadowRoot: { activeElement: button }, _content: { contains: () => true } });
  const selector = el._focusedControl();
  assert.equal(selector, "[data-bermuda]");
  const content = (nodes) => ({ querySelector: (s) => nodes[s] ?? null });
  assert.equal(el._focusTarget(content({ [selector]: button, ".plan-card": "card" }), selector), button);
  assert.equal(el._focusTarget(content({ ".plan-card": "card" }), selector), "card");
});

test("a sheet save waits for a reload through the retry helper instead of failing", async () => {
  const sheet = {
    isConnected: true,
    handlers: {},
    addEventListener(type, fn) { this.handlers[type] = fn; },
    open() {},
    remove() { this.isConnected = false; },
    focusDialog() {},
    fail(message) { this.failed = message; },
  };
  const hadDocument = "document" in globalThis;
  const previous = globalThis.document;
  globalThis.document = { createElement: () => sheet };
  try {
    const sent = [];
    let home = 0;
    const el = Object.assign(page(), {
      _sheet: null,
      _appBar: { inert: false },
      _body: { querySelector: () => null },
      shadowRoot: { append() {} },
      _bermuda: true,
      _fetchHome: () => (home += 1),
      _callWhenLoaded: async (message) => { sent.push(message); return {}; },
    });
    const loads = [];
    el._hass.callWS = async (message) => {
      loads.push(message.type);
      return { people: [], carried_devices: [], areas: [], candidates: {} };
    };
    el._openHouse();
    await new Promise((resolve) => setTimeout(resolve, 0));
    await sheet.handlers["setup-save"]({ detail: { carried_devices: ["aa"] } });
    assert.deepEqual(sent, [{ type: "area_occupancy/house/save", carried_devices: ["aa"] }]);
    assert.deepEqual(loads, ["area_occupancy/house"]);
    assert.equal(sheet.failed, undefined);
    assert.equal(home, 1);
  } finally {
    if (hadDocument) globalThis.document = previous;
    else delete globalThis.document;
  }
});
