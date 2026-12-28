// The page's own behaviour from the module audit (#1208): refreshing the
// home, focus and dialogs, and what happens when the connection goes.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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

const frontend = "../../custom_components/area_occupancy/frontend/";
await import(`${frontend}panel/area-occupancy-panel.js`);
await import(`${frontend}area-occupancy-time-priors-card.js`);
const { panelStyles } = await import(`${frontend}panel/styles.js`);
const Panel = defined.get("area-occupancy-panel");
const Auto = defined.get("aod-auto-setup");
const Editor = defined.get("aod-tag-editor");

const settle = () => new Promise((resolve) => setTimeout(resolve));
const page = (extra = {}) => Object.assign(Object.create(Panel.prototype), extra);
const attached = (p) => Object.defineProperty(p, "isConnected", { value: true, configurable: true });

/** A page whose home was fetched just now, with every command it sends. */
function home(extra = {}) {
  const calls = [];
  const replies = [];
  const p = page({
    _tab: "health",
    _home: { data: {}, error: null, tried: Date.now(), loading: false },
    _fetchTimeline() {},
    _renderContent() {},
    _hass: { callWS: (m) => (calls.push(m.type), new Promise((resolve) => replies.push(resolve))) },
    ...extra,
  });
  return { p, calls, replies };
}

test("a save fetches the home again at once, however recent it is", async () => {
  for (const open of ["_openHouse", "_openAuto"]) {
    let saved;
    const { p, calls } = home({ _openSheet: (_tag, _opener, sheet) => (saved = sheet.saved) });
    p[open]();
    saved();
    assert.deepEqual(calls, ["area_occupancy/home"], open);
  }
});

test("a forced home fetch made while one is out runs once it lands", async () => {
  const { p, calls, replies } = home();
  const first = p._fetchHome(true);
  p._fetchHome(true);
  replies[0]("old");
  await settle();
  assert.equal(calls.length, 2);
  replies[1]("new");
  await first;
  assert.equal(p._home.data, "new");
});

/** An element the page can put up as a dialog, and the listeners put on it. */
function dialogs() {
  const made = [];
  const previous = globalThis.document;
  globalThis.document = {
    createElement: () => {
      const el = {
        heard: {},
        dataset: {},
        isConnected: false,
        addEventListener: (type, fn) => (el.heard[type] = fn),
        remove: () => (el.isConnected = false),
        open: (...args) => (el.opened = args),
        focusDialog() {},
        editingId: () => null,
        fail: (text) => (el.failed = text),
      };
      made.push(el);
      return el;
    },
  };
  return { made, restore: () => (globalThis.document = previous) };
}

const focused = [];
const modalPage = (extra = {}) =>
  page({
    _areaName: "Study",
    _detail: { area_name: "Study", area_id: "study", settings: {} },
    _appBar: {},
    _body: { querySelector: (selector) => ({ focus: () => focused.push(selector) }) },
    _content: { contains: () => false },
    _tags: { list: [], suggestions: [], activities: [] },
    _timelineSource: () => ({ detail: { area_id: "study", area_name: "Study" } }),
    shadowRoot: { activeElement: null, append: (el) => (el.isConnected = true) },
    _fetchArea() {},
    _fetchTags() {},
    ...extra,
  });

test("Settings keeps the page out of reach, and finds its button again", async (t) => {
  const { made, restore } = dialogs();
  t.after(restore);
  focused.length = 0;
  const p = modalPage({ _hass: { callService: async () => {} } });
  p._openSettings();
  assert.equal(p._appBar.inert, true);
  await made[0].heard["settings-save"]({ detail: {} });
  await settle();
  assert.equal(made[0].isConnected, false);
  assert.equal(p._appBar.inert, false);
  assert.deepEqual(focused, ["[data-settings]"]);
});

test("a late reply to a tag save leaves the next editor alone", async (t) => {
  const { made, restore } = dialogs();
  t.after(restore);
  const replies = [];
  const p = modalPage({ _hass: { callWS: () => new Promise((resolve, reject) => replies.push({ resolve, reject })) } });
  p._openTagEditor({});
  assert.equal(p._appBar.inert, true);
  made[0].heard["tag-save"]({ detail: {} });
  made[0].heard["tag-close"]();
  p._openTagEditor({});
  replies[0].resolve({});
  await settle();
  assert.equal(made[1].isConnected, true);
  assert.equal(p._appBar.inert, true);
  made[1].heard["tag-save"]({ detail: {} });
  made[1].heard["tag-close"]();
  p._openTagEditor({});
  replies[1].reject({ message: "Overlaps" });
  await settle();
  assert.equal(made[2].failed, undefined);
});

test("a redraw finds a prompt, a tag, a suggestion or a panel's header again", () => {
  const element = (attributes, matching = "") => ({
    dataset: attributes.data ?? {},
    hasAttribute: (name) => name in attributes,
    getAttribute: (name) => attributes[name],
    matches: (selector) => selector === matching,
    closest: () => null,
  });
  const find = (el) => page({ shadowRoot: { activeElement: el }, _content: { contains: () => true } })._focusedControl();
  for (const attr of ["data-prompt-yes", "data-prompt-edit", "data-tag-id", "data-suggestion"]) {
    assert.equal(find(element({ [attr]: "1" })), `[${attr}="1"]`);
  }
  assert.equal(find(element({ data: { start: "now" } }, ".prompt")), '.prompt[data-start="now"]');
  assert.equal(find(element({ data: { key: "tracker-facts" } }, "ha-expansion-panel[data-key]")), 'ha-expansion-panel[data-key="tracker-facts"]');
});

test("ticking a sensor in Auto setup keeps the focus on its box", () => {
  const got = [];
  const el = Object.assign(Object.create(Auto.prototype), {
    _found: { new_areas: [{ area_id: "den", sensors: { motion_sensors: ["binary_sensor.a"] } }] },
    _ticked: { sensors: {} },
    _render() {},
    shadowRoot: { querySelector: (selector) => ({ focus: () => got.push(selector) }) },
  });
  el._onChange({ target: { checked: false, dataset: { sensor: "binary_sensor.a", sensorArea: "den" } } });
  assert.deepEqual(got, ['[data-sensor="binary_sensor.a"][data-sensor-area="den"]']);
});

test("Still going keeps the tag editor's focus on its box", () => {
  const el = Object.assign(Object.create(Editor.prototype), { _draft: {}, _render() {} });
  el._onInput({ target: { dataset: { field: "open" }, checked: true } });
  assert.equal(el._refocus, '[data-field="open"]');
});

test("cancelling Auto setup stops what isn't saved yet", async () => {
  let wanted = true;
  const calls = [];
  const p = page({
    _hass: {
      callWS: async (m) => {
        calls.push(m.type);
        wanted = false; // Cancel, while the first is saved.
        return {};
      },
    },
    _openSheet: (_tag, _opener, sheet) => (p.save = sheet.save),
  });
  p._openAuto();
  await p.save({ areas: [{ area_id: "a" }, { area_id: "b" }], additions: [{ area_id: "c" }] }, () => wanted);
  assert.deepEqual(calls, ["area_occupancy/area/create"]);
});

test("cancelled while AOD reloads, Auto setup still shows the rooms it made", async () => {
  const p = page({ _openSheet: (_tag, _opener, sheet) => (p.save = sheet.save) });
  p._applyAuto = async () => Promise.reject({ code: "not_loaded" });
  p._openAuto();
  await p.save({}, () => false); // Resolves, so what was saved is fetched.
  await assert.rejects(p.save({}, () => true));
});

test("a refused subscription isn't asked again at every state change", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 1e9 });
  let asked = 0;
  const p = page({
    _renderContent() {},
    _hass: { connection: { subscribeMessage: async () => (asked++, Promise.reject({ code: "not_loaded" })) } },
  });
  await p._subscribe();
  await p._subscribe();
  assert.equal(asked, 1);
  t.mock.timers.tick(5000);
  await p._subscribe();
  assert.equal(asked, 2);
});

test("leaving the page stops the wait to check a moved outline", async () => {
  const listeners = new Set();
  const p = page({
    _plan: {},
    _hass: {
      callWS: async () => Promise.reject({ error: { code: 3 } }),
      connection: { addEventListener: (_, fn) => listeners.add(fn), removeEventListener: (_, fn) => listeners.delete(fn) },
    },
    _planElement: () => ({ outlineRefused() {} }),
    _fetchPlan() {},
  });
  attached(p);
  for (const seq of [1, 2]) await p._moveOsmOutline({ seq });
  assert.equal(listeners.size, 1, "one wait, however many moves were lost");
  p.disconnectedCallback();
  assert.equal(listeners.size, 0);
});

test("the time priors card says why the connection dropped", async () => {
  const Card = defined.get("area-occupancy-time-priors-card");
  let why;
  const card = Object.assign(Object.create(Card.prototype), {
    _config: {},
    _hass: { callService: async () => Promise.reject({ type: "result", error: { code: 3, message: "Connection lost" } }) },
    _degrade: (reason) => (why = reason),
    _update() {},
  });
  await card._fetch();
  assert.equal(why, "Connection lost");
});

test("no stylesheet closes a block it never opened", () => {
  // A stray brace joins the next rule's selector, which drops that rule.
  const source = readFileSync(new URL(`${frontend}panel/styles.js`, import.meta.url), "utf8");
  const css = [...source.matchAll(/(?:Css|css) = `([\s\S]*?)`;/g)].map((m) => m[1].replace(/\/\*[\s\S]*?\*\/|\$\{[^}]*\}/g, ""));
  assert.ok(css.length >= panelStyles.length - 1);
  for (const text of css) {
    let depth = 0;
    for (const c of text) {
      if (c === "{") depth += 1;
      else if (c === "}") assert.ok(--depth >= 0, text.slice(0, 40));
    }
    assert.equal(depth, 0, text.slice(0, 40));
  }
});
