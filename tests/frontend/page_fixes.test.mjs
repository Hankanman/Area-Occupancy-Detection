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
