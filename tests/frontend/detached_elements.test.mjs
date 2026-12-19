// The Occupancy page and the time-priors card stop work once they're
// removed from the page (#885).
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.HTMLElement ??= class {
  attachShadow() {
    this.shadowRoot = {
      innerHTML: "",
      adoptedStyleSheets: [],
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
    };
    return this.shadowRoot;
  }
  addEventListener() {}
};
const defined = new Map();
globalThis.customElements ??= {
  get: (name) => defined.get(name),
  define: (name, cls) => defined.set(name, cls),
  whenDefined: () => new Promise(() => {}),
};
globalThis.window ??= globalThis;
globalThis.window.customCards ??= [];

await import("../../custom_components/area_occupancy/frontend/area-occupancy-time-priors-card.js");
await import("../../custom_components/area_occupancy/frontend/panel/area-occupancy-panel.js");

/** An instance of a defined element, connected or not. */
function element(tag, connected) {
  const cls = defined.get(tag);
  assert.ok(cls, `${tag} is defined`);
  const el = new cls();
  Object.defineProperty(el, "isConnected", { value: connected });
  return el;
}

test("a removed time-priors card schedules no retry", () => {
  const card = element("area-occupancy-time-priors-card", false);
  card._retryCount = 0;
  card._scheduleRetry();
  assert.equal(card._retryTimer ?? null, null);
});

test("a connected time-priors card still retries", () => {
  const card = element("area-occupancy-time-priors-card", true);
  card._retryCount = 0;
  card._scheduleRetry();
  assert.ok(card._retryTimer);
  card._stopRetry();
});

test("a card that failed while detached retries once attached", () => {
  const card = element("area-occupancy-time-priors-card", true);
  card._retryCount = 0;
  card._error = "no data yet";
  card.connectedCallback();
  try {
    assert.ok(card._retryTimer);
  } finally {
    card.disconnectedCallback();
  }
});

test("leaving the page while it subscribes cancels the subscription", async () => {
  const panel = [...defined.keys()].find((name) => name.endsWith("-panel"));
  // The page renders a frame on construction, which needs a real DOM: run
  // its _subscribe on a bare stand-in instead.
  let cancelled = 0;
  const page = {
    isConnected: false,
    _unsubscribe: null,
    _subscribing: false,
    _onOverview() {},
    _renderContent() {},
    _hass: {
      connection: {
        subscribeMessage: async () => () => {
          cancelled += 1;
        },
      },
    },
  };
  await defined.get(panel).prototype._subscribe.call(page);
  assert.equal(cancelled, 1);
  assert.equal(page._unsubscribe, null);
  assert.equal(page._subscribing, false);
});
