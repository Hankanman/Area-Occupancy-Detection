// How the panel fetches and hands on the neighbouring rooms' history (#838):
// after the graph's own, one request at a time per window, and never drawing
// an answer, or old history, as something it isn't.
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

const panelDir = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${panelDir}area-occupancy-panel.js`);
const { NeighbourHistory } = await import(`${panelDir}neighbour-history.js`);
const Panel = defined.get("area-occupancy-panel");

const HOUR = 3600e3;
const start = Date.parse("2026-12-16T12:00:00Z");
let now = start;
Date.now = () => now;

function page({ neighbours = ["Hall"], sensorless = [] } = {}) {
  now = start;
  const calls = [];
  const detail = {
    area_name: "Office",
    area_id: "office",
    probability_entity_id: "sensor.office",
    sensors: [],
    adjacency: { neighbours },
  };
  const panel = Object.create(Panel.prototype);
  Object.assign(panel, {
    _tab: "area",
    _range: "24h",
    _timelineEnd: null,
    _areaName: "Office",
    _detail: detail,
    _data: {
      areas: ["Office", "Hall", "Den", "Loft"].map((name) => ({
        area_name: name,
        occupancy_entity_id: sensorless.includes(name) ? null : `binary_sensor.${name.toLowerCase()}`,
      })),
    },
    _timeline: { key: null, history: null, error: null, tried: 0, loading: false },
    _neighbours: new NeighbourHistory(30e3),
    _home: { data: null },
    _tags: { list: [], suggestions: [], error: null },
    _prompts: { area: null, list: [], error: null, answerError: null, busy: false, open: false, at: 0 },
    _seriesChoices: {},
    _narrow: false,
    _renderContent() {},
    _fetchTags() {},
    _hass: {
      callWS: (request) => new Promise((resolve, reject) => calls.push({ request, resolve, reject })),
    },
  });
  return { panel, calls, detail };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));
const hall = (state, at = now - HOUR) => ({ "binary_sensor.hall": [{ s: state, lu: at / 1000 }] });
const answer = async (call, value) => {
  call.resolve(value);
  await settle();
};

/** The strips as drawn over a graph ending at `end`. */
function rows(panel, end = panel._timelineEnd ?? now) {
  panel._timelineModel = { start: end - 24 * HOUR, end, live: panel._timelineEnd === null, series: [] };
  return panel._neighbourRows();
}
const spoken = (html) => html.match(/aria-label="([^"]*)"/)[1];

test("an answer dropped because the page moved on is asked for again", async () => {
  for (const past of [false, true]) {
    const { panel, calls } = page();
    if (past) panel._timelineEnd = now - 24 * HOUR;
    panel._fetchNeighbours();
    panel._tab = "overview";
    await answer(calls[0], hall("on"));
    panel._tab = "area";
    now += 5000;
    panel._fetchNeighbours();
    assert.equal(calls.length, 2, past ? "past window" : "live window");
    await answer(calls[1], hall("on"));
    assert.doesNotMatch(rows(panel), /pending/);
  }
});

test("rooms without sensors leave nothing marked as asked", async () => {
  const { panel, calls, detail } = page({ sensorless: ["Den"] });
  panel._fetchNeighbours();
  await answer(calls[0], hall("on"));
  detail.adjacency.neighbours = ["Den"];
  panel._fetchNeighbours();
  assert.equal(calls.length, 1);
  detail.adjacency.neighbours = ["Hall"];
  now += 5000;
  panel._fetchNeighbours();
  assert.equal(calls.length, 2);
});

test("old history is not drawn on to now", async () => {
  const { panel, calls } = page();
  panel._fetchNeighbours();
  await answer(calls[0], hall("on", now - 600e3));
  now += 60e3; // within a refresh or two: still current
  assert.match(spoken(rows(panel)), /occupied for 11 min/);
  assert.doesNotMatch(spoken(rows(panel)), /No data for 1 min/);
  now += 3 * HOUR;
  const label = spoken(rows(panel));
  assert.match(label, /occupied for 10 min/);
  assert.match(label, /No data for /);
});

test("one request at a time for a window", async () => {
  const { panel, calls } = page();
  panel._fetchNeighbours();
  now += 31e3;
  panel._fetchNeighbours();
  assert.equal(calls.length, 1);
  await answer(calls[0], hall("off"));
  now += 31e3;
  panel._fetchNeighbours();
  assert.equal(calls.length, 2);
});

test("an older answer never replaces a newer one", async () => {
  const { panel, calls } = page();
  panel._fetchNeighbours();
  now += 31e3;
  panel._fetchNeighbours();
  // Newest first: without one request at a time, the older one lands last.
  for (let i = calls.length - 1; i >= 0; i--) await answer(calls[i], hall(i === 0 && calls.length > 1 ? "on" : "off"));
  assert.match(spoken(rows(panel)), /not occupied in what was recorded/);
});

test("an answer for another window is dropped", async () => {
  const { panel, calls } = page();
  panel._fetchNeighbours(); // 24 h
  panel._range = "1h";
  panel._fetchNeighbours();
  await answer(calls[1], hall("off"));
  await answer(calls[0], hall("on"));
  panel._timelineModel = { start: now - HOUR, end: now };
  assert.match(panel._neighbourRows(), /neighbour-strip"/);
});

test("history held for one window is not drawn under another", async () => {
  const { panel, calls } = page();
  panel._fetchNeighbours();
  await answer(calls[0], hall("on"));
  panel._range = "1h";
  assert.match(rows(panel), /neighbour-strip pending/);
});

test("the rooms are still asked for when the graph is fresh enough not to be", async () => {
  const { panel, calls } = page();
  panel._timeline = {
    key: panel._timelineKey(),
    history: {},
    error: null,
    at: now,
    tried: now,
    loading: false,
  };
  await panel._fetchTimeline();
  assert.deepEqual(
    calls.map((c) => c.request.entity_ids),
    [["binary_sensor.hall"]]
  );
});

test("the rooms are asked for after the graph, and drawn under it", async () => {
  const { panel, calls, detail } = page();
  panel._fetchTimeline();
  assert.equal(calls.length, 1);
  await answer(calls[0], {});
  assert.deepEqual(calls[1].request.entity_ids, ["binary_sensor.hall"]);
  await answer(calls[1], hall("on"));
  const card = panel._timelineCard({ name: "Office", detail });
  assert.match(card, /Neighbouring rooms/);
  assert.match(card, /neighbour-run occupied/);
});

test("a graph held after a failed refresh is matched by the rooms' request", async () => {
  const { panel, calls } = page();
  const at = now - 2 * HOUR;
  panel._timeline = {
    key: panel._timelineKey(),
    history: {},
    error: "timed out",
    at,
    tried: now,
    loading: false,
  };
  panel._fetchNeighbours();
  assert.equal(calls[0].request.end_time, new Date(at).toISOString());
  await answer(calls[0], hall("on", at - HOUR));
  const label = spoken(rows(panel, at));
  assert.match(label, /occupied for 1 h 0 min/);
  assert.doesNotMatch(label, /to now/);
});

test("a room occupied now is said to be", async () => {
  const { panel, calls } = page();
  panel._fetchNeighbours();
  await answer(calls[0], hall("on"));
  assert.match(spoken(rows(panel)), /to now\./);
});
