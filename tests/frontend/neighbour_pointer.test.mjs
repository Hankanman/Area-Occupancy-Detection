// The neighbouring rooms' strips share the graph's x box (#838), so hovering
// and dragging work on them as on the graph, across refreshes.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.HTMLElement ??= class {};
const defined = new Map();
globalThis.getComputedStyle ??= () => ({ direction: "ltr" });
globalThis.customElements = {
  get: (name) => defined.get(name),
  define: (name, type) => defined.set(name, type),
  whenDefined: () => new Promise(() => {}),
};
globalThis.window = globalThis;
window.customCards = [];
globalThis.getComputedStyle = () => ({ direction: "ltr" });
globalThis.requestAnimationFrame = () => 0;

const panelDir = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${panelDir}area-occupancy-panel.js`);
const { timelineCss, timelineHtml } = await import(`${panelDir}timeline.js`);
const Panel = defined.get("area-occupancy-panel");

const HOUR = 3600e3;
const end = Date.parse("2026-12-16T12:00:00Z");
const start = end - 10 * HOUR;

const element = () => ({
  style: {},
  classes: new Set(),
  classList: {
    toggle(name, on) {
      this.owner.classes[on ? "add" : "delete"](name);
    },
  },
  addEventListener() {},
  setAttribute() {},
  querySelector: () => null,
  querySelectorAll: () => [],
});

/** A panel with its real event handlers on a stand-in page. */
function page() {
  const listeners = {};
  // What a redraw replaces: a new chart, with nothing selected.
  const newChart = () => {
    const chart = element();
    chart.classList.owner = chart;
    chart.selections = [element(), element()];
    chart.cursors = [element(), element()];
    chart.querySelectorAll = (selector) =>
      ({ ".tag-selection": chart.selections, ".cursor": chart.cursors })[selector] ?? [];
    chart.querySelector = (selector) => (selector === ".tooltip" ? chart.tooltip : chart);
    chart.tooltip = { style: {}, offsetWidth: 200 };
    chart.getBoundingClientRect = () => ({ left: 0, right: 1000, width: 1000 });
    return chart;
  };
  let chart = newChart();
  const content = {
    ...element(),
    offsetHeight: 0,
    addEventListener: (type, handler) => (listeners[type] ??= []).push(handler),
    querySelector: (selector) => (selector === ".timeline" ? chart : element()),
    querySelectorAll: () => [],
  };
  const previousDocument = globalThis.document;
  globalThis.document = { createElement: () => ({ ...element(), classList: { add() {}, remove() {} } }) };
  const panel = Object.create(Panel.prototype);
  Object.assign(panel, {
    _tab: "area",
    _plan: {},
    shadowRoot: {
      querySelector: (selector) => (selector === ".content" ? content : element()),
      append() {},
    },
    _renderContent() {},
  });
  content.querySelector = (selector) => (selector === ".timeline" ? chart : element());
  let resized;
  const previousObserver = globalThis.ResizeObserver;
  globalThis.ResizeObserver = class {
    constructor(callback) {
      resized = callback;
    }
    observe() {}
  };
  panel._renderFrame();
  globalThis.ResizeObserver = previousObserver;
  globalThis.document = previousDocument;
  delete panel._renderContent;
  const opened = [];
  Object.assign(panel, {
    _content: content,
    _body: {},
    _drag: null,
    _hoverAt: null,
    _timelineModel: { start, end, series: [], probability: [], range: { ms: 10 * HOUR } },
    _timelineSource: () => ({ name: "Hall", detail: { area_id: "hall" } }),
    _snapPoints: () => [],
    _openTagEditor: (draft) => opened.push(draft),
    _renderNotice: () => "",
    _syncAreaPicker() {},
    _focusedControl: () => null,
    _planElement: () => null,
    _updateLiveProperties() {},
    _focusSeries() {},
    _hiddenSeries: () => new Set(),
    _timelineOptions: {},
    _hass: null,
  });

  /** An element of one kind, 1000px wide, as an event's target. */
  const target = (kind, captured = []) => {
    const layer = {
      getBoundingClientRect: () => ({ left: 0, width: 1000 }),
      setPointerCapture: () => captured.push(kind),
    };
    return {
      closest: (selector) =>
        selector.split(",").some((part) => part.trim().endsWith(`.${kind}`)) ? layer : null,
    };
  };
  const fire = (type, kind, x, extra = {}) => {
    const captured = [];
    const event = {
      type,
      target: target(kind, captured),
      clientX: x,
      button: 0,
      pointerType: "mouse",
      pointerId: 1,
      preventDefault() {},
      ...extra,
    };
    for (const handler of listeners[type] ?? []) handler(event);
    return captured;
  };
  const refresh = () => {
    chart = newChart();
    panel._renderContent();
  };
  return { panel, fire, refresh, opened, resize: () => resized(), chart: () => chart };
}

test("hovering a neighbour's strip reads that moment", () => {
  const { panel, fire, chart } = page();
  fire("pointermove", "neighbour-strip", 500);
  assert.equal(panel._hoverAt, start + 5 * HOUR);
  assert.deepEqual(
    chart().cursors.map((c) => c.style.insetInlineStart),
    ["50%", "50%"]
  );
});

test("the tooltip is placed by the plot's room, and the names' beside it", () => {
  const { panel, chart } = page();
  const at = (hour, rects, direction = "ltr") => {
    const real = globalThis.getComputedStyle;
    globalThis.getComputedStyle = () => ({ direction });
    const c = chart();
    c.getBoundingClientRect = () => rects.whole;
    c.querySelector = (s) => (s === ".tooltip" ? c.tooltip : { getBoundingClientRect: () => rects.plot });
    panel._hoverAt = start + hour * HOUR;
    panel._applyHover();
    globalThis.getComputedStyle = real;
    return c.tooltip.style.insetInlineStart;
  };
  const wide = { whole: { left: 0, right: 1100 }, plot: { left: 100, right: 1100, width: 1000 } };
  assert.equal(at(1, wide), "112px");
  assert.equal(at(9, wide), "688px");
  // 200px wide, on neither side of a 200px plot's middle: into the names' 90px.
  const slim = { whole: { left: 0, right: 290 }, plot: { left: 90, right: 290, width: 200 } };
  assert.equal(at(6, slim), "-90px");
  assert.equal(at(6, { whole: slim.whole, plot: { left: 0, right: 200, width: 200 } }, "rtl"), "-90px");
});

test("the tooltip follows its moment when the page changes width", () => {
  const { panel, chart, resize } = page();
  panel._hoverAt = start + HOUR;
  panel._applyHover();
  assert.equal(chart().tooltip.style.insetInlineStart, "112px");
  chart().getBoundingClientRect = () => ({ left: 0, right: 500, width: 500 });
  resize();
  assert.equal(chart().tooltip.style.insetInlineStart, "62px");
});

test("dragging on a neighbour's strip selects that period", () => {
  const { fire, opened } = page();
  const captured = fire("pointerdown", "neighbour-strip", 200);
  assert.deepEqual(captured, ["neighbour-strip"]);
  fire("pointermove", "neighbour-strip", 600);
  fire("pointerup", "neighbour-strip", 600);
  assert.deepEqual(opened, [{ start: start + 2 * HOUR, end: start + 6 * HOUR, occupied: true }]);
});

test("touch on a strip still scrolls rather than selects", () => {
  const { panel, fire } = page();
  fire("pointerdown", "neighbour-strip", 200, { pointerType: "touch" });
  assert.equal(panel._drag, null);
});

test("a refresh during a drag keeps the selection, and a drag ending on a strip after it", () => {
  const { fire, refresh, opened, chart } = page();
  fire("pointerdown", "plot", 200);
  fire("pointermove", "plot", 400);
  refresh();
  assert.ok(chart().classes.has("selecting"), "still selecting after the redraw");
  assert.deepEqual(
    chart().selections.map((s) => [s.style.insetInlineStart, s.style.width]),
    [["20.000%", "20.000%"], ["20.000%", "20.000%"]]
  );
  fire("pointermove", "neighbour-strip", 700);
  fire("pointerup", "neighbour-strip", 700);
  assert.deepEqual(opened, [{ start: start + 2 * HOUR, end: start + 7 * HOUR, occupied: true }]);
});

test("the sensor key sits under the graph, ahead of the strips, on its grid", () => {
  const model = { start, end, range: { label: "24 h", tick: 3 * HOUR }, probability: [], series: [] };
  const { body } = timelineHtml(model, { threshold: 0.5, rangeKey: "24h", hidden: new Set(), under: "<i>strips</i>" });
  const at = (text) => body.indexOf(text);
  assert.ok(at("series-legend") < at("<i>strips</i>"), "key before strips");
  assert.ok(at('class="caption"') < at("<i>strips</i>"), "captions before strips");
  // Still one grid: the strips come before the chart's closing tag.
  const opened = body.slice(0, at("<i>strips</i>"));
  assert.equal((opened.match(/<div/g).length) - (opened.match(/<\/div>/g).length), 1);
  // Without strips the key stays outside the chart, as on the home timeline.
  const plain = timelineHtml(model, { threshold: 0.5, rangeKey: "24h", hidden: new Set() }).body;
  assert.ok(!plain.includes("timeline-key"));
  // Inside the grid the captions can still be selected, as outside it.
  assert.match(timelineCss, /\.timeline-key > p \{[^}]*user-select: text/);
});
