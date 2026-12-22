// The Area tab's layout (#1023): one section at a time beside the room's
// state, kept across rooms and refreshes, with nothing lost on a redraw.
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
globalThis.getComputedStyle = () => ({ direction: "ltr", paddingBottom: "12px" });
const frames = [];
globalThis.requestAnimationFrame = (fn) => frames.push(fn);
const nextFrames = () => {
  while (frames.length) frames.shift()();
};
globalThis.CSS ??= { escape: (s) => String(s) };

const panelDir = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${panelDir}area-occupancy-panel.js`);
const { SECTIONS, areaViewCss, fitArea, keepScroll, sectionFromKey } = await import(`${panelDir}area-view.js`);
const Panel = defined.get("area-occupancy-panel");

const overview = (area_name) => ({
  area_name,
  area_id: area_name.toLowerCase(),
  probability: 0.2,
  threshold: 0.5,
  occupied: false,
  drivers: [],
});
const detailOf = (area_name, extra = {}) => ({
  area_name,
  area_id: area_name.toLowerCase(),
  sensors: [],
  details: { current: { probability: 0.2, prior: { value: 0.1 } } },
  settings: {},
  ...extra,
});

function panel(extra = {}) {
  return Object.assign(Object.create(Panel.prototype), {
    _tab: "area",
    _section: "timeline",
    _areaName: "Study",
    _detail: detailOf("Study"),
    _detailError: null,
    _data: { areas: ["Study", "Hall"].map(overview) },
    _hass: { user: { is_admin: true }, states: {} },
    _open: new Set(),
    _backfillState: { running: null, area: null, result: null, error: null },
    _timeline: { key: null, history: null, error: null },
    _tags: { list: [], suggestions: [], error: null },
    _prompts: { area: null, list: [] },
    _range: "24h",
    _timelineEnd: null,
    _seriesChoices: {},
    _narrow: false,
    _renderContent() {},
    _fetchTimeline() {},
    _fetchArea() {},
    ...extra,
  });
}

/** Which tab is selected, and what the section holds. */
function shown(p) {
  const html = p._renderArea();
  return {
    html,
    selected: [...html.matchAll(/data-section="(\w+)"[^>]*aria-selected="true"/g)].map((m) => m[1]),
    section: html.slice(html.indexOf('class="area-section"')),
  };
}

const click = (p, selector, dataset) => {
  const element = { dataset, hasAttribute: () => false };
  p._onClick({ type: "click", preventDefault() {}, target: { closest: (s) => (s === selector ? element : null) } });
};

test("the timeline is first, and a chosen section stays across refreshes and rooms", () => {
  const p = panel();
  assert.deepEqual(shown(p).selected, ["timeline"]);
  assert.match(shown(p).section, /timeline-card/);
  click(p, "[data-section]", { section: "sensors" });
  p._detail = detailOf("Study"); // a refresh
  assert.deepEqual(shown(p).selected, ["sensors"]);
  assert.match(shown(p).section, /No sensors\./);
  assert.doesNotMatch(shown(p).section, /timeline-card/);

  p._selectArea("Hall");
  // While the room loads, the tabs and the frame stay where they were.
  assert.deepEqual(shown(p).selected, ["sensors"]);
  assert.match(shown(p).section, /Loading/);
  p._detail = detailOf("Hall");
  assert.deepEqual(shown(p).selected, ["sensors"]);
  assert.match(shown(p).html, /data-shows="sensors\/Hall"/);
});

test("the overview's moments to check open the timeline, whatever was on show", () => {
  const p = panel({ _section: "details", _prompts: {}, _showTab() {} });
  click(p, "[data-check-area]", { checkArea: "Hall" });
  assert.equal(p._section, "timeline");
});

test("a section a room has nothing for says so, and stays put", () => {
  const lines = {
    sensors: /No sensors\./,
    tracker: /Not started yet/,
    details: /No details for this room\./,
  };
  for (const [section, line] of Object.entries(lines)) {
    const p = panel({ _section: section, _detail: detailOf("Study", { details: undefined }) });
    assert.deepEqual(shown(p).selected, [section]);
    assert.match(shown(p).section, line);
  }
});

test("the column keeps the state, behaviour and admin links beside any section", () => {
  for (const [key] of SECTIONS) {
    const { html } = shown(panel({ _section: key }));
    const column = html.slice(0, html.indexOf('class="area-main"'));
    assert.match(column, /<h1 class="visually-hidden">Study<\/h1>/);
    assert.match(column, /role="meter"/);
    assert.match(column, /Behaviour/);
    assert.match(column, /data-settings=.*data-setup=/s);
  }
  const reader = panel({ _hass: { user: { is_admin: false }, states: {} } });
  assert.doesNotMatch(shown(reader).html, /data-settings|data-setup/);
});

test("headings run from the room to its cards, and the tab is the section's title", () => {
  for (const [key] of SECTIONS) {
    const { html, section } = shown(panel({ _section: key }));
    assert.ok(html.indexOf("<h1") < html.indexOf("<h2"), key);
    assert.match(section, /<h2/, key);
  }
  const { section } = shown(panel());
  assert.match(section, /<h2 class="visually-hidden">Timeline<\/h2>/);
  assert.doesNotMatch(section, /class="card-header"/);
  assert.match(section, /range-picker[^]*data-key="help-timeline"/);
  // The overview's timeline keeps its header.
  const home = panel()._timelineCard({ name: "@home", detail: { sensors: [] } }, { title: "Home timeline" });
  assert.match(home, /<h2 class="card-title">Home timeline<\/h2>/);
  assert.match(areaViewCss, /\.area-section \.card-title, \.area-section ha-card > h2\.card-header \{[^}]*clip-path/);
});

test("room names and errors are escaped", () => {
  const name = '<img src=x>"';
  const p = panel({ _areaName: name, _data: { areas: [overview(name)] }, _detail: null, _detailError: "<b>no</b>" });
  const { html } = shown(p);
  assert.doesNotMatch(html, /<img|<b>/);
  assert.match(html, /data-shows="timeline\/&lt;img src=x&gt;&quot;"/);
  assert.match(html, /&lt;b&gt;no&lt;\/b&gt;/);
});

test("the typical week runs from 0 to 100% in every room", () => {
  const slots = { "0,0": 0.1, "0,1": 0.2 };
  const html = panel()._weekCard({ weekly: { slots, data_points: { "0,0": 1, "0,1": 1 } } });
  assert.match(html, /--v: 0\.100/);
  assert.match(html, /--v: 0\.200/);
  assert.match(html, /<span>0%<\/span><span class="ramp"><\/span><span>100%<\/span>/);
});

test("arrows, Home and End move between sections", () => {
  assert.equal(sectionFromKey("ArrowRight", "timeline"), "sensors");
  assert.equal(sectionFromKey("ArrowLeft", "timeline"), "details");
  assert.equal(sectionFromKey("ArrowLeft", "timeline", true), "sensors");
  assert.equal(sectionFromKey("Home", "week"), "timeline");
  assert.equal(sectionFromKey("End", "week"), "details");
  assert.equal(sectionFromKey("Tab", "week"), null);
});

test("an arrow on a section tab selects the next and focuses it", () => {
  const listeners = {};
  const node = () => ({
    listeners,
    dataset: {},
    style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    addEventListener() {},
    setAttribute() {},
    toggleAttribute() {},
    append() {},
    querySelector: () => node(),
    querySelectorAll: () => [],
  });
  const focused = [];
  const content = {
    ...node(),
    addEventListener: (type, fn) => (listeners[type] ??= []).push(fn),
    querySelector: (selector) => ({ focus: () => focused.push(selector) }),
  };
  const previous = globalThis.document;
  globalThis.document = { createElement: node };
  const p = panel({ shadowRoot: { ...node(), querySelector: (s) => (s === ".content" ? content : node()) } });
  p._renderFrame();
  globalThis.document = previous;
  p._content = content;
  let prevented = 0;
  const tab = { dataset: { section: "timeline" } };
  for (const fn of listeners.keydown) {
    fn({ key: "ArrowRight", target: { closest: (s) => (s === "[role=tab][data-section]" ? tab : null) }, preventDefault: () => prevented++ });
  }
  assert.equal(p._section, "sensors");
  assert.deepEqual(focused, ['[data-section="sensors"]']);
  assert.equal(prevented, 1);
});

/** A stand-in body: setting innerHTML replaces the section and column, unscrolled. */
function scrolling() {
  let section;
  let side;
  const draw = (shows) => {
    section = { dataset: { shows }, scrollTop: 0 };
    side = { scrollTop: 0 };
  };
  return {
    draw,
    querySelector: (selector) => ({ ".area-section": section, ".area-side": side })[selector] ?? null,
    get section() {
      return section;
    },
    get side() {
      return side;
    },
  };
}

test("a redraw keeps the scroll, a change of room or section doesn't", () => {
  for (const [next, kept] of [["sensors/Study", 90], ["sensors/Hall", 0], ["details/Study", 0]]) {
    const body = scrolling();
    body.draw("sensors/Study");
    body.section.scrollTop = 90;
    body.side.scrollTop = 7;
    const restore = keepScroll(body);
    body.draw(next);
    restore();
    assert.equal(body.section.scrollTop, kept, next);
    assert.equal(body.side.scrollTop, 7);
    // Cards lay out late, which can clamp the scroll: put back again then.
    body.section.scrollTop = 0;
    nextFrames();
    assert.equal(body.section.scrollTop, kept, next);
  }
});

test("the panel's redraw keeps the section's scroll", () => {
  const body = scrolling();
  body.draw("sensors/Study");
  body.section.scrollTop = 120;
  const content = { style: {}, offsetHeight: 0, querySelector: () => null, querySelectorAll: () => [] };
  const p = panel({
    _section: "sensors",
    _plan: {},
    _content: content,
    _body: {
      querySelector: (s) => body.querySelector(s),
      set innerHTML(html) {
        body.draw(html.match(/data-shows="([^"]*)"/)[1]);
      },
    },
    _renderNotice: () => null,
    _syncAreaPicker() {},
    _planElement: () => null,
    _focusedControl: () => null,
    _updateLiveProperties() {},
    _applyHover() {},
    _applyDrag() {},
    _focusSeries() {},
    shadowRoot: {},
  });
  delete p._renderContent;
  p._renderContent();
  assert.equal(body.section.scrollTop, 120);
  nextFrames();
});

test("a redraw finds the focused tab, section, link or button again", () => {
  const element = (attributes, classes = []) => ({
    dataset: {},
    hasAttribute: (name) => name in attributes,
    getAttribute: (name) => attributes[name],
    matches: (selector) => classes.includes(selector),
    closest: () => null,
  });
  const find = (el) => panel({ shadowRoot: { activeElement: el }, _content: { contains: () => true } })._focusedControl();
  assert.equal(find(element({ "data-section": "week" })), '[data-section="week"]');
  assert.equal(find(element({ "data-settings": "" })), '[data-settings=""]');
  assert.equal(find(element({ "data-setup": "" })), '[data-setup=""]');
  assert.equal(find(element({ "data-backfill": "study" })), '[data-backfill="study"]');
  assert.equal(find(element({}, [".area-section"])), ".area-section");
});

test("open folds are still open when the section is drawn again", () => {
  const p = panel({ _section: "details" });
  assert.doesNotMatch(shown(p).section, / expanded/);
  p._open.add("details/Study/prior");
  assert.equal(shown(p).section.match(/ expanded/g).length, 1);
});

test("the frame is given what is left of the screen, scrolled or not", () => {
  globalThis.innerHeight = 720;
  for (const scrolled of [0, 300]) {
    const set = {};
    const layout = {
      getBoundingClientRect: () => ({ top: 177 - scrolled }),
      style: { setProperty: (name, value) => (set[name] = value) },
    };
    const content = { querySelector: () => layout, getBoundingClientRect: () => ({ top: 109 - scrolled }) };
    fitArea({ getBoundingClientRect: () => ({ bottom: 108 }) }, content);
    assert.equal(set["--area-height"], "531px");
  }
});

test("a fresh page opens on the timeline", () => {
  const { attachShadow, _renderFrame } = Panel.prototype;
  Panel.prototype.attachShadow = () => ({});
  Panel.prototype._renderFrame = () => {};
  try {
    assert.equal(new Panel()._section, "timeline");
  } finally {
    Panel.prototype.attachShadow = attachShadow;
    Panel.prototype._renderFrame = _renderFrame;
  }
});
