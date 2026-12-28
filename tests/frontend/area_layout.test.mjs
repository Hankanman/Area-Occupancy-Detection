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
const { SECTIONS, areaViewCss, fitArea, sectionFromKey, updateArea } = await import(`${panelDir}area-view.js`);
const { stripName, timelineHtml } = await import(`${panelDir}timeline.js`);

/** A room's strips as drawn: each name's parts, "|" between them. */
function strips(names, areaName = "Living Room") {
  const series = names.map((name, index) => ({ sensor: { entity_id: `binary_sensor.s${index}`, name, input_type: "motion" }, index, segments: [], pts: [], colour: "red" }));
  const model = { start: 0, end: 1, range: { label: "24 h", tick: 1 }, probability: [], tags: [], suggestions: [], gaps: [], series };
  const { body } = timelineHtml(model, { rangeKey: "24h", hidden: new Set(), areaName });
  return [...body.matchAll(/class="strip-name" dir="auto">(.*?)<\/span><\/div>|class="strip-name" dir="auto">([^<]*)<\/span>/g)].map((m) =>
    m[2] ?? `${m[1]}</span>`.replace(/<\/span><span class="strip-\w+">/g, "|").replace(/<\/?span[^>]*>/g, "")
  );
}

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
    _content: { querySelector: () => null },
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
  assert.match(areaViewCss, /\.area-section ha-card > h2\.card-header \{[^}]*clip-path/);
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

/** The panel's own listeners, wired to a stand-in page. */
function wired(extra = {}) {
  const listeners = {};
  const node = () => ({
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
    addEventListener: (type, fn, options) => {
      (listeners[type] ??= []).push(fn);
      (listeners[`${type} options`] ??= []).push(options);
    },
    querySelector: (selector) => ({ focus: () => focused.push(selector), scrollIntoView() {}, closest: () => null }),
  };
  const previous = globalThis.document;
  globalThis.document = { createElement: node };
  const p = panel({ shadowRoot: { ...node(), querySelector: (s) => (s === ".content" ? content : node()) }, ...extra });
  p._renderFrame();
  globalThis.document = previous;
  p._content = content;
  const fire = (type, event) => listeners[type].forEach((fn) => fn({ type, preventDefault() {}, ...event }));
  return { p, fire, focused, listeners };
}

test("arrows on a section tab select and focus the next, mirrored right to left", () => {
  for (const [direction, expected] of [["ltr", "sensors"], ["rtl", "details"]]) {
    const { p, fire, focused } = wired();
    const previous = globalThis.getComputedStyle;
    globalThis.getComputedStyle = () => ({ direction });
    let prevented = 0;
    const tab = { dataset: { section: "timeline" } };
    fire("keydown", { key: "ArrowRight", target: { closest: (s) => (s === "[role=tab][data-section]" ? tab : null) }, preventDefault: () => prevented++ });
    globalThis.getComputedStyle = previous;
    assert.equal(p._section, expected);
    assert.deepEqual(focused, [`[data-section="${expected}"]`]);
    assert.equal(prevented, 1);
  }
});

test("a wheel, press or key ends the scroll to the prompts", () => {
  for (const type of ["wheel", "pointerdown", "keydown"]) {
    const { p, fire } = wired({ _timelineSource: () => null });
    p._toPrompts = 1;
    fire(type, { key: "a", target: { closest: () => null } });
    assert.equal(p._toPrompts, 0, type);
  }
  // Enter on the link itself still asks for them.
  const { p, fire } = wired({ _prompts: {}, _showTab() {} });
  const link = { dataset: { checkArea: "Hall" } };
  fire("keydown", { key: "Enter", target: { closest: (s) => (s === "[data-check-area]" ? link : null) } });
  assert.ok(p._toPrompts > 0);
});

/**
 * A frame already on the page. Each scroller's fill is as tall as its content
 * or its held height, and anything that shortens it clamps the scroll, as a
 * browser does when it lays out.
 */
function frame() {
  const attributed = (extra) => ({
    attributes: {},
    setAttribute(name, value) {
      this.attributes[name] = value;
    },
    ...extra,
  });
  const scroller = (shows) => {
    const box = {
      style: { minHeight: "" },
      content: 500,
      writes: 0,
      get offsetHeight() {
        return Math.max(this.content, parseFloat(this.style.minHeight) || 0);
      },
      set innerHTML(html) {
        this.html = html;
        this.writes++;
        this.content = 0; // the new cards haven't rendered
      },
    };
    return attributed({ dataset: { shows }, firstElementChild: box, scrollTop: 0 });
  };
  const side = scroller("Study");
  const section = scroller("sensors/Study");
  const tabs = SECTIONS.map(([key]) => attributed({ dataset: { section: key } }));
  const help = {
    writes: 0,
    set innerHTML(html) {
      this.html = html;
      this.writes++;
    },
  };
  return {
    side,
    section,
    tabs,
    help,
    querySelector: (s) => ({ ".area-side": side, ".area-section": section, ".area-help": help })[s] ?? null,
    querySelectorAll: () => tabs,
  };
}

const parts = (extra = {}) => ({ room: "Study", section: "sensors", side: "a", content: "b", help: "?", ...extra });

test("a redraw keeps the scrollers, holding their height until the cards are in", () => {
  const f = frame();
  const { side, section } = f;
  section.scrollTop = 90;
  side.scrollTop = 7;
  updateArea(f, parts());
  assert.equal(f.querySelector(".area-section"), section);
  assert.equal(section.firstElementChild.html, "b");
  assert.equal(side.firstElementChild.html, "a");
  assert.equal(section.firstElementChild.style.minHeight, "500px");
  assert.equal(side.firstElementChild.style.minHeight, "500px");
  assert.deepEqual([section.scrollTop, side.scrollTop], [90, 7]);
  section.firstElementChild.content = 500;
  nextFrames();
  assert.equal(section.firstElementChild.style.minHeight, "");
});

test("two redraws close together don't let go of the height early", () => {
  const f = frame();
  const box = f.section.firstElementChild;
  updateArea(f, parts());
  const first = frames.splice(0);
  updateArea(f, parts({ content: "c" }));
  assert.equal(box.style.minHeight, "500px", "the second holds what the first held");
  const second = frames.splice(0);
  // Both of the first redraw's frames pass; the second's cards are not in yet.
  first.forEach((fn) => fn());
  nextFrames();
  assert.equal(box.style.minHeight, "500px");
  second.forEach((fn) => fn());
  nextFrames();
  assert.equal(box.style.minHeight, "");
});

test("a change of room or section starts at the top, without the old height", () => {
  for (const [next, side, section] of [
    [{ room: "Hall" }, 0, 0],
    [{ section: "details" }, 7, 0],
  ]) {
    const f = frame();
    f.section.scrollTop = 90;
    f.side.scrollTop = 7;
    updateArea(f, parts(next));
    assert.deepEqual([f.side.scrollTop, f.section.scrollTop], [side, section]);
    assert.equal(f.section.firstElementChild.style.minHeight, "");
    nextFrames();
  }
});

test("the tabs stay, with the selected one the only Tab stop and naming the panel", () => {
  const f = frame();
  updateArea(f, parts({ section: "week" }));
  for (const tab of f.tabs) {
    const on = tab.dataset.section === "week";
    assert.deepEqual(tab.attributes, { "aria-selected": String(on), tabindex: on ? "0" : "-1" });
  }
  assert.equal(f.section.attributes["aria-labelledby"], "area-tab-week");
  nextFrames();
  // And the same in a frame drawn from scratch.
  const { html } = shown(panel({ _section: "week" }));
  assert.match(html, /role="tabpanel" aria-labelledby="area-tab-week"/);
  assert.equal(html.match(/tabindex="0"[^>]*>Typical week</g)?.length, 1);
  assert.equal(html.match(/role="tab"[^>]*tabindex="-1"/g).length, SECTIONS.length - 1);
});

test("the help is only redrawn when it changes", () => {
  const f = frame();
  updateArea(f, parts());
  updateArea(f, parts());
  updateArea(f, parts({ help: "!" }));
  assert.equal(f.help.writes, 2);
  nextFrames();
});

test("each section's help is at the end of the tabs, not in a row of its own", () => {
  for (const [section, key] of [["sensors", "help-sensors"], ["week", "help-week"], ["tracker", "help-tracker"]]) {
    const p = panel({ _section: section, _detail: detailOf("Study", { tracker_detail: { channels: {} } }) });
    const { html, section: content } = shown(p);
    assert.match(html.slice(html.indexOf('class="area-help"'), html.indexOf('class="area-section"')), new RegExp(key));
    assert.doesNotMatch(content, /card-header|details class="help"/);
    p._open.add(key);
    assert.match(p._renderArea(), new RegExp(`data-key="${key}" open`));
  }
  for (const section of ["timeline", "details", "tracker"]) {
    assert.match(shown(panel({ _section: section })).html, /<span class="area-help"><\/span>/, section);
  }
});

/** The panel redrawing itself over a stand-in page. */
function redrawing(extra = {}) {
  const f = frame();
  const fitted = [];
  const content = { style: {}, offsetHeight: 0, querySelector: () => (fitted.push(1), null), querySelectorAll: () => [] };
  const p = panel({
    _section: "sensors",
    _plan: {},
    _content: content,
    _body: f,
    _pageTabs: {},
    _renderNotice: () => null,
    _syncAreaPicker() {},
    _planElement: () => null,
    _focusedControl: () => null,
    _updateLiveProperties() {},
    _applyHover() {},
    _applyDrag() {},
    _focusSeries() {},
    shadowRoot: {},
    ...extra,
  });
  delete p._renderContent;
  return { p, f, content, fitted };
}

test("the panel's redraw goes into the frame there is", () => {
  const { p, f } = redrawing();
  f.section.scrollTop = 120;
  p._renderContent();
  assert.match(f.section.firstElementChild.html, /No sensors\./);
  assert.match(f.side.firstElementChild.html, /Behaviour/);
  assert.equal(f.section.scrollTop, 120);
  assert.equal(f.html, undefined, "the frame itself wasn't replaced");
  nextFrames();
});

test("the frame is fitted to the screen after a render, and again once laid out", () => {
  const { p, fitted } = redrawing();
  p._renderContent();
  assert.equal(fitted.length, 1);
  nextFrames();
  assert.equal(fitted.length, 2);
});

test("a resize refits the frame, only while the panel is shown", () => {
  const heard = new Map();
  globalThis.addEventListener = (type, fn) => heard.set(type, fn);
  globalThis.removeEventListener = (type, fn) => heard.get(type) === fn && heard.delete(type);
  let asked = 0;
  const p = panel({ _subscribe() {}, _content: { querySelector: () => (asked++, null) } });
  p.connectedCallback();
  heard.get("resize")();
  assert.equal(asked, 1);
  p._tab = "overview";
  heard.get("resize")();
  assert.equal(asked, 1);
  p.disconnectedCallback();
  assert.ok(!heard.has("resize"));
});

test("going back to the timeline fetches its history and drops the old reading", () => {
  let fetched = 0;
  const p = panel({ _section: "week", _hoverAt: 5, _fetchTimeline: () => fetched++ });
  click(p, "[data-section]", { section: "sensors" });
  assert.equal(fetched, 0);
  assert.equal(p._hoverAt, null);
  p._hoverAt = 5;
  click(p, "[data-section]", { section: "timeline" });
  assert.equal(fetched, 1);
  assert.equal(p._hoverAt, null);
});

test("a link from Health opens the section that shows the problem", () => {
  const health = { data: { areas: [
    { area_name: "Hall", issues: [{ entity_id: "binary_sensor.hall" }] },
    { area_name: "Study", issues: [{ issue_type: "insufficient_priors" }] },
  ] } };
  const follow = (tagName, area, section = "week") => {
    const p = panel({ _tab: "health", _section: section, _insights: { health }, _showTab() {} });
    const link = { tagName, dataset: { area } };
    p._onClick({ type: "click", preventDefault() {}, target: { closest: (s) => (s === "[data-area]" ? link : null) } });
    assert.equal(p._areaName, area);
    return p._section;
  };
  assert.equal(follow("H2", "Hall"), "sensors");
  assert.equal(follow("LI", "Hall"), "tracker");
  assert.equal(follow("H2", "Study"), "week", "no sensor to show: the section stays");
  // Elsewhere a room's link leaves the section alone.
  const p = panel({ _tab: "overview", _section: "week", _showTab() {} });
  click(p, "[data-area]", { area: "Hall" });
  assert.equal(p._section, "week");
});

/** A section holding the prompts, noting each scroll to them. */
function prompted() {
  const scrolled = [];
  const section = { scrollTop: 0 };
  const prompts = {
    scrollIntoView(options) {
      scrolled.push(options);
      section.scrollTop = 300;
    },
    closest: () => section,
  };
  return { scrolled, content: { querySelector: (s) => (s === ".area-section .prompts" ? prompts : null) } };
}

test("the Overview's link scrolls the prompts into view, and again as the graph arrives", () => {
  const { scrolled, content } = prompted();
  const p = panel({ _prompts: {}, _showTab() {}, _content: content });
  click(p, "[data-check-area]", { checkArea: "Hall" });
  nextFrames();
  assert.deepEqual(scrolled, [{ block: "nearest" }]);
  assert.equal(p._revealedAt, 300);
  p._revealPrompts(); // as each redraw does
  nextFrames();
  assert.equal(scrolled.length, 2);
  p._toPrompts = 0;
  p._revealPrompts();
  nextFrames();
  assert.equal(scrolled.length, 2);
  p._toPrompts = Date.now() - 1;
  p._revealPrompts();
  nextFrames();
  assert.equal(scrolled.length, 2);
});

test("every redraw asks for the prompts while the link's time lasts", () => {
  let asked = 0;
  const { p } = redrawing({ _revealPrompts: () => asked++ });
  p._toPrompts = Date.now() + 1000;
  p._renderContent();
  p._renderContent();
  assert.equal(asked, 2);
  nextFrames();
});

test("moving to another tab ends the scroll to the prompts, and the link still starts it", () => {
  const { content } = prompted();
  const p = panel({
    _prompts: {},
    _content: content,
    _pageTabs: { querySelectorAll: () => [] },
    _fetchHome() {},
    _fetchInsight() {},
    _fetchPromptSummary() {},
    _fetchPlan() {},
  });
  delete p._showTab;
  p._tab = "overview";
  click(p, "[data-check-area]", { checkArea: "Hall" });
  assert.equal(p._tab, "area");
  assert.ok(p._toPrompts > 0);
  nextFrames();
  p._showTab("accuracy");
  assert.equal(p._toPrompts, 0);
});

test("focus moving, or a scroll that isn't ours, ends the scroll to the prompts", () => {
  const { p, fire, listeners } = wired({ _focusSeries() {} });
  assert.equal(listeners["scroll options"][0]?.capture, true, "scroll events don't bubble");
  const scroll = (scrollTop, matches = true) => fire("scroll", { target: { scrollTop, matches: () => matches } });
  p._toPrompts = 1;
  p._revealedAt = undefined;
  scroll(0);
  assert.equal(p._toPrompts, 1, "nothing of ours to compare with yet");
  p._revealedAt = 300;
  scroll(300);
  scroll(40, false); // the column, or a list inside
  assert.equal(p._toPrompts, 1);
  scroll(0);
  assert.equal(p._toPrompts, 0);
  p._toPrompts = 1;
  fire("focusin", { target: {} });
  assert.equal(p._toPrompts, 0);
});

test("Accept all going leaves the keyboard on Tag a period", (t) => {
  const page = globalThis.document;
  t.after(() => (globalThis.document = page));
  globalThis.document = { ...page, activeElement: null };
  for (const gone of [null, { disabled: true, closest: () => null }]) {
    const focused = [];
    const tag = { focus: () => focused.push("tag") };
    const { p, content } = redrawing({ _focusedControl: () => '[data-tag-accept-all=""]' });
    content.querySelector = (s) => (s === "[data-tag-new]" ? tag : s.startsWith("[data-tag-accept-all") ? gone : null);
    p._renderContent();
    nextFrames();
    assert.deepEqual(focused, ["tag"]);
  }
});

test("the frame keeps its sizes: safe area, one scroller, two columns, short screens", () => {
  assert.match(areaViewCss, /height: calc\(var\(--area-height, 100vh\) - var\(--safe-area-inset-bottom, 0px\)\);/);
  assert.match(areaViewCss, /\.area-section \{[^}]*min-height: 0;[^}]*overflow-y: auto;/);
  assert.match(areaViewCss, /@container area \(min-width: 720px\) \{\s*\.area-layout \{ grid-template-columns: clamp\(/);
  assert.match(areaViewCss, /@media \(min-height: 560px\) \{\s*@container area \(min-width: 720px\) \{\s*\.area-layout \{[^}]*height:/);
});

test("Accept all is short on the Area tab, and says what of to a screen reader", () => {
  const p = panel({ _tags: { list: [], suggestions: [{}, {}, {}], error: null } });
  assert.match(shown(p).section, />Accept all 3<span class="visually-hidden"> suggested tags<\/span></);
  assert.match(areaViewCss, /\.now-button:disabled \{ visibility: hidden; \}/);
  assert.match(areaViewCss, /\.timeline-controls \.tag-button \{ margin-inline-start: 0; \}/);
});

test("a strip's name drops the room's, wherever it is", () => {
  assert.equal(stripName("Multisensor 1 Living Room Motion 1", "Living Room"), "Multisensor 1 Motion 1");
  assert.equal(stripName("Living Room Door", "Living Room"), "Door");
  assert.equal(stripName("Halloween lamp", "Hall"), "Halloween lamp");
  assert.equal(stripName("Hall", "Hall"), "Hall");
  assert.equal(stripName("Media (TV) on", "(TV)"), "Media on");
  assert.equal(stripName("Kitchen occupancy", ""), "Kitchen occupancy");
  assert.match(areaViewCss, /\.strip-name \{[^}]*max-width:[^}]*text-overflow: ellipsis/);
  assert.match(areaViewCss, /\.strip-head \{ flex: 0 1000 auto; min-width: 2\.5em; \}/);
  assert.match(areaViewCss, /\.strip-tail \{ flex: 0 1 auto; min-width: 0; \}/);
  assert.match(areaViewCss, /\.strip-head, \.strip-tail \{[^}]*text-overflow: ellipsis/);
  assert.match(areaViewCss, /\.strip-end \{ flex: none;/);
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
  assert.equal(find(element({ "data-tag-new": "" })), '[data-tag-new=""]');
  assert.equal(find(element({ "data-tag-accept-all": "" })), '[data-tag-accept-all=""]');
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

test("a name in parts stays hidden on a narrow page, like the others", () => {
  assert.match(areaViewCss, /:host\(:not\(\[narrow\]\)\) \.area-section \.strip-name:has\(\.strip-tail\) \{ display: inline-flex; \}/);
  assert.doesNotMatch(areaViewCss, /^\.area-section \.strip-name:has/m);
});

test("a room's strips can be told apart", () => {
  assert.deepEqual(strips(["Aqara FP2 presence zone 1 motion sensor", "Aqara FP2 presence zone 2 motion sensor"]), [
    "Aqara FP2 presence zone| 1 motion sensor",
    "Aqara FP2 presence zone| 2 motion sensor",
  ]);
  // Where dropping the room's name makes two alike, it stays on that one.
  assert.deepEqual(strips(["Motion", "Living Room Motion", "Living Room Door"]), ["Motion", "Living| Room Motion", "Door"]);
  // Nor may the name given back match another's short one.
  const nested = strips(["Motion", "Living Room Motion", "Living Living Room Room Motion"]);
  assert.equal(new Set(nested.map((name) => name.replaceAll("|", ""))).size, 3, nested.join(", "));
  // A closing number is never cut, and the word that differs starts the ending.
  assert.deepEqual(strips(["Belegungsmelder 1", "Belegungsmelder 2"]), ["Belegungsmelder| 1", "Belegungsmelder| 2"]);
  assert.deepEqual(strips(["Wardrobe door left contact", "Wardrobe door right contact"]), ["Wardrobe door| left contact", "Wardrobe door| right contact"]);
  // A very short start isn't worth cutting: "Big" stays with the rest.
  assert.deepEqual(strips(["Big contact sensor", "Old contact sensor"]), ["Big contact sensor", "Old contact sensor"]);
  assert.deepEqual(strips(["TV motion sensor"]), ["TV motion sensor"]);
  // Differing only at the start: whole, so the start is what survives a cut.
  assert.deepEqual(strips(["Left side contact sensor", "Right side contact sensor"]), ["Left side contact sensor", "Right side contact sensor"]);
});

test("every part of a strip's name is escaped", () => {
  const [drawn] = strips(["<head> words <b> <i> <x>"]);
  assert.equal(drawn, "&lt;head&gt; words &lt;b&gt;| &lt;i&gt;| &lt;x&gt;");
});

test("a room picked while another loads is fetched once that reply lands", async () => {
  const asked = [];
  const replies = [];
  const p = panel({
    _hass: { states: {}, callWS: (m) => (asked.push(m.area_name), new Promise((resolve) => replies.push(resolve))) },
  });
  delete p._fetchArea;
  p._fetchArea(true);
  p._selectArea("Hall");
  replies[0](detailOf("Study"));
  await new Promise((resolve) => setTimeout(resolve));
  assert.deepEqual(asked, ["Study", "Hall"]);
  replies[1](detailOf("Hall"));
  await new Promise((resolve) => setTimeout(resolve));
  assert.equal(p._detail.area_name, "Hall");
});
