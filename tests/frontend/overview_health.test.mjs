// The Overview and Health layouts (#1023): what the summary says and links to,
// what a tile holds occupied or clear, rooms shown and hidden from their strips,
// and problems above the learning table.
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

const dir = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${dir}area-occupancy-panel.js`);
const Panel = defined.get("area-occupancy-panel");
const { fitTiles, overviewCss, overviewStyle } = await import(`${dir}overview.js`);
const { healthStyle } = await import(`${dir}health.js`);
const { tooltipStart } = await import(`${dir}timeline.js`);

const HOSTILE = `<img src=x onerror="alert(1)">`;

const panel = (extra = {}) =>
  Object.assign(Object.create(Panel.prototype), {
    _hass: { user: { is_admin: true }, states: {} },
    _open: new Set(),
    _insights: { accuracy: { data: null, error: null }, health: { data: null, error: null } },
    _promptSummary: { data: null },
    _data: { areas: [] },
    _thresholdError: null,
    ...extra,
  });

const area = (extra = {}) => ({
  area_name: "Study",
  area_id: "study",
  probability: 0.1,
  threshold: 0.5,
  occupied: false,
  drivers: [],
  ...extra,
});

/** The elements of `html` with a class, as their whole opening tag and text. */
const facts = (html) => [...html.matchAll(/<(a|div)([^>]*class="fact[^"]*"[^>]*)>(.*?)<\/\1>/gs)].map((m) => ({ tag: m[1], attrs: m[2], text: m[3].replace(/<[^>]*>/g, "").replace(/\s+/g, " ").trim() }));

const summaryPanel = () =>
  panel({
    _insights: { accuracy: { data: { areas: [{ last_month: { days: 4, agreement: 0.72 } }, { last_month: { days: 4, agreement: 0.94 } }] }, error: null } },
    _promptSummary: { data: { areas: [{ area_name: "Study", count: 3 }, { area_name: "Hall", count: 1 }] } },
  });

test("the summary gives each fact and its link, the moments last", () => {
  const html = summaryPanel()._homeSummary([area({ occupied: true, method: "tracker" }), area({ area_name: "Hall" })]);
  const [occupied, accuracy, learned, check] = facts(html);
  assert.equal(occupied.text, "1 of 2 occupied now");
  assert.equal(accuracy.text, "72–94% agreed with motion sensors this month");
  assert.match(accuracy.attrs, /href="#" data-tab="accuracy"/);
  assert.equal(learned.text, "1 of 2 routines learned");
  assert.match(learned.attrs, /data-tab="health"/);
  assert.equal(check.text, "4 moments to check, most in Study");
  assert.match(check.attrs, /data-check-area="Study"/);
});

test("the summary leaves out what says nothing, and keeps the rest in place", () => {
  const all = [area({ method: "tracker" }), area({ area_name: "Hall", tracker: { engaged: true } })];
  const p = summaryPanel();
  p._promptSummary.data.areas = [];
  const html = p._homeSummary(all);
  assert.equal(facts(html).length, 2);
  assert.doesNotMatch(html, /learned|to check/);
  // Day one still says how far along the home is.
  const learning = [area({ tracker: { engaged: false, reason: "collecting history", history_days: 3, engage_days: 7 } })];
  assert.match(p._homeSummary(learning), /data-tab="health"[^>]*>.*day 3<span class="unit"> of 7/s);
});

test("a tile holds the same parts occupied or clear, with no blank line", () => {
  const p = panel();
  const busy = p._areaTile(area({ occupied: true, probability: 0.8, held: true, drivers: [{ name: "Study motion", input_type: "motion" }], activity: { id: "working" } }));
  const clear = p._areaTile(area());
  for (const html of [busy, clear]) {
    for (const part of ['class="tile-name"', 'class="chip-text"', 'class="probability-value"', 'class="tile-about"', 'role="meter"']) {
      assert.ok(html.includes(part), part);
    }
  }
  assert.match(busy, /<span class="chip-text">Occupied<\/span>/);
  // Held is said ahead of why, where it can't squeeze the name.
  assert.match(busy, /tile-why held"[^>]*><span class="tile-held" title="Wasp in Box[^"]*">Door closed<\/span><span class="tile-cause">From motion<\/span>/);
  assert.equal((busy.match(/<ha-label/g) || []).length, 1);
  assert.match(p._areaTile(area({ occupied: true, method: "tracker", tracker: { holding: true } })), /<span class="tile-held" title="Below the switch-on level[^"]*">Holding<\/span><\/div>/);
  // Held words keep their width; only the reason may be cut.
  assert.match(overviewCss, /\.tile-held \{[^}]*flex: none;[^}]*nowrap/);
  assert.match(overviewCss, /\.tile-cause \{[^}]*text-overflow: ellipsis/);
  // Too little room for a useful part of the reason: it wraps out of sight.
  assert.match(overviewCss, /\.tile-why\.held \{[^}]*flex-wrap: wrap;[^}]*max-height/);
  assert.match(overviewCss, /\.tile-doing \+ \.tile-why\.held \{ max-height: 1\.3em; \}/);
  assert.match(overviewCss, /\.tile-cause \{ flex: 1 1 6em;/);
  assert.match(busy, /aria-label="Study: occupied, 80%, door closed"/);
  assert.match(clear, /title="Clear">.*<span class="chip-text">Clear<\/span>/);
  assert.match(clear, /<div class="tile-about"><\/div>/);
  assert.doesNotMatch(clear, /tile-why|&nbsp;/);
  assert.match(p._areaTile(area({ prior_learned: true, prior: 0.2 })), /tile-why[^>]*>Usually 20% occupied at this time/);
});

/** A panel on the Overview with a home of two rooms and its history held. */
function homePanel(first = "Study", second = HOSTILE) {
  const rooms = [first, second].map((name, i) => ({
    area_name: name,
    occupancy_entity_id: `binary_sensor.room_${i}`,
    probability_entity_id: `sensor.room_${i}`,
  }));
  const p = panel({
    _tab: "overview",
    _range: "24h",
    _timelineEnd: null,
    _narrow: false,
    _seriesChoices: {},
    _home: { data: { areas: rooms, probability_entity_id: "sensor.home" } },
  });
  p._renderContent = () => {};
  const source = p._timelineSource();
  const lu = Date.now() / 1000 - 3600;
  p._timeline = {
    key: p._timelineKey(source),
    error: null,
    history: Object.fromEntries(source.detail.sensors.map((s) => [s.entity_id, [{ lu, s: s.percent ? "40" : "on" }]])),
  };
  p.card = () => p._timelineCard(p._timelineSource(), { stripToggles: true, probabilityLabel: "Home" });
  return p;
}

/** A click on the control carrying `data-series-toggle="id"`. */
const press = (p, id) => {
  const button = { dataset: { seriesToggle: id } };
  p._onClick({ type: "click", preventDefault() {}, target: { closest: (s) => (s === "button[data-series-toggle]" ? button : null) } });
};

const strip = (html, id) => html.match(new RegExp(`<button[^>]*data-series-toggle="${id}"[^>]*>`))?.[0];
const bands = (html) => (html.match(/class="band[ "]/g) || []).length;

test("a strip's name shows and hides its room, and stays so over refreshes", () => {
  globalThis.localStorage = { store: {}, setItem(k, v) { this.store[k] = v; } };
  const p = homePanel();
  const first = p.card();
  assert.match(strip(first, "binary_sensor.room_0"), /aria-pressed="true"/);
  assert.equal(bands(first), 2);

  press(p, "binary_sensor.room_0");
  for (const html of [p.card(), p.card()]) {
    assert.match(strip(html, "binary_sensor.room_0"), /aria-pressed="false"[^>]*title="Show Study"/);
    assert.equal(bands(html), 1, "its band goes, its strip stays");
  }
  assert.match(localStorage.store["area-occupancy-timeline-series"], /"binary_sensor.room_0":false/);

  press(p, "binary_sensor.room_0");
  assert.equal(bands(p.card()), 2);
});

test("the home's key names no room again, keeping the home and every room's line", () => {
  const html = homePanel().card();
  const legend = html.slice(html.indexOf('class="series-legend"'));
  assert.doesNotMatch(legend, /data-series-toggle/);
  assert.match(legend, /probability"><\/span>Home/);
  assert.match(legend, /data-series-group="probability"/);
  assert.match(html, /class="timeline strip-toggles" style="--strips: 2"/);
  assert.doesNotMatch(html, /<img/);
  assert.match(html, /&lt;img/);
});

test("the rooms' names have a column of their own, leaving the plot's data clear", () => {
  globalThis.localStorage = { setItem() {} };
  const p = homePanel();
  press(p, "binary_sensor.room_0");
  const html = p.card();
  const names = html.indexOf('class="strip-names"');
  const plot = html.indexOf('class="plot"');
  const axis = html.indexOf('class="time-axis"');
  assert.ok(names > 0 && names < html.indexOf('class="y-axis"') && names < plot);
  assert.equal((html.match(/class="strip-slot"/g) || []).length, 2, "a hidden room keeps its slot");
  assert.equal((html.slice(names, plot).match(/<button/g) || []).length, 2);
  assert.doesNotMatch(html.slice(plot, axis), /<button|room-name|strip-name|Study</);
  // Two empty cells before the time labels keep them under the plot.
  assert.match(html, /<div><\/div><div><\/div>\s*<div class="time-axis">/);
  assert.match(overviewCss, /\.timeline\.strip-toggles \{[^}]*grid-template-columns: auto auto minmax\(0, 1fr\)/);
  // A chart without toggles, as on the Area tab, keeps its names on the strips.
  p._seriesChoices = {};
  const plain = p._timelineCard(p._timelineSource(), {});
  assert.match(plain, /class="strip-name"[^>]*>Study</);
  assert.doesNotMatch(plain, /strip-names/);
});

test("a hidden room's probability line goes with it", () => {
  globalThis.localStorage = { setItem() {} };
  const p = homePanel();
  const lines = (html) => (html.match(/class="series-line"/g) || []).length;
  p.card(); // the model the toggles read
  p._toggleSeriesGroup("probability");
  assert.equal(lines(p.card()), 2);
  press(p, "binary_sensor.room_0");
  assert.equal(lines(p.card()), 1);
  assert.match(p.card(), /data-series-group="probability"\s+aria-pressed="true"/);
  press(p, "binary_sensor.room_0");
  assert.equal(lines(p.card()), 2);
});

const issue = (extra = {}) => ({
  issue_type: "stuck_active",
  entity_id: "binary_sensor.study_motion",
  name: "Study motion",
  input_type: "motion",
  details: "On for a day",
  duration_hours: 26,
  ...extra,
});

const health = (areas) =>
  panel({ _insights: { health: { data: { enabled: true, areas }, error: null } } })._renderHealth();

test("problems sit above the learning table, each with its text, link and action", () => {
  const html = health([
    { area_name: "Hall", area_id: "hall", issues: [] },
    { area_name: "Study", area_id: "study", issues: [issue(), issue({ issue_type: "prior_above_threshold", entity_id: null, suggested_threshold: 0.7, details: "sum" })] },
  ]);
  assert.ok(html.indexOf("health-problems") < html.indexOf(">Learning<"));
  assert.equal((html.match(/class="health-room"/g) || []).length, 1, "only rooms with issues");
  assert.match(html, /<h2 class="health-name" data-area="Study" role="button" tabindex="0">Study<\/h2>/);
  assert.match(html, /<li class="driver" data-entity="binary_sensor\.study_motion">/);
  assert.match(html, /Motion · Stuck on · for 26 h/);
  assert.match(html, /title="On for a day">On for a day</);
  assert.match(html, /A threshold of 70% fixes that/);
  assert.match(html, /data-set-threshold="study" data-value="70"/);
});

test("with no problems, nothing but a line stands above the table", () => {
  const html = health([{ area_name: "Hall", area_id: "hall", issues: [], last_check: new Date().toISOString() }]);
  assert.match(html, /No problems found\./);
  assert.doesNotMatch(html, /health-problems|health-room/);
});

test("a problem's room and texts are escaped", () => {
  const html = health([{ area_name: HOSTILE, area_id: "x", issues: [issue({ name: HOSTILE, details: HOSTILE })] }]);
  assert.doesNotMatch(html, /<img/);
  assert.doesNotMatch(panel()._areaTile(area({ area_name: HOSTILE, occupied: true, activity: { id: HOSTILE } })), /<img/);
});

test("a redraw finds the focused control of either tab again", () => {
  const controls = {
    "data-series-toggle": "binary_sensor.room_0",
    "data-tab": "accuracy",
    "data-check-area": "Study",
    "data-area": "Study",
    "data-set-threshold": "study",
  };
  for (const [attr, value] of Object.entries(controls)) {
    const el = { hasAttribute: (a) => a === attr, getAttribute: () => value };
    const p = panel({ shadowRoot: { activeElement: el }, _content: { contains: () => true } });
    assert.equal(p._focusedControl(), `[${attr}="${value}"]`);
  }
});

test("an issue with a sensor opens its more-info by click, Enter or Space", () => {
  const html = health([{ area_name: "Study", area_id: "study", issues: [issue(), issue({ issue_type: "prior_above_threshold", entity_id: null, suggested_threshold: 0.7 })] }]);
  const controls = html.match(/<div class="driver-text" role="button" tabindex="0"[^>]*>/g);
  assert.equal(controls.length, 1, "a learning issue has nothing to open");
  assert.match(controls[0], /data-more="binary_sensor\.study_motion\|stuck_active"/);
  assert.match(controls[0], /aria-label="More info: Study motion, Motion · Stuck on · for 26 h\. On for a day"/);
  const opened = [];
  const p = panel({ _moreInfo: (id) => opened.push(id) });
  const row = { dataset: { entity: "binary_sensor.study_motion" } };
  const on = (type, part) => {
    let prevented = false;
    p._onClick({ type, preventDefault: () => (prevented = true), target: { closest: (s) => (s === "li[data-entity]" ? row : s === part ? {} : null) } });
    return prevented;
  };
  assert.ok(on("keydown", "[data-more]"), "Space mustn't scroll the page");
  on("click", null);
  on("keydown", null);
  assert.deepEqual(opened, ["binary_sensor.study_motion", "binary_sensor.study_motion"]);
  const el = { hasAttribute: (a) => a === "data-more", getAttribute: () => "x|y" };
  const focused = panel({ shadowRoot: { activeElement: el }, _content: { contains: () => true } });
  assert.equal(focused._focusedControl(), '[data-more="x|y"]');
});

/** The declarations of the first rule written as `selector`. */
const rule = (css, selector) => css.slice(css.indexOf(`${selector} {`)).match(/\{([^}]*)\}/)[1];

test("an occupied tile is tinted and ringed", () => {
  assert.match(panel()._areaTile(area({ occupied: true })), /<ha-card class="area-tile occupied"/);
  assert.doesNotMatch(panel()._areaTile(area()), /area-tile occupied/);
  const tint = rule(overviewCss, "\nha-card.area-tile.occupied");
  assert.match(tint, /border-color: var\(--state-binary_sensor-occupancy-on-color/);
  assert.match(tint, /background: color-mix\(in srgb, var\(--state-binary_sensor-occupancy-on-color/);
  // After the hover rule, so a pointer over the tile leaves the ring.
  assert.ok(overviewCss.indexOf("ha-card.area-tile:hover") < overviewCss.indexOf("ha-card.area-tile.occupied"));
});

test("every tile row is one height, whatever its rooms are doing", () => {
  assert.match(rule(overviewCss, "\n.tiles"), /grid-auto-rows: 1fr/);
  assert.match(rule(overviewCss, "\n.tile-about"), /[^-]height: calc\(var\(--ha-font-size-m[^;]*var\(--ha-font-size-s[^;]*;\s*overflow: hidden/);
});

test("a home of many rooms keeps a short timeline on a phone and by touch", () => {
  const phone = overviewCss.slice(overviewCss.indexOf("@container (max-width: 500px) {"));
  assert.ok(phone.startsWith("@container"), "the 500px query");
  assert.match(phone, /--row: 26px/);
  assert.match(phone, /\.strip-toggle \{ max-width: min\(8\.5em, 28cqw\);/);
  assert.match(overviewCss, /@media \(pointer: coarse\) \{[^@]*--row: 30px/);
  // Later, so it wins on a phone's touch screen.
  assert.ok(overviewCss.indexOf("--row: 26px") > overviewCss.indexOf("--row: 30px"));
  assert.match(rule(overviewCss, "\n.strip-toggles .plot, :host([narrow]) .strip-toggles .plot"), /height: max\(var\(--floor\), calc\(var\(--strips\) \* max\(var\(--row\), var\(--ha-font-size-s, 12px\) \* 1\.3 \+ 5px\)\)\)/);
  assert.doesNotMatch(phone, /height: calc/, "the graph has no height of its own on top");
});

test("a long room name is cut rather than widening the page", () => {
  assert.match(rule(overviewCss, "\n.strip-toggles .strip-names"), /grid-template-columns: minmax\(0, 1fr\);\s*min-width: 0/);
  assert.match(rule(overviewCss, "\n.name-head, .name-tail"), /text-overflow: ellipsis/);
  assert.match(rule(overviewCss, "\n.name-head"), /flex: 0 1000 auto/);
});

test("a name is cut in the words it shares with another room, else at its end", () => {
  const p = homePanel();
  const html = p.card();
  assert.match(html, /<span class="room-text" dir="auto"><span class="name-tail">Study<\/span><\/span>/, "one word: no parts");
  assert.match(homePanel("Master Bedroom").card(), /dir="auto"><span class="name-tail">Master Bedroom<\/span>/);
  const alike = homePanel("Master Bedroom", "master Bathroom").card();
  assert.match(alike, /<span class="name-head">Master<\/span>&nbsp;<span class="name-tail">Bedroom<\/span>/);
  assert.match(alike, /<span class="name-head">master<\/span>&nbsp;<span class="name-tail">Bathroom<\/span>/);
  const middle = homePanel("Kids Front Bedroom", "Kids Back Bedroom").card();
  assert.match(middle, /name-head">Kids<\/span>&nbsp;<span class="name-tail">Front Bedroom</);
  assert.match(homePanel("Bedroom", "Bedroom 2").card(), /dir="auto"><span class="name-tail">Bedroom<[^]*name-head">Bedroom<\/span>&nbsp;<span class="name-tail">2</);
  assert.doesNotMatch(homePanel("<b>x</b> One", "<b>x</b> Two").card(), /<b>/);
});

test("the tooltip stands beside the cursor, and never off the chart", () => {
  assert.equal(tooltipStart(10, 1000, 50, 160), 112);
  assert.equal(tooltipStart(80, 1000, 50, 160), 628);
  assert.equal(tooltipStart(54, 340, 10, 160), 340 * 0.54 - 172, "only the side before has room");
  assert.equal(tooltipStart(56, 400, 0, 160), 400 * 0.56 - 172);
  assert.equal(tooltipStart(56, 280, 0, 100), 280 * 0.56 - 112);
  assert.equal(tooltipStart(56, 500, 0, 200), 500 * 0.56 - 212);
  assert.equal(tooltipStart(20, 200, 30, 190), 10, "room on neither side: ends with the plot");
  assert.equal(tooltipStart(56, 200, 30, 230), -30, "or starts with the chart");
});

test("a name's button and its strip share a series number, so pointing picks it out", () => {
  const html = homePanel().card();
  for (const i of [0, 1]) {
    const index = strip(html, `binary_sensor.room_${i}`).match(/data-series-index="(\d+)"/)[1];
    assert.equal(index, String(i));
    assert.match(html, new RegExp(`class="strip" data-series="${index}"`));
  }
});

test("with no room shown the probability key is off and stores nothing", () => {
  globalThis.localStorage = { store: {}, setItem(k, v) { this.store[k] = v; } };
  const p = homePanel();
  const group = () => p.card().match(/<button[^>]*data-series-group="probability"[^>]*>/)[0];
  assert.doesNotMatch(group(), /disabled/);
  press(p, "binary_sensor.room_0");
  assert.doesNotMatch(group(), /disabled/);
  press(p, "binary_sensor.room_1");
  assert.match(group(), /disabled\s+aria-pressed="false"/);
  const stored = localStorage.store["area-occupancy-timeline-series"];
  p._toggleSeriesGroup("probability");
  assert.equal(localStorage.store["area-occupancy-timeline-series"], stored);
  assert.doesNotMatch(stored, /"sensor\.room_[01]"/);
});

test("a one-room home's probability key is off while its room is hidden", () => {
  globalThis.localStorage = { store: {}, setItem(k, v) { this.store[k] = v; } };
  const p = homePanel();
  p._home.data.areas = p._home.data.areas.slice(0, 1);
  p._timeline.key = p._timelineKey(p._timelineSource());
  const key = () => p.card().match(/<button[^>]*data-series-toggle="sensor\.room_0"[^>]*>/)[0];
  assert.doesNotMatch(key(), /disabled/);
  press(p, "binary_sensor.room_0");
  assert.match(key(), /disabled/);
  press(p, "sensor.room_0");
  assert.doesNotMatch(localStorage.store["area-occupancy-timeline-series"], /"sensor\.room_0"/);
});

test("measuring a tile drops the chip's word for a cut name, and an activity for held words", () => {
  const tile = ({ nameWidth, wordBottom }) => {
    const classes = new Set(["icon-only", "held-tight"]);
    const word = { getBoundingClientRect: () => ({ bottom: wordBottom }) };
    const why = { getBoundingClientRect: () => ({ bottom: 20 }), querySelectorAll: () => [word] };
    return {
      classes,
      classList: { add: (c) => classes.add(c), remove: (...c) => c.forEach((x) => classes.delete(x)) },
      querySelector: (s) => (s === ".tile-name" ? { scrollWidth: nameWidth, clientWidth: 100 } : why),
    };
  };
  const tiles = [tile({ nameWidth: 100, wordBottom: 20 }), tile({ nameWidth: 140, wordBottom: 40 })];
  fitTiles({ querySelectorAll: () => tiles });
  assert.deepEqual([...tiles[0].classes], [], "one that fits again gets both back");
  assert.deepEqual([...tiles[1].classes], ["icon-only", "held-tight"]);
  assert.match(overviewCss, /\.area-tile\.icon-only \.chip-text \{ display: none; \}/);
  assert.match(overviewCss, /\.area-tile\.held-tight \.tile-doing \{ display: none; \}/);
});

test("the panel adopts the Overview's and Health's styles, ahead of the fallback", () => {
  const root = { querySelector: () => null, addEventListener() {}, set innerHTML(v) {} };
  Panel.prototype.attachShadow = function () {
    Object.defineProperty(this, "shadowRoot", { value: root, configurable: true });
    return root;
  };
  try {
    new Panel();
  } catch {
    // The rest of the constructor needs a real page; the sheets are set first.
  }
  delete Panel.prototype.attachShadow;
  const sheets = root.adoptedStyleSheets;
  for (const sheet of [overviewStyle, healthStyle]) {
    assert.ok(sheets.indexOf(sheet) >= 0 && sheets.indexOf(sheet) < sheets.length - 1);
  }
});

test("a saved threshold is read again even while an older read is in flight (#1117)", async () => {
  const replies = [];
  let calls = 0;
  const p = panel({
    _tab: "health",
    _thresholdBusy: null,
    _renderContent() {},
    _focusLeft: () => true,
    _insights: { accuracy: { data: null, tried: 0 }, health: { data: null, tried: 0 } },
    _hass: {
      callService: async () => {},
      callWS: ({ type }) => (type.endsWith("health") ? (calls++, new Promise((r) => replies.push(r))) : Promise.resolve({ areas: [] })),
    },
  });
  const first = p._fetchInsight("health", true);
  await p._setThreshold("study", 62);
  assert.equal(calls, 1, "the older read is still out");
  replies[0]("old");
  await new Promise((r) => setTimeout(r));
  assert.equal(calls, 2);
  replies[1]("new");
  await first;
  assert.equal(p._insights.health.data, "new");
});

test("distance sensors being off is a row of its own, with the guide for an administrator", () => {
  const show = (extra = {}, data = {}) =>
    panel({ _bermuda: true, _insights: { health: { data: { enabled: true, areas: [], distances: { devices: HOSTILE, count: "8" }, ...data }, error: null } }, ...extra })._renderHealth();
  const html = show();
  assert.match(html, /Distance sensors are off/);
  assert.match(html, /data-bermuda="distances"/);
  assert.doesNotMatch(html, /<img src=x|No problems found|Not checked yet/);
  // Not a room, so its name opens none.
  assert.doesNotMatch(html, /data-area="Bermuda"/);
  assert.doesNotMatch(show({ _hass: { user: { is_admin: false }, states: {} } }), /data-bermuda/);
  assert.doesNotMatch(show({}, { distances: null }), /Distance sensors are off/);
  assert.doesNotMatch(show({}, { enabled: false }), /Distance sensors are off/);
});
