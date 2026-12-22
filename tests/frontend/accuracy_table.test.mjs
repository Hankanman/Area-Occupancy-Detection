// The Accuracy tab's table (#1023): one row per room, and a row unfolds to the
// rest, so nothing the old cards said is lost.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync(css) {
    this.css = css;
  }
};
globalThis.HTMLElement = class {
  attachShadow() {
    return (this.shadowRoot = {});
  }
};
globalThis.CSS ??= { escape: (value) => String(value) };
const defined = new Map();
globalThis.customElements = {
  get: (name) => defined.get(name),
  define: (name, type) => defined.set(name, type),
  whenDefined: () => new Promise(() => {}),
};
globalThis.window = globalThis;
window.customCards = [];

await import("../../custom_components/area_occupancy/frontend/panel/area-occupancy-panel.js");
const Panel = defined.get("area-occupancy-panel");
const { accuracyStyle } = await import("../../custom_components/area_occupancy/frontend/panel/accuracy.js");

const day = (date, on = 0, off = 0, scored = 80000) => ({
  date,
  false_on_seconds: on,
  false_off_seconds: off,
  scored_seconds: scored,
  right_all_day: on === 0 && off === 0,
});

const room = (extra = {}) => ({
  area_name: "Study",
  area_id: "study",
  threshold: 0.5,
  last_month: {
    days: 3,
    agreement: 0.87,
    false_on_rate: 0.03,
    false_off_rate: 0.21,
    suggested_threshold: 0.71,
    suggestion_improves: true,
    false_on_seconds: 7500,
    false_off_seconds: 2400,
  },
  days: [day("2026-12-18"), day("2026-12-19", 7500, 2400), day("2026-12-20", 0, 20)],
  checked_by_you: null,
  ...extra,
});

const empty = (name = "Garage") => ({
  area_name: name,
  area_id: name.toLowerCase(),
  threshold: 0.5,
  last_month: { days: 0 },
  days: [],
  checked_by_you: null,
});

const tagged = {
  tags: 3,
  checked_seconds: 5400,
  agreement: 0.9,
  false_on_seconds: 600,
  false_off_seconds: 30,
  moments: 2,
  moments_agreed: 1,
  accepted: { tags: 0, checked_seconds: 0 },
};

const panel = (areas, { admin = true, callService } = {}) => {
  const p = Object.assign(Object.create(Panel.prototype), {
    _hass: { user: { is_admin: admin }, states: {}, callService },
    _open: new Set(),
    _thresholdBusy: null,
    _thresholdError: null,
    _insights: { accuracy: { data: { today: "2026-12-20", areas }, error: null, at: 0 } },
    rendered: "",
  });
  p._renderContent = () => (p.rendered = p._renderAccuracy());
  p._fetchInsight = () => {};
  return p;
};

/** Each room's row and the fold under it, as HTML. */
const rows = (html) => [...html.matchAll(/<tr role="row" class="acc-row">([\s\S]*?)<\/tr>/g)].map((m) => m[1]);
const folds = (html) => [...html.matchAll(/<tr role="row" class="acc-detail"[^>]*>([\s\S]*?)<\/tr>/g)].map((m) => m[1]);
const text = (html) => html.replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
const cells = (row) => row.match(/<(td|th) role=/g).length;

const click = (p, attribute, data, type = "click") => {
  const button = {
    dataset: data,
    attrs: { "aria-expanded": "false" },
    getAttribute(name) {
      return this.attrs[name];
    },
    setAttribute(name, value) {
      this.attrs[name] = value;
    },
    detail: { hidden: true },
    closest(selector) {
      return selector === "tr" ? { nextElementSibling: this.detail } : null;
    },
  };
  p._onClick({ type, preventDefault() {}, target: { closest: (s) => (s === attribute ? button : null) } });
  return button;
};

test("one heading row, one key and one explanation for the whole tab", () => {
  const html = panel([room(), empty()])._renderAccuracy();
  for (const once of ["<thead", 'class="acc-key"', "Scored against motion and sleep sensors", "<table role=\"table\""]) {
    assert.equal(html.split(once).length - 1, 1, once);
  }
  assert.equal(html.match(/role="columnheader"/g).length, 7);
  assert.match(html, /<h1 class="visually-hidden">Accuracy<\/h1>/);
});

test("a row with everything shows its figures, chart and suggestion", () => {
  const html = panel([room()])._renderAccuracy();
  const [row] = rows(html);
  assert.match(row, /<h2><button type="button" data-area="Study"/);
  assert.match(text(row), /87%.*3%.*21%.*now 50%.*Use 71%/);
  assert.match(row, /data-set-threshold="study" data-value="71"/);
  assert.equal(row.match(/class="bar[ "]/g).length, 30);
  assert.match(row, /aria-label="Last 30 days: occupied while empty 2 h 5 min · clear while someone was there 40 min"/);
});

test("the fold keeps the exact minutes, the sentence and every day", () => {
  const [fold] = folds(panel([room()])._renderAccuracy());
  assert.match(text(fold), /on 3 scored days this month\. In all: occupied while empty 2 h 5 min · clear while someone was there 40 min/);
  assert.match(text(fold), /A threshold of 71% would have fitted this month better than its 50%/);
  const list = fold.match(/<ol class="acc-days"[\s\S]*<\/ol>/)[0];
  const items = list.match(/<li>[\s\S]*?<\/li>/g).map(text);
  assert.equal(items.length, 30);
  assert.match(items[0], /under 1 min/); // newest first: 20 Dec
  assert.match(items[1], /occupied while empty 2 h 5 min ▼clear while someone was there 40 min/);
  assert.doesNotMatch(items[0], /▲|occupied while empty/); // only what went wrong
  assert.match(items[0], /▼clear while someone was there under 1 min$/);
  assert.match(items[2], /right all day/);
  assert.match(items[29], /no data/);
});

test("which kind of wrong is above or below the line, not only a colour", () => {
  const [row] = rows(panel([room()])._renderAccuracy());
  assert.match(row, /<span class="up"><i class="false-on"[^>]*><\/i><\/span><span class="down"><i class="false-off"/);
});

test("every room's bars share one scale", () => {
  const quiet = room({ area_name: "Hall", area_id: "hall", days: [day("2026-12-20", 1800, 0)] });
  const loud = room({ days: [day("2026-12-20", 3 * 3600, 0)] });
  const [first, second] = rows(panel([loud, quiet])._renderAccuracy());
  assert.match(first, /false-on" style="height: max\(1px, 100\.00%\)/);
  assert.match(second, /false-on" style="height: max\(1px, 16\.67%\)/);
  assert.match(panel([loud, quiet])._renderAccuracy(), /Same scale: 3 h each way/);
});

test("a room with no data yet keeps all its columns", () => {
  const html = panel([room(), empty()])._renderAccuracy();
  const [full, none] = rows(html);
  assert.equal(cells(none), cells(full));
  assert.match(text(none), /No data yet/);
  assert.doesNotMatch(none, /data-set-threshold|acc-bars/);
  assert.match(text(folds(html)[1]), /No accuracy yet: it appears once AOD has run for a while/);
});

test("an unrated share says why in the fold", () => {
  const area = room();
  area.last_month.false_off_rate = null;
  const html = panel([area])._renderAccuracy();
  assert.match(rows(html)[0], /title="Needs an hour of occupied time before it is rated">–<span class="visually-hidden"> not rated yet/);
  assert.match(text(folds(html)[0]), /not rated, it needs an hour of occupied time first/);
});

test("the household's tags show in the row and in full in the fold", () => {
  const html = panel([room({ checked_by_you: tagged })])._renderAccuracy();
  assert.match(text(rows(html)[0]), /90% by you/);
  const fold = text(folds(html)[0]);
  assert.match(fold, /Checked by you 90% Right, checked by you: 3 tags, 1\.5 h · 1 of 2 moments right/);
  assert.match(fold, /10 min Occupied when you said clear under 1 min Clear when you said occupied/);
});

test("accepted suggestions alone are counted apart", () => {
  const checked_by_you = { tags: 0, accepted: { tags: 2, checked_seconds: 1200 } };
  const html = panel([room({ checked_by_you })])._renderAccuracy();
  assert.match(text(rows(html)[0]), /2 accepted/);
  assert.match(text(folds(html)[0]), /None of your own tags in the last month\. ?Also 2 accepted suggestions, 20 min, not counted above/);
  assert.doesNotMatch(rows(html)[0], /by you/);
});

test("a failed check leaves the rest of the row alone", () => {
  const html = panel([room({ checked_by_you: null })])._renderAccuracy();
  assert.doesNotMatch(html, /Checked by you|by you|accepted/);
  assert.match(text(rows(html)[0]), /87%/);
});

test("no button for a suggestion that changes nothing, or for a non-admin", () => {
  const same = room();
  same.last_month.suggestion_improves = false;
  assert.doesNotMatch(panel([same])._renderAccuracy(), /data-set-threshold|fits better|fitted this month/);
  const [row] = rows(panel([room()], { admin: false })._renderAccuracy());
  assert.doesNotMatch(row, /data-set-threshold/);
  assert.match(row, /<span class="secondary" aria-hidden="true">71% is better<\/span><span class="visually-hidden">A threshold of 71% would have fitted this month better than its 50%\.<\/span>/);
});

test("applying a suggestion calls the same writer, and the offer goes once applied", async () => {
  const calls = [];
  const area = room();
  const p = panel([area], { callService: async (...args) => calls.push(args) });
  click(p, "[data-set-threshold]", { setThreshold: "study", value: "71" });
  await new Promise((done) => setImmediate(done));
  assert.deepEqual(calls, [["area_occupancy", "set_area_option", { area_id: "study", threshold: 71 }]]);
  area.threshold = 0.71;
  assert.doesNotMatch(p._renderAccuracy(), /data-set-threshold|ha-alert/);
});

test("a refused threshold says why and keeps the offer", async () => {
  const p = panel([room()], {
    callService: async () => {
      throw new Error("Threshold <out> of range");
    },
  });
  click(p, "[data-set-threshold]", { setThreshold: "study", value: "71" });
  await new Promise((done) => setImmediate(done));
  assert.match(p.rendered, /Couldn't change the threshold">Threshold &lt;out&gt; of range/);
  assert.match(p.rendered, /data-set-threshold="study"/);
});

test("an unfolded row stays unfolded over a refresh, and folds again", () => {
  const p = panel([room(), empty()]);
  assert.equal(folds(p._renderAccuracy()).length, 2);
  assert.equal(p._renderAccuracy().match(/class="acc-detail" id="acc-detail-\d" hidden/g).length, 2);
  const button = click(p, "[data-acc-toggle]", { accToggle: "acc-study" });
  assert.equal(button.attrs["aria-expanded"], "true");
  assert.equal(button.detail.hidden, false);
  const html = p._renderAccuracy();
  assert.match(html, /aria-expanded="true" aria-controls="acc-detail-0"/);
  assert.match(html, /id="acc-detail-0">/);
  assert.match(html, /id="acc-detail-1" hidden/);
  button.attrs["aria-expanded"] = "true";
  p._onClick({ type: "click", target: { closest: (s) => (s === "[data-acc-toggle]" ? button : null) } });
  assert.equal(button.detail.hidden, true);
  assert.equal(p._open.size, 0);
});

test("a key press on the fold button is left to the click it makes", () => {
  const p = panel([room()]);
  const button = click(p, "[data-acc-toggle]", { accToggle: "acc-study" }, "keydown");
  assert.equal(button.detail.hidden, true);
  assert.equal(p._open.size, 0);
});

test("names and ids are escaped everywhere", () => {
  const nasty = room({ area_name: '<img src=x onerror="a()">', area_id: '"><b>' });
  const html = panel([nasty, empty("<i>")])._renderAccuracy();
  assert.doesNotMatch(html, /<img|<b>|<i>/);
  assert.match(html, /data-area="&lt;img src=x onerror=&quot;a\(\)&quot;&gt;"/);
});

test("an older backend, which sends no suggestion_improves, keeps the offer", () => {
  const area = room();
  delete area.last_month.suggestion_improves;
  assert.match(panel([area])._renderAccuracy(), /data-set-threshold="study"/);
});

test("a chart marks days with no data and days with nothing wrong", () => {
  const [row] = rows(panel([room()])._renderAccuracy());
  assert.equal(row.match(/class="bar unscored"/g).length, 27);
  assert.equal(row.match(/class="bar right"/g).length, 1);
  assert.equal(row.match(/class="bar"/g).length, 2);
});

test("tags with no checked periods are counted, not scored", () => {
  const checked_by_you = { tags: 2, checked_seconds: 0, agreement: null, moments: 2, moments_agreed: 2 };
  const html = panel([room({ checked_by_you })])._renderAccuracy();
  const [row] = rows(html);
  assert.match(row, /<span class="acc-you">2 tags<\/span>/);
  assert.equal(row.match(/class="acc-you blank"/g).length, 2);
  assert.match(text(folds(html)[0]), /– Right, checked by you: 2 tags · 2 of 2 moments right/);
});

test("a failed refresh keeps the table under a warning", () => {
  const p = panel([room()]);
  Object.assign(p._insights.accuracy, { error: "no <answer>", at: Date.now() });
  const html = p._renderAccuracy();
  assert.match(html, /title="Showing results from [^"]+">\s*The latest refresh failed: no &lt;answer&gt;/);
  assert.match(html, /class="acc-row"/);
});

test("the panel adopts the table's styles", () => {
  // Only the constructor's sheets are wanted, not the frame it then draws.
  const frame = Panel.prototype._renderFrame;
  Panel.prototype._renderFrame = () => {};
  const p = new Panel();
  Panel.prototype._renderFrame = frame;
  assert.ok(p.shadowRoot.adoptedStyleSheets.includes(accuracyStyle));
  assert.match(accuracyStyle.css, /\.acc-table/);
});

/** A focused control, as the panel reads it. */
const control = (attribute, value) => ({
  hasAttribute: (name) => name === attribute,
  getAttribute: () => value,
  matches: () => false,
  closest: () => null,
});

test("a redraw finds the unfold button and Use N% again", () => {
  for (const [attribute, value] of [["data-acc-toggle", "acc-study"], ["data-set-threshold", "study"]]) {
    const p = panel([room()]);
    p.shadowRoot = { activeElement: control(attribute, value) };
    p._content = { contains: () => true };
    assert.equal(p._focusedControl(), `[${attribute}="${value}"]`);
  }
});

test("Use N% hands focus to the row's details button while busy and once gone", () => {
  const p = panel([room()]);
  const toggle = {};
  const content = (button) => ({
    querySelector: (s) =>
      s === '[data-acc-toggle="acc-study"]' ? toggle : s === '[data-set-threshold="study"]' ? button : null,
  });
  const selector = '[data-set-threshold="study"]';
  const ready = { disabled: false };
  assert.equal(p._focusTarget(content(ready), selector), ready);
  assert.equal(p._focusTarget(content({ disabled: true }), selector), toggle);
  assert.equal(p._focusTarget(content(null), selector), toggle);
});

/** The page's own focus: `where` maps the panel to what has it, inside HA's nested roots. */
function pageFocus(t, where) {
  const body = {};
  globalThis.document = {
    body,
    get activeElement() {
      const inner = where(body);
      return inner === body ? body : { shadowRoot: { activeElement: inner } };
    },
  };
  t.after(() => delete globalThis.document);
}

test("a refused threshold asks for focus back on its button", async (t) => {
  pageFocus(t, (body) => body);
  for (const [moved, expected] of [[false, '[data-set-threshold="study"]'], [true, undefined]]) {
    const p = panel([room()], {
      callService: async () => {
        p.shadowRoot.activeElement = { dataset: moved ? {} : { accToggle: "acc-study" } };
        throw new Error("no");
      },
    });
    p.shadowRoot = { activeElement: { dataset: { setThreshold: "study" } } };
    click(p, "[data-set-threshold]", { setThreshold: "study", value: "71" });
    await new Promise((done) => setImmediate(done));
    assert.equal(p._focusNext, expected);
  }
});

test("a refused threshold leaves focus that has gone elsewhere in Home Assistant", async (t) => {
  let focus;
  pageFocus(t, (body) => focus ?? body);
  const p = panel([room()], {
    callService: async () => {
      p.shadowRoot.activeElement = null;
      focus = { id: "sidebar" };
      throw new Error("no");
    },
  });
  p.shadowRoot = { activeElement: { dataset: { setThreshold: "study" } } };
  focus = p;
  assert.equal(p._focusLeft(), false, "in the panel");
  click(p, "[data-set-threshold]", { setThreshold: "study", value: "71" });
  await new Promise((done) => setImmediate(done));
  assert.equal(p._focusLeft(), true, "in the sidebar");
  assert.equal(p._focusNext, undefined);
});
