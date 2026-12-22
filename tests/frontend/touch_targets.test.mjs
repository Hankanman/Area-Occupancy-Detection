// A wall tablet (#1023): every timeline control has a finger's reach, every
// tag pill can be picked, and hover looks only where a pointer can hover. The
// reaches themselves were measured in a browser; here, that their rules stay.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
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

const dir = "../../custom_components/area_occupancy/frontend/panel/";
await import(`${dir}area-occupancy-panel.js`);
const { nearestPill, tagRowHtml } = await import(`${dir}tags.js`);
const Panel = defined.get("area-occupancy-panel");

const folder = new URL(dir, import.meta.url);
const source = (file) => readFileSync(new URL(file, folder), "utf8").replace(/\/\*.*?\*\//gs, "");

/** `css` split into what is inside blocks opening with `query`, and the rest. */
function split(css, query) {
  const inside = [];
  let rest = "";
  let from = 0;
  for (let at = css.indexOf(query); at !== -1; at = css.indexOf(query, from)) {
    let end = css.indexOf("{", at) + 1;
    for (let depth = 1; depth; end += 1) depth += css[end] === "{" ? 1 : css[end] === "}" ? -1 : 0;
    rest += css.slice(from, at);
    inside.push(css.slice(at, end));
    from = end;
  }
  return { inside: inside.join("\n"), rest: rest + css.slice(from) };
}

test("hover looks only where a pointer can hover", () => {
  for (const file of readdirSync(folder).filter((f) => f.endsWith(".js"))) {
    const { rest } = split(source(file), "@media (hover: hover)");
    assert.deepEqual(rest.match(/^.*:hover\b.*$/gm), null, file);
  }
});

test("a finger reaches each timeline control, and a mouse sees no change", () => {
  const coarse = (file) => split(source(file), "@media (pointer: coarse)");
  const { inside, rest } = coarse("timeline.js");
  const controls = [".range-picker button", ".window-nav button", ".series-toggle", ".timeline-controls ha-button"];
  for (const control of controls) {
    assert.ok(!rest.includes(`${control}::after`), control);
  }
  // Each reach hangs on its own control, and exists at all.
  assert.ok(inside.includes(`${controls.join(", ")} { position: relative; }`));
  const after = inside.slice(inside.indexOf(`${controls.map((c) => `${c}::after`).join(", ")} {`));
  assert.match(after.slice(0, after.indexOf("}")), /content: ""; position: absolute; inset: min\(0px, calc\(\(100% - 44px\) \/ 2\)\)/);
  assert.match(inside, /\.range-picker \{ overflow: visible; \}/);
  assert.match(inside, /\.range-picker button \{ min-width: 44px; \}/);
  // The room the reaches need, and no more: no margin under the key.
  // An arrow's reach spills 4px each side: just the gap beside it.
  assert.match(rest, /\.window-nav \{[^}]*gap: var\(--ha-space-1, 4px\);/);
  assert.match(rest, /\.nav-button \{[^}]*width: 36px; height: 36px;/);
  assert.match(inside, /\.header-end \{ min-height: 44px; \}/);
  assert.match(inside, /\.series-legend \{ row-gap: var\(--ha-space-5, 20px\); margin-block: var\(--ha-space-5, 20px\) 0; \}/);
  assert.match(inside, /\.series-legend ~ \.prompts \{ margin-block-start: var\(--ha-space-3, 12px\); \}/);
  // Controls that wrap are 8px apart, on touch as with a mouse.
  assert.match(rest, /\.timeline-controls \{[^}]*gap: var\(--ha-space-2, 8px\);/);
  assert.doesNotMatch(inside, /\.timeline-controls \{[^}]*gap/);
  // The home's keys are 44px already: its rows stay close.
  assert.match(coarse("overview.js").inside, /\.home-timeline \.series-legend \{ row-gap: var\(--ha-space-1, 4px\); margin-block: var\(--ha-space-3, 12px\) 0; \}/);
  // The help's 32px and 6px each side.
  const help = coarse("styles.js").inside;
  assert.match(help, /details\.help > summary \{ position: relative; \}/);
  assert.match(help, /details\.help > summary::after \{ content: ""; position: absolute; inset: -6px; \}/);
  // The pills' depths stay inside the row, under what opens over it.
  assert.match(source("tags.js"), /\.tag-row \{[^}]*isolation: isolate;/);
});

const at = (minutes) => new Date(Date.UTC(2026, 11, 16, 0, minutes)).toISOString();
const tag = (id, from, to) => ({ id, start: at(from), end: at(to), occupied: true, activities: [] });

test("the shorter a pill, the nearer the front", () => {
  const html = tagRowHtml(
    [tag("long", 0, 600), tag("short", 600, 601), tag("middle", 700, 760)],
    Date.parse(at(0)),
    Date.parse(at(1440)),
    Date.parse(at(1440)),
    [{ start: at(800), end: at(1400), occupied: false }]
  );
  const depth = (mark) => Number(new RegExp(`${mark}[^>]*--z: (\\d+)`).exec(html)[1]);
  const [suggested, long, middle, short] = ['data-suggestion="0"', 'data-tag-id="long"', 'data-tag-id="middle"', 'data-tag-id="short"'].map(depth);
  assert.ok(Math.max(suggested, long) < middle && middle < short, String([suggested, long, middle, short]));
  assert.ok(Math.min(suggested, long) >= 1 && short < 1002);
  const css = source("tags.js");
  assert.match(css, /\.tag-pill \{[^}]*z-index: var\(--z\)/);
  // Hovering must not lift a long pill over a short one.
  assert.doesNotMatch(css, /:hover[^{]*\{[^}]*z-index/);
});

const box = (left, width) => ({ left, right: left + width });

test("a finger picks the nearest pill, short ones keeping a share", () => {
  // A long pill, a sliver where it ends, a second sliver 8px on.
  const boxes = [box(0, 300), box(300, 6), box(308, 6), box(600, 100)];
  const pick = (x) => nearestPill(boxes, x);
  assert.equal(pick(5), 0);
  assert.equal(pick(150), 0);
  assert.equal(pick(286), 0);
  assert.equal(pick(295), 1); // on the long pill, but the sliver is meant
  assert.equal(pick(306), 1);
  assert.equal(pick(308), 2); // the two split what is between them
  assert.equal(pick(336), 2); // within reach beyond the last
  assert.equal(pick(337), -1);
  assert.equal(pick(590), 3);
  assert.equal(pick(450), -1);
  assert.equal(nearestPill([], 10), -1);
});

/**
 * A panel with its real handlers, and a tag row (y 100 to 124) holding a long
 * pill and a sliver after it.
 */
function panel() {
  const listeners = {};
  const element = () => ({ style: {}, classList: { add() {}, remove() {}, toggle() {} }, addEventListener() {}, setAttribute() {}, querySelector: () => null, querySelectorAll: () => [] });
  const row = { ...element(), getBoundingClientRect: () => ({ left: 0, right: 1000, top: 100, bottom: 124 }) };
  const content = { ...element(), addEventListener: (type, handler) => (listeners[type] ??= []).push(handler), querySelector: (s) => (s === ".tag-row" ? row : element()) };
  globalThis.document = { createElement: element };
  const made = Object.assign(Object.create(Panel.prototype), {
    _tab: "area",
    _plan: {},
    shadowRoot: { querySelector: (s) => (s === ".content" ? content : element()), append() {} },
    _renderContent() {},
  });
  made._renderFrame();
  delete globalThis.document;
  const opened = [];
  const focused = [];
  Object.assign(made, {
    _content: content,
    _tags: {
      list: [tag("long", 0, 600), tag("short", 600, 601)],
      suggestions: [{ start: at(700), end: at(701), occupied: false }],
      suggestionsArea: "study",
    },
    _timelineSource: () => ({ name: "Study", detail: { area_id: "study" } }),
    _openTagEditor: (draft) => opened.push(draft.suggestion ? "suggested" : draft.tag_id),
    _focusSeries: (index) => focused.push(index),
  });
  const pills = [["tagId", "long", box(0, 300)], ["tagId", "short", box(300, 6)], ["suggestion", "0", box(600, 6)]].map(([kind, id, rect]) => {
    const pill = { dataset: { [kind]: id }, getBoundingClientRect: () => rect };
    const own = kind === "tagId" ? "[data-tag-id]" : "[data-suggestion]";
    pill.closest = (s) => (s === own ? pill : s === ".timeline-card" ? row : null);
    return pill;
  });
  row.querySelectorAll = () => pills;
  /** A target that is no pill, within each of `inside`. */
  const other = (...inside) => ({ closest: (s) => (inside.includes(s) ? row : null) });
  const card = () => other(".timeline-card");
  /** A key of the legend or a strip's name, as its events see it. */
  const key = (index, { visible = false } = {}) => {
    const button = { dataset: { seriesIndex: index }, matches: (s) => (s === ":focus-visible" ? visible : false) };
    button.closest = (s) => (s === "button[data-series-toggle][aria-pressed='true']" ? button : null);
    return button;
  };
  const fire = (type, event) => {
    for (const handler of listeners[type]) handler({ type, ...event });
  };
  /** Press at `x`, `y` with `pointerType`, then click what the browser says. */
  const click = (target, x, y, pointerType, detail = 1) => {
    if (pointerType) {
      fire("pointerdown", { target: card(), pointerType, button: 0, clientX: x, clientY: y });
    }
    made._onClick({ type: "click", target, detail });
  };
  return { click, opened, long: pills[0], other, card, key, fire, focused };
}

test("a tap in the tag row's reach opens the pill nearest where the finger landed", () => {
  const { click, opened, long, card } = panel();
  click(long, 296, 112, "touch"); // the browser says the long pill; the finger, the sliver
  click(card(), 320, 90, "touch"); // 10px above the row
  click(card(), 100, 134, "touch"); // and below, on a key or whatever the browser moved it to
  click(card(), 610, 112, "touch"); // a suggestion
  assert.deepEqual(opened, ["short", "short", "long", "suggested"]);
  click(card(), 296, 89, "touch");
  click(card(), 296, 135, "touch");
  assert.equal(opened.length, 4);
});

test("a tap on the help over the row, or outside the card, is left alone", () => {
  const { click, opened, other } = panel();
  click(other(".timeline-card", ".help, .help-text"), 296, 112, "touch");
  click(other(), 296, 112, "touch"); // a tab the row has scrolled under
  assert.deepEqual(opened, []);
});

test("a mouse and the keyboard open the pill they are on", () => {
  const { click, opened, long, card } = panel();
  click(long, 296, 112, "mouse");
  click(card(), 320, 112, "mouse");
  click(long, 296, 112, "touch");
  click(long, 0, 0, null, 0); // Enter on a focused pill, after a tap elsewhere
  assert.deepEqual(opened, ["long", "short", "long"]);
});

test("a finger on a key leaves the graph undimmed; hover and keyboard focus dim", () => {
  const { key, fire, focused } = panel();
  fire("pointerover", { target: key("2"), pointerType: "touch" });
  fire("focusin", { target: key("2") }); // the focus a tap leaves
  assert.deepEqual(focused, []);
  fire("pointerover", { target: key("2"), pointerType: "mouse" });
  fire("focusin", { target: key("3", { visible: true }) });
  assert.deepEqual(focused, ["2", "3"]);
});
