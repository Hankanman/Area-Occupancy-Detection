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
  for (const control of [".range-picker button", ".window-nav button", ".series-toggle", ".timeline-controls ha-button"]) {
    assert.ok(inside.includes(`${control}::after`), control);
    assert.ok(!rest.includes(`${control}::after`), control);
  }
  assert.match(inside, /inset: min\(0px, calc\(\(100% - 44px\) \/ 2\)\)/);
  assert.match(inside, /\.range-picker \{ overflow: visible; \}/);
  // The room the reaches need.
  assert.match(inside, /\.window-nav \{ gap: var\(--ha-space-2, 8px\)/);
  assert.match(inside, /\.header-end \{ min-height: 44px; \}/);
  assert.match(inside, /\.series-legend \{ row-gap: var\(--ha-space-5, 20px\)/);
  // The help's 32px and 6px each side.
  assert.match(coarse("styles.js").inside, /details\.help > summary::after \{[^}]*inset: -6px/);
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
  Object.assign(made, {
    _content: content,
    _tags: { list: [tag("long", 0, 600), tag("short", 600, 601)], suggestions: [] },
    _openTagEditor: (draft) => opened.push(draft.tag_id),
  });
  const pills = [["long", box(0, 300)], ["short", box(300, 6)]].map(([id, rect]) => {
    const pill = { dataset: { tagId: id }, getBoundingClientRect: () => rect };
    pill.closest = (s) => (s === "[data-tag-id]" ? pill : s === ".timeline" ? row : null);
    return pill;
  });
  row.querySelectorAll = () => pills;
  /** A target that is no pill: `inside` the timeline or elsewhere. */
  const other = (inside) => ({ closest: (s) => (inside && s === ".timeline" ? row : null) });
  /** Press at `x`, `y` with `pointerType`, then click what the browser says. */
  const click = (target, x, y, pointerType, detail = 1) => {
    if (pointerType) {
      for (const handler of listeners.pointerdown) handler({ target: other(true), pointerType, button: 0, clientX: x, clientY: y });
    }
    made._onClick({ type: "click", target, detail });
  };
  return { click, opened, long: pills[0], other };
}

test("a tap in the tag row's reach opens the pill nearest where the finger landed", () => {
  const { click, opened, long, other } = panel();
  click(long, 296, 112, "touch"); // the browser says the long pill; the finger, the sliver
  click(other(true), 320, 90, "touch"); // 10px above the row
  click(other(true), 100, 134, "touch"); // and below, whatever the browser moved it to
  assert.deepEqual(opened, ["short", "short", "long"]);
  click(other(true), 296, 89, "touch");
  click(other(true), 296, 135, "touch");
  click(other(false), 296, 112, "touch"); // something over the timeline, such as its help
  assert.equal(opened.length, 3);
});

test("a mouse and the keyboard open the pill they are on", () => {
  const { click, opened, long, other } = panel();
  click(long, 296, 112, "mouse");
  click(other(true), 320, 112, "mouse");
  click(long, 296, 112, "touch");
  click(long, 0, 0, null, 0); // Enter on a focused pill, after a tap elsewhere
  assert.deepEqual(opened, ["long", "short", "long"]);
});
