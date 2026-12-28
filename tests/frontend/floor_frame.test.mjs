// The Floor plan tab's one frame (#1023): nothing in it moves the plan, names
// stay readable, and icons keep off them.
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (v) => v };
let css = "";
globalThis.CSSStyleSheet ??= class {
  replaceSync(text) {
    css += text.replace(/\/\*[\s\S]*?\*\//g, "");
  }
};
const observed = [];
globalThis.ResizeObserver = class {
  observe(node) {
    observed.push(node);
  }
  unobserve(node) {
    observed.splice(observed.indexOf(node), 1);
  }
  disconnect() {}
};
globalThis.requestAnimationFrame ??= (run) => setImmediate(run);
let Plan = null;
globalThis.HTMLElement = class {
  attachShadow() {
    this.listeners = {};
    this.shadowRoot = { addEventListener: (type, fn) => (this.listeners[type] = fn), querySelector: () => null, querySelectorAll: () => [] };
    return this.shadowRoot;
  }
  toggleAttribute() {}
  setAttribute() {}
};
globalThis.customElements = { get: () => undefined, define: (name, cls) => name === "aod-floor-plan" && (Plan = cls) };
await import(`${PANEL}/floor-plan.js`);
const { layoutLabels, layoutTiles } = await import(`${PANEL}/floor-plan-labels.js`);
const { renderDrawn } = await import(`${PANEL}/floor-plan-drawn.js`);
const { MARGIN } = await import(`${PANEL}/floor-plan-shared.js`);
const { uncover } = await import(`${PANEL}/floor-plan-frame.js`);
const { showFloor } = await import(`${PANEL}/floor-plan-floors.js`);

const square = (x, z, w = 4, d = 3) => [[x, z], [x + w, z], [x + w, z + d], [x, z + d]];
// This tab's own styles, before the panel brings the other tabs' with it.
const planCss = css;

const room = (id, points, more = {}) => ({ id, area_id: id, name: id, points, ...more });
const BUILDING = {
  floors: [
    { id: "g", ha_floor: "g", elevation: 0, name: "Ground", rooms: [room("kitchen", square(0, 0))], openings: [] },
    { id: "u", ha_floor: "u", elevation: 2.5, name: "Upper", rooms: [room("bedroom", square(0, 0))], openings: [] },
  ],
};
const AREAS = ["kitchen", "bedroom"].map((id) => ({ area_id: id, area_name: id, neighbours: [], floor_id: id === "bedroom" ? "u" : "g" }));
const FLOORS = [{ floor_id: "g", name: "Ground", level: 0 }, { floor_id: "u", name: "Upper", level: 1 }];

/** The drawn plan of a two-floor home as the element would make it. */
function drawn(state = {}, building = BUILDING) {
  const el = {
    _plan: { source: "aod", neighbours: {}, placements: [], floors: FLOORS, areas: AREAS, building },
    _outlines: false, _drawn: true, _frames: {}, _live: new Map(), _saveSeq: 0, _fit() {}, _hass: { states: {}, user: { is_admin: true } },
    shadowRoot: { activeElement: null, contains: () => false, querySelector: () => null, querySelectorAll: () => [] },
    ...state,
  };
  renderDrawn(el);
  return { el, html: el.shadowRoot.innerHTML };
}

const part = (html, name) => html.split(`data-part="${name}">`)[1]?.split('data-part="')[0] ?? "";

// --- Item 1: nothing settles after the plan is fitted ---

test("the plan is fitted again when the space for it changes", () => {
  const el = new Plan();
  const space = { clientWidth: 600, clientHeight: 400 };
  const plan = { dataset: { width: 600, height: 400 }, style: { setProperty() {} } };
  el.shadowRoot.querySelector = (s) => (s === ".floors" ? space : null);
  el.shadowRoot.querySelectorAll = (s) => (s === ".plan" ? [plan] : []);
  el.clientWidth = 1000;
  el._fit();
  assert.ok(observed.includes(space));
});

test("the floor tabs' icons have their room before they're drawn", () => {
  assert.match(css, /\.floor-tab > ha-icon \{[^}]*display: flex;[^}]*width: 20px;[^}]*height: 20px/);
  assert.match(css, /\.floor-who \{[^}]*width: 20px;[^}]*height: 20px/);
});

test("the plan fits the height of its space as well as the width", () => {
  const el = new Plan();
  const plan = { dataset: { width: 600, height: 800 }, style: { setProperty() {} } };
  el.shadowRoot.querySelector = (s) => (s === ".floors" ? { clientWidth: 900, clientHeight: 400 } : null);
  el.shadowRoot.querySelectorAll = (s) => (s === ".plan" ? [plan] : []);
  el.clientWidth = 1000;
  el._fit();
  assert.equal(plan.dataset.scale, "0.5");
});

test("what the page slots into the frame is none of the plan's", () => {
  const el = new Plan();
  let clicks = 0;
  el._onClick = () => (clicks += 1);
  const slottedNode = { parentNode: el };
  el.listeners.click({ composedPath: () => [{ parentNode: slottedNode }, slottedNode, el] });
  assert.equal(clicks, 0);
  el.listeners.click({ composedPath: () => [{ parentNode: el.shadowRoot }, el.shadowRoot, el] });
  assert.equal(clicks, 1);
});

// --- Items 2, 5 and 7: labels ---

const textNode = (text, perChar = 7) => {
  const node = {
    textContent: text,
    style: {},
    at: {},
    getComputedTextLength: () => node.textContent.length * perChar,
    setAttribute: (name, value) => (node.at[name] = Number(value)),
  };
  return node;
};
const roomGroup = (id, detail = "Clear · 15%") => {
  const name = textNode(id);
  const figure = detail === null ? null : textNode(detail, 6);
  const vars = {};
  return {
    dataset: { room: id },
    name,
    figure,
    vars,
    style: { setProperty: (k, v) => (vars[k] = Number(v)) },
    querySelector: (s) => (s === ".name" ? name : figure),
  };
};
const icon = (id, x, y, badge = false) => ({
  dataset: { device: id },
  style: { left: `${x}px`, top: `${y}px` },
  querySelector: () => (badge ? {} : null),
});

/** One floor of rooms (metres) laid out at a zoom, with icons (pixels). */
function labelled({ rooms, openings = [], icons = [], scale = 1, devices = false, groups }) {
  const floor = { id: "g", rooms, openings };
  const nodes = groups ?? rooms.map((r) => roomGroup(r.id));
  const plan = { dataset: { scale: String(scale) }, querySelectorAll: (s) => (s === ".device" ? icons : nodes) };
  const el = { devices, _views: [{ floor, origin: { x: 0, z: 0 }, wall: 0.1 }], shadowRoot: { querySelector: () => plan } };
  layoutLabels(el);
  return { el, nodes, plan };
}
const labelled_room = (id, x, z, w, d) => ({ id, name: id, points: square(x, z, w, d), label: [x + w / 2, z + d / 2] });
const shift = (node) => [parseFloat(node.style.marginInlineStart) || 0, parseFloat(node.style.marginBlockStart) || 0];
const at = (node) => {
  const [dx, dy] = shift(node);
  return [parseFloat(node.style.left) + dx, parseFloat(node.style.top) + dy];
};

test("a name is never drawn under 14px on screen, nor a figure under 12", () => {
  for (const scale of [0.3, 0.6, 1, 1.5]) {
    const { nodes } = labelled({ rooms: [labelled_room("Hall", 0, 0, 12, 9)], scale });
    assert.ok(nodes[0].vars["--text"] * scale >= 1 - 1e-9, `${nodes[0].vars["--text"]} at ${scale}`);
  }
});

test("too little width drops the figure, then shortens the name", () => {
  // 1.4 m is 101px: the name (8 letters, 56px at half zoom 112) doesn't fit.
  const { nodes } = labelled({ rooms: [labelled_room("Bathroom", 0, 0, 1.4, 3)], scale: 0.5 });
  assert.equal(nodes[0].figure.style.display, "none");
  assert.match(nodes[0].name.textContent, /^Bat.*…$/);
  assert.ok(nodes[0].name.textContent.length * 7 * nodes[0].vars["--text"] <= 101);
  // Given room again, it's whole again.
  const wide = labelled({ rooms: [labelled_room("Bathroom", 0, 0, 6, 3)], groups: nodes, scale: 1 });
  assert.equal(wide.nodes[0].name.textContent, "Bathroom");
});

test("the figure's own words are measured, however long", () => {
  const long = roomGroup("Hall", "Motion it doesn't trust · holding · 15%");
  // 2.5 m is 180px: "Clear" fits, that doesn't (234px).
  labelled({ rooms: [labelled_room("Hall", 0, 0, 2.5, 3)], groups: [long] });
  assert.equal(long.figure.style.display, "none");
});

test("an icon off a name goes to a free place in its own room", () => {
  // 130 x 54px: "Utility" fits nowhere clear of an icon in the middle.
  const mine = icon("a", 65, 27);
  labelled({ rooms: [labelled_room("Utility", 0, 0, 1.8, 0.75), labelled_room("Hall", 1.8, 0, 4, 0.75)], icons: [mine] });
  const [x, y] = at(mine);
  assert.ok(x >= 12 && x <= 118 && y >= 12 && y <= 42, `left its room: ${x},${y}`);
  assert.ok(Math.abs(x - 65) >= 44, `still on the name: ${x}`);
});

test("an icon with nowhere to go in its room stays where it is", () => {
  const mine = icon("a", 30, 22);
  const theirs = icon("b", 100, 22);
  // 0.84 x 0.6 m: 60 x 43px, which the name all but fills.
  labelled({ rooms: [labelled_room("WC", 0, 0, 0.84, 0.6), labelled_room("Hall", 0.84, 0, 4, 0.6)], icons: [mine, theirs] });
  assert.deepEqual(shift(mine), [0, 0]);
});

test("an icon standing in the next room isn't pulled into this one", () => {
  // It covers this room's name from below, and there's no other place for it.
  const theirs = icon("a", 65, 31);
  labelled({ rooms: [labelled_room("Utility", 0, 0, 1.8, 0.42), labelled_room("Hall", 0, 0.42, 4, 1)], icons: [theirs] });
  assert.deepEqual(shift(theirs), [0, 0]);
});

test("icons nudged off a name don't land on each other", () => {
  const both = [icon("a", 62, 27), icon("b", 64, 27)];
  labelled({ rooms: [labelled_room("Utility", 0, 0, 1.8, 0.75)], icons: both });
  const [[ax, ay], [bx, by]] = both.map(at);
  assert.ok(both.every((n) => shift(n).some(Boolean)), "one stayed");
  assert.ok(Math.hypot(ax - bx, ay - by) >= 36, `moved onto each other: ${ax},${ay} ${bx},${by}`);
});

test("while devices are placed no icon is drawn anywhere but where it is", () => {
  const mine = icon("a", 65, 27);
  labelled({ rooms: [labelled_room("Utility", 0, 0, 1.8, 0.75)], icons: [mine], devices: true });
  assert.deepEqual(shift(mine), [0, 0]);
});

/** A hall 1.8 m wide and 4 m long, with a door in each long wall at its middle. */
const HALL = {
  rooms: [labelled_room("Hall", 0, 0, 1.8, 4)],
  openings: [1, 3].map((edge) => ({ id: `d${edge}`, type: "door", room_id: "Hall", edge, offset: 2, width: 0.8, swing: "in" })),
};
const boxOf = (group) => [group._box.y - group._box.h / 2, group._box.y + group._box.h / 2];

test("a name keeps off the floor its room's doors swing over (#1102)", () => {
  const { nodes } = labelled(HALL);
  // The doors sweep 1.6 m to 2.4 m down the hall: 115 to 173px.
  const [top, bottom] = boxOf(nodes[0]);
  assert.ok(bottom <= 115.3 || top >= 172.7, `under a door at ${top} to ${bottom}`);
  assert.equal(nodes[0].figure.style.display, "");
  // A gap with no door in it covers nothing.
  const gaps = HALL.openings.map((o) => ({ ...o, style: "passage" }));
  assert.equal(labelled({ ...HALL, openings: gaps }).nodes[0]._box.y, 2 * 72 + 3);
});

test("a double door's leaves are half its width, so they sweep half as far", () => {
  const rooms = [labelled_room("Lounge", 0, 0, 4, 3)];
  const pair = { id: "d", type: "door", room_id: "Lounge", edge: 0, offset: 2, width: 2.4, swing: "in" };
  assert.equal(labelled({ rooms, openings: [{ ...pair, leaves: 2 }] }).nodes[0]._box.y, 1.5 * 72 + 3);
  assert.notEqual(labelled({ rooms, openings: [pair] }).nodes[0]._box.y, 1.5 * 72 + 3);
});

test("a door never sends a garden's name under the house", () => {
  const rooms = [labelled_room("Hall", 3, 0, 4, 4), { ...labelled_room("Garden", 0, 0, 10, 10), label: [5, 4.4], outdoor: true }];
  const front = { id: "d", type: "door", room_id: "Hall", edge: 2, offset: 2, width: 0.9, swing: "out" };
  const { nodes } = labelled({ rooms, openings: [front] });
  const { x, y, w, h } = nodes[1]._box;
  // Clear of the door's sweep (4.1 to 5 m down, 4.55 to 5.45 m across) and of the house.
  assert.ok(y - h / 2 >= 5 * 72 - 0.5 || x + w / 2 <= 4.55 * 72 + 0.5 || x - w / 2 >= 5.45 * 72 - 0.5, `under the door at ${x}, ${y}`);
  assert.ok(y - h / 2 >= 4 * 72 - 0.5 || x + w / 2 <= 3 * 72 || x - w / 2 >= 7 * 72, `under the house at ${x}, ${y}`);
});

test("nor under the house's outer wall, which stands outside its rooms", () => {
  // The garden's name starts in the hall, under a device: down is the way out.
  const rooms = [labelled_room("Hall", 1, 0, 8, 4), { ...labelled_room("Garden", 0, 0, 10, 10), label: [5, 3.5], outdoor: true }];
  const { nodes } = labelled({ rooms, icons: [icon("a", 5 * 72, 3.5 * 72)] });
  const top = nodes[1]._box.y - nodes[1]._box.h / 2;
  // 0.1 m of wall below the hall's 4 m.
  assert.ok(top >= 4.1 * 72 - 0.5, `under the wall at ${top}`);
});

test("a door never sends a name across a wall of its own room", () => {
  // A U: a notch 0.5 m wide comes down between its two arms.
  const points = [[0, 0], [1.2, 0], [1.2, 2], [1.7, 2], [1.7, 0], [3.5, 0], [3.5, 3], [0, 3]];
  const openings = [{ id: "d", type: "door", room_id: "Kitchen diner", edge: 6, offset: 1.3, width: 0.9, swing: "in" }];
  const { nodes } = labelled({ rooms: [{ id: "Kitchen diner", name: "Kitchen diner", points, label: [1.45, 2.3] }], openings });
  const { x, y, w, h } = nodes[0]._box;
  assert.ok(y - h / 2 >= 2 * 72 - 0.5 || x + w / 2 <= 1.2 * 72 + 0.5 || x - w / 2 >= 1.7 * 72 - 0.5, `across the notch at ${x}, ${y}`);
});

test("with a door over the whole room its name and figure stay, and no icon moves", () => {
  // 1.4 x 0.8 m: the door's 0.8 m sweep leaves no place for them.
  const mine = icon("a", 90, 8);
  const { nodes } = labelled({
    rooms: [labelled_room("WC", 0, 0, 1.4, 0.8)],
    openings: [{ id: "d", type: "door", room_id: "WC", edge: 0, offset: 0.7, width: 0.8, swing: "in" }],
    icons: [mine],
  });
  assert.notEqual(nodes[0].name.style.display, "none");
  assert.equal(nodes[0].figure.style.display, "");
  assert.deepEqual(shift(mine), [0, 0]);
});

test("labels are laid out again only when what's on them changes", () => {
  const icons = [icon("a", 500, 500)];
  const { el, nodes, plan } = labelled({ rooms: [labelled_room("Hall", 0, 0, 4, 3)], icons });
  let measured = 0;
  const length = nodes[0].name.getComputedTextLength;
  nodes[0].name.getComputedTextLength = () => ((measured += 1), length());
  layoutLabels(el);
  assert.equal(measured, 0);
  // Another icon's reading comes, as many readings as before elsewhere.
  icons[0].querySelector = () => ({});
  layoutLabels(el);
  assert.ok(measured > 0);
  plan.dataset.scale = "0.5";
  measured = 0;
  layoutLabels(el);
  assert.ok(measured > 0);
});

test("the sketch's words are never under size either, and the figure goes first", () => {
  assert.match(css, /\.plan \.tile \.name \{[^}]*font-size: calc\(14px \* max\(1, var\(--unzoom, 1\)\)\)/);
  assert.match(css, /\.plan \.tile :is\(\.state, \.pct\) \{[^}]*font-size: calc\(12px \* max\(1, var\(--unzoom, 1\)\)\)/);
  const piece = (scrollWidth) => ({ hidden: false, scrollWidth, clientWidth: 100 });
  const [name, state, pct, mark] = [piece(140), piece(90), piece(20), piece(18)];
  const tile = { scrollHeight: 50, clientHeight: 60, querySelector: (s) => ({ ".name": name, ".state": state, ".pct": pct, ".top > ha-icon": mark })[s] };
  layoutTiles({ shadowRoot: { querySelectorAll: () => [tile] } });
  assert.deepEqual([state.hidden, pct.hidden, mark.hidden], [false, true, true]);
  state.scrollWidth = 150;
  layoutTiles({ shadowRoot: { querySelectorAll: () => [tile] } });
  assert.equal(state.hidden, true);
});

test("a card too narrow for its top line drops the icon, then the figure (#1102)", () => {
  const drawn = (width, dataset = {}) => {
    const piece = (w) => ({ hidden: false, scrollWidth: w, clientWidth: w });
    const [name, pct, mark] = [piece(60), piece(26), piece(18)];
    const top = {
      clientWidth: width,
      get scrollWidth() {
        return [name, pct, mark].reduce((sum, n) => sum + (n.hidden ? 0 : n.scrollWidth), 0);
      },
    };
    const tile = { dataset, scrollHeight: 50, clientHeight: 60, querySelector: (s) => ({ ".name": name, ".pct": pct, ".top > ha-icon": mark, ".top": top })[s] };
    layoutTiles({ shadowRoot: { querySelectorAll: () => [tile] } });
    return [name.hidden, pct.hidden, mark.hidden];
  };
  assert.deepEqual(drawn(104), [false, false, false]);
  assert.deepEqual(drawn(90), [false, false, true]);
  assert.deepEqual(drawn(70), [false, true, true]);
  // A slim card's figure is on a row of its own: hiding it wouldn't help.
  assert.deepEqual(drawn(50, { slim: "" }), [false, false, false]);
});

// --- Items 3 and 4: what appears is seen, and drawing has room ---

test("a refusal's reason stays at the top of what's picked, in view", () => {
  const { html } = drawn({ _outlines: true, _note: "It overlaps Hall." });
  assert.match(part(html, "mid"), /^\s*<div class="note" role="status">It overlaps Hall\./);
  assert.match(css, /\.note:not\(:empty\) \{[^}]*position: sticky;[^}]*inset-block-start: 0/);
  // The page's own refusal has a place of its own there.
  assert.match(html, /<div class="picked"><slot name="alert"><\/slot><div class="part" data-part="mid">/);
  assert.match(css, /::slotted\(\[slot="alert"\]\) \{[^}]*position: sticky/);
  assert.match(css, /:host\(\[stacked\]\) \.picked \{[^}]*position: sticky;[^}]*inset-block-end: 0/);
});

test("on a phone the picked room is brought out from under its controls, once", () => {
  const scrolls = [];
  globalThis.document = { scrollingElement: { scrollBy: (o) => scrolls.push(o.top) } };
  const rects = { ".room.selected": { top: 500, bottom: 700 }, ".picked": { top: 600, height: 240 } };
  const el = {
    _fills: false,
    _outlineRoom: "kitchen",
    shadowRoot: { querySelector: (s) => rects[s] && { getBoundingClientRect: () => rects[s] } },
  };
  uncover(el);
  assert.deepEqual(scrolls, [116]);
  uncover(el);
  assert.equal(scrolls.length, 1);
  uncover(Object.assign(el, { _fills: true, _outlineRoom: "hall" }));
  assert.equal(scrolls.length, 1);
  delete globalThis.document;
});

const width = (state) => drawn(state).el._frame.width / 72;

test("every mode has the same frame but drawing, which has 3 m round the house", () => {
  assert.equal(MARGIN, 1);
  const trace = { floor: "g", points: [], free: [], rooms: ["kitchen"], cursor: null };
  for (const state of [{}, { _outlines: true }, { devices: true }, { _outlines: true, _outlineRoom: "kitchen" }]) assert.equal(width(state), 4 + 2 * MARGIN);
  assert.equal(width({ _outlines: true, _fills: true, _trace: trace }), 4 + 2 * 3);
  assert.equal(width({ _outlines: true, _fills: true }), 4 + 2 * MARGIN);
});

test("the drawing surface reaches past the frame, where the plan fits its space", () => {
  const trace = { floor: "g", points: [], free: [], rooms: ["kitchen"], cursor: null };
  const x = (fills) => Number(drawn({ _outlines: true, _fills: fills, _trace: { ...trace } }).html.match(/class="t-surface" data-trace="surface" x="(-?\d+)"/)[1]);
  assert.ok(x(true) < -1000);
  assert.equal(x(false), 0);
});

test("the keyboard's crosshair stays in view", async () => {
  const { traceLayer } = await import(`${PANEL}/floor-plan-trace.js`);
  const surface = { closest: (s) => (s === '[data-trace="surface"]' ? surface : null), matches: () => false };
  const el = {
    _outlines: true, _fills: true, _floor: "g", _floors: [{ id: "g" }], _plan: { source: "aod", building: BUILDING },
    _frames: { g: { x: -1, z: -1, width: 6 * 72, height: 5 * 72 } },
    _trace: { floor: "g", points: [], free: [], rooms: [], cursor: null },
    shadowRoot: { querySelector: () => null },
  };
  for (let i = 0; i < 80; i += 1) traceLayer.key(el, { key: "ArrowLeft", target: surface, preventDefault() {} });
  assert.equal(el._trace.cursor[0], -1);
});

// --- Items 6, 9 and 11 ---

test("the re-sketch question stands beside the plan, its button still in the row", () => {
  const { html } = drawn({ _outlines: true, _resketch: "g" });
  assert.match(part(html, "bar"), /<button type="button" class="floor-action" disabled>Re-sketch this floor/);
  assert.match(part(html, "mid"), /data-resketch="go"/);
  assert.doesNotMatch(part(html, "view"), /data-resketch="go"/);
});

test("the floor's name isn't said again where its tab says it", () => {
  const { html } = drawn({ _outlines: true });
  assert.doesNotMatch(part(html, "bar"), /Ground|Upper/);
  assert.match(part(drawn({ _outlines: true }, { floors: [BUILDING.floors[0]] }).html, "bar"), /Ground/);
});

test("Add room is for the floor shown until another is chosen", () => {
  const select = (state) => part(drawn({ _outlines: true, ...state }).html, "foot").match(/<select name="add-floor"[\s\S]*?<\/select>/)[0];
  assert.match(select({ _floor: "u" }), /<option value="u" selected>/);
  assert.match(select({ _floor: "u", _addFloor: "g" }), /<option value="g" selected>/);
  const field = { value: "g" };
  const el = {
    _floors: [{ id: "g" }, { id: "u" }], _floor: "g", _addFloor: null, _view: null,
    shadowRoot: { querySelector: (s) => (s === 'select[name="add-floor"]' ? field : null), querySelectorAll: () => [] },
  };
  showFloor(el, "u");
  assert.equal(field.value, "u");
});

test("Done is first of the mode's buttons", async () => {
  // Said by the panel: see panel_words.test.mjs for the same harness.
  globalThis.window = globalThis;
  globalThis.window.customCards = [];
  const defined = new Map();
  globalThis.customElements = { get: (n) => defined.get(n), define: (n, c) => defined.set(n, c), whenDefined: () => new Promise(() => {}) };
  await import(`${PANEL}/area-occupancy-panel.js`);
  const Panel = defined.get("area-occupancy-panel");
  const data = { source: "aod", drawn: true, areas: [], rooms: {}, measured: [], placements: [], building: { floors: [] } };
  for (const [mode, action, drawn] of [["devices", "devices", true], ["outlines", "outlines", true], ["editing", "arrange", false]]) {
    const p = Object.assign(Object.create(Panel.prototype), {
      _hass: { user: { is_admin: true }, areas: {}, states: {} },
      _plan: { data: { ...data, drawn }, [mode]: true },
      _sketchHidden: () => false,
    });
    const buttons = p._renderPlan().match(/data-plan-action="[a-z-]+"[^>]*>[^<]*/g);
    assert.match(buttons[0], new RegExp(`data-plan-action="${action}"[^>]*>Done`), mode);
  }
});

// --- Item 10: touch ---

test("hover looks are a pointer's alone, and touch gets 44px to press", () => {
  const outside = planCss.replace(/@media \(hover: hover\) \{(?:[^{}]*\{[^{}]*\})*\s*\}/g, "");
  // The other tabs' rules come in with floor-plan.js: not this tab's.
  assert.deepEqual((outside.match(/[^\n{}]*:hover[^{}]*\{/g) ?? []).filter((r) => !/area-tile|to-check|a\.figure/.test(r)), []);
  assert.match(planCss, /@media \(pointer: coarse\) \{[\s\S]*\.floor-action[\s\S]*inset-block: -6px/);
  // A tile's probability bar is a .bar too: only the row of controls grows.
  assert.match(planCss, /@media \(pointer: coarse\) \{\s*:host > \.bar \{ height: 44px/);
  assert.match(planCss, /@media \(pointer: coarse\) \{[\s\S]*\.o-reach \{[^}]*display: inline/);
});

test("fitting the plan lays its labels out", () => {
  const el = new Plan();
  const name = textNode("Hall");
  const group = { dataset: { room: "Hall" }, style: { setProperty() {} }, querySelector: (s) => (s === ".name" ? name : null) };
  const plan = { dataset: { width: 600, height: 400 }, style: { setProperty() {} }, querySelectorAll: (s) => (s === ".room" ? [group] : []) };
  el._drawn = true;
  el._views = [{ floor: { id: "g", rooms: [labelled_room("Hall", 0, 0, 4, 3)] }, origin: { x: 0, z: 0 } }];
  el.shadowRoot.querySelector = (s) => (s === ".floors" ? { clientWidth: 600, clientHeight: 400 } : s.startsWith(".plan") ? plan : null);
  el.shadowRoot.querySelectorAll = (s) => (s === ".plan" ? [plan] : []);
  el.clientWidth = 1000;
  el._fit();
  assert.ok(name.at.x > 0);
});

// --- The second review ---

test("hidden text can't lengthen the page: what holds it is positioned", () => {
  assert.match(planCss, /(^|\n)\.side, \.floors, \.floor-tabs \{ position: relative; \}/);
});

/** The selected kitchen's handles, as drawn while editing. */
const handles = () => drawn({ _outlines: true, _outlineRoom: "kitchen" }).html.match(/<g class="outline-edit">[\s\S]*?<\/g>/)[0];

test("every corner's reach lies under every corner that's seen", () => {
  const html = handles();
  assert.equal(html.match(/class="o-reach"/g).length, 4);
  assert.ok(html.lastIndexOf('class="o-reach"') < html.indexOf('class="o-corner'));
});

test("where reaches overlap, the corner nearest the press is picked", async () => {
  const { outlineLayer } = await import(`${PANEL}/floor-plan-outline.js`);
  const points = square(0, 0, 0.2, 3);
  const el = {
    _outlines: true, _plan: { source: "aod", building: { floors: [{ id: "g", rooms: [room("kitchen", points)], openings: [] }] } },
    _floors: [{ id: "g" }], _outlineRoom: "kitchen", _frames: { g: { x: 0, z: 0, width: 72, height: 216 } },
    addEventListener() {}, removeEventListener() {}, setPointerCapture() {}, releasePointerCapture() {},
  };
  const plan = { dataset: { floor: "g", scale: "1" }, getBoundingClientRect: () => ({ left: 0, top: 0, right: 72, bottom: 216, width: 72, height: 216 }) };
  el.shadowRoot = { querySelector: () => plan, querySelectorAll: () => [] };
  // Corner 2's reach is on top, but the press is nearest corner 1 (14px along).
  const reach = { dataset: { corner: "2" }, closest: (s) => (s.includes(".o-reach") ? reach : s === ".plan" ? plan : null) };
  el._renderDrawn = () => {};
  outlineLayer.pointerdown(el, { target: reach, button: 0, clientX: 2, clientY: 4, pointerId: 1, timeStamp: 5000, preventDefault() {} });
  assert.equal(el._lastPress.key, "corner:0");
  outlineLayer.pointerdown(el, { target: reach, button: 0, clientX: 14, clientY: 4, pointerId: 1, timeStamp: 9000, preventDefault() {} });
  assert.equal(el._lastPress.key, "corner:1");
});

test("a name still covered is drawn again above the icons, in its room's look", () => {
  const top = { innerHTML: "" };
  const mine = icon("a", 30, 22);
  const tiny = labelled_room("WC", 0, 0, 0.84, 0.6);
  const group = roomGroup("WC");
  group.getAttribute = () => "room s-active";
  const plan = { dataset: { scale: "1" }, querySelectorAll: (s) => (s === ".device" ? [mine] : [group]), querySelector: () => top };
  layoutLabels({ _views: [{ floor: { id: "g", rooms: [tiny] }, origin: { x: 0, z: 0 } }], shadowRoot: { querySelector: () => plan } });
  assert.match(top.innerHTML, /^<g class="s-active"><text x="30[^"]*" y="[\d.]+" style="font-size:14px">WC<\/text><\/g>$/);
  // Clear of the icon, it needs no second drawing.
  mine.style.left = "500px";
  layoutLabels({ _views: [{ floor: { id: "g", rooms: [tiny] }, origin: { x: 0, z: 0 } }], shadowRoot: { querySelector: () => plan } });
  assert.equal(top.innerHTML, "");
});

test("a reading is as wide as it looks: a name beside its icon is still covered", () => {
  const top = { innerHTML: "" };
  // The icon is clear above; its reading reaches along the name's end.
  const reading = icon("a", 38, -1, true);
  const group = roomGroup("WC");
  const plan = { dataset: { scale: "1" }, querySelectorAll: (s) => (s === ".device" ? [reading] : [group]), querySelector: () => top };
  layoutLabels({ devices: true, _views: [{ floor: { id: "g", rooms: [labelled_room("WC", 0, 0, 0.31, 0.6)] }, origin: { x: 0, z: 0 } }], shadowRoot: { querySelector: () => plan } });
  assert.match(top.innerHTML, />WC</);
});

test("the names above take no press, and come after the icons", () => {
  assert.match(planCss, /svg\.names \{[^}]*pointer-events: none/);
  const floor = { ...BUILDING.floors[0], placements: [{ id: "p", kind: "motion", device_id: "d", x: 1, z: 1, floor_id: "g" }] };
  const data = { source: "aod", neighbours: {}, floors: FLOORS, areas: AREAS, building: { floors: [floor] } };
  const { html } = drawn({ _plan: { ...data, placements: [{ ...floor.placements[0] }] } });
  assert.ok(html.indexOf('class="names"') > html.indexOf('<div class="devices'));
});

test("a row with no buttons in it goes, on any screen", () => {
  assert.match(planCss, /(^|\n):host\(\[nobar\]\) \.bar \{ display: none; \}/);
  const set = (source, button, floorAction = null) => {
    const el = new Plan();
    let nobar;
    el.toggleAttribute = (name, on) => name === "nobar" && (nobar = on);
    el._plan = { source };
    el.querySelector = () => button && { toggleAttribute() {} };
    el.shadowRoot.querySelector = (s) => (s.startsWith(".bar") ? floorAction : null);
    el.shadowRoot.querySelectorAll = (s) => (s === ".plan" ? [{ dataset: { width: 600, height: 400 }, style: { setProperty() {} } }] : []);
    el.clientWidth = 1000;
    el._fit();
    return nobar;
  };
  assert.equal(set("neonplan", null), true);
  assert.equal(set("neonplan", {}), false);
  assert.equal(set("neonplan", null, {}), false);
  assert.equal(set("aod", null), true);
});

test("the sketch keeps the drawn plan's margin round it", async () => {
  const { renderSketch } = await import(`${PANEL}/floor-plan-sketch.js`);
  const data = {
    source: "sketch", neighbours: {}, placements: [], floors: FLOORS, areas: AREAS, building: { floors: [] },
    sketch: true,
  };
  const el = {
    _plan: data, _frames: {}, _origin: {}, _walls: {}, _rects: {}, _live: new Map(), _saveSeq: 0, _fit() {}, _update() {},
    _hass: { states: {}, user: { is_admin: true } },
    shadowRoot: { activeElement: null, contains: () => false, querySelector: () => null, querySelectorAll: () => [] },
  };
  renderSketch(el);
  const rects = Object.values(el._rects);
  const span = (from, size) => Math.max(...rects.map((r) => r[from] + r[size])) - Math.min(...rects.map((r) => r[from]));
  const [, w, h] = el.shadowRoot.innerHTML.match(/data-width="([\d.]+)" data-height="([\d.]+)"/);
  assert.ok(Math.abs(w / 72 - (span("x", "w") + 2 * MARGIN)) < 0.02, `${w / 72} m wide`);
  assert.ok(Math.abs(h / 72 - (span("y", "h") + 2 * MARGIN)) < 0.02, `${h / 72} m high`);
});

test("the frame doesn't follow the outline while it is being moved", () => {
  const outline = { points: square(0, 0, 4, 3), source: "osm", latitude: 0, longitude: 0 };
  const building = { ...BUILDING, osm_outline: outline };
  const still = drawn({ _outlines: true }, building).el._frame;
  const away = square(20, 0, 4, 3);
  const moved = drawn({ _outlines: true, _osmMove: true, _osmDraft: away }, building);
  assert.match(moved.html, /osm-moving/);
  assert.deepEqual(moved.el._frame, still);
});

test("the new room's name keeps its caret through redraws", () => {
  const set = [];
  const field = { name: "add-name", value: "Snug", defaultValue: "Snug", selectionStart: 2, selectionEnd: 2 };
  const input = { focus() {}, setSelectionRange: (...at) => set.push(at) };
  const shadowRoot = { activeElement: field, contains: () => false, querySelector: (s) => (s === 'input[name="add-name"]' ? input : null), querySelectorAll: () => [] };
  drawn({ _outlines: true, _addName: "Snug", shadowRoot });
  assert.deepEqual(set, [[2, 2]]);
});
