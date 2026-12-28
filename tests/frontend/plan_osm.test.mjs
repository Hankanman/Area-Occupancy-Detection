// The house's outline from OpenStreetMap (#948): nothing sent before it's
// asked for, the exact keys sent, what's said of failures, and the guide.
// Every place here is made up, in open sea.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { buildings, hole, rect } from "./mvt_encode.mjs";

globalThis.CSS ??= { escape: (s) => String(s) };
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.ResizeObserver ??= class {
  observe() {}
  disconnect() {}
};
globalThis.requestAnimationFrame = () => {};

/** Just enough of an element for the map and the panel to write into. */
function node(tag = "div") {
  const made = {
    tag,
    style: {},
    dataset: {},
    attributes: {},
    children: [],
    listeners: {},
    innerHTML: "",
    textContent: "",
    parts: {},
    setAttribute(name, value) {
      this.attributes[name] = value;
    },
    addEventListener(type, fn) {
      (this.listeners[type] ??= []).push(fn);
    },
    querySelector(selector) {
      return (this.parts[selector] ??= node());
    },
    append(child) {
      child.parent = this;
      this.children.push(child);
    },
    remove() {
      const all = this.parent?.children;
      if (all?.includes(this)) all.splice(all.indexOf(this), 1);
      this.parent = null;
    },
    getBoundingClientRect: () => ({ left: 10, top: 20 }),
    clientWidth: 600,
    clientHeight: 360,
  };
  return made;
}
globalThis.document = { createElement: node };
globalThis.HTMLElement = class {
  attachShadow() {
    const parts = Object.fromEntries([".body", ".status", ".frame", ".head", ".map-slot"].map((s) => [s, node()]));
    this.listeners = {};
    this.shadowRoot = {
      ...Object.fromEntries(Object.entries(parts).map(([s, n]) => [s.slice(1).replace("-", ""), n])),
      addEventListener: (type, fn) => (this.listeners[type] = fn),
      querySelector: (s) => parts[s] ?? null,
      querySelectorAll: () => [],
    };
    return this.shadowRoot;
  }
  dispatchEvent(event) {
    (this.events ??= []).push(event.type);
  }
};
const defined = new Map();
globalThis.customElements = {
  get: (name) => defined.get(name),
  define: (name, type) => defined.set(name, type),
  whenDefined: () => new Promise(() => {}),
};
globalThis.window = globalThis;
window.customCards = [];

const panelDir = "../../custom_components/area_occupancy/frontend/panel";
const { AodOsmOutline, FACTORY_HOME, NOT_FOUND, consent, guideFloors, homeOf, osmLayer, mountOutline, outlineLegend, problem } =
  await import(`${panelDir}/floor-plan-osm.js`);
const { TileMap, project, unproject, tilesInView } = await import(`${panelDir}/tile-map.js`);
const { toDegrees, toUnits } = await import(`${panelDir}/tile-buildings.js`);
const { DRAWN_LAYERS, renderDrawn } = await import(`${panelDir}/floor-plan-drawn.js`);
await import(`${panelDir}/area-occupancy-panel.js`);
const { isDrawn } = await import(`${panelDir}/plan-geometry.js`);
const source = (name) => readFileSync(new URL(`../../custom_components/area_occupancy/${name}`, import.meta.url), "utf8");
const python = source("panel/osm.py") + source("websocket.py");

const HOME = [-42.1234567, -123.5];
const box = (w, d) => [[0, 0], [w, 0], [w, d], [0, d]];

// Made-up houses round home, in the vector tiles' units (about 0.44 m).
const [HX, HY] = toUnits(...HOME).map(Math.round);
const [TX, TY] = [HX, HY].map((v) => Math.floor(v / 4096));
const [LX, LY] = [HX - TX * 4096, HY - TY * 4096];
const at = (dx0, dy0, dx1, dy1) => rect(LX + dx0, LY + dy0, LX + dx1, LY + dy1);
const HOUSES = [at(-15, -10, 15, 10), at(60, -10, 90, 10)];
const placeAt = (dx, dy) => toDegrees([HX + dx, HY + dy]);

let served; // the world the next tiles come from
const serve = (rings = HOUSES, status = () => 200) => {
  served = { asked: [], rings, status, hold: null };
  globalThis.fetch = async (url) => {
    served.asked.push(url);
    const world = served;
    if (world.hold) await world.hold;
    const [, x, y] = url.match(/vector\/14\/(\d+)\/(\d+)\.mvt/).map(Number);
    const code = world.status();
    return { status: code, ok: code === 200, arrayBuffer: async () => buildings(x === TX && y === TY ? world.rings : []).buffer };
  };
  return served;
};

const isToken = (m) => m.type === "map_tiles/access_token";
/** The element, connected, with a Home Assistant that records every call. */
function element(answer = () => ({}), config = { latitude: HOME[0], longitude: HOME[1] }) {
  globalThis.document = { createElement: node };
  const el = new AodOsmOutline();
  el.calls = [];
  el.tokens = 0;
  el.hass = {
    config,
    callWS: async (message) => {
      if (isToken(message)) return { token: `t${++el.tokens}` };
      el.calls.push(message);
      return answer(message);
    },
  };
  el.connectedCallback();
  const press = (osm) => el.listeners.click({ target: { closest: (s) => (s === "[data-osm]" ? { dataset: { osm } } : null) } });
  const agree = async () => {
    press("open");
    press("agree");
    await settle();
  };
  return { el, press, agree, html: () => el.shadowRoot.body.innerHTML, said: () => el.shadowRoot.status.textContent };
}
const settle = async () => {
  for (let i = 0; i < 4; i += 1) await new Promise((resolve) => setImmediate(resolve));
};

test("before agreeing, nothing is asked of anyone, and what would be is said", async () => {
  const world = serve();
  const { el, press, html } = element();
  press("open");
  await settle();
  assert.deepEqual([el.calls, el.tokens, el._map, world.asked], [[], 0, null, []]);
  assert.match(html(), /tile\.openstreetmap\.org and vector\.openstreetmap\.org/);
  assert.match(html(), /run by the OpenStreetMap Foundation/);
  assert.match(html(), /not your browser/);
  assert.match(html(), /It opens on your home, so that shows them where it is to within a few houses\./);
  assert.match(html(), /Clicking while zoomed out moves the map to the house you clicked, which shows them that too\./);
  assert.match(html(), /They also see your home's internet address\./);
  assert.doesNotMatch(html(), /pick isn't sent/);
  assert.match(html(), /Only the outline you choose is kept/);
  assert.match(html(), /New homes are often not on the map yet\./);
  assert.doesNotMatch(html(), /<input|<details|nominatim/i);
  assert.equal(consent(), html());
});

test("agreeing opens the map at home and outlines the house there", async () => {
  const world = serve();
  const { el, agree, html, said } = element();
  await agree();
  assert.deepEqual(el.calls, [], "nothing goes to Home Assistant's commands but the token");
  assert.equal(el.shadowRoot.mapslot.children[0], el._map.el);
  assert.deepEqual(el._map.centre, project(...HOME, 19));
  assert.equal(world.asked.length, 1);
  assert.equal(said(), "Is this your house?");
  assert.match(html(), /<bdi>\d+\.\d × \d+\.\d m<\/bdi>, <bdi>\d+ m²<\/bdi>/);
  assert.match(html(), /data-osm="use">Use this outline/);
  assert.match(html(), /Not right\? Click your house on the map\./);
  assert.doesNotMatch(html(), /config\/general/);
  assert.deepEqual(el._map._outline[0].map(String), HOUSES[0].map(([x, y]) => String(toDegrees([TX * 4096 + x, TY * 4096 + y]))));
  assert.match(el._map.el.parts[".house"].attributes.d, /^M.* Z$/);
  assert.equal(el._map.el.parts[".pin"].attributes.cx, "300.0");
});

test("a click picks the building there at once, and elsewhere keeps the choice", async () => {
  const world = serve();
  const { el, agree, press, said, html } = element();
  await agree();
  const first = el._found;
  el._map._pick(...placeAt(75, 0));
  await settle();
  assert.notDeepEqual(el._found.rings, first.rings);
  assert.equal(world.asked.length, 1, "no request");
  const second = el._found;
  el._map._pick(...placeAt(40, 0));
  await settle();
  assert.equal(said(), "There's no building there.");
  assert.equal(el._found, second);
  assert.match(html(), /data-osm="use"/);
  press("use");
  press("use");
  await settle();
  assert.equal(el.calls.length, 1);
  const [sent] = el.calls;
  assert.deepEqual(Object.keys(sent), ["type", "latitude", "longitude", "corners", "holes_dropped"]);
  assert.equal(sent.type, "area_occupancy/floor_plan/osm_save");
  for (const key of ["latitude", "longitude", "corners", "holes_dropped"]) assert.ok(python.includes(`vol.Optional("${key}"`), key);
  assert.equal(sent.corners.length, 4);
  assert.deepEqual(el.events, ["osm-changed"]);
  assert.equal(el._map, null);
  assert.equal(el.shadowRoot.mapslot.children.length, 0);
});

test("the pointer highlights the whole building under it", async () => {
  serve([HOUSES[0], at(20, 20, 24, 24)]);
  const { el, agree } = element();
  await agree();
  const hover = () => el._map.el.parts[".hover"].attributes.d;
  el._map._hover(placeAt(0, 0));
  assert.match(hover(), /^M/);
  for (const nothing of [placeAt(40, 0), placeAt(22, 22), null]) {
    el._map._hover(nothing);
    assert.equal(hover(), "");
  }
});

test("courtyards are said, and left out of what is sent", async () => {
  serve([at(-30, -30, 30, 30), hole(LX - 5, LY - 5, LX + 5, LY + 5)]);
  const { el, agree, press, html } = element();
  await agree();
  // The pin is in the courtyard: the walls round it are still the nearest.
  assert.equal(el._found.rings.length, 2);
  el._map._pick(...placeAt(0, 0));
  await settle();
  assert.match(el.shadowRoot.status.textContent, /no building there/);
  assert.match(html(), /Courtyards are left out/);
  press("use");
  await settle();
  assert.deepEqual([el.calls[0].corners.length, el.calls[0].holes_dropped], [4, true]);
});

test("no building near home is said without an error", async () => {
  serve([at(60, -10, 90, 10)]);
  const { agree, html, said } = element();
  await agree();
  assert.equal(said(), NOT_FOUND);
  assert.doesNotMatch(html(), /ha-alert|data-osm="use"/);
  assert.match(html(), /Click your house on the map\./);
  assert.equal(NOT_FOUND, "OpenStreetMap doesn't have an outline for this spot. New homes are often missing. You can move the position a little, or carry on without: draw your rooms, or trace them from a picture.");
});

test("a home nobody set opens far out, links to the setting and outlines nothing", async () => {
  assert.equal(homeOf({ latitude: 0, longitude: 0 }), null);
  assert.equal(homeOf({ latitude: FACTORY_HOME[0], longitude: FACTORY_HOME[1] }), null);
  assert.equal(homeOf({}), null);
  assert.deepEqual(homeOf({ latitude: HOME[0], longitude: HOME[1] }), HOME);
  const world = serve();
  const { el, agree, html, said } = element(undefined, { latitude: FACTORY_HOME[0], longitude: FACTORY_HOME[1] });
  await agree();
  assert.match(said(), /home position isn't set/);
  assert.match(html(), /<a href="\/config\/general" data-navigate>/);
  assert.deepEqual([el._map.zoom, el._map.minZoom, world.asked.length], [5, 5, 0]);
  assert.equal(el._map.el.parts[".pin"].attributes.cx, "-99.0");
  // Far out, a click comes closer and picks nothing.
  el._map._pick(...HOME);
  await settle();
  assert.equal(el._map.zoom, 9);
  assert.ok(Math.abs(el._map.placeAt()[0] - HOME[0]) < 1e-6);
  for (let i = 0; i < 2; i += 1) el._map._pick(...HOME);
  await settle();
  assert.equal(el._map.zoom, 17);
  assert.equal(el._found, null);
  el._map.pickAt();
  await settle();
  assert.equal(said(), "Is this your house?");
  // The link goes by Home Assistant's own navigation.
  const moves = [];
  globalThis.history = { pushState: (...a) => moves.push(a[2]) };
  window.dispatchEvent = (e) => moves.push(e.type);
  el.listeners.click({ preventDefault: () => moves.push("stopped"), target: { closest: (s) => (s === "a[data-navigate]" ? { getAttribute: () => "/config/general" } : null) } });
  assert.deepEqual(moves, ["stopped", "/config/general", "location-changed"]);
});

test("tiles that can't be had are said, and a click tries again", async () => {
  let code = 502;
  serve(HOUSES, () => code);
  const { el, agree, html, said } = element();
  await agree();
  assert.match(html(), /ha-alert[^>]*>The buildings couldn&#39;t be loaded|ha-alert[^>]*>The buildings couldn't be loaded/);
  assert.match(el._map.el.className, /map/);
  code = 200;
  el._map.pickAt();
  await settle();
  assert.equal(said(), "Is this your house?");
  assert.doesNotMatch(html(), /ha-alert/);
});

test("only the newest click counts, and what arrives after Cancel is dropped", async () => {
  const world = serve();
  let go;
  world.hold = new Promise((resolve) => (go = resolve));
  const { el, agree, said } = element();
  await agree();
  el._map._pick(...placeAt(40, 0));
  go();
  await settle();
  assert.equal(said(), "There's no building there.", "the home answer is older than the click");
  assert.equal(el._found, null);
  // An older click still waiting for its tile loses to a newer one.
  el._map._pick(...placeAt(75, 0));
  await settle();
  const chosen = el._found;
  let fetched;
  world.hold = new Promise((resolve) => (fetched = resolve));
  el._map._pick(...placeAt(9000, 0));
  el._map._pick(...placeAt(0, 0));
  await settle();
  fetched();
  await settle();
  assert.equal(said(), "Is this your house?");
  assert.notEqual(el._found, chosen);
  for (const cancel of [({ press }) => press("close"), ({ el: e }) => e.listeners.keydown(escapeKey)]) {
    const slow = serve();
    let release;
    slow.hold = new Promise((resolve) => (release = resolve));
    const made = element();
    await made.agree();
    cancel(made);
    release();
    await settle();
    assert.equal(made.el._map, null);
    assert.doesNotMatch(made.html(), /ha-alert|data-osm="use"/);
  }
});

test("the shapes for what's on screen are fetched, once close enough", async () => {
  const world = serve();
  const { el, agree } = element();
  await agree();
  el._map.pan(20000, 0);
  await settle();
  assert.ok(world.asked.length > 1);
  const n = world.asked.length;
  el._map.pan(1, 0);
  await settle();
  assert.equal(world.asked.length, n, "once each");
  el._map.minZoom = 5;
  el._map.zoomBy(-5);
  el._map.pan(900000, 0);
  await settle();
  assert.equal(world.asked.length, n);
});

test("every error the server sends has plain words", () => {
  const codes = new Set([...python.matchAll(/send_error\(\s*msg\["id"\],\s*"([a-z_]+)"/g)].map((m) => m[1]));
  assert.ok(codes.size >= 4);
  codes.delete("not_found"); // only removing, where it means done
  for (const code of codes) assert.notEqual(problem({ code, message: "raw" }), "raw", code);
});

test("the projection goes both ways, the far side of the date line included", () => {
  assert.deepEqual(project(0, 0, 0), [128, 128]);
  assert.ok(Math.abs(project(85.0511287798, -180, 0)[1]) < 1e-6);
  // A point worked by hand: 45° north at zoom 1.
  assert.ok(Math.abs(project(45, 90, 1)[1] - (256 - (Math.log(1 + Math.SQRT2) / Math.PI) * 256)) < 1e-9);
  for (const place of [HOME, [61.5, 179.9999], [-0.0001, -179.9999], [0, 0]]) {
    const back = unproject(...project(...place, 19), 19);
    assert.ok(Math.abs(back[0] - place[0]) < 1e-9 && Math.abs(back[1] - place[1]) < 1e-9, `${place} ${back}`);
  }
  const world = 256 * 2 ** 3;
  assert.ok(Math.abs(unproject(world + 1, world / 2, 3)[1] - unproject(1, world / 2, 3)[1]) < 1e-9);
});

test("only the tiles in view are wanted, wrapped round the world", () => {
  const tiles = tilesInView([256 * 10 + 128, 256 * 10 + 128], 5, 256, 256);
  assert.deepEqual(tiles.map((t) => [t.x, t.y, t.left, t.top]), [[10, 10, 0, 0]]);
  assert.equal(tilesInView([256 * 10, 256 * 10], 5, 600, 360).length, 4 * 2);
  assert.deepEqual(tilesInView([0, 128], 2, 256, 256).map((t) => [t.x, t.y]), [[3, 0], [0, 0]]);
  assert.deepEqual(tilesInView([128, 0], 0, 256, 512).map((t) => t.y), [0]);
});

/** A map with its picks and tiles to hand. */
async function map(token) {
  let asked = 0;
  const picks = [];
  const made = new TileMap({ centre: HOME, token: token ?? (async () => ({ token: `t${++asked}` })), pick: (...p) => picks.push(p) });
  await settle();
  const images = () => made.el.parts[".tiles"].children;
  const event = (x, y, more = {}) => ({ pointerId: 1, clientX: x, clientY: y, button: 0, target: { closest: () => null }, preventDefault() {}, ...more });
  return { made, picks, images, event, asked: () => asked };
}

test("a drag moves the map and is not a click", async () => {
  const { made, picks, event } = await map();
  const start = made.centre;
  made.down(event(310, 200));
  made.move(event(313, 203));
  made.up(event(313, 203));
  assert.equal(picks.length, 1);
  assert.deepEqual(made.centre, start);
  // At (313, 203) on the page, so (303, 183) in the view, centred at (300, 180).
  const want = unproject(start[0] + 3, start[1] + 3, 19);
  assert.deepEqual(picks[0], want);
  made.down(event(310, 200));
  made.move(event(340, 200));
  made.move(event(310, 200));
  made.up(event(310, 200));
  assert.equal(picks.length, 1, "back where it began, but still a drag");
  made.down(event(300, 200));
  made.move(event(350, 190));
  made.up(event(350, 190));
  assert.deepEqual(made.centre, [start[0] - 50, start[1] + 10]);
  // A cancelled press, a second finger, a button and a right click pick nothing.
  made.down(event(300, 200));
  made.cancel();
  made.up(event(300, 200));
  made.down(event(300, 200));
  made.down(event(400, 200, { pointerId: 2, isPrimary: false }));
  made.up(event(300, 200));
  made.down(event(300, 200, { target: { closest: () => ({}) } }));
  made.up(event(300, 200));
  made.down(event(300, 200, { button: 2 }));
  made.up(event(300, 200));
  assert.equal(picks.length, 1);
});

test("two fingers move the map, one leaves the page to scroll", async () => {
  const { made } = await map();
  const start = made.centre;
  let stopped = 0;
  const touch = (...at) => made.touch({ touches: at.map(([clientX, clientY]) => ({ clientX, clientY })), preventDefault: () => (stopped += 1) });
  touch([100, 100]);
  assert.deepEqual([stopped, made.centre], [0, start]);
  touch([100, 100], [200, 100]);
  touch([100, 60], [200, 60]);
  assert.equal(stopped, 2);
  assert.deepEqual(made.centre, [start[0], start[1] + 40]);
  // One finger dragging moves it sideways only.
  made.touch({ touches: [] });
  const finger = (x, y) => ({ pointerId: 7, pointerType: "touch", clientX: x, clientY: y, button: 0, target: { closest: () => null } });
  made.down(finger(100, 200));
  made.move(finger(70, 150));
  assert.deepEqual(made.centre, [start[0] + 30, start[1] + 40]);
});

test("wheel, buttons and keys zoom between 15 and 19, and Enter picks the centre", async () => {
  const { made, picks, event } = await map();
  const key = (name) => made.key(event(0, 0, { key: name }));
  let stopped = 0;
  const wheel = (deltaY) => made.wheel({ deltaY, preventDefault: () => (stopped += 1) });
  assert.equal(made.zoom, 19);
  wheel(-100);
  assert.deepEqual([made.zoom, stopped], [19, 0], "the page scrolls on");
  for (let i = 0; i < 9; i += 1) wheel(100);
  assert.deepEqual([made.zoom, stopped], [15, 4]);
  wheel(-40);
  assert.equal(made.zoom, 15);
  wheel(-60);
  assert.equal(made.zoom, 16);
  made.button({ target: { closest: () => ({ dataset: { zoom: "1" } }) } });
  key("+");
  key("-");
  assert.equal(made.zoom, 17);
  for (let i = 0; i < 4; i += 1) key("+");
  assert.equal(made.zoom, 19);
  key("-");
  key("-");
  const start = made.centre;
  key("ArrowRight");
  key("ArrowUp");
  assert.deepEqual(made.centre, [start[0] + 60, start[1] - 60]);
  key("Enter");
  assert.deepEqual(picks, [unproject(...made.centre, 17)]);
  key("a");
  assert.equal(picks.length, 1);
  assert.match(made.el.attributes["aria-label"], /Enter picks/);
  assert.match(made.el.innerHTML, /openstreetmap\.org\/copyright/);
});

test("the outline is drawn where it is, and on a plain background without tiles", async () => {
  for (const token of [undefined, async () => Promise.reject({ code: "unknown_command" })]) {
    const { made, images } = await map(token);
    made.outline = [[HOME, [HOME[0], HOME[1] + 0.0001]]];
    const [x] = project(HOME[0], HOME[1] + 0.0001, 19);
    assert.equal(made.el.parts[".house"].attributes.d, `M300.0,180.0 L${(x - made.centre[0] + 300).toFixed(1)},180.0 Z`);
    assert.equal(images().length > 0, token === undefined);
  }
});

test("tiles come from Home Assistant's proxy, only those in view", async () => {
  const { made, images } = await map();
  assert.equal(images().length, tilesInView(made.centre, 19, 600, 360).length);
  for (const image of images()) assert.match(image.src, /^\/api\/map_tiles\/raster\/19\/\d+\/\d+\.png\?token=t1$/);
  made.pan(5000, 0);
  assert.equal(images().length, tilesInView(made.centre, 19, 600, 360).length);
});

test("an expired token is fetched again, once", async () => {
  const { made, images, asked } = await map();
  const fail = (image) => image.listeners.error[0]();
  const all = [...images()];
  all.forEach(fail);
  await settle();
  assert.equal(asked(), 2);
  for (const image of all) assert.match(image.src, /token=t2$/);
  // The new one fails too: something else is wrong, so no asking round and round.
  all.forEach(fail);
  await settle();
  assert.equal(asked(), 2);
  assert.equal(all[0].style.visibility, "hidden");
  // Once one has loaded, a later expiry is fetched for again.
  all[0].listeners.load[0]();
  assert.equal(all[0].style.visibility, "");
  fail(all[1]);
  await settle();
  assert.equal(asked(), 3);
  // One still loading with the old token is sent again with the new one.
  fail(all[2]);
  await settle();
  assert.equal(asked(), 3);
  made.destroy();
});

const building = { settings: { north: 30 }, floors: [], osm_outline: { points: box(8, 6) } };

test("an outline is a guide on the drawn plan, rooms or none, with its credit", () => {
  const draw = (plan) => {
    const el = {
      _plan: { areas: [], floors: [], building: plan },
      _outlines: false,
      _frames: {},
      _live: new Map(),
      shadowRoot: { querySelector: () => null, querySelectorAll: () => [] },
      _fit() {},
    };
    renderDrawn(el);
    return el.shadowRoot.innerHTML;
  };
  const room = { id: "r", name: "R", points: [[1, 1], [3, 1], [3, 3], [1, 3]] };
  for (const floors of [[], [{ id: "g", name: "", rooms: [room], openings: [] }]]) {
    const html = draw({ ...building, floors });
    assert.match(html, /class="osm-guide"/);
    // Under the rooms.
    assert.ok(html.indexOf("osm-guide") < html.indexOf('class="walls"'));
    assert.match(html, /OpenStreetMap contributors<\/a>/);
    assert.match(html, /rotate\(30deg\)/);
  }
  assert.doesNotMatch(draw({ settings: {}, floors: [] }), /osm-/);
  assert.equal(outlineLegend({ floors: [] }), "");
  assert.deepEqual(guideFloors([], { floors: [] }), []);
  // The floor is framed for it, through the layers' own hook, under the rooms
  // and over a picture.
  assert.equal(DRAWN_LAYERS.indexOf(osmLayer), 1);
  assert.deepEqual(osmLayer.points({ _plan: { building } }, { id: "aod-osm" }), box(8, 6));
});

test("the guide is on every floor, at the same place, plain or edited", () => {
  const room = (id, outdoor) => ({ id, name: id, outdoor, points: [[1, 1], [3, 1], [3, 3], [1, 3]] });
  const floors = [
    { id: "up", elevation: 2.5, rooms: [room("u")], openings: [] },
    { id: "ground", elevation: 0, rooms: [room("g")], openings: [] },
    { id: "garden", elevation: -1, rooms: [room("y", true)], openings: [] },
  ];
  const draw = (outlines, selected) => {
    const el = {
      _plan: { areas: [], floors: [], building: { ...building, floors } },
      _outlines: outlines,
      _outlineRoom: selected,
      _frames: {},
      _live: new Map(),
      shadowRoot: { querySelector: () => null, querySelectorAll: () => [] },
      _fit() {},
    };
    renderDrawn(el);
    const sections = el.shadowRoot.innerHTML.split('<section class="floor" ').slice(1);
    return { guided: sections.map((s) => s.includes("osm-guide")), frames: el._frames };
  };
  const plain = draw(false, null);
  assert.deepEqual(plain.guided, [true, true, true]);
  // Every floor is framed to take it.
  assert.ok(plain.frames.up.width >= 8 * 72);
  const picked = draw(true, "u");
  assert.deepEqual(picked.guided, [true, true, true]);
  // Picking a room doesn't reframe its floor.
  assert.equal(picked.frames.up.width, draw(true, null).frames.up.width);
});

test("one panel for as long as the plan is edited, given each new outline", () => {
  const slot = { appended: 0, append(child) {
    this.appended += 1;
    child.parentNode = this;
  } };
  globalThis.document = { createElement: () => ({}) };
  const panel = { _content: { querySelector: () => slot }, _hass: 1, _plan: { data: { building } } };
  mountOutline(panel);
  const first = panel._osm;
  panel._plan.data = { building: { floors: [] } };
  mountOutline(panel);
  assert.equal(panel._osm, first);
  assert.equal(slot.appended, 1);
  assert.equal(first.outline, null);
});

test("the panel is offered to admins editing AOD's own plan only", () => {
  const Panel = defined.get("area-occupancy-panel");
  const render = ({ admin = true, outlines = true, source = "aod" }) => {
    const panel = Object.create(Panel.prototype);
    panel._hass = { user: { is_admin: admin } };
    panel._plan = { outlines, data: { source, drawn: true, areas: [], building: { floors: [] } } };
    return panel._renderPlan();
  };
  assert.match(render({}), /data-osm-slot/);
  for (const not of [{ admin: false }, { outlines: false }, { source: "neonplan" }]) assert.doesNotMatch(render(not), /data-osm-slot/, JSON.stringify(not));
});

const FORGET = { type: "area_occupancy/floor_plan/osm_forget" };
const escapeKey = { key: "Escape", preventDefault() {} };
/** What a dropped connection rejects a pending call with. */
const LOST = { type: "result", success: false, error: { code: 3, message: "Connection lost" } };

/** An element with one kind of call held until the test answers it. */
function held(type) {
  const calls = {};
  const made = element((m) => (m.type.endsWith(type) ? new Promise((resolve, reject) => Object.assign(calls, { resolve, reject })) : {}));
  return { ...made, calls };
}

test("an outline alone makes the plan the drawn one, so Done keeps it on show", () => {
  const plan = { source: "aod", areas: [{ area_id: "a" }], rooms: { a: [0, 0, 300, 300] }, building: { floors: [] } };
  assert.equal(isDrawn(plan), false);
  assert.equal(isDrawn({ ...plan, building: { floors: [], osm_outline: building.osm_outline } }), true);
});

test("Agree pressed twice makes one map", async () => {
  serve();
  const { el, press } = element();
  press("open");
  press("agree");
  press("agree");
  await settle();
  assert.equal(el.shadowRoot.mapslot.children.length, 1);
});

test("after Cancel, Escape or leaving the page, a late token draws and asks nothing", async () => {
  const ways = {
    cancel: ({ press }) => press("close"),
    escape: ({ el }) => el.listeners.keydown(escapeKey),
    "left out": ({ el }) => ((el.isConnected = false), el.disconnectedCallback()),
  };
  for (const [name, leave] of Object.entries(ways)) {
    const world = serve();
    let answer;
    const made = element();
    const token = new Promise((resolve) => (answer = resolve));
    made.el.hass = { ...made.el._hass, callWS: () => token };
    await made.agree();
    const map = made.el._map;
    leave(made);
    await settle();
    answer({ token: "late" });
    await settle();
    // A resize, or a tile failing, afterwards.
    map.draw();
    map._failed({ style: {} });
    await settle();
    assert.deepEqual([map.el.parts[".tiles"].children.length, world.asked], [0, []], name);
    assert.equal(made.el._view, "closed", name);
    assert.equal(made.el._map, null, name);
  }
});

test("a token fetched anew after Cancel reloads no tile", async () => {
  serve();
  const made = element();
  await made.agree();
  const map = made.el._map;
  const image = map.el.parts[".tiles"].children[0];
  const before = image.src;
  let answer;
  map._getToken = () => new Promise((resolve) => (answer = resolve));
  map._failed(image);
  made.press("close");
  answer({ token: "late" });
  await settle();
  assert.equal(image.src, before);
});

test("a redraw of the card keeps the map; leaving during a save lets it finish", async () => {
  serve();
  const made = held("osm_save");
  await made.agree();
  const map = made.el._map;
  // Moved: out and straight back in.
  made.el.isConnected = true;
  made.el.disconnectedCallback();
  await settle();
  assert.equal(made.el._map, map);
  made.press("use");
  made.el.isConnected = false;
  made.el.disconnectedCallback();
  await settle();
  assert.equal(made.el._map, null);
  made.calls.reject({ code: "not_loaded" });
  await settle();
  assert.equal(made.el._view, "closed");
  assert.match(made.html(), /still loading/);
});

test("remove is asked about first, and sends only when confirmed", async () => {
  const { el, press, html } = element();
  el.outline = { points: box(8, 6) };
  press("remove");
  assert.match(html(), /role="alertdialog"/);
  assert.match(html(), /Getting it back means finding your house on the map again\./);
  press("keep");
  // Where focus is sent: the safe answer, then back to what asked.
  const focused = [];
  const render = el._render.bind(el);
  el._render = (focus) => render(focused.push(focus) && focus);
  press("remove");
  el.listeners.keydown(escapeKey);
  assert.deepEqual(focused, ['[data-osm="keep"]', '[data-osm="remove"]']);
  assert.doesNotMatch(html(), /alertdialog/);
  await settle();
  assert.equal(el.calls.length, 0);
  press("remove");
  press("remove-go");
  press("remove-go");
  await settle();
  assert.deepEqual(el.calls, [{ type: "area_occupancy/floor_plan/osm_remove" }]);
});

test("while the outline is being saved, nothing cancels or changes it", async () => {
  serve();
  const { el, press, agree, html } = held("osm_save");
  await agree();
  press("use");
  // The save's own redraw, as a new `hass` or plan would cause.
  el._render();
  assert.match(html(), /data-osm="use" disabled/);
  assert.match(html(), /data-osm="close" disabled/);
  el.listeners.keydown(escapeKey);
  press("close");
  const chosen = el._found;
  el._map._pick(...placeAt(75, 0));
  await settle();
  assert.equal(el._found, chosen);
  assert.equal(el.calls.length, 1);
});

test("a failed save keeps the choice, and the server's words are escaped", async () => {
  serve();
  const { el, press, agree, html } = element((m) => {
    if (m.type.endsWith("osm_save")) throw { code: "odd", message: "<img src=x onerror=1>" };
    return {};
  });
  await agree();
  press("use");
  await settle();
  assert.deepEqual(el.events, ["osm-changed"]);
  assert.match(html(), /&lt;img/);
  assert.doesNotMatch(html(), /<img/);
  assert.match(html(), /data-osm="use">/);
});

test("removing what has already gone says it's removed", async () => {
  const { el, press, html, said } = element(() => {
    throw { code: "not_found", message: "The plan has no outline" };
  });
  el.outline = { points: box(8, 6) };
  press("remove");
  press("remove-go");
  await settle();
  assert.equal(said(), "The outline has been removed.");
  assert.doesNotMatch(html(), /ha-alert|lookup/);
});

test("a connection lost mid-save says it may be saved, and fetches once back", async () => {
  serve();
  const { el, press, agree, said, calls } = held("osm_save");
  const ready = new Set();
  el.hass = { ...el._hass, connection: { addEventListener: (_, fn) => ready.add(fn), removeEventListener: (_, fn) => ready.delete(fn) } };
  el.isConnected = true;
  await agree();
  press("use");
  calls.reject(LOST);
  await settle();
  assert.match(said(), /may have been saved/);
  assert.equal(el.events, undefined);
  [...ready].forEach((fn) => fn());
  assert.deepEqual(el.events, ["osm-changed"]);
  assert.equal(ready.size, 0);
});

test("under NeonPlan's plan, a held position can be removed and nothing else", () => {
  const Panel = defined.get("area-occupancy-panel");
  const render = ({ admin = true, held = true }) => {
    const panel = Object.create(Panel.prototype);
    panel._hass = { user: { is_admin: admin } };
    panel._plan = { data: { source: "neonplan", location_held: held, areas: [], building: { floors: [] } } };
    return panel._renderPlan();
  };
  assert.match(render({}), /data-osm-slot/);
  assert.doesNotMatch(render({ held: false }), /data-osm-slot/);
  assert.doesNotMatch(render({ admin: false }), /data-osm-slot/);
  const { el, html } = element();
  el.removeOnly = true;
  assert.match(html(), /still holds your home's position/);
  assert.match(html(), /data-osm="remove"/);
  assert.doesNotMatch(html(), /data-osm="open"/);
  // The panel tells the one element which it is.
  const slot = { append() {} };
  const panel = { _content: { querySelector: () => slot }, _osm: { parentNode: slot }, _plan: { data: { source: "neonplan" } } };
  mountOutline(panel);
  assert.equal(panel._osm.removeOnly, true);
});

test("the page fetches the plan again when the outline changes", () => {
  const Panel = defined.get("area-occupancy-panel");
  const listeners = {};
  // Any node the frame asks for: it takes listeners and attributes.
  const node = () => ({ dataset: {}, style: {}, classList: { add() {}, toggle() {} }, setAttribute() {}, append() {}, appendChild() {}, addEventListener() {}, querySelector: () => node(), querySelectorAll: () => [] });
  const content = { ...node(), addEventListener: (type, fn) => (listeners[type] = fn) };
  globalThis.document = { createElement: () => node(), addEventListener() {} };
  globalThis.getComputedStyle = () => ({ direction: "ltr" });
  let fetched = 0;
  const panel = Object.create(Panel.prototype);
  Object.assign(panel, {
    shadowRoot: { querySelector: (s) => (s === ".content" ? content : node()), append() {}, appendChild() {}, addEventListener() {} },
    _plan: {},
    _open: new Set(),
    _fetchPlan: () => (fetched += 1),
  });
  panel._renderFrame();
  listeners["osm-changed"]();
  assert.equal(fetched, 1);
  assert.equal(panel._plan.revision, 1);
});

test("the guide takes no presses, is hidden from readers, and the panel keeps its distance", () => {
  const styles = readFileSync(new URL(`${panelDir}/floor-plan-styles.js`, import.meta.url), "utf8");
  assert.match(styles, /\.drawn \.osm-guide \{[^}]*pointer-events: none;/);
  const svg = osmLayer.svg({ _plan: { building } }, { floor: { id: "aod-osm", rooms: [] }, origin: { x: 0, z: 0 } });
  assert.match(svg, /aria-hidden="true"/);
  const { el, press } = element();
  assert.match(el.shadowRoot.innerHTML, /:host \{[^}]*margin-block-start/);
  press("open");
  assert.match(el.shadowRoot.body.innerHTML, /Agree and show the map/);
});

test("moving the outline is offered beside removing it", () => {
  serve();
  const { el, html, press } = element();
  el.outline = { points: box(8, 6) };
  assert.match(html(), /data-osm="move">Move the outline<\/ha-button><ha-button[^>]*data-osm="remove"/);
  const sent = [];
  el.dispatchEvent = (event) => sent.push(event.type);
  press("move");
  assert.deepEqual(sent, ["osm-move"]);
  el.removeOnly = true;
  assert.doesNotMatch(html(), /data-osm="move"/);
});

test("moves go one at a time, and a refused or lost one shows what's stored", async () => {
  const Panel = defined.get("area-occupancy-panel");
  const calls = [];
  const listeners = [];
  const said = [];
  let fetched = 0;
  const panel = Object.assign(Object.create(Panel.prototype), {
    _plan: {},
    _hass: {
      callWS: (message) => new Promise((resolve, reject) => calls.push({ message, resolve, reject })),
      connection: { addEventListener: (type, fn) => listeners.push([type, fn]), removeEventListener: () => listeners.pop() },
    },
    _planElement: () => ({ outlineRefused: (text, seq) => said.push([seq, text]) }),
    _fetchPlan: () => (fetched += 1),
  });
  const first = panel._moveOsmOutline({ seq: 1, points: box(8, 6), dx: 1, dz: 0, turns: 0 });
  const second = panel._moveOsmOutline({ seq: 2, points: box(8, 6), dx: 0, dz: 1, turns: 0 });
  await settle();
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].message, { type: "area_occupancy/floor_plan/osm_move", points: box(8, 6), dx: 1, dz: 0, turns: 0 });
  calls[0].reject({ code: "conflict", message: "The outline has changed since" });
  await first;
  await settle();
  // Not until the last is in; then the server's own plan.
  assert.deepEqual([calls.length, fetched], [2, 0]);
  assert.deepEqual(said, [[1, "The outline has changed since"]]);
  calls[1].resolve({});
  await second;
  assert.equal(fetched, 1);
  assert.equal(listeners.length, 0);
  // The reply lost with the connection: asked again once it's back.
  const lost = panel._moveOsmOutline({ seq: 3, points: box(8, 6), dx: 1, dz: 0, turns: 0 });
  await settle();
  calls[2].reject({ error: { code: 3 } });
  await lost;
  assert.equal(listeners.length, 1);
  const before = fetched;
  listeners[0][1]();
  assert.deepEqual([fetched, listeners.length], [before + 1, 0]);
});

test("another tool's plan is named: where it's from, where to edit it, and a refusal", () => {
  const Panel = defined.get("area-occupancy-panel");
  for (const [source, name] of [["neonplan", "NeonPlan 3D"], ["nextfloor", "NextFloor"]]) {
    const panel = Object.create(Panel.prototype);
    panel._hass = { user: { is_admin: true } };
    const suggestion = { kind: "remove", key: "a|b", areas: ["a", "b"] };
    panel._plan = { data: { source, areas: [], building: { floors: [] }, neighbour_suggestions: [suggestion] } };
    const html = panel._renderPlan();
    assert.ok(html.includes(`To change the plan, edit it in ${name}.`));
    assert.ok(html.includes(`add it in ${name} instead`));
    assert.doesNotMatch(html, /data-plan-action="(outlines|devices|arrange)"/);
    const refused = { code: "read_only", message: `The floor plan comes from ${name}` };
    assert.equal(problem(refused), `The floor plan comes from ${name}, so it can't take an outline here.`);
  }
});

test("the drawn plan says which tool it is from, to scale", () => {
  for (const [source, says] of [["neonplan", "From NeonPlan 3D, to scale"], ["nextfloor", "From NextFloor, to scale"], ["aod", ">To scale<"]]) {
    const el = {
      _plan: { source, areas: [], floors: [], building: { settings: {}, floors: [] } },
      _outlines: false,
      _frames: {},
      _live: new Map(),
      shadowRoot: { querySelector: () => null, querySelectorAll: () => [] },
      _fit() {},
    };
    renderDrawn(el);
    assert.ok(el.shadowRoot.innerHTML.includes(says), says);
  }
});
