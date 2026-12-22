// A floor's picture (frontend/panel/picture-geometry.js and
// floor-plan-picture.js, #941).
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (s) => String(s) };
globalThis.CustomEvent ??= class {
  constructor(type, init) {
    Object.assign(this, { type }, init);
  }
};
const geometry = await import(`${PANEL}/picture-geometry.js`);
const { pictureEditLayer: edit, pictureLayer } = await import(`${PANEL}/floor-plan-picture.js`);
const { drawnFloors, isDrawn } = await import(`${PANEL}/plan-geometry.js`);
const { corners, rotatedTo, scaledTo, startingPlace, straightened, toPicture, toPlan } = geometry;

const near = (a, b, tolerance = 1e-9) => {
  assert.equal(a.length, b.length);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= tolerance, `${a} != ${b}`));
};
const PICTURE = { x: 2, z: 1, scale: 0.01, rotation: 0 };

test("a picture's pixels and the plan's metres go both ways, turned or not", () => {
  near(toPlan(PICTURE, [100, 200]), [3, 3]);
  // Turned a quarter, clockwise on screen (z runs down).
  near(toPlan({ ...PICTURE, rotation: 90 }, [100, 0]), [2, 2]);
  const turned = { ...PICTURE, rotation: 33 };
  near(toPicture(turned, toPlan(turned, [123, 45])), [123, 45]);
  near(corners(PICTURE, 100, 200)[2], [3, 3]);
});

test("the scale comes from a measured length, the first point staying put", () => {
  const turned = { ...PICTURE, rotation: 4 };
  const [a, b] = [[100, 100], [400, 500]]; // 500 px apart
  const scaled = scaledTo(turned, a, b, 6);
  assert.equal(scaled.scale, 0.012);
  near(toPlan(scaled, a), toPlan(turned, a));
  const length = Math.hypot(...toPlan(scaled, b).map((v, i) => v - toPlan(scaled, a)[i]));
  assert.ok(Math.abs(length - 6) < 1e-9);
  assert.equal(scaledTo(turned, a, a, 6), null);
  assert.equal(scaledTo(turned, a, b, 0), null);
});

test("turning keeps the place it turns about", () => {
  const turned = rotatedTo(PICTURE, -10, [200, 100]);
  assert.equal(turned.rotation, 350);
  near(toPlan(turned, [200, 100]), toPlan(PICTURE, [200, 100]));
});

test("straightening makes a picked line level or upright by the smallest turn", () => {
  // A wall drawn 5° off level on the picture, pressed right to left.
  const [a, b] = [[500, 100 + Math.tan((5 * Math.PI) / 180) * 400], [100, 100]];
  for (const [upright, rotation, along] of [[false, 355, 1], [true, 85, 0]]) {
    const turned = straightened(PICTURE, a, b, upright);
    assert.ok(Math.abs(turned.rotation - rotation) < 1e-9, String(turned.rotation));
    assert.ok(Math.abs(toPlan(turned, a)[along] - toPlan(turned, b)[along]) < 1e-9);
  }
});

test("a new picture starts over the floor's rooms, as wide as they are", () => {
  assert.deepEqual(startingPlace([[1, 2], [9, 2], [9, 5]], 800), { x: 1, z: 2, scale: 0.01 });
  assert.deepEqual(startingPlace([], 1000), { x: 0, z: 0, scale: 0.01 });
});

const STORED = { media_content_id: "media-source://media_source/local/x.png", ...PICTURE, opacity: 0.5 };
const room = { id: "r", area_id: "a", name: "A", points: [[0, 0], [4, 0], [4, 3]] };

test("a floor with a picture draws the plan, hidden or not rooms aside", () => {
  const plan = (image) => ({
    source: "aod",
    areas: [{ area_id: "a" }],
    rooms: { a: [0, 0, 400, 300] },
    building: { floors: [{ id: "g", rooms: [room], ...(image ? { plan_image: image } : {}) }] },
  });
  assert.equal(isDrawn(plan()), false);
  assert.equal(isDrawn(plan(STORED)), true);
  assert.equal(isDrawn(plan({ ...STORED, hidden: true })), false);
  // A floor whose rooms are all gone still shows its picture.
  const bare = drawnFloors({ floors: [{ id: "g", plan_image: STORED }] }, []);
  assert.deepEqual([bare.length, bare[0].rooms, bare[0].picture], [1, [], STORED]);
});

/** The element as the layers see it, drawn at 72 px a metre from the corner. */
const element = (pic = {}) => {
  const listeners = {};
  const el = {
    listeners,
    sent: [],
    drawn: 0,
    _outlines: true,
    _pic: pic,
    _frames: { g: { x: 0, z: 0, width: 720, height: 720 } },
    _plan: { source: "aod", areas: [], building: { floors: [{ id: "g", rooms: [room], plan_image: STORED }] } },
    _hass: { callWS: (message) => Promise.resolve(el.sent.push(message)) },
    _renderDrawn: () => (el.drawn += 1),
    dispatchEvent: (e) => e.detail.send(),
    setPointerCapture() {},
    addEventListener: (type, fn) => (listeners[type] = fn),
    removeEventListener: (type) => delete listeners[type],
    shadowRoot: { querySelector: () => ({ dataset: { width: 720 }, getBoundingClientRect: () => ({ left: 0, top: 0, width: 720 }) }) },
  };
  return el;
};
const node = (dataset = {}) => {
  const attributes = {};
  return { dataset, attributes, setAttribute: (k, v) => (attributes[k] = v) };
};
const press = (found, x, y) => ({
  clientX: x, clientY: y, button: 0, pointerId: 1, preventDefault() {},
  target: { closest: (s) => found[s] ?? null },
});

test("dragging the picture moves only what's held, and saves once let go", () => {
  const el = element({ open: "g", mode: "move" });
  const moving = node();
  edit.pointerdown(el, press({ ".o-picture.moving": moving }, 100, 100));
  el.listeners.pointermove(press({}, 172, 244));
  assert.equal(el.drawn, 0);
  assert.match(moving.attributes.transform, /translate\(72 144\)/);
  el.listeners.pointerup(press({}, 172, 244));
  assert.deepEqual(el.sent, [{ type: "area_occupancy/floor_plan/set_image", floor_id: "g", x: 3, z: 3, scale: 0.01, rotation: 0 }]);
  assert.deepEqual(el._pic.draft.changes.x, 3);
});

test("a cancelled drag of the picture saves nothing", () => {
  const el = element({ open: "g", mode: "move" });
  edit.pointerdown(el, press({ ".o-picture.moving": node() }, 100, 100));
  el.listeners.pointermove(press({}, 300, 300));
  el.listeners.pointercancel();
  assert.deepEqual([el.sent, el._pic.draft, el._dragging], [[], undefined, false]);
});

test("a press picks a point on the picture; a third is ignored", () => {
  const el = element({ open: "g", mode: "scale", points: [] });
  const on = { ".o-picture.picking": node() };
  // The press itself is left alone, so the page can still be scrolled.
  assert.equal(edit.pointerdown(el, press({ ".picture-edit, .picture-panel": node(), ...on }, 216, 144)), true);
  assert.deepEqual(el.listeners, {});
  for (const x of [216, 432, 500]) edit.click(el, press(on, x, 144));
  near(el._pic.points.flat(), [100, 100, 400, 100], 1e-6);
});

test("a saved room keeps its press: the picture's layers leave the rest alone", () => {
  assert.equal(edit.pointerdown(element({}), press({}, 0, 0)), false);
  const el = element({ open: "g" });
  el._outlines = false;
  assert.equal(edit.click(el, press({}, 0, 0)), false);
  assert.equal(edit.title(el, { id: "g" }), "");
  assert.equal(edit.below(el, { id: "g" }), "");
});

test("the frame takes in the whole picture while the plan is edited", () => {
  const floor = { id: "g", rooms: [room] };
  const viewing = element({});
  viewing._outlines = false;
  assert.deepEqual(edit.points(viewing, floor), []);
  // With no rooms, something must frame the floor, loaded or not.
  assert.equal(edit.points(viewing, { id: "g", rooms: [] }).length, 2);
  // Edited, but its size not known yet: nothing to take in until it is.
  assert.deepEqual(edit.points(element({}), floor), []);
  assert.equal(pictureLayer.svg(element({ draft: { floor: "g", changes: { hidden: true } } }), { floor: { id: "g" }, origin: {} }), "");
});

/** An element whose picture's address and size are known. */
async function loadedElement(pic = {}) {
  globalThis.Image = class {
    naturalWidth = 1000;
    naturalHeight = 500;
    set src(_url) {
      this.onload();
    }
  };
  const el = element(pic);
  el._hass.callWS = async (message) => (message.type === "media_source/resolve_media" ? { url: "/x" } : el.sent.push(message));
  el.shadowRoot.querySelectorAll = () => [];
  pictureLayer.states(el);
  await new Promise((done) => setTimeout(done));
  return el;
}

test("the frame takes in all of a loaded picture, but only while editing", async () => {
  const el = await loadedElement();
  const floor = { id: "g", rooms: [room] };
  near(edit.points(el, floor).flat(), [2, 1, 12, 1, 12, 6, 2, 6]);
  el._outlines = false;
  assert.deepEqual(edit.points(el, floor), []);
});

test("a typed length may use a comma, and must be a possible one", async () => {
  const el = await loadedElement({ open: "g", mode: "scale" });
  const type = (value) => {
    Object.assign(el._pic, { mode: "scale", points: [[0, 0], [500, 0]] });
    el.shadowRoot.querySelector = () => ({ value });
    edit.click(el, press({ "[data-pic-action]": node({ picAction: "apply", floorId: "g" }) }, 0, 0));
  };
  type("0.05");
  type("2000");
  assert.deepEqual(el.sent, []);
  assert.match(el._note, /0\.1 m to 1000 m/);
  type("6,5");
  assert.equal(el.sent[0].scale, 0.013);
});

/** Choose a file, and give back what the upload did. */
async function choose(file) {
  const el = element({ open: "g" });
  const posted = [];
  let outcome;
  el.dispatchEvent = (e) => (outcome = e.detail.send());
  el._hass.fetchWithAuth = async (url, init) => (posted.push({ url, init }), { ok: true });
  const input = { name: "picture-file", dataset: { floorId: "g" }, files: [file] };
  edit.change(el, press({ ".picture-panel input": input }, 0, 0));
  const error = await outcome.then(
    () => null,
    (e) => e.message
  );
  return { posted, error };
}

test("a PDF is refused with what to do instead, and nothing is sent", async () => {
  const { posted, error } = await choose({ type: "application/pdf" });
  assert.match(error, /screenshot/);
  assert.deepEqual(posted, []);
  assert.match((await choose({ type: "image/svg+xml" })).error, /PNG, JPEG and WebP/);
});

test("a large photo is shrunk before it's sent", async () => {
  const canvas = { getContext: () => ({ fillRect() {}, drawImage() {} }), toBlob: (done) => done({ size: 1 }) };
  globalThis.createImageBitmap = async () => ({ width: 8000, height: 6000 });
  globalThis.document = { createElement: () => canvas };
  const { posted, error } = await choose({ type: "image/jpeg" });
  delete globalThis.document;
  assert.equal(error, null);
  assert.deepEqual([canvas.width, canvas.height], [4096, 3072]);
  assert.match(posted[0].url, /floor_id=g&x=0&z=0&scale=0\.0009765625$/);
});

test("a finger on what's dragged doesn't scroll the page", async () => {
  const listeners = {};
  globalThis.HTMLElement ??= class {
    attachShadow() {
      this.shadowRoot = { addEventListener: (type, fn) => (listeners[type] = fn), querySelector: () => null, querySelectorAll: () => [] };
      return this.shadowRoot;
    }
    addEventListener() {}
  };
  globalThis.CSSStyleSheet ??= class {
    replaceSync() {}
  };
  const defined = new Map();
  globalThis.customElements ??= { get: (n) => defined.get(n), define: (n, c) => defined.set(n, c), whenDefined: () => new Promise(() => {}) };
  globalThis.ResizeObserver ??= class {
    observe() {}
  };
  await import(`${PANEL}/floor-plan.js`);
  const el = new (defined.get("aod-floor-plan"))();
  el._outlines = true;
  const held = (handle) => {
    let stopped = false;
    listeners.touchstart({ target: { closest: (s) => (s.split(", ").includes(handle) ? {} : null) }, preventDefault: () => (stopped = true) });
    return stopped;
  };
  assert.deepEqual([held(".o-picture.moving"), held(".o-point"), held(".o-picture.picking")], [true, true, false]);
});

test("a small photo is drawn afresh too, so where it was taken stays behind", async () => {
  const redrawn = { size: 1, type: "image/jpeg" };
  const drawn = [];
  const canvas = { getContext: () => ({ fillRect() {}, drawImage: (...args) => drawn.push(args) }), toBlob: (done) => done(redrawn) };
  globalThis.createImageBitmap = async () => ({ width: 40, height: 30 });
  globalThis.document = { createElement: () => canvas };
  const file = { type: "image/jpeg", size: 700 };
  const { posted } = await choose(file);
  delete globalThis.document;
  assert.equal(drawn.length, 1);
  assert.equal(posted[0].init.body, redrawn);
  assert.notEqual(posted[0].init.body, file);
});

test("a floor with no room offers a picture, even on a home with nothing drawn", () => {
  const el = element({});
  el._plan = { source: "aod", areas: [], floors: [], building: { floors: [] } };
  const offered = (drawn = []) => [...edit.foot(el, drawn).matchAll(/data-floor-id="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(offered(), ["aod-home"]);
  el._hass.floors = { up: { floor_id: "up", name: "Upstairs" }, down: { floor_id: "down", name: "Downstairs" } };
  assert.deepEqual(offered(), ["up", "down"]);
  // Drawn under its plan id, the HA floor isn't offered again.
  el._plan.building.floors = [{ id: "g", ha_floor: "down", rooms: [room] }];
  assert.deepEqual(offered([{ id: "g" }]), ["up"]);
  el._pic.open = "up";
  assert.match(edit.foot(el, [{ id: "g" }]), /name="picture-file"/);
  el._outlines = false;
  assert.equal(edit.foot(el, []), "");
});

test("a refusal shows among the picture's own controls", () => {
  const el = element({ open: "g" });
  el._note = "Couldn't save <that>";
  assert.match(edit.below(el, { id: "g" }), /class="picture-note">Couldn&#39;t save &lt;that&gt;<|class="picture-note">Couldn't save &lt;that&gt;</);
});
