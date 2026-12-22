// The sketch's doors kept on the drawn plan as guesses (#1013): where the page
// says they are, what counts as drawn, and how they're shown and kept.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const panel = "../../custom_components/area_occupancy/frontend/panel";
const { savedDoors, sketchDoor } = await import(`${panel}/floor-layout.js`);
const { isDrawn, placeOpenings } = await import(`${panel}/plan-geometry.js`);
const { openingsLayer, assumedLegend, openingLegend } = await import(`${panel}/floor-plan-openings.js`);
const { openingBar, openingEditLayer } = await import(`${panel}/floor-plan-opening-edit.js`);
const { drawnEvent } = await import(`${panel}/floor-plan-drawn.js`);
const { renderSketch } = await import(`${panel}/floor-plan-sketch.js`);

const room = (area_id, neighbours = [], purpose = "social") => ({ area_id, neighbours, purpose });
// Not anyone's home: a hall beside a lounge, a study below the lounge.
const FLOORS = [{ rooms: [room("hall", ["lounge"], "passageway"), room("lounge"), room("study")] }];
const SAVED = { lounge: [0, 0, 400, 300], hall: [400, 0, 150, 300], study: [0, 300, 400, 300] };

test("the sketch's doors are where its walls are shared, in the smaller room", () => {
  assert.deepEqual(savedDoors(FLOORS, SAVED, 0.1), [{ areas: ["hall", "lounge"], x: 4, z: 1.5, width: 0.8 }]);
  const wide = { ...SAVED, hall: [400, 0, 500, 300] };
  assert.deepEqual(savedDoors(FLOORS, wide, 0.1)[0].areas, ["lounge", "hall"]);
  // A wall only just long enough: the door is as narrow as the sketch drew it.
  const short = { ...SAVED, hall: [400, 0, 150, 85] };
  assert.equal(savedDoors(FLOORS, short, 0.1)[0].width, 0.75);
  assert.deepEqual(savedDoors(FLOORS, { ...SAVED, hall: [400, 0, 150, 70] }, 0.1), []);
  // Neighbours either way round; a settled pair and two gardens get none.
  const both = [{ rooms: [room("hall"), room("lounge", ["hall", "study"]), room("study")] }];
  assert.equal(savedDoors(both, SAVED, 0.1).length, 2);
  assert.equal(savedDoors(both, SAVED, 0.1, [["hall", "lounge"]]).length, 1);
  const outside = [{ rooms: both[0].rooms.map((r) => ({ ...r, purpose: "garden" })) }];
  assert.deepEqual(savedDoors(outside, SAVED, 0.1), []);
  const wall = { from: 0, to: 3 };
  assert.equal(sketchDoor(both[0].rooms, "hall", "lounge", wall), true);
  assert.equal(sketchDoor(both[0].rooms, "lounge", "hall", wall, [["hall", "lounge"]]), false);
});

const square = (x) => [[x, 0], [x + 3, 0], [x + 3, 3], [x, 3]];
const DOOR = { id: "o1", room_id: "hall", edge: 3, offset: 1.5, width: 0.8, type: "door" };
const floor = (opening) => ({
  id: "f",
  rooms: [
    { id: "lounge", area_id: "lounge", name: "Lounge", points: square(0) },
    { id: "hall", area_id: "hall", name: "Hall", points: square(3) },
  ],
  openings: [opening],
});
const PLAN = (opening) => ({
  source: "aod",
  areas: [{ area_id: "lounge" }, { area_id: "hall", area_name: "Hall" }],
  rooms: { lounge: [0, 0, 300, 300], hall: [300, 0, 300, 300] },
  building: { floors: [floor(opening)] },
});

test("a guessed door alone leaves the plan a sketch", () => {
  assert.equal(isDrawn(PLAN({ ...DOOR, assumed: true })), false);
  assert.equal(isDrawn(PLAN(DOOR)), true);
});

const draw = (opening, editing = false) => openingsLayer.svg({}, { floor: floor(opening), px: (p) => p, wall: 0.24, editing });

test("a guessed door is marked, named and in the key", () => {
  const svg = draw({ ...DOOR, assumed: true });
  assert.match(svg, /class="opening o-door assumed"/);
  assert.match(svg, /<title>Assumed door, Hall<\/title>/);
  assert.doesNotMatch(draw(DOOR), /assumed|Assumed/i);
  assert.match(assumedLegend([floor({ ...DOOR, assumed: true })], 0.24), />Assumed door</);
  assert.equal(assumedLegend([floor(DOOR)], 0.24), "");
  const view = { floor: floor({ ...DOOR, assumed: true }), px: (p) => p, wall: 0.24, editing: true };
  assert.match(openingEditLayer.svg({}, view), /aria-label="Assumed door, Hall, 0.80 m wide"/);
  assert.equal(placeOpenings(floor(DOOR), 0.24)[0].assumed, false);
});

const editor = (opening) => {
  const el = {
    sent: [],
    _plan: PLAN(opening),
    _outlines: true,
    _opening: "o1",
    _openingDraft: null,
    _saveSeq: 0,
    _renderDrawn() {},
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    shadowRoot: { querySelector: () => null },
  };
  return el;
};

test("its editor says where it came from, and Keep makes it real", () => {
  const el = editor({ ...DOOR, assumed: true });
  const bar = openingBar(el);
  assert.match(bar, /Assumed from your neighbour settings when the plan was made/);
  assert.match(bar, /aria-label="Assumed door in Hall"/);
  assert.match(bar, /data-opening-action="keep">Keep this door</);
  assert.doesNotMatch(openingBar(editor(DOOR)), /Assumed|Keep this door/);
  const keep = { dataset: { openingAction: "keep" } };
  drawnEvent(el, "click", { target: { closest: (s) => (s === "[data-opening-action]" ? keep : null) }, preventDefault() {} });
  assert.deepEqual(el.sent.map(([type, d]) => [type, d.opening]), [["opening-save", { id: "o1" }]]);
  // Drawn as theirs before the reply is back.
  assert.equal(el._openingDraft.assumed, false);
});

test("the key's 'No sensor reading' is for a real door that says nothing", () => {
  const sensed = { ...DOOR, contact: "binary_sensor.d" };
  const guess = { ...DOOR, id: "g", assumed: true };
  const key = (openings, state) => openingLegend({ floors: [{ openings }] }, { "binary_sensor.d": { state } });
  assert.doesNotMatch(key([sensed, guess], "off"), /No sensor reading/);
  assert.match(key([sensed, guess], "unavailable"), /No sensor reading/);
  assert.match(key([sensed, DOOR], "off"), /No sensor reading/);
});

test("the sketch draws no door where a person has settled one", () => {
  const draw = (decided) => {
    const el = {
      _plan: {
        floors: [],
        areas: [
          { area_id: "hall", area_name: "Hall", purpose: "passageway", neighbours: ["lounge"], floor_id: null },
          { area_id: "lounge", area_name: "Lounge", purpose: "social", neighbours: ["hall"], floor_id: null },
        ],
        rooms: {},
        decided_doors: decided,
      },
      _origin: {},
      _walls: {},
      _fit() {},
      _update() {},
      shadowRoot: {},
    };
    renderSketch(el);
    return el.shadowRoot.innerHTML.match(/<line class="door"/g)?.length ?? 0;
  };
  assert.equal(draw(undefined), 1);
  assert.equal(draw([["hall", "lounge"]]), 0);
});

test("Auto arrange says it forgets the doors deleted", async () => {
  globalThis.CSSStyleSheet ??= class {
    replaceSync() {}
  };
  globalThis.HTMLElement ??= class {};
  const defined = new Map();
  globalThis.customElements = { get: (n) => defined.get(n), define: (n, t) => defined.set(n, t), whenDefined: () => new Promise(() => {}) };
  globalThis.window = globalThis;
  window.customCards = [];
  await import(`${panel}/area-occupancy-panel.js`);
  const losses = (data) => Object.assign(Object.create(defined.get("area-occupancy-panel").prototype), { _plan: { data } })._arrangeLosses();
  assert.equal(losses({}), "");
  assert.match(losses({ decided_doors: [["hall", "lounge"]] }), /^your choice of which assumed doors to leave out$/);
  assert.equal(
    losses({ rooms: { hall: [0, 0, 1, 1], lounge: [0, 0, 1, 1] }, measured: ["hall"], decided_doors: [["hall", "lounge"]] }),
    "1 measurement, the saved places of 2 rooms and your choice of which assumed doors to leave out"
  );
});
