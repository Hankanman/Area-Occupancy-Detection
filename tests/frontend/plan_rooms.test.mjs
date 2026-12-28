// Any area, rooms of none and outdoor rooms on the drawn plan (#932): how
// they are drawn, and what each control asks to save.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const panel = "../../custom_components/area_occupancy/frontend/panel";
const { drawnFloors, isDrawn, placeOpenings, contains } = await import(`${panel}/plan-geometry.js`);
const { floorChoices, defaultFloor, addArea, addNamed, goesWith } = await import(`${panel}/room-edit.js`);
const { DRAWN_LAYERS, drawnEvent, renderDrawn } = await import(`${panel}/floor-plan-drawn.js`);
const { addSection, roomControls } = await import(`${panel}/floor-plan-rooms.js`);
const { keptFloors } = await import(`${panel}/floor-plan-editing.js`);
const { outlineBar, saveRoom } = await import(`${panel}/floor-plan-outline.js`);

const square = (x, z, size = 3) => [[x, z], [x + size, z], [x + size, z + size], [x, z + size]];

const PLAN = () => ({
  source: "aod",
  areas: [
    { area_id: "lounge", area_name: "Lounge", floor_id: "ground" },
    { area_id: "study", area_name: "Study", floor_id: null },
  ],
  floors: [{ floor_id: "ground", name: "Ground Floor", level: 0 }],
  other_areas: [
    { area_id: "garden", area_name: "Garden", floor_id: null, floor_name: null },
    { area_id: "attic", area_name: "Attic", floor_id: "loft", floor_name: "Loft" },
  ],
  rooms: {},
  building: {
    floors: [
      { id: "cellar", ha_floor: "cellar", name: "Cellar", elevation: -2.5, rooms: [{ id: "wine", area_id: null, name: "Wine", points: square(0, 0) }], openings: [] },
      {
        id: "ground",
        ha_floor: "ground",
        name: "Ground",
        elevation: 0,
        rooms: [
          { id: "lounge", area_id: "lounge", name: "Lounge", points: square(0, 0), measured: true },
          { id: "lounge-2", area_id: "lounge", name: "Lounge", points: square(3, 0) },
          { id: "room", area_id: null, name: "Cupboard", points: square(6, 0) },
          { id: "hall", area_id: "hallway", name: "Hallway", points: square(9, 0) },
          { id: "lawn", area_id: "lawn", name: "Lawn", points: square(20, 0), outdoor: true },
        ],
        openings: [
          { id: "d", room_id: "room", edge: 0, offset: 1, width: 0.8, type: "door" },
          { id: "w", room_id: "room", edge: 1, offset: 1, width: 1, type: "window" },
          { id: "o", room_id: "hall", edge: 0, offset: 1, width: 0.8, type: "door" },
        ],
      },
    ],
  },
});

const element = (more = {}) => {
  const inputs = {};
  const el = {
    sent: [],
    inputs,
    _plan: PLAN(),
    _outlines: true,
    _outlineRoom: null,
    _outlinePoints: null,
    _removing: null,
    _addName: "",
    _addFloor: null,
    _areaFloor: null,
    _saveSeq: 0,
    _floorOf: new Map(),
    _labels: new Map(),
    _renderDrawn() {},
    dispatchEvent: (e) => el.sent.push([e.type, e.detail]),
    shadowRoot: { querySelector: (s) => inputs[s] ?? null },
    ...more,
  };
  return el;
};
const on = (selector, node) => ({ target: { closest: (s) => (s === selector ? node : null), matches: () => false }, preventDefault() {} });
const click = (el, data, value) => drawnEvent(el, "click", on(`[data-${data}]`, { dataset: { [data.replace(/-(\w)/g, (_, c) => c.toUpperCase())]: value } }));
const field = (name, more) => ({ getAttribute: () => name, ...more });
const change = (el, name, more) => drawnEvent(el, "change", on('[name="outdoor"], [name="area-floor"], [name="add-floor"], [name="room-name"]', field(name, more)));
const sentRoom = (el) => el.sent.at(-1)[1];

test("outdoor rooms are drawn first, their names clear of the house over them", () => {
  const [floor] = drawnFloors(
    { floors: [{ id: "g", rooms: [{ id: "house", points: square(2, 2, 6) }, { id: "lawn", points: square(0, 0, 10), outdoor: true }] }] },
    []
  );
  assert.deepEqual(floor.rooms.map((r) => [r.id, r.outdoor]), [["lawn", true], ["house", false]]);
  assert.equal(contains(square(2, 2, 6), ...floor.rooms[0].label), false);
});

test("ground says what it is, and goes by its own name (#1068)", () => {
  const ground = (id, name, kind, area_id = "garden") => ({ id, name, area_id, points: square(0, 0), outdoor: true, ground: kind });
  const garden = { area_id: "garden", area_name: "Garden" };
  const rooms = [
    ground("a", "Patio", "terrace"),
    ground("b", "Lawn", "lawn"), // only its kind: the area's name says more
    { ...ground("c", "Old name", "x\" onload"), ground: undefined }, // AOD's own plan
    ground("d", "Drive", "x\" onload"), // a kind nobody knows
  ];
  const [floor] = drawnFloors({ floors: [{ id: "g", rooms }] }, [garden], []);
  const of = new Map(floor.rooms.map((r) => [r.id, [r.name, r.ground]]));
  assert.deepEqual([...of.entries()].sort(), [
    ["a", ["Patio", "terrace"]],
    ["b", ["Garden", "lawn"]],
    ["c", ["Garden", null]],
    ["d", ["Drive", null]],
  ]);
});

test("tracked ground keeps its colour through live updates, and says both names (#1068)", () => {
  const rooms = [{ id: "p", name: "Patio", area_id: "garden", points: square(0, 0), outdoor: true, ground: "terrace" }];
  const [floor] = drawnFloors({ floors: [{ id: "g", rooms }] }, [{ area_id: "garden", area_name: "Garden" }], []);
  const el = { _floorOf: new Map(), _labels: new Map(), _live: new Map([["garden", { probability: 0.2, occupied: false }]]) };
  const view = { floor, origin: { x: 0, y: 0 }, px: ([x, z]) => [x * 72, z * 72], editing: false };
  const svg = DRAWN_LAYERS.map((layer) => (/class="ground"/.test(layer.svg?.toString() ?? "") ? layer.svg(el, view) : "")).join("");
  assert.match(svg, /class="room outdoor g-terrace"[^>]*data-area-name="Garden"[^>]*data-ground="terrace" data-name="Patio"/);
  const set = {};
  const node = {
    dataset: { areaId: "garden", areaName: "Garden", outdoor: "true", ground: "terrace", name: "Patio" },
    classList: { contains: () => true },
    setAttribute: (k, v) => (set[k] = v),
    querySelector: () => null,
  };
  el.shadowRoot = { querySelectorAll: (q) => (q.startsWith(".room[data-area-id]") ? [node] : []) };
  DRAWN_LAYERS.find((layer) => layer.update?.name === "updateRooms").update(el);
  assert.match(set.class, /^room outdoor g-terrace s-/);
  assert.match(set["aria-label"], /^Patio, Garden: .*20%$/);
});

test("the ground layer draws outdoor rooms; walls and the house leave them out", () => {
  const el = element();
  const floors = drawnFloors(el._plan.building, el._plan.areas);
  const floor = floors.find((f) => f.id === "ground");
  const view = { floor, px: (p) => p, origin: { x: 0, z: 0 }, wall: 0.24, editing: false };
  const [ground, walls, rooms] = DRAWN_LAYERS.slice(2, 5).map((layer) => layer.svg(el, view));
  assert.match(ground, /untracked outdoor[\s\S]*Lawn/);
  assert.doesNotMatch(rooms, /Lawn/);
  const indoors = { ...floor, rooms: floor.rooms.filter((r) => !r.outdoor) };
  assert.ok(indoors.rooms.length < floor.rooms.length);
  assert.equal(walls, DRAWN_LAYERS[3].svg(el, { ...view, floor: indoors }));
  assert.match(walls, /<path /);
  // Not edited: an untracked room can't be picked or opened, and says nothing.
  assert.doesNotMatch(ground + rooms, /data-room-id/);
  const hall = rooms.slice(rooms.indexOf('aria-label="Hallway"'));
  assert.doesNotMatch(hall, /class="detail"|data-area-id|tabindex/);
  const editing = DRAWN_LAYERS[4].svg(el, { ...view, editing: true });
  for (const id of ["lounge", "lounge-2", "room", "hall"]) assert.match(editing, new RegExp(`data-room-id="${id}"`));
});

test("a door leads indoors before it leads to the garden under the house", () => {
  const floor = {
    rooms: [
      { id: "lawn", points: square(-5, -5, 20), outdoor: true },
      { id: "a", points: square(0, 0) },
      { id: "b", points: square(3.2, 0) },
    ],
    openings: [{ id: "d", room_id: "a", edge: 1, offset: 1.5, width: 0.8, type: "door" }],
  };
  assert.equal(placeOpenings(floor, 0.24)[0].beyond, "b");
  floor.openings[0].edge = 0;
  assert.equal(placeOpenings(floor, 0.24)[0].beyond, "lawn");
});

test("a removed area keeps the plan drawn, as the server says", () => {
  const plan = { areas: [{ area_id: "a" }], rooms: { a: [0, 0, 300, 300] }, building: { floors: [{ rooms: [{ id: "a", area_id: "a", points: square(0, 0) }] }] } };
  assert.equal(isDrawn(plan), false);
  assert.equal(isDrawn({ ...plan, areas_removed: true }), true);
});

test("new rooms can go on the plan's floors and HA's, the lowest above ground first", () => {
  const plan = PLAN();
  plan.building.floors.push({ id: "aod-home", ha_floor: null, name: "Home", elevation: 0, rooms: [] });
  const choices = floorChoices(plan);
  assert.deepEqual(choices.map((c) => [c.id, c.name]), [["cellar", "Cellar"], ["ground", "Ground Floor"], ["loft", "Loft"]]);
  assert.equal(defaultFloor(choices), "ground");
  const bare = floorChoices({ building: { floors: [] } });
  assert.deepEqual([bare.length, bare[0].id], [1, "aod-home"]);
});

test("a new room lands right of every room on its floor", () => {
  const plan = PLAN();
  const lawnRight = 23.5;
  // No HA floor: the floor chosen is sent, and the room placed on it.
  assert.deepEqual(addArea(plan, plan.other_areas[0], "ground"), {
    area_id: "garden",
    floor_id: "ground",
    points: square(lawnRight, 0),
    measured: false,
    add: true,
  });
  // Its own HA floor: none is sent.
  const own = addArea(plan, { area_id: "x", floor_id: "cellar" }, "ground");
  assert.deepEqual([own.floor_id, own.points], [undefined, square(3.5, 0)]);
  assert.deepEqual(addArea(plan, plan.other_areas[1], "ground").points, square(0, 0));
  assert.deepEqual(addNamed(plan, "  Shed ", "cellar"), { name: "Shed", floor_id: "cellar", points: square(3.5, 0), measured: false, add: true });
  assert.equal(addNamed(plan, "   ", "cellar"), null);
});

test("what goes with a room is counted in words", () => {
  const [, ground] = PLAN().building.floors;
  assert.equal(goesWith(ground, "room"), "1 door and 1 window");
  assert.equal(goesWith(ground, "lounge"), "");
});

test("the add section offers AOD areas, other areas and a named room", () => {
  const html = addSection(element());
  assert.match(html, /Add to the plan:[\s\S]*data-add-room="study"[\s\S]*Other areas:[\s\S]*data-add-room="garden"[\s\S]*Another room:/);
  assert.doesNotMatch(html, /data-add-room="lounge"/);
  assert.match(html, /name="area-floor"[\s\S]*value="ground" selected/);
  const none = element();
  none._plan.other_areas = [];
  none._plan.areas = none._plan.areas.slice(0, 1);
  assert.doesNotMatch(addSection(none), /Other areas|area-floor|Add to the plan:/);
});

test("adding from each list asks for the right room", () => {
  const el = element();
  click(el, "add-room", "study");
  assert.deepEqual([el.sent.at(-1)[0], sentRoom(el).area_id, sentRoom(el).floor_id, sentRoom(el).room_id], ["outline-save", "study", "ground", undefined]);
  change(el, "area-floor", { value: "cellar" });
  el._plan = { ...el._plan };
  click(el, "add-room", "garden");
  assert.deepEqual([sentRoom(el).area_id, sentRoom(el).floor_id], ["garden", "cellar"]);
  el.inputs['input[name="add-name"]'] = { value: "Shed" };
  change(el, "add-floor", { value: "loft" });
  el._plan = { ...el._plan };
  click(el, "add-named", "");
  assert.deepEqual([sentRoom(el).name, sentRoom(el).floor_id, sentRoom(el).area_id], ["Shed", "loft", undefined]);
  // No name, nothing asked.
  const before = el.sent.length;
  el._plan = { ...el._plan };
  el.inputs['input[name="add-name"]'] = { value: " " };
  click(el, "add-named", "");
  assert.equal(el.sent.length, before);
  assert.match(el._note, /name/);
});

test("any room's switch and rename save it by its id, keeping measured", () => {
  const el = element({ _outlineRoom: "lounge" });
  change(el, "outdoor", { checked: true });
  assert.deepEqual(sentRoom(el), { room_id: "lounge", points: square(0, 0), measured: true, outdoor: true, seq: sentRoom(el).seq });
  // A second change before the reply doesn't undo the first.
  assert.match(roomControls(el), /name="outdoor" checked/);
  change(el, "outdoor", { checked: false });
  assert.deepEqual([sentRoom(el).outdoor, sentRoom(el).measured], [false, true]);

  const cupboard = element({ _outlineRoom: "room" });
  assert.match(roomControls(cupboard), /name="room-name"[^>]*value="Cupboard"/);
  assert.doesNotMatch(roomControls(element({ _outlineRoom: "lounge-2" })), /room-name/);
  cupboard.inputs['input[name="room-name"]'] = { value: " Larder " };
  click(cupboard, "room-action", "rename");
  assert.deepEqual([sentRoom(cupboard).room_id, sentRoom(cupboard).name, sentRoom(cupboard).measured, "area_id" in sentRoom(cupboard)], ["room", "Larder", false, false]);
});

test("changes on their way add up, for each room on its own", () => {
  const el = element({ _outlineRoom: "room" });
  saveRoom(el, square(6, 0), { name: "Pantry" });
  saveRoom(el, square(6, 5));
  el._outlineRoom = "hall";
  saveRoom(el, square(9, 5), { outdoor: true });
  // The second save replaces the first, so it holds the new name too.
  const { seq, ...second } = el.sent[1][1];
  assert.ok(seq > el.sent[0][1].seq);
  assert.deepEqual(second, { room_id: "room", points: square(6, 5), measured: false, name: "Pantry" });
  const rooms = Object.fromEntries(keptFloors(el)[1].rooms.map((r) => [r.id, r]));
  assert.deepEqual([rooms.room.name, rooms.room.points, "seq" in rooms.room], ["Pantry", square(6, 5), false]);
  assert.deepEqual([rooms.hall.outdoor, rooms.hall.points], [true, square(9, 5)]);
  assert.deepEqual(rooms.lounge, el._plan.building.floors[1].rooms[0]);
});

test("removing says what goes with the room, and only the answer removes it", () => {
  const el = element({ _outlineRoom: "room" });
  click(el, "room-action", "ask-remove");
  assert.match(roomControls(el), /Remove Cupboard from the plan\? 1 door and 1 window will go with it\./);
  assert.deepEqual(el.sent, []);
  drawnEvent(el, "key", { key: "Escape", target: { closest: () => null }, preventDefault() {} });
  assert.deepEqual([el._removing, el._outlineRoom, el.sent], [null, "room", []]);
  click(el, "room-action", "ask-remove");
  click(el, "room-action", "keep");
  assert.deepEqual([el._removing, el.sent], [null, []]);
  click(el, "room-action", "ask-remove");
  click(el, "room-action", "remove");
  assert.deepEqual(el.sent, [["room-delete", { room_id: "room", seq: el._saveSeq }]]);
  assert.equal(el._outlineRoom, null);
  // An AOD area's room says it stays tracked.
  const aod = element({ _outlineRoom: "lounge", _removing: "lounge" });
  assert.match(roomControls(aod), /no doors or windows\. Area Occupancy still tracks/);
});

test("an outdoor room is offered no doors, and nothing edits while not editing", () => {
  const el = element({ _outlineRoom: "lawn", _outlineWall: 0, _outlineCorner: null });
  assert.doesNotMatch(outlineBar(el, "<i data-add></i>"), /data-add>/);
  assert.match(outlineBar(element({ _outlineRoom: "hall", _outlineWall: 0, _outlineCorner: null }), "<i data-add></i>"), /data-add>/);
  const viewing = element({ _outlines: false });
  assert.equal(click(viewing, "add-room", "study"), false);
  assert.equal(change(viewing, "outdoor", { checked: true }), false);
  assert.deepEqual(viewing.sent, []);
});

test("the whole plan renders, editing and not, with its legend", () => {
  for (const editing of [false, true]) {
    const el = element({ _outlines: editing, _live: new Map(), _frames: {}, _outlineWall: null, _outlineCorner: null, _fit() {} });
    el.shadowRoot = { querySelector: () => null, querySelectorAll: () => [], innerHTML: "" };
    renderDrawn(el);
    const html = el.shadowRoot.innerHTML;
    assert.match(html, /class="ground"[\s\S]*class="walls"/);
    assert.match(html, /k-outdoor"><\/i>Outdoor/);
    assert.equal(html.includes("Another room:"), editing);
  }
  const indoors = element({ _outlines: false, _live: new Map(), _frames: {}, _fit() {} });
  indoors._plan.building.floors[1].rooms = indoors._plan.building.floors[1].rooms.filter((r) => !r.outdoor);
  indoors.shadowRoot = { querySelector: () => null, querySelectorAll: () => [], innerHTML: "" };
  renderDrawn(indoors);
  assert.doesNotMatch(indoors.shadowRoot.innerHTML, /k-outdoor/);
});

test("a control that can't take focus yet doesn't stop the save", () => {
  const el = element({ _outlineRoom: "lounge", _live: new Map(), _frames: {}, _outlineWall: null, _outlineCorner: null, _fit() {} });
  globalThis.requestAnimationFrame ??= () => 0;
  const late = { focus() { throw new TypeError("no input yet"); }, addEventListener() {} };
  el.shadowRoot = { querySelector: (s) => (s === '[name="outdoor"]' ? late : null), querySelectorAll: () => [], contains: () => false, innerHTML: "" };
  el._renderDrawn = () => renderDrawn(el);
  change(el, "outdoor", { checked: true });
  assert.equal(sentRoom(el).outdoor, true);
});

test("a door onto open ground cuts the whole wall, a room under it or not", () => {
  const room = { id: "a", points: square(0, 0) };
  const door = { id: "d", room_id: "a", edge: 0, offset: 1.5, width: 0.8, type: "door" };
  // A lawn under the house, as NeonPlan has it, and one a gap away.
  for (const lawn of [square(-5, -5, 20), [[-5, -5], [8, -5], [8, -0.05], [-5, -0.05]]]) {
    const [placed] = placeOpenings({ rooms: [{ id: "lawn", points: lawn, outdoor: true }, room], openings: [door] }, 0.24);
    assert.deepEqual([placed.beyond, placed.depth], ["lawn", 0.24]);
  }
});

test("overlapping outdoor areas are drawn largest first, names clear of what's over them", () => {
  const [floor] = drawnFloors(
    { floors: [{ id: "g", rooms: [
      { id: "terrace", points: square(3, 3, 4), outdoor: true },
      { id: "house", points: square(20, 0, 20) },
      { id: "lawn", points: square(0, 0, 10), outdoor: true },
    ] }] },
    []
  );
  assert.deepEqual(floor.rooms.map((r) => r.id), ["lawn", "terrace", "house"]);
  assert.equal(contains(square(3, 3, 4), ...floor.rooms[0].label), false);
});

test("a garden or drive added by its chip comes in outdoors", () => {
  const plan = PLAN();
  for (const purpose of ["garden", "driveway"]) assert.equal(addArea(plan, { area_id: "x", purpose }, "ground").outdoor, true);
  assert.equal("outdoor" in addArea(plan, { area_id: "x", purpose: "social" }, "ground"), false);
});

test("a new room clears one that has only just been moved", () => {
  const el = element({ _outlineRoom: "hall" });
  saveRoom(el, square(40, 0));
  click(el, "add-room", "study");
  assert.ok(Math.min(...el.sent[1][1].points.map((p) => p[0])) > 43);
});

test("a second add waits for the first, so both don't take one spot", () => {
  const el = element();
  click(el, "add-room", "study");
  click(el, "add-room", "garden");
  el.inputs['input[name="add-name"]'] = { value: "Shed" };
  click(el, "add-named", "");
  assert.equal(el.sent.length, 1);
  assert.match(addSection(el), /aria-disabled="true"/);
  el._plan = { ...el._plan }; // the plan as saved arrives
  assert.doesNotMatch(addSection(el), /aria-disabled/);
  click(el, "add-room", "garden");
  assert.equal(el.sent.length, 2);
});

test("a new room's name is kept as it's typed, not only when left", () => {
  const el = element();
  assert.equal(drawnEvent(el, "input", on('[name="add-name"]', field("add-name", { value: "Pant" }))), true);
  assert.equal(el._addName, "Pant");
});

test("names are escaped in the confirm, the rename box and the chips", () => {
  const nasty = `"><img src=x>`;
  const el = element({ _outlineRoom: "room" });
  el._plan.building.floors[1].rooms[2].name = nasty;
  el._plan.other_areas[0].area_name = nasty;
  assert.doesNotMatch(roomControls(el), /<img/);
  el._removing = "room";
  assert.doesNotMatch(roomControls(el), /<img/);
  assert.doesNotMatch(addSection(el), /<img/);
});

test("garage doors are counted apart from doors", () => {
  const floor = { openings: [{ room_id: "g", type: "garage" }, { room_id: "g", type: "door" }] };
  assert.equal(goesWith(floor, "g"), "1 door and 1 garage door");
});

/** A drawn element whose shadow root knows what's in its markup, and what has focus. */
function rendered(more = {}) {
  const el = element({ _live: new Map(), _frames: {}, _outlineWall: null, _outlineCorner: null, _fit() {}, ...more });
  const nodes = new Map();
  const has = (html, selector) => {
    if (selector === ".editor") return html.includes('class="editor');
    const attrs = [...selector.matchAll(/\[([\w-]+)(?:="([^"]*)")?\]/g)];
    return attrs.every(([, name, value]) => html.includes(value === undefined ? name : `${name}="${value}"`));
  };
  const root = {
    innerHTML: "",
    activeElement: null,
    querySelectorAll: () => [],
    contains: () => true,
    querySelector(selector) {
      if (el.inputs[selector]) return el.inputs[selector];
      if (!has(root.innerHTML, selector)) return null;
      if (!nodes.has(selector)) nodes.set(selector, { selector, focus() { root.activeElement = this; } });
      return nodes.get(selector);
    },
  };
  el.shadowRoot = root;
  el._renderDrawn = () => {
    // A redraw drops whatever had the focus.
    const had = root.activeElement;
    renderDrawn(el);
    if (root.activeElement === had && !el.inputs[had?.selector]) root.activeElement = null;
  };
  el.focused = () => root.activeElement?.selector ?? null;
  return el;
}
/** Redraw, with `node` holding the focus beforehand. */
const redraw = (el, node) => {
  el.shadowRoot.activeElement = node ?? null;
  renderDrawn(el);
};
const focusNow = (el) => {
  el._renderDrawn = () => {
    el.shadowRoot.activeElement = null;
    renderDrawn(el);
  };
  return el;
};

test("focus goes somewhere sensible after each answer", () => {
  const removed = focusNow(rendered({ _outlineRoom: "room", _removing: "room" }));
  click(removed, "room-action", "remove");
  assert.equal(removed.focused(), ".editor");

  const asking = focusNow(rendered({ _outlineRoom: "room" }));
  click(asking, "room-action", "ask-remove");
  assert.equal(asking.focused(), '[data-room-action="keep"]');
  click(asking, "room-action", "keep");
  assert.equal(asking.focused(), '[data-room-action="ask-remove"]');

  const blank = focusNow(rendered({ _outlineRoom: "room" }));
  blank.inputs['input[name="room-name"]'] = null;
  blank.shadowRoot.querySelector = ((find) => (s) => (s === 'input[name="room-name"]' && !blank.asked ? ((blank.asked = true), { value: "  " }) : find(s)))(blank.shadowRoot.querySelector);
  click(blank, "room-action", "rename");
  assert.deepEqual([blank.sent, blank.focused()], [[], 'input[name="room-name"]']);
  assert.match(blank._note, /name/);

  const added = focusNow(rendered());
  click(added, "add-room", "study");
  assert.equal(added.focused(), '[data-add-room="study"]');
});

test("focus whose control has gone falls back to the bar", () => {
  const el = rendered({ _outlineRoom: null, _focusAfter: '[name="outdoor"]' });
  redraw(el);
  assert.equal(el.focused(), ".editor");
});

test("a chip or a room button keeps the focus through a redraw", () => {
  for (const [dataset, selector] of [
    [{ addRoom: "study" }, '[data-add-room="study"]'],
    [{ addNamed: "" }, "[data-add-named]"],
    [{ roomAction: "ask-remove" }, '[data-room-action="ask-remove"]'],
  ]) {
    const el = rendered({ _outlineRoom: "room" });
    redraw(el, { dataset, closest: () => null, getAttribute: () => null });
    assert.equal(el.focused(), selector);
  }
});

test("a name being typed is kept through a redraw", () => {
  for (const [name, more] of [["room-name", { _outlineRoom: "room" }], ["add-name", {}]]) {
    const el = rendered(more);
    const input = { name, value: "Pant", defaultValue: "", selector: `input[name="${name}"]`, focus() { el.shadowRoot.activeElement = this; } };
    el.inputs[`input[name="${name}"]`] = { ...input, value: "" };
    redraw(el, input);
    assert.equal(el.inputs[`input[name="${name}"]`].value, "Pant");
  }
});

test("focus still owed when its control goes lands on the bar", () => {
  globalThis.requestAnimationFrame = () => 0;
  const el = rendered({ _outlineRoom: "room", _focusAfter: '[name="outdoor"]' });
  // Not rendered yet: it throws, and the plan is drawn again before it can.
  const find = el.shadowRoot.querySelector.bind(el.shadowRoot);
  el.shadowRoot.querySelector = (s) => (s === '[name="outdoor"]' && el._outlineRoom ? { focus() { throw new TypeError(); } } : find(s));
  redraw(el);
  redraw(el);
  el._outlineRoom = null; // the room has gone from the plan
  redraw(el);
  assert.equal(el.focused(), ".editor");
});
