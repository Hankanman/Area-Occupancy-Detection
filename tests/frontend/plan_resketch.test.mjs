// Putting a floor's rooms back to the sketch (#930): where they go, what is
// sent, what is left alone, and what the question says is lost.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.ResizeObserver ??= class {
  disconnect() {}
};
globalThis.HTMLElement = class {
  attachShadow() {
    this.shadowRoot = { addEventListener() {}, querySelector: () => null, querySelectorAll: () => [] };
    return this.shadowRoot;
  }
};
let Plan = null;
globalThis.customElements = { get: () => undefined, define: (name, cls) => name === "aod-floor-plan" && (Plan = cls) };

const panel = "../../custom_components/area_occupancy/frontend/panel";
await import(`${panel}/floor-plan.js`);
const { floorControls, resetRooms, resketchLayer, resketched, resketchedDoors } = await import(`${panel}/floor-plan-resketch.js`);
const { layoutHome, toSaved } = await import(`${panel}/floor-layout.js`);
const { floorsOf } = await import(`${panel}/floor-plan-sketch.js`);
const { renderDrawn } = await import(`${panel}/floor-plan-drawn.js`);
const { focusedHandle } = await import(`${panel}/floor-plan-outline.js`);
const { goesWith } = await import(`${panel}/room-edit.js`);
const { overlaps } = await import(`${panel}/outline-edit.js`);

const box = (x, z, w = 3, d = 3) => [[x, z], [x + w, z], [x + w, z + d], [x, z + d]];
const area = (id, purpose, neighbours, floor = "ground") => ({ area_id: id, area_name: id, purpose, neighbours, floor_id: floor });
const shift = (points, dx, dz) => points.map(([x, z]) => [Math.round((x + dx) * 100) / 100, Math.round((z + dz) * 100) / 100]);

const AREAS = () => [
  area("hall", "passageway", ["lounge", "kitchen", "study", "landing"]),
  area("lounge", "social", ["hall", "kitchen"]),
  area("kitchen", "food_prep", ["hall", "lounge"]),
  area("study", "working", ["hall"]),
  area("landing", "passageway", ["hall", "bed", "bath"], "first"),
  area("bed", "sleeping", ["landing"], "first"),
  area("bath", "bathroom", ["landing"], "first"),
];
const HA_FLOORS = [
  { floor_id: "first", name: "First", level: 1 },
  { floor_id: "ground", name: "Ground", level: 0 },
];

/** The plan as saved from the Floor plan tab's sketch, untouched. */
function PLAN(areas = AREAS()) {
  const plan = { areas, floors: HA_FLOORS, building: null };
  const saved = toSaved(layoutHome(floorsOf(plan), {}));
  const floors = HA_FLOORS.map((f) => ({ id: f.floor_id, ha_floor: f.floor_id, name: f.name, elevation: f.level * 2.5, openings: [], rooms: [] }));
  for (const a of areas) {
    const [x, y, w, h] = saved[a.area_id].map((v) => v / 100);
    floors.find((f) => f.id === a.floor_id)?.rooms.push({ id: a.area_id, area_id: a.area_id, name: a.area_id, points: shift(box(x, y, w, h), 0, 0) });
  }
  plan.building = { floors: floors.filter((f) => f.rooms.length) };
  return plan;
}
const floor = (plan, id) => plan.building.floors.find((f) => f.id === id);
const room = (plan, id) => plan.building.floors.flatMap((f) => f.rooms).find((r) => r.id === id);
const sketchOf = (plan, id) => Object.fromEntries(floor(plan, id).rooms.map((r) => [r.id, r.points]));
const move = (plan, ids, dx, dz = 0) => ids.forEach((id) => (room(plan, id).points = shift(room(plan, id).points, dx, dz)));
const GROUND = ["hall", "lounge", "kitchen", "study"];

test("re-sketching a floor of an untouched sketch changes nothing", () => {
  const plan = PLAN();
  const before = structuredClone(plan);
  for (const f of plan.building.floors) assert.deepEqual(resketched(plan, f.id), sketchOf(plan, f.id));
  assert.deepEqual(plan, before);
});

test("a room of an area on no HA floor is sketched on the floor it was put on", () => {
  const areas = [...AREAS(), area("den", "relaxing", [], null)];
  const plan = PLAN(areas.map((a) => (a.area_id === "den" ? { ...a, floor_id: "ground" } : a)));
  plan.areas = areas;
  assert.deepEqual(resketched(plan, "ground"), sketchOf(plan, "ground"));
});

test("a stray room comes back to the house, which stays", () => {
  const plan = PLAN();
  const was = sketchOf(plan, "ground");
  move(plan, ["kitchen"], -6);
  assert.deepEqual(resketched(plan, "ground"), was);
});

test("the other floors say where the sketch lies, whatever this floor's rooms did", () => {
  const plan = PLAN();
  const was = sketchOf(plan, "ground");
  move(plan, GROUND, -6); // more rooms than the floor above has
  assert.deepEqual(resketched(plan, "ground"), was);
  // The whole home moved by hand: the floor goes where the rest now is.
  move(plan, ["landing", "bed", "bath"], -6);
  assert.deepEqual(resketched(plan, "ground").lounge, shift(was.lounge, -6, 0));
});

test("with one floor, most rooms' places say, and a stray one doesn't", () => {
  const areas = AREAS().slice(0, 4);
  const plan = PLAN(areas);
  const was = sketchOf(plan, "ground");
  move(plan, GROUND, 10, 4);
  move(plan, ["kitchen"], -6);
  const got = resketched(plan, "ground");
  for (const id of GROUND) assert.deepEqual(got[id], shift(was[id], 10, 4), id);
  // Two rooms, split evenly: the sketch isn't moved to meet either.
  const two = PLAN([area("hall", "passageway", ["lounge"]), area("lounge", "social", ["hall"])]);
  const before = sketchOf(two, "ground");
  for (const by of [-6, 12]) {
    move(two, ["lounge"], by);
    assert.deepEqual(resketched(two, "ground"), before, `${by}`);
  }
});

test("rooms that stay are kept clear of by the smallest shift", () => {
  const plan = PLAN();
  const was = sketchOf(plan, "ground");
  const all = Object.values(was).flat();
  const [minX, maxX, maxZ] = [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0])), Math.max(...all.map((p) => p[1]))];
  // A shed lying 0.4 m into the house from the right, taller than it.
  const shed = { id: "shed", area_id: null, name: "Shed", points: box(maxX - 0.4, -50, 2, 100) };
  floor(plan, "ground").rooms.push(shed, { id: "hall-2", area_id: "hall", name: "Hall", points: box(200, 0) });
  const got = resketched(plan, "ground");
  assert.deepEqual(Object.keys(got).sort(), [...GROUND].sort());
  for (const id of GROUND) assert.deepEqual(got[id], shift(was[id], -0.4, 0), id);
  // Across the front instead, the shortest way out is up the plan.
  shed.points = box(minX - 5, maxZ - 0.3, 100, 2);
  for (const [id, points] of Object.entries(resketched(plan, "ground"))) assert.deepEqual(points, shift(was[id], 0, -0.3), id);
  // Wherever it is, nothing overlaps it.
  for (const [x, z, w, d] of [[2, 2, 2, 2], [-30, 0, 40, 6], [-22, -10, 30, 60], [-40, -40, 100, 100]]) {
    shed.points = box(x, z, w, d);
    for (const p of Object.values(resketched(plan, "ground"))) assert.ok(!overlaps(p, shed.points), `${[x, z, w, d]}`);
  }
});

test("a floor with none of the areas' rooms has nothing to reset", () => {
  const plan = PLAN();
  plan.areas = plan.areas.filter((a) => a.floor_id === "ground");
  assert.deepEqual(resetRooms(plan, "first"), []);
  assert.deepEqual(resketched(plan, "first"), {});
  assert.equal(floorControls({ _plan: plan }, { id: "first" }), "");
});

const element = (more = {}) => {
  const plan = PLAN();
  room(plan, "hall").measured = true;
  floor(plan, "ground").rooms.push({ id: "shed", area_id: null, name: "Shed", points: box(50, 0) });
  floor(plan, "ground").openings = [
    { id: "d", room_id: "hall", type: "door" },
    { id: "p", room_id: "hall", type: "door", style: "passage" },
    { id: "w", room_id: "lounge", type: "window" },
    { id: "s", room_id: "shed", type: "door" },
  ];
  const el = { sent: [], _plan: plan, _outlines: true, _resketch: null, _saveSeq: 0, _kept: new Map(), drawn: 0, _renderDrawn: () => (el.drawn += 1), dispatchEvent: (e) => el.sent.push([e.type, e.detail]), ...more };
  return el;
};
const press = (action, id = "ground") => ({ target: { closest: (s) => (s === "[data-resketch]" ? { dataset: { resketch: action, floorId: id } } : null) } });
const question = (el, id = "ground") => floorControls(el, { id }).replaceAll("&#39;", "'");

test("it asks first, and says what would be lost", () => {
  const el = element();
  assert.match(question(el), /data-resketch="ask"/);
  assert.equal(resketchLayer.click(el, press("ask")), true);
  assert.equal(el.sent.length, 0);
  const asked = question(el);
  // The shed's own door isn't among them, and an opening is no door.
  assert.match(asked, /this floor's 4 rooms back/);
  assert.match(asked, /lose 1 door, 1 opening and 1 window, and 1 room's measurements\./);
  assert.match(asked, /Other rooms on this floor stay/);
  assert.doesNotMatch(asked, /Devices/);
  assert.match(asked, /role="alertdialog"[^>]*aria-describedby="resketch-says"/);
  assert.match(asked, /id="resketch-says"/);
  el._plan.placements = [{ floor_id: "first" }];
  assert.doesNotMatch(question(el), /Devices/);
  el._plan.placements = [{ floor_id: "ground" }];
  assert.match(question(el), /Devices in these rooms move with them\./);
});

test("one room is named, and spoken of as one", () => {
  const el = element({ _resketch: "ground" });
  el._plan.areas = el._plan.areas.filter((a) => a.area_id === "lounge");
  floor(el._plan, "ground").openings = [];
  assert.match(question(el), /Put lounge back .*\? Its shape and place will be lost\./);
  room(el._plan, "lounge").measured = true;
  el._plan.placements = [{ floor_id: "ground" }];
  assert.match(question(el), /You'll lose its measurements\..*Devices in it move with it\./);
});

test("an opening with no door is counted as an opening", () => {
  const openings = [{ room_id: "a", type: "door", style: "passage" }, { room_id: "a", type: "door" }];
  assert.equal(goesWith({ openings }, "a"), "1 door and 1 opening");
});

test("the question's focus goes to Keep, and back to what asked", () => {
  const el = element();
  resketchLayer.click(el, press("ask"));
  assert.equal(el._focusAfter, '[data-resketch="keep"][data-floor-id="ground"]');
  resketchLayer.click(el, press("keep"));
  assert.equal(el._focusAfter, '[data-resketch="ask"][data-floor-id="ground"]');
  assert.deepEqual([el._resketch, el.sent.length], [null, 0]);
  // A redraw keeps the focus on the button it was on.
  const node = { dataset: { resketch: "ask", floorId: "ground" }, closest: () => null };
  assert.equal(focusedHandle({ shadowRoot: { activeElement: node } }), el._focusAfter);
});

test("going ahead sends the floor in one save, with what was counted", () => {
  const el = element({ _resketch: "ground", _outlineRoom: "hall", _opening: "d", _openingDraft: {}, _outlinePoints: box(0, 0) });
  const rooms = resketched(el._plan, "ground");
  resketchLayer.click(el, press("go"));
  const [[type, detail]] = el.sent;
  assert.equal(type, "floor-resketch");
  assert.equal(detail.floor_id, "ground");
  assert.deepEqual(detail.rooms, rooms);
  assert.deepEqual([detail.openings, detail.measured], [["d", "p", "w"], ["hall"]]);
  assert.deepEqual([el._resketch, el._outlineRoom, el._opening, el._outlinePoints], [null, null, null, null]);
  assert.equal(el._focusAfter, '[data-resketch="ask"][data-floor-id="ground"]');
  // Numbered as a save of its own, so only its refusal counts.
  assert.ok(detail.seq > 0 && detail.seq === el._saveSeq);
  el._resketch = "ground";
  resketchLayer.click(el, press("go"));
  assert.ok(el.sent[1][1].seq > detail.seq);
});

test("an opening stored without an id doesn't stop it", () => {
  const el = element();
  floor(el._plan, "ground").openings.push({ room_id: "hall", edge: 1, offset: 1, width: 0.8, type: "door" });
  resketchLayer.click(el, press("go"));
  assert.deepEqual(el.sent[0][1].openings, ["d", "p", "w"]);
});

test("it waits for this page's own saves", () => {
  const el = element({ _kept: new Map([["hall", { seq: 1 }]]) });
  assert.match(question(el), /data-resketch="ask"[^>]* disabled/);
  el._resketch = "ground";
  assert.match(question(el), /data-resketch="go"[^>]* disabled/);
  assert.doesNotMatch(question(el), /data-resketch="keep"[^>]* disabled/);
});

test("Escape keeps the floor; Enter on a button goes no further", () => {
  let stopped = 0;
  const escape = { key: "Escape", target: { closest: () => null }, preventDefault: () => (stopped += 1) };
  const el = element({ _resketch: "ground" });
  assert.equal(resketchLayer.key(el, escape), true);
  assert.deepEqual([el._resketch, stopped, el.sent.length], [null, 1, 0]);
  assert.equal(resketchLayer.key(el, escape), false);
  assert.equal(resketchLayer.key(el, { ...press("go"), key: "Enter" }), true);
  assert.equal(resketchLayer.key(el, { key: "Enter", target: { closest: () => null } }), false);
  const viewing = element({ _outlines: false, _resketch: "ground" });
  assert.equal(resketchLayer.click(viewing, press("go")), false);
  assert.equal(viewing.sent.length, 0);
});

test("the button shows only while the plan is edited", () => {
  const drawn = (editing) => {
    const nodes = { innerHTML: "", activeElement: null, querySelector: () => null, querySelectorAll: () => [] };
    const el = element({ _outlines: editing, shadowRoot: nodes, _frames: {}, _live: new Map(), _fit() {}, _update() {} });
    renderDrawn(el);
    return nodes.innerHTML;
  };
  assert.match(drawn(true), /data-resketch="ask"/);
  assert.doesNotMatch(drawn(false), /data-resketch/);
});

test("switching Edit off closes the question; asking again needs it on", () => {
  const el = new Plan();
  el._render = () => {};
  el.outlines = true;
  el._resketch = "ground";
  el.outlines = false;
  assert.equal(el._resketch, null);
  el._saveSeq = 3;
  el.askAgain("ground", 3);
  assert.equal(el._resketch, null);
  el.outlines = true;
  el.askAgain("ground", 2); // something was done since
  assert.equal(el._resketch, null);
  el.askAgain("ground", 3);
  assert.deepEqual([el._resketch, el._focusAfter], ["ground", '[data-resketch="keep"][data-floor-id="ground"]']);
});

test("the question takes a line of its own under the floor's name", () => {
  const css = readFileSync(new URL(`${panel}/floor-plan-styles.js`, import.meta.url), "utf8");
  const [, rule] = css.match(/\n\.resketch \{([^}]*)\}/);
  assert.match(rule, /flex-basis: 100%/);
  // A widest size would clamp that, and let it sit beside the name.
  assert.doesNotMatch(rule, /max-width/);
});

test("the floor's doors are sketched again with its rooms, and said so", () => {
  const plan = PLAN();
  const rooms = resketched(plan, "ground");
  const doors = resketchedDoors(plan, "ground", rooms);
  const next = new Set(plan.areas.filter((a) => a.floor_id === "ground").map((a) => a.area_id));
  assert.ok(doors.length);
  for (const d of doors) assert.ok(d.areas.every((a) => next.has(a)), d.areas.join());
  // Sent with the floor, deleted ones too: the server leaves those out.
  const el = element({ _resketch: "ground" });
  el._plan.decided_doors = [doors[0].areas];
  resketchLayer.click(el, press("go"));
  assert.deepEqual(el.sent[0][1].doors, resketchedDoors(el._plan, "ground", el.sent[0][1].rooms));
  assert.equal(el.sent[0][1].doors.length, doors.length);
  // A guess isn't counted as lost: it comes again.
  const guessed = element({ _resketch: "ground" });
  floor(guessed._plan, "ground").openings = [{ id: "g", room_id: "hall", type: "door", assumed: true }];
  assert.doesNotMatch(question(guessed), /lose 1 door/);
  assert.match(question(guessed), /assumed doors again, except where you deleted one/);
});
