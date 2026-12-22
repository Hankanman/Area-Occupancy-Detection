// Putting a floor's rooms back to the sketch (#930): what is sent, what is
// left alone, and what the question says is lost.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS ??= { escape: (s) => String(s) };
const panel = "../../custom_components/area_occupancy/frontend/panel";
const { floorControls, resetRooms, resketchLayer, resketched } = await import(`${panel}/floor-plan-resketch.js`);
const { overlaps } = await import(`${panel}/outline-edit.js`);
const { bounds } = await import(`${panel}/plan-geometry.js`);

const box = (x, z, w = 3, d = 3) => [[x, z], [x + w, z], [x + w, z + d], [x, z + d]];
const area = (id, purpose, neighbours, floor = "ground") => ({ area_id: id, area_name: id, purpose, neighbours, floor_id: floor });
const room = (id, points, more = {}) => ({ id, area_id: id, name: id, points, ...more });

const PLAN = (extra = []) => ({
  areas: [
    area("hall", "passageway", ["lounge", "kitchen", "landing"]),
    area("lounge", "social", ["hall", "kitchen"]),
    area("kitchen", "food-prep", ["hall", "lounge"]),
    area("landing", "passageway", ["hall", "bed"], "first"),
    area("bed", "sleeping", ["landing"], "first"),
  ],
  building: {
    floors: [
      {
        id: "g",
        elevation: 0,
        rooms: [room("hall", box(-20, 5), { measured: true }), room("lounge", box(-5, 5)), room("kitchen", box(9, 30)), ...extra],
        openings: [{ id: "d", room_id: "hall", type: "door" }, { id: "w", room_id: "lounge", type: "window" }, { id: "s", room_id: "shed", type: "door" }],
      },
      { id: "f", elevation: 2.5, rooms: [room("landing", box(-20, 5)), room("bed", box(-17, 5))], openings: [] },
    ],
  },
});
const clear = (rooms, kept = []) => {
  const all = [...Object.values(rooms), ...kept];
  return all.every((a, i) => all.every((b, j) => i === j || !overlaps(a, b)));
};
const near = (a, b) => Math.abs(a - b) < 0.011;

test("a floor's tracked rooms are sketched where the floor began", () => {
  const plan = PLAN();
  const before = structuredClone(plan);
  const rooms = resketched(plan, "g");
  assert.deepEqual(plan, before);
  assert.deepEqual(Object.keys(rooms).sort(), ["hall", "kitchen", "lounge"]);
  assert.ok(clear(rooms));
  const b = bounds(Object.values(rooms).flat());
  assert.ok(near(b.minX, -20) && near(b.minZ, 5));
  // Back together: a house, not three rooms far apart.
  const total = Object.values(rooms).reduce((sum, p) => sum + (p[2][0] - p[0][0]) * (p[2][1] - p[0][1]), 0);
  assert.ok(total > 0.95 * (b.maxX - b.minX) * (b.maxZ - b.minZ));
  for (const p of Object.values(rooms).flat(2)) assert.equal(p, Math.round(p * 100) / 100);
  // Sketched again it is the same.
  assert.deepEqual(resketched(plan, "g"), rooms);
});

test("rooms that stay are not sent, and the sketch keeps clear of them", () => {
  for (const [x, z, w, d] of [[-18, 6, 2, 2], [-30, 0, 40, 6], [-22, -10, 3, 60], [-40, -40, 100, 100]]) {
    const shed = { id: "shed", area_id: null, name: "Shed", points: box(x, z, w, d) };
    const second = room("hall-2", box(200, 0), { area_id: "hall" });
    const other = room("gone", box(300, 0), { area_id: "not_aod" });
    const plan = PLAN([shed, second, other]);
    const rooms = resketched(plan, "g");
    assert.deepEqual(Object.keys(rooms).sort(), ["hall", "kitchen", "lounge"]);
    assert.ok(clear(rooms, [shed.points, second.points, other.points]), `${[x, z, w, d]}`);
  }
});

test("a floor with none of the areas' rooms has nothing to reset", () => {
  const plan = PLAN();
  plan.areas = plan.areas.filter((a) => a.floor_id === "ground");
  assert.deepEqual(resetRooms(plan, "f"), []);
  assert.deepEqual(resketched(plan, "f"), {});
  assert.equal(floorControls({ _plan: plan }, { id: "f" }), "");
});

const element = (more = {}) => {
  const el = { sent: [], _plan: PLAN([{ id: "shed", area_id: null, name: "Shed", points: box(50, 0) }]), _outlines: true, _resketch: null, _saveSeq: 0, drawn: 0, _renderDrawn: () => (el.drawn += 1), dispatchEvent: (e) => el.sent.push([e.type, e.detail]), ...more };
  return el;
};
const press = (action, id = "g") => ({ target: { closest: (s) => (s === "[data-resketch]" ? { dataset: { resketch: action, floorId: id } } : null) } });

test("it asks first, and says what would be lost", () => {
  const el = element();
  assert.match(floorControls(el, { id: "g" }), /data-resketch="ask"/);
  assert.equal(resketchLayer.click(el, press("ask")), true);
  assert.equal(el.sent.length, 0);
  assert.match(el._focusAfter, /keep/);
  const asked = floorControls(el, { id: "g" }).replaceAll("&#39;", "'");
  // The shed's own door isn't among them.
  assert.match(asked, /this floor's 3 rooms back/);
  assert.match(asked, /lose 1 door and 1 window, and 1 room's measurements\./);
  assert.match(asked, /Other rooms on it stay/);
  assert.match(floorControls(el, { id: "f" }), /data-resketch="ask"/);
  resketchLayer.click(el, press("keep"));
  assert.equal(el._resketch, null);
  assert.equal(el.sent.length, 0);
});

test("going ahead sends the floor in one save and lets go of the room", () => {
  const el = element({ _resketch: "g", _outlineRoom: "hall", _opening: "d", _openingDraft: {}, _outlinePoints: box(0, 0) });
  resketchLayer.click(el, press("go"));
  const [[type, detail]] = el.sent;
  assert.equal(type, "floor-resketch");
  assert.deepEqual([detail.floor_id, detail.seq], ["g", el._saveSeq]);
  assert.deepEqual(detail.rooms, resketched(el._plan, "g"));
  assert.deepEqual([el._resketch, el._outlineRoom, el._opening, el._outlinePoints], [null, null, null, null]);
});

test("Escape keeps the floor; read-only, nothing is taken", () => {
  let stopped = 0;
  const escape = { key: "Escape", target: { closest: () => null }, preventDefault: () => (stopped += 1) };
  const el = element({ _resketch: "g" });
  assert.equal(resketchLayer.key(el, escape), true);
  assert.deepEqual([el._resketch, stopped, el.sent.length], [null, 1, 0]);
  assert.equal(resketchLayer.key(el, escape), false);
  const viewing = element({ _outlines: false, _resketch: "g" });
  assert.equal(resketchLayer.click(viewing, press("go")), false);
  assert.equal(viewing.sent.length, 0);
});
