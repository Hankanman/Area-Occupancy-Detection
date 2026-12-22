// "Re-sketch this floor" (#930): put one floor's rooms back to the automatic
// sketch. The sums at the top have no DOM; the rest is the button in the
// floor's title and its question, a layer of the drawn plan (DRAWN_LAYERS).

import { isShown } from "./floor-plan-floors.js";
import { layoutHome, savedDoors, toSaved } from "./floor-layout.js";
import { nextSave } from "./floor-plan-outline.js";
import { GAP, PX_PER_M, escape } from "./floor-plan-shared.js";
import { floorsOf } from "./floor-plan-sketch.js";
import { overlaps } from "./outline-edit.js";
import { bounds } from "./plan-geometry.js";
import { goesWith } from "./room-edit.js";

const cm = (m) => Math.round(m * 100) / 100;

/** Each AOD area's first room, by area: the one the sketch would draw. */
function sketchedRooms(plan) {
  const aod = new Set(plan.areas.map((a) => a.area_id));
  const first = new Map();
  for (const floor of plan.building?.floors || []) {
    for (const room of floor.rooms || []) {
      if (aod.has(room.area_id) && !first.has(room.area_id)) first.set(room.area_id, { floor, room });
    }
  }
  return first;
}

/** The rooms re-sketching this floor resets: not untracked ones, nor an area's second. */
export function resetRooms(plan, floorId) {
  return [...sketchedRooms(plan).values()].filter((s) => s.floor.id === floorId).map((s) => s.room);
}

/** The areas by floor, each with a room on the plan on that room's floor. */
function sketchFloors(plan, first) {
  const areas = plan.areas.map((a) => (first.has(a.area_id) ? { ...a, floor_id: first.get(a.area_id).floor.ha_floor } : a));
  return floorsOf({ ...plan, areas });
}

/**
 * The whole home as the Floor plan tab sketches it: {area_id: outline}, in
 * metres, in the sketch's own frame. An area with a room on the plan is
 * sketched on that room's floor.
 */
function sketch(plan, first) {
  const rects = Object.entries(toSaved(layoutHome(sketchFloors(plan, first), {})));
  return Object.fromEntries(
    rects.map(([id, [x, y, w, h]]) => [id, [[x, y], [x + w, y], [x + w, y + h], [x, y + h]].map(([a, b]) => [a / 100, b / 100])])
  );
}

const middle = (points) => {
  const b = bounds(points);
  return [(b.minX + b.maxX) / 2, (b.minZ + b.maxZ) / 2];
};

/** The median; of an even number split in two, the one nearest to not moving. */
function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const [low, high] = [sorted[(sorted.length - 1) >> 1], sorted[sorted.length >> 1]];
  return cm(Math.min(high, Math.max(low, 0)));
}

/**
 * Where the sketch's frame lies in the plan's: the median of how far rooms'
 * middles are from where the sketch has them, so that a stray room doesn't
 * count. The other floors' rooms say, so that floors stay stacked; with none
 * of those, this floor's own.
 */
function anchor(first, drawn, floorId) {
  const found = [...first]
    .filter(([areaId]) => drawn[areaId])
    .map(([areaId, { floor, room }]) => {
      const [was, is] = [middle(drawn[areaId]), middle(room.points)];
      return { here: floor.id === floorId, by: [is[0] - was[0], is[1] - was[1]] };
    });
  const others = found.filter((f) => !f.here);
  return [0, 1].map((axis) => median((others.length ? others : found).map((f) => f.by[axis])));
}

const moved = (rooms, [dx, dz]) => rooms.map(([id, points]) => [id, points.map(([x, z]) => [cm(x + dx), cm(z + dz)])]);

/** The rooms, shifted by as little as takes them off the ones that stay. */
function clearOf(rooms, kept) {
  const free = (there) => !there.some(([, p]) => kept.some((k) => overlaps(p, k.points)));
  if (free(rooms)) return rooms;
  // The least shift leaves a side of one room level with a corner of another,
  // or doesn't move that way at all.
  const shifts = (axis) => {
    const sides = rooms.flatMap(([, p]) => [Math.min(...p.map((c) => c[axis])), Math.max(...p.map((c) => c[axis]))]);
    const to = kept.flatMap((k) => k.points.flatMap((c) => sides.map((side) => Math.round((c[axis] - side) * 1000) / 10)));
    return [...new Set([0, ...to.flatMap((v) => [Math.floor(v) / 100, Math.ceil(v) / 100])])];
  };
  const across = shifts(1);
  const all = shifts(0).flatMap((dx) => across.map((dz) => [dx, dz]));
  for (const by of all.sort((a, b) => Math.hypot(...a) - Math.hypot(...b))) {
    const there = moved(rooms, by);
    if (free(there)) return there;
  }
  return rooms; // the server refuses it, and says why
}

/**
 * The floor's rooms as the sketch draws them: {room_id: outline}, in metres,
 * put where the rest of the plan says the sketch lies, and clear of the rooms
 * that stay.
 */
export function resketched(plan, floorId) {
  const first = sketchedRooms(plan);
  const mine = resetRooms(plan, floorId);
  if (!mine.length) return {};
  const drawn = sketch(plan, first);
  const by = anchor(first, drawn, floorId);
  const resets = new Set(mine.map((r) => r.id));
  const kept = plan.building.floors.find((f) => f.id === floorId).rooms.filter((r) => !resets.has(r.id));
  return Object.fromEntries(clearOf(moved(mine.map((r) => [r.id, drawn[r.area_id]]), by), kept));
}

/**
 * The doors the sketch shows between the rooms re-sketched to `outlines`
 * (resketched). The server leaves out those a person has deleted.
 */
export function resketchedDoors(plan, floorId, outlines) {
  const rects = {};
  for (const { id, area_id: area } of resetRooms(plan, floorId)) {
    const b = bounds(outlines[id]);
    rects[area] = [b.minX, b.minZ, b.maxX - b.minX, b.maxZ - b.minZ].map((v) => v * 100);
  }
  return savedDoors(sketchFloors(plan, sketchedRooms(plan)), rects, GAP / PX_PER_M);
}

/** What re-sketching this floor would lose: its openings, and measured rooms. */
function losses(plan, floorId) {
  const mine = resetRooms(plan, floorId);
  const ids = new Set(mine.map((r) => r.id));
  const floor = plan.building.floors.find((f) => f.id === floorId);
  return {
    mine,
    others: floor.rooms.length - mine.length,
    openings: (floor.openings || []).filter((o) => ids.has(o.room_id)),
    measured: mine.filter((r) => r.measured).map((r) => r.id),
  };
}

/** The floor's own controls, beside its name while the plan is edited. */
export function floorControls(el, floor) {
  const plan = el._plan;
  const mine = resetRooms(plan, floor.id);
  if (!mine.length) return "";
  const id = escape(floor.id);
  // With a change of this page's own still on its way, the plan isn't whole.
  const wait = el._kept?.size ? " disabled" : "";
  if (el._resketch !== floor.id) {
    return `<button type="button" class="floor-action" data-resketch="ask" data-floor-id="${id}"${wait}>Re-sketch this floor</button>`;
  }
  const { others, openings, measured } = losses(plan, floor.id);
  const one = mine.length === 1;
  const n = measured.length;
  // A guess isn't lost: the sketch guesses again.
  const doors = goesWith({ openings: openings.filter((o) => !o.assumed).map((o) => ({ ...o, room_id: "" })) }, "");
  const sizes = one ? "its measurements" : `${n} room${n === 1 ? "'s" : "s'"} measurements`;
  const gone = [doors, n ? sizes : ""].filter(Boolean).join(", and ");
  const name = plan.areas.find((a) => a.area_id === mine[0].area_id)?.area_name;
  const text = [
    `Put ${one ? name : `this floor's ${mine.length} rooms`} back to the automatic sketch?`,
    gone ? `You'll lose ${gone}.` : one ? "Its shape and place will be lost." : "Their shapes and places will be lost.",
    resketchedDoors(plan, floor.id, resketched(plan, floor.id)).length
      ? "Neighbouring rooms get assumed doors again, except where you deleted one."
      : "",
    others ? "Other rooms on this floor stay as they are." : "",
    plan.placements?.some((p) => p.floor_id === floor.id) ? `Devices in ${one ? "it move with it" : "these rooms move with them"}.` : "",
    "This can't be undone.",
  ].filter(Boolean).join(" ");
  return `<div class="resketch" role="alertdialog" aria-label="Re-sketch this floor?" aria-describedby="resketch-says">
      <span id="resketch-says">${escape(text)}</span>
      <button type="button" class="floor-action" data-resketch="go" data-floor-id="${id}"${wait}>Re-sketch</button>
      <button type="button" class="floor-action" data-resketch="keep" data-floor-id="${id}">Keep</button>
    </div>`;
}

function ask(el, floorId, asking) {
  el._resketch = asking ? floorId : null;
  // The safe answer has the focus, and what asked gets it back.
  el._focusAfter = `[data-resketch="${asking ? "keep" : "ask"}"][data-floor-id="${CSS.escape(floorId)}"]`;
  el._renderDrawn();
}

function resketch(el, floorId) {
  const rooms = resketched(el._plan, floorId);
  // What the question counted: the server refuses if there is more by now.
  const { openings, measured } = losses(el._plan, floorId);
  el._resketch = el._outlineRoom = el._outlinePoints = el._removing = null;
  el._outlineCorner = el._outlineWall = el._opening = el._openingDraft = null;
  el._note = "";
  el._focusAfter = `[data-resketch="ask"][data-floor-id="${CSS.escape(floorId)}"]`;
  // Worked out before the redraw, from the plan the rooms came from.
  const doors = resketchedDoors(el._plan, floorId, rooms);
  const seq = nextSave(el);
  el._renderDrawn();
  const detail = { floor_id: floorId, rooms, openings: openings.map((o) => o.id).filter((id) => typeof id === "string"), measured, doors, seq };
  el.dispatchEvent(new CustomEvent("floor-resketch", { detail, bubbles: true, composed: true }));
}

export const resketchLayer = {
  click(el, event) {
    const button = el._outlines && event.target.closest?.("[data-resketch]");
    if (!button) return false;
    const { resketch: action, floorId } = button.dataset;
    if (action === "go") resketch(el, floorId);
    else ask(el, floorId, action === "ask");
    return true;
  },
  key(el, event) {
    if (!el._outlines || el._cancelDrag) return false;
    if (event.key === "Escape" && el._resketch && isShown(el, el._resketch)) {
      event.preventDefault();
      ask(el, el._resketch, false);
      return true;
    }
    // Enter and Space press the button; nothing under it should hear them.
    return Boolean(event.target.closest?.("[data-resketch]"));
  },
};
