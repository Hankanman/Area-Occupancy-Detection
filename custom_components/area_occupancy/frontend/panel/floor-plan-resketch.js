// "Re-sketch this floor" (#930): put one floor's rooms back to the automatic
// sketch. The sums at the top have no DOM; the rest is the button in the
// floor's title and its question, a layer of the drawn plan (DRAWN_LAYERS).

import { layoutHome } from "./floor-layout.js";
import { nextSave } from "./floor-plan-outline.js";
import { escape } from "./floor-plan-shared.js";
import { overlaps } from "./outline-edit.js";
import { bounds } from "./plan-geometry.js";
import { goesWith } from "./room-edit.js";

const cm = (m) => Math.round(m * 100) / 100;
const corners = ({ x, y, w, h }) => [[x, y], [x + w, y], [x + w, y + h], [x, y + h]].map(([a, b]) => [cm(a), cm(b)]);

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

/**
 * The floor's rooms as the sketch would draw them: {room_id: outline}, in
 * metres, starting where they start now. The other floors stay, and are where
 * its stairs are sketched to. Moved as one, by as little as clears them, if
 * they'd lie over a room that stays.
 */
export function resketched(plan, floorId) {
  const first = sketchedRooms(plan);
  const mine = resetRooms(plan, floorId);
  if (!mine.length) return {};
  const at = bounds(mine.flatMap((r) => r.points));
  const areaOf = new Map(plan.areas.map((a) => [a.area_id, a]));
  const saved = {};
  for (const [areaId, { floor, room }] of first) {
    if (floor.id === floorId) continue;
    const b = bounds(room.points);
    saved[areaId] = [b.minX - at.minX, b.minZ - at.minZ, b.maxX - b.minX, b.maxZ - b.minZ].map((v) => v * 100);
  }
  const floors = (plan.building.floors || []).map((f) => ({
    floor_id: f.id,
    level: Number(f.elevation) || 0,
    rooms: [...first.values()].filter((s) => s.floor === f).map((s) => areaOf.get(s.room.area_id)),
  }));
  const rects = layoutHome(floors.filter((f) => f.rooms.length), saved).get(floorId);
  const found = mine.map((r) => [r.id, corners(rects[r.area_id])]);
  const drawn = bounds(found.flatMap(([, p]) => p));
  const moved = (dx, dz) => found.map(([id, p]) => [id, p.map(([x, z]) => [cm(x + dx), cm(z + dz)])]);

  const resets = new Set(mine.map((r) => r.id));
  const kept = plan.building.floors.find((f) => f.id === floorId).rooms.filter((r) => !resets.has(r.id));
  const start = [at.minX - drawn.minX, at.minZ - drawn.minZ];
  const clear = (rooms) => !rooms.some(([, p]) => kept.some((k) => overlaps(p, k.points)));
  const here = moved(...start);
  if (clear(here)) return Object.fromEntries(here);
  // To one side or another of a room that stays: the nearest that clears all.
  const now = bounds(here.flatMap(([, p]) => p));
  const shifts = kept
    .map((k) => bounds(k.points))
    .concat(bounds(kept.flatMap((k) => k.points)))
    .flatMap((k) => [
      [Math.ceil((k.maxX - now.minX) * 100) / 100, 0],
      [Math.floor((k.minX - now.maxX) * 100) / 100, 0],
      [0, Math.ceil((k.maxZ - now.minZ) * 100) / 100],
      [0, Math.floor((k.minZ - now.maxZ) * 100) / 100],
    ])
    .sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
  for (const [dx, dz] of shifts) {
    const there = moved(start[0] + dx, start[1] + dz);
    if (clear(there)) return Object.fromEntries(there);
  }
  return Object.fromEntries(here); // the server refuses it, and says why
}

/** The floor's own controls, beside its name while the plan is edited. */
export function floorControls(el, floor) {
  const plan = el._plan;
  const mine = resetRooms(plan, floor.id);
  if (!mine.length) return "";
  const id = escape(floor.id);
  if (el._resketch !== floor.id) {
    return `<button type="button" class="floor-action" data-resketch="ask" data-floor-id="${id}">Re-sketch this floor</button>`;
  }
  const stored = plan.building.floors.find((f) => f.id === floor.id);
  const ids = new Set(mine.map((r) => r.id));
  const doors = goesWith({ openings: (stored.openings || []).filter((o) => ids.has(o.room_id)).map((o) => ({ ...o, room_id: "" })) }, "");
  const measured = mine.filter((r) => r.measured).length;
  const gone = [doors, measured ? `${measured} room${measured === 1 ? "'s" : "s'"} measurements` : ""].filter(Boolean).join(", and ");
  const others = stored.rooms.length - mine.length;
  const text = `Put ${mine.length === 1 ? "this floor's room" : `this floor's ${mine.length} rooms`} back to the automatic sketch? ${
    gone ? `You'll lose ${gone}.` : "Their shapes and places will be lost."
  }${others ? " Other rooms on it stay as they are." : ""} This can't be undone.`;
  return `<div class="resketch" role="alertdialog" aria-label="Re-sketch this floor?">
      <span>${escape(text)}</span>
      <button type="button" class="floor-action" data-resketch="go" data-floor-id="${id}">Re-sketch</button>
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
  el._resketch = el._outlineRoom = el._outlinePoints = el._removing = null;
  for (const id of Object.keys(rooms)) el._kept?.delete(id);
  el._outlineCorner = el._outlineWall = el._opening = el._openingDraft = null;
  el._note = "";
  el._focusAfter = `[data-resketch="ask"][data-floor-id="${CSS.escape(floorId)}"]`;
  nextSave(el);
  el._renderDrawn();
  el.dispatchEvent(new CustomEvent("floor-resketch", { detail: { floor_id: floorId, rooms, seq: el._saveSeq }, bubbles: true, composed: true }));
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
    if (event.key === "Escape" && el._resketch) {
      event.preventDefault();
      ask(el, el._resketch, false);
      return true;
    }
    // Enter and Space press the button; nothing under it should hear them.
    return Boolean(event.target.closest?.("[data-resketch]"));
  },
};
