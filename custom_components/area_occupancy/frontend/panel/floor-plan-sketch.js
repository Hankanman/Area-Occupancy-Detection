// The automatic sketch and its editor ("Arrange rooms"): drawing the rooms
// floor-layout.js places, and swapping, resizing and measuring them. The
// element holds the state (el._layouts, el._selected, ...).

import { GAP, PX_PER_M, box, centre, escape, roomState } from "./floor-plan-shared.js";
import { MARGIN } from "./floor-plan-drawn.js";
import { floorView, floorsUpdate, focusedTab, hideElsewhere } from "./floor-plan-floors.js";
import { paint } from "./floor-plan-frame.js";
import { layoutTiles } from "./floor-plan-labels.js";
import {
  DOOR_WIDTH,
  MIN_ROOM_SIDE,
  apart,
  kinds,
  layoutHome,
  moveWall,
  resizeRoom,
  sharedWall,
  sketchDoor,
  swapRooms,
  walls,
} from "./floor-layout.js";

const NO_FLOOR = "__no_floor__";
// Narrower than this (px), a room shows its name without the icon.
const SLIM_PX = 120;

/** Where the line from room `a`'s centre towards `to` crosses its edge. */
const edgePoint = (a, to, origin) => {
  const from = centre(a, origin);
  const { width, height } = box(a, origin);
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const t = Math.min(dx ? width / 2 / Math.abs(dx) : Infinity, dy ? height / 2 / Math.abs(dy) : Infinity);
  return [from[0] + dx * t, from[1] + dy * t];
};

/** The sketch: rooms to scale where floor-layout.js puts them, one floor shown at a time. */
export function renderSketch(el) {
  const plan = el._plan;
  const floors = floorsOf(el._plan);
  const layouts = layout(el, floors);
  const nameOf = new Map(plan.areas.map((r) => [r.area_id, r.area_name]));
  const measuredSet = measuredRooms(el);
  el._floorOf = new Map();
  for (const f of floors) for (const r of f.rooms) el._floorOf.set(r.area_id, f.floor_id);
  el._rects = {};
  for (const rects of layouts.values()) Object.assign(el._rects, rects);
  // Every floor has the same frame, so flipping keeps stairs and outer walls
  // where they are, and it is the drawn plan's, so editing doesn't move them.
  const all = Object.values(el._rects);
  const spots = [...all.flatMap((r) => [[r.x, r.y], [r.x + r.w, r.y + r.h]]), ...(plan.building?.osm_outline?.points ?? [])];
  // To the centimetre, as they're saved and then drawn.
  const [xs, ys] = [0, 1].map((axis) => spots.map((p) => Math.round(p[axis] * 100) / 100));
  const left = all.length ? Math.min(...xs) - MARGIN : 0;
  const top = all.length ? Math.min(...ys) - MARGIN : 0;
  const width = all.length ? (Math.max(...xs) + MARGIN - left) * PX_PER_M : 0;
  const height = all.length ? (Math.max(...ys) + MARGIN - top) * PX_PER_M : 0;
  const view = floorView(
    el,
    floors.map((f) => ({
      id: f.floor_id,
      ha: f.floor_id === NO_FLOOR ? null : f.floor_id,
      name: f.name,
      icon: f.icon,
      level: f.level,
      areas: f.rooms.map((r) => r.area_id),
    }))
  );
  const tab = focusedTab(el);
  let tools = "";

  const html = floors.map((floor) => {
    const rects = layouts.get(floor.floor_id) || {};
    const origin = { x: left, y: top };
    el._origin[floor.floor_id] = origin;
    const kindOf = kinds(floor.rooms);
    const floorIds = new Set(floor.rooms.map((r) => r.area_id));
    const ids = floor.rooms.map((r) => r.area_id);
    const lines = [];
    const px = (m, axis) => (m - origin[axis]) * PX_PER_M;
    // Every wall two rooms share: solid, with an opening (the door) when
    // they are neighbours. Open ground meeting open ground has no wall.
    for (const a of ids) {
      for (const b of ids) {
        if (a >= b || !rects[a] || !rects[b]) continue;
        const wall = sharedWall(rects[a], rects[b]);
        if (!wall) continue;
        if (kindOf.get(a) === "outdoor" && kindOf.get(b) === "outdoor") continue;
        const at = px(wall.at, wall.vertical ? "x" : "y");
        const start = px(wall.from, wall.vertical ? "y" : "x") + GAP / 2;
        const end = px(wall.to, wall.vertical ? "y" : "x") - GAP / 2;
        const seg = (cls, s, e) => {
          const [x1, y1, x2, y2] = wall.vertical ? [at, s, at, e] : [s, at, e, at];
          return `<line class="${cls}" data-link="${escape(a)}|${escape(b)}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"></line>`;
        };
        if (sketchDoor(floor.rooms, a, b, wall, plan.decided_doors)) {
          const mid = (start + end) / 2;
          const half = Math.min((DOOR_WIDTH * PX_PER_M) / 2, (end - start) / 2);
          lines.push(seg("wall", start, mid - half), seg("door", mid - half, mid + half), seg("wall", mid + half, end));
        } else {
          lines.push(seg("wall", start, end));
        }
      }
    }
    // Neighbours the layout couldn't give a door: a dashed connector.
    for (const [a, b] of apart(floor.rooms, rects)) {
      const [p, q] = [edgePoint(rects[a], centre(rects[b], origin), origin), edgePoint(rects[b], centre(rects[a], origin), origin)];
      lines.push(`<path class="link" data-link="${escape(a)}|${escape(b)}" d="M${p[0]},${p[1]} L${q[0]},${q[1]}"></path>`);
    }
    const tiles = floor.rooms
      .filter((r) => rects[r.area_id])
      .map((r) => {
        const rect = rects[r.area_id];
        const b = box(rect, origin);
        const elsewhere = r.neighbours.filter((n) => el._floorOf.get(n) && !floorIds.has(n));
        const upDown = elsewhere.map((n) => nameOf.get(n)).join(", ");
        const stairsTitle = escape(`Next to ${upDown} on another floor`);
        // What fits under the name and state (about 62 px with the bar):
        // a line for the stairs, then one for the size. A short room shows
        // the stairs as an icon beside its name instead.
        const room = b.height - 62;
        const stairsLine = elsewhere.length && room >= 16;
        const stairs = stairsLine
          ? `<div class="stairs" title="${stairsTitle}"><ha-icon icon="mdi:stairs"></ha-icon><span dir="auto" data-full="${escape(upDown)}" data-first="${escape(nameOf.get(elsewhere[0]))}" data-more="${elsewhere.length - 1}">${escape(upDown)}</span></div>`
          : "";
        const stairsIcon =
          elsewhere.length && !stairsLine ? `<ha-icon class="stairs-icon" icon="mdi:stairs" title="${stairsTitle}"></ha-icon>` : "";
        const showSize = room >= (stairsLine ? 32 : 16);
        const isMeasured = measuredSet.has(r.area_id);
        const size =
          kindOf.get(r.area_id) === "outdoor"
            ? ""
            : `<div class="size">${isMeasured ? `<ha-icon icon="mdi:ruler" title="Measured"></ha-icon>${rect.w.toFixed(2)} × ${rect.h.toFixed(2)} m` : `${rect.w.toFixed(1)} × ${rect.h.toFixed(1)} m`}</div>`;
        return `
          <div class="tile${el._selected === r.area_id ? " selected" : ""}" tabindex="0" role="button" data-area-id="${escape(r.area_id)}" data-area-name="${escape(r.area_name)}" data-kind="${kindOf.get(r.area_id)}"${b.width < SLIM_PX ? " data-slim" : ""}
            aria-roledescription="${el._editing ? "movable room" : "room"}"${elsewhere.length ? ` aria-description="${stairsTitle}"` : ""}
            style="inset-inline-start:${b.left}px; inset-block-start:${b.top}px; width:${b.width}px; height:${b.height}px">
            <div class="top"><ha-icon icon="${escape(r.icon || "mdi:texture-box")}"></ha-icon><span class="name">${escape(r.area_name)}</span>${stairsIcon}<span class="pct"></span></div>
            <div class="state"></div>
            ${stairs}
            ${showSize ? size : ""}
            <div class="bar"><div class="fill"></div><div class="mark on"></div><div class="mark clear"></div></div>
          </div>`;
      })
      .join("");
    // While arranging: every run of wall can be dragged (a wider, invisible
    // line over it to catch the pointer).
    el._walls[floor.floor_id] = el._editing ? walls(floor.rooms, rects) : [];
    const handles = el._walls[floor.floor_id]
      .map((w, i) => {
        const at = px(w.at, w.vertical ? "x" : "y");
        const [s, e] = [px(w.from, w.vertical ? "y" : "x") + GAP / 2, px(w.to, w.vertical ? "y" : "x") - GAP / 2];
        const [x1, y1, x2, y2] = w.vertical ? [at, s, at, e] : [s, at, e, at];
        return `<line class="handle ${w.vertical ? "v" : "h"}" data-wall="${i}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"></line>`;
      })
      .join("");
    // With tabs, they name it.
    if (floor.name && floors.length < 2) {
      tools += `<div class="floor-title" ${view.aside(floor.floor_id)}>${floor.icon ? `<ha-icon icon="${escape(floor.icon)}"></ha-icon>` : ""}${escape(floor.name)}</div>`;
    }
    return `
        <section class="floor" ${view.section(floor.floor_id)}>
          <div class="scroller">
            <div class="plan" data-floor="${escape(floor.floor_id)}" data-width="${width}" data-height="${height}" style="width:${width}px; height:${height}px">
              <svg class="links" width="${width}" height="${height}" aria-hidden="true">${lines.join("")}</svg>
              ${tiles}
              ${handles ? `<svg class="links handles" width="${width}" height="${height}" aria-hidden="true">${handles}</svg>` : ""}
              <svg class="links pulses" width="${width}" height="${height}" aria-hidden="true"></svg>
            </div>
          </div>
        </section>`;
  });
  const kindsAll = kinds(plan.areas);
  const anyOutdoor = plan.areas.some((a) => kindsAll.get(a.area_id) === "outdoor");
  const indoorIds = plan.areas.filter((a) => kindsAll.get(a.area_id) !== "outdoor").map((a) => a.area_id);
  const measuredCount = indoorIds.filter((id) => measuredSet.has(id)).length;
  const arranged = Object.keys(plan.rooms || {}).length;
  const scale = measuredCount
    ? `${measuredCount} of ${indoorIds.length} rooms measured${measuredCount < indoorIds.length ? "; the rest are typical sizes" : ""}`
    : arranged
      ? "Arranged by hand; sizes are typical, not measured"
      : "Sizes are typical for each kind of room, not measured";
  const key = `<div class="legend">
        <span><i class="tile s-active" style="position:static;width:14px;height:10px;padding:0"></i>Someone moving</span>
        <span><i class="tile s-still" style="position:static;width:14px;height:10px;padding:0"></i>Someone still, or occupied</span>
        <span><i class="tile" style="position:static;width:14px;height:10px;padding:0"></i>Empty</span>
        <span><i class="tile s-phantom" style="position:static;width:14px;height:10px;padding:0"></i>Motion it doesn't trust</span>
        <span><i class="k-hold"></i>Staying occupied</span>
        <span><i class="k-wall"></i>Wall</span>
        <span><i class="k-door"></i>Door</span>
        ${anyOutdoor ? `<span><i class="k-out"></i>Outdoors</span><span><i class="k-shed"></i>Outbuilding</span>` : ""}
        ${html.some((h) => h.includes('class="link"')) ? `<span><i class="k-link"></i>Neighbours it couldn't give a door</span>` : ""}
        <span class="scale">${escape(scale)}</span>
      </div>`;
  const help = el._editing ? `<p class="help">Drag a wall to resize, or a room onto another to swap them. Select a room to measure it.</p>` : "";
  paint(el, {
    bar: tools,
    view: `<div class="floor-view">${view.tabs}<div class="floors">${html.join("")}</div></div>`,
    mid: `<div class="note" role="status">${escape(el._note || "")}</div>` + (editorForm(el, nameOf, measuredSet) || help),
    foot: key,
  });
  el._fit();
  el._update();
  hideElsewhere(el);
  if (tab) el.shadowRoot.querySelector(tab)?.focus({ preventScroll: true });
}

/** Colours, labels and bars from the live data, without redrawing. */
export function updateSketch(el) {
  floorsUpdate(el);
  for (const tile of el.shadowRoot.querySelectorAll(".tile[data-area-id]")) {
    const live = el._live.get(tile.dataset.areaId);
    const state = roomState(live);
    tile.className = `tile k-${tile.dataset.kind || "indoor"} s-${state.key}${live?.tracker?.holding && live.method === "tracker" ? " holding" : ""}${["dragging", "drop", "selected"].filter((c) => tile.classList.contains(c)).map((c) => ` ${c}`).join("")}`;
    const p = Number(live?.probability ?? 0);
    const on = Number(live?.method === "tracker" ? live?.tracker?.on_threshold : live?.threshold) || 0;
    const clear = live?.method === "tracker" ? Number(live?.tracker?.clear_threshold) : null;
    tile.querySelector(".state").textContent = state.label;
    tile.querySelector(".pct").textContent = live ? `${Math.round(p * 100)}%` : "";
    tile.querySelector(".fill").style.inlineSize = `${Math.min(100, Math.max(0, p * 100))}%`;
    tile.querySelector(".mark.on").style.insetInlineStart = `${on * 100}%`;
    const clearMark = tile.querySelector(".mark.clear");
    clearMark.hidden = clear == null;
    if (clear != null) clearMark.style.insetInlineStart = `${clear * 100}%`;
    const name = tile.dataset.areaName;
    tile.setAttribute("aria-label", `${name}: ${state.label}${live ? `, ${Math.round(p * 100)}%` : ""}`);
  }
  // The words have changed width, perhaps.
  layoutTiles(el);
}

/** The measurements form's buttons. True when handled. */
export function sketchClick(el, event) {
  const action = event.target.closest?.("[data-edit-action]")?.dataset.editAction;
  if (action) {
    if (action === "apply") applyMeasurements(el);
    else if (action === "estimate") setMeasured(el, el._selected, false);
    else if (action === "close") select(el, null);
    return true;
  }
  return false;
}

/** Keys on the sketch: open a room, or while arranging, move and measure. */
export function sketchKey(el, event) {
  if (event.target.closest?.(".editor")) {
    if (event.key === "Enter" && event.target.matches("input")) {
      event.preventDefault();
      applyMeasurements(el);
    } else if (event.key === "Escape") {
      select(el, null);
    }
    return;
  }
  const tile = event.target.closest?.(".tile[data-area-id]");
  if (!tile) return;
  // While arranging, Enter opens a room's measurements.
  if (el._editing && event.key === "Enter") {
    event.preventDefault();
    select(el, tile.dataset.areaId);
    return;
  }
  if (!el._editing) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      el._onClick(event);
    }
    return;
  }
  const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  const move = moves[event.key];
  if (!move) return;
  event.preventDefault();
  // Right-to-left: left and right swap on screen.
  const rtl = getComputedStyle(tile).direction === "rtl";
  const dx = rtl ? -move[0] : move[0];
  const id = tile.dataset.areaId;
  const r = el._rects[id];
  // The room just past this one's edge, that way: they change places.
  const x = dx ? (dx > 0 ? r.x + r.w + 0.1 : r.x - 0.1) : r.x + r.w / 2;
  const y = move[1] ? (move[1] > 0 ? r.y + r.h + 0.1 : r.y - 0.1) : r.y + r.h / 2;
  const other = roomAt(el, el._floorOf.get(id), x, y);
  if (other) swap(el, id, other);
  el.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(id)}"]`)?.focus();
}

/** While arranging: drag a room onto another, or a run of wall. */
export function sketchPointerDown(el, event) {
  if (!el._editing || event.button !== 0) return;
  const handle = event.target.closest?.(".handle[data-wall]");
  if (handle) {
    dragWall(el, event, handle);
    return;
  }
  const tile = event.target.closest?.(".tile[data-area-id]");
  if (!tile) return;
  event.preventDefault();
  // preventDefault stops the browser focusing it; the arrow keys need it.
  tile.focus({ preventScroll: true });
  tile.setPointerCapture(event.pointerId);
  tile.classList.add("dragging");
  // Holds the zoom (the scale below is taken once) and the card itself.
  el._dragging = true;
  const rtl = getComputedStyle(tile).direction === "rtl";
  // Pointer moves are in screen pixels; the plan may be zoomed to fit.
  const scale = Number(tile.closest(".plan")?.dataset.scale) || 1;
  const start = { x: event.clientX, y: event.clientY };
  const id = tile.dataset.areaId;
  const floor = el._floorOf.get(id);
  const origin = el._origin[floor];
  const { left, top } = box(el._rects[id], origin);
  const plan = tile.closest(".plan");
  // Where the pointer is on the plan, in metres, and how far it has moved
  // in the plan's own pixels.
  const at = (e) => {
    const dx = ((e.clientX - start.x) * (rtl ? -1 : 1)) / scale;
    const dy = (e.clientY - start.y) / scale;
    const frame = plan.getBoundingClientRect();
    const px = (rtl ? frame.right - e.clientX : e.clientX - frame.left) / scale;
    const py = (e.clientY - frame.top) / scale;
    return [origin.x + px / PX_PER_M, origin.y + py / PX_PER_M, dx, dy];
  };
  let target = null;
  let travelled = 0;
  const move = (e) => {
    const [x, y, dx, dy] = at(e);
    travelled = Math.max(travelled, Math.hypot(dx, dy));
    tile.style.insetInlineStart = `${left + dx}px`;
    tile.style.insetBlockStart = `${top + dy}px`;
    const over = roomAt(el, floor, x, y);
    const next = over && over !== id ? over : null;
    if (next !== target) {
      if (target) el.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(target)}"]`)?.classList.remove("drop");
      if (next) el.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(next)}"]`)?.classList.add("drop");
      target = next;
    }
  };
  const up = (e) => {
    el._cancelDrag = null;
    el._dragging = false;
    tile.removeEventListener("pointermove", move);
    tile.removeEventListener("pointerup", up);
    tile.removeEventListener("pointercancel", up);
    tile.removeEventListener("lostpointercapture", up);
    tile.classList.remove("dragging");
    // A cancelled gesture changes nothing.
    if (e?.type === "pointercancel" || e?.type === "lostpointercapture") {
      if (target) el.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(target)}"]`)?.classList.remove("drop");
      tile.style.insetInlineStart = `${left}px`;
      tile.style.insetBlockStart = `${top}px`;
      return;
    }
    if (target) {
      swap(el, id, target);
      el.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
    } else {
      tile.style.insetInlineStart = `${left}px`;
      tile.style.insetBlockStart = `${top}px`;
      // Pressed and let go where it was: open its measurements.
      if (travelled < 4) select(el, id);
    }
  };
  tile.addEventListener("pointermove", move);
  tile.addEventListener("pointerup", up);
  tile.addEventListener("pointercancel", up);
  tile.addEventListener("lostpointercapture", up);
  el._cancelDrag = () => up({ type: "pointercancel" });
}

/** The areas by floor, as the sketch lays them out. */
export function floorsOf(plan) {
  const groups = new Map();
  for (const f of plan.floors) groups.set(f.floor_id, { ...f, rooms: [] });
  for (const r of plan.areas) {
    const id = r.floor_id && groups.has(r.floor_id) ? r.floor_id : NO_FLOOR;
    if (!groups.has(id)) groups.set(id, { floor_id: NO_FLOOR, name: plan.floors.length ? "No floor" : "", icon: null, level: null, rooms: [] });
    groups.get(id).rooms.push(r);
  }
  return [...groups.values()].filter((g) => g.rooms.length);
}

/** The layout, worked out again only when the rooms or what was saved change. */
function layout(el, floors) {
  const saved = el._plan.rooms || {};
  const key = JSON.stringify([floors.map((f) => [f.floor_id, f.level, f.rooms.map((r) => [r.area_id, r.area_name, r.purpose, r.neighbours])]), saved]);
  if (key !== el._layoutKey) {
    el._layouts = layoutHome(floors, saved);
    el._layoutKey = key;
  }
  return el._layouts;
}

/** The rooms whose size was measured (typed in), not estimated. */
function measuredRooms(el) {
  return new Set(el._plan?.measured || []);
}

/** The room on the same floor at a point in metres, if any. */
function roomAt(el, floor, x, y) {
  const rects = el._layouts.get(floor) || {};
  return Object.entries(rects).find(([, r]) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h)?.[0];
}

/**
 * Two rooms on a floor change places. A swap that parts neighbours (more
 * than are parted now) is refused, with why.
 */
function swap(el, a, b) {
  const floor = el._floorOf.get(a);
  const rooms = floorRooms(el, floor);
  const result = swapRooms(rooms, el._layouts.get(floor), a, b, measuredRooms(el));
  if (result.measured) {
    refuse(el, { refused: "measured", ids: result.measured });
    return;
  }
  if (result.refused) {
    refuse(el, { refused: "parted", pairs: result.refused });
    return;
  }
  commit(el, floor, result.rects);
}

/** The rooms drawn on a floor. */
function floorRooms(el, floor) {
  return el._plan.areas.filter((r) => el._floorOf.get(r.area_id) === floor);
}

/** Say why a change wasn't made (from moveWall, resizeRoom or a swap). */
function refuse(el, result) {
  const nameOf = new Map(el._plan.areas.map((r) => [r.area_id, r.area_name]));
  const names = (ids) => (ids || []).map((id) => nameOf.get(id) ?? id).join(" and ");
  const reasons = {
    measured: () => `${names(result.ids)} ${result.ids?.length > 1 ? "are" : "is"} measured: change ${result.ids?.length > 1 ? "their" : "its"} measurements instead.`,
    thin: () => `${names(result.ids)} can't be narrower than ${MIN_ROOM_SIDE.toFixed(1)} m.`,
    overlap: () => `${names(result.ids)} would overlap.`,
    parted: () =>
      `Neighbours need a wall to share: ${(result.pairs || [])
        .map(([p, q]) => `${nameOf.get(p)} must stay beside ${nameOf.get(q)}`)
        .join("; ")}.`,
    stuck: () => `There's no wall to move to resize ${names(result.ids)}.`,
  };
  el._note = (reasons[result.refused] ?? reasons.stuck)();
  el._render();
}

/**
 * Keep a floor's new rooms (and which are measured): draw them, and tell
 * the page, which saves them for everyone.
 */
function commit(el, floor, rects, measured = measuredRooms(el)) {
  el._note = "";
  el._layouts.set(floor, rects);
  const rooms = el.rooms;
  // In place: the page holds the same plan object, which is how it knows
  // this element still shows it. Drawn from what is saved from now on.
  el._plan.rooms = rooms;
  el._plan.measured = [...measured].sort();
  el._render();
  el.dispatchEvent(
    new CustomEvent("rooms-changed", { detail: { rooms, measured: el._plan.measured }, bubbles: true, composed: true })
  );
}

/** Drag a run of wall: the rooms either side resize as it goes, in 5 cm steps. */
function dragWall(el, event, handle) {
  event.preventDefault();
  const plan = handle.closest(".plan");
  const floor = plan.dataset.floor;
  const wall = el._walls[floor]?.[Number(handle.dataset.wall)];
  if (!wall) return;
  const rooms = floorRooms(el, floor);
  const start = el._layouts.get(floor);
  const measured = measuredRooms(el);
  const scale = Number(plan.dataset.scale) || 1;
  const rtl = getComputedStyle(plan).direction === "rtl";
  const from = wall.vertical ? event.clientX : event.clientY;
  let last = { rects: start };
  let pending = null;
  handle.classList.add("dragging");
  el._dragging = true;
  // The drawing is rebuilt as the wall moves, so follow the pointer on the
  // window rather than on the handle.
  let delta = 0; // the latest pointer position, applied by the next frame or on release
  const apply = () => {
    const result = delta ? moveWall(rooms, start, wall, delta, measured) : { rects: start };
    if (result.rects) last = result;
    return result;
  };
  const move = (e) => {
    const pixels = ((wall.vertical ? e.clientX : e.clientY) - from) * (wall.vertical && rtl ? -1 : 1);
    delta = Math.round(pixels / scale / PX_PER_M / 0.05) * 0.05;
    if (pending) return;
    pending = requestAnimationFrame(() => {
      pending = null;
      const result = apply();
      if (result.rects) {
        // Drawn, not yet kept: it is kept when the wall is let go.
        el._note = "";
        el._layouts.set(floor, result.rects);
        el._render();
      } else {
        // The wall stays where it last could be, and the note says why.
        el._layouts.set(floor, last.rects);
        refuse(el, result);
      }
      el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floor)}"] .handle[data-wall="${handle.dataset.wall}"]`)?.classList.add("dragging");
    });
  };
  const up = (e) => {
    el._cancelDrag = null;
    el._dragging = false;
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    window.removeEventListener("pointercancel", up);
    if (pending) cancelAnimationFrame(pending);
    if (e?.type === "pointercancel") {
      // A cancelled gesture changes nothing.
      el._layouts.set(floor, start);
      el._render();
      return;
    }
    const result = apply(); // the last move, even if no frame drew it yet
    if (!result.rects) refuse(el, result);
    if (last.rects !== start) {
      const note = el._note;
      commit(el, floor, last.rects);
      // A refusal on the way still says why the wall stopped.
      if (note) {
        el._note = note;
        el._render();
      }
    } else {
      el._render();
    }
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
  window.addEventListener("pointercancel", up);
  el._cancelDrag = () => up({ type: "pointercancel" });
}

/** Open (or close, with null) a room's measurements. */
function select(el, id) {
  el._selected = id;
  el._draft = null;
  el._note = "";
  el._render();
  if (id) el.shadowRoot.querySelector(".editor input")?.focus();
}

/** The measurements form for the selected room, while arranging. */
function editorForm(el, nameOf, measured) {
  const draft = el._draft?.id === el._selected ? el._draft : null;
  const id = el._selected;
  const rect = id && el._rects[id];
  if (!el._editing || !rect) return "";
  const isMeasured = measured.has(id);
  return `
      <div class="editor" role="group" aria-label="${escape(`Measurements of ${nameOf.get(id)}`)}">
        <div class="what">${escape(nameOf.get(id))}
          <span class="hint">${isMeasured ? "Measured" : "Estimated: type in what you measured"}</span></div>
        <label>Width (m)<input name="width" type="number" inputmode="decimal" min="${MIN_ROOM_SIDE}" max="50" step="0.01" value="${escape(draft?.width ?? rect.w.toFixed(2))}"></label>
        <label>Depth (m)<input name="depth" type="number" inputmode="decimal" min="${MIN_ROOM_SIDE}" max="50" step="0.01" value="${escape(draft?.depth ?? rect.h.toFixed(2))}"></label>
        <button type="button" data-edit-action="apply">${isMeasured ? "Update" : "Set as measured"}</button>
        ${isMeasured ? `<button type="button" class="plain" data-edit-action="estimate">Mark as estimated</button>` : ""}
        <button type="button" class="plain" data-edit-action="close">Close</button>
      </div>`;
}

/** Give the selected room the width and depth typed in, and mark it measured. */
function applyMeasurements(el) {
  const id = el._selected;
  if (!id) return;
  const raw = (name) => String(el.shadowRoot.querySelector(`.editor input[name="${name}"]`)?.value ?? "");
  // Kept so a refusal's redraw shows what was typed, not the room's size.
  el._draft = { id, width: raw("width"), depth: raw("depth") };
  const [width, depth] = [el._draft.width, el._draft.depth].map((v) => (v.trim() ? Number(v.replace(",", ".")) : NaN));
  if (!(width >= MIN_ROOM_SIDE && depth >= MIN_ROOM_SIDE && width <= 50 && depth <= 50)) {
    el._note = `Measurements go from ${MIN_ROOM_SIDE.toFixed(1)} m to 50 m.`;
    el._render();
    return;
  }
  const floor = el._floorOf.get(id);
  const measured = measuredRooms(el);
  const result = resizeRoom(floorRooms(el, floor), el._layouts.get(floor), id, width, depth, measured);
  if (!result.rects) {
    refuse(el, result);
    return;
  }
  el._draft = null;
  measured.add(id);
  commit(el, floor, result.rects, measured);
}

/** Mark a room measured or estimated, without changing its size. */
function setMeasured(el, id, value) {
  if (!id) return;
  const measured = measuredRooms(el);
  if (value) measured.add(id);
  else measured.delete(id);
  commit(el, el._floorOf.get(id), el._layouts.get(el._floorOf.get(id)), measured);
}
