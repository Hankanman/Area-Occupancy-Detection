// The room-shape editor (#931): its handles on the drawn plan, its bar, and
// the pointer, clicks and keys that reshape a room. Outline geometry is
// outline-edit.js; the element holds the state (el._outline*).

import { isShown } from "./floor-plan-floors.js";
import { shownOutline } from "./floor-plan-osm.js";
import { PX_PER_M, escape } from "./floor-plan-shared.js";
import {
  FINE,
  GRID,
  deleteCorner,
  houseLines,
  insertCorner,
  isRectangle,
  lShape,
  moveCorner,
  moveOutlineWall,
  moveRoom,
  overlaps,
  setWallLength,
  snapTo,
  wallLengths,
  wallLines,
} from "./outline-edit.js";

/**
 * Outline saves, numbered across the page: a refusal names its save, and
 * only the latest one's counts, however many elements have come and gone.
 */
let outlineSaves = 0;

/** Number a save about to be made: the element's latest. */
export function nextSave(el) {
  outlineSaves += 1;
  el._saveSeq = outlineSaves;
  return outlineSaves;
}

/** Two presses on one outline handle within this long: a double-click. */
const DOUBLE_MS = 450;

/** A selector for the outline handle or room with keyboard focus, if any. */
export function focusedHandle(el) {
  const node = el.shadowRoot.activeElement;
  if (!node) return null;
  if (node.dataset?.pic) return `[data-pic="${node.dataset.pic}"][data-floor-id="${CSS.escape(node.dataset.floorId)}"]`;
  if (node.dataset?.corner !== undefined) return `.o-corner[data-corner="${node.dataset.corner}"]`;
  if (node.dataset?.wall !== undefined && node.classList.contains("o-wall")) return `.o-wall[data-wall="${node.dataset.wall}"]`;
  if (node.dataset?.opening !== undefined) return `.o-opening[data-opening="${CSS.escape(node.dataset.opening)}"]`;
  if (node.closest?.(".openings-editor") && node.name) return `.editor [name="${CSS.escape(node.name)}"]`;
  const field = node.closest?.(".room-controls, .add-rooms") && node.getAttribute("name");
  if (field) return `[name="${CSS.escape(field)}"]`;
  if (node.dataset?.trace === "surface") return '[data-trace="surface"]';
  if (node.dataset?.trace) {
    // Every floor's title has these: its own, or another floor would be shown.
    const { trace, floorId } = node.dataset;
    return `[data-trace="${trace}"]${floorId ? `[data-floor-id="${CSS.escape(floorId)}"]` : ""}`;
  }
  if (node.dataset?.resketch) return `[data-resketch="${node.dataset.resketch}"][data-floor-id="${CSS.escape(node.dataset.floorId)}"]`;
  if (node.dataset?.roomId) return `.room[data-room-id="${CSS.escape(node.dataset.roomId)}"]`;
  if (node.dataset?.addRoom !== undefined) return `[data-add-room="${CSS.escape(node.dataset.addRoom)}"]`;
  if (node.dataset?.addNamed !== undefined) return "[data-add-named]";
  if (node.dataset?.roomAction !== undefined) return `[data-room-action="${CSS.escape(node.dataset.roomAction)}"]`;
  if (node.classList?.contains("editor")) return ".editor";
  return null;
}

/**
 * The plan's floors as the user has them: the plan last fetched, with the
 * rooms changed since (el._kept: id -> {seq, and what changed}), whose saves
 * are still on their way. Another room may be changed before they're back.
 */
export function keptFloors(el) {
  const floors = el._plan?.building?.floors || [];
  if (!el._kept?.size) return floors;
  const changed = (r) => {
    const { seq, ...changes } = el._kept.get(r.id) ?? {};
    return { ...r, ...changes };
  };
  return floors.map((f) => ({ ...f, rooms: (f.rooms || []).map(changed) }));
}

/** The room being edited, as last kept, with its corners as drawn now. */
export function outlineTarget(el) {
  if (!el._outlineRoom) return null;
  for (const floor of keptFloors(el)) {
    const room = (floor.rooms || []).find((r) => r.id === el._outlineRoom);
    if (room) return { floor, room, points: el._outlinePoints || room.points };
  }
  return null;
}

/** A corner as seen, or the reach round it. */
const CORNER = ".o-corner, .o-reach[data-corner]";

/** The selected room's walls (wide grab lines, with lengths) and corners. */
function outlineHandles(el, floor, px) {
  const target = outlineTarget(el);
  if (!target || !floor.rooms.some((r) => r.id === target.room.id)) return "";
  const { points } = target;
  const n = points.length;
  const lengths = wallLengths(points);
  const walls = points
    .map((p, i) => {
      const [x1, y1] = px(p);
      const [x2, y2] = px(points[(i + 1) % n]);
      const label = `${lengths[i].toFixed(2)} m`;
      return `<line class="o-wall${i === el._outlineWall ? " selected" : ""}" data-wall="${i}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"
            tabindex="0" role="button" aria-label="Wall ${i + 1} of ${n}, ${label}"></line>
          <text class="o-length" x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2}">${label}</text>`;
    })
    .join("");
  const corners = points
    .map((p, i) => {
      const [x, y] = px(p);
      return `<circle class="o-corner${i === el._outlineCorner ? " selected" : ""}" data-corner="${i}" cx="${x}" cy="${y}" r="7"
          tabindex="0" role="button" aria-label="Corner ${i + 1} of ${n}"></circle>`;
    })
    .join("");
  // A finger's reach round each, all under every corner that's seen.
  const reaches = points
    .map((p, i) => {
      const [x, y] = px(p);
      return `<circle class="o-reach" data-corner="${i}" cx="${x}" cy="${y}" r="7" aria-hidden="true"></circle>`;
    })
    .join("");
  return `<g class="outline-edit">${walls}${reaches}${corners}</g>`;
}

/** What can be done to the selected room, or how to start. */
export function outlineBar(el, addButtons, roomControls = "") {
  const target = outlineTarget(el);
  // A drawing or a picture's controls have their own words.
  if (!target && (el._trace || el._pic?.open)) return "";
  if (!target) {
    return `<div class="editor" role="group" tabindex="-1" aria-label="Room outlines">
        <span class="hint long">Select a room, door or window to change it, or drag a room to move it.</span></div>`;
  }
  const { room, points } = target;
  const name = el._plan.areas.find((a) => a.area_id === room.area_id)?.area_name ?? room.name;
  const wall = el._outlineWall;
  const length = wall !== null && wall < points.length ? wallLengths(points)[wall] : null;
  return `
      <div class="editor" role="group" tabindex="-1" aria-label="${escape(`Shape of ${name}`)}">
        <div class="what">${escape(name)}
          <span class="hint">${room.measured ? "Measured" : "Estimated"} · ${points.length} corners. Select a wall to type its length.</span></div>
        ${
        length !== null
          ? `<label>Wall ${wall + 1} (m)<input name="length" type="number" inputmode="decimal" min="0.1" max="100" step="0.01" value="${length.toFixed(2)}"></label>
               <button type="button" data-outline-action="length">${room.measured ? "Update" : "Set as measured"}</button>`
          : ""
      }
        ${length !== null && !room.outdoor ? addButtons : ""}
        ${isRectangle(points) ? `<button type="button" class="plain" data-outline-action="lshape">Make an L</button>` : ""}
        ${el._outlineCorner !== null && el._outlineCorner < points.length && points.length > 3 ? `<button type="button" class="plain" data-outline-action="delete">Delete corner ${el._outlineCorner + 1}</button>` : ""}
        <button type="button" class="plain" data-outline-action="close">Close</button>
        ${roomControls}
      </div>`;
}

/** Draw the selected room as changed, and ask the page to keep it. */
export function saveRoom(el, points, { measured, focus, outdoor, name, note = "" } = {}) {
  const target = outlineTarget(el);
  if (!target) return;
  const id = target.room.id;
  // With what's already on its way: this save replaces that one, refused or not.
  const { seq: _, ...before } = el._kept?.get(id) ?? {};
  const changes = {
    ...before,
    points,
    measured: measured ?? target.room.measured === true,
    ...(outdoor === undefined ? {} : { outdoor }),
    ...(name === undefined ? {} : { name }),
  };
  const seq = nextSave(el);
  (el._kept ??= new Map()).set(id, { ...changes, seq });
  el._outlinePoints = null;
  el._note = note;
  el._focusAfter = focus ?? null;
  el._renderDrawn();
  el.dispatchEvent(
    new CustomEvent("outline-save", {
      detail: { room_id: id, ...changes, seq },
      bubbles: true,
      composed: true,
    })
  );
}

/** A pointer's place on a drawn floor, in metres. */
export function metres(el, event, floorId) {
  const plan = el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floorId)}"]`);
  const origin = el._frames[floorId];
  if (!plan || !origin) return null;
  const box = plan.getBoundingClientRect();
  const scale = box.width / Number(plan.dataset.width) || 1;
  return [origin.x + (event.clientX - box.left) / scale / PX_PER_M, origin.z + (event.clientY - box.top) / scale / PX_PER_M];
}

/**
 * The same, kept inside the floor's frame: a corner or wall dragged further
 * would be out of sight. Dropped at the edge, it leaves a wider frame for the
 * next drag.
 */
function inFrame(el, event, floorId) {
  const to = metres(el, event, floorId);
  const { x, z, width, height } = el._frames[floorId] ?? {};
  if (!to || !width) return to;
  return [Math.min(x + width / PX_PER_M, Math.max(x, to[0])), Math.min(z + height / PX_PER_M, Math.max(z, to[1]))];
}

/**
 * How far a room may go: its middle stays inside the floor's frame, whichever
 * end it's held by, so it's never lost from sight.
 */
export function middleInFrame(el, floorId, points, by) {
  const frame = el._frames[floorId];
  return ["x", "z"].map((side, axis) => {
    const own = points.map((p) => p[axis]);
    const middle = (Math.min(...own) + Math.max(...own)) / 2;
    const size = (axis ? frame.height : frame.width) / PX_PER_M;
    return Math.min(frame[side] + size - middle, Math.max(frame[side] - middle, by[axis]));
  });
}

/** The house outline where it is drawn, to line up with; [] without one. */
export const houseOf = (el) => shownOutline(el) ?? [];

/** Other rooms' wall lines on the floor being edited, to line up with. */
function otherLines(el, target) {
  return wallLines(target.floor.rooms.filter((r) => r.id !== target.room.id).map((r) => r.points));
}

/**
 * Drag a whole room: the selected one, or with a mouse any that can be
 * edited (by touch, a press on the others still scrolls the page).
 */
function roomPointer(el, event) {
  const node = event.target.closest?.(".room[data-room-id]");
  if (!node || event.button !== 0) return;
  const id = node.dataset.roomId;
  if (id !== el._outlineRoom && event.pointerType !== "mouse") return;
  const floorId = event.target.closest(".plan")?.dataset.floor;
  const start = metres(el, event, floorId);
  const floor = keptFloors(el).find((f) => f.id === floorId);
  const room = floor?.rooms.find((r) => r.id === id);
  if (!start || !room) return;
  event.preventDefault();
  const from = room.points;
  const others = floor.rooms.filter((r) => r.id !== id).map((r) => r.points);
  const lines = wallLines(others);
  const house = houseOf(el);
  let moved = false;
  dragging(el, event, {
    move(e) {
      const to = metres(el, e, floorId);
      if (!to) return;
      const by = middleInFrame(el, floorId, from, [to[0] - start[0], to[1] - start[1]]);
      if (!moved) {
        moved = true;
        select(el, id);
      }
      el._outlinePoints = moveRoom(from, by, lines, e.shiftKey, house);
      el._outlineBad = others.some((points) => overlaps(el._outlinePoints, points));
      el._renderDrawn();
    },
    cancel() {
      el._outlineBad = false;
    },
    drop() {
      el._outlineBad = false;
      if (!moved) {
        // The press was held here, so the room itself gets no click.
        pickRoom(el, id);
        return;
      }
      const focus = `.room[data-room-id="${CSS.escape(id)}"]`;
      if (JSON.stringify(el._outlinePoints) === JSON.stringify(from)) {
        // Back where it was, as the plan has it by now.
        el._outlinePoints = null;
        el._focusAfter = focus;
        el._renderDrawn();
      } else saveRoom(el, el._outlinePoints, { focus, note: el._note }); // one said mid-drag stays
    },
  });
}

/** The room is what's edited now: not one of its walls, nor a door. */
function select(el, id) {
  el._outlineRoom = id;
  el._outlinePoints = el._removing = null;
  el._outlineCorner = el._outlineWall = null;
  el._opening = el._openingDraft = el._resketch = null;
  el._note = "";
}

/** Select a room to edit, and give it the keys. */
function pickRoom(el, id) {
  select(el, id);
  el._focusAfter = `.room[data-room-id="${CSS.escape(id)}"]`;
  el._renderDrawn();
}

/** How far a press goes before it's a drag (screen pixels): a finger shakes more. */
const SLACK = 4;
const TOUCH_SLACK = 10;

/**
 * Follow a press until it's let go (`drop`), or taken away (`cancel`: nothing
 * is saved). `move` isn't called until the press has gone somewhere.
 */
export function dragging(el, event, { move, drop, cancel }) {
  const { pointerId, clientX, clientY } = event;
  const slack = event.pointerType === "touch" ? TOUCH_SLACK : SLACK;
  let gone = false;
  el.setPointerCapture(pointerId);
  el._dragging = true;
  const onMove = (e) => {
    if (e.pointerId !== pointerId) return;
    gone = gone || Math.hypot(e.clientX - clientX, e.clientY - clientY) >= slack;
    if (gone) move(e);
  };
  const stop = () => {
    el.removeEventListener("pointermove", onMove);
    el.removeEventListener("pointerup", onUp);
    el.removeEventListener("pointercancel", onCancel);
    el.removeEventListener("lostpointercapture", onCancel);
    globalThis.removeEventListener?.("keydown", onEscape, true);
    el._dragging = false;
    el._cancelDrag = null;
  };
  const onCancel = (e) => {
    if (!el._dragging || (e && e.pointerId !== pointerId)) return;
    stop();
    cancel?.();
    el._outlinePoints = null;
    el._renderDrawn();
  };
  const onUp = (e) => {
    if (e.pointerId !== pointerId) return;
    stop();
    drop();
  };
  // From the window: a press takes the focus nowhere, so the key may not
  // come to the plan at all.
  const onEscape = (e) => {
    if (e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    onCancel();
  };
  globalThis.addEventListener?.("keydown", onEscape, true);
  el.addEventListener("pointermove", onMove);
  el.addEventListener("pointerup", onUp);
  el.addEventListener("pointercancel", onCancel);
  el.addEventListener("lostpointercapture", onCancel);
  el._cancelDrag = () => onCancel();
}

/** Pick, then drag, a corner or a wall of the selected room, or the room. */
function outlinePointer(el, event) {
  const corner = event.target.closest?.(CORNER);
  const wallLine = event.target.closest?.(".o-wall");
  const target = outlineTarget(el);
  if (!corner && !wallLine) {
    roomPointer(el, event);
    return;
  }
  if (!target || event.button !== 0) return;
  event.preventDefault();
  const floorId = event.target.closest(".plan")?.dataset.floor;
  const start = metres(el, event, floorId);
  if (!start) return;
  const from = target.points.map((p) => [...p]);
  const lines = otherLines(el, target);
  const outline = houseOf(el);
  // Where reaches overlap, the corner nearest the press, not the one drawn last.
  const away = ([x, z]) => Math.hypot(x - start[0], z - start[1]);
  const i = corner ? from.reduce((best, p, n) => (away(p) < away(from[best]) ? n : best), 0) : Number(wallLine.dataset.wall);
  // A second press on the same handle soon after: a double-click. (The
  // first press redraws the handles, so the browser's dblclick never comes.)
  const key = `${corner ? "corner" : "wall"}:${i}`;
  const now = event.timeStamp;
  const double = el._lastPress?.key === key && now - el._lastPress.at < DOUBLE_MS;
  el._lastPress = { key, at: now };
  if (double) {
    el._lastPress = null;
    if (corner) {
      if (target.points.length > 3) {
        el._outlineCorner = null;
        saveRoom(el, deleteCorner(target.points, i));
      }
    } else {
      el._outlineCorner = i + 1;
      el._outlineWall = null;
      saveRoom(el, insertCorner(target.points, i, start), { focus: `.o-corner[data-corner="${i + 1}"]` });
    }
    return;
  }
  el._outlineCorner = corner ? i : null;
  el._outlineWall = corner ? null : i;
  let moved = false;
  const move = (e) => {
    const at = inFrame(el, e, floorId);
    if (!at) return;
    const grid = e.shiftKey ? FINE : GRID;
    // Shift ignores the outline, as it does when a room is moved or drawn.
    const house = e.shiftKey ? [] : outline;
    let points;
    if (corner) {
      const to = [snapTo(at[0], lines.xs, grid, houseLines(house, 0, at[1])), snapTo(at[1], lines.zs, grid, houseLines(house, 1, at[0]))];
      points = moveCorner(from, i, to, e.shiftKey);
    } else {
      const [a, b] = [from[i], from[(i + 1) % from.length]];
      const level = Math.abs(a[1] - b[1]) < 1e-6;
      const upright = Math.abs(a[0] - b[0]) < 1e-6;
      let by;
      // Alongside the house's walls by the whole length of this one.
      const beside = (axis) => houseLines(house, axis, Math.min(a[1 - axis], b[1 - axis]), Math.max(a[1 - axis], b[1 - axis]));
      if (level) by = snapTo(a[1] + at[1] - start[1], lines.zs, grid, beside(1)) - a[1];
      else if (upright) by = snapTo(a[0] + at[0] - start[0], lines.xs, grid, beside(0)) - a[0];
      else {
        const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
        const [nx, nz] = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
        by = Math.round(((at[0] - start[0]) * nx + (at[1] - start[1]) * nz) / grid) * grid;
      }
      const result = moveOutlineWall(from, i, by);
      points = result.points;
      el._outlineWall = result.wall;
    }
    moved = moved || JSON.stringify(points) !== JSON.stringify(from);
    el._outlinePoints = points;
    el._renderDrawn();
  };
  const drop = () => {
    const kind = corner ? "corner" : "wall";
    const index = corner ? el._outlineCorner : el._outlineWall;
    if (moved) {
      el._lastPress = null;
      saveRoom(el, el._outlinePoints, { focus: `.o-${kind}[data-${kind}="${index}"]` });
    } else {
      el._focusAfter = `.o-${kind}[data-${kind}="${index}"]`;
      el._renderDrawn();
    }
  };
  dragging(el, event, { move, drop });
}

/** The outline editor's buttons, rooms and chips. True when handled. */
function outlineClick(el, event) {
  const action = event.target.closest?.("[data-outline-action]")?.dataset.outlineAction;
  const target = outlineTarget(el);
  if (action) {
    if (action === "close") {
      el._outlineRoom = el._removing = null;
      el._outlineCorner = el._outlineWall = null;
      el._renderDrawn();
    } else if (target && action === "lshape") {
      saveRoom(el, lShape(target.points));
    } else if (target && action === "delete" && el._outlineCorner !== null) {
      const points = deleteCorner(target.points, el._outlineCorner);
      el._outlineCorner = null;
      saveRoom(el, points);
    } else if (target && action === "length") {
      applyWallLength(el);
    }
    return true;
  }
  const room = event.target.closest?.(".room[data-room-id]");
  if (room) {
    pickRoom(el, room.dataset.roomId);
    return true;
  }
  return Boolean(event.target.closest?.(".outline-edit"));
}

/** The selected wall made the length typed in; the room is then measured. */
function applyWallLength(el) {
  const target = outlineTarget(el);
  const wall = el._outlineWall;
  if (!target || wall === null) return;
  const raw = String(el.shadowRoot.querySelector('.editor input[name="length"]')?.value ?? "").replace(",", ".");
  const length = raw.trim() ? Number(raw) : NaN;
  if (!(length >= 0.1 && length <= 100)) {
    el._note = "A wall's length goes from 0.1 m to 100 m.";
    el._renderDrawn();
    return;
  }
  saveRoom(el, setWallLength(target.points, wall, length), { measured: true });
}

/** Keys on the outline: arrows move, Delete removes a corner, Escape lets go. */
function outlineKey(el, event) {
  if (event.target.closest?.(".editor")) {
    if (event.key === "Enter" && event.target.matches("input")) {
      event.preventDefault();
      applyWallLength(el);
    }
    return;
  }
  const target = outlineTarget(el);
  const room = event.target.closest?.(".room[data-room-id]");
  if (room && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    outlineClick(el, event);
    return;
  }
  if (event.key === "Escape" && target && isShown(el, target.floor.id)) {
    event.preventDefault();
    el._focusAfter = `.room[data-room-id="${CSS.escape(target.room.id)}"]`;
    el._outlineRoom = null;
    el._outlineCorner = el._outlineWall = null;
    el._renderDrawn();
    return;
  }
  const corner = event.target.closest?.(".o-corner");
  const wallLine = event.target.closest?.(".o-wall");
  // The arrows move the picked room whole.
  const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  if (target && way && room?.dataset.roomId === target.room.id) {
    event.preventDefault();
    const step = event.shiftKey ? FINE : GRID;
    const by = [way[0] * step, way[1] * step];
    const points = target.points.map(([x, z]) => [Math.round((x + by[0]) * 1000) / 1000, Math.round((z + by[1]) * 1000) / 1000]);
    saveRoom(el, points, { focus: `.room[data-room-id="${CSS.escape(target.room.id)}"]` });
    return;
  }
  if (!target || (!corner && !wallLine)) return;
  // Enter or Space picks it, as a press does: a wall's length, or a door on it.
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    el._outlineCorner = corner ? Number(corner.dataset.corner) : null;
    el._outlineWall = corner ? null : Number(wallLine.dataset.wall);
    el._renderDrawn();
    return;
  }
  const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  const step = event.shiftKey ? FINE : GRID;
  if (corner) {
    const i = Number(corner.dataset.corner);
    el._outlineCorner = i;
    el._outlineWall = null;
    if ((event.key === "Delete" || event.key === "Backspace") && target.points.length > 3) {
      event.preventDefault();
      el._outlineCorner = null;
      saveRoom(el, deleteCorner(target.points, i));
      return;
    }
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    const [x, z] = target.points[i];
    const to = [Math.round((x + move[0] * step) * 1000) / 1000, Math.round((z + move[1] * step) * 1000) / 1000];
    saveRoom(el, moveCorner(target.points, i, to, event.shiftKey), { focus: `.o-corner[data-corner="${i}"]` });
    return;
  }
  const i = Number(wallLine.dataset.wall);
  const [a, b] = [target.points[i], target.points[(i + 1) % target.points.length]];
  const level = Math.abs(a[1] - b[1]) < 1e-6;
  const move = moves[event.key];
  // A level wall moves up and down, an upright one left and right.
  if (!move || (level ? !move[1] : !move[0])) return;
  event.preventDefault();
  const { points, wall } = moveOutlineWall(target.points, i, (level ? move[1] : move[0]) * step);
  el._outlineWall = wall;
  el._outlineCorner = null;
  saveRoom(el, points, { focus: `.o-wall[data-wall="${wall}"]` });
}

/** The editor's layer of the drawn plan: the selected room's handles, on top. */
export const outlineLayer = {
  svg(el, { floor, px, editing }) {
    return editing ? outlineHandles(el, floor, px) : "";
  },
  click: (el, event) => el._outlines && outlineClick(el, event),
  key(el, event) {
    if (!el._outlines) return false;
    // Mid-drag no key does anything (Escape is taken before this).
    if (el._cancelDrag) {
      event.preventDefault();
      return true;
    }
    outlineKey(el, event);
    return true;
  },
  pointerdown(el, event) {
    if (!el._outlines) return false;
    outlinePointer(el, event);
    return true;
  },
};
