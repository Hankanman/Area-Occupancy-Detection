// The drawn plan (#970): the stored plan to scale, built up in layers.

import { addButtons, openingBar, openingEditLayer, withDraft } from "./floor-plan-opening-edit.js";
import { openingsLayer } from "./floor-plan-openings.js";
import { firstRooms, focusedHandle, keptFloors, outlineBar, outlineLayer } from "./floor-plan-outline.js";
import { PX_PER_M, escape, roomState } from "./floor-plan-shared.js";
import { drawnFloors, notOnPlan, pathOf, planBounds, wallThickness } from "./plan-geometry.js";

/** Space round each floor while it's edited, to drag a room into (metres). */
const EDIT_MARGIN = 1.5;

/**
 * The stored plan as it is (#970): each floor's rooms as their own
 * outlines, to one scale. Read-only; rooms of AOD areas take their live
 * state, the rest are drawn as the house.
 */
export function renderDrawn(el) {
  const plan = el._plan;
  const editing = el._outlines;
  // Redrawing replaces the handles: focus goes back to the same one. A
  // length or width being typed is kept too.
  const typing = editing ? el.shadowRoot.activeElement : null;
  const typed =
    typing?.matches?.(".editor input") && typing.value !== typing.defaultValue
      ? { name: typing.name, wall: el._outlineWall, opening: el._opening, value: typing.value }
      : null;
  const focusAfter = typed ? null : el._focusAfter ?? (editing ? focusedHandle(el) : null);
  el._focusAfter = null;
  // The room and the opening being edited, as they're being drawn.
  const shaped = el._outlinePoints
    ? keptFloors(el).map((f) => ({
        ...f,
        rooms: f.rooms.map((r) => (r.id === el._outlineRoom ? { ...r, points: el._outlinePoints } : r)),
      }))
    : keptFloors(el);
  const building = editing ? { ...plan.building, floors: withDraft(el, shaped) } : plan.building;
  const floors = drawnFloors(building, plan.areas, plan.floors);
  const editable = editing ? new Set([...firstRooms(plan).values()].map((r) => r.id)) : new Set();
  // The outside walls, drawn outward from the outlines, and the room they
  // need round the plan.
  const wall = wallThickness(plan.building);
  el._floorOf = new Map();
  el._labels = new Map();
  const html = floors.map((floor) => {
    // Each floor is framed on its own rooms, so a detached garage on the
    // ground floor doesn't leave an empty band on the floor above. The
    // margin takes the outside walls, and a door swinging out through one.
    // While something is dragged the frame stays put: one that followed the
    // rooms would slide the plan about under the pointer.
    if (!el._dragging || !el._frames[floor.id]) {
      const own = planBounds([floor]);
      const margin = Math.max(wall, ...DRAWN_LAYERS.map((layer) => layer.margin?.(floor, wall) ?? 0)) + (editing ? EDIT_MARGIN : 0);
      el._frames[floor.id] = {
        x: own.minX - margin,
        z: own.minZ - margin,
        width: (own.maxX - own.minX + 2 * margin) * PX_PER_M,
        height: (own.maxZ - own.minZ + 2 * margin) * PX_PER_M,
      };
    }
    const origin = el._frames[floor.id];
    const { width, height } = origin;
    const px = ([x, z]) => [(x - origin.x) * PX_PER_M, (z - origin.z) * PX_PER_M];
    const view = { floor, px, origin, wall, editing, editable };
    const title = floor.name
      ? `<div class="floor-title">${floor.icon ? `<ha-icon icon="${escape(floor.icon)}"></ha-icon>` : ""}${escape(floor.name)}</div>`
      : "";
    return `
        <section class="floor">
          ${title}
          <div class="scroller">
            <div class="plan" data-floor="${escape(floor.id)}" data-width="${width}" style="width:${width}px; height:${height}px">
              <svg class="drawn" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
                <defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                  <rect width="7" height="7" fill="var(--card-background-color, #fff)"></rect>
                  <line class="hatch-lines" x1="0" y1="0" x2="0" y2="7"></line></pattern></defs>
                ${DRAWN_LAYERS.map((layer) => layer.svg(el, view)).join("\n                ")}
              </svg>
              <svg class="links pulses" width="${width}" height="${height}" aria-hidden="true"></svg>
            </div>
          </div>
        </section>`;
  });
  const missing = notOnPlan(plan.building, plan.areas);
  const offplan = missing.length
    ? `<div class="offplan"><span>${editing ? "Add to the plan:" : "Not on the plan:"}</span>${missing
        .map((a) =>
          editing
            ? `<button class="chip add" data-add-room="${escape(a.area_id)}"><ha-icon icon="mdi:plus"></ha-icon><span>${escape(a.area_name)}</span></button>`
            : `<button class="chip" data-area-id="${escape(a.area_id)}" data-area-name="${escape(a.area_name)}"><span>${escape(a.area_name)}</span><span class="pct"></span></button>`
        )
        .join("")}</div>`
    : "";
  const untracked = floors.some((f) => f.rooms.some((r) => !r.area));
  // The bar above the plan stays as it is mid-drag, for the same reason:
  // another height would move the plan, and that would read as a drag.
  if (!el._dragging) {
    el._bar = editing ? `<div class="note" role="status">${escape(el._note || "")}</div>${openingBar(el) || outlineBar(el, addButtons())}` : "";
  }
  el.shadowRoot.innerHTML = `
      ${el._bar ?? ""}
      <div class="floors">${html.join("")}</div>
      ${offplan}
      <div class="legend">
        <span><i class="tile s-active" style="position:static;width:14px;height:10px;padding:0"></i>Someone moving</span>
        <span><i class="tile s-still" style="position:static;width:14px;height:10px;padding:0"></i>Someone still, or occupied</span>
        <span><i class="tile" style="position:static;width:14px;height:10px;padding:0"></i>Empty</span>
        <span><i class="tile s-phantom" style="position:static;width:14px;height:10px;padding:0"></i>Motion it doesn't trust</span>
        <span><i class="k-hold"></i>Staying occupied</span>
        ${untracked ? `<span><i class="k-untracked"></i>Not tracked by Area Occupancy</span>` : ""}
        <span class="scale">${plan.source === "neonplan" ? "From NeonPlan 3D, to scale" : "To scale"}</span>
      </div>`;
  el._fit();
  drawnUpdate(el);
  drawnStates(el);
  if (focusAfter) focusSoon(el, focusAfter);
  if (typed && typed.wall === el._outlineWall && typed.opening === el._opening) {
    const input = el.shadowRoot.querySelector(`.editor input[name="${typed.name}"]`);
    if (input) {
      input.value = typed.value;
      input.focus({ preventScroll: true });
    }
  }
}

/**
 * Focus a handle by its selector. In a card the page has just made, nothing
 * can take focus until the card renders its slot, a frame or two later:
 * try again for a few frames, unless focus has moved on meanwhile.
 */
function focusSoon(el, selector, tries = 4) {
  const target = el.shadowRoot.querySelector(selector);
  if (!target) return;
  target.focus({ preventScroll: true });
  if (el.shadowRoot.activeElement === target || tries <= 0) return;
  requestAnimationFrame(() => {
    const active = el.shadowRoot.activeElement;
    if (active && el.shadowRoot.contains(active)) return;
    focusSoon(el, selector, tries - 1);
  });
}

/** The drawn plan's colours and figures from the live data. */
function updateRooms(el) {
  for (const node of el.shadowRoot.querySelectorAll(".room[data-area-id], .chip[data-area-id]")) {
    const live = el._live.get(node.dataset.areaId);
    const state = roomState(live);
    const isRoom = node.classList.contains("room");
    const holding = live?.method === "tracker" && live?.tracker?.holding;
    const selected = isRoom && el._outlines && node.dataset.roomId === el._outlineRoom;
    node.setAttribute("class", `${isRoom ? "room" : "chip"} s-${state.key}${holding ? " holding" : ""}${selected ? ` selected${el._outlineBad ? " bad" : ""}` : ""}`);
    const pct = live ? `${Math.round(Number(live.probability ?? 0) * 100)}%` : "";
    const detail = node.querySelector(isRoom ? ".detail" : ".pct");
    if (detail) detail.textContent = isRoom ? [state.label, pct].filter(Boolean).join(" · ") : pct;
    node.setAttribute("aria-label", `${node.dataset.areaName}: ${state.label}${pct ? `, ${pct}` : ""}`);
  }
}

/** The walls under the rooms: every outline drawn a wall thick. */
const wallsLayer = {
  svg(el, { floor, origin, wall }) {
    return `<g class="walls" style="stroke-width:${2 * wall * PX_PER_M}px">${floor.rooms
      .map((room) => `<path d="${pathOf(room.points, origin, PX_PER_M)}"></path>`)
      .join("")}</g>`;
  },
};

/** The rooms themselves, and their live state. */
const roomsLayer = {
  svg(el, { floor, px, origin, editing, editable }) {
    // One being dragged goes on top, so it can be seen over another.
    const dragged = (room) => Boolean(editing && el._dragging && room.id === el._outlineRoom);
    return [...floor.rooms]
      .sort((a, b) => dragged(a) - dragged(b))
      .map((room) => {
        const [lx, ly] = px(room.label);
        const tracked = Boolean(room.area);
        if (tracked) {
          el._floorOf.set(room.area_id, floor.id);
          el._labels.set(room.area_id, [lx, ly]);
        }
        const attrs = tracked
          ? ` data-area-id="${escape(room.area_id)}" data-area-name="${escape(room.area.area_name)}" tabindex="0" role="button"${
              editable.has(room.id) ? ` data-room-id="${escape(room.id)}"` : ""
            }`
          : ` aria-label="${escape(room.name)}"`;
        // A small room (a WC) shows its name alone.
        const detail = tracked && room.size >= 2.5 ? `<text class="detail" x="${lx}" y="${ly + 16}"></text>` : "";
        return `
            <g class="room${tracked ? "" : " untracked"}${editing && room.id === el._outlineRoom ? ` selected${el._outlineBad ? " bad" : ""}` : ""}"${attrs}>
              <title>${escape(room.name)}${tracked ? "" : " (not tracked by Area Occupancy)"}</title>
              <path d="${pathOf(room.points, origin, PX_PER_M)}"></path>
              <text class="name" x="${lx}" y="${detail ? ly - 2 : ly + 5}">${escape(room.name)}</text>
              ${detail}
            </g>`;
      })
      .join("");
  },
  update: updateRooms,
  // Enter or Space opens the room's area, as a click does.
  key(el, event) {
    if ((event.key !== "Enter" && event.key !== " ") || !event.target.closest?.(".room[data-area-id]")) return false;
    event.preventDefault();
    el._onClick(event);
    return true;
  },
};

/**
 * The drawn plan's layers, bottom first: each draws its own SVG in every
 * floor, and takes events from the top down. A layer is an object with any of:
 *
 * - `svg(el, view)`: its markup for one floor, normally one `<g>` with a class
 *   of its own. `view` is {floor (from drawnFloors), px ([x, z] metres to
 *   pixels), origin, wall (thickness, metres), editing, editable (room ids)}.
 * - `margin(floor, wall)`: metres it needs drawn round the floor's rooms.
 * - `update(el)`: the live areas (el._live) changed, or the plan was redrawn.
 * - `states(el)`: Home Assistant's states (el._hass) changed, or a redraw.
 * - `click`, `change`, `key` and `pointerdown`, each `(el, event)`: true when
 *   the event was its own, which stops the layers below (and, for a click,
 *   the room's area being opened) from seeing it.
 *
 * The editors stay on top: while they are on, the shape editor takes every key
 * and press the door and window editor above it leaves.
 */
export const DRAWN_LAYERS = [wallsLayer, roomsLayer, openingsLayer, outlineLayer, openingEditLayer];

/** Offer an event to the layers, the top one first. True when one took it. */
export function drawnEvent(el, type, event) {
  // Another finger down mid-drag: a pinch, not a drag. It goes back.
  if (type === "pointerdown" && el._cancelDrag) {
    event.preventDefault();
    el._cancelDrag();
    return true;
  }
  // No key does anything to what's being dragged (Escape is dragging()'s).
  if (type === "key" && el._cancelDrag) {
    event.preventDefault();
    return true;
  }
  for (let i = DRAWN_LAYERS.length - 1; i >= 0; i -= 1) {
    if (DRAWN_LAYERS[i][type]?.(el, event)) return true;
  }
  return false;
}

/** The layers' colours and figures from the live data. */
export function drawnUpdate(el) {
  for (const layer of DRAWN_LAYERS) layer.update?.(el);
}

/** The layers' view of Home Assistant's states. */
export function drawnStates(el) {
  for (const layer of DRAWN_LAYERS) layer.states?.(el);
}
