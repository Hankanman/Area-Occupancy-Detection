// The drawn plan (#970): the stored plan to scale, built up in layers.

import { carriedLayer, carriedNote, focusedCarried } from "./floor-plan-carried.js";
import { coverageLegend } from "./floor-plan-coverage.js";
import { floorView, floorsUpdate, focusedTab, hideElsewhere, revealFloor } from "./floor-plan-floors.js";
import { paint, seeInSide, uncover } from "./floor-plan-frame.js";
import { layoutLabels } from "./floor-plan-labels.js";
import { liveLayer } from "./floor-plan-live.js";
import { guideFloors, osmLayer, outlineLegend } from "./floor-plan-osm.js";
import { moveBar, moving, osmMoveLayer } from "./floor-plan-osm-move.js";
import { addButtons, openingBar, openingEditLayer, withDraft } from "./floor-plan-opening-edit.js";
import { assumedLegend, openingLegend, openingsLayer } from "./floor-plan-openings.js";
import { focusedDevice, placementsLayer } from "./floor-plan-placements.js";
import { positionsLayer, positionsLegend } from "./floor-plan-position.js";
import { focusedHandle, keptFloors, outlineBar, outlineLayer } from "./floor-plan-outline.js";
import { pictureEditLayer, pictureLayer } from "./floor-plan-picture.js";
import { floorControls, resketchLayer } from "./floor-plan-resketch.js";
import { addSection, roomControls, roomEditLayer } from "./floor-plan-rooms.js";
import { PX_PER_M, escape, roomState } from "./floor-plan-shared.js";
import { traceLayer } from "./floor-plan-trace.js";
import { HOME_FLOOR } from "./room-edit.js";
import { bounds, drawnBy, drawnFloors, notOnPlan, pathOf, shownPlain, wallStrokes, wallThickness } from "./plan-geometry.js";

/** The boxes whose typing a redraw must keep. */
const TYPED = ["length", "opening-width", "room-name", "add-name", "picture-length", "picture-rotation", "trace-name"];

/**
 * Space round the rooms (metres), the same in every mode so none moves the
 * plan: room for the outside walls, a door swinging out, and a room dragged.
 */
export const MARGIN = 1;
/** Round it while a room is drawn (#942): the one time the plan is refitted. */
const DRAW_MARGIN = 3;

/**
 * The stored plan as it is (#970): each floor's rooms as their own
 * outlines, to one scale and in one frame, one floor shown at a time. Rooms of AOD areas take their live state, the rest
 * are drawn as the house, outdoor ones as open ground.
 */
export function renderDrawn(el) {
  const plan = el._plan;
  const editing = el._outlines;
  el._osmMove = moving(el);
  // Redrawing replaces the handles: focus goes back to the same one. A
  // length, width or name being typed is kept too.
  const typing = editing ? el.shadowRoot.activeElement : null;
  // The new room's name is redrawn with what was typed, so it looks unchanged
  // the second time: its caret is kept all the same.
  const typed =
    typing && TYPED.includes(typing.name) && (typing.value !== typing.defaultValue || (typing.name === "add-name" && !el._focusAfter))
      ? { name: typing.name, value: typing.value, caret: [typing.selectionStart, typing.selectionEnd], wall: el._outlineWall, opening: el._opening, room: el._outlineRoom }
      : null;
  // `_owed`: focus sent somewhere that couldn't take it yet. Devices keep it
  // in the plain view too, where they're buttons (#937).
  const due = editing ? DRAWN_LAYERS.map((layer) => layer.focus?.(el)).find(Boolean) : null;
  const focusAfter = typed ? null : due ?? el._focusAfter ?? focusedTab(el) ?? (editing ? (focusedHandle(el) ?? el._owed) : (focusedDevice(el) ?? focusedCarried(el) ?? (el.devices ? el._owed : null)));
  el._focusAfter = null;
  // The room and the opening being edited, as they're being drawn.
  const shaped = el._outlinePoints
    ? keptFloors(el).map((f) => ({
        ...f,
        rooms: f.rooms.map((r) => (r.id === el._outlineRoom ? { ...r, points: el._outlinePoints } : r)),
      }))
    : keptFloors(el);
  const building = editing ? { ...plan.building, floors: withDraft(el, shaped) } : plan.building;
  const every = drawnFloors(building, plan.areas, plan.floors);
  // A floor kept only for a hidden picture has nothing to show outside the editor.
  const floors = guideFloors(
    every.filter((f) => editing || shownPlain(f)),
    plan.building
  );
  // The outside walls, drawn outward from the outlines.
  const wall = wallThickness(plan.building);
  el._wall = wall;
  el._floorOf = new Map();
  el._labels = new Map();
  const missing = notOnPlan(plan.building, plan.areas);
  // One frame for every floor, taking in all of them, so flipping keeps
  // stairs and outer walls exactly in place. While something is dragged it
  // stays put: one that followed the rooms would slide the plan about under
  // the pointer.
  if (floors.length && (!el._dragging || !el._frame)) {
    // Stacked, the frame grows round the corners instead (traceLayer.points).
    const margin = Math.max(wall, el._trace && el._fills ? DRAW_MARGIN : MARGIN);
    const boxes = guideFloors(every, plan.building).map((floor) => {
      // Devices may be outside every room: the frame holds them too.
      const own = bounds([...floor.rooms.flatMap((r) => r.points), ...DRAWN_LAYERS.flatMap((layer) => layer.points?.(el, floor) ?? [])]);
      return [[own.minX - margin, own.minZ - margin], [own.maxX + margin, own.maxZ + margin]];
    });
    const all = bounds(boxes.flat());
    el._frame = { x: all.minX, z: all.minZ, width: (all.maxX - all.minX) * PX_PER_M, height: (all.maxZ - all.minZ) * PX_PER_M };
  }
  for (const floor of floors) el._frames[floor.id] = el._frame;
  const shown = floorView(
    el,
    floors.map((floor) => ({
      id: floor.id,
      ha: floor.ha,
      name: floor.name,
      icon: floor.icon,
      level: floor.level,
      areas: [
        ...floor.rooms.map((r) => r.area_id).filter(Boolean),
        // Areas on no Home Assistant floor belong to AOD's own home floor.
        ...missing.filter((a) => (floor.ha ? a.floor_id === floor.ha : !a.floor_id && HOME_FLOOR.test(floor.id))).map((a) => a.area_id),
      ],
    }))
  );
  el._views = [];
  // Per floor, what goes in the row of controls and in the right-hand place.
  let tools = "";
  let beside = "";
  const html = floors.map((floor, index) => {
    const origin = el._frames[floor.id];
    const { width, height } = origin;
    const px = ([x, z]) => [(x - origin.x) * PX_PER_M, (z - origin.z) * PX_PER_M];
    // Listed top first, so the floor under this one is the next lower with
    // walls. One at the same height (floors with no level) isn't under it.
    const under = editing ? floors.slice(index + 1).find((lower) => lower.elevation < floor.elevation && lower.rooms.some((r) => !r.outdoor)) : null;
    const view = { floor, under, px, origin, wall, editing };
    el._views.push(view);
    // The re-sketch question goes beside the plan, its button staying put.
    const asked = editing && el._resketch === floor.id;
    const own = editing ? floorControls(el, floor) : "";
    const controls =
      (asked ? `<button type="button" class="floor-action" disabled>Re-sketch this floor</button>` : own) +
      (editing ? DRAWN_LAYERS.map((layer) => layer.title?.(el, floor) ?? "").join("") : "");
    // With tabs, they name it.
    const named = floor.name && floors.length < 2;
    if (named || controls) {
      tools += `<div class="floor-title" ${shown.aside(floor.id)}>${named && floor.icon ? `<ha-icon icon="${escape(floor.icon)}"></ha-icon>` : ""}${named ? escape(floor.name) : ""}${controls}</div>`;
    }
    const panels = (asked ? own : "") + DRAWN_LAYERS.map((layer) => (layer.above?.(el, floor) ?? "") + (layer.below?.(el, floor) ?? "")).join("");
    if (panels) beside += `<div ${shown.aside(floor.id)}>${panels}</div>`;
    return `
        <section class="floor" ${shown.section(floor.id)}>
          <div class="scroller">
            <div class="plan${el._osmMove ? " osm-moving" : ""}" data-floor="${escape(floor.id)}" data-width="${width}" data-height="${height}" style="width:${width}px; height:${height}px">
              <svg class="drawn${floor.picture && !floor.picture.hidden ? ` with-picture${el._pic?.open === floor.id ? " tracing" : ""}` : ""}" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
                <defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                  <rect width="7" height="7" fill="var(--card-background-color, #fff)"></rect>
                  <line class="hatch-lines" x1="0" y1="0" x2="0" y2="7"></line></pattern></defs>
                ${DRAWN_LAYERS.map((layer) => layer.svg?.(el, view) ?? "").join("\n                ")}
              </svg>
              <svg class="links pulses" width="${width}" height="${height}" aria-hidden="true"></svg>
              ${DRAWN_LAYERS.map((layer) => layer.html?.(el, view) ?? "").join("")}
              <svg class="names" width="${width}" height="${height}" aria-hidden="true"></svg>
            </div>
          </div>
        </section>`;
  });
  const listed = missing.length
    ? `<div class="offplan"><span>Not on the plan:</span>${missing
        .map(
          (a) =>
            `<button class="chip" data-area-id="${escape(a.area_id)}" data-area-name="${escape(a.area_name)}"><span>${escape(a.area_name)}</span><span class="pct"></span></button>`
        )
        .join("")}</div>`
    : "";
  const offplan = editing ? addSection(el) : listed;
  const untracked = floors.some((f) => f.rooms.some((r) => !r.area && !r.outdoor));
  // Ground of a known kind has its own colour, and its name on it.
  const outdoor = floors.some((f) => f.rooms.some((r) => r.outdoor && !r.ground));
  const bar = editing ? moveBar(el) || openingBar(el) || outlineBar(el, addButtons(), roomControls(el)) : "";
  const foot = editing ? DRAWN_LAYERS.map((layer) => layer.foot?.(el, floors) ?? "").join("") : "";
  // Placing devices, the right-hand place is the device list's alone.
  const key = el.devices
    ? ""
    : `<div class="legend">
        <span><i class="tile s-active" style="position:static;width:14px;height:10px;padding:0"></i>Someone moving</span>
        <span><i class="tile s-still" style="position:static;width:14px;height:10px;padding:0"></i>Someone still, or occupied</span>
        <span><i class="tile" style="position:static;width:14px;height:10px;padding:0"></i>Empty</span>
        <span><i class="tile s-phantom" style="position:static;width:14px;height:10px;padding:0"></i>Motion it doesn't trust</span>
        <span><i class="k-hold"></i>Staying occupied</span>
        ${untracked ? `<span><i class="k-untracked"></i>Not tracked by Area Occupancy</span>` : ""}
        ${outdoor ? `<span><i class="k-outdoor"></i>Outdoor</span>` : ""}
        ${openingLegend(plan.building)}
        ${assumedLegend(floors, wall)}
        ${coverageLegend(el)}
        ${positionsLegend(el)}
        ${outlineLegend(plan.building)}
        <span class="scale">${drawnBy(plan) ? `From ${drawnBy(plan)}, to scale` : "To scale"}</span>
      </div>`;
  paint(el, {
    bar: tools,
    view: `<div class="floor-view">${shown.tabs}<div class="floors">${html.join("")}</div></div>`,
    // A refusal's reason heads what's picked, and sticks in view.
    mid: (editing ? `<div class="note" role="status">${escape(el._note || "")}</div>` : "") + bar + beside + foot,
    foot: offplan + carriedNote(el) + key,
  });
  el._fit();
  drawnUpdate(el);
  drawnStates(el);
  hideElsewhere(el);
  el._owed = focusAfter;
  if (focusAfter) focusSoon(el, focusAfter);
  uncover(el);
  const same = typed && typed.wall === el._outlineWall && typed.opening === el._opening && typed.room === el._outlineRoom;
  if (same) {
    const input = el.shadowRoot.querySelector(`input[name="${typed.name}"]`);
    if (input) {
      input.value = typed.value;
      input.focus({ preventScroll: true });
      if (typed.caret[0] !== null && typed.caret[0] !== undefined) input.setSelectionRange?.(...typed.caret);
    }
  }
}

/**
 * Focus a handle by its selector. In a card the page has just made, nothing
 * can take focus until the card renders its slot, a frame or two later:
 * try again for a few frames, unless focus has moved on meanwhile.
 */
function focusSoon(el, selector, tries = 4) {
  // What had it may have gone (a room removed, a chip used up): the bar then.
  const target = el.shadowRoot.querySelector(selector) ?? (el._outlines ? el.shadowRoot.querySelector(".editor") : null);
  if (!target) return;
  // It may be on another floor than the one shown.
  revealFloor(el, target);
  // A component not yet rendered (ha-switch) throws instead: it's tried again.
  try {
    target.focus({ preventScroll: true });
  } catch (error) {
    // Tried again below.
  }
  if (el.shadowRoot.activeElement === target || tries <= 0) {
    seeInSide(el, target);
    el._owed = null;
    return;
  }
  requestAnimationFrame(() => {
    const active = el.shadowRoot.activeElement;
    if (active && el.shadowRoot.contains(active)) {
      el._owed = null;
      return;
    }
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
    const ground = node.dataset.outdoor ? ` outdoor${node.dataset.ground ? ` g-${node.dataset.ground}` : ""}` : "";
    node.setAttribute("class", `${isRoom ? "room" : "chip"}${ground} s-${state.key}${holding ? " holding" : ""}${selected ? ` selected${el._outlineBad ? " bad" : ""}` : ""}`);
    const pct = live ? `${Math.round(Number(live.probability ?? 0) * 100)}%` : "";
    const detail = node.querySelector(isRoom ? ".detail" : ".pct");
    if (detail) detail.textContent = isRoom ? [state.label, pct].filter(Boolean).join(" · ") : pct;
    const named = node.dataset.name ? `${node.dataset.name}, ${node.dataset.areaName}` : node.dataset.areaName;
    node.setAttribute("aria-label", `${named}: ${state.label}${pct ? `, ${pct}` : ""}`);
  }
  // The words have changed width, perhaps.
  layoutLabels(el);
}

/** One room: its outline, name and, if AOD tracks it, its figures. */
function roomSvg(el, { floor, px, origin, editing }, room) {
  const [lx, ly] = px(room.label);
  const tracked = Boolean(room.area);
  if (tracked) {
    el._floorOf.set(room.area_id, floor.id);
    // An area with a room indoors and one out: the pulse ends indoors.
    if (!room.outdoor || !el._labels.has(room.area_id)) el._labels.set(room.area_id, [lx, ly]);
  }
  // While edited every room can be picked; otherwise only an area's opens.
  const picks = editing ? ` data-room-id="${escape(room.id)}"` : "";
  const attrs = tracked
    ? ` data-area-id="${escape(room.area_id)}" data-area-name="${escape(room.area.area_name)}" tabindex="0" role="button"${picks}`
    : `${picks}${editing ? ` tabindex="0" role="button"` : ""} aria-label="${escape(room.name)}"`;
  // A small room (a WC) shows its name alone.
  const detail = tracked && room.size >= 2.5 ? `<text class="detail" x="${lx}" y="${ly + 16}"></text>` : "";
  const kind = `${tracked ? "" : " untracked"}${room.outdoor ? " outdoor" : ""}${room.ground ? ` g-${room.ground}` : ""}`;
  const ground = `${room.outdoor ? ` data-outdoor="true"` : ""}${room.ground ? ` data-ground="${room.ground}"` : ""}${tracked && room.name !== room.area.area_name ? ` data-name="${escape(room.name)}"` : ""}`;
  return `
            <g data-room="${escape(room.id)}" class="room${kind}${editing && room.id === el._outlineRoom ? ` selected${el._outlineBad ? " bad" : ""}` : ""}"${attrs}${ground}>
              <title>${escape(room.name)}${tracked ? "" : " (not tracked by Area Occupancy)"}</title>
              <path d="${pathOf(room.points, origin, PX_PER_M)}"></path>
              <text class="name" x="${lx}" y="${detail ? ly - 2 : ly + 5}">${escape(room.name)}</text>
              ${detail}
            </g>`;
}

/** The room being dragged is drawn over the others, a garden included. */
const dragged = (el, room) => Boolean(el._outlines && el._dragging && room.id === el._outlineRoom);

/** Open ground (gardens, drives): under the house, with no walls. */
const groundLayer = {
  svg(el, view) {
    return `<g class="ground">${view.floor.rooms
      .filter((r) => r.outdoor && !dragged(el, r))
      .map((room) => roomSvg(el, view, room))
      .join("")}</g>`;
  },
};

/**
 * The walls under the rooms, drawn a wall thick either side of their lines.
 * All in one path: paths laid over each other darken their soft edges where
 * they overlap, which shows as little steps along a wall (#1013).
 */
const wallsLayer = {
  svg(el, { floor, origin, wall }) {
    const lines = wallStrokes(floor.rooms.filter((r) => !r.outdoor).map((r) => r.points));
    const d = lines.map(({ points, closed }) => pathOf(points, origin, PX_PER_M, closed)).join(" ");
    return `<g class="walls" style="stroke-width:${2 * wall * PX_PER_M}px">${d ? `<path d="${d}"></path>` : ""}</g>`;
  },
};

/** The house's rooms, and every room's live state. */
const roomsLayer = {
  svg(el, view) {
    return view.floor.rooms
      .filter((r) => !r.outdoor || dragged(el, r))
      .sort((a, b) => dragged(el, a) - dragged(el, b))
      .map((room) => roomSvg(el, view, room))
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
 * The walls of the floor below, to line this one's up with (#940): a thin, faint
 * line while shapes are edited. Only a picture: never named, coloured,
 * focused or pressed. Over the rooms, as their fill would hide a wall that's
 * slightly out, which is the one to see.
 */
const belowLayer = {
  svg(el, { under, origin }) {
    if (!under) return "";
    const walls = under.rooms.filter((r) => !r.outdoor).map((r) => pathOf(r.points, origin, PX_PER_M));
    return `<path class="floor-below" d="${walls.join(" ")}" aria-hidden="true"></path>`;
  },
};

/**
 * The drawn plan's layers, bottom first: each draws its own SVG in every
 * floor, and takes events from the top down. A layer is an object with any of:
 *
 * - `svg(el, view)`: its markup for one floor, normally one `<g>` with a class
 *   of its own. `view` is {floor (from drawnFloors), under (the floor below it, while edited), px ([x, z] metres to
 *   pixels), origin, wall (thickness, metres), editing}.
 * - `html(el, view)`: markup over the SVG, for what isn't drawn in it.
 * - `points(el, floor)`: places ([x, z] metres) the floor's frame must take
 *   in besides its rooms.
 * - `title(el, floor)`: the floor's buttons, in the row over the plan.
 * - `above(el, floor)` and `below(el, floor)`: its panels, beside the plan.
 * - `foot(el, floors)`: controls for all the floors, beside the plan, while
 *   editing.
 * - `focus(el)`: a selector for what should have focus now, or null.
 * - `update(el)`: the live areas (el._live) changed, or the plan was redrawn.
 * - `states(el)`: Home Assistant's states (el._hass) changed, or a redraw.
 * - `click`, `change`, `input`, `key`, `move` and `pointerdown`, each `(el, event)`: true when
 *   the event was its own, which stops the layers below (and, for a click,
 *   the room's area being opened) from seeing it.
 *
 * The editors stay on top: while they are on, the shape editor takes every key
 * and press the door and window editor above it leaves. Devices (#936) are
 * above them all, as their events are only theirs while devices are placed;
 * using them in the plain view (#937) is the layer over that. A room being
 * drawn (#942) is last, to take each press.
 */
export const DRAWN_LAYERS = [pictureLayer, osmLayer, groundLayer, wallsLayer, roomsLayer, belowLayer, openingsLayer, positionsLayer, outlineLayer, openingEditLayer, roomEditLayer, resketchLayer, pictureEditLayer, placementsLayer, liveLayer, carriedLayer, osmMoveLayer, traceLayer];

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
  floorsUpdate(el);
  for (const layer of DRAWN_LAYERS) layer.update?.(el);
}

/** The layers' view of Home Assistant's states. */
export function drawnStates(el) {
  for (const layer of DRAWN_LAYERS) layer.states?.(el);
}
