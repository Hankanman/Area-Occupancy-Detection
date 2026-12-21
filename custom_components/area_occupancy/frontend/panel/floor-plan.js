// The Occupancy page's floor plan: a sketch of the home, one per floor.
//
// Where the rooms go is floor-layout.js: from each area's purpose and
// neighbours it sketches a plausible home in metres (rooms their usual size,
// one outline shared by every floor, neighbours with a wall for a door
// between them, the garden behind and the driveway in front). This draws
// it: rooms to scale, walls where rooms meet, a door where they are
// neighbours. Admins can swap rooms round to fix it; what they settle on is
// saved for everyone in centimetres (the page's own Store, not area config),
// so the same plan can later carry real measurements.
//
// On top: each room's colour is what decides it thinks now (the room
// tracker's moving / still / empty / motion it doesn't trust, or decay's
// occupied / clear), a bar shows the probability against the switch-on and
// clear levels, and a pulse runs between neighbours when someone moves from
// one into the other.

import { sheet } from "./styles.js";
import {
  DOOR_WIDTH,
  MIN_ROOM_SIDE,
  apart,
  kinds,
  layoutHome,
  moveWall,
  resizeRoom,
  sharedWall,
  swapRooms,
  toSaved,
  walls,
} from "./floor-layout.js";
import {
  FINE,
  GRID,
  deleteCorner,
  insertCorner,
  isRectangle,
  lShape,
  moveCorner,
  moveOutlineWall,
  newRoom,
  setWallLength,
  snapTo,
  wallLengths,
  wallLines,
} from "./outline-edit.js";
import { drawnFloors, isDrawn, notOnPlan, pathOf, placeOpenings, planBounds } from "./plan-geometry.js";

/** States of a door or window sensor (or a garage door's cover) that mean open. */
const OPEN_STATES = new Set(["on", "open", "opening", "closing"]);
/** States that say nothing about the door: neither open nor shut. */
const NO_STATE = new Set([undefined, "unavailable", "unknown"]);

/**
 * A placed door or window (placeOpenings) as SVG, `px` mapping metres to
 * pixels. The cut clears the wall across its width; a door adds its leaf
 * and swing, a window its frame and glass, a garage door a dashed line.
 */
function openingSvg(o, px, room) {
  const at = (base, along, into) => [base[0] + o.u[0] * along + o.n[0] * into, base[1] + o.u[1] * along + o.n[1] * into];
  const pt = (p) => px(p).map((v) => v.toFixed(1)).join(",");
  const half = o.width / 2;
  // A hair into each room, to clear the rooms' own edges too.
  const lip = 0.02;
  const cut = [at(o.c, -half, lip), at(o.c, half, lip), at(o.c, half, -o.depth - lip), at(o.c, -half, -o.depth - lip)];
  let body = "";
  if (o.type === "window") {
    const face = [at(o.c, -half, 0), at(o.c, half, 0), at(o.c, half, -o.depth), at(o.c, -half, -o.depth)];
    body = `<polygon class="frame" points="${face.map(pt).join(" ")}"></polygon>
      <line class="glass" x1="${px(at(o.c, -half, -o.depth / 2))[0]}" y1="${px(at(o.c, -half, -o.depth / 2))[1]}" x2="${px(at(o.c, half, -o.depth / 2))[0]}" y2="${px(at(o.c, half, -o.depth / 2))[1]}"></line>`;
  } else if (o.type === "garage") {
    const [a, b] = [px(at(o.c, -half, -o.depth / 2)), px(at(o.c, half, -o.depth / 2))];
    body = `<line class="garage" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"></line>`;
  } else {
    // The leaf drawn open, square to the wall, on the side it swings to;
    // its arc runs from the leaf's end back to the frame it closes on.
    const into = o.swing === "in" ? 1 : -1;
    const face = o.swing === "in" ? 0 : -o.depth;
    const leaf = o.leaves === 2 ? half : o.width;
    const hinges = o.leaves === 2 ? [1, -1] : [1];
    for (const side of hinges) {
      const h = [o.toHinge[0] * side, o.toHinge[1] * side];
      const hinge = [o.c[0] + h[0] * half + o.n[0] * face, o.c[1] + h[1] * half + o.n[1] * face];
      const end = [hinge[0] + o.n[0] * into * leaf, hinge[1] + o.n[1] * into * leaf];
      const shut = [hinge[0] - h[0] * leaf, hinge[1] - h[1] * leaf];
      const [H, E, S] = [px(hinge), px(end), px(shut)];
      const r = Math.hypot(E[0] - H[0], E[1] - H[1]);
      const cross = (E[0] - H[0]) * (S[1] - H[1]) - (E[1] - H[1]) * (S[0] - H[0]);
      body += `<line class="leaf" x1="${H[0]}" y1="${H[1]}" x2="${E[0]}" y2="${E[1]}"></line>
        <path class="swing" d="M${E[0]},${E[1]} A${r},${r} 0 0 ${cross > 0 ? 1 : 0} ${S[0]},${S[1]}"></path>`;
    }
  }
  const kind = o.type === "window" ? "Window" : o.type === "garage" ? "Garage door" : "Door";
  const name = room ? `${kind}, ${room}` : kind;
  const link = o.contact ? ` data-entity="${escape(o.contact)}" data-name="${escape(name)}" tabindex="0" role="button"` : "";
  return `<g class="opening o-${o.type}"${link}><title>${escape(name)}${o.contact ? ` · ${escape(o.contact)}` : ""}</title>
    <polygon class="cut" points="${cut.map(pt).join(" ")}"></polygon>${body}</g>`;
}

const escape = (text) =>
  String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

// A room entering occupied within this long of a neighbour being occupied
// counts as someone moving between them.
export const MOVE_WINDOW_MS = 120000;
const PULSE_MS = 1600;
/**
 * Outline saves, numbered across the page: a refusal names its save, and
 * only the latest one's counts, however many elements have come and gone.
 */
let outlineSaves = 0;

/** Two presses on one outline handle within this long: a double-click. */
const DOUBLE_MS = 450;
// Drawing scale: pixels to a metre. A WC (about 1 x 1.8 m) still has room
// for its name and bar.
const PX_PER_M = 72;
// The gap between rooms, in pixels: the walls are drawn in it.
const GAP = 8;
const NO_FLOOR = "__no_floor__";
// A plan wider than the card shrinks to this at least; below, it scrolls.
const MIN_SCALE = 0.55;
// Between floors drawn side by side.
const ROW_GAP_PX = 32;
// Floors go side by side if that needs no smaller zoom than this.
const ROW_SCALE = 0.7;
// Narrower than this (px), a room shows its name without the icon.
const SLIM_PX = 120;

/** A rectangle in metres as a box in pixels, from the plan's origin. */
const box = (r, origin) => ({
  left: (r.x - origin.x) * PX_PER_M + GAP / 2,
  top: (r.y - origin.y) * PX_PER_M + GAP / 2,
  width: r.w * PX_PER_M - GAP,
  height: r.h * PX_PER_M - GAP,
});

/** A room's centre in pixels. */
const centre = (r, origin) => {
  const b = box(r, origin);
  return [b.left + b.width / 2, b.top + b.height / 2];
};

/** Where the line from room `a`'s centre towards `to` crosses its edge. */
const edgePoint = (a, to, origin) => {
  const from = centre(a, origin);
  const { width, height } = box(a, origin);
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const t = Math.min(dx ? width / 2 / Math.abs(dx) : Infinity, dy ? height / 2 / Math.abs(dy) : Infinity);
  return [from[0] + dx * t, from[1] + dy * t];
};

/** What the room shows: a state key, its label, and the probability. */
export function roomState(live) {
  if (!live) return { key: "unknown", label: "No data" };
  const t = live.tracker;
  if (live.method === "tracker" && t?.belief) {
    const b = t.belief;
    const occupied = Boolean(live.occupied);
    // The likeliest of the four, but an occupied room is never "empty":
    // a room held on between the levels shows as still.
    const order = ["active", "still", "empty", "phantom"];
    let top = order.reduce((m, k) => ((b[k] ?? 0) > (b[m] ?? 0) ? k : m), "active");
    if (occupied && (top === "empty" || top === "phantom")) top = (b.active ?? 0) >= (b.still ?? 0) ? "active" : "still";
    if (!occupied && (top === "active" || top === "still")) top = "empty";
    const LABELS = { active: "Moving", still: "Still", empty: "Empty", phantom: "Motion it doesn't trust" };
    return { key: top, label: t.holding ? `${LABELS[top]} · holding` : LABELS[top] };
  }
  return live.occupied ? { key: "occupied", label: "Occupied" } : { key: "clear", label: "Clear" };
}

const OCCUPIED = `var(--state-binary_sensor-occupancy-on-color, var(--state-binary_sensor-active-color, var(--state-active-color, #ffc107)))`;

const planStyle = sheet(`
:host { display: block; }
.note:empty { display: none; }
.note { margin-block-end: var(--ha-space-3, 12px); padding: var(--ha-space-2, 8px) var(--ha-space-3, 12px);
  border-radius: var(--ha-border-radius-md, 8px); font-size: var(--ha-font-size-s, 12px);
  background: color-mix(in srgb, var(--warning-color, #ffa600) 14%, transparent); color: var(--primary-text-color); }
.floor + .floor { margin-block-start: var(--ha-space-6, 24px); }
/* Wide enough for every floor at full size: side by side, the ground floor
   first (row-reverse, as they're listed top floor first), each plan dropped
   by its lead so the houses share rows and the stairs line up across. */
.floors[data-row] { display: flex; flex-direction: row-reverse; justify-content: flex-end;
  align-items: flex-start; gap: ${ROW_GAP_PX}px; }
.floors[data-row] .floor + .floor { margin-block-start: 0; }
.floors[data-row] .plan { margin-block-start: calc(var(--lead, 0) * 1px); }
.floor-title {
  display: flex; align-items: center; gap: var(--ha-space-2, 8px);
  font-size: var(--ha-font-size-l, 16px); font-weight: var(--ha-font-weight-medium, 500);
  color: var(--primary-text-color); margin-block-end: var(--ha-space-3, 12px);
}
.floor-title ha-icon { --mdc-icon-size: 20px; color: var(--secondary-text-color); }
.scroller { overflow-x: auto; padding-block-end: var(--ha-space-2, 8px); }
/* A plan is a map, not text: left to right in every language, so the tiles
   and the SVG walls agree. The names inside still read in their own direction. */
.plan { position: relative; direction: ltr; }
.tile .name, .tile .state { unicode-bidi: plaintext; }
svg.links { position: absolute; inset: 0; overflow: visible; pointer-events: none; }
/* Pulses run over the tiles (and a dragged one). */
svg.pulses { z-index: 3; }
.link { stroke: var(--secondary-text-color); stroke-width: 2; stroke-dasharray: 5 4; fill: none; opacity: 0.6; }
/* Walls fill the gap between rooms; a door is an opening in one, marked. */
.wall { stroke: var(--primary-text-color); stroke-width: 4; stroke-linecap: square; opacity: 0.55; }
.door { stroke: var(--primary-color); stroke-width: 3; stroke-linecap: round; stroke-dasharray: 2 4; }
.pulse { fill: ${OCCUPIED}; filter: drop-shadow(0 0 4px ${OCCUPIED}); }
.tile {
  position: absolute; box-sizing: border-box; overflow: hidden;
  padding: var(--ha-space-2, 8px) var(--ha-space-3, 12px);
  border-radius: var(--ha-border-radius-sm, 4px);
  border: 1px solid var(--divider-color);
  background: var(--card-background-color, var(--ha-card-background));
  color: var(--primary-text-color);
  display: flex; flex-direction: column; gap: 2px;
  cursor: pointer; user-select: none; touch-action: none;
  transition: background-color 0.6s ease, border-color 0.6s ease, box-shadow 0.2s ease;
}
.tile:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
.tile:hover { box-shadow: var(--ha-card-box-shadow, 0 2px 6px rgba(0,0,0,0.15)); }
.tile .top { display: flex; align-items: center; gap: var(--ha-space-2, 8px); min-width: 0; }
.tile ha-icon { --mdc-icon-size: 18px; flex: none; color: var(--secondary-text-color); }
.tile .name { font-weight: var(--ha-font-weight-medium, 500); font-size: var(--ha-font-size-m, 14px);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tile .state { font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
/* A narrow room (a WC, a hall): the name alone on top, the figure under it. */
.tile[data-slim] { padding-inline: var(--ha-space-1, 4px); }
.tile[data-slim] .top > ha-icon:first-child { display: none; }
/* The whole name, on two lines if need be, rather than "Hallw…". */
.tile[data-slim] .name { white-space: normal; overflow-wrap: anywhere; font-size: var(--ha-font-size-s, 12px); line-height: 1.2; }
.tile .top .stairs-icon { --mdc-icon-size: 14px; }
.tile[data-slim] .top { flex-wrap: wrap; row-gap: 0; }
.tile[data-slim] .pct { margin-inline-start: 0; }
.tile .pct { margin-inline-start: auto; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.tile .size { font-size: var(--ha-font-size-xs, 10px); color: var(--secondary-text-color); }
.tile .bar { position: relative; margin-block-start: auto; height: 4px; border-radius: 2px; flex: none;
  background: var(--secondary-background-color); }
.tile .fill { position: absolute; inset-block: 0; inset-inline-start: 0; border-radius: 2px; background: var(--primary-color); }
.tile .mark { position: absolute; inset-block: -3px; width: 2px; background: var(--primary-text-color); opacity: 0.6; }
.tile .mark.clear { opacity: 0.35; }
.tile .stairs { font-size: var(--ha-font-size-xs, 10px); color: var(--secondary-text-color);
  display: flex; align-items: center; gap: 2px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.tile .stairs ha-icon { --mdc-icon-size: 12px; }
/* Open ground: tinted green, no walls of its own. Before the states, so
   someone in the garden still colours it. */
.tile.k-outdoor { background: color-mix(in srgb, var(--green-color, #4caf50) 12%, var(--card-background-color, #fff));
  border-style: dashed; border-color: color-mix(in srgb, var(--green-color, #4caf50) 45%, var(--divider-color)); }
/* A building of its own: a heavier outline. */
.tile.k-outbuilding { border-width: 2px; border-color: var(--secondary-text-color); }
/* Moving and still are clearly two strengths of one colour, and a phantom
   is hatched, so no two states read as the same yellow (#824). */
.tile.s-active { background: color-mix(in srgb, ${OCCUPIED} 65%, var(--card-background-color, #fff));
  border-color: ${OCCUPIED}; }
.tile.s-still, .tile.s-occupied { background: color-mix(in srgb, ${OCCUPIED} 20%, var(--card-background-color, #fff));
  border-color: color-mix(in srgb, ${OCCUPIED} 60%, var(--divider-color)); }
.tile.s-phantom { background: repeating-linear-gradient(45deg,
  color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 18%, transparent) 0 2px, transparent 2px 7px),
  var(--card-background-color, #fff); }
.tile.s-active .state, .tile.s-still .state, .tile.s-occupied .state { color: var(--primary-text-color); }
.tile.holding { border-style: dashed; border-width: 2px; }
.tile.s-unknown { opacity: 0.6; }
:host([editing]) .tile { cursor: grab; border-style: dashed; }
.tile.dragging { cursor: grabbing; z-index: 2; transition: none; opacity: 0.85;
  box-shadow: var(--ha-card-box-shadow, 0 4px 12px rgba(0,0,0,0.25)); }
.tile.drop { outline: 2px dashed var(--primary-color); outline-offset: -4px; }
.tile.selected { outline: 2px solid var(--primary-color); outline-offset: 1px; }
.tile .size ha-icon { --mdc-icon-size: 11px; margin-inline-end: 2px; color: var(--primary-color); }
/* Walls that can be dragged: an invisible wide line over each, showing on hover. */
svg.handles { z-index: 2; }
.handle { stroke: var(--primary-color); stroke-width: var(--handle-width, 14); stroke-opacity: 0; pointer-events: stroke; stroke-linecap: butt; touch-action: none; }
.handle.v { cursor: col-resize; }
.handle.h { cursor: row-resize; }
.handle:hover, .handle.dragging { stroke-opacity: 0.35; }
.editor { display: flex; flex-wrap: wrap; align-items: end; gap: var(--ha-space-3, 12px);
  margin-block-end: var(--ha-space-4, 16px); background: var(--card-background-color, transparent); padding: var(--ha-space-3, 12px);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-md, 8px); }
.editor .what { flex-basis: 100%; font-weight: var(--ha-font-weight-medium, 500); color: var(--primary-text-color);
  display: flex; align-items: center; gap: var(--ha-space-2, 8px); }
.editor .what .hint { font-weight: normal; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.editor label { display: flex; flex-direction: column; gap: 4px; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.editor input { width: 7em; box-sizing: border-box; padding: 6px 8px; font: inherit; font-size: var(--ha-font-size-m, 14px);
  color: var(--primary-text-color); background: var(--card-background-color, transparent);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-sm, 4px); }
.editor input:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 1px; }
.editor button { font: inherit; font-size: var(--ha-font-size-m, 14px); padding: 6px 14px; cursor: pointer;
  border-radius: var(--ha-border-radius-sm, 4px); border: 1px solid var(--primary-color);
  background: var(--primary-color); color: var(--text-primary-color, #fff); }
.editor button.plain { background: transparent; color: var(--primary-color); border-color: transparent; }
.editor button:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
.legend { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px) var(--ha-space-4, 16px);
  margin-block-start: var(--ha-space-4, 16px); font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { display: inline-block; width: 14px; height: 10px; border-radius: 3px; border: 1px solid var(--divider-color); }
.legend .k-wall { width: 14px; height: 0; border: none; border-block-start: 4px solid var(--primary-text-color); opacity: 0.55; border-radius: 0; }
.legend .k-door { width: 14px; height: 0; border: none; border-block-start: 3px dotted var(--primary-color); border-radius: 0; }
.legend .k-out { background: color-mix(in srgb, var(--green-color, #4caf50) 12%, var(--card-background-color, #fff)); border-style: dashed; }
.legend .k-shed { border-width: 2px; border-color: var(--secondary-text-color); }
.legend .k-link { width: 14px; height: 0; border: none; border-block-start: 2px dashed var(--secondary-text-color); opacity: 0.6; border-radius: 0; }
.legend .k-hold { border-style: dashed; border-width: 2px; }
.legend .scale { margin-inline-start: auto; }
/* The stored plan, drawn as it is (#970): each room its own outline. */
svg.drawn { display: block; overflow: visible; }
/* Under every room, its outline drawn a wall thick: where rooms are traced
   on their inside faces the gaps between them fill in as solid walls. */
.walls path { fill: none; stroke: color-mix(in srgb, var(--primary-text-color) 42%, var(--card-background-color, #fff));
  stroke-linejoin: miter; }
.room path { fill: var(--card-background-color, #fff); stroke: color-mix(in srgb, var(--primary-text-color) 42%, var(--card-background-color, #fff));
  stroke-width: 1.5; stroke-linejoin: miter; transition: fill 0.6s ease; }
.room[data-area-id] { cursor: pointer; }
.room[data-area-id]:hover path { stroke: var(--primary-text-color); }
.room:focus { outline: none; }
.room:focus-visible path { stroke: var(--primary-color); stroke-width: 3; }
.room text { font-family: inherit; fill: var(--primary-text-color); text-anchor: middle; pointer-events: none; }
.room .name { font-size: 14px; font-weight: 500; }
.room .detail { font-size: 12px; fill: var(--secondary-text-color); }
/* Doors and windows. */
.opening .cut { fill: var(--card-background-color, #fff); }
.opening .leaf { stroke: var(--secondary-text-color); stroke-width: 2; stroke-linecap: round; }
.opening .swing { fill: none; stroke: var(--secondary-text-color); stroke-width: 1; stroke-dasharray: 3 3; opacity: 0.7; }
.opening .frame { fill: color-mix(in srgb, var(--primary-color) 10%, var(--card-background-color, #fff));
  stroke: var(--secondary-text-color); stroke-width: 1; }
.opening .glass { stroke: var(--primary-color); stroke-width: 1.5; }
.opening .garage { stroke: var(--secondary-text-color); stroke-width: 2; stroke-dasharray: 6 4; }
.opening[data-entity] { cursor: pointer; }
.opening[data-entity]:focus { outline: none; }
.opening[data-entity]:focus-visible .leaf, .opening[data-entity]:focus-visible .frame { stroke: var(--primary-color); stroke-width: 3; }
.opening.is-open .leaf, .opening.is-open .glass, .opening.is-open .garage { stroke: var(--warning-color, #ff9800); stroke-width: 3; }
.opening.is-open .swing { stroke: var(--warning-color, #ff9800); opacity: 1; }
/* Rooms AOD doesn't track (stairs, a pantry): the house, not a reading. */
.room.untracked path { fill: color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 8%, var(--card-background-color, #fff)); }
.room.untracked .name { font-weight: normal; fill: var(--secondary-text-color); }
.room.s-active path { fill: color-mix(in srgb, ${OCCUPIED} 65%, var(--card-background-color, #fff)); }
.room.s-still path, .room.s-occupied path { fill: color-mix(in srgb, ${OCCUPIED} 20%, var(--card-background-color, #fff)); }
.room.s-active .detail, .room.s-still .detail, .room.s-occupied .detail { fill: var(--primary-text-color); }
.room.s-phantom path { fill: url(#hatch); }
.room.holding path { stroke-dasharray: 8 5; }
.room.s-unknown { opacity: 0.6; }
.hatch-lines { stroke: color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 35%, transparent); stroke-width: 2; }
/* Editing a room's outline (#931). The wall lines are wide, invisible
   targets; the corners are the handles. */
.room.selected path { stroke: var(--primary-color); stroke-width: 2.5; }
.outline-edit .o-wall { stroke: transparent; stroke-width: 16; stroke-linecap: round; cursor: move; touch-action: none; }
.outline-edit .o-wall:hover, .outline-edit .o-wall.selected { stroke: color-mix(in srgb, var(--primary-color) 35%, transparent); }
.outline-edit .o-wall:focus { outline: none; }
.outline-edit .o-wall:focus-visible { stroke: color-mix(in srgb, var(--primary-color) 55%, transparent); }
.outline-edit .o-corner { fill: var(--card-background-color, #fff); stroke: var(--primary-color); stroke-width: 2.5; cursor: grab; touch-action: none; }
.outline-edit .o-corner.selected, .outline-edit .o-corner:focus-visible { fill: var(--primary-color); }
.outline-edit .o-corner:focus { outline: none; }
.outline-edit .o-length { font-family: inherit; font-size: 11px; fill: var(--secondary-text-color); text-anchor: middle;
  dominant-baseline: middle; paint-order: stroke; stroke: var(--card-background-color, #fff); stroke-width: 4px; pointer-events: none; }
.editor .hint.long { flex-basis: 100%; }
.offplan .chip.add ha-icon { --mdc-icon-size: 16px; }
.offplan { display: flex; flex-wrap: wrap; align-items: center; gap: var(--ha-space-2, 8px);
  margin-block-start: var(--ha-space-4, 16px); font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.offplan .chip { font: inherit; display: inline-flex; gap: 6px; align-items: center; cursor: pointer;
  padding: 4px 10px; border-radius: 999px; border: 1px solid var(--divider-color);
  background: var(--card-background-color, #fff); color: var(--primary-text-color); }
.offplan .chip.s-active { background: color-mix(in srgb, ${OCCUPIED} 65%, var(--card-background-color, #fff)); border-color: ${OCCUPIED}; }
.offplan .chip.s-still, .offplan .chip.s-occupied { background: color-mix(in srgb, ${OCCUPIED} 20%, var(--card-background-color, #fff)); }
.offplan .chip:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
.legend .k-untracked { background: color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 8%, var(--card-background-color, #fff)); }
@media (prefers-reduced-motion: reduce) {
  .room path { transition: none; }
  .tile { transition: none; }
  .pulse { display: none; }
}
`);

class AodFloorPlan extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" }).adoptedStyleSheets = [planStyle];
    this._plan = null;
    this._live = new Map(); // area_id -> overview area
    this._lastOccupied = new Map(); // area_id -> ms it was last seen occupied
    this._editing = false;
    this._layouts = new Map(); // floor_id -> {area_id: rect in metres}
    this._rects = {}; // area_id -> rect in metres, every floor
    this._origin = {}; // floor_id -> the metres drawn at the plan's top left
    this._floorOf = new Map(); // area_id -> floor_id as drawn
    this._layoutKey = "";
    this._note = ""; // why the last change was refused, if it was
    this._selected = null; // the room whose measurements are being edited
    this._walls = {}; // floor_id -> the movable walls drawn, by index
    // Editing room outlines (#931): on, the room being edited (its id), its
    // corners as being drawn until the save comes back, and what's picked.
    this._outlines = false;
    this._outlineRoom = null;
    this._outlinePoints = null;
    this._outlineCorner = null;
    this._outlineWall = null;
    this._selectAfter = null; // an area given a new room: picked when it arrives
    this._frames = {}; // floor id -> where the drawn floor starts, in metres
    this.shadowRoot.addEventListener("click", (e) => this._onClick(e));
    this.shadowRoot.addEventListener("keydown", (e) => this._onKey(e));
    this.shadowRoot.addEventListener("pointerdown", (e) => this._onPointerDown(e));
    // A plan wider than the card shrinks to fit (down to MIN_SCALE; below
    // that it scrolls, as the text would be too small to read).
    this._resize = new ResizeObserver(() => this._fit());
  }

  connectedCallback() {
    this._resize.observe(this);
  }

  disconnectedCallback() {
    this._resize.disconnect();
  }

  _fit() {
    const width = this.clientWidth;
    if (!width) return;
    // One scale for every floor, so the floors still line up.
    const plans = [...this.shadowRoot.querySelectorAll(".plan")];
    if (!plans.length) return;
    const widths = plans.map((plan) => Number(plan.dataset.width));
    // Side by side when every floor fits across at no less than ROW_SCALE:
    // a stack on a wide screen left most of it empty (#824). The gaps
    // between floors aren't zoomed, so they come off the width first.
    const gaps = ROW_GAP_PX * (plans.length - 1);
    const rowScale = Math.min(1, (width - gaps) / widths.reduce((sum, w) => sum + w, 0));
    const row = plans.length > 1 && rowScale >= ROW_SCALE;
    // Side by side, each floor is drawn from its own left edge (see
    // _render), so draw again when that changes. Trimmed floors are never
    // wider than shared-edge ones, so this settles in one more pass.
    if (row !== Boolean(this._row)) {
      this._row = row;
      this._render();
      return;
    }
    this.shadowRoot.querySelector(".floors")?.toggleAttribute("data-row", row);
    const scale = row ? rowScale : Math.max(MIN_SCALE, Math.min(1, width / Math.max(...widths)));
    for (const plan of plans) {
      plan.style.zoom = String(scale);
      plan.dataset.scale = String(scale);
      // A wall's grab line stays a finger wide (28 px) on screen, however
      // far the plan is zoomed out.
      plan.style.setProperty("--handle-width", String(Math.max(14, 28 / scale)));
    }
  }

  /** The floor_plan command's result: floors, areas, saved rooms. */
  set plan(plan) {
    if (plan !== this._plan && !this._dragging) {
      // A plan fetched again holds what was saved: draw from it.
      this._outlinePoints = null;
      // An area just given a room: picked once the plan holding it arrives.
      const room = this._selectAfter && plan ? this._firstRooms(plan).get(this._selectAfter) : null;
      if (room) {
        [this._outlineRoom, this._outlineCorner, this._outlineWall] = [room.id, null, null];
        this._selectAfter = null;
      }
    }
    this._plan = plan;
    this._render();
  }

  /** Editing room outlines (#931): the drawn plan, with handles. */
  set outlines(value) {
    const on = Boolean(value);
    if (on === this._outlines) return;
    this._outlines = on;
    this._outlineRoom = null;
    this._outlinePoints = null;
    this._outlineCorner = this._outlineWall = null;
    this._note = "";
    if (this._plan) this._render();
  }

  get outlines() {
    return this._outlines;
  }

  /**
   * What's picked in the outline editor, and why the last change was
   * refused: the page hands it to the element that replaces this one.
   */
  get selection() {
    return {
      room: this._outlineRoom,
      corner: this._outlineCorner,
      wall: this._outlineWall,
      note: this._note,
      after: this._selectAfter,
      focus: this._focusAfter ?? this._focusedHandle(),
      seq: this._saveSeq,
    };
  }

  set selection(value) {
    if (!value) return;
    this._outlineRoom = value.room ?? null;
    this._outlineCorner = value.corner ?? null;
    this._outlineWall = value.wall ?? null;
    this._note = value.note ?? "";
    this._selectAfter = value.after ?? null;
    this._focusAfter = value.focus ?? null;
    this._saveSeq = value.seq;
  }

  /** A selector for the outline handle or room with keyboard focus, if any. */
  _focusedHandle() {
    const el = this.shadowRoot.activeElement;
    if (!el) return null;
    if (el.dataset?.corner !== undefined) return `.o-corner[data-corner="${el.dataset.corner}"]`;
    if (el.dataset?.wall !== undefined && el.classList.contains("o-wall")) return `.o-wall[data-wall="${el.dataset.wall}"]`;
    if (el.dataset?.roomId) return `.room[data-room-id="${CSS.escape(el.dataset.roomId)}"]`;
    return null;
  }

  /**
   * The page couldn't keep an outline: put the room back, and say why. Only
   * for the latest save: one refused after a later change was made is moot.
   */
  outlineRefused(message, seq) {
    if (seq !== undefined && seq !== this._saveSeq) return;
    // Mid-drag, the shape being drawn is newer: only say why.
    if (!this._dragging) this._outlinePoints = null;
    this._note = message;
    if (this._plan) this._render();
  }

  get plan() {
    return this._plan;
  }

  /** The overview's areas, live. Notes movement between neighbours. */
  set areas(areas) {
    const now = Date.now();
    const next = new Map((areas || []).map((a) => [a.area_id, a]));
    const entered = [];
    for (const [id, a] of next) {
      const before = this._live.get(id);
      if (a.occupied && before && !before.occupied) entered.push(id);
    }
    for (const [id, a] of this._live) if (a.occupied) this._lastOccupied.set(id, now);
    this._live = next;
    if (!this._plan) return;
    this._update();
    // Someone moved in from a neighbour that was occupied just now.
    const byId = new Map(this._plan.areas.map((r) => [r.area_id, r]));
    for (const id of entered) {
      for (const n of byId.get(id)?.neighbours ?? []) {
        // Only from a room that has emptied: one still occupied wasn't left.
        if (next.get(n)?.occupied) continue;
        const seen = this._lastOccupied.get(n) ?? 0;
        if (now - seen <= MOVE_WINDOW_MS) this._pulse(n, id);
      }
    }
    for (const [id, a] of next) if (a.occupied) this._lastOccupied.set(id, now);
  }

  set editing(value) {
    const editing = Boolean(value);
    if (editing === this._editing) return;
    this._editing = editing;
    this.toggleAttribute("editing", editing);
    if (!editing) this._selected = null;
    // The walls to drag and the measurements form come and go.
    if (this._plan) this._render();
  }

  get editing() {
    return this._editing;
  }

  /** Every room's rectangle as drawn now, in centimetres: what "save" keeps. */
  get rooms() {
    return toSaved(this._layouts);
  }

  /** The rooms whose size was measured (typed in), not estimated. */
  _measured() {
    return new Set(this._plan?.measured || []);
  }

  // --- Drawing ---

  _floors() {
    const plan = this._plan;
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
  _layout(floors) {
    const saved = this._plan.rooms || {};
    const key = JSON.stringify([floors.map((f) => [f.floor_id, f.level, f.rooms.map((r) => [r.area_id, r.area_name, r.purpose, r.neighbours])]), saved]);
    if (key !== this._layoutKey) {
      this._layouts = layoutHome(floors, saved);
      this._layoutKey = key;
    }
    return this._layouts;
  }

  _render() {
    const plan = this._plan;
    if (!plan) {
      this.shadowRoot.innerHTML = "";
      return;
    }
    this._drawn = this._outlines || (plan.drawn ?? isDrawn(plan));
    if (this._drawn) {
      this._renderDrawn();
      return;
    }
    const floors = this._floors();
    const layouts = this._layout(floors);
    const nameOf = new Map(plan.areas.map((r) => [r.area_id, r.area_name]));
    const measuredSet = this._measured();
    this._floorOf = new Map();
    for (const f of floors) for (const r of f.rooms) this._floorOf.set(r.area_id, f.floor_id);
    this._rects = {};
    for (const rects of layouts.values()) Object.assign(this._rects, rects);
    // Every floor shares the left edge, so stacked floors line up; each
    // starts at its own top, and side by side drops by its lead (how far its
    // top is below the highest floor's) so the houses share rows.
    const all = Object.values(this._rects);
    const left = all.length ? Math.min(...all.map((r) => r.x)) : 0;
    const top = all.length ? Math.min(...all.map((r) => r.y)) : 0;

    const html = floors.map((floor) => {
      const rects = layouts.get(floor.floor_id) || {};
      const list = Object.values(rects);
      // Stacked, floors share the left edge so they line up; side by side
      // nothing lines up across, so each starts at its own rooms (#824): a
      // lone loft room no longer sits in a house-wide empty frame.
      const ownLeft = list.length ? Math.min(...list.map((r) => r.x)) : left;
      const origin = { x: this._row ? ownLeft : left, y: Math.min(...list.map((r) => r.y)) };
      this._origin[floor.floor_id] = origin;
      const width = (Math.max(...list.map((r) => r.x + r.w)) - origin.x) * PX_PER_M;
      const height = (Math.max(...list.map((r) => r.y + r.h)) - origin.y) * PX_PER_M;
      const kindOf = kinds(floor.rooms);
      const floorIds = new Set(floor.rooms.map((r) => r.area_id));
      const isNeighbour = (a, b) =>
        floor.rooms.find((r) => r.area_id === a)?.neighbours.includes(b) || floor.rooms.find((r) => r.area_id === b)?.neighbours.includes(a);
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
          if (isNeighbour(a, b) && wall.to - wall.from >= DOOR_WIDTH - 1e-6) {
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
          const elsewhere = r.neighbours.filter((n) => this._floorOf.get(n) && !floorIds.has(n));
          const upDown = elsewhere.map((n) => nameOf.get(n)).join(", ");
          const stairsTitle = escape(`Next to ${upDown} on another floor`);
          // What fits under the name and state (about 62 px with the bar):
          // a line for the stairs, then one for the size. A short room shows
          // the stairs as an icon beside its name instead.
          const room = b.height - 62;
          const stairsLine = elsewhere.length && room >= 16;
          const stairs = stairsLine
            ? `<div class="stairs" title="${stairsTitle}"><ha-icon icon="mdi:stairs"></ha-icon>${escape(upDown)}</div>`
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
          <div class="tile${this._selected === r.area_id ? " selected" : ""}" tabindex="0" role="button" data-area-id="${escape(r.area_id)}" data-area-name="${escape(r.area_name)}" data-kind="${kindOf.get(r.area_id)}"${b.width < SLIM_PX ? " data-slim" : ""}
            aria-roledescription="${this._editing ? "movable room" : "room"}"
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
      this._walls[floor.floor_id] = this._editing ? walls(floor.rooms, rects) : [];
      const handles = this._walls[floor.floor_id]
        .map((w, i) => {
          const at = px(w.at, w.vertical ? "x" : "y");
          const [s, e] = [px(w.from, w.vertical ? "y" : "x") + GAP / 2, px(w.to, w.vertical ? "y" : "x") - GAP / 2];
          const [x1, y1, x2, y2] = w.vertical ? [at, s, at, e] : [s, at, e, at];
          return `<line class="handle ${w.vertical ? "v" : "h"}" data-wall="${i}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"></line>`;
        })
        .join("");
      const title = floor.name
        ? `<div class="floor-title">${floor.icon ? `<ha-icon icon="${escape(floor.icon)}"></ha-icon>` : ""}${escape(floor.name)}</div>`
        : "";
      return `
        <section class="floor">
          ${title}
          <div class="scroller">
            <div class="plan" data-floor="${escape(floor.floor_id)}" data-width="${width}" style="width:${width}px; height:${height}px; --lead:${(origin.y - top) * PX_PER_M}">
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
    this.shadowRoot.innerHTML = `
      <div class="note" role="status">${escape(this._note || "")}</div>
      ${this._editor(nameOf, measuredSet)}
      <div class="floors">${html.join("")}</div>
      <div class="legend">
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
    this._fit();
    this._update();
  }

  /** Colours, labels and bars from the live data, without redrawing. */
  _update() {
    if (this._drawn) {
      this._updateDrawn();
      return;
    }
    for (const tile of this.shadowRoot.querySelectorAll(".tile[data-area-id]")) {
      const live = this._live.get(tile.dataset.areaId);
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
  }

  /**
   * The stored plan as it is (#970): each floor's rooms as their own
   * outlines, to one scale. Read-only; rooms of AOD areas take their live
   * state, the rest are drawn as the house.
   */
  _renderDrawn() {
    const plan = this._plan;
    const editing = this._outlines;
    // Redrawing replaces the handles: focus goes back to the same one. A
    // wall length being typed is kept too.
    const typing = editing ? this.shadowRoot.querySelector('.editor input[name="length"]') : null;
    const typed = typing && this.shadowRoot.activeElement === typing ? { wall: this._outlineWall, value: typing.value } : null;
    const focusAfter = typed ? null : this._focusAfter ?? (editing ? this._focusedHandle() : null);
    this._focusAfter = null;
    // The room being edited, as it's being drawn.
    const building =
      editing && this._outlinePoints
        ? {
            ...plan.building,
            floors: plan.building.floors.map((f) => ({
              ...f,
              rooms: f.rooms.map((r) => (r.id === this._outlineRoom ? { ...r, points: this._outlinePoints } : r)),
            })),
          }
        : plan.building;
    const floors = drawnFloors(building, plan.areas, plan.floors);
    const editable = editing ? new Set([...this._firstRooms(plan).values()].map((r) => r.id)) : new Set();
    // The outside walls, drawn outward from the outlines (NeonPlan's own
    // setting, else a typical 24 cm), and the room they need round the plan.
    const wall = Math.min(0.6, Math.max(0.05, Number(plan.building.settings?.wall_exterior) || 0.24));
    this._floorOf = new Map();
    this._labels = new Map();
    const html = floors.map((floor) => {
      // Each floor is framed on its own rooms, so a detached garage on the
      // ground floor doesn't leave an empty band on the floor above. The
      // margin takes the outside walls, and a door swinging out through one.
      const own = planBounds([floor]);
      const openings = placeOpenings(floor, wall);
      const margin = Math.max(
        wall,
        ...openings
          // Out through an outside wall: no room beyond it within the wall.
          .filter((o) => o.type === "door" && o.swing === "out" && o.depth >= wall - 1e-9)
          .map((o) => o.depth + (o.leaves === 2 ? o.width / 2 : o.width) + 0.05)
      );
      const width = (own.maxX - own.minX + 2 * margin) * PX_PER_M;
      const height = (own.maxZ - own.minZ + 2 * margin) * PX_PER_M;
      const origin = { x: own.minX - margin, z: own.minZ - margin };
      this._frames[floor.id] = origin;
      const roomName = new Map(floor.rooms.map((r) => [r.id, r.name]));
      const px = ([x, z]) => [(x - origin.x) * PX_PER_M, (z - origin.z) * PX_PER_M];
      const rooms = floor.rooms
        .map((room) => {
          const [lx, ly] = px(room.label);
          const tracked = Boolean(room.area);
          if (tracked) {
            this._floorOf.set(room.area_id, floor.id);
            this._labels.set(room.area_id, [lx, ly]);
          }
          const attrs = tracked
            ? ` data-area-id="${escape(room.area_id)}" data-area-name="${escape(room.area.area_name)}" tabindex="0" role="button"${
                editable.has(room.id) ? ` data-room-id="${escape(room.id)}"` : ""
              }`
            : ` aria-label="${escape(room.name)}"`;
          // A small room (a WC) shows its name alone.
          const detail = tracked && room.size >= 2.5 ? `<text class="detail" x="${lx}" y="${ly + 16}"></text>` : "";
          return `
            <g class="room${tracked ? "" : " untracked"}${editing && room.id === this._outlineRoom ? " selected" : ""}"${attrs}>
              <title>${escape(room.name)}${tracked ? "" : " (not tracked by Area Occupancy)"}</title>
              <path d="${pathOf(room.points, origin, PX_PER_M)}"></path>
              <text class="name" x="${lx}" y="${detail ? ly - 2 : ly + 5}">${escape(room.name)}</text>
              ${detail}
            </g>`;
        })
        .join("");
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
                <g class="walls" style="stroke-width:${2 * wall * PX_PER_M}px">${floor.rooms
                  .map((room) => `<path d="${pathOf(room.points, origin, PX_PER_M)}"></path>`)
                  .join("")}</g>
                ${rooms}
                <g class="openings">${openings.map((o) => openingSvg(o, px, roomName.get(o.room_id))).join("")}</g>
                ${editing ? this._outlineHandles(floor, px) : ""}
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
    this.shadowRoot.innerHTML = `
      ${editing ? `<div class="note" role="status">${escape(this._note || "")}</div>${this._outlineBar()}` : ""}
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
    this._fit();
    this._updateDrawn();
    this._updateOpenings();
    if (focusAfter) this._focusSoon(focusAfter);
    if (typed && typed.wall === this._outlineWall) {
      const input = this.shadowRoot.querySelector('.editor input[name="length"]');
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
  _focusSoon(selector, tries = 4) {
    const target = this.shadowRoot.querySelector(selector);
    if (!target) return;
    target.focus({ preventScroll: true });
    if (this.shadowRoot.activeElement === target || tries <= 0) return;
    requestAnimationFrame(() => {
      const active = this.shadowRoot.activeElement;
      if (active && this.shadowRoot.contains(active)) return;
      this._focusSoon(selector, tries - 1);
    });
  }

  /** Home Assistant, for the door and window sensors' states. */
  set hass(hass) {
    this._hass = hass;
    if (this._drawn) this._updateOpenings();
  }

  /** Doors and windows with a sensor: open or shut, from its state. */
  _updateOpenings() {
    const states = this._hass?.states;
    if (!states) return;
    for (const el of this.shadowRoot.querySelectorAll(".opening[data-entity]")) {
      const state = states[el.dataset.entity]?.state;
      const open = OPEN_STATES.has(state);
      el.classList.toggle("is-open", open);
      el.setAttribute("aria-label", `${el.dataset.name}: ${NO_STATE.has(state) ? "unknown" : open ? "open" : "shut"}`);
    }
  }

  /** The drawn plan's colours and figures from the live data. */
  _updateDrawn() {
    for (const el of this.shadowRoot.querySelectorAll(".room[data-area-id], .chip[data-area-id]")) {
      const live = this._live.get(el.dataset.areaId);
      const state = roomState(live);
      const isRoom = el.classList.contains("room");
      const holding = live?.method === "tracker" && live?.tracker?.holding;
      const selected = isRoom && this._outlines && el.dataset.roomId === this._outlineRoom;
      el.setAttribute("class", `${isRoom ? "room" : "chip"} s-${state.key}${holding ? " holding" : ""}${selected ? " selected" : ""}`);
      const pct = live ? `${Math.round(Number(live.probability ?? 0) * 100)}%` : "";
      const detail = el.querySelector(isRoom ? ".detail" : ".pct");
      if (detail) detail.textContent = isRoom ? [state.label, pct].filter(Boolean).join(" · ") : pct;
      el.setAttribute("aria-label", `${el.dataset.areaName}: ${state.label}${pct ? `, ${pct}` : ""}`);
    }
  }

  /** A dot running from one room to its neighbour. */
  _pulse(from, to) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const floor = this._floorOf.get(to);
    // Rooms on different floors: no line to run along.
    if (!floor || this._floorOf.get(from) !== floor) return;
    const svg = this.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floor)}"] svg.pulses`);
    let ends;
    if (this._drawn) {
      ends = [this._labels.get(from), this._labels.get(to)];
    } else {
      const a = this._rects[from];
      const b = this._rects[to];
      ends = a && b ? [centre(a, this._origin[floor]), centre(b, this._origin[floor])] : [];
    }
    const [start, end] = ends;
    if (!start || !end || !svg) return;
    const [x1, y1] = start;
    const [x2, y2] = end;
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("class", "pulse");
    dot.setAttribute("r", "6");
    dot.setAttribute("cx", String(x1));
    dot.setAttribute("cy", String(y1));
    svg.append(dot);
    const animation = dot.animate(
      [
        { transform: "translate(0, 0)", opacity: 0 },
        { opacity: 1, offset: 0.15 },
        { opacity: 1, offset: 0.85 },
        { transform: `translate(${x2 - x1}px, ${y2 - y1}px)`, opacity: 0 },
      ],
      { duration: PULSE_MS, easing: "ease-in-out" }
    );
    animation.onfinish = () => dot.remove();
  }

  // --- Room outlines (#931) ---

  /**
   * Each AOD area's first room in the stored plan's order: the one the
   * server's save_outline changes, so the only one that can be edited.
   */
  _firstRooms(plan) {
    const aod = new Set((plan.areas || []).map((a) => a.area_id));
    const first = new Map();
    for (const floor of plan.building?.floors || []) {
      for (const room of floor.rooms || []) {
        if (room.area_id && aod.has(room.area_id) && !first.has(room.area_id)) first.set(room.area_id, room);
      }
    }
    return first;
  }

  /** The room being edited, as stored, with its corners as drawn now. */
  _outlineTarget() {
    if (!this._outlineRoom || !this._plan?.building) return null;
    for (const floor of this._plan.building.floors || []) {
      const room = (floor.rooms || []).find((r) => r.id === this._outlineRoom);
      if (room) return { floor, room, points: this._outlinePoints || room.points };
    }
    return null;
  }

  /** The selected room's walls (wide grab lines, with lengths) and corners. */
  _outlineHandles(floor, px) {
    const target = this._outlineTarget();
    if (!target || !floor.rooms.some((r) => r.id === target.room.id)) return "";
    const { points } = target;
    const n = points.length;
    const lengths = wallLengths(points);
    const walls = points
      .map((p, i) => {
        const [x1, y1] = px(p);
        const [x2, y2] = px(points[(i + 1) % n]);
        const label = `${lengths[i].toFixed(2)} m`;
        return `<line class="o-wall${i === this._outlineWall ? " selected" : ""}" data-wall="${i}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"
            tabindex="0" role="button" aria-label="Wall ${i + 1} of ${n}, ${label}"></line>
          <text class="o-length" x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2}">${label}</text>`;
      })
      .join("");
    const corners = points
      .map((p, i) => {
        const [x, y] = px(p);
        return `<circle class="o-corner${i === this._outlineCorner ? " selected" : ""}" data-corner="${i}" cx="${x}" cy="${y}" r="7"
          tabindex="0" role="button" aria-label="Corner ${i + 1} of ${n}"></circle>`;
      })
      .join("");
    return `<g class="outline-edit">${walls}${corners}</g>`;
  }

  /** What can be done to the selected room, or how to start. */
  _outlineBar() {
    const target = this._outlineTarget();
    if (!target) {
      return `<div class="editor" role="group" aria-label="Room outlines">
        <span class="hint long">Select a room to change its shape. Double-click a wall to add a corner, or a corner to remove it.
        Rooms not on the plan yet are listed under it.</span></div>`;
    }
    const { room, points } = target;
    const name = this._plan.areas.find((a) => a.area_id === room.area_id)?.area_name ?? room.name;
    const wall = this._outlineWall;
    const length = wall !== null && wall < points.length ? wallLengths(points)[wall] : null;
    return `
      <div class="editor" role="group" aria-label="${escape(`Shape of ${name}`)}">
        <div class="what">${escape(name)}
          <span class="hint">${room.measured ? "Measured" : "Estimated"} · ${points.length} corners. Select a wall to type its length.</span></div>
        ${
          length !== null
            ? `<label>Wall ${wall + 1} (m)<input name="length" type="number" inputmode="decimal" min="0.1" max="100" step="0.01" value="${length.toFixed(2)}"></label>
               <button type="button" data-outline-action="length">${room.measured ? "Update" : "Set as measured"}</button>`
            : ""
        }
        ${isRectangle(points) ? `<button type="button" class="plain" data-outline-action="lshape">Make an L</button>` : ""}
        ${this._outlineCorner !== null && this._outlineCorner < points.length && points.length > 3 ? `<button type="button" class="plain" data-outline-action="delete">Delete corner ${this._outlineCorner + 1}</button>` : ""}
        <button type="button" class="plain" data-outline-action="close">Close</button>
      </div>`;
  }

  /** Draw the room's new corners, and ask the page to keep them. */
  _saveOutline(points, { measured, focus, areaId } = {}) {
    const target = areaId ? null : this._outlineTarget();
    const area = areaId ?? target?.room.area_id;
    if (!area) return;
    if (target) this._outlinePoints = points;
    else this._selectAfter = area;
    this._note = "";
    this._focusAfter = focus ?? null;
    outlineSaves += 1;
    this._saveSeq = outlineSaves;
    this._renderDrawn();
    this.dispatchEvent(
      new CustomEvent("outline-save", {
        detail: { area_id: area, points, measured: measured ?? target?.room.measured === true, seq: this._saveSeq },
        bubbles: true,
        composed: true,
      })
    );
  }

  /** A pointer's place on a drawn floor, in metres. */
  _metres(event, floorId) {
    const plan = this.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floorId)}"]`);
    const origin = this._frames[floorId];
    if (!plan || !origin) return null;
    const box = plan.getBoundingClientRect();
    const scale = box.width / Number(plan.dataset.width) || 1;
    return [origin.x + (event.clientX - box.left) / scale / PX_PER_M, origin.z + (event.clientY - box.top) / scale / PX_PER_M];
  }

  /** Other rooms' wall lines on the floor being edited, to line up with. */
  _lines(target) {
    return wallLines(target.floor.rooms.filter((r) => r.id !== target.room.id).map((r) => r.points));
  }

  /** Pick, then drag, a corner or a wall of the selected room. */
  _outlinePointer(event) {
    const corner = event.target.closest?.(".o-corner");
    const wallLine = event.target.closest?.(".o-wall");
    const target = this._outlineTarget();
    if ((!corner && !wallLine) || !target || event.button !== 0) return;
    event.preventDefault();
    const floorId = event.target.closest(".plan")?.dataset.floor;
    const start = this._metres(event, floorId);
    if (!start) return;
    const from = target.points.map((p) => [...p]);
    const lines = this._lines(target);
    const i = Number((corner ?? wallLine).dataset[corner ? "corner" : "wall"]);
    // A second press on the same handle soon after: a double-click. (The
    // first press redraws the handles, so the browser's dblclick never comes.)
    const key = `${corner ? "corner" : "wall"}:${i}`;
    const now = event.timeStamp;
    const double = this._lastPress?.key === key && now - this._lastPress.at < DOUBLE_MS;
    this._lastPress = { key, at: now };
    if (double) {
      this._lastPress = null;
      if (corner) {
        if (target.points.length > 3) {
          this._outlineCorner = null;
          this._saveOutline(deleteCorner(target.points, i));
        }
      } else {
        this._outlineCorner = i + 1;
        this._outlineWall = null;
        this._saveOutline(insertCorner(target.points, i, start), { focus: `.o-corner[data-corner="${i + 1}"]` });
      }
      return;
    }
    this._outlineCorner = corner ? i : null;
    this._outlineWall = corner ? null : i;
    let moved = false;
    this.setPointerCapture(event.pointerId);
    this._dragging = true;
    const onMove = (e) => {
      const at = this._metres(e, floorId);
      if (!at) return;
      const grid = e.shiftKey ? FINE : GRID;
      let points;
      if (corner) {
        const to = [snapTo(at[0], lines.xs, grid), snapTo(at[1], lines.zs, grid)];
        points = moveCorner(from, i, to, e.shiftKey);
      } else {
        const [a, b] = [from[i], from[(i + 1) % from.length]];
        const level = Math.abs(a[1] - b[1]) < 1e-6;
        const upright = Math.abs(a[0] - b[0]) < 1e-6;
        let by;
        if (level) by = snapTo(a[1] + at[1] - start[1], lines.zs, grid) - a[1];
        else if (upright) by = snapTo(a[0] + at[0] - start[0], lines.xs, grid) - a[0];
        else {
          const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
          const [nx, nz] = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
          by = Math.round(((at[0] - start[0]) * nx + (at[1] - start[1]) * nz) / grid) * grid;
        }
        const result = moveOutlineWall(from, i, by);
        points = result.points;
        this._outlineWall = result.wall;
      }
      moved = moved || JSON.stringify(points) !== JSON.stringify(from);
      this._outlinePoints = points;
      this._renderDrawn();
    };
    const stop = () => {
      this.removeEventListener("pointermove", onMove);
      this.removeEventListener("pointerup", onUp);
      this.removeEventListener("pointercancel", onCancel);
      this.removeEventListener("lostpointercapture", onCancel);
      this._dragging = false;
    };
    // Cancelled (the browser took the gesture, or the page went away): the
    // room goes back as it was, nothing saved.
    const onCancel = () => {
      if (!this._dragging) return;
      stop();
      this._outlinePoints = null;
      this._renderDrawn();
    };
    const onUp = () => {
      stop();
      const kind = corner ? "corner" : "wall";
      const index = corner ? this._outlineCorner : this._outlineWall;
      if (moved) {
        this._lastPress = null;
        this._saveOutline(this._outlinePoints, { focus: `.o-${kind}[data-${kind}="${index}"]` });
      } else {
        this._focusAfter = `.o-${kind}[data-${kind}="${index}"]`;
        this._renderDrawn();
      }
    };
    this.addEventListener("pointermove", onMove);
    this.addEventListener("pointerup", onUp);
    this.addEventListener("pointercancel", onCancel);
    this.addEventListener("lostpointercapture", onCancel);
  }

  /** The outline editor's buttons, rooms and chips. True when handled. */
  _outlineClick(event) {
    const action = event.target.closest?.("[data-outline-action]")?.dataset.outlineAction;
    const target = this._outlineTarget();
    if (action) {
      if (action === "close") {
        this._outlineRoom = null;
        this._outlineCorner = this._outlineWall = null;
        this._renderDrawn();
      } else if (target && action === "lshape") {
        this._saveOutline(lShape(target.points));
      } else if (target && action === "delete" && this._outlineCorner !== null) {
        const points = deleteCorner(target.points, this._outlineCorner);
        this._outlineCorner = null;
        this._saveOutline(points);
      } else if (target && action === "length") {
        this._applyWallLength();
      }
      return true;
    }
    const add = event.target.closest?.("[data-add-room]");
    if (add) {
      const areaId = add.dataset.addRoom;
      const area = this._plan.areas.find((a) => a.area_id === areaId);
      // On the area's floor in the plan, if it has one, right of its rooms.
      // Its HA floor's, as the server places it; an area on none goes on
      // the plan's floor that isn't tied to one.
      const floor = (this._plan.building?.floors || []).find((f) => (area?.floor_id ? f.ha_floor === area.floor_id : !f.ha_floor));
      this._saveOutline(newRoom((floor?.rooms || []).map((r) => r.points)), { areaId });
      return true;
    }
    const room = event.target.closest?.(".room[data-room-id]");
    if (room) {
      if (room.dataset.roomId !== this._outlineRoom) {
        this._outlineRoom = room.dataset.roomId;
        this._outlinePoints = null;
        this._outlineCorner = this._outlineWall = null;
        this._note = "";
        this._focusAfter = `.room[data-room-id="${CSS.escape(room.dataset.roomId)}"]`;
        this._renderDrawn();
      }
      return true;
    }
    if (event.target.closest?.(".room")) {
      this._note = "Only the first room of each of your areas can be reshaped here.";
      this._renderDrawn();
      return true;
    }
    return Boolean(event.target.closest?.(".outline-edit"));
  }

  /** The selected wall made the length typed in; the room is then measured. */
  _applyWallLength() {
    const target = this._outlineTarget();
    const wall = this._outlineWall;
    if (!target || wall === null) return;
    const raw = String(this.shadowRoot.querySelector('.editor input[name="length"]')?.value ?? "").replace(",", ".");
    const length = raw.trim() ? Number(raw) : NaN;
    if (!(length >= 0.1 && length <= 100)) {
      this._note = "A wall's length goes from 0.1 m to 100 m.";
      this._renderDrawn();
      return;
    }
    this._saveOutline(setWallLength(target.points, wall, length), { measured: true });
  }

  /** Keys on the outline: arrows move, Delete removes a corner, Escape lets go. */
  _outlineKey(event) {
    if (event.target.closest?.(".editor")) {
      if (event.key === "Enter" && event.target.matches("input")) {
        event.preventDefault();
        this._applyWallLength();
      }
      return;
    }
    const target = this._outlineTarget();
    const room = event.target.closest?.(".room[data-room-id]");
    if (room && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      this._outlineClick(event);
      return;
    }
    if (event.key === "Escape" && target) {
      event.preventDefault();
      this._outlineRoom = null;
      this._outlineCorner = this._outlineWall = null;
      this._renderDrawn();
      return;
    }
    const corner = event.target.closest?.(".o-corner");
    const wallLine = event.target.closest?.(".o-wall");
    if (!target || (!corner && !wallLine)) return;
    const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    const step = event.shiftKey ? FINE : GRID;
    if (corner) {
      const i = Number(corner.dataset.corner);
      this._outlineCorner = i;
      this._outlineWall = null;
      if ((event.key === "Delete" || event.key === "Backspace") && target.points.length > 3) {
        event.preventDefault();
        this._outlineCorner = null;
        this._saveOutline(deleteCorner(target.points, i));
        return;
      }
      const move = moves[event.key];
      if (!move) return;
      event.preventDefault();
      const [x, z] = target.points[i];
      const to = [Math.round((x + move[0] * step) * 1000) / 1000, Math.round((z + move[1] * step) * 1000) / 1000];
      this._saveOutline(moveCorner(target.points, i, to, event.shiftKey), { focus: `.o-corner[data-corner="${i}"]` });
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
    this._outlineWall = wall;
    this._outlineCorner = null;
    this._saveOutline(points, { focus: `.o-wall[data-wall="${wall}"]` });
  }

  // --- Interaction ---

  _onClick(event) {
    if (this._outlines && this._outlineClick(event)) return;
    const action = event.target.closest?.("[data-edit-action]")?.dataset.editAction;
    if (action) {
      if (action === "apply") this._applyMeasurements();
      else if (action === "estimate") this._setMeasured(this._selected, false);
      else if (action === "close") this._select(null);
      return;
    }
    // A door or window with a sensor opens the sensor's details.
    const sensor = this._drawn ? event.target.closest?.(".opening[data-entity]") : null;
    if (sensor) {
      this.dispatchEvent(new CustomEvent("hass-more-info", { detail: { entityId: sensor.dataset.entity }, bubbles: true, composed: true }));
      return;
    }
    const tile = event.target.closest?.(".tile[data-area-id], .room[data-area-id], .chip[data-area-id]");
    if (!tile || this._editing) return;
    this.dispatchEvent(new CustomEvent("area-select", { detail: { area_name: tile.dataset.areaName }, bubbles: true, composed: true }));
  }

  /** The room on the same floor at a point in metres, if any. */
  _roomAt(floor, x, y) {
    const rects = this._layouts.get(floor) || {};
    return Object.entries(rects).find(([, r]) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h)?.[0];
  }

  _onKey(event) {
    if (this._outlines) {
      this._outlineKey(event);
      return;
    }
    if (event.target.closest?.(".editor")) {
      if (event.key === "Enter" && event.target.matches("input")) {
        event.preventDefault();
        this._applyMeasurements();
      } else if (event.key === "Escape") {
        this._select(null);
      }
      return;
    }
    if (this._drawn) {
      // Drawn plans are read-only: Enter or Space opens the room's area.
      if ((event.key === "Enter" || event.key === " ") && event.target.closest?.(".room[data-area-id], .opening[data-entity]")) {
        event.preventDefault();
        this._onClick(event);
      }
      return;
    }
    const tile = event.target.closest?.(".tile[data-area-id]");
    if (!tile) return;
    // While arranging, Enter opens a room's measurements.
    if (this._editing && event.key === "Enter") {
      event.preventDefault();
      this._select(tile.dataset.areaId);
      return;
    }
    if (!this._editing) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        this._onClick(event);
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
    const r = this._rects[id];
    // The room just past this one's edge, that way: they change places.
    const x = dx ? (dx > 0 ? r.x + r.w + 0.1 : r.x - 0.1) : r.x + r.w / 2;
    const y = move[1] ? (move[1] > 0 ? r.y + r.h + 0.1 : r.y - 0.1) : r.y + r.h / 2;
    const other = this._roomAt(this._floorOf.get(id), x, y);
    if (other) this._swap(id, other);
    this.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(id)}"]`)?.focus();
  }

  _onPointerDown(event) {
    if (this._outlines) {
      this._outlinePointer(event);
      return;
    }
    if (!this._editing || event.button !== 0) return;
    const handle = event.target.closest?.(".handle[data-wall]");
    if (handle) {
      this._dragWall(event, handle);
      return;
    }
    const tile = event.target.closest?.(".tile[data-area-id]");
    if (!tile) return;
    event.preventDefault();
    // preventDefault stops the browser focusing it; the arrow keys need it.
    tile.focus({ preventScroll: true });
    tile.setPointerCapture(event.pointerId);
    tile.classList.add("dragging");
    const rtl = getComputedStyle(tile).direction === "rtl";
    // Pointer moves are in screen pixels; the plan may be zoomed to fit.
    const scale = Number(tile.closest(".plan")?.dataset.scale) || 1;
    const start = { x: event.clientX, y: event.clientY };
    const id = tile.dataset.areaId;
    const floor = this._floorOf.get(id);
    const origin = this._origin[floor];
    const { left, top } = box(this._rects[id], origin);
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
      const over = this._roomAt(floor, x, y);
      const next = over && over !== id ? over : null;
      if (next !== target) {
        if (target) this.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(target)}"]`)?.classList.remove("drop");
        if (next) this.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(next)}"]`)?.classList.add("drop");
        target = next;
      }
    };
    const up = (e) => {
      tile.removeEventListener("pointermove", move);
      tile.removeEventListener("pointerup", up);
      tile.removeEventListener("pointercancel", up);
      tile.classList.remove("dragging");
      // A cancelled gesture changes nothing.
      if (e?.type === "pointercancel") {
        if (target) this.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(target)}"]`)?.classList.remove("drop");
        tile.style.insetInlineStart = `${left}px`;
        tile.style.insetBlockStart = `${top}px`;
        return;
      }
      if (target) {
        this._swap(id, target);
        this.shadowRoot.querySelector(`.tile[data-area-id="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
      } else {
        tile.style.insetInlineStart = `${left}px`;
        tile.style.insetBlockStart = `${top}px`;
        // Pressed and let go where it was: open its measurements.
        if (travelled < 4) this._select(id);
      }
    };
    tile.addEventListener("pointermove", move);
    tile.addEventListener("pointerup", up);
    tile.addEventListener("pointercancel", up);
  }

  /**
   * Two rooms on a floor change places. A swap that parts neighbours (more
   * than are parted now) is refused, with why.
   */
  _swap(a, b) {
    const floor = this._floorOf.get(a);
    const rooms = this._floorRooms(floor);
    const result = swapRooms(rooms, this._layouts.get(floor), a, b, this._measured());
    if (result.measured) {
      this._refuse({ refused: "measured", ids: result.measured });
      return;
    }
    if (result.refused) {
      this._refuse({ refused: "parted", pairs: result.refused });
      return;
    }
    this._commit(floor, result.rects);
  }

  /** The rooms drawn on a floor. */
  _floorRooms(floor) {
    return this._plan.areas.filter((r) => this._floorOf.get(r.area_id) === floor);
  }

  /** Say why a change wasn't made (from moveWall, resizeRoom or a swap). */
  _refuse(result) {
    const nameOf = new Map(this._plan.areas.map((r) => [r.area_id, r.area_name]));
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
    this._note = (reasons[result.refused] ?? reasons.stuck)();
    this._render();
  }

  /**
   * Keep a floor's new rooms (and which are measured): draw them, and tell
   * the page, which saves them for everyone.
   */
  _commit(floor, rects, measured = this._measured()) {
    this._note = "";
    this._layouts.set(floor, rects);
    const rooms = this.rooms;
    // In place: the page holds the same plan object, which is how it knows
    // this element still shows it. Drawn from what is saved from now on.
    this._plan.rooms = rooms;
    this._plan.measured = [...measured].sort();
    this._render();
    this.dispatchEvent(
      new CustomEvent("rooms-changed", { detail: { rooms, measured: this._plan.measured }, bubbles: true, composed: true })
    );
  }

  // --- Walls and measurements ---

  /** Drag a run of wall: the rooms either side resize as it goes, in 5 cm steps. */
  _dragWall(event, handle) {
    event.preventDefault();
    const plan = handle.closest(".plan");
    const floor = plan.dataset.floor;
    const wall = this._walls[floor]?.[Number(handle.dataset.wall)];
    if (!wall) return;
    const rooms = this._floorRooms(floor);
    const start = this._layouts.get(floor);
    const measured = this._measured();
    const scale = Number(plan.dataset.scale) || 1;
    const rtl = getComputedStyle(plan).direction === "rtl";
    const from = wall.vertical ? event.clientX : event.clientY;
    let last = { rects: start };
    let pending = null;
    handle.classList.add("dragging");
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
          this._note = "";
          this._layouts.set(floor, result.rects);
          this._render();
        } else {
          // The wall stays where it last could be, and the note says why.
          this._layouts.set(floor, last.rects);
          this._refuse(result);
        }
        this.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floor)}"] .handle[data-wall="${handle.dataset.wall}"]`)?.classList.add("dragging");
      });
    };
    const up = (e) => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      if (pending) cancelAnimationFrame(pending);
      if (e?.type === "pointercancel") {
        // A cancelled gesture changes nothing.
        this._layouts.set(floor, start);
        this._render();
        return;
      }
      const result = apply(); // the last move, even if no frame drew it yet
      if (!result.rects) this._refuse(result);
      if (last.rects !== start) {
        const note = this._note;
        this._commit(floor, last.rects);
        // A refusal on the way still says why the wall stopped.
        if (note) {
          this._note = note;
          this._render();
        }
      } else {
        this._render();
      }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  }

  /** Open (or close, with null) a room's measurements. */
  _select(id) {
    this._selected = id;
    this._draft = null;
    this._note = "";
    this._render();
    if (id) this.shadowRoot.querySelector(".editor input")?.focus();
  }

  /** The measurements form for the selected room, while arranging. */
  _editor(nameOf, measured) {
    const draft = this._draft?.id === this._selected ? this._draft : null;
    const id = this._selected;
    const rect = id && this._rects[id];
    if (!this._editing || !rect) return "";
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
  _applyMeasurements() {
    const id = this._selected;
    if (!id) return;
    const raw = (name) => String(this.shadowRoot.querySelector(`.editor input[name="${name}"]`)?.value ?? "");
    // Kept so a refusal's redraw shows what was typed, not the room's size.
    this._draft = { id, width: raw("width"), depth: raw("depth") };
    const [width, depth] = [this._draft.width, this._draft.depth].map((v) => (v.trim() ? Number(v.replace(",", ".")) : NaN));
    if (!(width >= MIN_ROOM_SIDE && depth >= MIN_ROOM_SIDE && width <= 50 && depth <= 50)) {
      this._note = `Measurements go from ${MIN_ROOM_SIDE.toFixed(1)} m to 50 m.`;
      this._render();
      return;
    }
    const floor = this._floorOf.get(id);
    const measured = this._measured();
    const result = resizeRoom(this._floorRooms(floor), this._layouts.get(floor), id, width, depth, measured);
    if (!result.rects) {
      this._refuse(result);
      return;
    }
    this._draft = null;
    measured.add(id);
    this._commit(floor, result.rects, measured);
  }

  /** Mark a room measured or estimated, without changing its size. */
  _setMeasured(id, value) {
    if (!id) return;
    const measured = this._measured();
    if (value) measured.add(id);
    else measured.delete(id);
    this._commit(this._floorOf.get(id), this._layouts.get(this._floorOf.get(id)), measured);
  }
}

if (!customElements.get("aod-floor-plan")) customElements.define("aod-floor-plan", AodFloorPlan);
