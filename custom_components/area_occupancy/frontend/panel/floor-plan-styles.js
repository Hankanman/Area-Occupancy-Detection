// The floor plan's stylesheet: the sketch, the drawn plan and both editors.

import { sheet } from "./styles.js";

const OCCUPIED = `var(--state-binary_sensor-occupancy-on-color, var(--state-binary_sensor-active-color, var(--state-active-color, #ffc107)))`;

export const planStyle = sheet(`
/* One frame for every mode (#1023): a row of controls, the plan under it, and
   one place at the right. It's as high as the window leaves, so the page doesn't
   scroll, and the plan fits what it's given: nothing in the frame moves it. */
:host { display: flex; flex-direction: column; gap: var(--ha-space-3, 12px);
  height: calc(100dvh - var(--aod-plan-chrome, 126px)); min-height: 420px; }
.part { display: contents; }
.bar { flex: none; display: flex; align-items: center; gap: var(--ha-space-4, 16px); height: 40px; overflow: auto hidden; white-space: nowrap; }
::slotted([slot="actions"]) { display: flex; align-items: center; gap: var(--ha-space-1, 4px); flex: none; }
.work { flex: 1; min-height: 0; display: flex; gap: var(--ha-space-4, 16px); }
/* What scrolls is positioned, so hidden text in it can't lengthen the page. */
.side, .floors, .floor-tabs { position: relative; }
.side { flex: none; width: clamp(280px, 26%, 360px); min-height: 0; overflow: hidden auto; display: flex; flex-direction: column;
  gap: var(--ha-space-3, 12px); padding-inline-start: var(--ha-space-4, 16px); border-inline-start: 1px solid var(--divider-color);
  box-sizing: border-box; }
.side .part > * { flex: none; }
::slotted([slot="side"]), ::slotted([slot="ask"]) { flex: none; margin: 0; }
/* One scroller, this place: the device list is as long as it is. */
::slotted([data-device-tray]) { flex: none; }
/* Why something wasn't saved stays in view, however far this place is scrolled. */
::slotted([slot="alert"]) { position: sticky; inset-block-start: 0; z-index: 5; flex: none; background: var(--card-background-color, #fff); }
.picked { display: contents; }
:host([stacked]) { height: auto; min-height: 0; }
/* Nothing is left under the device bar at the foot of a narrow screen. */
:host([docked]) { padding-block-end: var(--aod-dock, 64px); }
/* Room for two rows of buttons is kept, and more taken if it takes more. */
:host([stacked]) .bar { height: auto; min-height: 88px; flex-wrap: wrap; align-content: center; row-gap: 4px; overflow: visible; white-space: normal; }
:host([stacked][slim]) .bar { height: auto; min-height: 0; }
:host([nobar]) .bar { display: none; }
:host([stacked]) .work { flex-direction: column; }
/* The picked thing's controls stay at the foot of the screen, as the device
   placing bar does, while the plan is pressed. Over the zoom buttons, which
   would lie on its words. */
:host([stacked]) .side { display: contents; }
:host([stacked]) .picked { display: block; position: sticky; inset-block-end: 0; z-index: 7;
  max-height: 45vh; overflow-y: auto; background: var(--card-background-color, #fff); }
.help { margin: 0; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.drawn .osm-guide { fill: none; stroke: var(--secondary-text-color); stroke-width: 2px; stroke-dasharray: 8 5; opacity: 0.6; pointer-events: none; }
.drawn .osm-hit { fill: none; stroke: transparent; stroke-width: calc(12px * var(--unzoom, 1)); pointer-events: stroke; cursor: move; }
@media (pointer: coarse) { .drawn .osm-hit { stroke-width: calc(28px * var(--unzoom, 1)); } }
@media (hover: hover) { .drawn .osm-hit:hover + .osm-guide { stroke: var(--primary-color); opacity: 1; } }
.osm-moving .osm-guide { stroke: var(--primary-color); opacity: 1; }
.editor.moving .what, .editor.moving .what .hint { display: block; }
.plan.osm-moving { touch-action: none; }
.plan.osm-moving, .plan.osm-moving * { cursor: move !important; }
.osm-north { display: inline-flex; align-items: center; gap: 4px; }
.osm-north svg { fill: currentColor; }
.osm-credit { color: var(--primary-color); }
.note:empty { display: none; }
.note:not(:empty) { position: sticky; inset-block-start: 0; z-index: 4; }
.note { margin-block-end: var(--ha-space-3, 12px); padding: var(--ha-space-2, 8px) var(--ha-space-3, 12px);
  border-radius: var(--ha-border-radius-md, 8px); font-size: var(--ha-font-size-s, 12px);
  background: color-mix(in srgb, var(--warning-color, #ffa600) 14%, var(--card-background-color, #fff)); color: var(--primary-text-color); }
/* One floor at a time (#940): its switcher beside it, top floor at the top,
   or in a row above it on a narrow card. Every floor lies in one place, the
   others unseen. */
.floor-view { flex: 1; min-width: 0; min-height: 0; display: flex; align-items: flex-start; gap: var(--ha-space-3, 12px); }
.floors { flex: 1; align-self: stretch; min-width: 0; min-height: 0; display: grid; grid-template: minmax(0, 1fr) / minmax(0, 1fr); }
.floor { grid-area: 1 / 1; min-width: 0; min-height: 0; }
.floor[hidden] { display: block; visibility: hidden; }
.floor-tabs { display: flex; flex-direction: column; gap: var(--ha-space-1, 4px); flex: none; max-width: 14em; }
.floor-tab { font: inherit; font-size: var(--ha-font-size-m, 14px); display: flex; align-items: center; gap: var(--ha-space-2, 8px);
  min-height: 44px; min-width: 44px; padding: 4px 8px 4px 12px; cursor: pointer; text-align: start;
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-md, 8px);
  background: var(--card-background-color, #fff); color: var(--primary-text-color); }
.floor-tab[aria-selected="true"] { border-color: var(--primary-color); box-shadow: inset 0 0 0 1px var(--primary-color);
  background: color-mix(in srgb, var(--primary-color) 14%, var(--card-background-color, #fff));
  /* Looks bolder without growing: a wider tab would shift the plan beside it. */
  text-shadow: 0.4px 0 0 currentColor; }
.floor-tab:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
.floor-tab > ha-icon { --mdc-icon-size: 20px; display: flex; width: 20px; height: 20px; flex: none; color: var(--secondary-text-color); }
.floor-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
/* Someone on it: a figure in the occupied colour, its place always kept. */
.floor-who { flex: none; display: flex; width: 20px; height: 20px; box-sizing: border-box; padding: 2px; border-radius: 50%; visibility: hidden; background: ${OCCUPIED};
  color: #212121; --mdc-icon-size: 16px; }
.floor-who ha-icon { display: flex; width: 16px; height: 16px; }
.floor-tab[data-occupied] .floor-who { visibility: visible; }
:host([stacked]) .floor-view { display: block; }
:host([stacked]) .floor-tabs { margin-block-end: var(--ha-space-3, 12px); }
:host([narrow]) .floor-tabs { flex-direction: row; flex-wrap: wrap; max-width: none; padding-block-start: 4px; }
:host([stacked]) .floor-title { flex-wrap: wrap; }
/* Each its own width, a wrapped one too; the figure sits on the corner, so
   four short names share a phone's row. */
:host([narrow]) .floor-tab { position: relative; flex: 0 0 auto; justify-content: center; padding-inline: 8px; }
:host([narrow]) .floor-name { flex: 0 1 auto; }
:host([narrow]) .floor-who { position: absolute; inset-block-start: -6px; inset-inline-end: -4px; --mdc-icon-size: 12px; }
.floor-title {
  display: flex; align-items: center; gap: var(--ha-space-2, 8px); min-width: 0;
  font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-medium, 500); color: var(--primary-text-color);
}
.floor-title[hidden] { display: none; }
.floor-action { font: inherit; font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-normal, 400);
  min-height: 32px; padding: 4px 8px; cursor: pointer; border: 0; background: none; color: var(--primary-color);
  border-radius: var(--ha-border-radius-sm, 4px); }
.floor-action:disabled { opacity: 0.5; cursor: default; }
.trace-elsewhere { font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-normal, 400); color: var(--secondary-text-color); }
@media (hover: hover) { .floor-action:hover:enabled { background: var(--secondary-background-color); } }
.floor-action:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 1px; }
.resketch { display: block; padding: var(--ha-space-3, 12px); border: 1px solid var(--warning-color, #ffa600);
  border-radius: var(--ha-border-radius-md, 8px); font-size: var(--ha-font-size-m, 14px); }
.resketch span { display: block; }
.floor-title ha-icon { --mdc-icon-size: 20px; color: var(--secondary-text-color); }
/* Never scrolled beside the right-hand place: the plan fits. What reaches past
   it, such as a room being drawn, can be anywhere in the space. */
.scroller { display: flex; width: 100%; height: 100%; overflow: hidden; }
.scroller:has(.t-surface:focus-visible) { outline: 3px solid var(--primary-color); outline-offset: -3px; }
/* Unzoomed a finger scrolls the page over the plan, and two never zoom the
   page; zoomed, the plan takes every finger itself. */
.floors { touch-action: pan-x pan-y; }
:host([zoomed]) .floors { touch-action: none; }
.scroller { direction: ltr; }
:host([short]) .bar { min-height: 0; }
/* Only its buttons take a press: the plan under the rest is the plan's. */
.zoomer { grid-area: 1 / 1; place-self: end; z-index: 6; display: flex; flex-direction: column; gap: 2px; margin: 2px; pointer-events: none; }
.zoomer button { pointer-events: auto; width: 44px; height: 44px; display: flex; align-items: center; justify-content: center; padding: 0; cursor: pointer;
  border: 1px solid var(--divider-color); border-radius: 50%; background: var(--card-background-color, #fff); color: var(--primary-text-color); }
.zoomer button[hidden] { display: none; }
.zoomer button[aria-disabled="true"] { opacity: 0.5; cursor: default; }
.zoomer button:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
.zoomer ha-icon { --mdc-icon-size: 22px; display: flex; pointer-events: none; }
/* A plan is a map, not text: left to right in every language, so the tiles
   and the SVG walls agree. The names inside still read in their own direction. */
/* In the middle of its space. */
.plan { position: relative; direction: ltr; flex: none; margin: auto; }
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
@media (hover: hover) { .tile:hover { box-shadow: var(--ha-card-box-shadow, 0 2px 6px rgba(0,0,0,0.15)); } }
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
  display: flex; align-items: center; gap: 2px; overflow: hidden; white-space: nowrap; flex: none; }
.tile .stairs span { min-width: 0; }
.tile .stairs.wrap { align-items: flex-start; }
.tile .stairs.wrap span { white-space: normal; }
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
/* Words are never under full size on screen; far zoomed out a tile says less. */
.plan .tile .name { font-size: calc(14px * max(1, var(--unzoom, 1))); line-height: 1.2; flex-shrink: 0; min-width: 0; }
.plan .tile :is(.state, .pct) { font-size: calc(12px * max(1, var(--unzoom, 1))); line-height: 1.2; }
.plan .tile [hidden] { display: none; }
.plan[data-small] .tile { padding: 2px 4px; }
.plan[data-small] .tile :is(.size, .stairs, .stairs-icon, .top > ha-icon) { display: none; }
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
@media (hover: hover) { .handle:hover { stroke-opacity: 0.35; } }
.handle.dragging { stroke-opacity: 0.35; }
.editor { display: flex; flex-wrap: wrap; align-items: end; gap: var(--ha-space-3, 12px); padding: var(--ha-space-3, 12px);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-md, 8px); }
.editor .what { flex-basis: 100%; font-weight: var(--ha-font-weight-medium, 500); color: var(--primary-text-color);
  display: flex; flex-direction: column; align-items: flex-start; gap: 2px; }
.editor .what .hint { font-weight: normal; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.editor label { display: flex; flex-direction: column; gap: 4px; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.editor input { width: 7em; height: 36px; box-sizing: border-box; padding: 6px 8px; font: inherit; font-size: var(--ha-font-size-m, 14px);
  color: var(--primary-text-color); background: var(--card-background-color, transparent);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-sm, 4px); }
.editor select { max-width: 16em; height: 36px; box-sizing: border-box; padding: 6px 8px; font: inherit; font-size: var(--ha-font-size-m, 14px);
  color: var(--primary-text-color); background: var(--card-background-color, transparent);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-sm, 4px); }
.editor fieldset { display: contents; border: none; }
.editor input:focus-visible, .editor select:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 1px; }
.editor button { font: inherit; font-size: var(--ha-font-size-m, 14px); padding: 6px 14px; cursor: pointer;
  border-radius: var(--ha-border-radius-sm, 4px); border: 1px solid var(--primary-color);
  background: var(--primary-color); color: var(--text-primary-color, #fff); }
.editor button.plain { background: transparent; color: var(--primary-color); border-color: transparent; }
.editor button:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
/* A finger's reach round small things, their looks unchanged. */
.o-reach { display: none; }
@media (pointer: coarse) {
  :host > .bar { height: 44px; }
  .floor-action, .offplan .chip, .editor button { position: relative; }
  .floor-action::after, .offplan .chip::after, .editor button::after { content: ""; position: absolute; inset-inline: 0; inset-block: -6px; }
  .offplan .chip::after { inset-block: -8px; }
  .device::after { content: ""; position: absolute; inset: var(--reach, -7px); }
  ::slotted([slot="actions"]), ::slotted([slot="ask"]) { --ha-button-height: 44px; }
  .editor input:not([type="checkbox"]), .editor select, .offplan input, .offplan select { min-height: 44px; }
  .editor label.check { min-height: 44px; }
  .o-reach { display: inline; }
  .outline-edit circle.o-reach { r: calc(22px * var(--unzoom, 1)); fill: transparent; stroke: none; cursor: grab; touch-action: none; }
  .opening-edit polygon.o-reach { fill: transparent; stroke: transparent; stroke-width: calc(32px * var(--unzoom, 1)); }
}
.legend { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px) var(--ha-space-4, 16px); font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { display: inline-block; width: 14px; height: 10px; border-radius: 3px; border: 1px solid var(--divider-color); }
.legend .k-wall { width: 14px; height: 0; border: none; border-block-start: 4px solid var(--primary-text-color); opacity: 0.55; border-radius: 0; }
.legend .k-assumed { width: 14px; height: 0; border: none; border-block-start: 2px dashed var(--secondary-text-color); border-radius: 0; }
.legend .k-door { width: 14px; height: 0; border: none; border-block-start: 3px dotted var(--primary-color); border-radius: 0; }
.legend .k-out { background: color-mix(in srgb, var(--green-color, #4caf50) 12%, var(--card-background-color, #fff)); border-style: dashed; }
.legend .k-shed { border-width: 2px; border-color: var(--secondary-text-color); }
.legend .k-link { width: 14px; height: 0; border: none; border-block-start: 2px dashed var(--secondary-text-color); opacity: 0.6; border-radius: 0; }
.legend .k-hold { border-style: dashed; border-width: 2px; }
.legend .scale { flex-basis: 100%; }
/* The stored plan, drawn as it is (#970): each room its own outline. */
svg.drawn { display: block; overflow: visible; }
/* Under every room, its outline drawn a wall thick: where rooms are traced
   on their inside faces the gaps between them fill in as solid walls. */
.walls path { fill: none; stroke: color-mix(in srgb, var(--primary-text-color) 42%, var(--card-background-color, #fff));
  stroke-linejoin: miter; }
.room path { fill: var(--card-background-color, #fff); stroke: color-mix(in srgb, var(--primary-text-color) 42%, var(--card-background-color, #fff));
  stroke-width: 1.5; stroke-linejoin: miter; transition: fill 0.6s ease; }
.room[data-area-id] { cursor: pointer; }
@media (hover: hover) { .room[data-area-id]:hover path { stroke: var(--primary-text-color); } }
.room:focus { outline: none; }
.room:focus-visible path { stroke: var(--primary-color); stroke-width: 3; }
.room text { font-family: inherit; fill: var(--primary-text-color); text-anchor: middle; pointer-events: none; }
.room .name { font-size: calc(14px * var(--text, 1)); font-weight: 500; }
.room .detail { font-size: calc(12px * var(--text, 1)); fill: var(--secondary-text-color); }
/* Names no icon could be moved off, above the icons: presses go through. */
svg.names { position: absolute; inset: 0; overflow: visible; pointer-events: none; }
.names text { font-family: inherit; font-weight: 500; text-anchor: middle; fill: var(--primary-text-color); paint-order: stroke;
  stroke: var(--card-background-color, #fff); stroke-width: calc(5px * var(--unzoom, 1)); stroke-linejoin: round; }
.names .untracked text { font-weight: normal; fill: var(--secondary-text-color);
  stroke: color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 8%, var(--card-background-color, #fff)); }
.names .outdoor text { fill: var(--primary-text-color); stroke: color-mix(in srgb, var(--ground, var(--green-color, #4caf50)) var(--tint, 13%), var(--card-background-color, #fff)); }
.names .s-active text { stroke: color-mix(in srgb, ${OCCUPIED} 65%, var(--card-background-color, #fff)); }
.names .s-still text, .names .s-occupied text { stroke: color-mix(in srgb, ${OCCUPIED} 20%, var(--card-background-color, #fff)); }
/* The floor below, while shapes are edited: well under the walls being edited. */
.floor-below { fill: none; stroke: var(--secondary-text-color); stroke-opacity: 0.4; stroke-width: calc(1px * var(--unzoom, 1));
  pointer-events: none; }
/* Doors and windows. */
.opening .cut { fill: var(--card-background-color, #fff); }
.opening .leaf { stroke: var(--secondary-text-color); stroke-width: 2; stroke-linecap: round; }
.opening .swing { fill: none; stroke: var(--secondary-text-color); stroke-width: 1; stroke-dasharray: 3 3; opacity: 0.7; }
.opening .frame { fill: color-mix(in srgb, var(--primary-color) 10%, var(--card-background-color, #fff));
  stroke: var(--secondary-text-color); stroke-width: 1; }
.opening .glass { stroke: var(--primary-color); stroke-width: 1.5; }
.opening .garage { stroke: var(--secondary-text-color); stroke-width: 2; stroke-dasharray: 6 4; }
.opening .bar { stroke: var(--secondary-text-color); stroke-width: 4; }
.opening .sector { stroke: none; fill: var(--warning-color, #ff9800); fill-opacity: 0.25; }
.opening .casement { stroke: var(--primary-color); stroke-width: 3; stroke-linecap: round; }
.opening .overhead { fill: none; stroke: var(--secondary-text-color); stroke-width: 2; stroke-dasharray: 6 4; }
/* No reading shows the drawing as a plan has it; shut and open add their own. */
.opening .bar, .opening .sector, .opening .casement, .opening .overhead { display: none; }
.opening.is-shut .bar, .opening.is-open .sector, .opening.is-open .casement, .opening.is-open .overhead { display: inline; }
.opening.is-shut .leaf, .opening.is-shut .swing, .opening.is-shut .glass, .opening.is-shut .garage,
.opening.is-open .glass, .opening.is-open .garage { display: none; }
.opening .hit { fill: transparent; }
/* A door the sketch guessed: dashed until somebody keeps or changes it. */
.opening.assumed .leaf { stroke-dasharray: 4 4; }
.opening.assumed .swing { opacity: 0.45; }
.opening[data-entity] { cursor: pointer; }
.opening[data-entity]:focus { outline: none; }
.opening[data-entity]:focus-visible .leaf, .opening[data-entity]:focus-visible .frame { stroke: var(--primary-color); stroke-width: 3; }
.opening[data-entity]:focus-visible .bar { stroke: var(--primary-color); stroke-width: 6; }
.opening.is-open .leaf, .opening.is-open .casement, .opening.is-open .overhead { stroke: var(--warning-color, #ff9800); stroke-width: 3; }
.opening.is-open .swing { stroke: var(--warning-color, #ff9800); stroke-width: 1.5; stroke-dasharray: none; opacity: 1; }
.legend .k-opening { width: 16px; height: 14px; fill: none; }
.legend .k-opening .leaf { stroke: var(--secondary-text-color); stroke-width: 1.5; }
.legend .k-opening .swing { stroke: var(--secondary-text-color); stroke-width: 1; stroke-dasharray: 2 2; }
.legend .k-opening .bar { stroke: var(--secondary-text-color); stroke-width: 4; }
.legend .k-opening .open { stroke: var(--warning-color, #ff9800); stroke-width: 2.5; }
.legend .k-opening .arc { stroke-width: 1.5; }
.legend .k-opening .sector { fill: var(--warning-color, #ff9800); fill-opacity: 0.25; }
/* Rooms AOD doesn't track (stairs, a pantry): the house, not a reading. */
.room.untracked path { fill: color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 8%, var(--card-background-color, #fff)); }
.room.untracked .name { font-weight: normal; fill: var(--secondary-text-color); }
/* Open ground: quiet, thin-edged and without walls. Green like the sketch's,
   never the occupancy colour; before the states, so someone there still shows. */
.room.outdoor path { fill: color-mix(in srgb, var(--ground, var(--green-color, #4caf50)) var(--tint, 13%), var(--card-background-color, #fff));
  stroke: color-mix(in srgb, var(--ground, var(--green-color, #4caf50)) 55%, var(--card-background-color, #fff)); stroke-width: 1; }
.room.untracked.outdoor path { fill: color-mix(in srgb, var(--ground, var(--green-color, #4caf50)) var(--tint, 13%), var(--card-background-color, #fff)); }
.room.outdoor .name, .room.outdoor .detail { fill: var(--primary-text-color); }
/* What the ground is, when the plan says: earth's colours, not the theme's,
   and none near the occupancy colour. */
.g-lawn, .g-wild, .g-terrace, .g-path, .g-driveway, .g-pool, .g-bed, .g-balcony { --tint: 30%; }
.g-lawn { --ground: #5f9e4e; }
.g-wild { --ground: #6f8a3c; }
.g-terrace, .g-path, .g-balcony { --ground: #d8c9a0; }
.g-driveway { --ground: #8c8c8c; }
.g-bed { --ground: #8a5a3c; }
.g-pool { --ground: #3aa6d8; }
.room.outdoor:focus-visible path { stroke: var(--primary-color); stroke-width: 3; }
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
.room[data-room-id] { cursor: grab; -webkit-user-select: none; user-select: none; }
.outline-edit { -webkit-user-select: none; user-select: none; }
.room[data-room-id].selected { touch-action: none; }
/* Dragged onto another room: letting go here would be refused. */
.room.selected.bad path { stroke: var(--error-color, #db4437); stroke-dasharray: 6 4; fill: color-mix(in srgb, var(--error-color, #db4437) 15%, var(--card-background-color, #fff)); }
.outline-edit .o-wall { stroke: transparent; stroke-width: 16; stroke-linecap: round; cursor: move; touch-action: none; }
@media (hover: hover) { .outline-edit .o-wall:hover { stroke: color-mix(in srgb, var(--primary-color) 35%, transparent); } }
.outline-edit .o-wall.selected { stroke: color-mix(in srgb, var(--primary-color) 35%, transparent); }
.outline-edit .o-wall:focus { outline: none; }
.outline-edit .o-wall:focus-visible { stroke: color-mix(in srgb, var(--primary-color) 55%, transparent); }
.outline-edit .o-corner { fill: var(--card-background-color, #fff); stroke: var(--primary-color); stroke-width: 2.5; cursor: grab; touch-action: none; }
.outline-edit .o-corner.selected, .outline-edit .o-corner:focus-visible { fill: var(--primary-color); }
.outline-edit .o-corner:focus { outline: none; }
.outline-edit .o-length { font-family: inherit; font-size: calc(11px * max(1, var(--unzoom, 1))); fill: var(--secondary-text-color); text-anchor: middle;
  dominant-baseline: middle; paint-order: stroke; stroke: var(--card-background-color, #fff); stroke-width: 4px; pointer-events: none; }
/* Doors and windows being edited (#933): a grab area over each. */
.opening-edit .o-opening { fill: var(--primary-color); fill-opacity: 0; stroke: var(--primary-color); stroke-opacity: 0; stroke-width: 2;
  cursor: grab; touch-action: none; }
@media (hover: hover) { .opening-edit .o-opening:hover { fill-opacity: 0.15; stroke-opacity: 0.5; } }
.opening-edit .o-opening:focus { outline: none; }
.opening-edit .o-opening:focus-visible { stroke-opacity: 1; stroke-width: 3; }
.opening-edit .o-opening.selected { fill-opacity: 0.25; stroke-opacity: 1; }
.editor .hint.long { flex-basis: 100%; }
.offplan .chip.add ha-icon { --mdc-icon-size: 16px; }
.offplan .chip[aria-disabled="true"] { opacity: 0.5; cursor: progress; }
.offplan input, .offplan select { font: inherit; font-size: var(--ha-font-size-m, 14px); height: 32px; box-sizing: border-box;
  padding: 4px 8px; max-width: 100%; color: var(--primary-text-color); background: var(--card-background-color, #fff);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-sm, 4px); }
.offplan input:focus-visible, .offplan select:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 1px; }
.room-controls { display: flex; flex-wrap: wrap; flex-basis: 100%; align-items: end; gap: var(--ha-space-3, 12px);
  border-block-start: 1px solid var(--divider-color); padding-block-start: var(--ha-space-3, 12px); }
.room-controls.confirm { align-items: center; color: var(--primary-text-color); }
.editor label.check { flex-direction: row; align-items: center; gap: var(--ha-space-2, 8px); min-height: 36px;
  font-size: var(--ha-font-size-m, 14px); color: var(--primary-text-color); }
.add-rooms { display: flex; flex-direction: column; gap: var(--ha-space-4, 16px); }
.offplan { display: flex; flex-wrap: wrap; align-items: center; gap: var(--ha-space-2, 8px); font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
.offplan .chip { font: inherit; display: inline-flex; gap: 6px; align-items: center; cursor: pointer;
  padding: 4px 10px; border-radius: 999px; border: 1px solid var(--divider-color);
  background: var(--card-background-color, #fff); color: var(--primary-text-color); }
.offplan .chip.s-active { background: color-mix(in srgb, ${OCCUPIED} 65%, var(--card-background-color, #fff)); border-color: ${OCCUPIED}; }
.offplan .chip.s-still, .offplan .chip.s-occupied { background: color-mix(in srgb, ${OCCUPIED} 20%, var(--card-background-color, #fff)); }
.offplan .chip:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
.legend .k-outdoor { background: color-mix(in srgb, var(--green-color, #4caf50) 13%, var(--card-background-color, #fff));
  border-color: color-mix(in srgb, var(--green-color, #4caf50) 55%, var(--card-background-color, #fff)); }
.legend .k-untracked { background: color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 8%, var(--card-background-color, #fff)); }
/* A room being drawn (#942): the whole floor takes the presses. */
.trace .t-surface { fill: transparent; cursor: crosshair; }
.trace .t-surface:focus { outline: none; }
/* Beside the right-hand place its edges are out of sight: see .scroller. */
:host([stacked]) .trace .t-surface:focus-visible { stroke: var(--primary-color); stroke-width: 3; }
.trace .t-walls, .trace .t-next, .trace .t-cross { fill: none; stroke: var(--primary-color); stroke-width: 2.5; pointer-events: none; }
.trace .t-walls.closed { fill: color-mix(in srgb, var(--primary-color) 14%, transparent); }
.trace .t-next { stroke-dasharray: 6 4; }
.trace .t-corner { fill: var(--primary-color); pointer-events: none; }
.trace .t-corner.first { fill: var(--card-background-color, #fff); stroke: var(--primary-color); stroke-width: 2.5; }
.trace .t-length { font-size: calc(13px * var(--unzoom, 1)); font-weight: 700; fill: var(--primary-color); text-anchor: middle; pointer-events: none;
  paint-order: stroke; stroke: var(--card-background-color, #fff); stroke-width: 4px; }
.trace-panel .replaces, .trace-panel .slant { flex-basis: 100%; }
.trace-note { flex-basis: 100%; color: var(--error-color, #db4437); }
.visually-hidden { position: absolute; inline-size: 1px; block-size: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
/* A picture of the real plan under the floor (#941): the rooms let it show. */
svg.picture { pointer-events: none; }
.with-picture .room path { fill-opacity: 0.15; }
/* Someone there still shows, through a picture. */
.with-picture .room:is(.s-active, .s-still, .s-occupied) path { fill-opacity: 0.45; }
.with-picture .walls path { stroke-opacity: 0.25; }
/* While it's being placed, its lines show through the outer walls. */
.with-picture.tracing .walls path { stroke-opacity: 0.06; }
/* Names stay readable over whatever is drawn under them. */
.with-picture .room text { paint-order: stroke; stroke: var(--card-background-color, #fff); stroke-width: 4px; }
.picture-note { flex-basis: 100%; color: var(--error-color, #db4437); }
.picture-edit .o-picture { fill: transparent; stroke: var(--primary-color); stroke-width: 1.5; stroke-dasharray: 6 4; }
.picture-edit .o-picture.picking { cursor: crosshair; }
.picture-edit .o-picture.moving { cursor: move; touch-action: none; fill: color-mix(in srgb, var(--primary-color) 8%, transparent); }
.picture-edit .o-picture:focus { outline: none; }
.picture-edit .o-picture:focus-visible { stroke-width: 3; stroke-dasharray: none; }
.picture-edit .o-span { stroke: var(--primary-color); stroke-width: 2; pointer-events: none; }
/* A ring with the place itself left clear, so the wall's end can be seen. */
.picture-edit .o-point { cursor: grab; touch-action: none; }
.picture-edit .o-dot { fill: var(--primary-color); fill-opacity: 0.15; stroke: var(--primary-color); stroke-width: 2; }
/* At least 28 px across on screen, however far the plan is zoomed out. */
.picture-edit .o-grab { fill: none; stroke: transparent; stroke-width: var(--handle-width, 28); pointer-events: stroke; }
.picture-edit .o-point:focus { outline: none; }
.picture-edit .o-point:focus-visible .o-dot { fill-opacity: 0.45; stroke-width: 3; }
.picture-edit .o-name { font-family: inherit; font-size: 13px; font-weight: 700; fill: var(--primary-color); text-anchor: middle;
  paint-order: stroke; stroke: var(--card-background-color, #fff); stroke-width: 4px; pointer-events: none; }
.picture-panel .steps { display: grid; }
.picture-panel .steps > span { grid-area: 1 / 1; }
.picture-panel .steps > .other { visibility: hidden; }
.editor button:disabled { opacity: 0.5; cursor: default; }
.picture-panel input[type="file"] { width: auto; max-width: 100%; height: auto; }
.picture-panel input[type="range"] { width: 10em; padding: 0; border: 0; }
.editor label.check input { width: 18px; height: 18px; }
/* Devices on the plan (#936): HTML over the drawing, each one size on screen
   however far the plan is zoomed. */
.devices { position: absolute; inset: 0; pointer-events: none; }
.device { position: absolute; translate: -50% -50%; display: flex; align-items: center; justify-content: center;
  width: calc(32px * var(--unzoom, 1) * var(--size, 1)); height: calc(32px * var(--unzoom, 1) * var(--size, 1)); box-sizing: border-box; padding: 0; margin: 0;
  border-radius: 50%; border: calc(2px * var(--unzoom, 1)) solid var(--state-icon-color, #44739e);
  background: var(--card-background-color, #fff); color: var(--state-icon-color, #44739e); pointer-events: auto;
  -webkit-user-select: none; user-select: none; }
.device .device-icon { --mdc-icon-size: calc(20px * var(--unzoom, 1) * var(--size, 1)); display: flex; pointer-events: none;
  color: var(--state-icon-color, #44739e); }
.device .facing { position: absolute; inset: calc(-9px * var(--unzoom, 1)); pointer-events: none; }
/* Points down the plan at 0, as headings are measured. */
.device .facing::after { content: ""; position: absolute; inset-block-end: 0; left: 50%; translate: -50% 0;
  border-inline: calc(5px * var(--unzoom, 1)) solid transparent; border-block-start: calc(7px * var(--unzoom, 1)) solid var(--state-icon-color, #44739e); }
/* A guessed position (auto-place) until somebody moves it or says it's right. */
.device.estimated { border-style: dashed; }
.device.gone, .device.warn { border-style: dashed; border-color: var(--warning-color, #ffa600); }
.device.gone .device-icon { color: var(--warning-color, #ffa600); }
.devices.placing .device { cursor: grab; touch-action: none; }
/* A finger's worth round each. */
.devices.placing .device::before { content: ""; position: absolute; inset: var(--reach, calc(-6px * var(--unzoom, 1))); border-radius: 50%; }
.device.cramped .badge { display: none; }
.device:focus-visible { outline: calc(2px * var(--unzoom, 1)) solid var(--primary-color); outline-offset: calc(2px * var(--unzoom, 1)); }
.device.selected { background: var(--primary-color); border-color: var(--primary-color); z-index: 1; }
.device.selected .device-icon { color: var(--text-primary-color, #fff); }
.device.dragging { cursor: grabbing; z-index: 4; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3); }
/* While rooms are edited they're only a reminder, and out of the way. */
.device.pending { opacity: 0.5; }
.devices.faded .device { opacity: 0.35; pointer-events: none; }
/* What a sensor can see (#938): only a picture, so nothing of it takes a press.
   Never filled: the room's colour says who's there, and any tint over it
   changes what it says. An active sensor is its edge, thick and pulsing. */
.coverage { pointer-events: none; }
.cone { fill: none; stroke: var(--primary-color); stroke-opacity: 0.6; stroke-width: 1.25;
  stroke-linejoin: round; }
.cone.assumed { stroke-dasharray: 6 4; }
/* A thin edge all but goes on a dark room: lighter and solid there. */
:host([dark]) .cone { stroke: color-mix(in srgb, var(--primary-color) 75%, var(--primary-text-color)); stroke-opacity: 0.85; stroke-width: 1.5; }
:host([dark]) .cone.active { stroke: var(--primary-color); stroke-opacity: 1; stroke-width: 3.5; }
:host([dark]) .cone.unknown { stroke: var(--secondary-text-color); stroke-opacity: 0.7; }
:host([dark]) .legend .k-cone:not(.active) { border-color: color-mix(in srgb, var(--primary-color) 75%, var(--primary-text-color)); }
.cone.active { stroke-opacity: 1; stroke-width: 3.5; animation: cone-pulse 1.6s ease-in-out infinite; }
@keyframes cone-pulse { 50% { stroke-opacity: 0.4; } }
/* Unavailable or unknown: neither. */
.cone.unknown { stroke: var(--secondary-text-color); stroke-opacity: 0.5; }
.legend .k-cone { border-color: color-mix(in srgb, var(--primary-color) 60%, transparent); }
.legend .k-cone.active { border: 3px solid var(--primary-color); }
.legend .k-cone.assumed { border-style: dashed; }
.cone-handle { position: absolute; z-index: 3; translate: -50% -50%; display: flex; align-items: center; justify-content: center;
  width: calc(28px * var(--unzoom, 1)); height: calc(28px * var(--unzoom, 1)); box-sizing: border-box; border-radius: 50%;
  border: calc(2px * var(--unzoom, 1)) solid var(--primary-color); background: var(--card-background-color, #fff);
  color: var(--primary-color); pointer-events: auto; cursor: grab; touch-action: none; -webkit-user-select: none; user-select: none; }
.cone-handle ha-icon { --mdc-icon-size: calc(18px * var(--unzoom, 1)); display: flex; pointer-events: none; }
.cone-handle.unsaid { border-style: dashed; }
.cone-handle:focus-visible { outline: calc(2px * var(--unzoom, 1)) solid var(--primary-color); outline-offset: calc(2px * var(--unzoom, 1)); }
@media (prefers-reduced-motion: reduce) {
  .room path { transition: none; }
  .cone.active { animation: none; }
  .tile { transition: none; }
  .pulse { display: none; }
}
`);
