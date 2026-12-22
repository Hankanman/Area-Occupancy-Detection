// The Overview's layout (#1023): a summary one line high, a tile per room that
// is the same size occupied or clear, and a home timeline whose strip names
// show and hide their rooms. The panel works out the facts; this is how they
// are laid out.

import { OCCUPIED, sheet } from "./styles.js";

const escape = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

/**
 * One fact of the summary: a value and a few words, linking to `tab` if given.
 * `value` and `label` are our own HTML.
 */
export const factHtml = (value, label, title, tab) => {
  const tag = tab ? "a" : "div";
  return `<${tag}${tab ? ` href="#" data-tab="${tab}"` : ""} class="fact" title="${escape(title)}"><span class="value">${value}</span> <span class="label">${label}</span></${tag}>`;
};

/** The summary card: its facts in a row, then the moments to check, at the end. */
export const summaryHtml = (facts, toCheck) =>
  `<ha-card class="span-all"><div class="card-content overview-line">${facts.join("")}${toCheck}</div></ha-card>`;

export const overviewCss = `
/* The summary: one line, wrapping only where the screen is too narrow for it.
   What is left out moves nothing before it, and the moments keep the end. */
.home-summary {
  margin-block-end: var(--ha-space-3, 12px);
  container-type: inline-size;
  font-size: var(--ha-font-size-m, 14px); /* the em of the queries below */
}
.home-summary .overview-line {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--ha-space-1, 4px) var(--ha-space-6, 24px);
  padding: var(--ha-space-2, 8px) var(--ha-space-4, 16px);
}
.fact {
  display: inline-grid;
  grid-auto-flow: column;
  align-items: baseline;
  align-content: center;
  justify-content: start;
  gap: 0.35em;
  color: inherit;
  text-decoration: none;
  border-radius: var(--ha-border-radius-md, 8px);
}
.fact .value {
  direction: ltr; /* "81–100%" and "4 of 9" read the same in any layout */
  unicode-bidi: isolate;
  font-size: var(--ha-font-size-xl, 20px);
  line-height: var(--ha-line-height-condensed, 1.2);
  font-variant-numeric: tabular-nums;
}
.fact .value .unit {
  font-size: var(--ha-font-size-m, 14px);
  color: var(--secondary-text-color, #5e5e5e);
  margin-inline-start: 2px;
}
.fact .label { color: var(--secondary-text-color, #5e5e5e); }
a.fact:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 2px; }
.to-check { margin-inline-start: auto; }
.to-check .label { color: var(--primary-color, #009ac7); }
@media (hover: hover) { a.fact:hover .label { text-decoration: underline; color: var(--primary-color, #009ac7); } }
a.fact:focus-visible .label { text-decoration: underline; color: var(--primary-color, #009ac7); }
@media (pointer: coarse) {
  a.fact { min-height: 44px; min-width: 44px; }
  .home-summary .overview-line { padding-block: var(--ha-space-1, 4px); }
}
/* A tablet: smaller words. With the sidebar open too, fewer of them (each
   fact's full wording is in its tooltip), and a long room's name is cut short
   rather than take a second line */
@container (max-width: 71em) {
  .home-summary .overview-line { column-gap: var(--ha-space-4, 16px); }
  .fact .label { font-size: var(--ha-font-size-s, 12px); }
  .fact .kind { display: none; }
}
@container (max-width: 58.5em) {
  .home-summary .overview-line { flex-wrap: nowrap; column-gap: var(--ha-space-3, 12px); padding-inline: var(--ha-space-3, 12px); }
  .home-summary .fact { flex: none; white-space: nowrap; }
  .home-summary .fact .value { font-size: var(--ha-font-size-l, 16px); }
  .home-summary .to-check { flex: 0 1 auto; min-width: 0; grid-template-columns: auto minmax(0, 1fr); }
  .to-check .label { overflow: hidden; text-overflow: ellipsis; }
  .fact .with, .fact .more { display: none; }
}
/* A phone: two by two, each number over its words, the four lined up */
@container (max-width: 600px) {
  .home-summary .overview-line { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-rows: 1fr; align-items: stretch; gap: var(--ha-space-1, 4px) var(--ha-space-3, 12px); }
  .home-summary .fact { display: grid; grid-auto-flow: row; grid-template-columns: minmax(0, 1fr); align-content: start; margin: 0; min-width: 0; white-space: normal; }
  .fact .label { line-height: var(--ha-line-height-condensed, 1.2); }
  .home-summary .overview-line { padding-block: 6px; }
  .to-check .label { overflow: visible; }
}

/* The rooms: every tile the same size, whatever its room is doing */
.tiles {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 230px), 1fr));
  grid-auto-rows: 1fr;
  gap: var(--ha-space-3, 12px);
}
@media (min-width: 1500px) { .tiles { grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); } }
ha-card.area-tile {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  grid-template-areas: "head head" "value about" "meter meter";
  align-content: center;
  align-items: center;
  gap: 6px var(--ha-space-3, 12px);
  padding: 10px;
  cursor: pointer;
  height: 100%;
  box-sizing: border-box;
}
ha-card.area-tile:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 2px; }
@media (hover: hover) { ha-card.area-tile:hover { border-color: var(--secondary-text-color, #5e5e5e); } }
/* Occupied: tinted and ringed, to be seen from across a room */
ha-card.area-tile.occupied {
  border-color: ${OCCUPIED};
  background: color-mix(in srgb, ${OCCUPIED} 8%, var(--ha-card-background, var(--card-background-color, #fff)));
}
.tile-head {
  grid-area: head;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--ha-space-1, 4px);
  min-width: 0;
}
.tile-name {
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  font-size: var(--ha-font-size-l, 16px);
  font-weight: var(--ha-font-weight-medium, 500);
  line-height: var(--ha-line-height-condensed, 1.2);
}
.area-tile .probability-value { grid-area: value; }
/* Always the height of an activity and a line of why (or two of why), so no
   state makes a tile, and with it the rows, taller */
.tile-about {
  grid-area: about;
  display: flex;
  flex-direction: column;
  justify-content: center;
  min-width: 0;
  height: calc(var(--ha-font-size-m, 14px) * 1.25 + var(--ha-font-size-s, 12px) * 1.3);
  overflow: hidden;
}
.tile-doing {
  display: flex;
  flex: none;
  align-items: center;
  gap: var(--ha-space-1, 4px);
  min-width: 0;
  white-space: nowrap;
  font-size: var(--ha-font-size-m, 14px);
  font-weight: var(--ha-font-weight-medium, 500);
  line-height: 1.25;
}
.tile-doing span { overflow: hidden; text-overflow: ellipsis; }
.tile-doing ha-icon { --mdc-icon-size: 16px; color: ${OCCUPIED}; flex: none; }
.tile-why {
  display: -webkit-box;
  flex: none;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  line-clamp: 2;
  overflow: hidden;
  font-size: var(--ha-font-size-s, 12px);
  line-height: 1.3;
}
.tile-doing + .tile-why { -webkit-line-clamp: 1; line-clamp: 1; }
/* Door closed and Holding are whole. The reason follows them where a useful
   part of it fits; otherwise it wraps out of sight */
.tile-why.held { display: flex; flex-wrap: wrap; align-content: flex-start; column-gap: 0.35em; max-height: 2.6em; }
.tile-doing + .tile-why.held { max-height: 1.3em; }
.area-tile.held-tight .tile-doing { display: none; }
.area-tile.held-tight .tile-why.held { max-height: 2.6em; }
.tile-held { flex: none; white-space: nowrap; }
.tile-held + .tile-held::before, .tile-held + .tile-cause::before { content: "· "; }
.tile-cause { flex: 1 1 6em; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.area-tile .meter { grid-area: meter; margin: 0; }
/* A phone's half-width tiles: the name has a line to itself, so the state's
   word fits beside the figure, and why goes under the meter */
:host([narrow]) .tiles { gap: var(--ha-space-2, 8px); grid-template-columns: repeat(2, minmax(0, 1fr)); }
:host([narrow]) ha-card.area-tile { grid-template-areas: "name name" "value chips" "meter meter" "about about"; align-content: start; }
:host([narrow]) .tile-head { display: contents; }
:host([narrow]) .tile-name { grid-area: name; }
:host([narrow]) .tile-about { justify-content: flex-start; }
/* A name that would be cut takes the room of the chip's word (see fitTiles) */
:host(:not([narrow])) .area-tile.icon-only .chip-text { display: none; }
:host([narrow]) .tile-head ha-label { grid-area: chips; justify-self: end; }

/* The home timeline: the rooms' names in a column of their own before the
   0-100% labels, showing and hiding their rooms, so no data is under a name */
.home-timeline { margin-block-end: var(--ha-space-2, 8px); }
.home-timeline .card-content { container-type: inline-size; }
.home-timeline .series-toggle:disabled { opacity: 0.5; cursor: default; }
.timeline.strip-toggles { --floor: 260px; --row: 22px; grid-template-columns: auto auto minmax(0, 1fr); }
:host([narrow]) .timeline.strip-toggles { --floor: 200px; }
.strip-toggles .strip-names {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  min-width: 0;
  grid-auto-rows: minmax(0, 1fr);
  padding-block-end: 1px; /* the plot's bottom rule */
}
.strip-toggles .plot, :host([narrow]) .strip-toggles .plot { height: max(var(--floor), calc(var(--strips) * var(--row))); }
.lanes, .line-area { position: absolute; inset: 0; pointer-events: none; }
/* Names end at the labels, so no gap opens between them and the plot */
.strip-slot { display: flex; justify-content: flex-end; min-width: 0; min-height: 0; }
.strip-toggle {
  display: inline-flex;
  align-items: center;
  min-width: 44px;
  max-width: 11em;
  padding: 0;
  border: 0;
  background: none;
  font: inherit;
  color: var(--primary-text-color, #141414);
  cursor: pointer;
}
.room-name {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  max-width: 100%;
  padding: 1px var(--ha-space-2, 8px) 1px 6px;
  border: 1px solid transparent;
  border-radius: var(--ha-border-radius-pill, 9999px);
  font-weight: var(--ha-font-weight-medium, 500);
  line-height: 1.3;
}
.room-text { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.strip-toggle ha-icon { --mdc-icon-size: 14px; }
.strip-toggle[aria-pressed="false"] .room-name {
  color: var(--secondary-text-color, #5e5e5e);
  border: 1px dashed var(--secondary-text-color, #5e5e5e);
}
.strip-toggle:focus-visible { outline: none; }
.strip-toggle:focus-visible .room-name { outline: 2px solid var(--primary-color, #009ac7); }
@media (hover: hover) { .strip-toggle:hover .room-name { border-color: var(--secondary-text-color, #5e5e5e); } }
@media (pointer: coarse) {
  .timeline.strip-toggles { --row: 45px; }
  .home-timeline .series-toggle { min-height: 44px; }
  /* Already tall, so the rows need no more room, and no tag row above */
  .home-timeline .series-legend { row-gap: var(--ha-space-1, 4px); margin-block: var(--ha-space-3, 12px) 0; }
}
/* A phone has no width to spare for a column: the lines get their own height
   at the top, and below them each room has a full-width row for its name, which
   is its button, over its band. The button stops where the band starts */
@container (max-width: 500px) {
  .timeline.strip-toggles { --lines: 160px; --name: 32px; --row: 48px; grid-template-columns: auto minmax(0, 1fr); }
  .strip-toggles .strip-names {
    grid-column: 2; grid-row: 1; align-self: end; z-index: 1;
    height: calc(var(--strips) * var(--row)); margin-block-end: 1px; padding: 0; pointer-events: none;
  }
  .strip-toggles .y-axis { grid-column: 1; grid-row: 1; margin-block-end: calc(var(--strips) * var(--row) - 0.6em); }
  .strip-toggles .plot, :host([narrow]) .strip-toggles .plot { grid-column: 2; grid-row: 1; height: calc(var(--lines) + var(--strips) * var(--row)); }
  .strip-toggles .line-area { inset-block-end: calc(var(--strips) * var(--row) + 4px); }
  .strip-toggles .lanes { inset-block-start: var(--lines); }
  .strip-toggles .band { border-block-start: var(--name) solid transparent; background-clip: padding-box; }
  .strip-toggles .strip-slot { display: block; }
  .strip-toggles .strip-toggle { justify-content: flex-start; width: 100%; max-width: none; height: var(--name); pointer-events: auto; }
  .strip-toggles .names-gutter { display: none; }
}
`;

export const overviewStyle = sheet(overviewCss);

/**
 * What only measuring can tell, so it holds for any name and Home Assistant's
 * text size: where a room's name would be cut short, its chip shows the icon
 * alone; where Door closed and Holding can't share a line with an activity
 * above them, the activity makes way.
 */
export function fitTiles(root) {
  const tiles = [...(root?.querySelectorAll?.(".area-tile") || [])];
  for (const tile of tiles) tile.classList.remove("icon-only", "held-tight");
  const cut = tiles.filter((tile) => {
    const name = tile.querySelector(".tile-name");
    return name && name.scrollWidth > name.clientWidth;
  });
  const tight = tiles.filter((tile) => {
    const why = tile.querySelector(".tile-why.held");
    if (!why) return false;
    const end = why.getBoundingClientRect().bottom + 1;
    return [...why.querySelectorAll(".tile-held")].some((word) => word.getBoundingClientRect().bottom > end);
  });
  for (const tile of cut) tile.classList.add("icon-only");
  for (const tile of tight) tile.classList.add("held-tight");
}
