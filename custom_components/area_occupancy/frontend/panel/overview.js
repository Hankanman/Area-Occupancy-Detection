// The Overview's layout (#1023): a summary one line high, a tile per room that
// is the same size occupied or clear, and a home timeline whose strip names
// show and hide their rooms. The panel works out the facts; this is how they
// are laid out.

import { sheet } from "./styles.js";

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
.home-summary { margin-block-end: var(--ha-space-3, 12px); container-type: inline-size; }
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
.to-check { margin-inline-start: auto; align-items: center; }
.to-check ha-icon { --mdc-icon-size: 18px; color: var(--secondary-text-color, #5e5e5e); }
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
@container (max-width: 1000px) {
  .home-summary .overview-line { column-gap: var(--ha-space-4, 16px); }
  .fact .label { font-size: var(--ha-font-size-s, 12px); }
  .fact .kind { display: none; }
}
@container (max-width: 820px) {
  .home-summary .overview-line { flex-wrap: nowrap; column-gap: var(--ha-space-3, 12px); padding-inline: var(--ha-space-3, 12px); }
  .home-summary .fact { flex: none; white-space: nowrap; }
  .home-summary .fact .value { font-size: var(--ha-font-size-l, 16px); }
  .home-summary .to-check { flex: 0 1 auto; min-width: 0; grid-template-columns: auto minmax(0, 1fr); }
  .to-check .label { overflow: hidden; text-overflow: ellipsis; }
  .fact .more { display: none; }
}
/* A phone: two across, each number with its words wrapping beside it */
@container (max-width: 600px) {
  .home-summary .overview-line { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: var(--ha-space-1, 4px) var(--ha-space-3, 12px); }
  .home-summary .fact { display: flex; flex-wrap: wrap; align-content: center; column-gap: 0.35em; white-space: normal; }
  .home-summary .to-check { margin: 0; flex-wrap: nowrap; align-items: center; }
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
.tile-about { grid-area: about; min-width: 0; }
.tile-doing {
  display: flex;
  align-items: center;
  gap: var(--ha-space-1, 4px);
  min-width: 0;
  white-space: nowrap;
  font-weight: var(--ha-font-weight-medium, 500);
  line-height: var(--ha-line-height-condensed, 1.2);
}
.tile-doing span { overflow: hidden; text-overflow: ellipsis; }
.tile-doing ha-icon { --mdc-icon-size: 16px; flex: none; }
.tile-why {
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  line-clamp: 2;
  overflow: hidden;
}
.tile-doing + .tile-why { -webkit-line-clamp: 1; line-clamp: 1; }
.area-tile .meter { grid-area: meter; margin: 0; }
/* A phone's half-width tiles: the name has a line to itself, so the state's
   word fits beside the figure, and why goes under the meter */
:host([narrow]) .tiles { gap: var(--ha-space-2, 8px); grid-template-columns: repeat(2, minmax(0, 1fr)); }
:host([narrow]) ha-card.area-tile { grid-template-areas: "name name" "value chips" "meter meter" "about about"; align-content: start; }
:host([narrow]) .tile-head { display: contents; }
:host([narrow]) .tile-name { grid-area: name; }
:host([narrow]) .tile-head ha-label { grid-area: chips; justify-self: end; }

/* The home timeline: each strip's name shows and hides its room */
.home-timeline { margin-block-end: var(--ha-space-2, 8px); }
.timeline.strip-toggles .plot {
  --floor: 260px;
  --row: 22px;
  height: max(var(--floor), calc(var(--strips) * var(--row)));
}
:host([narrow]) .timeline.strip-toggles .plot { --floor: 200px; height: max(var(--floor), calc(var(--strips) * var(--row))); }
.strip-toggle {
  display: inline-flex;
  align-items: center;
  height: 100%;
  min-width: 44px;
  padding: 0 var(--ha-space-1, 4px);
  border: 0;
  background: none;
  font: inherit;
  cursor: pointer;
  pointer-events: auto;
}
/* On a plate, so the probability line can't run through a name */
.strip-toggle .strip-name, :host([narrow]) .strip-toggle .strip-name {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px var(--ha-space-2, 8px) 3px 6px;
  border: 1px solid transparent;
  border-radius: var(--ha-border-radius-pill, 9999px);
  background: color-mix(in srgb, var(--card-background-color, #fff) 92%, transparent);
  text-shadow: none;
}
.strip-toggle ha-icon { --mdc-icon-size: 14px; }
.strip-toggle[aria-pressed="false"] .strip-name {
  color: var(--secondary-text-color, #5e5e5e);
  border: 1px dashed var(--secondary-text-color, #5e5e5e);
}
.strip-toggle[aria-pressed="false"] .key { opacity: .3; }
.strip-toggle:focus-visible { outline: none; }
.strip-toggle:focus-visible .strip-name { outline: 2px solid var(--primary-color, #009ac7); }
@media (hover: hover) { .strip-toggle:hover .strip-name { border-color: var(--secondary-text-color, #5e5e5e); } }
/* Picking a room out leaves the other rooms' names readable */
.timeline.strip-toggles.focusing .strip[data-series] { opacity: 1; }
@media (pointer: coarse) {
  .timeline.strip-toggles .plot, :host([narrow]) .timeline.strip-toggles .plot { --row: 45px; }
  .home-timeline .series-toggle { min-height: 44px; }
}
`;

export const overviewStyle = sheet(overviewCss);
