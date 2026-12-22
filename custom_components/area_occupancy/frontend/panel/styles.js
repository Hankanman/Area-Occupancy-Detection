// Styles for the Occupancy panel (#712).
//
// The panel is built from Home Assistant's own elements wherever one exists
// (ha-top-app-bar-fixed, ha-tab-group, ha-card, ha-label, ha-alert,
// ha-spinner, ha-icon, ha-state-icon); those bring their own look and pick up
// the user's theme. This module only covers what HA has no element for:
//
//   hostStyle       page background, base typography
//   appBarStyle     tabs in the app bar's sub-row (as Developer tools does)
//   layoutStyle     content column and card grid, narrow variant
//   occupancyStyle  probability meter, status label, drivers list, states
//   fallbackStyle   a plain look for HA elements that are not defined yet
//
// No Lit and no build step: each export is a constructable stylesheet, ready
// for `this.shadowRoot.adoptedStyleSheets = [...]`. The CSS text is exported
// too (`*Css`) for anything that wants a <style> element instead.
//
// Every colour, size and space is an HA theme variable with a fallback equal
// to HA's default, so user themes, dark mode and font scaling all apply. See
// STYLE_GUIDE.md for the markup each class expects.

/**
 * Build a constructable stylesheet from CSS text.
 * @param {string} cssText
 * @returns {CSSStyleSheet}
 */
export function sheet(cssText) {
  const s = new CSSStyleSheet();
  s.replaceSync(cssText);
  return s;
}

// The colour HA gives an "on" occupancy binary sensor: a theme may set the
// device-class colour, else the binary_sensor active colour, else the global
// active colour. Same fallback chain as HA's own state colouring.
const OCCUPIED = `var(--state-binary_sensor-occupancy-on-color, var(--state-binary_sensor-active-color, var(--state-active-color, #ffc107)))`;

export const hostCss = `
:host {
  display: block;
  height: 100%;
  background: var(--primary-background-color, #fafafa);
  color: var(--primary-text-color, #141414);
  font-family: var(--ha-font-family-body, Roboto, Noto, sans-serif);
  font-size: var(--ha-font-size-m, 14px);
  font-weight: var(--ha-font-weight-normal, 400);
  line-height: var(--ha-line-height-normal, 1.6);
  -webkit-font-smoothing: var(--ha-font-smoothing, antialiased);
  -moz-osx-font-smoothing: var(--ha-moz-osx-font-smoothing, grayscale);
}
*, *::before, *::after { box-sizing: border-box; }
[hidden] { display: none !important; }
a { color: var(--primary-color, #009ac7); }
`;

// Tabs live in ha-top-app-bar-fixed's "subRow" slot. These are the exact
// overrides HA's Developer tools page (ha-panel-tools) applies there: the
// indicator and active text take the app-bar text colour, no track line.
// A tab holding an <a href> (for deep links) gets its padding from the link
// so the whole tab is clickable.
export const appBarCss = `
ha-tab-group {
  --ha-tab-active-text-color: var(--app-header-text-color, white);
  --ha-tab-indicator-color: var(--app-header-text-color, white);
  --ha-tab-track-color: transparent;
}
ha-tab-group-tab:has(> a)::part(base) { padding: 0; }
ha-tab-group-tab > a {
  display: flex;
  align-items: center;
  padding: 1em 1.5em;
  color: inherit;
  text-decoration: none;
}
`;

// Content: the full width of the page, 16px from the app bar (HA's settings
// pages use 28px, which reads as dead space under the tabs), 20px each side.
// Cards sit in a grid that adds a column for every 320px it can fit and drops
// to one column when a card would be narrower than that, as HA's dashboards
// do. Text uses its card's width.
export const layoutCss = `
.content {
  /* The whole width the screen gives: the card grid adds columns as it grows */
  margin: 0 auto;
  padding: var(--ha-space-4, 16px) 20px 28px;
}
:host([narrow]) .content { padding: var(--ha-space-4, 16px) var(--ha-space-2, 8px); }

.cards {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 320px), 1fr));
  gap: var(--ha-space-4, 16px);
  align-items: start;
}
.cards > .span-all { grid-column: 1 / -1; }
/* A full-width row whose few cards share the width between them, rather
   than leaving the rest of the grid's columns empty on a wide screen */
.card-row {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
  gap: inherit;
  align-items: start;
}
:host([narrow]) .cards { gap: var(--ha-space-2, 8px); }

.section + .section { margin-top: var(--ha-space-4, 16px); }

/* One compact header on every card (HA's own is 24px text in a tall box),
   the content following straight on */
.card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--ha-space-2, 8px);
  margin: 0;
  padding: var(--ha-space-3, 12px) var(--ha-space-4, 16px) var(--ha-space-2, 8px);
  font-size: var(--ha-font-size-xl, 20px);
  line-height: var(--ha-line-height-condensed, 1.2);
}
.card-header + .card-content { margin-top: 0; padding-top: 0; }
.card-title { margin: 0; font: inherit; min-width: 0; }
.header-end { display: flex; align-items: center; gap: var(--ha-space-2, 8px); margin-inline-start: auto; }

/* A header's help: a small "?" that opens its text over what follows. The
   negative margin keeps the header as tall as one without it. */
details.help { position: relative; margin-block: calc(-1 * var(--ha-space-1, 4px)); }
details.help > summary {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border-radius: 50%;
  list-style: none;
  cursor: pointer;
  color: var(--secondary-text-color, #5e5e5e);
}
details.help > summary::-webkit-details-marker { display: none; }
details.help > summary:focus-visible { outline: 2px solid var(--primary-color, #009ac7); }
details.help ha-icon { --mdc-icon-size: 20px; }
.help-text {
  position: absolute;
  inset-inline-end: 0;
  inset-block-start: 100%;
  z-index: 4;
  width: max-content;
  max-width: min(360px, 80vw);
  padding: var(--ha-space-3, 12px);
  background: var(--card-background-color, #fff);
  color: var(--primary-text-color, #141414);
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-md, 8px);
  box-shadow: 0 2px 8px rgb(0 0 0 / .15);
  font-size: var(--ha-font-size-m, 14px);
  line-height: var(--ha-line-height-normal, 1.6);
  letter-spacing: normal;
}

/* Heard by screen readers, not shown: a title the tabs already say */
.visually-hidden {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: 0;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

/* The floor plan's right-hand place (#1023): the page's own parts of it. */
ha-card.plan-card > .card-content { padding: var(--ha-space-3, 12px) var(--ha-space-4, 16px); }
.plan-ask span { display: block; padding-block: var(--ha-space-2, 8px); }
[slot="ask"] ha-alert { display: block; margin-block-end: var(--ha-space-2, 8px); }
p[slot="side"] { margin: 0; }
/* Its neighbour suggestions (#934) */
ha-card.plan-suggestions { display: block; }
[slot="side"] .plan-suggestion { flex-wrap: wrap; }
[slot="side"] .plan-suggestion-actions { flex-basis: 100%; }
.plan-suggestion {
  display: flex;
  align-items: center;
  gap: var(--ha-space-3, 12px);
  padding-block: var(--ha-space-2, 8px);
  border-block-start: 1px solid var(--divider-color, rgba(0, 0, 0, 0.12));
}
.plan-suggestion > ha-icon { color: var(--secondary-text-color, #5e5e5e); flex: none; }
.plan-suggestion-text { flex: 1; min-width: 0; }
.plan-suggestion-text .secondary { display: block; color: var(--secondary-text-color, #5e5e5e); }
.plan-suggestion-actions { display: flex; flex-wrap: wrap; justify-content: flex-end; flex: none; }
/* The overview's home timeline, above the areas */
.home-timeline { margin-block-end: var(--ha-space-6, 24px); }
:host([narrow]) .section + .section { margin-top: var(--ha-space-2, 8px); }
`;

export const occupancyCss = `
/* Muted text */
.secondary { color: var(--secondary-text-color, #5e5e5e); }
.caption {
  color: var(--secondary-text-color, #5e5e5e);
  font-size: var(--ha-font-size-s, 12px);
  line-height: var(--ha-line-height-condensed, 1.2);
}

/* Area summary: big number, status label, meter */
.summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--ha-space-3, 12px);
  margin-bottom: var(--ha-space-3, 12px);
}
.activity {
  display: flex;
  align-items: center;
  gap: var(--ha-space-2, 8px);
  margin-bottom: var(--ha-space-3, 12px);
}
.activity ha-icon {
  --mdc-icon-size: 20px;
  color: ${OCCUPIED};
}
.activity-name {
  font-weight: var(--ha-font-weight-medium, 500);
}
.probability-value {
  font-size: var(--ha-font-size-3xl, 28px);
  font-weight: var(--ha-font-weight-normal, 400);
  line-height: var(--ha-line-height-condensed, 1.2);
  font-variant-numeric: tabular-nums;
}
.probability-value .unit {
  font-size: var(--ha-font-size-l, 16px);
  color: var(--secondary-text-color, #5e5e5e);
  margin-inline-start: 2px;
}

/* Probability meter. Set --value and --threshold (0..1) inline. */
.meter {
  --meter-height: 8px;
  --meter-fill: var(--primary-color, #009ac7);
  position: relative;
  height: var(--meter-height);
  margin: var(--ha-space-2, 8px) 0;
  border-radius: var(--ha-border-radius-pill, 9999px);
  background: var(--secondary-background-color, #e5e5e5);
}
.meter.occupied { --meter-fill: ${OCCUPIED}; }
.meter-fill {
  position: absolute;
  inset-block: 0;
  inset-inline-start: 0;
  width: calc(clamp(0, var(--value, 0), 1) * 100%);
  border-radius: inherit;
  background: var(--meter-fill);
  transition: width var(--ha-animation-duration-normal, .25s) ease,
    background-color var(--ha-animation-duration-normal, .25s) ease;
}
.meter-threshold {
  position: absolute;
  inset-block: -4px;
  inset-inline-start: calc(clamp(0, var(--threshold, .5), 1) * 100%);
  width: 2px;
  margin-inline-start: -1px;
  border-radius: 1px;
  background: var(--primary-text-color, #141414);
}
/* The room tracker's clear level: a fainter, shorter marker. */
.meter-threshold.meter-clear {
  inset-block: -2px;
  opacity: .5;
}
.method { margin-block-start: var(--ha-space-2, 8px); }
.meter-scale {
  display: flex;
  justify-content: space-between;
  color: var(--secondary-text-color, #5e5e5e);
  font-size: var(--ha-font-size-s, 12px);
  line-height: var(--ha-line-height-condensed, 1.2);
}

/* Status: HA's own ha-label, tinted by state */
ha-label.status {
  --ha-label-background-color: var(--secondary-background-color, #e5e5e5);
  --ha-label-background-opacity: 1;
  --ha-label-text-color: var(--primary-text-color, #141414);
  --ha-label-icon-color: var(--primary-text-color, #141414);
  flex: none;
}
ha-label.status.occupied {
  --ha-label-background-color: ${OCCUPIED};
  --ha-label-background-opacity: .2;
  border-color: ${OCCUPIED};
}
ha-label.status ha-icon { --mdc-icon-size: 16px; }

/* Drivers: what is pushing the probability, one row each */
.drivers {
  list-style: none;
  margin: 0;
  padding: 0;
}
/* A long sensor list flows into columns when the card is wide enough,
   keeping each row's figures close to its name */
.drivers.sensor-columns {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 480px), 1fr));
  column-gap: var(--ha-space-8, 32px);
}
.driver {
  display: grid;
  grid-template-columns: 24px minmax(0, 1fr) auto;
  align-items: center;
  column-gap: var(--ha-space-4, 16px);
  min-height: 48px;
  padding: var(--ha-space-1, 4px) 0;
}
.driver-icon {
  --mdc-icon-size: 24px;
  color: var(--state-icon-color, var(--state-inactive-color, #9e9e9e));
}
.driver.active .driver-icon { color: ${OCCUPIED}; }
.driver-text { min-width: 0; }
.driver-name {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.driver-type {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  color: var(--secondary-text-color, #5e5e5e);
  font-size: var(--ha-font-size-s, 12px);
  line-height: var(--ha-line-height-condensed, 1.2);
}
.driver-evidence {
  display: flex;
  align-items: center;
  gap: var(--ha-space-2, 8px);
  color: var(--secondary-text-color, #5e5e5e);
  font-size: var(--ha-font-size-s, 12px);
  font-variant-numeric: tabular-nums;
}
.driver-evidence .meter {
  --meter-height: 4px;
  width: 64px;
  margin: 0;
}
.driver:not(.active) .driver-evidence .meter { --meter-fill: var(--state-inactive-color, #9e9e9e); }
:host([narrow]) .driver-evidence .meter { width: 40px; }
/* Overview tiles: each area at a glance, the whole tile a link */
.tiles {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 260px), 1fr));
  gap: var(--ha-space-4, 16px);
}
:host([narrow]) .tiles { gap: var(--ha-space-2, 8px); grid-template-columns: repeat(2, minmax(0, 1fr)); }
:host([narrow]) ha-card.area-tile { padding: var(--ha-space-3, 12px); }
:host([narrow]) .tile-chips .chip-text { display: none; }
:host([narrow]) .tile-name { font-size: var(--ha-font-size-m, 14px); }
:host([narrow]) .tile-main { flex-wrap: wrap; row-gap: 0; }
/* Half-width tiles: two lines of why rather than one cut short */
:host([narrow]) .tile-why {
  white-space: normal;
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  line-clamp: 2;
}
ha-card.area-tile {
  display: flex;
  flex-direction: column;
  gap: var(--ha-space-2, 8px);
  padding: var(--ha-space-4, 16px);
  cursor: pointer;
  /* The same height in a row, so the meters line up */
  height: 100%;
  box-sizing: border-box;
}
ha-card.area-tile:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 2px; }
ha-card.area-tile:hover { border-color: var(--secondary-text-color, #5e5e5e); }
ha-card.area-tile.occupied {
  border-color: ${OCCUPIED};
  background: color-mix(in srgb, ${OCCUPIED} 8%, var(--ha-card-background, var(--card-background-color, #fff)));
}
.tile-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--ha-space-2, 8px);
}
.tile-name {
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  font-size: var(--ha-font-size-l, 16px);
  font-weight: var(--ha-font-weight-medium, 500);
}
.tile-chips { display: flex; gap: var(--ha-space-1, 4px); flex: none; }
.tile-main { display: flex; align-items: baseline; gap: var(--ha-space-3, 12px); min-width: 0; }
.tile-doing {
  display: inline-flex;
  align-items: center;
  gap: var(--ha-space-1, 4px);
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  font-weight: var(--ha-font-weight-medium, 500);
}
.tile-doing ha-icon { --mdc-icon-size: 18px; color: ${OCCUPIED}; flex: none; }
.area-tile .meter { margin: 0; }
.tile-why {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

/* Empty and loading states, inside a card or on their own */
.empty, .loading {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: var(--ha-space-3, 12px);
  padding: var(--ha-space-8, 32px) var(--ha-space-4, 16px);
  text-align: center;
  color: var(--secondary-text-color, #5e5e5e);
}
.empty ha-icon { --mdc-icon-size: 48px; color: var(--disabled-text-color, #bdbdbd); }
.empty-title {
  margin: 0;
  color: var(--primary-text-color, #141414);
  font-size: var(--ha-font-size-l, 16px);
  font-weight: var(--ha-font-weight-medium, 500);
}
.empty p { margin: 0; max-width: 40ch; }

@media (prefers-reduced-motion: reduce) {
  .meter-fill { transition: none; }
}
`;

// Elements upgrade in place once HA defines them, so the panel can render
// straight away; these rules only matter for the moment (or the release) in
// which an element is not registered yet. In 2026.11 all of them are already
// defined when a custom panel loads, so normally none of this applies.
export const fallbackCss = `
ha-top-app-bar-fixed:not(:defined) { display: block; }
ha-top-app-bar-fixed:not(:defined) > [slot="title"] {
  display: flex;
  align-items: center;
  height: var(--header-height, 56px);
  padding-inline-start: var(--ha-space-6, 24px);
  background: var(--app-header-background-color, #fff);
  color: var(--app-header-text-color, #141414);
  font-size: var(--ha-font-size-xl, 20px);
}
ha-top-app-bar-fixed:not(:defined) > [slot="navigationIcon"],
ha-top-app-bar-fixed:not(:defined) > [slot="actionItems"] { display: none; }
ha-top-app-bar-fixed:not(:defined) > [slot="subRow"] {
  display: flex;
  overflow-x: auto;
  background: var(--app-header-background-color, #fff);
  color: var(--app-header-text-color, #141414);
  border-bottom: var(--app-header-border-bottom, 1px solid var(--divider-color, #0000001f));
}
ha-tab-group-tab:not(:defined) { display: block; padding: 1em 1.5em; opacity: .8; }
ha-tab-group-tab:not(:defined)[active] { opacity: 1; box-shadow: inset 0 -2px 0 currentColor; }
ha-tab-group-tab:not(:defined) > a { padding: 0; }

ha-card:not(:defined) {
  display: block;
  background: var(--ha-card-background, var(--card-background-color, #fff));
  border: var(--ha-card-border-width, 1px) solid var(--ha-card-border-color, var(--divider-color, #e0e0e0));
  border-radius: var(--ha-card-border-radius, var(--ha-border-radius-lg, 12px));
  box-shadow: var(--ha-card-box-shadow, none);
  color: var(--primary-text-color, #141414);
}
ha-card:not(:defined) > .card-header { font-weight: var(--ha-font-weight-normal, 400); }
ha-card:not(:defined) > .card-content { padding: var(--ha-space-4, 16px); }
ha-card:not(:defined) > .card-header + .card-content { padding-top: 0; }
ha-card:not(:defined) > .card-actions {
  padding: var(--ha-space-2, 8px);
  border-top: 1px solid var(--divider-color, #e8e8e8);
}

ha-label:not(:defined) {
  display: inline-flex;
  align-items: center;
  height: 20px;
  padding: 0 12px;
  border-radius: var(--ha-border-radius-md, 8px);
  background: var(--secondary-background-color, #e5e5e5);
  font-size: var(--ha-font-size-s, 12px);
  font-weight: var(--ha-font-weight-medium, 500);
  white-space: nowrap;
}
ha-label:not(:defined) > [slot="icon"] { display: none; }
ha-label.status.occupied:not(:defined) {
  background: color-mix(in srgb, ${OCCUPIED} 20%, transparent);
  box-shadow: inset 0 0 0 1px ${OCCUPIED};
}

ha-alert:not(:defined) {
  display: block;
  padding: var(--ha-space-2, 8px) var(--ha-space-3, 12px);
  border-radius: var(--ha-border-radius-sm, 4px);
  background: var(--secondary-background-color, #e5e5e5);
}

ha-spinner:not(:defined), ha-icon:not(:defined), ha-state-icon:not(:defined) {
  display: inline-block;
  width: 24px;
  height: 24px;
}
`;

// The area tab: weekly heatmap, learned sensor figures, area facts.
export const areaCss = `
/* Area picker: a second tab row inside the content */
.area-picker {
  display: block;
  margin-block-end: var(--ha-space-4, 16px);
}
/* First on the page, the room tabs sit straight under the page's own tabs
   as a second row, not below a gap (the tabs bring their own padding) */
.content > .area-picker:first-child { margin-block-start: calc(-1 * var(--ha-space-4, 16px)); }

/* Weekly heatmap. One row per weekday, 24 hour cells. Each cell sets
   --v (0..1) inline; the colour mixes the card background towards the
   primary colour, so themes and dark mode apply. */
/* The heatmap's card is the size container its cells measure (cqi) */
.card-content:has(> .heatmap) { container-type: inline-size; }
.heatmap {
  display: grid;
  grid-template-columns: auto repeat(24, minmax(0, 1fr));
  gap: 2px;
  align-items: center;
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  font-variant-numeric: tabular-nums;
}
.heatmap .day {
  padding-inline-end: var(--ha-space-2, 8px);
  white-space: nowrap;
}
.heatmap .hour {
  text-align: center;
  overflow: hidden;
}
.heatmap .cell {
  /* About 1.6 times as wide as tall, from the heatmap's own width (24
     columns after the day labels); on a wide screen the cells keep filling
     the width but stop growing taller. */
  height: clamp(8px, calc((100cqi - 40px) / 24 / 1.6), 28px);
  border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(
    in srgb,
    var(--primary-color, #009ac7) calc(var(--v, 0) * 100%),
    var(--secondary-background-color, #e5e5e5)
  );
}
.heatmap .cell.unlearned {
  background: transparent;
  box-shadow: inset 0 0 0 1px var(--divider-color, #0000001f);
}
.heatmap .cell.now {
  outline: 2px solid var(--primary-text-color, #141414);
  outline-offset: 1px;
}
.heatmap-legend {
  display: flex;
  align-items: center;
  gap: var(--ha-space-2, 8px);
  margin-block-start: var(--ha-space-3, 12px);
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}
.heatmap-legend .ramp {
  flex: 0 0 96px;
  height: 8px;
  border-radius: var(--ha-border-radius-pill, 9999px);
  background: linear-gradient(
    to right,
    var(--secondary-background-color, #e5e5e5),
    var(--primary-color, #009ac7)
  );
}
:host-context([dir="rtl"]) .heatmap-legend .ramp { transform: scaleX(-1); }
:host([narrow]) .heatmap { gap: 1px; font-size: 10px; }
:host([narrow]) .heatmap .cell { aspect-ratio: 1; border-radius: 2px; }

/* Learned figures on the right of a sensor row */
.sensor-figures {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 2px;
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  font-variant-numeric: tabular-nums;
  text-align: end;
  white-space: nowrap;
}
.sensor-figures .primary-figure {
  color: var(--primary-text-color, #141414);
  font-size: var(--ha-font-size-m, 14px);
}
.driver.unavailable .driver-name { color: var(--disabled-text-color, #bdbdbd); }
/* Narrow: the learned figures drop below the name, so neither is cut short */
:host([narrow]) .driver:has(.sensor-figures) { grid-template-rows: auto auto; }
:host([narrow]) .driver .sensor-figures {
  grid-column: 2 / -1;
  flex-direction: row;
  flex-wrap: wrap;
  align-items: baseline;
  column-gap: var(--ha-space-2, 8px);
  text-align: start;
  white-space: normal;
}
:host([narrow]) .driver:has(.sensor-figures) .driver-type { white-space: normal; }

/* Area facts: label / value pairs */
.facts {
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: var(--ha-space-2, 8px) var(--ha-space-4, 16px);
  margin: 0;
}
.facts dt { color: var(--secondary-text-color, #5e5e5e); }
.facts dd { margin: 0; font-variant-numeric: tabular-nums; min-width: 0; overflow-wrap: anywhere; }

/* Room tracker card: the belief and the sensors side by side */
.tracker-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: var(--ha-space-4, 16px);
  margin-block: var(--ha-space-4, 16px);
}
.subheader {
  margin: 0 0 var(--ha-space-2, 8px);
  font-size: var(--ha-font-size-m, 14px);
  font-weight: var(--ha-font-weight-medium, 500);
  color: var(--secondary-text-color, #5e5e5e);
}
ha-alert + ha-alert { display: block; margin-block-start: var(--ha-space-2, 8px); }
ha-expansion-panel { display: block; margin-block-start: var(--ha-space-2, 8px); }
ha-expansion-panel > .facts { padding-block: var(--ha-space-2, 8px); }

/* All details: nested folds inside the expansion panels */
details.nested > summary {
  cursor: pointer;
  color: var(--secondary-text-color, #5e5e5e);
}
details.nested[open] > summary { margin-block-end: var(--ha-space-2, 8px); }
details.nested { margin-block: 2px; }
.muted { color: var(--secondary-text-color, #5e5e5e); }
.table-scroll { overflow-x: auto; max-inline-size: 100%; }
`;

/* ------------------------------------------------------------------ */
/* Accuracy and health tabs                                           */
/* ------------------------------------------------------------------ */
const FALSE_ON = `var(--warning-color, #ffa600)`;
const FALSE_OFF = `var(--error-color, #db4437)`;

export const insightCss = `
/* Headline figures: a big number over a short label */
.figures {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: var(--ha-space-4, 16px);
  margin-block-end: var(--ha-space-4, 16px);
}
.figure .value {
  font-size: var(--ha-font-size-2xl, 24px);
  line-height: var(--ha-line-height-condensed, 1.2);
  font-variant-numeric: tabular-nums;
}
.figure .value .unit {
  font-size: var(--ha-font-size-m, 14px);
  color: var(--secondary-text-color, #5e5e5e);
  margin-inline-start: 2px;
}
.figure .label {
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}
/* The overview's summary: three answers in a row above the timeline */
.home-summary { margin-block-end: var(--ha-space-4, 16px); }
.summary-figures {
  /* Three across, even on a phone: each is a number and a few words */
  grid-template-columns: repeat(3, minmax(0, 1fr));
  margin-block-end: 0;
}
.summary-figures .label { font-size: var(--ha-font-size-m, 14px); }
a.figure { color: inherit; text-decoration: none; border-radius: var(--ha-border-radius-md, 8px); }
/* Moments to check (#788): one line under the figures */
.to-check {
  display: flex; align-items: center; gap: var(--ha-space-2, 8px);
  padding-block-start: 0; color: var(--secondary-text-color, #5e5e5e);
}
.to-check ha-icon { --mdc-icon-size: 18px; }
.to-check a { color: var(--primary-color, #009ac7); text-decoration: none; }
.to-check a:hover, .to-check a:focus-visible { text-decoration: underline; }
/* The three read alike; a link says so on hover and focus (#824) */
a.figure:hover .label, a.figure:focus-visible .label { text-decoration: underline; color: var(--primary-color, #009ac7); }
a.figure:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 4px; }
.suggestion { display: flex; align-items: center; gap: var(--ha-space-3, 12px); margin-block-end: var(--ha-space-3, 12px); }
.suggestion .caption { margin: 0; flex: 1; }
.issue-fix { margin-block-start: var(--ha-space-2, 8px); }
.history-note { margin-block-start: var(--ha-space-2, 8px); }
:host([narrow]) .summary-figures { gap: var(--ha-space-2, 8px); }
:host([narrow]) .summary-figures .value { font-size: var(--ha-font-size-xl, 20px); }
:host([narrow]) .summary-figures .label { font-size: var(--ha-font-size-s, 12px); }
.swatch {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
  margin-inline-end: 4px;
  vertical-align: baseline;
}
.swatch.false-on, .day-bars .false-on { background: ${FALSE_ON}; }
.swatch.false-off, .day-bars .false-off { background: ${FALSE_OFF}; }

/* Wrong minutes per day: one stacked column a day, oldest on the left */
.day-chart {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 0 var(--ha-space-2, 8px);
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  font-variant-numeric: tabular-nums;
}
.day-chart .y-axis {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  text-align: end;
  height: 96px;
}
.day-bars {
  display: grid;
  grid-auto-flow: column;
  grid-auto-columns: minmax(0, 1fr);
  gap: 2px;
  align-items: end;
  height: 96px;
  border-block-end: 1px solid var(--divider-color, #0000001f);
}
.day-bars .bar {
  display: flex;
  flex-direction: column-reverse;
  height: 100%;
}
.day-bars .bar > div { min-height: 0; }
.day-bars .bar > .false-off { border-radius: 0; }
.day-bars .bar > :last-child { border-start-start-radius: 2px; border-start-end-radius: 2px; }
.day-bars .bar.unscored, .swatch.unscored { background: repeating-linear-gradient(
  135deg, transparent 0 3px, var(--divider-color, #0000001f) 3px 4px); }
.swatch.unscored { box-shadow: inset 0 0 0 1px var(--divider-color, #0000001f); }
/* A day with nothing wrong: a short tick on the baseline */
.day-bars .bar.right > div, .swatch.right { background: var(--success-color, #43a047); }
.day-bars .bar.right > div { height: 3px; }
.day-chart .x-axis {
  grid-column: 2;
  display: flex;
  justify-content: space-between;
  margin-block-start: var(--ha-space-1, 4px);
}
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  gap: var(--ha-space-1, 4px) var(--ha-space-4, 16px);
  margin-block-start: var(--ha-space-3, 12px);
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}

/* Health: issue rows reuse .drivers; the details wrap under the name */
.issue-details {
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  white-space: normal;
}
.driver .issue-since {
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
ha-icon.driver-icon { color: var(--state-icon-color, var(--secondary-text-color, #5e5e5e)); }

/* A plain data table, in the look of HA's settings lists */
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
.data-table th {
  text-align: start;
  font-weight: var(--ha-font-weight-medium, 500);
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  padding: var(--ha-space-2, 8px);
  border-block-end: 1px solid var(--divider-color, #0000001f);
}
.data-table td {
  padding: var(--ha-space-2, 8px);
  border-block-end: 1px solid var(--divider-color, #0000001f);
  vertical-align: top;
}
.data-table tr:last-child td { border-block-end: none; }
:host([narrow]) .data-table .wide { display: none; }
.cards > ha-alert { grid-column: 1 / -1; }
`;

export const hostStyle = sheet(hostCss);
export const appBarStyle = sheet(appBarCss);
export const layoutStyle = sheet(layoutCss);
export const occupancyStyle = sheet(occupancyCss);
export const fallbackStyle = sheet(fallbackCss);
export const areaStyle = sheet(areaCss);
export const insightStyle = sheet(insightCss);

/** Every sheet, in cascade order, for the panel's shadow root. */
export const panelStyles = [
  hostStyle,
  appBarStyle,
  layoutStyle,
  occupancyStyle,
  areaStyle,
  insightStyle,
  fallbackStyle,
];
