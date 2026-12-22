// The Area tab's layout (#1023): the room's state in a column that stays put,
// and beside it one section at a time, chosen by a row of tabs. The page
// doesn't scroll; a long section scrolls inside itself. Too narrow for two
// columns, it stacks and the page scrolls as usual.
//
// The panel builds what goes in the column and the section; this is the frame
// round them, its tabs, and what has to survive a redraw.

import { sheet } from "./styles.js";

export const SECTIONS = [
  ["timeline", "Timeline"],
  ["sensors", "Sensors"],
  ["week", "Typical week"],
  ["tracker", "Room tracker"],
  ["details", "Details"],
];

const escape = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

/** A card holding one short line, for a section this room has nothing in. */
export const emptySection = (title, text) =>
  `<ha-card><div class="card-content"><h2 class="visually-hidden">${escape(title)}</h2><p class="secondary">${escape(text)}</p></div></ha-card>`;

/**
 * The frame: `side` and `content` are our own HTML. `room` with the section
 * names what is on show, so a redraw keeps its scroll but a change doesn't.
 */
export function areaLayoutHtml({ room, side, section, content }) {
  const tabs = SECTIONS.map(
    ([key, label]) =>
      `<button type="button" role="tab" id="area-tab-${key}" data-section="${key}" aria-controls="area-section" aria-selected="${key === section}" tabindex="${key === section ? 0 : -1}">${label}</button>`
  ).join("");
  return `
    <div class="area-box">
      <div class="area-layout">
        <div class="area-side">${side}</div>
        <div class="area-main">
          <div class="area-tabs" role="tablist" aria-label="Show">${tabs}</div>
          <div class="area-section" id="area-section" role="tabpanel" aria-labelledby="area-tab-${section}" tabindex="0"
            data-shows="${escape(`${section}/${room}`)}">${content}</div>
        </div>
      </div>
    </div>`;
}

/** The section an arrow, Home or End key moves to from `current`, else null. */
export function sectionFromKey(key, current, rtl = false) {
  const keys = SECTIONS.map(([k]) => k);
  const at = keys.indexOf(current);
  const step = { ArrowRight: rtl ? -1 : 1, ArrowLeft: rtl ? 1 : -1 }[key];
  if (step) return keys[(at + step + keys.length) % keys.length];
  return key === "Home" ? keys[0] : key === "End" ? keys.at(-1) : null;
}

/**
 * Note where the column and the section are scrolled, before a redraw
 * replaces them; the returned function puts them back.
 */
export function keepScroll(root) {
  const read = (selector) => root.querySelector?.(selector);
  const section = read(".area-section");
  const was = section && { shows: section.dataset.shows, top: section.scrollTop, side: read(".area-side")?.scrollTop };
  return () => {
    if (!was) return;
    const restore = () => {
      const now = read(".area-section");
      if (now && now.dataset.shows === was.shows) now.scrollTop = was.top;
      const side = read(".area-side");
      if (side) side.scrollTop = was.side;
    };
    restore();
    // A new ha-card lays out its slot a frame or two later.
    requestAnimationFrame(() => requestAnimationFrame(restore));
  };
}

/**
 * Give the frame the height left on the screen, as `--area-height`: what is
 * under `bar` (the app bar's tabs, which stay put) less what comes above the
 * frame in the content, so a scrolled page doesn't change the answer.
 */
export function fitArea(bar, content) {
  const layout = content?.querySelector?.(".area-layout");
  if (!layout?.getBoundingClientRect || !bar?.getBoundingClientRect) return;
  const above = layout.getBoundingClientRect().top - content.getBoundingClientRect().top;
  const foot = parseFloat(getComputedStyle(content).paddingBottom) || 0;
  const height = globalThis.innerHeight - bar.getBoundingClientRect().bottom - 1 - above - foot;
  layout.style.setProperty("--area-height", `${Math.floor(height)}px`);
}

export const areaViewCss = `
/* Less of a foot than other tabs: the frame ends at the foot of the screen */
.content:has(.area-box) { padding-block-end: var(--ha-space-3, 12px); }
.area-box { container: area / inline-size; }
.area-layout { display: grid; gap: var(--ha-space-3, 12px); }
.area-side, .area-main { display: flex; flex-direction: column; min-width: 0; }
.area-side { gap: var(--ha-space-2, 8px); }
.area-links { display: flex; flex-wrap: wrap; gap: var(--ha-space-1, 4px); }

/* They wrap on a phone, rather than hide one off the edge */
.area-tabs {
  display: flex;
  flex-wrap: wrap;
  flex: none;
  border-block-end: 1px solid var(--divider-color, #0000001f);
  margin-block-end: var(--ha-space-2, 8px);
}
.area-tabs button {
  flex: none;
  min-height: 36px;
  padding: 0 var(--ha-space-3, 12px);
  font: inherit;
  color: var(--secondary-text-color, #5e5e5e);
  background: none;
  border: none;
  border-block-end: 2px solid transparent;
  cursor: pointer;
}
.area-tabs button[aria-selected="true"] {
  color: var(--primary-color, #009ac7);
  border-block-end-color: currentColor;
  font-weight: var(--ha-font-weight-medium, 500);
}
.area-tabs button:focus-visible, .area-section:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: -2px; }
@media (hover: hover) {
  .area-tabs button:hover { color: var(--primary-text-color, #141414); }
}
@media (pointer: coarse) {
  .area-tabs button, .area-links ha-button { min-height: 44px; }
}

/* A compact column: it has to fit a 720px screen */
.area-side .card-header { padding: var(--ha-space-2, 8px) var(--ha-space-3, 12px) var(--ha-space-1, 4px); font-size: var(--ha-font-size-l, 16px); }
.area-side .card-content { padding: var(--ha-space-2, 8px) var(--ha-space-3, 12px); }
.area-side .card-header + .card-content { padding-block-start: 0; }
.area-side .summary, .area-side .activity { margin-block-end: var(--ha-space-1, 4px); }
.area-side .meter { margin-block: var(--ha-space-2, 8px) var(--ha-space-1, 4px); }
.area-side .method { margin-block-start: var(--ha-space-1, 4px); }
.area-side p.caption { margin-block: var(--ha-space-1, 4px) 0; }
.area-side .driver { min-height: 40px; padding-block: 2px; column-gap: var(--ha-space-3, 12px); }
.area-side .driver-evidence .meter { width: 40px; }
.area-side .facts { gap: 2px var(--ha-space-3, 12px); line-height: var(--ha-line-height-condensed, 1.2); }

/* The section names itself in its tab: its heading is only heard */
.area-section { container: section / inline-size; min-width: 0; }
.area-section .card-title, .area-section ha-card > h2.card-header {
  position: absolute; width: 1px; height: 1px; padding: 0; overflow: hidden; clip-path: inset(50%); white-space: nowrap;
}
.area-section ha-card > .card-header { padding-block: var(--ha-space-2, 8px) 0; }
.area-section ha-card > .card-content:first-child { padding-block-start: var(--ha-space-3, 12px); }
.area-section .header-end { flex-wrap: wrap; justify-content: flex-end; }
/* The timeline's range and help share the row of its other controls */
.area-section .timeline-controls { justify-content: flex-start; }
.area-section .timeline-controls .header-end { margin-inline-start: auto; }
/* A card-coloured plate, so the probability line never runs through a name */
.area-section .strip-name {
  margin-inline-start: 2px;
  padding: 1px var(--ha-space-1, 4px);
  border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(in srgb, var(--card-background-color, #fff) 88%, transparent);
}
@container section (max-width: 559px) {
  .driver:has(.sensor-figures) { grid-template-rows: auto auto; }
  .driver .sensor-figures {
    grid-column: 2 / -1; flex-direction: row; flex-wrap: wrap; align-items: baseline;
    column-gap: var(--ha-space-2, 8px); text-align: start; white-space: normal;
  }
  .driver:has(.sensor-figures) .driver-type { white-space: normal; }
}

/* Two columns (a panel about 760px wide or more): nothing outgrows the screen */
@container area (min-width: 720px) {
  .area-layout {
    grid-template-columns: clamp(280px, 30cqi, 380px) minmax(0, 1fr);
    grid-template-rows: minmax(0, 1fr);
    height: calc(var(--area-height, 100vh) - var(--safe-area-inset-bottom, 0px));
  }
  /* The column scrolls only on a screen too short for it */
  .area-side, .area-main { min-height: 0; }
  .area-side { overflow-y: auto; }
  .area-side > * { flex: none; }
  /* Where it does scroll, the links stay in reach */
  .area-links { position: sticky; inset-block-end: 0; background: var(--primary-background-color, #fafafa); }
  .area-section { flex: 1; min-height: 0; overflow-y: auto; }
  /* The graph takes what the controls, tags and key leave */
  :host .area-section .timeline .plot { height: clamp(200px, calc(var(--area-height, 700px) - 340px), 460px); }
}
`;

export const areaViewStyle = sheet(areaViewCss);
