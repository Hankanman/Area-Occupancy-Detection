// The neighbouring rooms under an area's timeline (#838): one strip per room,
// on the graph's own time axis, showing when it was occupied. Display only,
// for someone tagging a period to see what the rooms around were doing.
//
// Pure functions over plain data: the panel fetches the history, this draws.

import { sheet } from "./styles.js";
import { historyRequest, stateRuns, windowLabel } from "./timeline.js";

/** How many occupied periods a strip's spoken summary names, latest ones. */
const SPOKEN_PERIODS = 5;

/**
 * Held history older than this (well over the panel's 30 s refresh) is not
 * carried on: after that nothing has confirmed the rooms stayed as they were.
 */
const STALE_MS = 2 * 60e3;

const escape = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

/**
 * The rooms to draw: the area's configured neighbours (`detail.adjacency`,
 * by name) that are still areas, in name order. One that is no longer
 * configured has no overview entry and is skipped.
 */
export function neighbourRooms(detail, areas) {
  const byName = new Map((areas || []).map((a) => [a.area_name, a]));
  return [...new Set(detail?.adjacency?.neighbours || [])]
    .filter((name) => name !== detail.area_name && byName.has(name))
    .sort((a, b) => a.localeCompare(b))
    .map((name) => ({ name, entity_id: byName.get(name).occupancy_entity_id || null }));
}

/** The history request for the rooms over the graph's window, or null. */
export function neighbourRequest(rooms, rangeKey, end) {
  const sensors = rooms.filter((r) => r.entity_id);
  return sensors.length ? historyRequest({ sensors }, rangeKey, end) : null;
}

const KINDS = { on: "occupied", off: "clear" };

/**
 * One room's window as [{from, to, kind}], covering it end to end: `occupied`,
 * `clear`, or `none` where nothing was recorded (before its first row, while
 * unavailable, and after `until`, the time the held history reaches).
 */
export function roomRuns(rows, start, end, until = end) {
  return stateRuns(rows, start, end, Math.min(end, until), (s) => KINDS[s] ?? "none");
}

const clock = (t, lang, withDay) =>
  new Intl.DateTimeFormat(lang, {
    weekday: withDay ? "short" : undefined,
    hour: "2-digit",
    minute: "2-digit",
  }).format(t);

/** A period's ends as text; under a minute they read the same. */
function span(r, lang, withDay) {
  const from = clock(r.from, lang, withDay);
  const to = clock(r.to, lang, withDay);
  return { from, to, brief: from === to };
}

function lengthText(ms) {
  const minutes = Math.round(ms / 60e3);
  if (minutes < 1) return "under a minute";
  const hours = Math.floor(minutes / 60);
  return hours ? `${hours} h ${minutes % 60} min` : `${minutes} min`;
}

/** A strip in words, for a screen reader. */
export function roomSummary(name, runs, lang = navigator.language || "en", now = null) {
  const occupied = runs.filter((r) => r.kind === "occupied");
  const total = (list) => list.reduce((sum, r) => sum + r.to - r.from, 0);
  const missing = total(runs.filter((r) => r.kind === "none"));
  if (missing && missing === total(runs)) return `${name}: no data for this period.`;
  const withDay = runs.length > 0 && new Date(runs[0].from).getDate() !== new Date(runs.at(-1).to - 1).getDate();
  const periods = occupied
    .slice(-SPOKEN_PERIODS)
    .map((r) => {
      const { from, to, brief } = span(r, lang, withDay);
      if (r.to === now) return `${from} to now`;
      return brief ? `briefly at ${from}` : `${from} to ${to}`;
    })
    .join(", ");
  const earlier = occupied.length - SPOKEN_PERIODS;
  const said = occupied.length
    ? `occupied for ${lengthText(total(occupied))} in all: ${earlier > 0 ? `${earlier} earlier, then ` : ""}${periods}`
    : missing
      ? "not occupied in what was recorded"
      : "clear throughout";
  return `${name}: ${said}.${missing ? ` No data for ${lengthText(missing)}.` : ""}`;
}

function stripHtml(runs, start, end) {
  const lang = navigator.language || "en";
  const pct = (ms) => ((ms / (end - start)) * 100).toFixed(3);
  return runs
    .filter((r) => r.kind !== "clear") // the track itself reads as clear
    .map((r) => {
      const label = r.kind === "occupied" ? "Occupied" : "No data";
      const { from, to, brief } = span(r, lang);
      const when = brief ? `briefly at ${from}` : `${from} – ${to}`;
      return `<div class="neighbour-run ${r.kind}" title="${label} ${escape(when)}"
        style="inset-inline-start: ${pct(r.from - start)}%; width: max(1px, ${pct(r.to - r.from)}%)"></div>`;
    })
    .join("");
}

/**
 * The section, as rows of the timeline's own grid so each strip shares the
 * graph's time axis. `data` is the rooms' history as last fetched for this
 * window (`{history, at, error}`, or null while loading); `model` is the
 * drawn graph's, `rangeKey` and `windowEnd` (null: live) name the window.
 * No rooms: nothing at all.
 */
export function neighbourHtml(rooms, data, model, rangeKey, windowEnd = null, now = Date.now()) {
  if (!rooms.length) return "";
  const { start, end } = model;
  const when = windowLabel(rangeKey, windowEnd);
  const loaded = Boolean(data?.history);
  // A failed refresh, or history gone old, stops the strips at its fetch.
  const until = data && (data.error || end - data.at > STALE_MS) ? data.at : end;
  // The graph's right edge is this moment: a room still occupied there is so "to now".
  const openEnd = windowEnd === null && now - end < STALE_MS ? end : null;
  const rows = rooms
    .map((room) => {
      const ready = loaded || !room.entity_id;
      const runs = ready ? roomRuns(data?.history?.[room.entity_id], start, end, until) : [];
      const waiting = data?.error ? "history not loaded" : "loading";
      const label = `${when}. ${ready ? roomSummary(room.name, runs, undefined, openEnd) : `${room.name}: ${waiting}.`}`;
      return `
        <button type="button" class="neighbour-name" dir="auto" data-neighbour-area="${escape(room.name)}"
          title="Open ${escape(room.name)}">${escape(room.name)}</button>
        <div class="neighbour-strip${ready ? "" : " pending"}" role="img" aria-label="${escape(label)}">
          ${ready ? stripHtml(runs, start, end) : ""}<div class="cursor"></div><div class="tag-selection"></div>
        </div>`;
    })
    .join("");
  const failed = data?.error
    ? `<div class="neighbour-note" role="alert">Could not load the neighbouring rooms' history: ${escape(data.error)}</div>`
    : "";
  return `
    <div class="neighbour-head">
      <h2>Neighbouring rooms</h2>
      <span><span class="neighbour-key occupied"></span>Occupied</span>
      <span><span class="neighbour-key clear"></span>Clear</span>
      <span><span class="neighbour-key none"></span>No data</span>
    </div>
    ${failed}
    ${rows}`;
}

const occupiedColour =
  "var(--state-binary_sensor-occupancy-on-color, var(--state-binary_sensor-active-color, var(--state-active-color, #ffc107)))";
const hatching =
  "repeating-linear-gradient(45deg, color-mix(in srgb, var(--secondary-text-color, #5e5e5e) 55%, transparent) 0 1px, transparent 1px 5px)";

export const neighbourCss = `
.neighbour-head {
  grid-column: 1 / -1;
  display: flex; flex-wrap: wrap; align-items: center;
  gap: var(--ha-space-1, 4px) var(--ha-space-3, 12px);
  margin-block: var(--ha-space-3, 12px) var(--ha-space-2, 8px);
}
.neighbour-head h2 {
  margin: 0; margin-inline-end: auto;
  font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-medium, 500);
  color: var(--primary-text-color, #141414);
}
.neighbour-head > span { display: inline-flex; align-items: center; gap: 6px; }
.neighbour-note { grid-column: 1 / -1; color: var(--error-color, #db4437); margin-block-end: var(--ha-space-2, 8px); }
/* Compact rows, so a hall with many neighbours stays short */
.neighbour-name {
  justify-self: end; align-self: center;
  max-width: 10em; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  font: inherit; line-height: 1.5; color: var(--primary-color, #009ac7);
  background: none; border: none; padding: 0; margin-block-end: var(--ha-space-1, 4px); cursor: pointer;
}
@media (hover: hover) { .neighbour-name:hover { text-decoration: underline; } }
.neighbour-name:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 1px; }
.neighbour-strip, .neighbour-key {
  background: var(--secondary-background-color, #e5e5e5);
}
.neighbour-strip {
  position: relative; height: 14px; align-self: center; overflow: hidden;
  /* read and dragged as the graph is */
  cursor: crosshair; touch-action: pan-y;
  margin-block-end: var(--ha-space-1, 4px);
}
.neighbour-strip.pending { background: none; outline: 1px dashed var(--divider-color, #0000001f); outline-offset: -1px; }
.neighbour-run { position: absolute; inset-block: 0; }
.neighbour-run.occupied, .neighbour-key.occupied { background: ${occupiedColour}; }
.neighbour-run.none, .neighbour-key.none { background: ${hatching}, var(--card-background-color, #fff); }
.neighbour-key {
  display: inline-block; width: 16px; height: 10px;
  border: 1px solid var(--divider-color, #0000001f);
}
/* Phones have no width to spare beside the graph: the name goes above */
:host([narrow]) .neighbour-name { grid-column: 2; justify-self: start; max-width: 100%; margin: 0; }
:host([narrow]) .neighbour-strip { grid-column: 2; margin-block-end: var(--ha-space-2, 8px); }
`;

export const neighbourStyle = sheet(neighbourCss);
