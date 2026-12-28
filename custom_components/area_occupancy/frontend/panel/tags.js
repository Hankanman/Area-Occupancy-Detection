// Tags on the area timeline (#773): the household's own account of a period.
//
// A tag says whether the area was occupied over a stretch of time and,
// optionally, what was happening. Tags are reference data: they never change
// AOD's state. They are drawn as a band under the timeline's time axis; a
// drag across the graph (or the "Tag a period" button) opens the editor, and
// a tag in the band opens it to change or delete that tag.
//
// The editor is its own element, kept outside the page content the panel
// redraws on every refresh, so a refresh never loses what is being typed.
// It sends `tag-save` (detail: the tags/save payload), `tag-delete`
// (detail: { tag_id }) and `tag-close`.

import { sheet } from "./styles.js";

/** Names for the activities activity/tags.py offers (ids from the backend). */
export const ACTIVITY_LABELS = {
  sleeping: "Sleeping",
  napping: "Napping",
  relaxing: "Relaxing",
  reading: "Reading",
  watching_tv: "Watching TV",
  listening_to_music: "Listening to music",
  gaming: "Gaming",
  working: "Working",
  studying: "Studying",
  call: "Phone or video call",
  cooking: "Cooking",
  barbecue: "Barbecue",
  eating: "Eating",
  washing_up: "Washing up",
  showering: "Showering",
  bathing: "Bathing",
  using_the_toilet: "Using the toilet",
  getting_ready: "Getting ready",
  guests: "Guests",
  socialising: "Socialising",
  playing: "Playing",
  childcare: "Childcare",
  pets: "Pets",
  exercising: "Exercising",
  hobby: "Hobby",
  diy: "DIY",
  gardening: "Gardening",
  car: "Working on or with the car",
  cleaning: "Cleaning",
  tidying: "Tidying",
  laundry: "Laundry",
  storage: "Fetching or storing things",
  passing_through: "Passing through",
  arriving_or_leaving: "Arriving or leaving",
  other: "Other",
};

export const activityLabel = (id) =>
  ACTIVITY_LABELS[id] || String(id).replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

const escape = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

/** What a tag says, in words: "Occupied · Sleeping, Watching TV". */
export function tagSummary(tag) {
  const head = tag.occupied ? "Occupied" : "Clear";
  const acts = (tag.activities || []).map(activityLabel);
  return acts.length ? `${head} · ${acts.join(", ")}` : head;
}

/** The shorter a pill, the nearer the front, so none is buried (#1023). */
const depth = (width) => 1001 - Math.round(width * 10);

/** Half a finger, in px. */
const REACH = 22;

/**
 * Which of the pills (their screen boxes) a finger at `x` means, or -1 for
 * none within reach. A narrow one counts from its middle and a wide one from
 * half a finger inside its ends, so a short pill keeps a share beside a long
 * one, and two short ones split what is between them.
 */
export function nearestPill(boxes, x) {
  let best = -1;
  let near = Infinity;
  boxes.forEach(({ left, right }, i) => {
    if (x < left - REACH || x > right + REACH) return;
    const inset = Math.min((right - left) / 2, REACH);
    const d = Math.abs(x - Math.min(right - inset, Math.max(left + inset, x)));
    if (d < near) [best, near] = [i, d];
  });
  return best;
}

/**
 * The band of tags under the time axis, over the window `start`..`end`
 * (epoch ms). Each tag is a button that opens it; a moment is a narrow mark.
 */
export function tagRowHtml(tags, start, end, now = Date.now(), suggestions = []) {
  const span = end - start;
  // AOD's own suggestions (#788): dashed and faded, under any real tag.
  const suggested = (suggestions || [])
    .map((s, i) => {
      const from = Date.parse(s.start);
      const to = Date.parse(s.end);
      if (!(to >= start && from <= end)) return "";
      const left = Math.max(0, ((from - start) / span) * 100);
      const width = Math.max(0, Math.min(100, ((to - start) / span) * 100) - left);
      const unsure = s.confidence !== null && s.confidence !== undefined && s.confidence < 0.5;
      const label = unsure ? "What was this?" : tagSummary(s);
      const confidence = s.confidence !== null && s.confidence !== undefined
        ? ` · AOD ${Math.round(s.confidence * 100)}% sure` : "";
      return `<button type="button" class="tag-pill suggested ${s.occupied ? "occupied" : "clear"}${unsure ? " unsure" : ""}"
        data-suggestion="${i}" title="Suggested: ${escape(tagSummary(s))}${confidence}. Click to accept or correct."
        style="inset-inline-start: ${left.toFixed(3)}%; width: max(6px, ${width.toFixed(3)}%); --z: ${depth(width)}">
        <span>${escape(label)}</span></button>`;
    })
    .join("");
  const pills = (tags || [])
    .map((tag) => {
      const from = Date.parse(tag.start);
      const to = tag.end ? Date.parse(tag.end) : now;
      if (!(to >= start && from <= end)) return "";
      const left = Math.max(0, ((from - start) / span) * 100);
      const right = Math.min(100, ((to - start) / span) * 100);
      const width = Math.max(0, right - left);
      const label = tagSummary(tag);
      const open = tag.end ? "" : " open";
      return `<button type="button" class="tag-pill ${tag.occupied ? "occupied" : "clear"}${open}"
        data-tag-id="${escape(tag.id)}" title="${escape(label)}${tag.note ? ` — ${escape(tag.note)}` : ""}"
        style="inset-inline-start: ${left.toFixed(3)}%; width: max(6px, ${width.toFixed(3)}%); --z: ${depth(width)}">
        <span>${escape(label)}</span></button>`;
    })
    .join("");
  const all = suggested + pills;
  // Touch keeps a sideways swipe for reading, so it tags with the button (#824).
  const touch = globalThis.matchMedia?.("(pointer: coarse)").matches;
  const hint = touch ? "Use Tag a period to mark what really happened" : "Drag across the graph to tag a period";
  return `<div class="tag-row" aria-label="Tags">${all || `<span class="tag-empty">${hint}</span>`}</div>`;
}

// <input type="datetime-local"> works in local time, without a zone.
const pad = (n) => String(n).padStart(2, "0");
export const localValue = (ms) => {
  const d = new Date(ms);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
};
export const fromLocalValue = (value) => {
  const t = new Date(value).getTime();
  return Number.isFinite(t) ? t : null;
};

// --- Snapping and clashes (#788) ---------------------------------------------
//
// The backend keeps times to the microsecond and Date.parse drops the last
// three digits. A start snapped to a tag's end must not fall that fraction
// of a millisecond before it (an overlap), so a snap point keeps both: the
// millisecond at or after it (`ceil`, for a start) and the one at or before
// it (`floor`, for an end). They differ by 1 ms at most, unseen.

/** An ISO time as whole epoch microseconds (the backend's precision). */
export function microseconds(iso) {
  const ms = Date.parse(iso);
  const frac = /\.(\d+)/.exec(String(iso))?.[1] ?? "";
  return ms * 1000 + Number(frac.slice(3, 6).padEnd(3, "0"));
}

/** An ISO time as [floor, ceil] epoch milliseconds. */
export function msBounds(iso) {
  const floor = Date.parse(iso);
  const frac = /\.(\d+)/.exec(String(iso))?.[1] ?? "";
  return [floor, /[1-9]/.test(frac.slice(3)) ? floor + 1 : floor];
}

/**
 * The times worth snapping a tag's ends to: each edge of AOD's suggestions
 * (its detected occupied/clear and activity changes, slivers already merged)
 * and of the area's tags. Sorted, one per millisecond, each with what begins
 * or ends there: [{ t, floor, ceil, what }].
 */
export function snapPoints(tags, suggestions, excludeId = null) {
  const byTime = new Map();
  const add = (iso, what) => {
    if (!iso) return;
    const [floor, ceil] = msBounds(iso);
    if (!Number.isFinite(floor)) return;
    const point = byTime.get(floor) ?? { t: floor, floor, ceil, what: [] };
    point.ceil = Math.max(point.ceil, ceil);
    if (!point.what.includes(what)) point.what.push(what);
    byTime.set(floor, point);
  };
  for (const s of suggestions || []) {
    add(s.start, `AOD: ${tagSummary(s)} starts`);
    add(s.end, `AOD: ${tagSummary(s)} ends`);
  }
  for (const tag of tags || []) {
    if (tag.id === excludeId) continue;
    add(tag.start, `Tag ${tagSummary(tag)} starts`);
    add(tag.end, `Tag ${tagSummary(tag)} ends`);
  }
  // Within a second is one change: a tag saved snapped to another's end
  // starts a millisecond after it. The merged point keeps the earliest
  // floor (for an end) and the latest ceil (for a start).
  const merged = [];
  for (const p of [...byTime.values()].sort((a, b) => a.t - b.t)) {
    const last = merged[merged.length - 1];
    if (last && p.floor - last.floor < 1000) {
      last.ceil = Math.max(last.ceil, p.ceil);
      for (const w of p.what) if (!last.what.includes(w)) last.what.push(w);
    } else {
      merged.push(p);
    }
  }
  return merged;
}

/** The snap point nearest `t` within `tolerance` ms, or null. */
export function nearestPoint(t, points, tolerance) {
  let best = null;
  for (const p of points || []) {
    const d = Math.abs(p.t - t);
    if (d <= tolerance && (best === null || d < Math.abs(best.t - t))) best = p;
  }
  return best;
}

/**
 * The snap points within `within` ms of `t`, nearest first, at most `limit`,
 * and none at `t` itself (it is already there).
 */
/** How far from an end the editor offers snap points. */
export const NEAR_WITHIN = 2 * 3600e3;

export function nearbyPoints(t, points, within = NEAR_WITHIN, limit = 4, field = "start") {
  if (t === null || t === undefined || !Number.isFinite(t)) return [];
  // Hidden only where choosing it would change nothing: a start snaps to a
  // point's ceil, an end to its floor.
  const bound = (p) => (field === "end" ? p.floor : p.ceil);
  return (points || [])
    .filter((p) => bound(p) !== t && Math.abs(p.t - t) <= within)
    .sort((a, b) => Math.abs(a.t - t) - Math.abs(b.t - t))
    .slice(0, limit)
    .sort((a, b) => a.t - b.t);
}

/**
 * The area's tags a draft ({ tag_id?, start, end (ms or null) }) would clash
 * with on saving, by the backend's own rules (activity/tags.py async_save):
 * touching ends don't overlap; a moment overlaps a period it falls strictly
 * inside; an open tag that started earlier is ended by the draft, not
 * clashed with; an open draft may have no tag after it; and no draft may
 * run past the start of an open tag after it.
 *
 * Compared in whole microseconds, the backend's precision. A draft's time
 * is its millisecond unless it carries an exact one (`startIso`/`endIso`,
 * an untouched suggestion's own time, which is what gets saved).
 */
export function clashingTags(tags, draft, now = Date.now()) {
  if (draft.start === null || draft.start === undefined || !Number.isFinite(draft.start)) return [];
  if (draft.end !== null && !Number.isFinite(draft.end)) return [];
  const nowUs = now * 1000;
  const start = draft.startIso ? microseconds(draft.startIso) : draft.start * 1000;
  const draftEnd = draft.end === null ? nowUs : draft.endIso ? microseconds(draft.endIso) : draft.end * 1000;
  return (tags || []).filter((tag) => {
    if (tag.id === draft.tag_id) return false;
    const from = microseconds(tag.start);
    let to = tag.end ? microseconds(tag.end) : nowUs;
    if (!tag.end && from < start) to = start; // the draft ends it
    if (draft.end === null && from >= start) return true;
    if (!tag.end && from >= start && (draft.end === null || draftEnd > from)) return true;
    const aMoment = from === to;
    const bMoment = start === draftEnd;
    if (aMoment && bMoment) return from === start;
    if (aMoment) return start < from && from < draftEnd;
    if (bMoment) return from < start && start < to;
    return from < draftEnd && start < to;
  });
}

/**
 * What can be done with the tags a draft clashes with (#788), as the backend
 * allows it: null when nothing can (an open tag is in the way, or the draft
 * is open), else { combine, why } where combine is false, with the reason,
 * for a moment or tags that disagree on occupied or clear.
 */
export function overlapOptions(clashes, draft) {
  if (!clashes.length || draft.end === null || clashes.some((t) => !t.end)) return null;
  if (draft.start === draft.end) return { combine: false, why: "A moment can't be combined with a period: replace it instead" };
  if (clashes.some((t) => t.occupied !== draft.occupied)) {
    return { combine: false, why: "Occupied and clear can't both be true: replace it instead" };
  }
  return { combine: true, why: "" };
}

const clock = (ms, seconds) => {
  const d = new Date(ms);
  return `${pad(d.getHours())}:${pad(d.getMinutes())}${seconds ? `:${pad(d.getSeconds())}` : ""}`;
};
const dayOf = (ms) => new Date(ms).toDateString();
/** "18:42", with the day when it isn't `relativeTo`'s day: "Sat 18:42". */
export function shortTime(ms, relativeTo = ms, seconds = false) {
  if (dayOf(ms) === dayOf(relativeTo)) return clock(ms, seconds);
  return `${new Date(ms).toLocaleDateString(undefined, { weekday: "short" })} ${clock(ms, seconds)}`;
}

/** "18:42–19:10"; a period of under two minutes shows its seconds (#841). */
export function shortSpan(start, end) {
  const seconds = end - start < 2 * 60e3;
  return `${shortTime(start, start, seconds)}–${shortTime(end, start, seconds)}`;
}

/**
 * The other tags around a draft, as a small band: the draft's own period
 * outlined, the area's other tags beside it (clashing ones marked), so a
 * period can be placed without guessing where its neighbours are.
 */
export function contextBandHtml(tags, draft, now = Date.now()) {
  const start = draft.start;
  const end = draft.end === null ? now : draft.end;
  if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return "";
  const margin = Math.max(15 * 60e3, (end - start) * 0.5);
  const from = start - margin;
  const to = Math.min(now, end + margin);
  const span = Math.max(to - from, 1);
  const x = (t) => Math.min(100, Math.max(0, ((t - from) / span) * 100));
  const clashes = new Set(clashingTags(tags, draft, now).map((t) => t.id));
  const others = (tags || [])
    .filter((tag) => tag.id !== draft.tag_id)
    .map((tag) => {
      const a = Date.parse(tag.start);
      const b = tag.end ? Date.parse(tag.end) : now;
      if (b < from || a > to) return "";
      const left = x(a);
      const width = Math.max(0, x(b) - left);
      return `<span class="ctx-tag ${tag.occupied ? "occupied" : "clear"}${clashes.has(tag.id) ? " clash" : ""}"
        title="${escape(tagSummary(tag))}, ${tag.end ? escape(shortSpan(a, b)) : `${escape(shortTime(a))}–now`}"
        style="inset-inline-start: ${left.toFixed(2)}%; width: max(3px, ${width.toFixed(2)}%)"></span>`;
    })
    .join("");
  const left = x(start);
  const width = Math.max(0, x(end) - left);
  return `<div class="ctx-band" aria-hidden="true">${others}
      <span class="ctx-draft" style="inset-inline-start: ${left.toFixed(2)}%; width: max(3px, ${width.toFixed(2)}%)"></span>
    </div>
    <div class="ctx-axis" aria-hidden="true"><span>${escape(shortTime(from))}</span><span>${escape(shortTime(to, from))}</span></div>`;
}

const editorCss = `
:host { position: fixed; inset: 0; z-index: 10; display: grid; place-items: center; }
.backdrop { position: absolute; inset: 0; background: rgb(0 0 0 / .32); }
.sheet {
  position: relative; box-sizing: border-box;
  width: min(560px, calc(100vw - 32px)); max-height: calc(100vh - 32px); overflow: auto;
  padding: var(--ha-space-6, 24px);
  background: var(--card-background-color, #fff);
  color: var(--primary-text-color, #141414);
  border-radius: var(--ha-border-radius-lg, 12px);
  box-shadow: 0 8px 32px rgb(0 0 0 / .3);
  font-family: var(--ha-font-family-body, Roboto, sans-serif);
  font-size: var(--ha-font-size-m, 14px);
}
h2 { margin: 0 0 var(--ha-space-1, 4px); font-size: var(--ha-font-size-xl, 20px); font-weight: var(--ha-font-weight-normal, 400); }
.secondary { margin: 0 0 var(--ha-space-4, 16px); color: var(--secondary-text-color, #5e5e5e); }
fieldset { border: none; margin: 0 0 var(--ha-space-4, 16px); padding: 0; }
legend, label.field { display: block; margin-block-end: var(--ha-space-1, 4px); font-weight: var(--ha-font-weight-medium, 500); }
.times { display: grid; grid-template-columns: 1fr 1fr; gap: var(--ha-space-3, 12px); }
@media (max-width: 480px) { .times { grid-template-columns: 1fr; } }
input[type="datetime-local"], textarea {
  box-sizing: border-box; width: 100%; font: inherit;
  padding: var(--ha-space-2, 8px);
  color: var(--primary-text-color, #141414);
  background: var(--secondary-background-color, #f5f5f5);
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-sm, 4px);
  color-scheme: light dark;
}
textarea { min-height: 64px; resize: vertical; }
.open-row { display: flex; align-items: center; gap: var(--ha-space-2, 8px); margin-block: var(--ha-space-2, 8px) var(--ha-space-4, 16px); color: var(--secondary-text-color, #5e5e5e); }
.choice { display: inline-flex; border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-pill, 9999px); overflow: hidden; }
.choice button, .chip {
  font: inherit; cursor: pointer; background: none; color: var(--primary-text-color, #141414);
}
.choice button { border: none; padding: var(--ha-space-2, 8px) var(--ha-space-4, 16px); }
.choice button + button { border-inline-start: 1px solid var(--divider-color, #0000001f); }
.choice button[aria-pressed="true"] {
  color: var(--primary-color, #009ac7); font-weight: var(--ha-font-weight-medium, 500);
  background: color-mix(in srgb, var(--primary-color, #009ac7) 12%, transparent);
}
.chips { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); }
.chip {
  border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-pill, 9999px);
  padding: var(--ha-space-1, 4px) var(--ha-space-3, 12px); font-size: var(--ha-font-size-s, 12px);
}
.chip[aria-pressed="true"] {
  color: var(--primary-color, #009ac7); border-color: var(--primary-color, #009ac7);
  background: color-mix(in srgb, var(--primary-color, #009ac7) 12%, transparent);
}
.more { margin-block-start: var(--ha-space-2, 8px); background: none; border: none; padding: 0; font: inherit; color: var(--primary-color, #009ac7); cursor: pointer; }
button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 1px; }
.error { color: var(--error-color, #db4437); margin: 0 0 var(--ha-space-3, 12px); }
.snaps { display: flex; flex-wrap: wrap; align-items: center; gap: var(--ha-space-1, 4px); margin-block-start: var(--ha-space-1, 4px); min-height: 0; }
.snaps:empty { display: none; }
.snap-label { font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color, #5e5e5e); }
.snap {
  font: inherit; font-size: var(--ha-font-size-s, 12px); cursor: pointer;
  padding: 2px var(--ha-space-2, 8px); color: var(--primary-color, #009ac7); background: none;
  border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-pill, 9999px);
}
@media (hover: hover) { .snap:hover { border-color: var(--primary-color, #009ac7); } }
.context { margin-block-end: var(--ha-space-4, 16px); }
.context:empty { display: none; }
.context .field { font-weight: var(--ha-font-weight-medium, 500); display: block; margin-block-end: var(--ha-space-1, 4px); }
.ctx-band {
  position: relative; height: 18px; border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(in srgb, var(--divider-color, #0000001f) 35%, transparent);
}
.ctx-tag, .ctx-draft { position: absolute; inset-block: 2px; box-sizing: border-box; border-radius: 3px; }
.ctx-tag { --tag-c: var(--state-binary_sensor-occupancy-on-color, var(--state-binary_sensor-active-color, var(--state-active-color, #43a047))); border: 1px solid var(--tag-c); background: color-mix(in srgb, var(--tag-c) 30%, var(--card-background-color, #fff)); }
.ctx-tag.clear { --tag-c: var(--secondary-text-color, #5e5e5e); }
.ctx-tag.clash { --tag-c: var(--error-color, #db4437); }
.ctx-draft { inset-block: 0; border: 2px solid var(--primary-color, #009ac7); background: color-mix(in srgb, var(--primary-color, #009ac7) 14%, transparent); }
.ctx-axis { display: flex; justify-content: space-between; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color, #5e5e5e); margin-block-start: 2px; }
.clash { color: var(--error-color, #db4437); margin: var(--ha-space-2, 8px) 0 0; }
.overlap-choice { margin-block-start: var(--ha-space-2, 8px); }
.choice button:disabled { opacity: .45; cursor: not-allowed; }
.actions { display: flex; align-items: center; gap: var(--ha-space-2, 8px); margin-block-start: var(--ha-space-4, 16px); }
.actions .spacer { flex: 1; }
`;
const editorStyle = sheet(editorCss);

/** Which tags a draft clashes with, as one comparable value. */
const clashKey = (clashes) => clashes.map((t) => t.id).sort().join(" ");

/** The windows a context's detected changes cover: its whole period, if it has one. */
const nearOf = (context) =>
  context.from !== null && context.from !== undefined && context.to !== null && context.to !== undefined
    ? [[context.from, context.to]]
    : [];

/** The tag editor: a sheet over the page, for one new or existing tag. */
class TagEditor extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.adoptedStyleSheets = [editorStyle];
    this._draft = null;
    this._activities = [];
    this._context = { tags: [], points: [], from: null, to: null, near: [], load: null, loading: false };
    this._showAll = false;
    this._busy = false;
    this._error = "";
    this.shadowRoot.addEventListener("click", (e) => this._onClick(e));
    this.shadowRoot.addEventListener("input", (e) => this._onInput(e));
    this.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this._close();
    });
  }

  /**
   * Open for `draft` ({ tag_id?, start, end (ms or null), occupied,
   * activities, note }) in `areaName`, offering `activities`
   * ([{ id, suggested }]). `context` ({ tags, points, from, to, load }) is
   * the area's other tags over `from`..`to` (ms) and the times worth
   * snapping to (:func:`snapPoints`), shown beside the period being placed;
   * `load(from, to)` fetches `{ tags, points }` (the area's tags and its
   * snap points, detected changes included) when the draft moves outside.
   */
  open(draft, areaName, activities, context = {}) {
    this._draft = { activities: [], note: "", ...draft };
    this._areaName = areaName;
    this._activities = activities || [];
    this._context = {
      tags: context.tags || [],
      points: context.points || [],
      from: context.from ?? null,
      to: context.to ?? null,
      // The timeline's suggestions cover the same period as its tags.
      near: context.near ?? nearOf(context),
      load: context.load ?? null,
      loading: false,
    };
    this._showAll = this._draft.activities.some(
      (id) => !this._activities.find((a) => a.id === id && a.suggested)
    );
    this._busy = false;
    this._error = "";
    this._render();
    this.shadowRoot.querySelector("[data-focus]")?.focus();
    // Opened on a period outside the timeline's window (a "Was this right?"
    // moment, say): fetch its neighbours.
    this._widenContext();
  }

  /** Show a failed save or delete, and let it be tried again. */
  fail(message) {
    this._busy = false;
    this._error = message;
    this._render();
  }

  _close() {
    this.dispatchEvent(new CustomEvent("tag-close", { bubbles: true, composed: true }));
  }

  /** Whether a suggestion's draft differs from what AOD said (#788). */
  _corrected() {
    const d = this._draft;
    const s = d.suggestion;
    if (!s) return false;
    // Exact: an untouched time is the parsed original; any edit changes it.
    const same = (a, b) => a.length === b.length && a.every((x) => b.includes(x));
    return (
      d.start !== Date.parse(s.start) ||
      d.end === null || d.end !== Date.parse(s.end) ||
      d.occupied !== s.occupied ||
      !same(d.activities, s.activities || [])
    );
  }

  _render() {
    const d = this._draft;
    const editing = Boolean(d.tag_id);
    const suggestion = d.suggestion;
    const sure = suggestion && suggestion.confidence !== null && suggestion.confidence !== undefined
      ? ` AOD was ${Math.round(suggestion.confidence * 100)}% sure of the activity.` : "";
    const title = editing ? "Edit tag" : suggestion ? "Suggested tag" : "Tag a period";
    const intro = suggestion
      ? `Detected in ${escape(this._areaName)}.${escape(sure)}`
      : `${escape(this._areaName)}. Tags never change its occupancy.`;
    const saveLabel = suggestion ? (this._corrected() ? "Save correction" : "Accept") : "Save";
    const offered = this._activities.filter((a) => this._showAll || a.suggested || d.activities.includes(a.id));
    const hiddenCount = this._activities.length - offered.length;
    const chips = offered
      .map(
        (a) => `<button type="button" class="chip" data-activity="${escape(a.id)}"
          aria-pressed="${d.activities.includes(a.id)}">${escape(activityLabel(a.id))}</button>`
      )
      .join("");
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="tag-title">
        <h2 id="tag-title">${title}</h2>
        <p class="secondary">${intro}</p>
        <fieldset>
          <legend>Was anyone there?</legend>
          <div class="choice" role="group">
            <button type="button" data-occupied="true" aria-pressed="${d.occupied}" data-focus>Occupied</button>
            <button type="button" data-occupied="false" aria-pressed="${!d.occupied}">Clear</button>
          </div>
        </fieldset>
        <fieldset class="times">
          <div>
            <label class="field" for="start">From</label>
            <input id="start" type="datetime-local" step="1" data-field="start" value="${d.start ? localValue(d.start) : ""}" max="${localValue(Date.now())}">
            <div class="snaps" data-snaps="start">${this._snapsHtml("start")}</div>
          </div>
          <div>
            <label class="field" for="end">Until</label>
            <input id="end" type="datetime-local" step="1" data-field="end" value="${d.end ? localValue(d.end) : ""}"
              max="${localValue(Date.now())}"${d.end === null ? " disabled" : ""}>
            <div class="snaps" data-snaps="end">${this._snapsHtml("end")}</div>
          </div>
        </fieldset>
        <label class="open-row"><input type="checkbox" data-field="open"${d.end === null ? " checked" : ""}> Still going: ends at the next tag, or when ended</label>
        <div class="context" data-context>${this._contextHtml()}</div>
        <fieldset>
          <legend>What was happening? <span class="secondary">(optional)</span></legend>
          <div class="chips">${chips}</div>
          ${hiddenCount > 0 ? `<button type="button" class="more" data-more>Show ${hiddenCount} more</button>` : ""}
        </fieldset>
        <label class="field" for="note">Note <span class="secondary">(optional)</span></label>
        <textarea id="note" data-field="note" maxlength="500">${escape(d.note)}</textarea>
        <div class="actions">
          ${editing ? `<ha-button appearance="plain" variant="danger" data-delete${this._busy ? " disabled" : ""}>Delete</ha-button>` : ""}
          <span class="spacer"></span>
          <ha-button appearance="plain" data-close>Cancel</ha-button>
          <ha-button data-save${this._busy ? " disabled" : ""}>${saveLabel}</ha-button>
        </div>
        ${this._error ? `<p class="error" role="alert">${escape(this._error)}</p>` : ""}
      </div>`;
    if (this._refocus) {
      this.shadowRoot.querySelector(this._refocus)?.focus();
      this._refocus = null;
    }
  }

  /** Buttons that move one end to a nearby detected change or tag edge. */
  _snapsHtml(field) {
    const d = this._draft;
    const value = d[field];
    if (field === "end" && value === null) return "";
    const near = nearbyPoints(value, this._context.points, undefined, undefined, field);
    if (!near.length) return "";
    const buttons = near
      .map((p) => {
        const label = shortTime(p.t, value ?? p.t);
        return `<button type="button" class="snap" data-snap-field="${field}" data-snap-at="${p.t}"
          title="${escape(p.what.join("; "))}" aria-label="${field === "start" ? "Start" : "End"} at ${escape(label)}: ${escape(p.what.join("; "))}">${escape(label)}</button>`;
      })
      .join("");
    return `<span class="snap-label">Changes near:</span>${buttons}`;
  }

  /** The band of the area's other tags around the period, and any clash. */
  _contextHtml() {
    // `draft` is the real one (the overlap choice is kept on it); `d` is how
    // it will be saved, for the clash check.
    const draft = this._draft;
    const d = this._clashDraft();
    const others = this._context.tags.filter((t) => t.id !== d.tag_id);
    const band = others.length ? contextBandHtml(others, d) : "";
    const clashes = clashingTags(others, d);
    // A choice holds for the tags it was made for: clashing with others asks again.
    if (draft.overlapFor !== clashKey(clashes)) draft.overlap = null;
    const named = clashes
      .map((t) => {
        const a = Date.parse(t.start);
        const span = t.end ? shortSpan(a, Date.parse(t.end)) :`${shortTime(a)} onwards`;
        return `<b>${escape(tagSummary(t))}</b> (${escape(span)})`;
      })
      .join(", ");
    let warning = "";
    if (clashes.length) {
      const options = overlapOptions(clashes, d);
      if (!options || (!options.combine && draft.overlap === "combine")) draft.overlap = null;
      warning = options
        ? `<p class="clash" role="status">Overlaps ${named}. Tags in one area can't overlap: move the times, or choose what happens to that time.</p>
          <div class="choice overlap-choice" role="group" aria-label="What happens to the time they share">
            <button type="button" data-overlap="replace" aria-pressed="${draft.overlap === "replace"}"
              title="This tag takes that time; the other is trimmed, split or removed where they overlap">Replace that time</button>
            <button type="button" data-overlap="combine" aria-pressed="${draft.overlap === "combine"}"${options.combine ? "" : " disabled"}
              title="${escape(options.combine ? "The time they share keeps both tags' activities" : options.why)}">Combine with it</button>
          </div>`
        : `<p class="clash" role="status">Overlaps ${named}. A tag that is still going can't be replaced or combined: end it first, or move the times.</p>`;
    }
    if (!band && !warning) return "";
    return `${band ? `<span class="field">Other tags around this period</span>${band}` : ""}${warning}`;
  }

  /**
   * The draft as it will be saved, for the clash check: an untouched
   * suggestion end keeps its own microsecond time (see `_save`).
   */
  _clashDraft() {
    const d = this._draft;
    // A suggestion, or the stored tag being edited: either kept its exact time.
    const s = d.suggestion || d.orig;
    if (!s) return d;
    return {
      ...d,
      startIso: d.start === Date.parse(s.start) ? s.start : undefined,
      endIso: d.end !== null && d.end === Date.parse(s.end) ? s.end : undefined,
    };
  }

  /** The id of the tag being edited, or null for a new one. */
  editingId() {
    return this._draft?.tag_id ?? null;
  }

  /** Swap in a newer context (the area's tags arrived or changed) and redraw. */
  setContext(context) {
    // A new object (an older load sees it isn't its own), not loading. The
    // timeline's own context brings its window's suggestions with it.
    const near = context.near ?? ("from" in context ? nearOf(context) : this._context.near);
    this._context = { ...this._context, ...context, near, loading: false };
    if (this._draft) this._refreshTimes();
  }

  /**
   * The timeline's fresh tags for its window (`from`..`to`). Inside a wider
   * context the editor already fetched, they replace only that window's
   * share (tags touching it, snap points within it), so the wider period
   * isn't lost and fetched again on every refresh; otherwise they become
   * the context.
   */
  refreshContext(context) {
    const ctx = this._context;
    const { from, to } = context;
    const wider =
      ctx.from !== null && ctx.to !== null && from !== null && to !== null &&
      ctx.from <= from && to <= ctx.to;
    if (!wider) return this.setContext(context);
    const touches = (tag) => Date.parse(tag.start) <= to && (tag.end ? Date.parse(tag.end) : Date.now()) >= from;
    const tags = [...ctx.tags.filter((t) => !touches(t)), ...context.tags];
    const points = [...ctx.points.filter((p) => p.t < from || p.t > to), ...context.points].sort((a, b) => a.t - b.t);
    // Keeps the wider period and its detected-change windows.
    this.setContext({ tags, points, from: ctx.from, to: ctx.to, near: ctx.near });
  }

  /**
   * Fetch the area's tags around a draft moved outside the window the
   * context covers, so the band and the clash check see its neighbours.
   */
  async _widenContext() {
    const ctx = this._context;
    const d = this._draft;
    if (!ctx.load || ctx.loading || !Number.isFinite(d.start)) return;
    const end = d.end === null ? Date.now() : d.end;
    // A reversed draft (being typed) has no period to fetch: Save refuses it.
    if (!Number.isFinite(end) || end < d.start) return;
    // Tags must cover the whole draft; detected changes the stretch around
    // each end that snap buttons are offered from (`near`: the windows they
    // were fetched for), which a draft can leave while inside the tags' period.
    const tagsCovered = ctx.from !== null && ctx.to !== null && d.start >= ctx.from && end <= ctx.to;
    const nearCovered = (t) => ctx.near.some(([a, b]) => a <= t - NEAR_WITHIN && t + NEAR_WITHIN <= b);
    if (tagsCovered && nearCovered(d.start) && nearCovered(end)) return;
    const pad = 12 * 3600e3;
    const from = Math.min(ctx.from ?? d.start, d.start) - pad;
    const to = Math.max(ctx.to ?? end, end) + pad;
    const near = end - d.start <= 2 * pad
      ? [[d.start - pad, end + pad]]
      : [[d.start - pad, d.start + pad], [end - pad, end + pad]];
    ctx.loading = true;
    try {
      const fetched = await ctx.load(from, to, near);
      if (this._context !== ctx) return; // reopened meanwhile
      // The fetch covers the old period too, so it is the whole current
      // picture: a tag deleted meanwhile drops out, and the snap points
      // are its tag edges and the detected changes near the draft's ends.
      this.setContext({ tags: fetched.tags, points: fetched.points, from, to, near });
    } catch {
      /* the backend still refuses an overlap on save */
    } finally {
      ctx.loading = false;
    }
  }

  /** Redraw what follows the times, leaving the inputs (and typing) alone. */
  _refreshTimes() {
    this._widenContext();
    // A redraw mustn't drop keyboard focus out of the dialog: a focused snap
    // button (or overlap choice) is found again by what it does.
    const focused = this.shadowRoot.activeElement;
    const refocus = focused?.matches?.("[data-snap-at], [data-overlap]")
      ? focused.dataset.snapAt
        ? `[data-snap-field="${focused.dataset.snapField}"][data-snap-at="${focused.dataset.snapAt}"]`
        : `[data-overlap="${focused.dataset.overlap}"]`
      : null;
    // Only what changed is rewritten, so the clash status isn't re-announced.
    const replace = (el, html) => {
      if (el && el.dataset.html !== html) {
        el.innerHTML = html;
        el.dataset.html = html;
      }
    };
    for (const field of ["start", "end"]) {
      replace(this.shadowRoot.querySelector(`[data-snaps="${field}"]`), this._snapsHtml(field));
    }
    replace(this.shadowRoot.querySelector("[data-context]"), this._contextHtml());
    if (refocus && this.shadowRoot.activeElement !== focused) {
      const again = this.shadowRoot.querySelector(refocus);
      (again || this.shadowRoot.querySelector(focused.dataset.snapField ? `#${focused.dataset.snapField}` : "[data-save]"))?.focus();
    }
    if (this._draft.suggestion) {
      const save = this.shadowRoot.querySelector("[data-save]");
      if (save) save.textContent = this._corrected() ? "Save correction" : "Accept";
    }
  }

  _onInput(event) {
    const field = event.target.dataset?.field;
    if (!field) return;
    const d = this._draft;
    if (field === "start") d.start = fromLocalValue(event.target.value);
    // Cleared or half-typed is no time (NaN), not "still going" (null, the
    // checkbox's): Save then asks for one.
    else if (field === "end") d.end = fromLocalValue(event.target.value) ?? Number.NaN;
    else if (field === "note") d.note = event.target.value;
    if (field === "start" || field === "end") this._refreshTimes();
    else if (field === "open") {
      d.end = event.target.checked ? null : Date.now();
      this._refocus = '[data-field="open"]';
      this._render();
    }
  }

  _onClick(event) {
    const t = event.target;
    // A re-render replaces the buttons: keep focus on the one pressed.
    const pressed = t.closest("[data-occupied], [data-activity], [data-overlap], [data-more]");
    if (pressed) {
      const attr = ["data-occupied", "data-activity", "data-overlap"].find((a) => pressed.hasAttribute(a));
      this._refocus = attr ? `[${attr}="${pressed.getAttribute(attr)}"]` : ".chip";
    }
    if (t.closest("[data-close]")) return this._close();
    const snap = t.closest("[data-snap-field]");
    if (snap) {
      const field = snap.dataset.snapField;
      const point = this._context.points.find((p) => p.t === Number(snap.dataset.snapAt));
      if (!point) return;
      // A start at or after the change, an end at or before it (msBounds).
      this._draft[field] = field === "start" ? point.ceil : point.floor;
      const input = this.shadowRoot.querySelector(`#${field}`);
      if (input) {
        input.value = localValue(this._draft[field]);
        input.focus();
      }
      return this._refreshTimes();
    }
    const overlap = t.closest("[data-overlap]");
    if (overlap) {
      if (overlap.disabled) return;
      this._draft.overlap = overlap.dataset.overlap;
      this._draft.overlapFor = clashKey(clashingTags(this._context.tags, this._clashDraft()));
      return this._render();
    }
    const occupied = t.closest("[data-occupied]");
    if (occupied) {
      this._draft.occupied = occupied.dataset.occupied === "true";
      return this._render();
    }
    const chip = t.closest("[data-activity]");
    if (chip) {
      const id = chip.dataset.activity;
      const acts = this._draft.activities;
      this._draft.activities = acts.includes(id) ? acts.filter((a) => a !== id) : [...acts, id];
      return this._render();
    }
    if (t.closest("[data-more]")) {
      this._showAll = true;
      return this._render();
    }
    if (t.closest("[data-delete]") && !this._busy) {
      this._busy = true;
      this._render();
      this.dispatchEvent(
        new CustomEvent("tag-delete", { bubbles: true, composed: true, detail: { tag_id: this._draft.tag_id } })
      );
      return;
    }
    if (t.closest("[data-save]") && !this._busy) this._save();
  }

  _save() {
    const d = this._draft;
    if (d.start === null || d.start === undefined) return this.fail("Choose when the period started.");
    if (d.end !== null && (d.end === undefined || Number.isNaN(d.end))) return this.fail("Choose when it ended, or tick Still going.");
    if (d.end !== null && d.end < d.start) return this.fail("The end is before the start.");
    const clashes = clashingTags(this._context.tags, this._clashDraft());
    if (clashes.length && overlapOptions(clashes, d) && !d.overlap) {
      return this.fail("It overlaps another tag: choose Replace that time or Combine with it, or move the times.");
    }
    this._busy = true;
    this._error = "";
    this._render();
    const payload = {
      start: new Date(d.start).toISOString(),
      end: d.end === null ? null : new Date(d.end).toISOString(),
      occupied: d.occupied,
      activities: d.activities,
      note: d.note.trim(),
    };
    if (d.tag_id) payload.tag_id = d.tag_id;
    if (clashes.length && d.overlap) payload.overlap = d.overlap;
    if (d.suggestion) payload.source = this._corrected() ? "corrected" : "accepted";
    // An untouched end (of a suggestion, or of the tag being edited) keeps
    // the server's own precision (µs), so it can't overlap the tag next to
    // it by a rounding error.
    const s = d.suggestion || d.orig;
    if (s) {
      if (d.start === Date.parse(s.start)) payload.start = s.start;
      if (d.end !== null && s.end && d.end === Date.parse(s.end)) payload.end = s.end;
    }
    this.dispatchEvent(new CustomEvent("tag-save", { bubbles: true, composed: true, detail: payload }));
  }
}
if (!customElements.get("aod-tag-editor")) customElements.define("aod-tag-editor", TagEditor);

/** The tag band and the drag selection, inside the timeline card. */
export const tagsCss = `
.tag-row {
  position: relative; isolation: isolate; height: 24px; margin-block-start: var(--ha-space-1, 4px);
  border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(in srgb, var(--divider-color, #0000001f) 35%, transparent);
}
.tag-empty {
  position: absolute; inset-inline-start: var(--ha-space-2, 8px); inset-block-start: 50%;
  transform: translateY(-50%); font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}
.tag-pill {
  position: absolute; z-index: var(--z); inset-block: 2px; box-sizing: border-box; overflow: hidden;
  display: flex; align-items: center; padding: 0 var(--ha-space-1, 4px);
  font: inherit; font-size: 11px; text-align: start; white-space: nowrap; cursor: pointer;
  color: var(--primary-text-color, #141414);
  border: 1px solid var(--tag-c); border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(in srgb, var(--tag-c) 30%, var(--card-background-color, #fff));
}
.tag-pill span { overflow: hidden; text-overflow: ellipsis; }
.tag-pill.occupied { --tag-c: var(--success-color, #43a047); }
.tag-pill.clear { --tag-c: var(--secondary-text-color, #5e5e5e); background: repeating-linear-gradient(45deg,
  color-mix(in srgb, var(--tag-c) 16%, var(--card-background-color, #fff)) 0 4px, var(--card-background-color, #fff) 4px 8px); }
.tag-pill.open { border-inline-end-style: dashed; }
.tag-pill.suggested { border-style: dashed; opacity: .6; background: var(--card-background-color, #fff); }
.tag-pill.suggested.unsure { --tag-c: var(--warning-color, #ffa600); opacity: .8; }
.tag-pill.suggested:focus-visible, .tag-pill.suggested.linked { opacity: 1; }
.tag-pill.suggested.linked { border-style: solid; outline: 2px solid var(--primary-color, #009ac7); }
.tag-pill:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 0; }
/* Only these come to the front: hovering a long pill must not bury a short one */
.tag-pill.suggested.linked, .tag-pill:focus-visible { z-index: 1002; }
@media (hover: hover) {
  .tag-pill.suggested:hover { opacity: 1; }
  .tag-pill:hover { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 0; }
}
.tag-selection {
  position: absolute; inset-block: 0; pointer-events: none; display: none;
  background: color-mix(in srgb, var(--primary-color, #009ac7) 18%, transparent);
  border-inline: 1px solid var(--primary-color, #009ac7);
}
.timeline.selecting .tag-selection { display: block; }
.timeline.selecting .tooltip { display: none !important; }
.tag-button { margin-inline-start: auto; }
.prompts { margin-block-start: var(--ha-space-2, 8px); }
.prompts-toggle {
  display: inline-flex; align-items: center; gap: var(--ha-space-1, 4px); padding: 0;
  font: inherit; color: var(--primary-text-color, #141414); background: none; border: 0; cursor: pointer;
}
.prompts-toggle:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 2px; }
.prompt-list { list-style: none; margin: 0; padding: 0; max-height: 220px; overflow-y: auto; }
.prompt {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: var(--ha-space-2, 8px); padding-block: var(--ha-space-1, 4px);
  border-block-start: 1px solid var(--divider-color, #0000001f);
}
.prompt:first-child { border-block-start: 0; }
.prompt-what .secondary { margin-inline-start: var(--ha-space-1, 4px); }
.prompt-actions { display: flex; gap: var(--ha-space-1, 4px); }
`;
export const tagsStyle = sheet(tagsCss);
