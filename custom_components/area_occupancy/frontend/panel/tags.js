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

/** Names for the activities data/tags.py offers (ids from the backend). */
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
        style="inset-inline-start: ${left.toFixed(3)}%; width: max(6px, ${width.toFixed(3)}%)">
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
        style="inset-inline-start: ${left.toFixed(3)}%; width: max(6px, ${width.toFixed(3)}%)">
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
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
};
export const fromLocalValue = (value) => {
  const t = new Date(value).getTime();
  return Number.isFinite(t) ? t : null;
};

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
.actions { display: flex; align-items: center; gap: var(--ha-space-2, 8px); margin-block-start: var(--ha-space-4, 16px); }
.actions .spacer { flex: 1; }
`;
const editorStyle = sheet(editorCss);

/** The tag editor: a sheet over the page, for one new or existing tag. */
class TagEditor extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.adoptedStyleSheets = [editorStyle];
    this._draft = null;
    this._activities = [];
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
   * ([{ id, suggested }]).
   */
  open(draft, areaName, activities) {
    this._draft = { activities: [], note: "", ...draft };
    this._areaName = areaName;
    this._activities = activities || [];
    this._showAll = this._draft.activities.some(
      (id) => !this._activities.find((a) => a.id === id && a.suggested)
    );
    this._busy = false;
    this._error = "";
    this._render();
    this.shadowRoot.querySelector("[data-focus]")?.focus();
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
      ? `What AOD detected in ${escape(this._areaName)}.${escape(sure)} Accept it if it's right, or change it first.`
      : `What really happened in ${escape(this._areaName)}. Tags are kept to check AOD against; they never change its occupancy.`;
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
            <input id="start" type="datetime-local" data-field="start" value="${d.start ? localValue(d.start) : ""}" max="${localValue(Date.now())}">
          </div>
          <div>
            <label class="field" for="end">Until</label>
            <input id="end" type="datetime-local" data-field="end" value="${d.end ? localValue(d.end) : ""}"
              max="${localValue(Date.now())}"${d.end === null ? " disabled" : ""}>
          </div>
        </fieldset>
        <label class="open-row"><input type="checkbox" data-field="open"${d.end === null ? " checked" : ""}> Still going: ends at the next tag, or when ended</label>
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

  _onInput(event) {
    const field = event.target.dataset?.field;
    if (!field) return;
    const d = this._draft;
    if (field === "start") d.start = fromLocalValue(event.target.value);
    else if (field === "end") d.end = fromLocalValue(event.target.value);
    else if (field === "note") d.note = event.target.value;
    if (d.suggestion && (field === "start" || field === "end")) {
      const save = this.shadowRoot.querySelector("[data-save]");
      if (save) save.textContent = this._corrected() ? "Save correction" : "Accept";
    }
    else if (field === "open") {
      d.end = event.target.checked ? null : Date.now();
      this._render();
    }
  }

  _onClick(event) {
    const t = event.target;
    // A re-render replaces the buttons: keep focus on the one pressed.
    const pressed = t.closest("[data-occupied], [data-activity], [data-more]");
    if (pressed) {
      const attr = ["data-occupied", "data-activity"].find((a) => pressed.hasAttribute(a));
      this._refocus = attr ? `[${attr}="${pressed.getAttribute(attr)}"]` : ".chip";
    }
    if (t.closest("[data-close]")) return this._close();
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
    if (d.suggestion) {
      const s = d.suggestion;
      payload.source = this._corrected() ? "corrected" : "accepted";
      // An untouched end keeps the server's own precision (µs), so it can't
      // overlap the real tag it was cut against by a rounding error.
      if (d.start === Date.parse(s.start)) payload.start = s.start;
      if (d.end !== null && d.end === Date.parse(s.end)) payload.end = s.end;
    }
    this.dispatchEvent(new CustomEvent("tag-save", { bubbles: true, composed: true, detail: payload }));
  }
}
if (!customElements.get("aod-tag-editor")) customElements.define("aod-tag-editor", TagEditor);

/** The tag band and the drag selection, inside the timeline card. */
export const tagsCss = `
.tag-row {
  position: relative; height: 24px; margin-block-start: var(--ha-space-1, 4px);
  border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(in srgb, var(--divider-color, #0000001f) 35%, transparent);
}
.tag-empty {
  position: absolute; inset-inline-start: var(--ha-space-2, 8px); inset-block-start: 50%;
  transform: translateY(-50%); font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}
.tag-pill {
  position: absolute; inset-block: 2px; box-sizing: border-box; overflow: hidden;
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
.tag-pill.suggested:hover, .tag-pill.suggested:focus-visible, .tag-pill.suggested.linked { opacity: 1; }
.tag-pill.suggested.linked { border-style: solid; outline: 2px solid var(--primary-color, #009ac7); z-index: 1; }
.tag-pill:hover, .tag-pill:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 0; z-index: 1; }
.tag-selection {
  position: absolute; inset-block: 0; pointer-events: none; display: none;
  background: color-mix(in srgb, var(--primary-color, #009ac7) 18%, transparent);
  border-inline: 1px solid var(--primary-color, #009ac7);
}
.timeline.selecting .tag-selection { display: block; }
.timeline.selecting .tooltip { display: none !important; }
.tag-button { margin-inline-start: auto; }
.checked-by-you {
  margin-block: var(--ha-space-3, 12px); padding-block-start: var(--ha-space-3, 12px);
  border-block-start: 1px solid var(--divider-color, #0000001f);
}
p.checked-by-you { color: var(--secondary-text-color, #5e5e5e); }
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
