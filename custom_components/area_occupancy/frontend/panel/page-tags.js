// Tags on an area's timeline (#773, #788): fetching them, the tag editor,
// AOD's suggestions, the "Was this right?" prompts and the Overview's count of
// moments to check. Methods of the page's element; area-occupancy-panel.js
// puts them on its class.

import { escape } from "./html.js";
import { clockTime, percent, plural } from "./format.js";
import { windowStart } from "./timeline.js";
import { draftFrom, nearestPoint, snapPoints, tagSummary } from "./tags.js";
import { errorText } from "./errors.js";
import { fetchInto } from "./fetch.js";

const TAGS = "area_occupancy/tags";
const PROMPTS = "area_occupancy/prompts";
const PROMPTS_SUMMARY = "area_occupancy/prompts/summary";
const PROMPTS_FRESH_MS = 5 * 60e3;
const TAGS_SAVE = "area_occupancy/tags/save";
const TAGS_DELETE = "area_occupancy/tags/delete";
// A dragged edge within this share of the window of a detected change or a
// tag's edge snaps to it (#788); Alt held drags freely.
const SNAP_FRACTION = 0.012;

export const tagMethods = {
  /**
   * How many moments each area has to check (#788), for the overview. The
   * last day moves on, so at most every PROMPTS_FRESH_MS; a tag saved
   * anywhere marks it stale.
   */
  async _fetchPromptSummary(force = false) {
    const state = this._promptSummary;
    if (!this._hass) return;
    await fetchInto(state, () => this._hass.callWS({ type: PROMPTS_SUMMARY }), {
      force,
      every: PROMPTS_FRESH_MS,
      done: () => {
        // About to be read again: draw that one.
        if (!state.again && this._tab === "overview") this._renderContent();
      },
    });
  },

  /** Moments to check per area name, from the summary (empty until it loads). */
  _toCheck() {
    return new Map((this._promptSummary.data?.areas || []).map((a) => [a.area_name, Number(a.count) || 0]));
  },

  /** The window the area's timeline shows, as [start, end] in ms. */
  _tagWindow() {
    const end = this._timelineEnd ?? Date.now();
    return [windowStart(this._range, end), end];
  },

  /** The area's tags over the timeline's window (area tab only). */
  async _fetchTags(force = false) {
    // Forced after every save: a saved tag can answer a moment, so the
    // overview's count is stale, even if the page has moved to the overview
    // while the save was pending (and so stops just below).
    if (force) {
      this._promptSummary.tried = 0;
      if (this._tab === "overview") this._fetchPromptSummary();
    }
    const areaId = this._tab === "area" ? this._timelineSource()?.detail?.area_id : null;
    if (!this._hass || !areaId) return;
    const [start, end] = this._tagWindow();
    // A live window moves: keyed to the minute so it refetches as it does.
    const key = `${areaId}|${this._range}|${this._timelineEnd ?? Math.floor(end / 60e3)}`;
    if (!force && key === this._tags.key) return;
    // Another area: its predecessor's suggestions must not be acted on
    // while (or if) this one's load is pending or fails.
    if (this._tags.suggestionsArea !== areaId) this._tags.suggestions = [];
    this._tags.key = key;
    // The prompts follow the area; they refetch on a change of tags too.
    // The last day moves on: older than PROMPTS_FRESH_MS, they refetch too.
    if (force || this._prompts.area !== areaId || Date.now() - this._prompts.at > PROMPTS_FRESH_MS) this._fetchPrompts();
    try {
      const reply = await this._hass.callWS({
        type: TAGS,
        area_id: areaId,
        start: new Date(start).toISOString(),
        end: new Date(end).toISOString(),
        // AOD's own history as suggested tags (#788).
        suggest: true,
      });
      if (key !== this._tags.key) return;
      Object.assign(this._tags, {
        list: reply.tags || [],
        listArea: areaId,
        // The period that list covers, not the window shown now: a newer
        // window's request may still be pending, or have failed.
        listFrom: start,
        listTo: end,
        activities: reply.activities || [],
        suggestions: reply.suggestions || [],
        suggestionsArea: areaId,
        error: null,
      });
      // An editor open on this area takes the fresh tags (#788), merged
      // into a wider context it already fetched rather than replacing it.
      const editor = this._tagEditor;
      if (editor?.isConnected && editor.dataset.areaId === areaId) {
        const { from, to, tags, points } = this._editorContext(areaId, editor.editingId());
        editor.refreshContext({ from, to, tags, points });
      }
    } catch (err) {
      if (key !== this._tags.key) return;
      this._tags.error = errorText(err);
      this._tags.suggestions = [];
      // Its detected changes are gone: the list no longer stands for a
      // fetched period, so an editor fetches what it needs.
      this._tags.listFrom = null;
      this._tags.listTo = null;
    }
    this._renderContent();
  },

  /** Open the tag editor for a new period (`from`..`to`, ms) or an existing tag. */
  _openTagEditor(draft) {
    const detail = this._timelineSource()?.detail;
    if (!detail?.area_id || this._sheet?.isConnected) return;
    const editor = document.createElement("aod-tag-editor");
    this._tagEditor = editor;
    editor.addEventListener("tag-close", () => this._closeModal(editor));
    editor.addEventListener("tag-save", (e) => this._saveTag(editor, e.detail));
    editor.addEventListener("tag-delete", (e) => this._deleteTag(editor, e.detail.tag_id));
    editor.dataset.areaId = detail.area_id;
    // Back to what opened it, however often it has been redrawn since.
    const opener = this.shadowRoot.activeElement;
    const selector = this._focusedControl();
    this._showModal(editor, () => {
      if (!selector) return opener?.isConnected && opener.focus();
      // A deleted tag has no pill to go back to: Tag a period is next door.
      (this._focusTarget(this._body, selector) ?? this._body.querySelector("[data-tag-new]"))?.focus();
    });
    editor.open(draft, detail.area_name, this._tags.activities, this._editorContext(detail.area_id, draft.tag_id));
  },

  /**
   * What the tag editor shows beside the period (#788): the area's tags and
   * where its ends may snap. Only the area's own: while another area's
   * tags are still loading (or failed to) there is none, and the editor is
   * given the right ones when they land. `from`..`to` is the period the
   * list covers. `load` fetches the area's tags and AOD's detected changes
   * for a period outside it, as `{ tags, points }`.
   */
  _editorContext(areaId, excludeId = null) {
    const own = areaId && areaId === this._tags.listArea;
    return {
      tags: own ? this._tags.list : [],
      points: own ? this._snapPoints(excludeId) : [],
      from: own ? this._tags.listFrom : null,
      to: own ? this._tags.listTo : null,
      load: async (from, to, near) => {
        const now = Date.now();
        const ask = (a, b, suggest) =>
          this._hass.callWS({
            type: TAGS,
            area_id: areaId,
            start: new Date(a).toISOString(),
            end: new Date(Math.min(b, now)).toISOString(),
            suggest,
          });
        // The tags over the whole period; the detected changes only in the
        // windows `near` the draft's ends, since a snap point is only ever
        // near an end and the backend suggests over at most two days.
        const [whole, ...nearby] = await Promise.all([
          ask(from, to, false),
          ...near.map(([a, b]) => ask(a, b, true)),
        ]);
        const tags = whole.tags || [];
        const suggestions = nearby.flatMap((r) => r.suggestions || []);
        return { tags, points: snapPoints(tags, suggestions, excludeId) };
      },
    };
  },

  /** Where a tag's ends may snap: AOD's detected changes and the other tags' edges. */
  _snapPoints(excludeId = null) {
    const areaId = this._timelineSource()?.detail?.area_id;
    if (!areaId || areaId !== this._tags.listArea) return [];
    const suggestions = areaId === this._tags.suggestionsArea ? this._tags.suggestions : [];
    return snapPoints(this._tags.list, suggestions, excludeId);
  },

  /** The time under a drag, snapped to a nearby change unless Alt is held. */
  _dragAt(t, event) {
    const model = this._timelineModel;
    if (event.altKey || !model || !this._drag) return { t, point: null };
    const point = nearestPoint(t, this._drag.points, SNAP_FRACTION * (model.end - model.start));
    return point ? { t: point.t, point } : { t, point: null };
  },

  async _saveTag(editor, payload) {
    try {
      await this._hass.callWS({ type: TAGS_SAVE, area_id: editor.dataset.areaId, ...payload });
    } catch (err) {
      if (editor.isConnected) editor.fail(errorText(err));
      return;
    }
    this._closeModal(editor);
    this._fetchTags(true);
  },

  /** Save one of AOD's suggestions as a tag, just as it said it (#788). */
  _accept(areaId, s) {
    return this._hass.callWS({
      type: TAGS_SAVE,
      area_id: areaId,
      start: s.start,
      end: s.end,
      occupied: s.occupied,
      activities: s.activities || [],
      source: "accepted",
    });
  },

  /** Accept every suggestion in view, as AOD said it (#788). */
  async _acceptAll() {
    const areaId = this._timelineSource()?.detail?.area_id;
    const suggestions = [...this._tags.suggestions];
    if (!areaId || areaId !== this._tags.suggestionsArea) return;
    if (!suggestions.length || this._acceptingAll) return;
    this._acceptingAll = true;
    this._renderContent();
    let failed = 0;
    for (const s of suggestions) {
      try {
        await this._accept(areaId, s);
      } catch (_err) {
        failed += 1; // overlaps a tag saved meanwhile: left as a suggestion
      }
    }
    this._acceptingAll = false;
    await this._fetchTags(true);
    if (failed) {
      this._tags.error = `${plural(failed, "suggestion")} could not be accepted`;
      this._renderContent();
    }
  },

  async _deleteTag(editor, tagId) {
    try {
      await this._hass.callWS({ type: TAGS_DELETE, area_id: editor.dataset.areaId, tag_id: tagId });
    } catch (err) {
      if (editor.isConnected) editor.fail(errorText(err));
      return;
    }
    this._closeModal(editor);
    this._fetchTags(true);
  },

  /**
   * Bring "Was this right?" into view after the Overview's link to it. Again
   * on each redraw for a while, as the graph above it arrives in pieces; any
   * input of the user's own ends that.
   */
  _revealPrompts() {
    if (Date.now() > this._toPrompts) {
      this._toPrompts = 0;
      return;
    }
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        const prompts = this._toPrompts && this._content.querySelector(".area-section .prompts");
        if (!prompts) return;
        prompts.scrollIntoView({ block: "nearest" });
        this._revealedAt = prompts.closest(".area-section")?.scrollTop;
      })
    );
  },

  /** "Was this right?" (#788): the few moments of the last day worth a check. */
  _promptsCard(detail) {
    const p = this._prompts;
    if (p.area !== detail.area_id) return "";
    const notices = [p.error && `Could not load the prompts: ${p.error}`, p.answerError]
      .filter(Boolean)
      .map((m) => `<ha-alert alert-type="warning">${escape(m)}</ha-alert>`)
      .join("");
    if (!p.list.length) return notices ? `<div class="prompts">${notices}</div>` : "";
    const rows = p.list
      .map((s, i) => {
        const sure = s.confidence !== null && s.confidence !== undefined
          ? ` · AOD ${percent(s.confidence)}% sure` : "";
        return `
          <li class="prompt" data-start="${escape(s.start)}" data-end="${escape(s.end)}" tabindex="0">
            <span class="prompt-what"><strong>${escape(clockTime(s.start))}–${escape(clockTime(s.end))}</strong> ${escape(tagSummary(s))}<span class="secondary">${escape(sure)}</span></span>
            <span class="prompt-actions">
              <ha-button appearance="plain" size="small" data-prompt-yes="${i}"${p.busy ? " disabled" : ""}>Yes</ha-button>
              <ha-button appearance="plain" size="small" data-prompt-edit="${i}"${p.busy ? " disabled" : ""}>No, edit</ha-button>
            </span>
          </li>`;
      })
      .join("");
    // Inside the timeline card, folded away until asked for.
    return `
      <div class="prompts">
        <button type="button" class="prompts-toggle" data-prompts-toggle aria-expanded="${p.open}">
          <ha-icon icon="mdi:${p.open ? "chevron-down" : "chevron-right"}"></ha-icon>
          Was this right? <span class="secondary">${p.list.length} to check</span>
        </button>
        ${p.open ? `
          ${notices}
          <ul class="prompt-list">${rows}</ul>` : ""}
      </div>`;
  },

  /**
   * Mark the suggested pills on the tag band that overlap `range` (ms pair),
   * or none. Overlap rather than equality: the band's suggestions and the
   * prompts are cut from different windows.
   */
  _linkPrompt(range) {
    for (const pill of this._content?.querySelectorAll(".tag-pill.suggested") ?? []) {
      const s = this._tags.suggestions[Number(pill.dataset.suggestion)];
      const hit = range && s && Date.parse(s.start) < range[1] && Date.parse(s.end) > range[0];
      pill.classList.toggle("linked", Boolean(hit));
    }
  },

  async _fetchPrompts() {
    const areaId = this._tab === "area" ? this._timelineSource()?.detail?.area_id : null;
    if (!this._hass || !areaId) return;
    // Only the latest request may land: an older one saw tags from before
    // the latest answer, or belongs to an area since left.
    const gen = ++this._promptsGen;
    const p = this._prompts;
    p.at = Date.now();
    if (p.area !== areaId) Object.assign(p, { area: areaId, list: [], error: null, answerError: null });
    try {
      const reply = await this._hass.callWS({ type: PROMPTS, area_id: areaId });
      if (gen !== this._promptsGen) return;
      Object.assign(p, { list: reply.prompts || [], error: null });
    } catch (err) {
      if (gen !== this._promptsGen) return;
      p.error = errorText(err);
    }
    this._renderContent();
  },

  /** Answer a prompt: "yes" accepts it as AOD said it, "edit" opens the editor on it. */
  async _answerPrompt(index, yes) {
    const areaId = this._timelineSource()?.detail?.area_id;
    const s = this._prompts.list[index];
    if (!s || areaId !== this._prompts.area) return;
    if (!yes) {
      // The editor reads the area's activities from the timeline's tags.
      if (!this._tags.activities.length) await this._fetchTags(true);
      // The area changed while they loaded: the edit isn't for this one.
      if (areaId !== this._timelineSource()?.detail?.area_id) return;
      this._openTagEditor(draftFrom(s));
      return;
    }
    this._prompts.busy = true;
    // A list still in flight predates this answer: let it lapse.
    this._promptsGen += 1;
    this._renderContent();
    try {
      await this._accept(areaId, s);
      this._prompts.answerError = null;
    } catch (err) {
      // Kept apart from the list's own error: a good refresh mustn't clear it.
      this._prompts.answerError = `Could not save that answer: ${errorText(err)}`;
    }
    this._prompts.busy = false;
    // Refetching the tags refetches the prompts too.
    await this._fetchTags(true);
  },
};
