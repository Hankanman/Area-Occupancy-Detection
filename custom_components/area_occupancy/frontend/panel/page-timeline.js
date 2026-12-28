// The timeline on the Overview and Area tabs: what it draws, the history it
// fetches (the neighbouring rooms' too), its card, the range and date it
// shows, the series chosen and the reading under the pointer. The drawing
// itself is in timeline.js. Methods of the page's element;
// area-occupancy-panel.js puts them on its class.

import { alertHtml, escape, loadingHtml, staleHtml, helpHtml, headerHtml } from "./html.js";
import {
  addDays,
  buildModel,
  centredEnd,
  historyRequest,
  timelineHtml,
  tooltipHtml,
  tooltipStart,
} from "./timeline.js";
import { tagRowHtml } from "./tags.js";
import { errorText } from "./errors.js";
import { neighbourHtml, neighbourRequest, neighbourRooms } from "./neighbours.js";

// Where a moment can be read and a period dragged out: the graph, and each
// neighbouring room's strip, which shares its x box (#838).
export const TIME_LAYERS = ".timeline .plot, .timeline .neighbour-strip";
export const TIMELINE_REFRESH_MS = 30000;
export const RANGE_STORAGE_KEY = "area-occupancy-timeline-range";
export const SERIES_STORAGE_KEY = "area-occupancy-timeline-series";

export const timelineMethods = {
  /**
   * What the current tab's timeline draws, as the timeline module's "detail":
   * on the area tab the area's sensors; on the overview the whole home, with
   * one band per room while it was occupied and, hidden until chosen, one
   * line per room's probability in the same colour. Null while loading.
   */
  _timelineSource() {
    if (this._tab === "area") {
      const detail = this._shownDetail;
      return detail && { name: detail.area_name, detail };
    }
    if (this._tab !== "overview" || !this._home.data) return null;
    const home = this._home.data;
    const rooms = (home.areas || []).filter((a) => a.occupancy_entity_id);
    const sensors = [
      ...rooms.map((a, i) => ({
        entity_id: a.occupancy_entity_id,
        name: a.area_name,
        input_type: "occupancy",
        active_states: ["on"],
        active_label: "occupied",
        idle_label: "clear",
        colour: i,
      })),
      ...rooms
        .map((a, i) => ({ a, i }))
        .filter(({ a }) => a.probability_entity_id)
        .map(({ a, i }) => ({
          entity_id: a.probability_entity_id,
          name: `${a.area_name} probability`,
          input_type: "probability",
          active_range: [0, 100],
          percent: true,
          colour: i,
          // Hidden with its room (see _hiddenSeries).
          room: a.occupancy_entity_id,
        })),
    ];
    return {
      name: "@home",
      detail: {
        area_name: "@home",
        probability_entity_id: home.probability_entity_id,
        sensors,
        keep_order: true,
      },
    };
  },

  /**
   * Which history the timeline shows: its source, range, window end ("live"
   * for now) and the entities asked for. The entities are part of it so a
   * renamed or re-added entity fetches afresh instead of reading the old
   * id's history (and a response asked for under the old ids is dropped).
   */
  _timelineKey(source = this._timelineSource()) {
    if (!source) return null;
    const { detail } = source;
    const ids = [detail.probability_entity_id, ...(detail.sensors || []).map((s) => s.entity_id)]
      .filter(Boolean)
      .sort()
      .join(",");
    return `${source.name}|${this._range}|${this._timelineEnd ?? "live"}|${ids}`;
  },

  /** The recorder history behind the current tab's timeline. */
  async _fetchTimeline(force = false) {
    const source = this._timelineSource();
    const detail = source?.detail;
    if (!this._hass || !detail) return;
    const state = this._timeline;
    const key = this._timelineKey(source);
    this._fetchTags();
    if (state.loading) return;
    if (!force && state.key === key) {
      // A past window doesn't change: fetched once (retried only after an error).
      if (
        (this._timelineEnd !== null && !state.error) ||
        Date.now() - state.tried < TIMELINE_REFRESH_MS
      ) {
        this._fetchNeighbours();
        return;
      }
    }
    state.loading = true;
    state.tried = Date.now();
    let result;
    // The end the history is asked up to: what a success covers, which may
    // be a few seconds before the response arrives.
    const requestedEnd = this._timelineEnd ?? Date.now();
    try {
      const request = historyRequest(detail, this._range, requestedEnd);
      result = { history: await this._hass.callWS(request), error: null, at: requestedEnd };
    } catch (err) {
      result = { error: errorText(err) };
    } finally {
      state.loading = false;
    }
    // The area, range or window changed while this was in flight: fetch that instead.
    if (key !== this._timelineKey()) {
      this._fetchTimeline(true);
      return;
    }
    if (result.error && state.key !== key) state.history = null;
    // `at` (set on success): the end the held history covers, where a graph
    // frozen by a failed refresh stops, and the time its notice names.
    Object.assign(state, { key, ...result });
    if (this._timelineSource()) this._renderContent();
    this._fetchTags();
    this._fetchNeighbours();
  },

  /**
   * Where a graph whose latest refresh failed stops (ms): its last good
   * fetch, rather than carrying those states on as if current. Else null.
   */
  _staleAt(source) {
    const state = this._timeline;
    const current = state.key === this._timelineKey(source);
    return current && state.history && state.error && state.at ? state.at : null;
  },

  /**
   * The rooms around the area on show, the end of the graph's window (null:
   * live) and the key of their history for it.
   */
  _neighbourWindow() {
    const source = this._tab === "area" ? this._timelineSource() : null;
    const detail = source?.detail;
    const rooms = detail ? neighbourRooms(detail, this._data?.areas) : [];
    // A graph frozen by a failed refresh takes the rooms up to the same moment.
    const end = this._timelineEnd ?? (source ? this._staleAt(source) : null);
    const ids = rooms.map((r) => r.entity_id).join(",");
    return { rooms, end, key: `${detail?.area_id}|${this._range}|${end ?? "live"}|${ids}` };
  },

  /** Their history, asked for only after the graph's own, so it never holds the graph up. */
  async _fetchNeighbours() {
    if (!this._hass) return;
    const { rooms, end, key } = this._neighbourWindow();
    const until = end ?? Date.now();
    const changed = await this._neighbours.fetch({
      key,
      request: neighbourRequest(rooms, this._range, until),
      end: until,
      fixed: end !== null,
      call: (request) => this._hass.callWS(request),
      current: () => this._neighbourWindow().key,
    });
    if (changed) this._renderContent();
  },

  /** The time (ms) under a pointer event on the plot, or null. */
  _timeAt(event) {
    const layer = event.target.closest?.(TIME_LAYERS);
    const model = this._timelineModel;
    if (!layer || !model) return null;
    const box = layer.getBoundingClientRect();
    let frac = (event.clientX - box.left) / box.width;
    if (getComputedStyle(layer).direction === "rtl") frac = 1 - frac;
    return model.start + Math.min(1, Math.max(0, frac)) * (model.end - model.start);
  },

  /** Draw the period being dragged out over the graph. */
  _applyDrag() {
    const chart = this._content?.querySelector(".timeline");
    const model = this._timelineModel;
    if (!chart || !model) return;
    chart.classList.toggle("selecting", Boolean(this._drag));
    if (!this._drag) return;
    const span = model.end - model.start;
    const a = (Math.min(this._drag.from, this._drag.to) - model.start) / span;
    const b = (Math.max(this._drag.from, this._drag.to) - model.start) / span;
    // Over the graph and each neighbouring room's strip.
    for (const sel of chart.querySelectorAll(".tag-selection")) {
      sel.style.insetInlineStart = `${(a * 100).toFixed(3)}%`;
      sel.style.width = `${((b - a) * 100).toFixed(3)}%`;
    }
  },

  /**
   * The timeline card for a source (see _timelineSource), with options:
   * threshold (null for none), title, description, probabilityLabel, help,
   * inSection (on the Area tab, where the section's tab is its title).
   */
  _timelineCard(source, options = {}) {
    const { detail } = source;
    const {
      threshold = null,
      clear = null,
      title = "Timeline",
      probabilityLabel,
      helpKey = "timeline",
      stripToggles = false,
      inSection = false,
      help = "Each on/off sensor has a strip, shaded while it was active. Select a key entry to show or hide it; numeric sensors are each on their own scale (with 30% room above and below). Double-click the graph to zoom in. Drag across it, or use Tag a period, to record what really happened: accuracy is then also checked against you, which catches someone sitting still.",
    } = options;
    const state = this._timeline;
    const current = state.key === this._timelineKey(source);
    const now = Date.now();
    const end = this._timelineEnd;
    // A live window whose latest refresh failed stops at the last good fetch.
    const stale = this._staleAt(source) !== null;
    const drawnEnd = end ?? (stale ? state.at : now);
    // Only an area's own timeline takes tags, not the home's.
    const taggable = Boolean(detail.area_id) && !source.name.startsWith("@");
    this._timelineModel =
      current && state.history ? buildModel(state.history, detail, this._range, drawnEnd) : null;
    if (this._timelineModel) this._timelineModel.live = end === null;
    // The tooltip reads these on hover, between renders.
    this._timelineOptions = {
      areaName: source.name.startsWith("@") ? "" : source.name,
      probabilityLabel: probabilityLabel ?? "Probability",
    };
    const { picker, nav, body } = timelineHtml(this._timelineModel, {
      threshold,
      clear,
      rangeKey: this._range,
      hidden: this._hiddenSeries(),
      areaName: this._timelineOptions.areaName,
      stripToggles,
      narrow: this._narrow,
      end,
      now,
      probabilityLabel: this._timelineOptions.probabilityLabel,
      tags: taggable && this._timelineModel
        ? tagRowHtml(this._tags.list, this._timelineModel.start, this._timelineModel.end, drawnEnd, this._tags.suggestions)
        : "",
      under: taggable && this._timelineModel ? this._neighbourRows() : "",
    });
    let content = body;
    if (!this._timelineModel) {
      content = current && state.error
        ? alertHtml("error", "Could not load the history", state.error)
        : loadingHtml("small", "Loading history…");
    } else if (!detail.probability_entity_id) {
      content = `<p class="caption">The probability sensor isn't registered, so only the sensors are shown.</p>${body}`;
    }
    if (this._timelineModel && stale) {
      content = `${staleHtml("Showing history up to", state.at, state.error)}${content}`;
    }
    const about = helpHtml(helpKey, "the timeline", help, this._open);
    return `
      <ha-card class="span-all timeline-card">
        ${inSection ? "" : headerHtml(title, about, picker)}
        <div class="card-content">
          ${inSection ? `<h2 class="visually-hidden">${escape(title)}</h2>` : ""}
          <div class="timeline-controls">${nav}${
            taggable
              ? `<ha-button appearance="plain" size="small" class="tag-button" data-tag-new><ha-icon slot="start" icon="mdi:tag-plus-outline"></ha-icon>Tag a period</ha-button>${
                  this._tags.suggestions.length
                    ? `<ha-button appearance="plain" size="small" data-tag-accept-all${this._acceptingAll ? " disabled" : ""}
                        title="Marks every dashed suggestion as right: correct any wrong ones first"><ha-icon slot="start" icon="mdi:check-all"></ha-icon>${this._tags.suggestions.length === 1 ? "Accept the suggested tag" : `Accept all ${this._tags.suggestions.length}${inSection ? `<span class="visually-hidden"> suggested tags</span>` : " suggested tags"}`}</ha-button>`
                    : ""
                }`
              : ""
          }${inSection ? `<span class="header-end">${picker}${about}</span>` : ""}</div>
          ${taggable && this._tags.error ? `<ha-alert alert-type="warning">Could not load the tags: ${escape(this._tags.error)}</ha-alert>` : ""}
          ${content}
          ${taggable ? this._promptsCard(detail) : ""}
        </div>
      </ha-card>`;
  },

  /** The neighbouring rooms' strips for the graph being drawn (#838). */
  _neighbourRows() {
    const { rooms, key } = this._neighbourWindow();
    return neighbourHtml(rooms, this._neighbours.held(key), this._timelineModel, this._range, this._timelineEnd);
  },

  /**
   * Show `rangeKey`, centred on `centre` (ms), or ending where it does now
   * when `centre` is null (#788). Remembered for the next visit.
   */
  _zoomTo(rangeKey, centre = null) {
    if (!rangeKey) return;
    this._range = rangeKey;
    if (centre !== null) this._timelineEnd = centredEnd(centre, rangeKey);
    this._rememberRange();
    this._windowMoved();
  },

  _rememberRange() {
    try {
      localStorage.setItem(RANGE_STORAGE_KEY, this._range);
    } catch { /* not remembered */ }
  },

  /** Draw the window as it now is, and fetch its history. */
  _windowMoved() {
    this._hoverAt = null;
    this._renderContent();
    this._fetchTimeline(true);
  },

  /** Move the timeline's window (null: live) and fetch its history. */
  _setTimelineEnd(end) {
    if (end === this._timelineEnd) return;
    this._timelineEnd = end;
    this._windowMoved();
  },

  /** A date chosen in the picker: show that whole day. */
  _pickDate(value) {
    const [y, m, d] = String(value || "").split("-").map(Number);
    if (!y || !m || !d) return;
    const end = addDays(new Date(y, m - 1, d).getTime(), 1);
    // Today (or later) is the live window; any other day, midnight to midnight.
    const target = end > Date.now() ? null : end;
    const rangeChanged = this._range !== "24h";
    if (rangeChanged) {
      this._range = "24h";
      this._rememberRange();
    }
    if (!rangeChanged && target === this._timelineEnd) return;
    this._timelineEnd = target;
    this._windowMoved();
  },

  /**
   * Entity ids hidden from the timeline: numeric sensors unless shown, plus any
   * turned off, and a room's probability line with its room.
   */
  _hiddenSeries() {
    const hidden = new Set();
    for (const s of this._timelineModel?.series || []) {
      const choice = this._seriesChoices[s.sensor.entity_id];
      const roomOff = this._seriesChoices[s.sensor.room] === false;
      if (roomOff || choice === false || (choice === undefined && s.numeric)) hidden.add(s.sensor.entity_id);
    }
    return hidden;
  },

  /** A room's probability line whose room is hidden: there is nothing to show. */
  _roomHidden(entityId) {
    const series = (this._timelineModel?.series || []).find((s) => s.sensor.entity_id === entityId);
    return this._seriesChoices[series?.sensor.room] === false;
  },

  _toggleSeries(entityId) {
    if (this._roomHidden(entityId)) return;
    const hidden = this._hiddenSeries();
    this._seriesChoices[entityId] = hidden.has(entityId);
    this._saveSeriesChoices();
  },

  /** Show or hide every series of one input type together: all on if all are off, otherwise all off. */
  _toggleSeriesGroup(inputType) {
    const hidden = this._hiddenSeries();
    const ids = (this._timelineModel?.series || [])
      .filter((s) => s.sensor.input_type === inputType)
      .map((s) => s.sensor.entity_id);
    if (ids.length && ids.every((id) => this._roomHidden(id))) return;
    const show = ids.every((id) => hidden.has(id));
    for (const id of ids) this._seriesChoices[id] = show;
    this._saveSeriesChoices();
  },

  _saveSeriesChoices() {
    try {
      localStorage.setItem(SERIES_STORAGE_KEY, JSON.stringify(this._seriesChoices));
    } catch { /* not remembered */ }
    this._renderContent();
  },

  /** Pick one series out of the graph (its key is hovered), or none. */
  _focusSeries(index) {
    this._focusIndex = index;
    const chart = this._content?.querySelector(".timeline");
    if (!chart) return;
    chart.classList.toggle("focusing", index !== null);
    for (const el of chart.querySelectorAll("[data-series]")) {
      el.classList.toggle("focus", el.dataset.series === index);
    }
  },

  /** Show the cursor and tooltip at `this._hoverAt` (epoch ms), or hide them. */
  _applyHover() {
    const chart = this._content?.querySelector(".timeline");
    const model = this._timelineModel;
    if (!chart || !model) return;
    const t = this._hoverAt;
    const hovering = t !== null && t >= model.start && t <= model.end;
    chart.classList.toggle("hovering", hovering);
    if (!hovering) return;
    const x = ((t - model.start) / (model.end - model.start)) * 100;
    for (const cursor of chart.querySelectorAll(".cursor")) cursor.style.insetInlineStart = `${x}%`;
    const tooltip = chart.querySelector(".tooltip");
    tooltip.innerHTML = tooltipHtml(model, t, {
      hidden: this._hiddenSeries(),
      hass: this._hass,
      ...this._timelineOptions,
    });
    const [plot, whole] = [chart.querySelector(".plot"), chart].map((el) => el.getBoundingClientRect());
    const before = getComputedStyle(chart).direction === "rtl" ? whole.right - plot.right : plot.left - whole.left;
    tooltip.style.insetInlineStart = `${tooltipStart(x, plot.width, before, tooltip.offsetWidth)}px`;
  },

  _onPointer(event) {
    const layer = event.target.closest?.(TIME_LAYERS);
    const model = this._timelineModel;
    if (!layer || !model || event.type === "pointerleave") {
      if (this._hoverAt !== null) {
        this._hoverAt = null;
        this._applyHover();
      }
      return;
    }
    this._hoverAt = this._timeAt(event);
    if (this._drag && this._hoverAt !== null) {
      const at = this._dragAt(this._hoverAt, event);
      this._drag.to = at.t;
      this._drag.toPoint = at.point;
      this._applyDrag();
    }
    this._applyHover();
  },
};
