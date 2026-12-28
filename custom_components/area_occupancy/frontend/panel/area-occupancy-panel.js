/*!
 * Area Occupancy — the Occupancy page (#712)
 * ------------------------------------------
 * A sidebar panel registered by the integration (panel/page.py). Plain ES
 * modules: no build step, no dependencies. It reuses Home Assistant's own
 * elements (app bar, tabs, cards, labels, icons) and theme variables, and
 * styles only what HA has no element for (see STYLE_GUIDE.md).
 *
 * Tabs:
 *   Overview  every area, live (`area_occupancy/overview` subscription:
 *             a snapshot now, then one on every coordinator refresh).
 *   Floor plan  a schematic of the home from the areas' neighbours, one per
 *             HA floor, coloured live by what each room's tracker thinks
 *             (floor-plan.js; `area_occupancy/floor_plan`, fetched when
 *             shown). Admins can arrange the rooms
 *             (`area_occupancy/floor_plan/save`).
 *   Area      one area in detail (`area_occupancy/area`): its state, why and
 *             behaviour in a column, and one section at a time beside it
 *             (area-view.js): timeline, sensors, typical week, room tracker
 *             (#743: state, coverage, stuck-on check, backfill) and every
 *             diagnostics field in collapsed sections. Fetched when shown,
 *             then again on overview updates, at most every
 *             AREA_REFRESH_MS.
 *   Accuracy  each area's last month against the ground truth, and its
 *             wrong minutes per day (`area_occupancy/accuracy`).
 *   Health    open sensor and learning issues, and where each area's
 *             learned figures come from (`area_occupancy/health`).
 *             Both are fetched when shown, then on overview updates at
 *             most every INSIGHT_REFRESH_MS.
 */

import { panelStyles } from "./styles.js";
import { accuracyHtml, accuracyStyle, toggleRow } from "./accuracy.js";
import { factHtml, fitTiles, overviewStyle, summaryHtml } from "./overview.js";
import { peopleHtml, peopleText, updatePeople } from "./people.js";
import { distancesRow, healthStyle, problemsHtml } from "./health.js";
import {
  areaLayoutHtml,
  areaViewStyle,
  emptySection,
  fitArea,
  sectionFromKey,
  updateArea,
} from "./area-view.js";
import {
  DEFAULT_RANGE,
  RANGES,
  addDays,
  buildModel,
  centredEnd,
  historyRequest,
  shortName,
  stepWindow,
  timelineHtml,
  timelineStyle,
  tooltipHtml,
  tooltipStart,
  windowStart,
  zoomInRange,
} from "./timeline.js";
import {
  activityLabel,
  nearestPill,
  nearestPoint,
  snapPoints,
  tagRowHtml,
  tagSummary,
  tagsStyle,
} from "./tags.js";
import { connectionLost, errorText } from "./errors.js";
import { fetchInto } from "./fetch.js";
import { neighbourHtml, neighbourRequest, neighbourRooms, neighbourStyle } from "./neighbours.js";
import { NeighbourHistory } from "./neighbour-history.js";
import "./floor-plan.js";
import { GUIDE_BUTTON, guideWanted, receiverNote } from "./placement-edit.js";
import { lost, unsaved } from "./floor-plan-trace.js";
import { coverageOn, sighted, toggleCoverage } from "./floor-plan-coverage.js";
import { DEVICES_SLOT, holdFocus, onPlanDevice, planState, syncDevices } from "./device-tray.js";
import { mountOutline } from "./floor-plan-osm.js";
import { partedDoors } from "./opening-edit.js";
import { drawnBy, isDrawn } from "./plan-geometry.js";
import "./config.js";
import "./setup.js";
import "./house.js";
import "./auto.js";
import "./bermuda-guide.js";

const OVERVIEW = "area_occupancy/overview";
const FLOOR_PLAN = "area_occupancy/floor_plan";
const FLOOR_PLAN_SAVE = "area_occupancy/floor_plan/save";
const FLOOR_PLAN_MOVE_AREA = "area_occupancy/floor_plan/move_area";
const FLOOR_PLAN_DISMISS = "area_occupancy/floor_plan/dismiss_suggestion";
const FLOOR_PLAN_OUTLINE = "area_occupancy/floor_plan/save_outline";
const FLOOR_PLAN_OSM_MOVE = "area_occupancy/floor_plan/osm_move";
const FLOOR_PLAN_OPENING = "area_occupancy/floor_plan/save_opening";
const FLOOR_PLAN_DELETE_OPENING = "area_occupancy/floor_plan/delete_opening";
const FLOOR_PLAN_DELETE_ROOM = "area_occupancy/floor_plan/delete_room";
const FLOOR_PLAN_RESKETCH = "area_occupancy/floor_plan/resketch_floor";
const AREA = "area_occupancy/area";
const SETUP = "area_occupancy/area/setup";
const SETUP_SAVE = "area_occupancy/area/setup/save";
const HOUSE = "area_occupancy/house";
const DISCOVER = "area_occupancy/discover";
const AREA_CREATE = "area_occupancy/area/create";
const HOUSE_SAVE = "area_occupancy/house/save";
const HOME = "area_occupancy/home";
const TAGS = "area_occupancy/tags";
const PROMPTS = "area_occupancy/prompts";
const PROMPTS_SUMMARY = "area_occupancy/prompts/summary";
const PROMPTS_FRESH_MS = 5 * 60e3;
// How long the Overview's link to the prompts keeps them in view.
const PROMPTS_REVEAL_MS = 10000;
const TAGS_SAVE = "area_occupancy/tags/save";
const TAGS_DELETE = "area_occupancy/tags/delete";
// Where a moment can be read and a period dragged out: the graph, and each
// neighbouring room's strip, which shares its x box (#838).
const TIME_LAYERS = ".timeline .plot, .timeline .neighbour-strip";
// A drag narrower than this (share of the graph) is a click, not a period.
const MIN_DRAG = 0.01;
// A dragged edge within this share of the window of a detected change or a
// tag's edge snaps to it (#788); Alt held drags freely.
const SNAP_FRACTION = 0.012;
// How far above and below the tag row a finger still means a tag (tags.js).
const ROW_REACH = 10;
const AREA_REFRESH_MS = 15000;
const TIMELINE_REFRESH_MS = 30000;
const RANGE_STORAGE_KEY = "area-occupancy-timeline-range";
const SERIES_STORAGE_KEY = "area-occupancy-timeline-series";
const INSIGHTS = { accuracy: "area_occupancy/accuracy", health: "area_occupancy/health" };
const INSIGHT_REFRESH_MS = 60000;
// Between tries at a subscription the server refused.
const SUBSCRIBE_RETRY_MS = 5000;
// Short names for the health checks (health/monitor.py HealthIssueType).
const ISSUE_LABELS = {
  stuck_active: "Stuck on",
  stuck_inactive: "Not changing",
  unavailable: "Unavailable",
  never_triggered: "Not triggered lately",
  feedback_loop: "Repeats AOD's own answer",
  insufficient_priors: "No learned baseline yet",
  slow_analysis: "Learning is slow",
  correlation_failures: "Sensors not learning",
  prior_above_threshold: "Threshold may be too low",
};
// One plain sentence per issue where its details are a calculation (#824);
// the details stay in the tooltip.
const ISSUE_PLAIN = {
  prior_above_threshold: (issue, area) =>
    issue.suggested_threshold === null || issue.suggested_threshold === undefined
      ? "At its busiest time this room is almost always occupied, so its sensors have little left to decide then."
      : `At its busiest time this room is usually occupied, more often than its ${percent(area.threshold)}% threshold, so its sensors have little left to decide. A threshold of ${percent(issue.suggested_threshold)}% fixes that.`,
};

const LEARNING_ICONS = {
  insufficient_priors: "mdi:chart-bell-curve",
  slow_analysis: "mdi:timer-sand",
  correlation_failures: "mdi:school-outline",
  prior_above_threshold: "mdi:arrow-collapse-up",
};

// Icons for sensors whose entity isn't in hass.states (yet).
const TYPE_ICONS = {
  motion: "mdi:motion-sensor",
  media: "mdi:television",
  appliance: "mdi:power-plug",
  door: "mdi:door",
  window: "mdi:window-closed-variant",
  cover: "mdi:window-shutter",
  lock: "mdi:lock",
  sleep: "mdi:bed",
  button: "mdi:gesture-tap-button",
  power: "mdi:flash",
  wifi_clients: "mdi:wifi",
  carried_devices: "mdi:cellphone-marker",
};

// Localised short weekday names, Monday first (AOD's day 0 is Monday).
const DAYS = (() => {
  // The dates below are midnight UTC, so they must be formatted in UTC too.
  // In the browser's own timezone, anywhere west of UTC (all of the Americas)
  // sees midnight Monday as Sunday evening, and every row is labelled one day
  // early.
  const format = new Intl.DateTimeFormat(navigator.language || "en", {
    weekday: "short",
    timeZone: "UTC",
  });
  return Array.from({ length: 7 }, (_, d) =>
    format.format(new Date(Date.UTC(2024, 0, 1 + d)))
  );
})();

const escape = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

const percent = (value) => Math.round((Number(value) || 0) * 100);

// The sensor is already called "Carried devices"; say where it's from instead.
const TYPE_NAMES = { carried_devices: "Bermuda" };

const typeLabel = (inputType) =>
  TYPE_NAMES[inputType] ||
  String(inputType || "sensor")
    .replace(/_/g, " ")
    .replace(/^./, (c) => c.toUpperCase());

const duration = (seconds) => {
  const s = Math.round(Number(seconds) || 0);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  const rest = s % 60;
  return rest ? `${m} min ${rest} s` : `${m} min`;
};

const number = (value) => {
  const n = Number(value);
  if (!Number.isFinite(n)) return "–";
  return Math.abs(n) >= 100 ? n.toFixed(0) : n.toFixed(1);
};

const hoursText = (hours) => {
  const h = Number(hours) || 0;
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min`;
  if (h < 48) return `${Math.round(h)} h`;
  return `${Math.round(h / 24)} days`;
};

const agoText = (iso) => {
  const then = Date.parse(iso);
  if (!Number.isFinite(then)) return "never";
  const minutes = Math.round((Date.now() - then) / 60000);
  if (minutes < 1) return "just now";
  return `${hoursText(minutes / 60)} ago`;
};

/**
 * A card header's help: what is useful to know, but not every time. A native
 * disclosure, so keyboard and touch both open it, and `open` keeps it open
 * across refreshes. `inner` is our own HTML.
 */
const helpHtml = (key, about, inner, open) =>
  `<details class="help" data-key="help-${key}"${open?.has(`help-${key}`) ? " open" : ""}>
    <summary aria-label="About ${about}" title="About ${about}"><ha-icon icon="mdi:help-circle-outline"></ha-icon></summary>
    <div class="help-text">${inner}</div>
  </details>`;

/** A card header with help at its end; `extra` sits before the help. */
const headerHtml = (title, help, extra = "") =>
  `<div class="card-header"><h2 class="card-title">${escape(title)}</h2><span class="header-end">${extra}${help}</span></div>`;

// Why a sensor's likelihoods weren't learned, in plain words (the codes are
// learning/likelihood_statistics.py's).
const ANALYSIS_REASONS = {
  no_occupied_intervals: "no occupied time recorded yet",
  no_occupied_time: "no occupied time recorded yet",
  no_occupancy_data: "no occupied time recorded yet",
  no_unoccupied_time: "no empty time recorded yet",
  no_sensor_data: "no history for this sensor",
  no_state_changes: "its reading never changed",
  no_active_intervals: "never seen on",
  no_active_during_occupied: "never on while the room was occupied",
  no_occupied_samples: "no readings while occupied",
  no_unoccupied_samples: "no readings while empty",
  insufficient_data: "not enough readings yet",
  too_few_samples: "not enough readings yet",
  too_few_samples_after_filtering: "not enough readings yet",
  zero_samples_after_filtering: "not enough readings yet",
};

/** What is known about a sensor's learning, from its `analysis_error`. */
const learnedText = (sensor) => {
  const error = sensor.analysis_error;
  // It ran and found no link: a result, not a failure to learn (#843).
  if (error === "no_correlation") return "doesn't follow occupancy";
  if (error && error !== "analyzed") {
    const why = ANALYSIS_REASONS[error];
    return why ? `not learned: ${why}` : "not learned yet";
  }
  return sensor.likelihood_source === "statistics" ? "learned from your history" : "learned";
};

/**
 * The levels an area decides by: on its room tracker, switch-on and clear
 * (it holds its last state between them); on decay, the one threshold.
 */
const levels = (area) => {
  const tracker = area?.method === "tracker" ? area.tracker : null;
  return tracker
    ? { threshold: tracker.on_threshold, clear: tracker.clear_threshold }
    : { threshold: area?.threshold ?? null, clear: null };
};

/** "day 4 of 7" for a room still collecting history. */
const historyText = (tracker) =>
  `day ${Math.floor(Number(tracker.history_days) || 0)} of ${Number(tracker.engage_days) || 7}`;

// Sensors that read a number: "in its occupied range", not "on".
const NUMERIC_TYPES = new Set([
  "temperature", "humidity", "illuminance", "co2", "co", "sound_pressure", "pressure",
  "air_quality", "voc", "pm25", "pm10", "power", "environmental", "custom_numeric",
  "wifi_clients",
]);

// Sensors on an area's own card; the rest are in its Sensors card.
const CARD_SENSORS = 3;

/**
 * Turn a snake_case key into a label ("history_days" → "History days").
 * Used by the details drill-down, which shows every diagnostics field.
 */
const keyLabel = (key) =>
  // Entity ids and dates as keys stay exactly as written.
  /[.:]/.test(String(key))
    ? String(key)
    : String(key)
        .replace(/_/g, " ")
        .replace(/^./, (c) => c.toUpperCase());

/**
 * One value of the details drill-down, as HTML (escaped). `path` keys each
 * fold, and `open` holds the keys of folds to render open.
 */
const valueHtml = (value, depth, path = "", open = new Set()) => {
  const fold = (key, summary, inner) =>
    `<details class="nested" data-key="${escape(key)}"${open.has(key) ? " open" : ""}><summary>${summary}</summary>${inner}</details>`;
  if (value === null || value === undefined) return `<span class="muted">–</span>`;
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") {
    if (Number.isInteger(value)) return String(value);
    return Math.abs(value) < 1 ? value.toFixed(4) : value.toFixed(2);
  }
  if (typeof value !== "object") return escape(value) || `<span class="muted">(empty)</span>`;
  if (Array.isArray(value)) {
    if (!value.length) return `<span class="muted">none</span>`;
    if (value.every((v) => v === null || typeof v !== "object")) {
      return value.map((v) => valueHtml(v, depth + 1, path, open)).join(", ");
    }
    // A list of records: a table when they share their keys.
    const keys = [...new Set(value.flatMap((v) => (v && typeof v === "object" ? Object.keys(v) : [])))];
    const flat = value.every(
      (v) => v && typeof v === "object" && Object.values(v).every((x) => x === null || typeof x !== "object")
    );
    if (flat && keys.length <= 8) {
      return `<div class="table-scroll"><table class="data-table"><thead><tr>${keys
        .map((k) => `<th>${escape(keyLabel(k))}</th>`)
        .join("")}</tr></thead><tbody>${value
        .map((v) => `<tr>${keys.map((k) => `<td>${valueHtml(v[k], depth + 1, path, open)}</td>`).join("")}</tr>`)
        .join("")}</tbody></table></div>`;
    }
    return value
      .map((v, i) => {
        const key = `${path}/${i}`;
        return fold(key, escape(v?.name || v?.entity_id || `#${i + 1}`), valueHtml(v, depth + 1, key, open));
      })
      .join("");
  }
  const entries = Object.entries(value);
  if (!entries.length) return `<span class="muted">none</span>`;
  return `<dl class="facts">${entries
    .map(([k, v]) => {
      // Deep or large values fold away, so a section opens to its outline.
      const big = v && typeof v === "object" && (depth >= 1 || Object.keys(v).length > 6);
      const key = `${path}/${k}`;
      const inner = valueHtml(v, depth + 1, key, open);
      return `<dt>${escape(keyLabel(k))}</dt><dd>${
        big ? fold(key, Array.isArray(v) ? `${v.length} items` : `${Object.keys(v).length} fields`, inner) : inner
      }</dd>`;
    })
    .join("")}</dl>`;
};

class AreaOccupancyPanel extends HTMLElement {
  constructor() {
    super();
    // The timeline's sheet before the fallback, which stays last.
    this.attachShadow({ mode: "open" }).adoptedStyleSheets = [
      ...panelStyles.slice(0, -1),
      timelineStyle,
      accuracyStyle,
      tagsStyle,
      neighbourStyle,
      overviewStyle,
      healthStyle,
      areaViewStyle,
      ...panelStyles.slice(-1),
    ];
    this._hass = null;
    this._narrow = false;
    this._tab = "overview";
    this._data = null;
    this._error = null;
    this._unsubscribe = null;
    this._subscribing = false;
    this._areaName = null;
    // Which of the Area tab's sections is on show, whatever the room (#1023).
    this._section = "timeline";
    this._detail = null;
    this._detailError = null;
    this._detailFetchedAt = 0;
    this._detailLoading = false;
    this._detailRefetch = false;
    // The tracker card's backfill: the area it runs for, and its outcome.
    this._backfillState = { running: null, area: null, result: null, error: null };
    // Sections the user opened (expansion panels and nested folds, by key),
    // so the refresh every few seconds doesn't close them again.
    this._open = new Set();
    // The floor plan: its rooms and saved layout, and whether rooms are
    // being arranged. `saveError`: the last save failed (the plan shows
    // where the rooms were moved to regardless).
    this._plan = { data: null, error: null, loading: false, editing: false, saveError: null };
    this._insights = {
      accuracy: { data: null, error: null, at: 0, tried: 0, loading: false },
      health: { data: null, error: null, at: 0, tried: 0, loading: false },
    };
    this._range = DEFAULT_RANGE;
    try {
      const saved = localStorage.getItem(RANGE_STORAGE_KEY);
      if (RANGES.some((r) => r.key === saved)) this._range = saved;
    } catch { /* storage blocked: the default range */ }
    // History for the area tab's timeline: `key` is "<area>|<range>".
    this._timeline = { key: null, history: null, error: null, tried: 0, loading: false };
    this._home = { data: null, error: null, tried: 0, loading: false };
    // The neighbouring rooms' history under an area's timeline (#838).
    this._neighbours = new NeighbourHistory(TIMELINE_REFRESH_MS);
    // Where the timeline's window ends (epoch ms), or null for live (now).
    this._timelineEnd = null;
    this._timelineModel = null;
    this._hoverAt = null;
    // The area's tags in the timeline's window (#773), and the activities
    // a tag may carry there; `key` is "<area id>|<start>|<end>".
    this._tags = { key: null, list: [], listArea: null, listFrom: null, listTo: null, activities: [], suggestions: [], error: null };
    this._prompts = { area: null, list: [], error: null, answerError: null, busy: false, open: false, at: 0 };
    this._promptSummary = { data: null, error: null, loading: false, tried: 0, again: false };
    this._promptsGen = 0;
    // A drag across the graph selecting a period to tag: { from, to } (ms).
    this._drag = null;
    this._tagEditor = null;
    // Series turned on or off in the timeline's key, by entity id.
    this._seriesChoices = {};
    try {
      const saved = JSON.parse(localStorage.getItem(SERIES_STORAGE_KEY) || "{}");
      if (saved && typeof saved === "object") this._seriesChoices = saved;
    } catch { /* storage blocked or unreadable: the defaults */ }
    this._renderFrame();
  }

  // --- Properties Home Assistant sets ---

  set hass(hass) {
    this._hass = hass;
    if (this.isConnected) this._subscribe();
    this._updateLiveProperties();
    // The guide's walk test shows states as they change.
    if (this._sheet?.localName === "aod-bermuda-guide") this._sheet.hass = hass;
  }

  get hass() {
    return this._hass;
  }

  set narrow(value) {
    const changed = this._narrow !== Boolean(value);
    this._narrow = Boolean(value);
    this.toggleAttribute("narrow", this._narrow);
    this._appBar?.toggleAttribute("narrow", this._narrow);
    // The timeline's time axis spaces its labels by width.
    if (changed && this._tab === "area") this._renderContent();
  }

  get narrow() {
    return this._narrow;
  }

  /** `config` is what the server registered the page with. */
  set panel(panel) {
    const installed = Boolean(panel?.config?.bermuda);
    if (installed === this._bermuda) return;
    this._bermuda = installed;
    if (this._plan?.data) this._plan.data.bermuda = installed;
    if (this._data) this._renderContent();
  }

  set route(_value) {}

  connectedCallback() {
    this._subscribe();
    // A tablet woken up shows the plan as it is now.
    this._onVisible = () => document.visibilityState === "visible" && this._refreshPlan();
    globalThis.document?.addEventListener?.("visibilitychange", this._onVisible);
    this._onEscape = (event) => this._escapeHelp(event);
    globalThis.addEventListener?.("keydown", this._onEscape);
    this._onResize = () => this._tab === "area" && fitArea(this._pageTabs, this._content);
    globalThis.addEventListener?.("resize", this._onResize);
  }

  disconnectedCallback() {
    globalThis.document?.removeEventListener?.("visibilitychange", this._onVisible);
    globalThis.removeEventListener?.("keydown", this._onEscape);
    globalThis.removeEventListener?.("resize", this._onResize);
    const unsubscribe = this._unsubscribe;
    this._unsubscribe = null;
    if (unsubscribe) {
      Promise.resolve(unsubscribe()).catch(() => {});
    }
    // Waits for the connection to come back (#961).
    for (const stop of [...(this._reconnects?.values() ?? [])]) stop();
  }

  /**
   * Run `fn` once the connection is back: one waiting per `key`, and none for
   * a page already left (#961). A Connection takes no listener options, so
   * it is removed by hand.
   */
  _onReconnect(key, fn) {
    if (this.isConnected === false) return;
    const connection = this._hass.connection;
    const waiting = (this._reconnects ??= new Map());
    waiting.get(key)?.();
    const stop = () => {
      connection.removeEventListener("ready", ready);
      waiting.delete(key);
    };
    const ready = () => {
      stop();
      fn();
    };
    waiting.set(key, stop);
    connection.addEventListener("ready", ready);
  }

  // --- Data ---

  async _subscribe() {
    if (!this._hass || this._unsubscribe || this._subscribing) return;
    // Refused (the integration reloading, or failed): every state change in
    // the home comes through here, so don't ask again at once.
    if (Date.now() - (this._subscribeFailedAt ?? 0) < SUBSCRIBE_RETRY_MS) return;
    this._subscribing = true;
    try {
      const unsubscribe = await this._hass.connection.subscribeMessage(
        (data) => this._onOverview(data),
        { type: OVERVIEW }
      );
      if (!this.isConnected) {
        // Left the page while subscribing: disconnectedCallback had nothing
        // to cancel, so cancel now rather than render pushes off-screen (#885).
        Promise.resolve(unsubscribe()).catch(() => {});
        return;
      }
      this._unsubscribe = unsubscribe;
    } catch (err) {
      this._subscribeFailedAt = Date.now();
      this._error = errorText(err);
      this._renderContent();
    } finally {
      this._subscribing = false;
    }
  }

  _onOverview(data) {
    // Saved since the plan was fetched (by anyone), or due anyway.
    const plan = this._plan;
    const saved = plan.savedAs !== undefined && data.plan_revision !== plan.savedAs;
    plan.savedAs = data.plan_revision;
    if (saved || plan.stale || Date.now() - plan.fetchedAt >= INSIGHT_REFRESH_MS) this._refreshPlan();
    this._data = data;
    this._error = data.error || null;
    const names = (data.areas || []).map((a) => a.area_name);
    if (!names.includes(this._areaName)) this._areaName = names[0] ?? null;
    this._renderContent();
    if (this._tab === "overview") {
      this._fetchHome();
      this._fetchTimeline();
      // The summary's accuracy figure, and its moments to check.
      this._fetchInsight("accuracy");
      this._fetchPromptSummary();
    }
    if (this._tab === "area") this._fetchArea();
    if (this._tab in INSIGHTS) this._fetchInsight(this._tab);
  }

  async _fetchInsight(name, force = false) {
    if (!this._hass) return;
    // Opening the tab (force) always tries.
    await fetchInto(this._insights[name], () => this._hass.callWS({ type: INSIGHTS[name] }), {
      force,
      every: INSIGHT_REFRESH_MS,
      done: () => {
        if (this._tab === name || (name === "accuracy" && this._tab === "overview")) this._renderContent();
      },
    });
  }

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
  }

  /** Moments to check per area name, from the summary (empty until it loads). */
  _toCheck() {
    return new Map((this._promptSummary.data?.areas || []).map((a) => [a.area_name, Number(a.count) || 0]));
  }

  async _fetchArea(force = false) {
    if (!this._hass || !this._areaName) return;
    if (this._detailLoading) {
      // A forced refresh (after a backfill) runs once the pending one lands,
      // which may have read the old state.
      if (force) this._detailRefetch = true;
      return;
    }
    const fresh = Date.now() - this._detailFetchedAt < AREA_REFRESH_MS;
    if (!force && fresh && this._detail?.area_name === this._areaName) return;
    this._detailLoading = true;
    const requested = this._areaName;
    try {
      const detail = await this._hass.callWS({ type: AREA, area_name: requested });
      if (requested === this._areaName) {
        this._detail = detail;
        this._detailError = null;
        this._detailFetchedAt = Date.now();
      }
    } catch (err) {
      if (requested === this._areaName) this._detailError = errorText(err);
    } finally {
      this._detailLoading = false;
    }
    // Asked again meanwhile, or the reply is for a room no longer on show.
    if (this._detailRefetch || requested !== this._areaName) {
      this._detailRefetch = false;
      this._fetchArea(true);
      return;
    }
    if (this._tab === "area") this._renderContent();
    this._fetchTimeline();
  }

  /** The home's entities and its areas' (`area_occupancy/home`), for the overview's timeline. */
  async _fetchHome(force = false) {
    const state = this._home;
    if (!this._hass) return;
    await fetchInto(state, () => this._hass.callWS({ type: HOME }), {
      force,
      // With nothing to show yet, don't hold back.
      every: state.data ? INSIGHT_REFRESH_MS : 0,
      done: () => {
        if (this._tab === "overview") this._renderContent();
        this._fetchTimeline();
      },
    });
  }

  /**
   * What the current tab's timeline draws, as the timeline module's "detail":
   * on the area tab the area's sensors; on the overview the whole home, with
   * one band per room while it was occupied and, hidden until chosen, one
   * line per room's probability in the same colour. Null while loading.
   */
  _timelineSource() {
    if (this._tab === "area") {
      const detail = this._detail?.area_name === this._areaName ? this._detail : null;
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
  }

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
  }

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
  }

  /**
   * Where a graph whose latest refresh failed stops (ms): its last good
   * fetch, rather than carrying those states on as if current. Else null.
   */
  _staleAt(source) {
    const state = this._timeline;
    const current = state.key === this._timelineKey(source);
    return current && state.history && state.error && state.at ? state.at : null;
  }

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
  }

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
  }

  /** The window the area's timeline shows, as [start, end] in ms. */
  _tagWindow() {
    const end = this._timelineEnd ?? Date.now();
    return [windowStart(this._range, end), end];
  }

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
  }

  /**
   * Put a dialog up, one at a time, with the page behind it out of reach (so
   * Tab stays in it). `back` puts the focus back once it closes.
   */
  _showModal(el, back) {
    this._sheet = el;
    this._sheetBack = back;
    this.shadowRoot.append(el);
    this._appBar.inert = true;
  }

  /** Take `el` down, if it is still the one up: a late reply's may not be. */
  _closeModal(el, refocus = true) {
    if (el !== this._sheet) return;
    el.remove();
    this._sheet = null;
    this._appBar.inert = false;
    if (refocus) this._sheetBack?.();
  }

  /** A refresh has redrawn the card while a dialog was up: find the button again. */
  _refocus(selector) {
    this._focusTarget(this._body, selector)?.focus();
  }

  /** Open the settings sheet for the area on show. */
  _openSettings() {
    const detail = this._detail?.area_name === this._areaName ? this._detail : null;
    if (!detail?.settings || this._sheet?.isConnected) return;
    // A fresh element each time, so a late reply can't touch a later one.
    const sheet = document.createElement("aod-area-settings");
    sheet.addEventListener("settings-close", () => this._closeModal(sheet));
    sheet.addEventListener("settings-save", (e) => this._saveSettings(sheet, detail.area_id, e.detail));
    this._showModal(sheet, () => this._refocus("[data-settings]"));
    sheet.open(detail.area_name, detail.settings);
  }

  /** Save through the same validated writer automations use. */
  async _saveSettings(sheet, areaId, changes) {
    try {
      await this._hass.callService("area_occupancy", "set_area_option", {
        area_id: areaId,
        ...changes,
      });
    } catch (err) {
      if (sheet.isConnected) sheet.fail(errorText(err));
      return;
    }
    this._closeModal(sheet);
    this._fetchArea(true);
  }

  /**
   * A one-click "Use 71%" for a suggested threshold (#824), for admins: the
   * Health and Accuracy tabs suggest one, and a suggestion with no way to
   * take it reads as a problem nobody can fix.
   */
  _thresholdButton(areaId, suggested) {
    if (!this._hass?.user?.is_admin || !areaId || suggested === null || suggested === undefined) return "";
    const value = percent(suggested);
    const busy = this._thresholdBusy === areaId;
    return `<ha-button size="small" appearance="filled" data-set-threshold="${escape(areaId)}" data-value="${value}"${busy ? " disabled" : ""}>Use ${value}%</ha-button>`;
  }

  /** Why the last "Use N%" failed, if it did. */
  _thresholdNotice() {
    return this._thresholdError
      ? `<ha-alert alert-type="warning" title="Couldn't change the threshold">${escape(this._thresholdError)}</ha-alert>`
      : "";
  }

  /** Set an area's threshold through the same validated writer automations use. */
  async _setThreshold(areaId, value) {
    if (this._thresholdBusy) return;
    const held = this.shadowRoot?.activeElement?.dataset?.setThreshold === areaId;
    this._thresholdBusy = areaId;
    this._thresholdError = null;
    this._renderContent();
    try {
      await this._hass.callService("area_occupancy", "set_area_option", { area_id: areaId, threshold: Number(value) });
    } catch (err) {
      this._thresholdError = errorText(err);
    }
    this._thresholdBusy = null;
    for (const name of Object.keys(INSIGHTS)) {
      // One in flight may have read the old threshold: again once it lands.
      const state = this._insights?.[name];
      if (state?.loading) state.again = true;
      else this._fetchInsight(name, true);
    }
    // Refused: back to the button that asked, unless the focus has moved on.
    const on = held ? this.shadowRoot.activeElement : null;
    if (held && this._thresholdError && !this._focusLeft() && (!on || on.dataset?.accToggle === `acc-${areaId}`)) {
      this._focusNext = `[data-set-threshold="${CSS.escape(areaId)}"]`;
    }
    this._renderContent();
  }

  /** Open the sensors and neighbouring rooms of the area on show. */
  _openSetup() {
    const detail = this._detail?.area_name === this._areaName ? this._detail : null;
    if (!detail?.settings) return;
    const area = { area_id: detail.area_id };
    this._openSheet("aod-area-setup", "[data-setup]", {
      load: { type: SETUP, ...area },
      save: { type: SETUP_SAVE, ...area },
      show: (sheet, setup) => sheet.open(detail.area_name, setup, this._hass),
      saved: () => this._fetchArea(true),
    });
  }

  /** Open the people and home-wide settings. */
  _openHouse() {
    this._openSheet("aod-house-setup", "[data-house]", {
      load: { type: HOUSE },
      save: { type: HOUSE_SAVE },
      show: (sheet, setup) => sheet.open({ ...setup, bermuda: this._bermuda }, this._hass),
      saved: () => this._fetchHome(true),
    });
  }

  /**
   * The step-by-step Bermuda setup (#1109). Closing it goes back to
   * ``opener``: the button it was opened from, or the device tray.
   */
  _openBermuda(opener = "[data-house]", step = "") {
    if (this._sheet?.isConnected) return;
    const guide = document.createElement("aod-bermuda-guide");
    guide.addEventListener("setup-close", () => {
      this._closeModal(guide);
      // Its ticks may have been saved.
      this._fetchHome(true);
      this._refreshPlan();
      // Its distance sensors row is looked at again 2 s after they come on.
      if (this._tab === "health") setTimeout(() => this._tab === "health" && this._fetchInsight("health", true), 3000);
    });
    guide.addEventListener("setup-place", () => {
      this._closeModal(guide, false);
      this._showPlan();
    });
    this._showModal(guide, typeof opener === "string" ? () => this._refocus(opener) : () => opener.focusBermuda());
    guide.focusDialog();
    guide.open(this._hass, step);
  }

  /** Go to the floor plan, with **Place devices** open. */
  async _showPlan() {
    this._showTab("plan");
    await this._fetchPlan();
    const state = this._plan;
    if (state.devices || !state.data) return;
    state.outlines = false;
    await this._toggleOutlines("devices");
  }

  /** Open auto setup: what Home Assistant's areas suggest adding. */
  _openAuto() {
    this._openSheet("aod-auto-setup", "[data-auto]", {
      load: { type: DISCOVER },
      save: (plan, wanted) =>
        this._applyAuto(plan, wanted).catch((err) => {
          // Cancelled on the way: the rooms already made still have to show.
          if (wanted()) throw err;
        }),
      show: async (sheet, found) => {
        // Purposes come with an area's own setup; any configured one lists them.
        const first = this._data?.areas?.[0];
        const setup = first
          ? await this._hass.callWS({ type: SETUP, area_id: first.area_id })
          : { purposes: [] };
        sheet.open(found, this._hass, setup.purposes);
      },
      saved: () => this._fetchHome(true),
    });
  }

  /**
   * Create the ticked rooms, then add the ticked sensors to their areas. Stops
   * once no longer `wanted`: cancelling the sheet cancels what isn't saved yet.
   */
  async _applyAuto({ areas, additions }, wanted = () => true) {
    for (const area of areas) {
      if (!wanted()) return;
      await this._callWhenLoaded({ type: AREA_CREATE, ...area }, wanted);
    }
    const byArea = new Map();
    for (const a of additions) {
      if (!byArea.has(a.area_id)) byArea.set(a.area_id, []);
      byArea.get(a.area_id).push(a);
    }
    for (const [areaId, list] of byArea) {
      if (!wanted()) return;
      const setup = await this._callWhenLoaded({ type: SETUP, area_id: areaId }, wanted);
      const sensors = {};
      for (const a of list) {
        const field = setup.fields.find((f) => f.key === a.field);
        sensors[a.field] ??= [...field.selected];
        if (!sensors[a.field].includes(a.entity_id)) sensors[a.field].push(a.entity_id);
      }
      if (!wanted()) return;
      await this._callWhenLoaded({ type: SETUP_SAVE, area_id: areaId, sensors }, wanted);
    }
  }

  /**
   * A save that reloads the integration briefly leaves it not loaded: wait,
   * for as long as it's still ``wanted`` (a cancelled save must not go through).
   */
  async _callWhenLoaded(message, wanted = () => true) {
    for (let tries = 0; ; tries++) {
      try {
        return await this._hass.callWS(message);
      } catch (err) {
        if (err?.code !== "not_loaded" || tries >= 10) throw err;
        await new Promise((resolve) => setTimeout(resolve, 1500));
        if (!wanted()) throw err;
      }
    }
  }

  /** A modal sheet that loads over the websocket and saves its changes back. */
  async _openSheet(tag, opener, { load, save, show, saved }) {
    if (this._sheet?.isConnected) return;
    // A fresh element each time, so a late reply can't touch a later one.
    const sheet = document.createElement(tag);
    const close = () => this._closeModal(sheet);
    sheet.addEventListener("setup-close", close);
    sheet.addEventListener("setup-save", async (e) => {
      try {
        const wanted = () => sheet.isConnected;
        if (typeof save === "function") await save(e.detail, wanted);
        else await this._callWhenLoaded({ ...save, ...e.detail }, wanted);
      } catch (err) {
        if (sheet.isConnected) sheet.fail(errorText(err));
        return;
      }
      if (sheet.isConnected) close();
      saved();
    });
    sheet.addEventListener("setup-bermuda", () => {
      close();
      this._openBermuda(opener);
    });
    this._showModal(sheet, () => this._refocus(opener));
    sheet.focusDialog();
    try {
      const data = await this._hass.callWS(load);
      if (sheet.isConnected) await show(sheet, data);
    } catch (err) {
      if (sheet.isConnected) sheet.fail(errorText(err));
    }
  }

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
  }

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
  }

  /** Where a tag's ends may snap: AOD's detected changes and the other tags' edges. */
  _snapPoints(excludeId = null) {
    const areaId = this._timelineSource()?.detail?.area_id;
    if (!areaId || areaId !== this._tags.listArea) return [];
    const suggestions = areaId === this._tags.suggestionsArea ? this._tags.suggestions : [];
    return snapPoints(this._tags.list, suggestions, excludeId);
  }

  /** The time under a drag, snapped to a nearby change unless Alt is held. */
  _dragAt(t, event) {
    const model = this._timelineModel;
    if (event.altKey || !model || !this._drag) return { t, point: null };
    const point = nearestPoint(t, this._drag.points, SNAP_FRACTION * (model.end - model.start));
    return point ? { t: point.t, point } : { t, point: null };
  }

  async _saveTag(editor, payload) {
    try {
      await this._hass.callWS({ type: TAGS_SAVE, area_id: editor.dataset.areaId, ...payload });
    } catch (err) {
      if (editor.isConnected) editor.fail(errorText(err));
      return;
    }
    this._closeModal(editor);
    this._fetchTags(true);
  }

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
        await this._hass.callWS({
          type: TAGS_SAVE,
          area_id: areaId,
          start: s.start,
          end: s.end,
          occupied: s.occupied,
          activities: s.activities || [],
          source: "accepted",
        });
      } catch (_err) {
        failed += 1; // overlaps a tag saved meanwhile: left as a suggestion
      }
    }
    this._acceptingAll = false;
    await this._fetchTags(true);
    if (failed) {
      this._tags.error = `${failed} suggestion${failed === 1 ? "" : "s"} could not be accepted`;
      this._renderContent();
    }
  }

  async _deleteTag(editor, tagId) {
    try {
      await this._hass.callWS({ type: TAGS_DELETE, area_id: editor.dataset.areaId, tag_id: tagId });
    } catch (err) {
      if (editor.isConnected) editor.fail(errorText(err));
      return;
    }
    this._closeModal(editor);
    this._fetchTags(true);
  }

  /** The time (ms) under a pointer event on the plot, or null. */
  _timeAt(event) {
    const layer = event.target.closest?.(TIME_LAYERS);
    const model = this._timelineModel;
    if (!layer || !model) return null;
    const box = layer.getBoundingClientRect();
    let frac = (event.clientX - box.left) / box.width;
    if (getComputedStyle(layer).direction === "rtl") frac = 1 - frac;
    return model.start + Math.min(1, Math.max(0, frac)) * (model.end - model.start);
  }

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
  }

  // --- Rendering ---

  _renderFrame() {
    this.shadowRoot.innerHTML = `
      <ha-top-app-bar-fixed>
        <ha-tab-group slot="title" class="page-tabs">
          <ha-tab-group-tab slot="nav" panel="overview" active>Overview</ha-tab-group-tab>
          <ha-tab-group-tab slot="nav" panel="plan">Floor plan</ha-tab-group-tab>
          <ha-tab-group-tab slot="nav" panel="area">Area</ha-tab-group-tab>
          <ha-tab-group-tab slot="nav" panel="accuracy">Accuracy</ha-tab-group-tab>
          <ha-tab-group-tab slot="nav" panel="health">Health</ha-tab-group-tab>
        </ha-tab-group>
        <div class="content"><div class="body"></div></div>
      </ha-top-app-bar-fixed>`;
    this._appBar = this.shadowRoot.querySelector("ha-top-app-bar-fixed");
    this._pageTabs = this.shadowRoot.querySelector(".page-tabs");
    this._content = this.shadowRoot.querySelector(".content");
    // A change of width (the sidebar, a turned tablet) can cut a tile's name,
    // and moves the moment pointed at on a timeline.
    const refit = () => {
      fitTiles(this._content);
      this._applyHover();
    };
    if (globalThis.ResizeObserver) new ResizeObserver(refit).observe(this._content);
    // What a refresh redraws; the area tabs sit beside it and stay put.
    this._body = this._content.querySelector(".body");
    this._areaPicker = null;
    this._pageTabs.addEventListener("wa-tab-show", (event) =>
      this._showTab(event.detail?.name)
    );
    // Ahead of the handlers below, one of which may ask for the prompts anew.
    for (const type of ["wheel", "pointerdown", "keydown"]) {
      this._content.addEventListener(type, () => (this._toPrompts = 0), { passive: true });
    }
    // So do focus moving, and the section scrolled by anything but us (a
    // screen reader, a scrollbar): scroll events don't bubble, hence capture.
    this._content.addEventListener("focusin", () => (this._toPrompts = 0));
    this._content.addEventListener(
      "scroll",
      (event) => {
        const at = event.target.matches?.(".area-section") ? event.target.scrollTop : null;
        if (at !== null && Math.abs(at - this._revealedAt) > 1) this._toPrompts = 0;
      },
      { capture: true, passive: true }
    );
    this._content.addEventListener("click", (event) => this._onClick(event));
    // From the tray, whose buttons are out of reach of the handler above.
    this._content.addEventListener("aod-bermuda", (event) => this._openBermuda(event.composedPath()[0]));
    // On the whole page, ahead of the tabs: a click there closes a help too.
    this.shadowRoot.addEventListener?.("click", (event) => this._closeHelp(event), true);
    // So does focus moving on from inside it. Its own text takes no focus
    // (and may hand it to what holds the help), and a redraw moves it nowhere.
    this.shadowRoot.addEventListener?.("focusout", (event) => {
      const help = event.target.closest?.("details.help[open]");
      const to = event.relatedTarget;
      if (help && to && !help.contains(to) && !to.contains?.(help)) this._shutHelp(help);
    });
    // Tab past the last control leaves for nowhere, which says nothing above.
    this.shadowRoot.addEventListener?.("keydown", (event) => {
      const help = event.key === "Tab" && event.target.closest?.("details.help[open]");
      if (help) setTimeout(() => help.contains(this.shadowRoot.activeElement) || this._shutHelp(help));
    });
    // Remember what is open: HA's expansion panels say so with
    // expanded-changed; <details> with toggle, which doesn't bubble.
    const remember = (key, open) => {
      if (!key) return;
      if (open) this._open.add(key);
      else this._open.delete(key);
    };
    this._content.addEventListener("expanded-changed", (event) => {
      const panel = event.target.closest?.("ha-expansion-panel[data-key]");
      if (panel) remember(panel.dataset.key, Boolean(event.detail?.expanded));
    });
    this._content.addEventListener(
      "toggle",
      (event) => {
        if (event.target.matches?.("details[data-key]")) remember(event.target.dataset.key, event.target.open);
      },
      true
    );
    // The timeline's date field sits outside the content, so the refreshes
    // that redraw the content never close its picker.
    this._dateProxy = document.createElement("input");
    this._dateProxy.type = "date";
    this._dateProxy.className = "date-proxy";
    this._dateProxy.tabIndex = -1;
    this._dateProxy.setAttribute("aria-label", "Show a day");
    this._dateProxy.addEventListener("change", () => {
      this._dateProxy.classList.remove("typed");
      this._pickDate(this._dateProxy.value);
    });
    this._dateProxy.addEventListener("blur", () => this._dateProxy.classList.remove("typed"));
    this.shadowRoot.append(this._dateProxy);
    this._content.addEventListener("pointermove", (event) => this._onPointer(event));
    // Dragging across an area's graph (mouse or pen) selects a period to tag;
    // touch keeps its sideways reading, and uses the Tag a period button.
    this._content.addEventListener("pointerdown", (event) => {
      // Where a finger landed: the browser moves a tap, but not this, onto a button.
      this._tapAt = event.pointerType === "touch" ? { x: event.clientX, y: event.clientY } : null;
      if (event.pointerType === "touch" || event.button !== 0) return;
      if (!this._timelineSource()?.detail?.area_id || this._tab !== "area") return;
      const t = this._timeAt(event);
      if (t === null) return;
      this._drag = { from: t, to: t, fromPoint: null, toPoint: null, points: this._snapPoints() };
      const at = this._dragAt(t, event);
      Object.assign(this._drag, { from: at.t, to: at.t, fromPoint: at.point });
      event.target.closest(TIME_LAYERS)?.setPointerCapture?.(event.pointerId);
      event.preventDefault();
    });
    this._content.addEventListener("pointerup", (event) => {
      if (!this._drag) return;
      const { from, to, fromPoint, toPoint } = this._drag;
      this._drag = null;
      this._applyDrag();
      const model = this._timelineModel;
      if (!model || Math.abs(to - from) < MIN_DRAG * (model.end - model.start)) return;
      const [early, earlyPoint, late, latePoint] =
        from <= to ? [from, fromPoint, to, toPoint] : [to, toPoint, from, fromPoint];
      // A snapped end keeps the change's exact time (a start at or after it,
      // an end at or before it); a free one rounds to the minute (to the
      // second on a window of an hour or less, #841), unless that would
      // cross the snapped end (then it keeps its raw time).
      const grain = model.end - model.start <= 3600e3 ? 1e3 : 60e3;
      let start = earlyPoint ? earlyPoint.ceil : Math.round(early / grain) * grain;
      let end = Math.min(Date.now(), latePoint ? latePoint.floor : Math.round(late / grain) * grain);
      if (end < start) {
        if (earlyPoint && !latePoint) end = Math.min(Date.now(), late);
        else if (latePoint && !earlyPoint) start = early;
      }
      if (end < start) return;
      this._openTagEditor({ start, end, occupied: true });
    });
    // Double-clicking the graph zooms in one step around that moment (#788).
    this._content.addEventListener("dblclick", (event) => {
      if (this._tab !== "area" && this._tab !== "overview") return;
      const t = this._timeAt(event);
      const shorter = zoomInRange(this._range);
      if (t === null || !shorter) return;
      event.preventDefault();
      this._zoomTo(shorter, t);
    });
    this._content.addEventListener("pointercancel", () => {
      this._drag = null;
      this._applyDrag();
    });
    this._content.addEventListener("pointerleave", (event) => this._onPointer(event));
    // Hovering (or focusing) a key entry picks its series out of the graph.
    const keyFocus = (event) => {
      const key = event.target.closest?.("button[data-series-toggle][aria-pressed='true']");
      // A tap on a key or a strip's name is a toggle, not a hover to keep the graph dimmed.
      if (key && (event.pointerType === "touch" || (event.type === "focusin" && !key.matches(":focus-visible")))) return;
      this._focusSeries(key ? key.dataset.seriesIndex : null);
    };
    // Hovering (or focusing) a "Was this right?" row marks its moment on the tag band.
    const promptLink = (event) => {
      const row = event.type === "pointerout" || event.type === "focusout"
        ? null
        : event.target.closest?.(".prompt[data-start]");
      this._linkPrompt(row ? [Date.parse(row.dataset.start), Date.parse(row.dataset.end)] : null);
    };
    this._content.addEventListener("pointerover", keyFocus);
    this._content.addEventListener("pointerover", promptLink);
    this._content.addEventListener("pointerout", promptLink);
    this._content.addEventListener("focusin", keyFocus);
    this._content.addEventListener("focusin", promptLink);
    this._content.addEventListener("focusout", promptLink);
    this._content.addEventListener("focusout", () => this._focusSeries(null));
    this._content.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") this._onClick(event);
    });
    // The Area tab's section tabs: arrows, Home and End move and select.
    this._content.addEventListener("keydown", (event) => {
      const tab = event.target.closest?.("[role=tab][data-section]");
      if (!tab) return;
      const rtl = getComputedStyle(tab).direction === "rtl";
      const section = sectionFromKey(event.key, tab.dataset.section, rtl);
      if (!section) return;
      event.preventDefault();
      this._showSection(section);
      this._content.querySelector(`[data-section="${section}"]`)?.focus();
    });
    // The floor plan: a room opens its area; a moved room is saved.
    this._content.addEventListener("area-select", (event) => {
      const name = event.detail?.area_name;
      if (!name) return;
      this._selectArea(name);
      this._showTab("area");
    });
    this._content.addEventListener("rooms-changed", (event) => {
      this._savePlan(event.detail?.rooms ?? {}, event.detail?.measured ?? []);
      // A room moved under the question: it counts again, in place.
      const says = this._plan.asking && this._content.querySelector("#plan-ask-says");
      if (says) says.textContent = this._arrangeQuestion(this._arrangeLosses());
    });
    this._content.addEventListener("keydown", (event) => {
      if (event.key !== "Escape" || !this._plan.asking || this._tab !== "plan" || event.defaultPrevented) return;
      event.preventDefault();
      this._askArrange(false);
    });
    this._content.addEventListener("picture-change", (event) => this._changePlan(event.detail.send, event.detail.seq));
    this._content.addEventListener("outline-save", (event) => this._saveOutline(event.detail ?? {}));
    this._content.addEventListener("opening-save", (event) => this._saveOpening(event.detail ?? {}));
    this._content.addEventListener("opening-delete", (event) => this._deleteOpening(event.detail ?? {}));
    this._content.addEventListener("room-delete", (event) => this._deleteRoom(event.detail ?? {}));
    this._content.addEventListener("floor-resketch", (event) => this._resketchFloor(event.detail ?? {}));
    this._content.addEventListener("plan-device", (event) => onPlanDevice(this, event.detail ?? {}));
    this._content.addEventListener("osm-move", () => this._planElement()?.moveOutline());
    this._content.addEventListener("outline-move", (event) => this._moveOsmOutline(event.detail ?? {}));
    this._content.addEventListener("osm-changed", () => {
      this._plan.revision = (this._plan.revision ?? 0) + 1;
      this._fetchPlan();
    });
    this._content.addEventListener("wa-tab-show", (event) => {
      if (!event.target.classList.contains("area-picker")) return;
      this._selectArea(event.detail?.name);
    });
    this._renderContent();
  }

  _showTab(name) {
    if (!name || name === this._tab) return;
    this._tab = name;
    this._toPrompts = 0; // moved on; the Overview's link asks again after this
    for (const tab of this._pageTabs.querySelectorAll("ha-tab-group-tab")) {
      tab.toggleAttribute("active", tab.getAttribute("panel") === name);
    }
    this._hoverAt = null;
    this._renderContent();
    if (name === "overview") {
      this._fetchHome();
      this._fetchInsight("accuracy");
      this._fetchPromptSummary();
    }
    if (name === "area") this._fetchArea(true);
    if (name === "plan") this._fetchPlan();
    if (name in INSIGHTS) this._fetchInsight(name, true);
    // Each tab's timeline has its own history; fetch it if it is ready to.
    if (name === "overview" || name === "area") this._fetchTimeline();
  }

  /**
   * The section for a link on Health: a row of the room tracker's problems, or
   * a room's name over its issues (its sensors', else wherever it was).
   */
  _healthSection(link) {
    if (link.tagName === "LI") return "tracker";
    const area = this._insights.health.data?.areas?.find((a) => a.area_name === link.dataset.area);
    return area?.issues?.some((issue) => issue.entity_id) ? "sensors" : this._section;
  }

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
  }

  _showSection(section) {
    if (section === this._section) return;
    this._section = section;
    this._hoverAt = null;
    this._renderContent();
    // Its history may be older than the graph would take on its own.
    if (section === "timeline") this._fetchTimeline();
  }

  _selectArea(name) {
    if (!name || name === this._areaName) return;
    this._areaName = name;
    this._detail = null;
    this._detailError = null;
    this._renderContent();
    this._fetchArea(true);
  }

  /**
   * The area tab's row of areas. One element for as long as the areas are the
   * same: rebuilding it on every refresh threw away how far it was scrolled,
   * so a sideways swipe on a phone sprang back (#800).
   */
  _syncAreaPicker(show) {
    if (!show) {
      this._areaPicker?.remove();
      this._areaPicker = null;
      return;
    }
    const names = (this._data?.areas ?? []).map((a) => a.area_name);
    const key = JSON.stringify(names);
    if (this._areaPicker?.dataset.key !== key) {
      this._areaPicker?.remove();
      const picker = document.createElement("ha-tab-group");
      picker.className = "area-picker";
      picker.dataset.key = key;
      picker.innerHTML = names
        .map(
          (name) =>
            `<ha-tab-group-tab slot="nav" panel="${escape(name)}">${escape(name)}</ha-tab-group-tab>`
        )
        .join("");
      this._areaPicker = picker;
      this._content.prepend(picker);
    }
    for (const tab of this._areaPicker.querySelectorAll("ha-tab-group-tab")) {
      tab.toggleAttribute("active", tab.getAttribute("panel") === this._areaName);
    }
  }

  _renderContent() {
    const content = this._content;
    if (!content) return;
    // The floor plan keeps its element across refreshes, so a drag, the
    // focus and a running pulse survive: only its data is handed on.
    const notice = this._renderNotice();
    const current = this._tab === "plan" && !notice ? this._planElement() : null;
    // Editing shapes, a refetched plan goes to the element in place, so a
    // drag under way, the selection and the focus all carry on. A card that
    // should change waits until nothing is being dragged or typed.
    const sameFrame = this._plan.frameKey === this._planFrameKey();
    const editingPlan = this._plan.outlines || this._plan.devices;
    if (current && this._plan.data && (current.plan === this._plan.data || sameFrame || (editingPlan && current.busy))) {
      current.areas = this._data?.areas ?? [];
      if (current.plan !== this._plan.data) current.plan = this._plan.data;
      if (this._plan.outlines) this._plan.selection = current.selection;
      syncDevices(this);
      mountOutline(this);
      return;
    }
    const render = {
      plan: () => this._renderPlan(),
      area: () => this._renderArea(),
      accuracy: () => this._renderAccuracy(),
      health: () => this._renderHealth(),
    }[this._tab] ?? (() => this._renderOverview());
    holdFocus(this);
    // Redrawing replaces every control, so keyboard focus would fall back to
    // the page: note which control had it and give it to its replacement.
    const focused = this._focusNext ?? this._focusedControl();
    this._focusNext = null;
    // How closely the plan is looked at outlives the element, not the visit.
    // An element's own word goes, unzoomed (null) too.
    const shown = this._planElement();
    this._plan.zoomed = this._tab !== "plan" ? null : shown ? shown.zoomed : this._plan.zoomed;
    // The outline editor's selection, carried to the element that replaces it.
    const selection = this._plan.outlines ? (this._planElement()?.selection ?? this._plan.selection) : null;
    if (this._plan.outlines && this._planElement()) this._plan.selection = selection;
    // New cards lay out a frame later, so the page is briefly short and the
    // scroll would jump to the top (#800): hold its height until they have.
    content.style.minHeight = `${content.offsetHeight}px`;
    // The area's frame and scrollers stay; only what is in them is replaced.
    if (!notice && this._tab === "area" && this._body.querySelector?.(".area-section")) {
      updateArea(this._body, this._areaParts());
    } else {
      this._body.innerHTML = notice ?? render();
    }
    this._syncAreaPicker(!notice && this._tab === "area");
    requestAnimationFrame(() => requestAnimationFrame(() => {
      content.style.minHeight = "";
      // The room tabs have their height by now, and the new cards have laid
      // out, so their names can be measured too.
      if (this._tab === "area") fitArea(this._pageTabs, content);
      fitTiles(content);
    }));
    if (this._tab === "area") fitArea(this._pageTabs, content);
    const plan = this._planElement();
    if (plan) this._fillPlan(plan, selection);
    syncDevices(this);
    if (this._tab === "plan") mountOutline(this);
    this._updateLiveProperties();
    if (this._toPrompts) this._revealPrompts();
    // The timeline's SVG mirrors in a right-to-left layout (see timelineCss).
    // Read from the content, which is always rendered: a chart inside a
    // just-created ha-card has no style until the card renders its slot.
    const rtl = getComputedStyle(content).direction === "rtl";
    for (const chart of content.querySelectorAll(".timeline")) chart.toggleAttribute("rtl", rtl);
    if (focused) {
      // Next frame: a new ha-card renders its slot asynchronously, and its
      // children can't take focus until they are rendered.
      requestAnimationFrame(() => {
        if (this.shadowRoot.activeElement || this._focusLeft()) return; // focus moved on meanwhile
        let target = this._focusTarget(content, focused);
        // Accept all goes with the suggestions: the keyboard goes next door.
        if (focused.startsWith("[data-tag-accept-all") && (!target || target.disabled)) {
          target = content.querySelector("[data-tag-new]");
        }
        // A control the redraw disabled (› or Now on reaching the live
        // window) can't take focus: keep it in the same group instead.
        if (target?.disabled) {
          target = target.closest(".window-nav, .range-picker")?.querySelector("button:not(:disabled)");
        }
        // An expansion panel takes no focus itself: its header inside does.
        if (target?.matches?.("ha-expansion-panel")) target = target.shadowRoot?.querySelector("#summary");
        target?.focus({ preventScroll: true });
      });
    }
    // A re-render (every refresh) keeps the reading under the pointer, and
    // the period being dragged out.
    if (this._tab === "area" || this._tab === "overview") {
      this._applyHover();
      this._applyDrag();
      this._focusSeries(this._focusIndex ?? null);
    }
  }

  /** Whether something outside this page has the focus, such as HA's sidebar. */
  _focusLeft() {
    let active = document.activeElement;
    while (active && active !== this && active.shadowRoot?.activeElement) active = active.shadowRoot.activeElement;
    return Boolean(active && active !== this && active !== document.body);
  }

  /**
   * The control to give focus back to. "Use N%" is disabled while it applies
   * and gone once it has: its row's details button takes over.
   */
  _focusTarget(content, selector) {
    const target = content.querySelector(selector);
    // The guide's button goes from the plan once a device is ticked.
    if (selector === "[data-bermuda]") return target ?? content.querySelector(".plan-card");
    const area = selector.match(/^\[data-set-threshold="(.*)"\]$/)?.[1];
    if (area === undefined || (target && !target.disabled)) return target;
    return content.querySelector(`[data-acc-toggle="acc-${area}"]`) ?? target;
  }

  /** A selector for the content's focused control (by what it does), or null. */
  _focusedControl() {
    const el = this.shadowRoot.activeElement;
    if (!el || !this._content?.contains(el)) return null;
    if (el.hasAttribute("data-neighbour-suggestion")) {
      return `[data-neighbour-suggestion="${CSS.escape(el.dataset.neighbourSuggestion)}"][data-key="${CSS.escape(el.dataset.key)}"]`;
    }
    // The question redrawn as its count changed: back to the safe answer, or
    // with nothing left to lose, and so no question, to its button.
    if (el.closest?.(".plan-ask")) return '[data-plan-action="auto-keep"], [data-plan-action="auto"]';
    // A header is focused inside the panel, and found again by its key.
    if (el.matches?.("ha-expansion-panel[data-key]")) return `ha-expansion-panel[data-key="${CSS.escape(el.dataset.key)}"]`;
    if (el.matches?.(".prompt")) return `.prompt[data-start="${CSS.escape(el.dataset.start)}"]`;
    for (const attr of ["data-prompt-yes", "data-prompt-edit", "data-tag-id", "data-suggestion", "data-series-toggle", "data-series-group", "data-tab", "data-range", "data-nav", "data-pick-date", "data-area", "data-acc-toggle", "data-set-threshold", "data-more", "data-check-area", "data-prompts-toggle", "data-neighbour-area", "data-house", "data-auto", "data-bermuda"]) {
      if (el.hasAttribute(attr)) {
        const value = el.getAttribute(attr);
        return value ? `[${attr}="${CSS.escape(value)}"]` : `[${attr}]`;
      }
    }
    if (el.matches?.(".area-section")) return ".area-section";
    for (const attr of ["data-section", "data-settings", "data-setup", "data-backfill", "data-tag-new", "data-tag-accept-all"]) {
      if (el.hasAttribute(attr)) return `[${attr}="${CSS.escape(el.getAttribute(attr))}"]`;
    }
    // A details fold's summary, or a link inside one: found again by the
    // fold's stable key.
    const link = el.matches("a[href]");
    const fold = link || el.matches("summary") ? el.parentElement?.closest("details[data-key]") : null;
    if (fold) {
      const what = link ? ` a[href="${CSS.escape(el.getAttribute("href"))}"]` : " > summary";
      return `details[data-key="${CSS.escape(fold.dataset.key)}"]${what}`;
    }
    return null;
  }

  /** An insight tab's loading or error state, else null. */
  _insightNotice(name, title) {
    const state = this._insights[name];
    if (state.data) return null;
    if (state.error) {
      return `<ha-alert alert-type="error" title="${escape(title)}">${escape(state.error)}</ha-alert>`;
    }
    return `<div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>`;
  }

  /** A warning above cached results when the latest refresh failed, else "". */
  _staleNotice(name) {
    const state = this._insights[name];
    if (!state.data || !state.error) return "";
    const when = new Date(state.at).toLocaleTimeString(navigator.language || "en", {
      hour: "2-digit",
      minute: "2-digit",
    });
    return `
      <ha-alert alert-type="warning" title="Showing results from ${escape(when)}">
        The latest refresh failed: ${escape(state.error)}
      </ha-alert>`;
  }

  /** Error, loading or empty states shared by every tab, else null. */
  _renderNotice() {
    if (this._error && !this._data?.areas?.length) {
      return `
        <ha-alert alert-type="error" title="Could not load occupancy">
          ${escape(this._error)}
        </ha-alert>`;
    }
    if (!this._data) {
      return `<div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>`;
    }
    if (!(this._data.areas || []).length) {
      return `
        <div class="empty">
          <ha-icon icon="mdi:home-search-outline"></ha-icon>
          <h3 class="empty-title">No areas yet</h3>
          <p>Add an area in the integration's settings to see it here.</p>
        </div>`;
    }
    return null;
  }

  // --- Overview tab ---

  _renderOverview() {
    const areas = this._data.areas;
    const source = this._timelineSource();
    let timeline;
    if (source) {
      timeline = this._timelineCard(source, {
        title: "Home timeline",
        threshold: null,
        probabilityLabel: "Home",
        helpKey: "home-timeline",
        stripToggles: true,
        help: "One strip per room, shaded while it was occupied; the line is the likeliest room's chance. Select a room's name to hide or show it. Double-click the graph to zoom in.",
      });
    } else {
      const error = this._home.error;
      timeline = `
        <ha-card class="span-all timeline-card">
          <h2 class="card-header"><span>Home timeline</span></h2>
          <div class="card-content">${
            error
              ? `<ha-alert alert-type="error" title="Could not load the home">${escape(error)}</ha-alert>`
              : `<div class="loading"><ha-spinner size="small"></ha-spinner><span>Loading…</span></div>`
          }</div>
        </ha-card>`;
    }
    // Answers first (#824): the summary, then each area at a glance, then
    // the history for whoever wants to dig.
    return `
      <div class="cards home-summary">${this._homeSummary(areas)}</div>
      <section class="section">
        <h2 class="visually-hidden">Areas</h2>
        <div class="tiles">${areas.map((area) => this._areaTile(area)).join("")}</div>
      </section>
      <section class="section">
        <div class="cards home-timeline">${timeline}</div>
      </section>
      ${
        this._hass?.user?.is_admin
          ? `<div class="house-settings"><ha-button appearance="plain" data-house>People and house settings</ha-button><ha-button appearance="plain" data-auto>Auto setup</ha-button>${this._bermuda ? GUIDE_BUTTON : ""}</div>`
          : ""
      }`;
  }

  /**
   * The overview's first answer: what is occupied now, how often AOD has been
   * right, and how far it has got learning the home (#824).
   */
  _homeSummary(areas) {
    const total = areas.length;
    const occupied = areas.filter((a) => a.occupied).length;
    const insight = this._insights.accuracy;
    const scored = (insight.data?.areas || [])
      .map((a) => a.last_month || {})
      .filter((m) => Number(m.days) > 0 && Number.isFinite(Number(m.agreement)) && m.agreement !== null);
    // A few words each; the detail is in the tooltip, and the figure is the link.
    let accuracy;
    if (!insight.data && insight.error) {
      // The first fetch failed: say so, not "no data yet" (#824 review).
      accuracy = { value: "–", label: "accuracy couldn't load", title: String(insight.error) };
    } else if (!insight.data) {
      accuracy = { value: "–", label: "loading accuracy…", title: "Fetching each area's accuracy" };
    } else if (scored.length) {
      const rates = scored.map((m) => percent(m.agreement));
      const low = Math.min(...rates);
      const high = Math.max(...rates);
      // Days are the days scored within the last month, not a run of days
      // ending today, and each area has its own count (#824 review).
      const counts = scored.map((m) => Number(m.days));
      const fewest = Math.min(...counts);
      const most = Math.max(...counts);
      const scoredDays = fewest === most ? `${most} scored day${most === 1 ? "" : "s"}` : `${fewest}–${most} scored days each`;
      // Said for what it is (#824): agreement with the area's own sensors,
      // which can miss someone sitting still, not a measure against the truth.
      // After a failed refresh the last figures stay, marked as such.
      const stale = insight.error ? " (may be out of date)" : "";
      accuracy = {
        value: `${low === high ? low : `${low}–${high}`}<span class="unit">%</span>`,
        label: `agreed <span class="with">with <span class="kind">motion </span>sensors </span>this month${stale}`,
        title: `How often each area's occupied state agreed with its motion and sleep sensors within the last month (${scoredDays}), from the least to the most. Tags you add on an area's timeline give a truer score.${insight.error ? ` The latest refresh failed: ${insight.error}` : ""}`,
      };
    } else {
      accuracy = {
        value: "–",
        label: "accuracy, from today",
        title: "Each hour is scored against the area's motion and sleep sensors as it passes",
      };
    }
    // An area has learned its routine once its room tracker has a week of it.
    const learned = areas.filter((a) => a.method === "tracker" || a.tracker?.engaged).length;
    const learning = areas.filter((a) => a.tracker && !a.tracker.engaged && String(a.tracker.reason).startsWith("collecting"));
    const furthest = learning.reduce((best, a) => Math.max(best, Number(a.tracker.history_days) || 0), 0);
    const learningTitle = learning.length
      ? `Each area learns its routine over its first week; the furthest along is on ${historyText({ history_days: furthest, engage_days: learning[0].tracker.engage_days })}`
      : "Each area learns its routine over its first week";
    const facts = [
      factHtml(`${occupied}<span class="unit"> of ${total}</span>`, "occupied now", "Areas occupied now"),
      factHtml(accuracy.value, accuracy.label, accuracy.title, "accuracy"),
    ];
    // Day one isn't a failure (#824): while no room has finished, say how far
    // along it is rather than "0 of 9". Once all have, there is nothing to say.
    if (learned === 0 && learning.length) {
      facts.push(factHtml(`day ${Math.floor(furthest)}<span class="unit"> of ${Number(learning[0].tracker.engage_days) || 7}</span>`, learning.length > 1 ? `learning<span class="more"> routines, furthest room</span>` : `learning<span class="more"> its routine</span>`, learningTitle, "health"));
    } else if (learned < total) {
      facts.push(factHtml(`${learned}<span class="unit"> of ${total}</span>`, `<span class="more">routines </span>learned`, learningTitle, "health"));
    }
    return summaryHtml(facts, this._toCheckLine());
  }

  /**
   * "5 moments to check, most in Kitchen" at the summary's end (#788): a link
   * to that area's "Was this right?" list. Nothing while there's none.
   */
  _toCheckLine() {
    const counts = [...this._toCheck()].filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
    if (!counts.length) return "";
    const total = counts.reduce((sum, [, n]) => sum + n, 0);
    const [busiest] = counts[0];
    const where = counts.length === 1 ? `in ${escape(busiest)}` : `most in ${escape(busiest)}`;
    return `<a href="#" class="fact to-check" data-check-area="${escape(busiest)}"
      title="Moments from the last day AOD is least sure of. Saying what really happened teaches it your activities."><span class="value">${total}</span> <span class="label"><span class="more">moment${total === 1 ? "" : "s"} </span>to check, ${where}</span></a>`;
  }

  /**
   * One area on the overview, at a glance (#824): its state, its chance,
   * what it's doing and what says so. The whole tile opens the area.
   */
  _areaTile(area) {
    const occupied = Boolean(area.occupied);
    const probability = percent(area.probability);
    const { threshold: onLevel } = levels(area);
    const chip = (icon, text) =>
      `<ha-label class="status${occupied ? " occupied" : ""}" dense title="${text}"><ha-icon slot="icon" icon="${icon}"></ha-icon><span class="chip-text">${text}</span></ha-label>`;
    const status = occupied ? chip("mdi:account", "Occupied") : chip("mdi:account-off-outline", "Clear");
    // Held open by a closed door, or between the two levels: said ahead of
    // why, where it can't squeeze the room's name.
    const held = [
      area.held ? ["Door closed", "Wasp in Box: the door closed with someone inside"] : null,
      area.tracker?.holding ? ["Holding", "Below the switch-on level but above the clear level, so it stays occupied"] : null,
    ].filter(Boolean);
    // Only a named activity is news; "no specific activity" isn't.
    const doing = area.activity && area.activity.id !== "idle" ? activityLabel(area.activity.id) : "";
    // Why, in a few words (#824): an occupied room says which kinds of
    // sensor show it ("2 motion, media"), which is shorter than entity names
    // and never cut off; a clear room says what's usual, since naming a
    // sensor on a clear tile reads as if it says someone is there.
    const drivers = area.drivers || [];
    const fading = drivers.length && drivers.every((d) => d.decaying);
    const counts = new Map();
    for (const d of drivers) counts.set(d.input_type, (counts.get(d.input_type) || 0) + 1);
    // The two kinds with the most sensors on, so a busy room isn't cut off.
    const ranked = [...counts].sort((a, b) => b[1] - a[1]);
    const otherSensors = ranked.slice(2).reduce((sum, [, n]) => sum + n, 0);
    const kinds =
      ranked
        .slice(0, 2)
        .map(([type, n]) => `${n > 1 ? `${n} ` : ""}${typeLabel(type).toLowerCase()}`)
        .join(", ") + (otherSensors ? ` and ${otherSensors} more` : "");
    const cause = occupied && drivers.length
      ? `${fading ? "Fading: " : "From "}${escape(kinds)}`
      : // Only an hour AOD has really learned.
        area.prior_learned
        ? `Usually ${percent(area.prior)}% occupied at this time`
        : "";
    const why = held.length
      ? `${held.map(([text, title]) => `<span class="tile-held" title="${title}">${text}</span>`).join("")}${cause ? `<span class="tile-cause">${cause}</span>` : ""}`
      : cause;
    const whyTitle = [...held.map(([, title]) => title), drivers.map((d) => d.name).join(", ")].filter(Boolean).join(". ");
    return `
      <ha-card class="area-tile${occupied ? " occupied" : ""}" data-area="${escape(area.area_name)}" role="button" tabindex="0"
        aria-label="${escape(area.area_name)}: ${occupied ? "occupied" : "clear"}, ${probability}%${held.map(([text]) => `, ${text.toLowerCase()}`).join("")}"
        aria-description="${escape(peopleText(this._hass?.states, area.carried_entity_id))}">
        <div class="tile-head">
          <span class="tile-name" title="${escape(area.area_name)}">${escape(area.area_name)}</span>
          ${status}
        </div>
        <span class="probability-value">${probability}<span class="unit">%</span></span>
        <div class="tile-about">${doing ? `<div class="tile-doing"><ha-icon icon="mdi:run"></ha-icon><span>${escape(doing)}</span></div>` : ""}${
          why ? `<div class="caption tile-why${held.length ? " held" : ""}" title="${escape(whyTitle)}">${why}</div>` : ""
        }${peopleHtml(this._hass?.states, area.carried_entity_id)}</div>
        <div class="meter${occupied ? " occupied" : ""}" role="meter" title="Occupied above ${percent(onLevel)}%"
             aria-label="Occupancy probability" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${probability}"
             style="--value: ${Number(area.probability) || 0}; --threshold: ${Number(onLevel) || 0}">
          <div class="meter-fill"></div><div class="meter-threshold"></div>
        </div>
      </ha-card>`;
  }

  _areaCard(area, linkToDetail, extraClass = "") {
    const probability = percent(area.probability);
    const { threshold: onLevel, clear } = levels(area);
    const threshold = percent(onLevel);
    const occupied = Boolean(area.occupied);
    const tracker = area.tracker;
    // How the probability is made, and the room tracker's progress if not yet.
    const method =
      area.method === "tracker"
        ? `<ha-label class="status" dense title="The room tracker learns how this room is used and decides from that"><ha-icon slot="icon" icon="mdi:state-machine"></ha-icon>Room tracker</ha-label>`
        : tracker && !tracker.engaged && String(tracker.reason).startsWith("collecting")
          ? `<ha-label class="status" dense title="Until AOD has seen a week of this room, a sensor's evidence fades over a set time after it stops (decay). Then the room tracker, which learns how the room is used, takes over."><ha-icon slot="icon" icon="mdi:timer-sand"></ha-icon>Learning this room · ${escape(historyText(tracker))}</ha-label>`
          : tracker && !tracker.engaged
            ? // Held back for another reason (a stuck-on check, say): no
              // promise of a week; the reason, in the tracker's own words
              // (#824 review).
              `<ha-label class="status" dense title="${escape(tracker.reason || "The room tracker isn't in use")}; a sensor's evidence fades over a set time after it stops instead (decay)"><ha-icon slot="icon" icon="mdi:alert-circle-outline"></ha-icon>Room tracker not in use</ha-label>`
            : `<ha-label class="status" dense title="A sensor's evidence fades over a set time after it stops (decay)"><ha-icon slot="icon" icon="mdi:chart-bell-curve-cumulative"></ha-icon>Fades after activity</ha-label>`;
    const holding = tracker?.holding
      ? `<ha-label class="status" dense title="Below the switch-on level but above the clear level: the room stays occupied until the probability falls below ${percent(clear)}%"><ha-icon slot="icon" icon="mdi:pause-circle-outline"></ha-icon>Holding</ha-label>`
      : "";
    const scale =
      clear !== null
        ? `<span>0%</span><span>On ${threshold}% · clear ${percent(clear)}%</span><span>100%</span>`
        : `<span>0%</span><span>Threshold ${threshold}%</span><span>100%</span>`;
    const clearMarker =
      clear !== null ? `<div class="meter-threshold meter-clear" style="--threshold: ${Number(clear) || 0}"></div>` : "";
    const status = occupied
      ? `<ha-label class="status occupied" dense><ha-icon slot="icon" icon="mdi:account"></ha-icon>Occupied</ha-label>`
      : `<ha-label class="status" dense><ha-icon slot="icon" icon="mdi:account-off-outline"></ha-icon>Clear</ha-label>`;
    const held = area.held
      ? `<ha-label class="status" dense title="Wasp in Box: the door closed with someone inside"><ha-icon slot="icon" icon="mdi:door-closed-lock"></ha-icon>Door closed</ha-label>`
      : "";
    // What AOD thinks is happening (#803): clear rooms have none.
    const activity = area.activity
      ? `<div class="activity">
          <ha-icon icon="mdi:run"></ha-icon>
          <span class="activity-name">${escape(
            area.activity.id === "idle" ? "No specific activity" : activityLabel(area.activity.id)
          )}</span>
          <span class="caption">${percent(area.activity.confidence)}% sure</span>
        </div>`
      : "";
    // The strongest few; every sensor, with what it has learned, is in the
    // Sensors card below (#824).
    const all = area.drivers || [];
    const shown = all.slice(0, CARD_SENSORS);
    const more = all.length - shown.length;
    const drivers = all.length
      ? `<ul class="drivers">${shown.map((d) => this._driverRow(d, area.area_name)).join("")}</ul>${
          more > 0 ? `<p class="caption">+ ${more} more under Sensors</p>` : ""
        }`
      : `<p class="caption">Nothing is reporting presence.</p>`;
    // On the area's own tab the room tabs already name it: heard, not shown.
    const header = linkToDetail
      ? `<h2 class="card-header" data-area="${escape(area.area_name)}" role="button" tabindex="0">${escape(area.area_name)}</h2>`
      : "";
    const hiddenTitle = linkToDetail ? "" : `<h1 class="visually-hidden">${escape(area.area_name)}</h1>`;
    return `
      <ha-card class="${extraClass}">
        ${header}
        <div class="card-content">
          ${hiddenTitle}
          <div class="summary">
            <div class="probability-value">${probability}<span class="unit">%</span></div>
            ${peopleHtml(this._hass?.states, area.carried_entity_id)}
            <span>${held}${holding}${status}</span>
          </div>
          ${activity}
          <div class="meter${occupied ? " occupied" : ""}" role="meter"
               aria-label="Occupancy probability" aria-valuemin="0" aria-valuemax="100"
               aria-valuenow="${probability}"
               style="--value: ${Number(area.probability) || 0}; --threshold: ${Number(onLevel) || 0}">
            <div class="meter-fill"></div>
            <div class="meter-threshold"></div>
            ${clearMarker}
          </div>
          <div class="meter-scale">${scale}</div>
          <div class="method">${method}</div>
          ${
            area.prior_learned
              ? `<p class="caption" title="The learned baseline: how often this area has been occupied at this hour of this day">Usually ${percent(area.prior)}% occupied at this time of week.</p>`
              : ""
          }
          ${drivers}
        </div>
      </ha-card>`;
  }

  _driverRow(driver, areaName = "") {
    const evidence = Number(driver.evidence) || 0;
    // Full evidence isn't the same as "on": a PIR's evidence is held through
    // its motion timeout after it turns off (#824 review). Say "on now" only
    // when the entity says so.
    const live = this._hass?.states?.[driver.entity_id]?.state;
    const now = NUMERIC_TYPES.has(driver.input_type)
      ? "in its occupied range"
      : live === "on"
        ? "on now"
        : live === "off"
          ? "just went off, still counted"
          : "counting fully";
    const state = driver.decaying ? `fading, ${percent(evidence)}% left` : now;
    // Only a fading sensor has a bar: a full one on every active sensor says nothing.
    const bar = driver.decaying
      ? `<div class="driver-evidence"><div class="meter" style="--value: ${evidence}"><div class="meter-fill"></div></div></div>`
      : "";
    return `
      <li class="driver${driver.decaying ? "" : " active"}" data-entity="${escape(driver.entity_id)}">
        ${this._icon(driver)}
        <div class="driver-text">
          <div class="driver-name" title="${escape(driver.name)}">${escape(shortName(driver.name, areaName))}</div>
          <div class="driver-type">${escape(typeLabel(driver.input_type))} · ${state}</div>
        </div>
        ${bar}
      </li>`;
  }

  _icon(sensor) {
    return `<ha-state-icon class="driver-icon" data-entity="${escape(sensor.entity_id)}"
      data-fallback="${TYPE_ICONS[sensor.input_type] || "mdi:eye"}"></ha-state-icon>`;
  }

  // --- Area tab ---

  /**
   * The room's state, why and behaviour in a column that stays put, and one
   * section beside it (#1023). The frame is drawn while the room loads, so
   * nothing moves when it lands.
   */
  _renderArea() {
    return areaLayoutHtml(this._areaParts());
  }

  /** What goes where in the Area tab's frame. */
  _areaParts() {
    const detail = this._detail?.area_name === this._areaName ? this._detail : null;
    // The live figures come from the overview, which updates more often.
    const live = this._data.areas.find((a) => a.area_name === this._areaName) || detail;
    return {
      room: this._areaName,
      section: this._section,
      side: `${live ? this._areaCard(live, false) : ""}${
        detail ? `${this._behaviourCard(detail, live)}${this._areaLinks(detail)}` : ""
      }`,
      content: this._sectionHtml(detail, live),
      help: detail ? this._sectionHelp(detail) : "",
    };
  }

  /** The section's help, shown at the end of the tabs' row. */
  _sectionHelp(detail) {
    const [about, text] =
      {
        sensors: ["the sensors", "What each sensor reads now, and what AOD has learned about it: how often it is on when the area is occupied and when it is empty, or its typical value in each. Motion and sleep sensors are what the others learn from."],
        week: ["the typical week", "How likely the area is to be occupied at each hour of the week, from what AOD has learned. The colours run from 0% to 100% in every room. The outlined cell is now."],
        // Nothing to explain until the tracker has started.
        tracker: detail.tracker_detail
          ? ["the room tracker", "It learns how this room is used (how long visits last, how people arrive and leave, which readings to trust) and then replaces decay. An occupied room stays occupied until the probability falls below the clear level. A presence sensor covering part of the room counts when it's on, but its \"off\" doesn't mean the room is empty."]
          : [],
      }[this._section] ?? [];
    return text ? helpHtml(this._section, about, text, this._open) : "";
  }

  /** The room's own settings, for admins. */
  _areaLinks(detail) {
    return detail.settings && this._hass?.user?.is_admin
      ? `<div class="area-links"><ha-button appearance="plain" data-settings="">Settings</ha-button><ha-button appearance="plain" data-setup="">Sensors and rooms</ha-button></div>`
      : "";
  }

  /** The section on show. */
  _sectionHtml(detail, live) {
    if (!detail) {
      return this._detailError
        ? `<ha-alert alert-type="error" title="Could not load ${escape(this._areaName)}">${escape(this._detailError)}</ha-alert>`
        : `<div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>`;
    }
    const sections = {
      sensors: () => this._sensorsCard(detail),
      week: () => this._weekCard(detail),
      tracker: () => this._trackerCard(detail, live),
      details: () => this._detailsCard(detail),
    };
    return (
      sections[this._section]?.() ??
      this._timelineCard({ name: detail.area_name, detail }, { ...levels(live), inSection: true })
    );
  }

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
        ? `<ha-alert alert-type="error" title="Could not load the history">${escape(state.error)}</ha-alert>`
        : `<div class="loading"><ha-spinner size="small"></ha-spinner><span>Loading history…</span></div>`;
    } else if (!detail.probability_entity_id) {
      content = `<p class="caption">The probability sensor isn't registered, so only the sensors are shown.</p>${body}`;
    }
    if (this._timelineModel && stale) {
      const when = new Date(state.at).toLocaleTimeString(navigator.language || "en", {
        hour: "2-digit",
        minute: "2-digit",
      });
      content = `
        <ha-alert alert-type="warning" title="Showing history up to ${escape(when)}">
          The latest refresh failed: ${escape(state.error)}
        </ha-alert>${content}`;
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
  }

  /** The neighbouring rooms' strips for the graph being drawn (#838). */
  _neighbourRows() {
    const { rooms, key } = this._neighbourWindow();
    return neighbourHtml(rooms, this._neighbours.held(key), this._timelineModel, this._range, this._timelineEnd);
  }

  /** "Was this right?" (#788): the few moments of the last day worth a check. */
  _promptsCard(detail) {
    const p = this._prompts;
    if (p.area !== detail.area_id) return "";
    const notices = [p.error && `Could not load the prompts: ${p.error}`, p.answerError]
      .filter(Boolean)
      .map((m) => `<ha-alert alert-type="warning">${escape(m)}</ha-alert>`)
      .join("");
    if (!p.list.length) return notices ? `<div class="prompts">${notices}</div>` : "";
    const clock = (iso) => new Date(iso).toLocaleTimeString(navigator.language || "en", { hour: "2-digit", minute: "2-digit" });
    const rows = p.list
      .map((s, i) => {
        const sure = s.confidence !== null && s.confidence !== undefined
          ? ` · AOD ${Math.round(s.confidence * 100)}% sure` : "";
        return `
          <li class="prompt" data-start="${escape(s.start)}" data-end="${escape(s.end)}" tabindex="0">
            <span class="prompt-what"><strong>${escape(clock(s.start))}–${escape(clock(s.end))}</strong> ${escape(tagSummary(s))}<span class="secondary">${escape(sure)}</span></span>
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
  }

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
  }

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
  }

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
      this._openTagEditor({
        start: Date.parse(s.start),
        end: Date.parse(s.end),
        occupied: s.occupied,
        activities: [...(s.activities || [])],
        note: "",
        suggestion: s,
      });
      return;
    }
    this._prompts.busy = true;
    // A list still in flight predates this answer: let it lapse.
    this._promptsGen += 1;
    this._renderContent();
    try {
      await this._hass.callWS({
        type: TAGS_SAVE,
        area_id: areaId,
        start: s.start,
        end: s.end,
        occupied: s.occupied,
        activities: s.activities || [],
        source: "accepted",
      });
      this._prompts.answerError = null;
    } catch (err) {
      // Kept apart from the list's own error: a good refresh mustn't clear it.
      this._prompts.answerError = `Could not save that answer: ${errorText(err)}`;
    }
    this._prompts.busy = false;
    // Refetching the tags refetches the prompts too.
    await this._fetchTags(true);
  }

  /**
   * Show `rangeKey`, centred on `centre` (ms), or ending where it does now
   * when `centre` is null (#788). Remembered for the next visit.
   */
  _zoomTo(rangeKey, centre = null) {
    if (!rangeKey) return;
    this._range = rangeKey;
    if (centre !== null) this._timelineEnd = centredEnd(centre, rangeKey);
    try {
      localStorage.setItem(RANGE_STORAGE_KEY, this._range);
    } catch { /* not remembered */ }
    this._hoverAt = null;
    this._renderContent();
    this._fetchTimeline(true);
  }

  /** Move the timeline's window (null: live) and fetch its history. */
  _setTimelineEnd(end) {
    if (end === this._timelineEnd) return;
    this._timelineEnd = end;
    this._hoverAt = null;
    this._renderContent();
    this._fetchTimeline(true);
  }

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
      try {
        localStorage.setItem(RANGE_STORAGE_KEY, this._range);
      } catch { /* not remembered */ }
    }
    if (!rangeChanged && target === this._timelineEnd) return;
    this._timelineEnd = target;
    this._hoverAt = null;
    this._renderContent();
    this._fetchTimeline(true);
  }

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
  }

  /** A room's probability line whose room is hidden: there is nothing to show. */
  _roomHidden(entityId) {
    const series = (this._timelineModel?.series || []).find((s) => s.sensor.entity_id === entityId);
    return this._seriesChoices[series?.sensor.room] === false;
  }

  _toggleSeries(entityId) {
    if (this._roomHidden(entityId)) return;
    const hidden = this._hiddenSeries();
    this._seriesChoices[entityId] = hidden.has(entityId);
    this._saveSeriesChoices();
  }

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
  }

  _saveSeriesChoices() {
    try {
      localStorage.setItem(SERIES_STORAGE_KEY, JSON.stringify(this._seriesChoices));
    } catch { /* not remembered */ }
    this._renderContent();
  }

  /** Pick one series out of the graph (its key is hovered), or none. */
  _focusSeries(index) {
    this._focusIndex = index;
    const chart = this._content?.querySelector(".timeline");
    if (!chart) return;
    chart.classList.toggle("focusing", index !== null);
    for (const el of chart.querySelectorAll("[data-series]")) {
      el.classList.toggle("focus", el.dataset.series === index);
    }
  }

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
  }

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
  }

  _behaviourCard(detail, live) {
    const adjacency = detail.adjacency || {};
    const neighbours = (adjacency.neighbours || []).length
      ? adjacency.neighbours.map(escape).join(", ")
      : "None set";
    const { threshold, clear } = levels(live);
    // Plain words first (#824); the mechanism's name is in the tooltip.
    const fading = detail.decay_enabled
      ? `<span title="Decay, with a half-life of ${escape(duration(detail.half_life))}">A sensor's evidence halves every ${escape(duration(detail.half_life))} after it stops</span>`
      : "Stays as the sensors say, with no fading";
    const rows = [
      ["Purpose", escape(typeLabel(detail.purpose))],
      clear !== null
        ? ["Occupied", `From ${percent(threshold)}%, and stays so until below ${percent(clear)}%`]
        : ["Occupied", `From ${percent(threshold)}%`],
      live.method === "tracker"
        ? ["After activity", `<span title="The room tracker">Learned from how this room is used</span>`]
        : ["After activity", fading],
      // Only while it matters: a door hold that isn't holding is noise.
      ...(live.held ? [["Door closed", `<span title="Wasp in Box">Held occupied: the door has been closed since someone arrived</span>`]] : []),
      ["Neighbours", neighbours],
    ];
    // House-wide context (#690): the rest of the house shifting the odds.
    const odds = Number((detail.context || {}).odds) || 1;
    if (Math.abs(odds - 1) >= 0.05) {
      rows.push([
        "House context",
        odds > 1
          ? `Odds raised ×${number(odds)} by the rest of the house`
          : `Odds lowered ×${number(1 / odds)} by the rest of the house`,
      ]);
    }
    return `
      <ha-card>
        <h2 class="card-header">Behaviour</h2>
        <div class="card-content">
          <dl class="facts">
            ${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}
          </dl>
        </div>
      </ha-card>`;
  }

  /**
   * The room tracker (#743): whether it decides the area and why, how sure
   * it is of each state, its stuck-on check, its sensors' coverage (#767),
   * and a backfill from the recorder.
   */
  _trackerCard(detail, live) {
    const t = detail.tracker_detail;
    const areaId = escape(detail.area_id);
    // One backfill at a time across the home (_backfill refuses a second).
    const running = this._backfillState.running === detail.area_id;
    const busy = Boolean(this._backfillState.running);
    // Plain words (#824); the action is still the recorder backfill.
    const button = `<ha-button appearance="plain" data-backfill="${areaId}"${busy ? " disabled" : ""} title="${
      busy && !running ? "Another room is learning from its history" : "Replays this room's recorded history (backfill), so the tracker needn't wait a week"}">
      ${running ? "Learning from history…" : "Learn from past history"}</ha-button>`;
    const outcome = this._backfillOutcome(detail.area_id);
    if (!t) {
      return `
        <ha-card class="span-all">
          <h2 class="card-header">Room tracker</h2>
          <div class="card-content">
            <p class="secondary">Not started yet: it starts on the next update.</p>
            ${outcome}
          </div>
          <div class="card-actions">${button}</div>
        </ha-card>`;
    }
    // Nothing to say while it decides the area, as it should.
    let status = "";
    if (live.method !== "tracker" && t.engaged) {
      status = `<ha-alert alert-type="info" title="Ready, but not in use">Decay is turned off for this area.</ha-alert>`;
    } else if (live.method !== "tracker" && String(t.reason).startsWith("collecting")) {
      status = `<ha-alert alert-type="info" title="Learning this room: ${escape(historyText(t))}">It takes over after a week; Learn from past history can do that today.</ha-alert>`;
    } else if (live.method !== "tracker") {
      status = `<ha-alert alert-type="warning" title="Not in use">${escape(t.reason)}</ha-alert>`;
    }

    const stuck =
      t.empty_agreement === null || t.empty_agreement === undefined
        ? "Not checked yet: no long quiet spell in the past week"
        : `Let the room go through ${percent(t.empty_agreement)}% of the past week's long quiet spells (needs over ${percent(1 - t.stuck_share)}%)${
            t.stuck_days ? `; stuck on at ${t.stuck_days} daily fit${t.stuck_days === 1 ? "" : "s"} in a row` : ""
          }`;
    const learned = t.learned_threshold || {};
    const facts = [
      ["Purpose group", escape(typeLabel(t.group))],
      ["History", `${number(t.history_days)} days (needs ${Number(t.engage_days) || 7})`],
      ["Last fit", t.fitted_at ? escape(agoText(t.fitted_at)) : "Not yet"],
      ["Stuck-on check", escape(stuck)],
      ["Levels", `On at ${percent(t.on_threshold)}%, clears below ${percent(t.clear_threshold)}%`],
      // A reason may carry an issue number: that's for us, not the reader.
      ["Learned levels", escape(learned.on == null ? String(learned.reason || "Not learned").replace(/ \(#\d+\)/, "") : `on ${percent(learned.on)}%, clear ${percent(learned.clear)}%`)],
    ];

    // How sure it is of each state now.
    const belief = t.belief || {};
    const states = [
      ["active", "Someone moving", "mdi:walk"],
      ["still", "Someone still", "mdi:seat-recline-normal"],
      ["empty", "Empty", "mdi:account-off-outline"],
      ["phantom", "Motion it doesn't trust", "mdi:ghost-outline"],
    ];
    const beliefRows = states
      .map(
        ([key, label, icon]) => `
        <li class="driver${(key === "active" || key === "still") && Number(belief[key]) >= 0.5 ? " active" : ""}">
          <ha-icon class="driver-icon" icon="${icon}"></ha-icon>
          <div class="driver-text"><div class="driver-name">${label}</div>
            <div class="driver-type">${percent(belief[key])}%</div></div>
          <div class="driver-evidence"><div class="meter" style="--value: ${Number(belief[key]) || 0}"><div class="meter-fill"></div></div></div>
        </li>`
      )
      .join("");

    // Its sensors: kind, and whether each sees the whole room (#767).
    const KINDS = { pir: "Motion (pulses)", presence: "Presence (holds on)", media: "Media" };
    const names = Object.fromEntries((detail.sensors || []).map((s) => [s.entity_id, s.name]));
    const partial = t.partial || {};
    const channelRows = Object.entries(t.channels || {})
      .map(([entityId, kind]) => {
        const coverage = partial[entityId]
          ? `part of the room (${partial[entityId] === "setting" ? "your setting" : "learned"})`
          : kind === "presence"
            ? "whole room"
            : "";
        return `
          <li class="driver" data-entity="${escape(entityId)}">
            ${this._icon({ entity_id: entityId, input_type: kind === "media" ? "media" : "motion" })}
            <div class="driver-text"><div class="driver-name" title="${escape(names[entityId] || entityId)}">${escape(shortName(names[entityId] || entityId, detail.area_name))}</div>
              <div class="driver-type">${escape(KINDS[kind] || kind)}${coverage ? ` · ${escape(coverage)}` : ""}</div></div>
          </li>`;
      })
      .join("");

    return `
      <ha-card class="span-all">
        <div class="card-content">
          <h2 class="visually-hidden">Room tracker</h2>
          ${status}
          ${outcome}
          <div class="tracker-grid">
            <div>
              <h3 class="subheader">Now</h3>
              <ul class="drivers">${beliefRows}</ul>
              <p class="caption">Occupied ("moving" plus "still"): ${percent(t.probability)}%</p>
            </div>
            <div>
              <h3 class="subheader">Sensors it reads</h3>
              <ul class="drivers">${channelRows}</ul>
            </div>
          </div>
          <ha-expansion-panel outlined header="How it's doing" data-key="tracker-facts"${this._open.has("tracker-facts") ? " expanded" : ""}>
            <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>
          </ha-expansion-panel>
        </div>
        <div class="card-actions">${button}</div>
      </ha-card>`;
  }

  /** The last backfill's outcome for this area, if it was this area's. */
  _backfillOutcome(areaId) {
    const state = this._backfillState;
    if (state.area !== areaId) return "";
    if (state.lost) {
      return `<ha-alert alert-type="info" title="Connection dropped">The backfill may still be running; this card updates when the connection is back.</ha-alert>`;
    }
    if (state.error) {
      return `<ha-alert alert-type="error" title="Backfill failed">${escape(state.error)}</ha-alert>`;
    }
    const result = state.result;
    if (!result) return "";
    if (result.backfilled) {
      return `<ha-alert alert-type="success" title="Backfilled">${number(result.history_days)} days of history replayed from the recorder and fitted.</ha-alert>`;
    }
    return `<ha-alert alert-type="info" title="Nothing to backfill">${escape(result.reason || "")}</ha-alert>`;
  }

  /**
   * Everything the diagnostics hold for the area, in collapsed sections:
   * nothing is hidden, but nothing crowds the page either.
   */
  _detailsCard(detail) {
    const details = detail.details;
    if (!details) return emptySection("All details", "No details for this room.");
    const TITLES = {
      area: "Area",
      prior: "Baseline (prior)",
      config: "Settings",
      entities: "Every sensor, in full",
      health: "Health checks",
      room_tracker: "Room tracker, in full",
      prior_statistics: "Baseline learning",
      sensor_statistics: "Sensor learning",
      house_context: "House context",
      accuracy: "Accuracy",
      away: "Away mode",
      door_hold: "Wasp in Box",
      fusion: "Learned sensor weights",
    };
    // "current" is a bag of sections; lift them to the top level, and gather
    // single values (anywhere at the top) into one "Area" section.
    const { current = {}, ...rest } = details;
    const area = {};
    const sections = {};
    for (const [key, value] of Object.entries({ ...current, ...rest })) {
      if (value !== null && typeof value === "object") sections[key] = value;
      else area[key] = value;
    }
    const all = { area, ...sections };
    const panels = Object.entries(all)
      .filter(([, value]) => value !== undefined && value !== null)
      .map(([key, value]) => {
        // Keyed by area too: an open section stays with its own area.
        const id = `details/${detail.area_name}/${key}`;
        return `
        <ha-expansion-panel outlined data-key="${escape(id)}"${this._open.has(id) ? " expanded" : ""}
          header="${escape(TITLES[key] || keyLabel(key))}">
          ${valueHtml(value, 0, id, this._open)}
        </ha-expansion-panel>`;
      })
      .join("");
    return `
      <ha-card class="span-all">
        <h2 class="card-header">All details</h2>
        <div class="card-content details">
          ${panels}
        </div>
      </ha-card>`;
  }

  _weekCard(detail) {
    const weekly = detail.weekly || {};
    const slots = weekly.slots || {};
    const points = weekly.data_points || {};
    const perDay = Math.max(1, Math.round(1440 / (Number(weekly.slot_minutes) || 60)));
    const hourLabels = Array.from({ length: perDay }, (_, i) => {
      const hour = Math.floor((i * 24) / perDay);
      const label = (i * 24) % perDay === 0 && hour % 3 === 0 ? String(hour).padStart(2, "0") : "";
      return `<div class="hour">${label}</div>`;
    }).join("");
    const rows = DAYS.map((day, d) => {
      const cells = Array.from({ length: perDay }, (_, s) => {
        const key = `${d},${s}`;
        const value = Number(slots[key]);
        const weeks = Number(points[key]) || 0;
        const hour = String(Math.floor((s * 24) / perDay)).padStart(2, "0");
        const title = weeks
          ? `${day} ${hour}:00 · ${percent(value)}% · ${weeks} week${weeks === 1 ? "" : "s"} of data`
          : `${day} ${hour}:00 · not learned yet`;
        const classes = ["cell"];
        if (!weeks) classes.push("unlearned");
        if (key === weekly.current_slot) classes.push("now");
        // One scale for every room, so a small range looks small.
        const v = Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
        return `<div class="${classes.join(" ")}" style="--v: ${v.toFixed(3)}" title="${escape(title)}"></div>`;
      }).join("");
      return `<div class="day">${escape(day)}</div>${cells}`;
    }).join("");
    return `
      <ha-card class="span-all">
        <div class="card-content">
          <h2 class="visually-hidden">Typical week</h2>
          <div class="heatmap" role="img" aria-label="Typical week" style="grid-template-columns: auto repeat(${perDay}, minmax(0, 1fr))">
            <div></div>${hourLabels}${rows}
          </div>
          <div class="heatmap-legend">
            <span>0%</span><span class="ramp"></span><span>100%</span>
            <span>occupied · empty outline: not learned yet</span>
          </div>
        </div>
      </ha-card>`;
  }

  _sensorsCard(detail) {
    const sensors = detail.sensors || [];
    const rows = sensors.map((sensor) => this._sensorRow(sensor, detail.area_name)).join("");
    return `
      <ha-card class="span-all">
        <div class="card-content">
          <h2 class="visually-hidden">Sensors</h2>
          ${rows ? `<ul class="drivers sensor-columns">${rows}</ul>` : `<p class="caption">No sensors.</p>`}
        </div>
      </ha-card>`;
  }

  _sensorRow(sensor, areaName = "") {
    const state = !sensor.available
      ? "unavailable"
      : sensor.active
        ? "active"
        : sensor.decaying
          ? `fading, ${percent(sensor.evidence)}%`
          : "idle";
    let figures;
    if (sensor.gaussian) {
      const g = sensor.gaussian;
      figures = `
        <span class="primary-figure">Occupied ${number(g.mean_occupied)} ± ${number(g.std_occupied)}</span>
        <span>Empty ${number(g.mean_unoccupied)} ± ${number(g.std_unoccupied)}</span>`;
    } else {
      figures = `
        <span class="primary-figure">On ${percent(sensor.prob_given_true)}% when occupied</span>
        <span>${percent(sensor.prob_given_false)}% when empty</span>`;
    }
    // Motion and sleep sensors are the ground truth the rest learn from,
    // so they keep their fixed figures by design.
    const groundTruth = ["motion", "sleep"].includes(sensor.input_type);
    // Plain words (#824); the technical source is in the row's tooltip.
    const learned = groundTruth ? "what AOD learns from" : learnedText(sensor);
    const tip = groundTruth
      ? "Motion and sleep sensors are the ground truth the other sensors learn from, so their figures are fixed"
      : `Learned from: ${sensor.likelihood_source || "none"}. Weight is how much this sensor counts against the others (0 to 1).`;
    // Two decimals: weights 0.30 and 0.32 must not both read 0.3.
    const weightText = (value) => Number(value).toFixed(2);
    const weight =
      sensor.learned_weight == null || Math.abs(sensor.learned_weight - sensor.weight) < 0.005
        ? `counts ${number(sensor.weight)}`
        : `counts ${weightText(sensor.weight)}, learned ${weightText(sensor.learned_weight)}`;
    const classes = ["driver"];
    if (sensor.active) classes.push("active");
    if (!sensor.available) classes.push("unavailable");
    return `
      <li class="${classes.join(" ")}" data-entity="${escape(sensor.entity_id)}">
        ${this._icon(sensor)}
        <div class="driver-text">
          <div class="driver-name" title="${escape(sensor.name)}">${escape(shortName(sensor.name, areaName))}</div>
          <div class="driver-type" title="${escape(tip)}">${escape(typeLabel(sensor.input_type))} · ${state} · ${weight} · ${learned}</div>
        </div>
        <div class="sensor-figures">${figures}</div>
      </li>`;
  }

  // --- Accuracy tab ---

  _renderAccuracy() {
    const notice = this._insightNotice("accuracy", "Could not load accuracy");
    if (notice) return notice;
    return `
      <section class="section">
        <h1 class="visually-hidden">Accuracy</h1>
        ${this._staleNotice("accuracy")}
        ${this._thresholdNotice()}
        ${accuracyHtml(this._insights.accuracy.data, this._open, (id, value) => this._thresholdButton(id, value))}
      </section>`;
  }

  // --- Health tab ---

  // --- Floor plan ---

  _planElement() {
    return this._content?.querySelector("aod-floor-plan") ?? null;
  }

  /**
   * The plan again, quietly: another admin's change reaches an open page
   * (#937). Never under a drag, something being typed or a room editor;
   * then it waits for the next overview.
   */
  _refreshPlan() {
    const state = this._plan;
    if (this._tab !== "plan" || !state.data) return;
    state.stale = Boolean(state.loading || state.saving || this._planBusy());
    if (state.stale) return;
    state.quiet = true;
    this._fetchPlan();
  }

  _planBusy() {
    const { outlines, editing, tray } = this._plan;
    const field = tray?.shadowRoot?.activeElement;
    const typed = field?.defaultValue !== undefined && field.value !== field.defaultValue;
    return Boolean(outlines || editing || typed || tray?._dragging || this._planElement()?.busy);
  }

  /** Rooms, floors, neighbours and the saved layout (when the tab opens). */
  /** The plan fetched (again, after one in flight): settles once it's in. */
  _fetchPlan() {
    const state = this._plan;
    if (!this._hass) return Promise.resolve();
    if (state.loading) {
      // One in flight may be answered too late to count: fetch again after.
      state.again = true;
      return state.pending ?? Promise.resolve();
    }
    state.pending = this._fetchPlanOnce().finally(() => {
      if (!state.loading) state.pending = null;
    });
    return state.pending;
  }

  async _fetchPlanOnce() {
    const state = this._plan;
    state.loading = true;
    state.fetchedAt = Date.now();
    // A quiet fetch changes the page only if the plan has.
    const quiet = state.quiet;
    state.quiet = false;
    let unchanged = false;
    // An edit made while this is in flight is newer than its reply.
    const revision = state.revision ?? 0;
    try {
      const data = await this._hass.callWS({ type: FLOOR_PLAN });
      // Drawn or sketched is the fetched plan's: a save then rewrites the
      // rectangles before the next fetch, and mustn't flip the card.
      data.drawn = isDrawn(data);
      data.bermuda = this._bermuda;
      // A reply older than an edit, or than a save still in flight, is
      // dropped and fetched again once the saves settle: it may hold news
      // the edit didn't (another tool's plan now being the one drawn, say).
      if (quiet && state.data && (this._planBusy() || JSON.stringify(data) === JSON.stringify(state.data))) {
        // Begun on meanwhile: left for the next overview.
        state.stale = this._planBusy();
        unchanged = !state.error;
      } else if (!state.data || (!state.saving && (state.revision ?? 0) === revision)) {
        // A room just reshaped may have left a door leading nowhere.
        if (state.reshaped && state.data) data.notice = partedDoors(state.data, data);
        state.reshaped = false;
        // The first device placed turns the sketch into the drawn plan: said once.
        if (state.devices && state.data && !state.data.drawn && data.drawn && data.placements?.length) {
          state.note = data.notice = "The plan is now drawn as it is, not sketched: devices need rooms that stay put.";
        }
        state.data = data;
        // Nothing is saved from a drawn plan: an old save's error is moot.
        if (data.drawn) state.saveError = null;
      } else {
        state.again = true;
      }
      state.error = null;
    } catch (err) {
      // Unasked for, its failure is no news: the next one tries again.
      if (quiet && state.data) unchanged = true;
      else state.error = errorText(err);
    } finally {
      state.loading = false;
    }
    if (state.again && !state.saving) {
      state.again = false;
      // Chained, so whoever waits on this fetch waits for that one too.
      await this._fetchPlanOnce();
      return;
    }
    if (this._tab === "plan" && !unchanged) this._renderContent();
  }

  /**
   * Whether the plan is drawn only because areas were taken off it, so the
   * sketch can be had back without adding them again.
   */
  _sketchHidden() {
    const data = this._plan.data;
    return Boolean(this._hass?.user?.is_admin && data?.areas_removed && !isDrawn({ ...data, areas_removed: false }));
  }

  /** Back to the sketch, the arrangement as it was: it shows every area. */
  async _restoreSketch() {
    const { data } = this._plan;
    this._plan.outlines = false;
    this._plan.selection = null;
    await this._savePlan(data.rooms ?? {}, data.measured ?? [], { forget_removed: true });
    await this._fetchPlan();
    this._renderPlanFrame();
  }

  /** Keep where the rooms are now; {} goes back to the automatic layout. */
  async _savePlan(rooms, measured = [], more = {}) {
    const state = this._plan;
    state.suggestDone = null;
    state.revision = (state.revision ?? 0) + 1;
    // In place: the element has drawn the move already, and keeping the
    // same object keeps it (and the focus on the moved room) on the next
    // refresh. Only a change in the save's outcome redraws the card.
    if (state.data) {
      state.data.rooms = rooms;
      state.data.measured = measured;
    }
    const before = state.saveError;
    state.saving = (state.saving ?? 0) + 1;
    try {
      await this._hass.callWS({ type: FLOOR_PLAN_SAVE, rooms, measured, ...more });
      state.saveError = null;
    } catch (err) {
      state.saveError = errorText(err);
      // Refused: the plan may have changed under the page (another tool's plan
      // is now the one drawn, say), so show the server's own, once no
      // other save is on its way.
      state.again = true;
    } finally {
      state.saving -= 1;
    }
    if (state.again && !state.saving && !state.loading) {
      state.again = false;
      this._fetchPlan();
    }
    if (this._tab === "plan" && state.saveError !== before) this._renderPlanFrame();
  }

  /**
   * Into or out of editing room shapes (#931). A sketch not saved yet is
   * saved first, so every room it shows is on the plan to be reshaped.
   */
  async _toggleOutlines(mode = "outlines") {
    const state = this._plan;
    state[mode] = !state[mode];
    state.editing = state.asking = false;
    if (state.tray) state.tray.asking = false;
    state.selection = state.picked = state.holding = state.unplacedFor = state.unplaced = state.focus = null;
    state.placing = [];
    state.note = "";
    // Done closes the outline's panel: the next lookup is asked for anew.
    this._osm = null;
    if (state[mode] && state.data && !state.data.drawn) {
      const plan = this._planElement();
      const rooms = plan?.rooms;
      if (rooms && Object.keys(rooms).length) {
        // Its doors go with it, as guesses (#1013).
        await this._savePlan(rooms, state.data.measured ?? [], { doors: plan.doors });
        // Not saved: the sketch stays as it was, and so does the button.
        if (state.saveError) {
          state[mode] = false;
          this._renderPlanFrame();
          return;
        }
      }
      // The plan as saved, before its rooms can be reshaped or added.
      await this._fetchPlan();
    }
    this._renderPlanFrame();
  }

  /**
   * Keep one room, new or changed: save_outline's own fields (room_id, or
   * what a new one is of). The server checks it first.
   */
  async _saveOutline({ seq, traced, ...room }) {
    if (!Array.isArray(room.points)) return;
    this._plan.reshaped = true;
    await this._changePlan(
      { type: FLOOR_PLAN_OUTLINE, ...room, measured: Boolean(room.measured) },
      seq,
      (reply) => {
        // A drawn room is done with once it's kept, a redrawn one too (#942).
        if (traced || !room.room_id) this._planElement()?.roomSaved(reply.room_id, seq);
      },
      // A drawing whose reply was lost may still have been saved: look first.
      (_text, err) => traced && connectionLost(err) && this._checkDrawn(seq)
    );
  }

  /**
   * The connection dropped as a drawn room was saved (#942). Once it's back,
   * fetch the plan: the editor finishes if the room is there, and otherwise
   * offers to try again. True when that's in hand.
   */
  _checkDrawn(seq) {
    const drawing = () => {
      const trace = (this._planElement()?.selection ?? this._plan.selection)?.trace;
      return trace?.seq === seq ? trace : null;
    };
    const connection = this._hass.connection;
    if (!drawing() || !connection) return false;
    lost(drawing());
    this._planElement()?._renderDrawn();
    this._onReconnect("drawn", async () => {
      await this._fetchPlan();
      const trace = drawing();
      if (!trace) return;
      unsaved(trace);
      this._planElement()?._renderDrawn();
    });
    return true;
  }

  async _deleteRoom({ room_id: roomId, seq }) {
    if (!roomId) return;
    await this._changePlan({ type: FLOOR_PLAN_DELETE_ROOM, room_id: roomId }, seq);
  }

  /** Put a floor's rooms back to the sketch (#930), in one save. */
  async _resketchFloor({ floor_id: floorId, rooms, openings, measured, doors, seq }) {
    if (!floorId || !rooms) return;
    // A door on a room that stays may have led into one that moves.
    this._plan.reshaped = true;
    let more = false;
    await this._changePlan({ type: FLOOR_PLAN_RESKETCH, floor_id: floorId, rooms, openings, measured, doors }, seq, undefined, (_text, err) => {
      this._plan.reshaped = false;
      more = err.code === "more_to_lose";
    });
    if (!more) return;
    await this._fetchPlan();
    this._planElement()?.askAgain(floorId, seq);
  }

  /**
   * Keep a move of the house outline (#948). One at a time: each says what it
   * moved from, which is what the one before it left.
   */
  _moveOsmOutline({ seq, ...move }) {
    const before = this._osmMoving ?? Promise.resolve();
    const send = () => {
      this._osmMoving = before.catch(() => {}).then(() => this._hass.callWS({ type: FLOOR_PLAN_OSM_MOVE, ...move }));
      return this._osmMoving;
    };
    return this._changePlan(send, seq, undefined, (_, err) => {
      // The fetch that follows may find no connection: ask again when there is one.
      if (connectionLost(err)) this._onReconnect("outline", () => this._fetchPlan());
    });
  }

  /** Place a door or window, or keep a change to one; the server checks it. */
  async _saveOpening({ opening, seq }) {
    if (!opening) return;
    await this._changePlan({ type: FLOOR_PLAN_OPENING, opening }, seq, (reply) =>
      this._planElement()?.openingSaved(reply.opening, seq)
    );
  }

  async _deleteOpening({ opening_id: openingId, seq }) {
    if (!openingId) return;
    await this._changePlan({ type: FLOOR_PLAN_DELETE_OPENING, opening_id: openingId }, seq);
  }

  /** Send one change from the plan's editors, then show the plan as saved. */
  async _changePlan(message, seq, kept, refused) {
    const state = this._plan;
    state.suggestDone = null; // where a room went is old news once the plan changes
    state.revision = (state.revision ?? 0) + 1;
    state.saving = (state.saving ?? 0) + 1;
    try {
      // A function sends its own, as a picture's upload does (#941).
      const reply = await (typeof message === "function" ? message() : this._hass.callWS(message));
      kept?.(reply);
    } catch (err) {
      const text = connectionLost(err) ? "The connection to Home Assistant dropped. Check the plan, then try again." : errorText(err);
      // A caller that shows the refusal itself says so with true.
      if (refused?.(text, err) !== true) {
        // A change to one room is replaced by a later one; nothing else is.
        const replaced = message.type === FLOOR_PLAN_OUTLINE && Boolean(message.room_id);
        this._planElement()?.outlineRefused(text, seq, !replaced);
      }
    } finally {
      state.saving -= 1;
    }
    // The plan as saved: the new shape, the frame round it, the labels.
    state.again = true;
    if (!state.saving && !state.loading) {
      state.again = false;
      this._fetchPlan();
    }
  }

  /** Redraw the plan's card around a fresh element (its buttons changed). */
  _renderPlanFrame() {
    const plan = this._planElement();
    // Once it's removed, what was picked and typed can't be asked of it.
    if (plan && this._plan.outlines) this._plan.selection = plan.selection;
    if (plan) this._plan.zoomed = plan.zoomed;
    if (plan) plan.remove(); // the fast path in _renderContent no longer applies
    this._renderContent();
  }

  /**
   * What the plan's card shows round the floor plan: while it's unchanged,
   * a refetched plan can go to the element in place (editing shapes).
   */
  _planFrameKey() {
    const state = this._plan;
    const data = state.data;
    if (!data) return "";
    return JSON.stringify([data.source, data.drawn, Boolean(data.location_held), !state.outlines && this._sketchHidden(), state.saveError, state.suggestError, state.suggestDone, data.neighbour_suggestions ?? [], state.asking && this._arrangeLosses(), drawnBy(data) ? receiverNote(data) : "", guideWanted(data)]);
  }

  /**
   * What Auto arrange would forget, in words: "" when there is nothing, as
   * on a sketch nobody has arranged or measured.
   */
  _arrangeLosses() {
    const data = this._plan.data;
    const rooms = Object.keys(data?.rooms ?? {}).length;
    const measured = data?.measured?.length ?? 0;
    const n = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;
    // It forgets the deleted assumed doors too (#1013): they come back.
    const deleted = data?.decided_doors?.length ? "your choice of which assumed doors to leave out" : "";
    return [measured ? n(measured, "measurement") : "", rooms ? `the saved place${rooms === 1 ? "" : "s"} of ${n(rooms, "room")}` : "", deleted]
      .filter(Boolean)
      .join(", ")
      .replace(/, ([^,]*)$/, " and $1");
  }

  _arrangeQuestion(losses) {
    return `Sketch the whole plan again? You'll lose ${losses}. Your areas, their floors and neighbours stay as they are. This can't be undone.`;
  }

  /** Ask about Auto arrange, or stop asking: the safe answer has the focus. */
  _askArrange(asking) {
    this._plan.asking = asking;
    this._renderPlanFrame();
    this._focusPlanAction(asking ? "auto-keep" : "auto");
  }

  _focusPlanAction(action) {
    const focus = () => this._content?.querySelector(`[data-plan-action="${action}"]`)?.focus();
    // A card's slot renders a frame or two after it is made.
    if (globalThis.requestAnimationFrame) requestAnimationFrame(() => requestAnimationFrame(focus));
    else focus();
  }

  /** The automatic layout is what an unarranged plan shows: forget the saved rooms. */
  _autoArrange() {
    this._plan.editing = this._plan.asking = false;
    this._savePlan({}).then(() => {
      // The server has forgotten the deleted doors: the sketch shows them now.
      if (!this._plan.saveError) delete this._plan.data?.decided_doors;
      this._renderPlanFrame();
      this._focusPlanAction("auto");
    });
  }

  _renderPlan() {
    const state = this._plan;
    state.frameKey = this._planFrameKey();
    if (!state.data) {
      if (state.error) {
        return `<ha-alert alert-type="error" title="Could not load the floor plan">${escape(state.error)}</ha-alert>`;
      }
      return `<div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>`;
    }
    const admin = Boolean(this._hass?.user?.is_admin);
    // The stored plan drawn as it is (#970): read-only here, so no arranging.
    const drawn = state.data.drawn ?? isDrawn(state.data);
    // A drawn plan has no arranging: leave it, or rooms stop opening and
    // the arranging help stays with no button to close it.
    if (drawn) state.editing = false;
    const tool = drawnBy(state.data);
    // Shapes are edited on AOD's own plan only; another tool's is edited there.
    if (tool) state.outlines = false;
    // Devices are placed by admins, on AOD's own plan.
    if (tool || !admin) state.devices = false;
    const noNeighbours = !drawn && state.data.areas.every((a) => !a.neighbours.length);
    const buttons = [];
    if (admin && !drawn && !state.outlines && !state.devices) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="arrange">${state.editing ? "Done" : "Arrange rooms"}</ha-button>`,
        `<ha-button appearance="plain" data-plan-action="auto"
            title="Forget the arrangement and any measurements, and sketch the plan again">Auto arrange</ha-button>`
      );
    }
    if (admin && !tool && !state.editing && !state.devices) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="outlines"
            title="Give rooms any shape, and place doors and windows">${state.outlines ? "Done" : "Edit plan"}</ha-button>`
      );
    }
    if (drawn && !tool && !state.outlines && !state.devices && this._sketchHidden()) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="sketch"
            title="Show every area again, in the sketch">Back to the sketch</ha-button>`
      );
    }
    if (admin && !tool && !state.editing && !state.outlines) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="devices">${state.devices ? "Done" : "Place devices"}</ha-button>`
      );
    }
    // Until a device is ticked: a note about receivers has its own button.
    const note = tool && admin ? receiverNote(state.data) : "";
    if (admin && !note && !state.editing && !state.outlines && !state.devices && guideWanted(state.data)) {
      buttons.push(GUIDE_BUTTON);
    }
    // Cones are of the drawn plan, and out of the way while rooms are edited.
    if ((drawn || state.devices) && !state.outlines && (state.devices || (state.data.placements || []).some(sighted))) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="coverage"
            title="What motion sensors, presence sensors and cameras can see">${coverageOn(state) ? "Hide" : "Show"} coverage</ha-button>`
      );
    }
    // Nothing left to lose, or no sketch any more: nothing to ask about.
    const losses = state.asking && admin && !drawn && !state.outlines && !state.devices ? this._arrangeLosses() : "";
    state.asking = Boolean(losses);
    let ask = "";
    if (losses) {
      // The question stands for the buttons until it's answered.
      buttons.length = 0;
      ask = `<div class="plan-ask" role="alertdialog" aria-label="Sketch the plan again?" aria-describedby="plan-ask-says">
          <span id="plan-ask-says">${escape(this._arrangeQuestion(losses))}</span>
          <ha-button appearance="plain" data-plan-action="auto-go">Auto arrange</ha-button>
          <ha-button appearance="plain" data-plan-action="auto-keep">Keep</ha-button>
        </div>`;
    }
    return `
      <div class="section">
        <ha-card class="plan-card" tabindex="-1" role="region" aria-label="Floor plan">
          <div class="card-content">
            <h1 class="visually-hidden">Floor plan</h1>
            <aod-floor-plan>
              <div class="plan-actions" slot="actions">${buttons.join("")}</div>
              ${state.saveError ? `<ha-alert slot="alert" alert-type="warning" title="Couldn't save the layout">${escape(state.saveError)}</ha-alert>` : ""}
              <div slot="ask">${ask}
                ${noNeighbours ? `<ha-alert alert-type="info">No neighbours set, so rooms stand apart: add them in each area's Adjacent Areas.</ha-alert>` : ""}
              </div>
              ${tool ? `<p class="secondary" slot="side">To change the plan, edit it in ${tool}.</p>` : ""}
              ${note}
              ${state.outlines ? `<p class="secondary" slot="side">Changes save for everyone at once, with no undo.</p>` : ""}
              ${admin && (state.outlines || (tool && state.data.location_held)) ? `<div data-osm-slot slot="side"></div>` : ""}
              ${state.devices ? DEVICES_SLOT : ""}
              <div slot="side">${admin ? this._renderPlanSuggestions() : ""}</div>
            </aod-floor-plan>
          </div>
        </ha-card>
      </div>`;
  }

  /**
   * Where the plan's doors and the areas' neighbours disagree (#934), and
   * areas drawn on another floor than their own (#1194), each with a fix and a
   * way to stop being asked. Nothing changes until a button is pressed.
   */
  _renderPlanSuggestions() {
    const state = this._plan;
    // The sketch goes by Home Assistant's floors already.
    const list = (state.data.neighbour_suggestions || []).filter((s) => s.kind !== "floor" || state.data.drawn);
    if (!list.length && !state.suggestError && !state.suggestDone) return "";
    const nameOf = new Map(state.data.areas.map((a) => [a.area_id, a.area_name]));
    const name = (id) => `<b>${escape(nameOf.get(id) ?? id)}</b>`;
    const tool = drawnBy(state.data);
    const kinds = {
      add: ["mdi:door-open", "Make neighbours"],
      no_door: ["mdi:wall", "Not neighbours"],
      floor: ["mdi:stairs", "Move room"],
    };
    const rows = list
      .map((s) => {
        const [a, b] = s.areas;
        const [icon, fix] = kinds[s.kind] ?? kinds.no_door;
        const busy = state.suggestBusy === s.key ? " disabled" : "";
        const text =
          s.kind === "floor"
            ? `<b>${escape(s.area_name)}</b> is on ${escape(s.to)} in Home Assistant, but drawn on ${escape(s.from)}.`
            : s.kind === "add"
            ? `${name(a)} and ${name(b)}: a door joins them on the plan, but they aren't set as neighbours.`
            : `${name(a)} and ${name(b)} are set as neighbours, but no door joins them on the plan.
               <span class="secondary">If a door or opening joins them, add it${tool ? ` in ${tool}` : " to the plan"} instead.</span>`;
        return `
          <div class="plan-suggestion">
            <ha-icon icon="${icon}"></ha-icon>
            <div class="plan-suggestion-text">${text}</div>
            <div class="plan-suggestion-actions">
              <ha-button appearance="plain" data-neighbour-suggestion="apply" data-key="${escape(s.key)}"${busy}>${fix}</ha-button>
              <ha-button appearance="plain" data-neighbour-suggestion="dismiss" data-key="${escape(s.key)}"${busy}>Dismiss</ha-button>
            </div>
          </div>`;
      })
      .join("");
    return `
      <ha-card class="plan-suggestions" tabindex="-1">
        <div class="card-header">${list.some((s) => s.kind === "floor") || (!list.length && state.suggestDone) ? "Suggestions" : "Doors and neighbours"}</div>
        <div class="card-content">
          ${state.suggestDone ? `<ha-alert alert-type="info" role="status">${escape(state.suggestDone)}</ha-alert>` : ""}
          ${state.suggestError ? `<ha-alert alert-type="warning" title="Couldn't make that change">${escape(state.suggestError)}</ha-alert>` : ""}
          ${rows}
        </div>
      </ha-card>`;
  }

  /** Apply or dismiss one neighbour suggestion, then fetch the plan again. */
  async _actOnSuggestion(action, key) {
    const state = this._plan;
    const suggestion = (state.data?.neighbour_suggestions || []).find((s) => s.key === key);
    if (!suggestion || state.suggestBusy) return;
    state.suggestBusy = key;
    state.suggestError = state.suggestDone = null;
    this._renderPlanFrame();
    try {
      if (action === "dismiss") {
        await this._hass.callWS({ type: FLOOR_PLAN_DISMISS, key });
      } else if (suggestion.kind === "floor") {
        const { aside } = await this._hass.callWS({ type: FLOOR_PLAN_MOVE_AREA, area_id: suggestion.areas[0] });
        if (aside) {
          state.suggestDone = `${suggestion.area_name} is beside the other rooms on ${suggestion.to}, as another room was in its place. Drag it into place in Edit plan.`;
        }
      } else {
        const [a, b] = suggestion.areas;
        // Each area's neighbours as saved now, not as the plan was fetched:
        // an earlier change, here or elsewhere, mustn't be written back over.
        const saved = async (id) => (await this._hass.callWS({ type: SETUP, area_id: id })).adjacent_areas ?? [];
        const keep = (id, list) => {
          const area = state.data.areas.find((x) => x.area_id === id);
          if (area) area.neighbours = [...list];
        };
        if (suggestion.kind === "add") {
          // Neighbours are mutual: saving one side sets the other too.
          const list = [...new Set([...(await saved(a)), b])];
          await this._hass.callWS({ type: SETUP_SAVE, area_id: a, adjacent_areas: list });
          keep(a, list);
          keep(b, [...new Set([...(state.data.areas.find((x) => x.area_id === b)?.neighbours ?? []), a])]);
        } else {
          // Either side listing the other makes them neighbours. One save
          // clears both (neighbours are mirrored), so stop at the first: a
          // second could undo someone restoring the pair meanwhile.
          for (const [from, to] of [[a, b], [b, a]]) {
            const list = await saved(from);
            if (!list.includes(to)) continue;
            await this._hass.callWS({ type: SETUP_SAVE, area_id: from, adjacent_areas: list.filter((n) => n !== to) });
            break;
          }
          for (const [from, to] of [[a, b], [b, a]]) {
            keep(from, (state.data.areas.find((x) => x.area_id === from)?.neighbours ?? []).filter((n) => n !== to));
          }
        }
      }
      // Gone from the list now; the fetch below brings the server's own.
      state.data.neighbour_suggestions = state.data.neighbour_suggestions.filter((s) => s.key !== key);
    } catch (err) {
      state.suggestError = errorText(err);
    } finally {
      state.suggestBusy = null;
    }
    this._renderPlanFrame();
    // Keep the keyboard's place: the same button after a failure, else the
    // next suggestion, else the card. A frame later, once the new card has
    // rendered its buttons (one not yet rendered can't take focus).
    requestAnimationFrame(() => {
      const root = this._content;
      // Only when focus was lost with the old button, not moved on (to
      // another control here, or the sidebar).
      let active = document.activeElement;
      while (active?.shadowRoot?.activeElement) active = active.shadowRoot.activeElement;
      if (!root || (active && active !== document.body && active !== this)) return;
      const again = state.suggestError
        ? root.querySelector(`[data-neighbour-suggestion="${CSS.escape(action)}"][data-key="${CSS.escape(key)}"]`)
        : null;
      const target =
        again || root.querySelector("[data-neighbour-suggestion]") || root.querySelector("ha-card.plan-suggestions") || root.querySelector("ha-card.plan-card");
      try {
        target?.focus({ preventScroll: true });
      } catch {
        // Not rendered yet after all: focus stays on the page.
      }
    });
    this._fetchPlan();
  }

  _renderHealth() {
    const notice = this._insightNotice("health", "Could not load health");
    if (notice) return notice;
    const data = this._insights.health.data;
    const areas = data.areas || [];
    const withIssues = areas.filter((a) => (a.issues || []).length);
    const problems = withIssues.map((a) => ({ name: a.area_name, rows: a.issues.map((issue) => this._issueRow(issue, a)).join("") }));
    if (data.enabled && data.distances) {
      problems.push({ name: "Bermuda", house: true, rows: distancesRow(data.distances, this._bermuda && this._hass.user?.is_admin) });
    }
    let status;
    if (!data.enabled) {
      status = `<ha-alert alert-type="info" title="Health checks are off">Turn on sensor health monitoring in the integration's options.</ha-alert>`;
    } else if (!problems.length && !areas.some((a) => Number.isFinite(Date.parse(a.last_check)))) {
      // Nothing found because nothing has looked yet, not because all is well.
      status = `<ha-alert alert-type="info" title="Not checked yet">The first check runs with the next hourly analysis.</ha-alert>`;
    } else if (!problems.length) {
      status = `<ha-alert alert-type="success">No problems found.</ha-alert>`;
    } else {
      status = "";
    }
    status = this._thresholdNotice() + status;
    return `
      <section class="section">
        <h1 class="visually-hidden">Health</h1>
        ${this._staleNotice("health")}
        <div class="cards">
          ${status}
          ${problemsHtml(problems)}
          ${this._trackerProblemsCard()}
          ${this._learningCard(areas)}
        </div>
      </section>`;
  }

  _issueRow(issue, area = {}) {
    const label = ISSUE_LABELS[issue.issue_type] || typeLabel(issue.issue_type);
    const sensor = Boolean(issue.entity_id);
    const icon = sensor
      ? this._icon(issue)
      : `<ha-icon class="driver-icon" icon="${LEARNING_ICONS[issue.issue_type] || "mdi:alert-circle-outline"}"></ha-icon>`;
    const name = sensor ? issue.name : label;
    const kind = sensor ? `${typeLabel(issue.input_type)} · ${label}` : "Learning";
    // One plain sentence and the fix (#824); the full reasoning on hover.
    const plain = ISSUE_PLAIN[issue.issue_type]?.(issue, area);
    const fix = issue.issue_type === "prior_above_threshold" ? this._thresholdButton(area.area_id, issue.suggested_threshold) : "";
    const since = Number(issue.duration_hours) > 0 ? ` · for ${hoursText(issue.duration_hours)}` : "";
    // The text is the control, beside the fix's button rather than round it.
    const more = sensor
      ? ` role="button" tabindex="0" data-more="${escape(`${issue.entity_id}|${issue.issue_type}`)}" aria-label="${escape(`More info: ${name}, ${kind}${since}. ${plain || issue.details}`)}"`
      : "";
    return `
      <li class="driver"${sensor ? ` data-entity="${escape(issue.entity_id)}"` : ""}>
        ${icon}
        <div class="driver-text"${more}>
          <div class="issue-head"><span class="driver-name">${escape(name)}</span><span class="driver-type">${escape(`${kind}${since}`)}</span></div>
          <div class="issue-details" title="${escape(issue.details)}">${escape(plain || issue.details)}</div>
        </div>
        ${fix ? `<div class="issue-fix">${fix}</div>` : ""}
      </li>`;
  }

  /** A room tracker's state in a few words, from the overview's status. */
  _trackerText(name) {
    const area = (this._data?.areas || []).find((a) => a.area_name === name);
    const t = area?.tracker;
    if (!t) return "Not started";
    if (area.method === "tracker") return "Learned, in use";
    if (t.engaged) return "Learned (fading after activity is off, so not in use)";
    if (String(t.reason).startsWith("collecting")) return `Learning, ${historyText(t)}`;
    return t.reason || "Not in use";
  }

  /** Rooms whose tracker can't take over for a reason other than history. */
  _trackerProblemsCard() {
    const problems = (this._data?.areas || []).filter(
      (a) => a.tracker && !a.tracker.engaged && !String(a.tracker.reason).startsWith("collecting")
    );
    if (!problems.length) return "";
    return `
      <ha-card class="span-all">
        <h2 class="card-header">Room tracker</h2>
        <div class="card-content">
          <ul class="drivers health-list">${problems
            .map(
              (a) => `
            <li class="driver" data-area="${escape(a.area_name)}" role="button" tabindex="0">
              <ha-icon class="driver-icon" icon="mdi:state-machine"></ha-icon>
              <div class="driver-text">
                <div class="issue-head"><span class="driver-name">${escape(a.area_name)}</span><span class="driver-type">Using decay instead</span></div>
                <div class="issue-details">${escape(a.tracker.reason)}</div>
              </div>
            </li>`
            )
            .join("")}</ul>
        </div>
      </ha-card>`;
  }

  _learningCard(areas) {
    const rows = areas
      .map((a) => {
        const l = a.learning || {};
        const learnable = Number(l.learnable) || 0;
        // Learned by either route (#824): "0 of 12 (11 from statistics)" read
        // as a contradiction. Older backends send no `learned`.
        const learned = Number.isFinite(Number(l.learned)) && l.learned !== undefined
          ? Number(l.learned)
          : learnable - (Number(l.not_learned) || 0);
        const sensors = learnable ? `${learned} of ${learnable}` : "Motion only";
        return `
          <tr>
            <td>${escape(a.area_name)}</td>
            <td>${escape(sensors)}</td>
            <td>${escape(this._trackerText(a.area_name))}</td>
            <td class="wide">${escape(agoText(a.last_check))}</td>
          </tr>`;
      })
      .join("");
    return `
      <ha-card class="span-all">
        ${headerHtml("Learning", helpHtml("learning", "learning", "Sensors learned counts those that have learned how they behave when the area is occupied and when it's empty; motion and sleep sensors are what they learn from, so they aren't counted. Nor are covers and buttons, which aren't learned. The issues on this tab are also listed under <a href=\"/config/repairs\" data-navigate>Repairs</a>.", this._open))}
        <div class="card-content">
          <div class="table-scroll"><table class="data-table">
            <thead><tr><th>Area</th><th>Sensors learned</th><th>Routine</th><th class="wide">Last checked</th></tr></thead>
            <tbody>${rows}</tbody>
          </table></div>
        </div>
      </ha-card>`;
  }

  /** Hand a new floor plan element everything it draws from. */
  _fillPlan(plan, selection) {
    // Home Assistant first: the editor lists its floors as it draws.
    if (this._hass) plan.hass = this._hass;
    // Areas next: a plan given its rooms then notes no movement.
    plan.areas = this._data?.areas ?? [];
    plan.outlines = Boolean(this._plan.outlines);
    planState(this._plan, plan);
    plan.zoomed = this._plan.zoomed;
    plan.selection = selection;
    plan.plan = this._plan.data;
    plan.editing = this._plan.editing;
  }

  /** Set the object properties HA's elements read (never attributes). */
  _updateLiveProperties() {
    if (!this._hass || !this._content) return;
    const plan = this._planElement();
    if (plan) plan.hass = this._hass;
    updatePeople(this._content, this._hass.states);
    for (const icon of this._content.querySelectorAll("ha-state-icon[data-entity]")) {
      const stateObj = this._hass.states[icon.dataset.entity];
      if (stateObj) {
        // The entity's own icon (domain, device class, state); an icon
        // attribute would override it.
        icon.removeAttribute("icon");
        icon.stateObj = stateObj;
      } else {
        icon.setAttribute("icon", icon.dataset.fallback);
      }
    }
  }

  // --- Interaction ---

  /** A click outside an open help closes it. */
  _closeHelp(event) {
    const path = event.composedPath?.() ?? [];
    for (const help of this._openHelps()) {
      if (!path.includes(help)) this._shutHelp(help);
    }
  }

  _openHelps() {
    return [...(this._content?.querySelectorAll?.("details.help[open]") ?? [])];
  }

  _shutHelp(help) {
    help.open = false;
    // Forgotten now: a redraw may come before `toggle` fires.
    this._open.delete(help.dataset.key);
  }

  /**
   * Escape closes any open help, unless a dialog is up or something else took
   * the key: a drag stops it on the way here, the rest prevent its default,
   * some only after this hears it, so look once it has been round them all.
   */
  _escapeHelp(event) {
    if (event.key !== "Escape" || this._sheet?.isConnected || this._tagEditor?.isConnected) return;
    // From the panel, or with the focus nowhere; never from HA's own dialogs.
    const from = event.composedPath();
    const nowhere = from[0] === globalThis.document?.body;
    if (!nowhere && !from.includes(this)) return;
    const focus = this.shadowRoot.activeElement;
    setTimeout(() => {
      if (event.defaultPrevented) return;
      for (const help of this._openHelps()) {
        if (!focus || help.contains(focus)) help.querySelector("summary").focus();
        this._shutHelp(help);
      }
    });
  }

  /**
   * What was clicked; for a finger in the tag row's reach, the nearest pill,
   * whatever button the browser moved the tap to (#1023).
   */
  _tapped(event) {
    const at = this._tapAt;
    // detail 0 is a keyboard's click, which means what it is on. A tap is not
    // the row's on an open help over it, or outside the card (a tab that the
    // row has scrolled under). The legend's keys may sit outside .timeline.
    const target = event.target;
    if (!at || event.type !== "click" || event.detail === 0 || !target.closest(".timeline-card") || target.closest(".help, .help-text")) return target;
    const row = this._content.querySelector(".tag-row");
    const box = row?.getBoundingClientRect();
    if (!box || at.y < box.top - ROW_REACH || at.y > box.bottom + ROW_REACH) return event.target;
    const pills = [...row.querySelectorAll(".tag-pill")];
    return pills[nearestPill(pills.map((pill) => pill.getBoundingClientRect()), at.x)] ?? event.target;
  }

  _onClick(event) {
    // A neighbour suggestion's button on the floor plan (#934).
    const neighbourButton = event.target.closest("[data-neighbour-suggestion]");
    if (neighbourButton) {
      if (event.type === "click") this._actOnSuggestion(neighbourButton.dataset.neighbourSuggestion, neighbourButton.dataset.key);
      return;
    }
    const target = this._tapped(event);
    const suggestion = target.closest("[data-suggestion]");
    if (suggestion) {
      if (event.type !== "click") return;
      const s = this._tags.suggestions[Number(suggestion.dataset.suggestion)];
      if (s && this._timelineSource()?.detail?.area_id === this._tags.suggestionsArea) {
        this._openTagEditor({
          start: Date.parse(s.start),
          end: Date.parse(s.end),
          occupied: s.occupied,
          activities: [...(s.activities || [])],
          note: "",
          suggestion: s,
        });
      }
      return;
    }
    if (event.target.closest("[data-auto]")) {
      if (event.type === "click") this._openAuto();
      return;
    }
    const guide = event.target.closest("[data-bermuda]");
    if (guide) {
      if (event.type === "click") this._openBermuda("[data-bermuda]", guide.dataset.bermuda);
      return;
    }
    if (event.target.closest("[data-house]")) {
      if (event.type === "click") this._openHouse();
      return;
    }
    if (event.target.closest("[data-setup]")) {
      if (event.type === "click") this._openSetup();
      return;
    }
    if (event.target.closest("[data-settings]")) {
      if (event.type === "click") this._openSettings();
      return;
    }
    const sectionTab = event.target.closest("[data-section]");
    if (sectionTab) {
      // Enter and Space arrive as clicks on a button.
      if (event.type === "click") this._showSection(sectionTab.dataset.section);
      return;
    }
    if (event.target.closest("[data-prompts-toggle]")) {
      if (event.type !== "click") return;
      this._prompts.open = !this._prompts.open;
      this._renderContent();
      return;
    }
    const answer = event.target.closest("[data-prompt-yes], [data-prompt-edit]");
    if (answer) {
      if (event.type !== "click") return;
      const yes = answer.hasAttribute("data-prompt-yes");
      this._answerPrompt(Number(yes ? answer.dataset.promptYes : answer.dataset.promptEdit), yes);
      return;
    }
    if (event.target.closest("[data-tag-accept-all]")) {
      if (event.type !== "click") return;
      this._acceptAll();
      return;
    }
    const tagPill = target.closest("[data-tag-id]");
    if (tagPill) {
      if (event.type !== "click") return;
      const tag = this._tags.list.find((t) => t.id === tagPill.dataset.tagId);
      if (tag) {
        this._openTagEditor({
          tag_id: tag.id,
          start: Date.parse(tag.start),
          end: tag.end ? Date.parse(tag.end) : null,
          occupied: tag.occupied,
          activities: [...(tag.activities || [])],
          note: tag.note || "",
          // Its stored times, to the microsecond, kept while untouched.
          orig: { start: tag.start, end: tag.end },
        });
      }
      return;
    }
    if (event.target.closest("[data-tag-new]")) {
      if (event.type !== "click") return;
      // The last half hour of the window shown, as a start to adjust.
      const end = Math.min(Date.now(), this._timelineEnd ?? Date.now());
      this._openTagEditor({ start: Math.round((end - 30 * 60e3) / 60e3) * 60e3, end: Math.round(end / 60e3) * 60e3, occupied: true });
      return;
    }
    const link = event.target.closest("a[data-navigate]");
    if (link) {
      // HA's own navigation: no reload, the sidebar follows.
      event.preventDefault();
      history.pushState(null, "", link.getAttribute("href"));
      window.dispatchEvent(new CustomEvent("location-changed", { detail: { replace: false } }));
      return;
    }
    const planAction = event.target.closest("[data-plan-action]");
    if (planAction) {
      if (event.type !== "click") return;
      if (planAction.dataset.planAction === "arrange") {
        this._plan.editing = !this._plan.editing;
        this._renderPlanFrame();
      } else if (planAction.dataset.planAction === "auto") {
        if (this._arrangeLosses()) this._askArrange(true);
        else this._autoArrange();
      } else if (planAction.dataset.planAction === "auto-go") {
        this._autoArrange();
      } else if (planAction.dataset.planAction === "auto-keep") {
        this._askArrange(false);
      } else if (planAction.dataset.planAction === "outlines") {
        this._toggleOutlines();
      } else if (planAction.dataset.planAction === "sketch") {
        this._restoreSketch();
      } else if (planAction.dataset.planAction === "devices") {
        this._toggleOutlines("devices");
      } else if (planAction.dataset.planAction === "coverage") {
        const on = toggleCoverage(this._plan);
        planAction.textContent = `${on ? "Hide" : "Show"} coverage`;
        const plan = this._planElement();
        if (plan) {
          plan.coverage = on;
          plan._renderDrawn();
        }
      }
      return;
    }
    const rangeButton = event.target.closest("button[data-range]");
    if (rangeButton) {
      // Buttons fire click for Enter and Space themselves.
      if (event.type !== "click") return;
      // The range already shown: nothing to do (a chosen calendar day must
      // stay that day, not become a centred 24 h window).
      if (rangeButton.dataset.range === this._range) return;
      // Looking back, the new range keeps the same moment in the middle;
      // live stays live. From the stored range and end, not the drawn
      // model, so a change made while history is loading keeps it too.
      const end = this._timelineEnd;
      const centre = end !== null ? (windowStart(this._range, end) + end) / 2 : null;
      this._zoomTo(rangeButton.dataset.range, centre);
      return;
    }
    const navButton = event.target.closest("button[data-nav]");
    if (navButton) {
      if (event.type !== "click" || navButton.disabled) return;
      const step = navButton.dataset.nav;
      this._setTimelineEnd(
        step === "now" ? null : stepWindow(this._timelineEnd, this._range, step === "prev" ? -1 : 1)
      );
      return;
    }
    const pickDate = event.target.closest("button[data-pick-date]");
    if (pickDate) {
      if (event.type !== "click") return;
      const input = this._dateProxy;
      const box = pickDate.getBoundingClientRect();
      input.style.left = `${box.left}px`;
      input.style.top = `${box.bottom}px`;
      input.max = pickDate.dataset.max;
      input.value = pickDate.dataset.value;
      try {
        input.showPicker();
      } catch {
        // No showPicker (older browsers): show the field so it can be typed into.
        input.classList.add("typed");
        input.focus();
      }
      return;
    }
    const seriesGroup = event.target.closest("button[data-series-group]");
    if (seriesGroup) {
      if (event.type === "click") this._toggleSeriesGroup(seriesGroup.dataset.seriesGroup);
      return;
    }
    const seriesToggle = event.target.closest("button[data-series-toggle]");
    if (seriesToggle) {
      if (event.type === "click") this._toggleSeries(seriesToggle.dataset.seriesToggle);
      return;
    }
    const backfill = event.target.closest("[data-backfill]");
    if (backfill) {
      if (event.type === "click") this._backfill(backfill.dataset.backfill);
      return;
    }
    const setThreshold = event.target.closest("[data-set-threshold]");
    if (setThreshold) {
      if (event.type === "click") this._setThreshold(setThreshold.dataset.setThreshold, setThreshold.dataset.value);
      return;
    }
    const checkLink = event.target.closest("[data-check-area]");
    if (checkLink) {
      // The area's "Was this right?" list, opened (#788).
      if (event.type === "keydown" && event.key !== "Enter") return;
      event.preventDefault();
      this._areaName = checkLink.dataset.checkArea;
      this._detail = null;
      this._prompts.open = true;
      this._section = "timeline";
      this._showTab("area");
      this._revealedAt = undefined;
      this._toPrompts = Date.now() + PROMPTS_REVEAL_MS;
      this._revealPrompts();
      return;
    }
    const tabLink = event.target.closest("[data-tab]");
    if (tabLink) {
      // Enter follows the link as a click does; other keys (Space scrolls)
      // are left alone. Cancelling the keydown also cancels the browser's own
      // click from Enter, so it has to switch here (#824 review).
      if (event.type === "keydown" && event.key !== "Enter") return;
      event.preventDefault();
      this._showTab(tabLink.dataset.tab);
      return;
    }
    const neighbourRoom = event.target.closest("[data-neighbour-area]");
    if (neighbourRoom) {
      // A button, so Enter and Space arrive as clicks. Already on the Area tab.
      if (event.type !== "click") return;
      this._selectArea(neighbourRoom.dataset.neighbourArea);
      // The button goes with the old room: keep the keyboard on the new one's tab.
      this._areaPicker?.querySelector("ha-tab-group-tab[active]")?.focus();
      return;
    }
    const unfold = event.target.closest("[data-acc-toggle]");
    if (unfold) {
      // A button, so Enter and Space arrive as clicks.
      if (event.type === "click") toggleRow(unfold, this._open);
      return;
    }
    const areaLink = event.target.closest("[data-area]");
    if (areaLink) {
      event.preventDefault();
      if (this._tab === "health") this._section = this._healthSection(areaLink);
      this._areaName = areaLink.dataset.area;
      this._detail = null;
      this._showTab("area");
      return;
    }
    const row = event.target.closest("li[data-entity]");
    // A click anywhere on the row; Enter or Space on a control inside it.
    if (row && (event.type === "click" || event.target.closest("[data-more]"))) {
      event.preventDefault?.();
      this._moreInfo(row.dataset.entity);
    }
  }

  /**
   * Run the backfill action for one area (by HA area id) and show what it
   * did in the tracker card. Its replay and fit take seconds per room.
   */
  async _backfill(areaId) {
    if (this._backfillState.running) return;
    if (this._hass.connection && this._hass.connection.connected === false) {
      // Not sent at all: say so, rather than "it carries on" (#928).
      this._backfillState = {
        running: null, area: areaId, result: null,
        error: "Not connected to Home Assistant. Try again once the connection is back.",
      };
      this._renderContent();
      return;
    }
    this._backfillState = { running: areaId, result: null, error: null };
    this._renderContent();
    try {
      const reply = await this._hass.callWS({
        type: "call_service",
        domain: "area_occupancy",
        service: "backfill_room_tracker",
        service_data: { area_id: areaId },
        return_response: true,
      });
      const areas = reply?.response?.areas || {};
      this._backfillState = { running: null, area: areaId, result: Object.values(areas)[0] || null, error: null };
    } catch (err) {
      if (connectionLost(err)) {
        // The service carries on on the server (#928): fetch the area once
        // the connection is back rather than now, when it would fail too.
        this._backfillState = { running: null, area: areaId, result: null, error: null, lost: true };
        this._renderContent();
        // Left the page meanwhile: nothing to update when it's back (#961).
        if (!this._hass.connection || !this.isConnected) return;
        this._onReconnect("backfill", () => {
          // Back: the card's fresh data replaces the notice.
          if (this._backfillState.area === areaId && this._backfillState.lost) {
            this._backfillState = { ...this._backfillState, lost: false };
          }
          this._fetchArea(true);
        });
        return;
      }
      this._backfillState = { running: null, area: areaId, result: null, error: errorText(err) };
    }
    this._fetchArea(true); // show the new tracker straight away
    this._renderContent();
  }

  _moreInfo(entityId) {
    this.dispatchEvent(
      new CustomEvent("hass-more-info", {
        detail: { entityId },
        bubbles: true,
        composed: true,
      })
    );
  }
}

if (!customElements.get("area-occupancy-panel")) {
  customElements.define("area-occupancy-panel", AreaOccupancyPanel);
}
