/*!
 * Area Occupancy — the Occupancy page (#712)
 * ------------------------------------------
 * A sidebar panel registered by the integration (panel/page.py). Plain ES
 * modules, run as they are from a checkout and bundled into one file for a
 * release (#947); no dependencies. It reuses Home Assistant's own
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
 *
 * This file holds the element: its lifecycle, app bar, tabs, the overview
 * subscription and what is drawn when. Each tab's or job's methods are in a
 * page-*.js module (overview, area, tracker, insights, timeline, tags,
 * sheets, plan, input), put on the class at the end of this file. Imports go
 * one way: nothing imports this file.
 */

import { panelStyles } from "./styles.js";
import { alertHtml, escape, loadingHtml } from "./html.js";
import { accuracyStyle } from "./accuracy.js";
import { fitTiles, overviewStyle } from "./overview.js";
import { updatePeople } from "./people.js";
import { healthStyle } from "./health.js";
import { areaViewStyle, fitArea, sectionFromKey, updateArea } from "./area-view.js";
import { DEFAULT_RANGE, RANGES, timelineStyle, zoomInRange } from "./timeline.js";
import { tagsStyle } from "./tags.js";
import { errorText } from "./errors.js";
import { moreInfo } from "./live-actions.js";
import { neighbourStyle } from "./neighbours.js";
import { NeighbourHistory } from "./neighbour-history.js";
import "./floor-plan.js";
import { holdFocus, onPlanDevice, syncDevices } from "./plan-devices.js";
import { mountOutline } from "./floor-plan-osm.js";
import "./config.js";
import "./setup.js";
import "./house.js";
import "./bermuda-guide.js";
import { overviewMethods } from "./page-overview.js";
import { areaMethods } from "./page-area.js";
import { trackerMethods } from "./page-tracker.js";
import { INSIGHTS, INSIGHT_REFRESH_MS, insightMethods } from "./page-insights.js";
import {
  TIME_LAYERS,
  TIMELINE_REFRESH_MS,
  RANGE_STORAGE_KEY,
  SERIES_STORAGE_KEY,
  timelineMethods,
} from "./page-timeline.js";
import { tagMethods } from "./page-tags.js";
import { sheetMethods } from "./page-sheets.js";
import { planMethods } from "./page-plan.js";
import { inputMethods } from "./page-input.js";

const OVERVIEW = "area_occupancy/overview";
// A drag narrower than this (share of the graph) is a click, not a period.
const MIN_DRAG = 0.01;
// Between tries at a subscription the server refused.
const SUBSCRIBE_RETRY_MS = 5000;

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

  /** The loaded detail, if it is the room on show's. */
  get _shownDetail() {
    return this._detail?.area_name === this._areaName ? this._detail : null;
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

  /** Error, loading or empty states shared by every tab, else null. */
  _renderNotice() {
    if (this._error && !this._data?.areas?.length) {
      return alertHtml("error", "Could not load occupancy", this._error);
    }
    if (!this._data) {
      return loadingHtml();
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

  _moreInfo(entityId) {
    moreInfo(this, entityId);
  }
}

// The tabs' and jobs' methods, kept in modules of their own. No two may
// share a name, with each other or with the class (page_methods.test.mjs).
Object.assign(
  AreaOccupancyPanel.prototype,
  overviewMethods,
  areaMethods,
  trackerMethods,
  insightMethods,
  timelineMethods,
  tagMethods,
  sheetMethods,
  planMethods,
  inputMethods,
);

if (!customElements.get("area-occupancy-panel")) {
  customElements.define("area-occupancy-panel", AreaOccupancyPanel);
}
