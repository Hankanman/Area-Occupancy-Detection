// Placing devices (#936): the column beside the floor plan, and how the page
// joins it to the plan. The column holds the tray of devices not on the plan
// yet and, under it, the picked device's bar, so the bar never moves a row
// under the pointer. It is beside the plan (below it when there isn't the
// width, with the bar first), never above, so nothing it shows can move the
// plan either. It outlives the card's redraws, keeping the search and filter.

import { escape, redraft } from "./floor-plan-shared.js";
import { coverageOn } from "./floor-plan-coverage.js";
import { scroller } from "./floor-plan-frame.js";
import { dragging } from "./floor-plan-outline.js";
import { drawnFloors, shownPlain } from "./plan-geometry.js";
import { deviceSelector, planPoint } from "./floor-plan-placements.js";
import { NARROW_SCREEN, makeSheet, useSheets } from "./phone-sheet.js";
import { tapParts } from "./tap-choice.js";
import { KINDS, LIMITS, MAX_AUTO, MISSING, areaRooms, autoEligible, autoPlace, describe, filterDevices, groupDevices, kindInfo, mainEntity, missingReceivers, parseNumber, planRooms, roomSpots, sensorsNote, untouchedGuess, usualHeight } from "./placement-edit.js";
import { sheet } from "./styles.js";
import { errorText } from "./errors.js";

const UNPLACED = "area_occupancy/floor_plan/list_unplaced";
const SAVE = "area_occupancy/floor_plan/save_placement";
const DELETE = "area_occupancy/floor_plan/delete_placement";
const SAVE_MANY = "area_occupancy/floor_plan/save_placements";
const REMOVE_GUESSES = "area_occupancy/floor_plan/remove_guesses";

/** The bar's numbers: field and label. */
const FIELDS = {
  y: "Height (m)",
  rotation: "Heading (°)",
  fov: "Field of view (°)",
  reach: "Range (m)",
};

const HINT = `<p class="hint">Drag a device onto the plan, or select it and press the plan.</p>`;
// Nothing can be dragged out of a sheet.
const SHEET_HINT = `<p class="hint">Choose a device, then press the plan where it is.</p>`;

const style = sheet(`
:host { display: flex; flex-direction: column; gap: var(--ha-space-3, 12px);
  color: var(--primary-text-color); font-size: var(--ha-font-size-m, 14px); }
.box { border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-md, 8px); padding: var(--ha-space-3, 12px); }
/* Nothing here scrolls of itself: the place it stands in does. The hint, or
   the picked device's bar, comes above the list. */
.panel { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px) var(--ha-space-3, 12px); align-items: end; order: -1; }
[data-slot] { display: contents; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); margin: 0; }
.what { flex-basis: 100%; font-weight: var(--ha-font-weight-medium, 500); overflow-wrap: anywhere; }
.hint { flex-basis: 100%; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); margin: 0; font-weight: normal; }
.warn { flex-basis: 100%; margin: 0; padding: var(--ha-space-2, 8px); border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(in srgb, var(--warning-color, #ffa600) 14%, transparent); }
label { display: flex; flex-direction: column; gap: 4px; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
input, select { font: inherit; font-size: var(--ha-font-size-m, 14px); height: 40px; box-sizing: border-box; padding: 6px 8px;
  color: var(--primary-text-color); background: var(--card-background-color, transparent);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-sm, 4px); max-width: 100%; }
input[inputmode="decimal"] { width: 8.5em; }
button { font: inherit; cursor: pointer; border-radius: var(--ha-border-radius-sm, 4px); border: 1px solid transparent;
  background: transparent; color: var(--primary-color); min-height: 40px; padding: 6px 12px; }
button.primary { background: var(--primary-color); color: var(--text-primary-color, #fff); }
input:focus-visible, select:focus-visible, button:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 1px; }
.tray { display: flex; flex-direction: column; gap: var(--ha-space-2, 8px); }
.tray h3 { margin: 0; font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-medium, 500); }
.filters { display: flex; gap: var(--ha-space-2, 8px); }
.filters input { flex: 1 1 0; min-width: 0; }
.filters select { flex: 0 1 9em; min-width: 0; }
.auto { display: flex; flex-wrap: wrap; align-items: center; gap: var(--ha-space-2, 8px); }
.ask { flex-basis: 100%; }
.ask span { display: block; }
.receivers:empty { display: none; }
.receivers :is(button, span) { padding-inline: 6px; }
.receivers a { color: var(--primary-color); }
.receivers { overflow-wrap: anywhere; }
.receivers button { max-width: 100%; white-space: normal; text-align: start; text-decoration: underline; }
.warn a { color: var(--primary-color); }
[aria-disabled="true"] { opacity: 0.5; cursor: progress; }
/* Holds the hidden headings: without it they escape whatever scrolls the list
   and lengthen the page. */
.list { position: relative; }
h4 { margin: var(--ha-space-3, 12px) 0 var(--ha-space-1, 4px); font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-medium, 500); }
/* A row's icon says its kind: the heading is for screen readers, and the room
   it would take is for devices. */
h5 { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); margin: 0; }
ul { list-style: none; margin: 0; padding: 0; }
li { display: flex; align-items: stretch; }
.place { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); align-items: end; padding: var(--ha-space-2, 8px);
  border-inline-start: 3px solid var(--primary-color); background: var(--secondary-background-color); }
.place p { flex-basis: 100%; margin: 0; overflow-wrap: anywhere; }
.row { flex: 1; min-width: 0; display: flex; align-items: center; gap: var(--ha-space-3, 12px); text-align: start;
  color: var(--primary-text-color); min-height: 44px; -webkit-user-select: none; user-select: none; }
.row ha-icon { flex: none; --mdc-icon-size: 20px; color: var(--state-icon-color, #44739e); }
.row span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.row small { display: block; color: var(--secondary-text-color); overflow: hidden; text-overflow: ellipsis; }
@media (hover: hover) { .row:hover { background: var(--secondary-background-color); } }
.row[aria-pressed="true"] { background: var(--secondary-background-color); }
@media (pointer: coarse) { button, input, select { min-height: 44px; } }
.grip { flex: none; width: 44px; display: flex; align-items: center; justify-content: center; cursor: grab; touch-action: none;
  color: var(--secondary-text-color); -webkit-user-select: none; user-select: none; }
.ghost { position: fixed; z-index: 20; pointer-events: none; translate: -50% -50%; display: flex; gap: 6px; align-items: center;
  padding: 6px 12px; border-radius: 999px; white-space: nowrap; background: var(--card-background-color, #fff);
  border: 2px solid var(--primary-color); box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3); }
.ghost.off { border-style: dashed; opacity: 0.7; }
/* Below the plan "Placing" stays on screen while the plan is pressed. */
/* A short screen: more of it for the devices. */
@media (max-height: 800px) {
  .box { padding: var(--ha-space-2, 8px); }
  .auto .hint { display: none; }
  h4 { margin-block-start: var(--ha-space-2, 8px); }
  .row small { font-size: 11px; line-height: 1.2; }
  .panel.box { border: 0; padding-block: 0; }
}
:host([below]) .tray { height: 70vh; min-height: 320px; }
:host([below]) .list { flex: 1; min-height: 0; overflow-y: auto; }
:host([below]) .place { position: fixed; inset-inline: 0; inset-block-end: 0; z-index: 30; border-inline-start: 0;
  border-block-start: 3px solid var(--primary-color); background: var(--card-background-color, #fff); box-shadow: 0 -4px 12px rgba(0, 0, 0, 0.2); }
/* A narrow screen (#940): the list is in a bottom sheet, and a bar at the foot
   of the screen opens it, or names the device being placed. */
:host([sheets]) .tray { flex: 1; height: auto; min-height: 0; overflow-y: auto; overscroll-behavior: contain;
  border: 0; border-radius: 0; padding-block-start: 0; }
:host([sheets]) .list { flex: none; overflow: visible; }
:host([sheets]) .grip { display: none; }
.tray .head { position: sticky; inset-block-start: 0; z-index: 1; display: flex; align-items: center; gap: var(--ha-space-2, 8px);
  padding-block-start: var(--ha-space-4, 16px); background: var(--ha-bottom-sheet-surface-background, var(--card-background-color, #fff)); }
.head h3 { flex: 1; }
.head button { min-width: 44px; min-height: 44px; }
.tray > * { flex: none; }
.dock { position: fixed; inset-inline: 0; inset-block-end: 0; z-index: 30; box-sizing: border-box;
  padding: var(--ha-space-2, 8px); padding-block-end: calc(var(--ha-space-2, 8px) + var(--safe-area-inset-bottom, 0px));
  /* A notch is on one side of the screen, whichever way the text reads. */
  padding-left: calc(var(--ha-space-2, 8px) + var(--safe-area-inset-left, 0px));
  padding-right: calc(var(--ha-space-2, 8px) + var(--safe-area-inset-right, 0px));
  background: var(--card-background-color, #fff); border-block-start: 1px solid var(--divider-color); box-shadow: 0 -4px 12px rgba(0, 0, 0, 0.2); }
.dock > button { width: 100%; min-height: 44px; }
:host([sheets]) .dock .place { position: static; padding: 0; border: 0; box-shadow: none; }
.dock .place label { flex: 1 1 10em; min-width: 0; }
`);

const option = (value, label, chosen) => `<option value="${escape(value)}"${value === chosen ? " selected" : ""}>${escape(label)}</option>`;

/** How near the window's edge a drag scrolls the page, and by how much. */
const EDGE = 90;
const SCROLL_STEP = 14;
/** A second tap this soon is the first one's, however fast the sheet came up. */
const DOUBLE_TAP_MS = 400;
/** Longer than a sheet takes to slide up, should it never say it has. */
const SLIDE_UP_MS = 700;
const GONE = "The room chosen is no longer on the plan. Choose another.";

class AodDeviceTray extends HTMLElement {
  constructor() {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.adoptedStyleSheets = [style];
    root.innerHTML = `<p class="sr" role="status" aria-live="polite"></p>
      <div class="tray box"><h3></h3>
        <div class="filters"><input type="search" placeholder="Search" aria-label="Search devices">
          <select aria-label="Kind"></select></div>
        <div class="auto"><button type="button" class="primary" name="auto" hidden></button>
          <button type="button" name="guesses" hidden></button><p class="hint" hidden></p>
          <div class="ask" role="alertdialog" aria-label="Remove guesses?" aria-describedby="ask-says" hidden>
            <span id="ask-says"></span><button type="button" name="guesses-go">Remove</button>
            <button type="button" name="guesses-keep">Keep</button></div></div>
        <div class="receivers"></div>
        <div class="list"></div></div>
      <div class="panel box"></div>`;
    this.filter = { search: "", kind: "" };
    this.areaName = (id) => id ?? "";
    this.at = () => null;
    root.addEventListener("input", (e) => {
      if (e.target.type !== "search") return;
      this.filter.search = e.target.value;
      this.render();
    });
    root.addEventListener("change", (e) => this._onChange(e));
    root.addEventListener("click", (e) => this._onClick(e));
    root.addEventListener("keydown", (e) => this._onKey(e));
    root.addEventListener("pointerdown", (e) => this._onPointerDown(e));
    // The lesson of the door editor: without this a finger on a grip scrolls.
    root.addEventListener("touchstart", (e) => e.target.closest?.(".grip") && e.preventDefault(), { passive: false });
    // Escape stops "Placing" wherever the focus is, the plan and the page too.
    this._escape = (e) => {
      if (e.key !== "Escape" || !this.holding || e.defaultPrevented) return;
      e.preventDefault();
      this._ask({ do: "hold", device: null });
    };
  }

  connectedCallback() {
    globalThis.addEventListener?.("keydown", this._escape);
    // Turning a phone or resizing a window crosses the breakpoint.
    this._narrowness ??= globalThis.matchMedia?.(NARROW_SCREEN);
    this._narrowness?.addEventListener(
      "change",
      (this._turned ??= () => {
        this.render();
        // Even when nothing may be redrawn just now.
        this._reserve();
      })
    );
    // The bar may wrap to more rows, or fewer: the room kept for it follows.
    if (globalThis.ResizeObserver) this._sizes ??= new ResizeObserver(() => this._reserve());
    if (this._dock) this._sizes?.observe(this._dock);
  }

  disconnectedCallback() {
    globalThis.removeEventListener?.("keydown", this._escape);
    this._narrowness?.removeEventListener("change", this._turned);
    this._cancelDrag?.();
    this._sizes?.disconnect();
    // A dialog taken off the page is no longer modal: don't leave it open.
    if (this._sheet) this._sheet.open = false;
  }

  /** The list into a bottom sheet on a narrow screen, and back. */
  _arrange() {
    const on = useSheets();
    if (on === Boolean(this._sheet)) return;
    const root = this.shadowRoot;
    const tray = root.querySelector(".tray");
    const heading = tray.querySelector("h3");
    tray.querySelector(".place")?.remove();
    this.toggleAttribute("sheets", on);
    this._key = undefined;
    if (!on) {
      tray.querySelector(".head").replaceWith(heading);
      root.querySelector(".panel").before(tray);
      this._ready();
      this._sizes?.disconnect();
      this._sheet.remove();
      this._dock.remove();
      this._sheet = this._dock = null;
      return;
    }
    const head = document.createElement("div");
    head.className = "head";
    const close = document.createElement("button");
    close.type = "button";
    close.name = "dismiss";
    close.textContent = "Close";
    heading.before(head);
    head.append(heading, close);
    this._sheet = makeSheet("Devices to place");
    // Not the search box: a phone would raise its keyboard over the list.
    this._shown = () => close.focus({ preventScroll: true });
    this._sheet.addEventListener("after-show", () => this._readyIn(DOUBLE_TAP_MS - (Date.now() - this._opened)));
    this._sheet.addEventListener("closed", () => {
      this._ready();
      this._dockFocus();
    });
    this._sheet.append(tray);
    this._dock = document.createElement("div");
    this._dock.className = "dock";
    this._dockKey = undefined;
    root.append(this._sheet, this._dock);
    this._sizes?.observe(this._dock);
  }

  /** Room at the foot of the plan for the bar, as high as it now is. */
  _reserve() {
    const plan = this.closest?.("aod-floor-plan");
    if (!plan) return;
    plan.toggleAttribute("docked", Boolean(this._dock));
    const height = this._dock?.offsetHeight;
    if (height) plan.style.setProperty("--aod-dock", `${height}px`);
    else plan.style.removeProperty("--aod-dock");
  }

  /**
   * Up comes the list: inert until it has stopped, or a second tap on the bar
   * would pick whichever row slid under the finger.
   */
  _open() {
    const tray = this.shadowRoot.querySelector(".tray");
    tray.inert = true;
    this._opened = Date.now();
    this._readyIn(SLIDE_UP_MS);
    this._sheet.open = true;
  }

  _readyIn(ms) {
    clearTimeout(this._sliding);
    this._sliding = setTimeout(() => this._ready() && this._shown(), Math.max(0, ms));
  }

  /** The list takes presses again. True if it wasn't. */
  _ready() {
    clearTimeout(this._sliding);
    const tray = this.shadowRoot.querySelector(".tray");
    if (!tray?.inert) return false;
    tray.inert = false;
    return true;
  }

  _shut() {
    if (this._sheet) this._sheet.open = false;
  }

  /**
   * Ask the page for the Bermuda guide. A phone's sheet is modal, so the guide
   * would open behind it: it shuts first.
   */
  _askBermuda() {
    let asked = false;
    const ask = () => {
      if (asked) return;
      asked = true;
      this.dispatchEvent(new CustomEvent("aod-bermuda", { bubbles: true, composed: true }));
    };
    const sheet = this._sheet;
    if (!sheet?.open) return ask();
    sheet.addEventListener("closed", ask, { once: true });
    sheet.open = false;
    // Should it never say it has.
    setTimeout(ask, SLIDE_UP_MS);
  }

  /** Back where the guide was asked for: the button, or on a phone the bar. */
  focusBermuda() {
    if (this._sheet) return this._dockFocus();
    this.shadowRoot.querySelector('button[name="bermuda"]')?.focus();
  }

  _dockFocus() {
    this._dock?.querySelector("select, button")?.focus({ preventScroll: true });
  }

  /** The bar: the way into the list, or the device being placed. */
  _renderDock() {
    const id = this.holding?.device_id ?? null;
    // The rooms are in the controls: one added, renamed or removed redraws.
    const controls = id ? this._placeControls() : "";
    const chosen = this._dockFor === id ? this._dock.querySelector("select")?.value : "";
    const kept = Boolean(chosen) && planRooms(this.data.building).some((r) => r.id === chosen);
    if (this._dockFor !== id) this._gone = "";
    else if (chosen && !kept) this.say((this._gone = GONE));
    const said = this.refused || this._gone;
    const key = id ? JSON.stringify([id, said, controls]) : "";
    if (this._dockKey !== key) {
      const focused = this._dock.contains(this.shadowRoot.activeElement);
      const warn = said ? `<p class="warn">${escape(said)}</p>` : "";
      this._dock.innerHTML = id
        ? `<div class="place" data-for="${escape(id)}">${warn}${controls}</div>`
        : `<button type="button" class="primary" name="devices" aria-haspopup="dialog"></button>`;
      this._dockKey = key;
      this._dockFor = id;
      if (kept) this._dock.querySelector("select").value = chosen;
      if (focused) this._dockFocus();
    }
    const open = this._dock.querySelector('[name="devices"]');
    if (open) open.textContent = this.unplaced ? `Devices to place (${this.available().length})` : "Finding devices…";
  }

  _ask(detail) {
    this.dispatchEvent(new CustomEvent("plan-device", { detail, bubbles: true, composed: true }));
  }

  /** Tell a screen reader, through the one live region. */
  say(text) {
    const region = this.shadowRoot.querySelector(".sr");
    if (region && text) region.textContent = text;
  }

  _device(id) {
    return this.available().find((d) => d.device_id === id) ?? null;
  }

  _placement() {
    return (this.data?.placements || []).find((p) => p.id === this.picked) ?? null;
  }

  /**
   * What is still to place. The list from the server may be older than the
   * plan, or than a save on its way, so what's on either is left out.
   */
  available() {
    const gone = new Set((this.placing ?? []).map((entry) => entry.device.device_id));
    for (const p of this.data?.placements || []) if (!p.entity_id) gone.add(p.device_id);
    return (this.unplaced || []).filter((d) => !gone.has(d.device_id));
  }

  /** The devices the search and filter show. */
  shown() {
    return filterDevices(this.available(), this.filter, this.areaName);
  }

  /** Draw what changed. Nothing is redrawn under a finger that's dragging. */
  render() {
    if (this._dragging || !this.data) return;
    this._arrange();
    this._renderPanel();
    this._renderList();
    // Not until the list is in: it says how many.
    if (this.unplaced) this._renderAuto();
    this._reserve();
  }

  /**
   * "Auto-place" and "Remove guesses". The buttons are kept and changed in
   * place, so the focus stays on one; a busy one is only marked disabled.
   * While removing is asked about, the question stands where they were.
   */
  _renderAuto() {
    const root = this.shadowRoot;
    const [auto, guesses] = ["auto", "guesses"].map((name) => root.querySelector(`.auto [name="${name}"]`));
    const shown = this.shown();
    const eligible = autoEligible(this.data.building, this.data.placements, shown).length;
    const count = (this.data.placements || []).filter(untouchedGuess).length;
    const devices = (n) => `${n} device${n === 1 ? "" : "s"}`;
    const set = (node, text, visible) => {
      node.textContent = text;
      node.hidden = !visible;
      node.setAttribute?.("aria-disabled", String(Boolean(this.busy)));
    };
    const ask = root.querySelector(".auto .ask");
    if (!count) this.asking = false;
    const focused = [auto, guesses].find((node) => node === root.activeElement) ?? (ask?.contains(root.activeElement) ? ask : null);
    set(auto, this.busy ? "Working…" : eligible > MAX_AUTO ? `Auto-place ${MAX_AUTO} of ${devices(eligible)}` : `Auto-place ${devices(eligible)}`, eligible || this.busy);
    set(guesses, `Remove ${count} guess${count === 1 ? "" : "es"}`, count);
    const left = shown.length - eligible;
    const hint = root.querySelector(".auto p");
    hint.hidden = !eligible;
    if (ask) ask.hidden = !this.asking;
    if (this.asking) {
      auto.hidden = guesses.hidden = hint.hidden = true;
      const one = count === 1;
      ask.querySelector("span").textContent = `Remove ${count} guess${one ? "" : "es"}? ${one ? "That device comes" : "Those devices come"} off the plan and back to the list. Devices you've placed, changed or marked as right stay. This can't be undone.`;
    }
    hint.textContent = `Into their rooms, spread out, and marked as guesses.${left ? ` ${devices(left)} shown ${left === 1 ? "has" : "have"} no room to go in, or ${left === 1 ? "is" : "are"} partly placed.` : ""}`;
    // Hiding the focused one would drop the focus on the page.
    if (!this.asking && focused?.hidden) {
      const other = [auto, guesses].find((node) => !node.hidden);
      if (other) other.focus({ preventScroll: true });
      else this.focusSearch();
    }
  }

  /** Where devices are, counting those on their way there, so no two are given one spot. */
  _taken() {
    const coming = (this.placing ?? []).map((entry) => entry.at).filter(Boolean);
    return [...(this.data.placements || []), ...coming];
  }

  /** Every spot is looked for only now, when it's asked for. */
  _autoPlace() {
    const { building, placements } = this.data;
    const shown = autoEligible(building, placements, this.shown());
    const { places } = autoPlace(building, this._taken(), shown);
    const short = Math.min(shown.length, MAX_AUTO) - places.length;
    const left = shown.length - places.length;
    const note = !left ? "" : short ? `${left} left: some rooms have no free spot.` : `${left} left: ${MAX_AUTO} at a time.`;
    // What it did, or why not, is on the plan and under it.
    this._shut();
    if (places.length) this._ask({ do: "auto", places, note });
    else {
      this.refused = note || "There is nothing to auto-place.";
      this.say(this.refused);
      this.render();
    }
  }

  /** Called by dragging() after a cancelled drag. */
  _renderDrawn() {
    this.render();
  }

  /** Bermuda's receivers still to place (#1076), each picked as a row is. */
  _renderReceivers() {
    const node = this.shadowRoot.querySelector(".receivers");
    if (!node) return;
    const names = missingReceivers(this.data, this.placing).map((r) =>
      this._device(r.device_id)
        ? `<button type="button" name="receiver" data-device="${escape(r.device_id)}">${escape(r.name)}</button>`
        : `<span>${escape(r.name)}</span>`
    );
    const note = (names.length ? `<p class="hint">${MISSING} ${names.join(" ")}</p>` : "") + sensorsNote(this.data);
    const html = note && this.data.bermuda ? `${note}<button type="button" name="bermuda">Set up Bermuda</button>` : note;
    if (this._receivers !== html) node.innerHTML = this._receivers = html;
  }

  _renderList() {
    this._renderReceivers();
    const root = this.shadowRoot;
    const rooms = areaRooms(this.data.building);
    const available = this.available();
    const shown = this.shown();
    const total = available.length;
    const title = !this.unplaced
      ? "Finding devices…"
      : `${total} device${total === 1 ? "" : "s"} not on the plan${shown.length === total ? "" : `, ${shown.length} shown`}`;
    const heading = root.querySelector(".tray h3");
    if (heading.textContent !== title) heading.textContent = title;
    const kinds = new Map();
    for (const d of available) kinds.set(d.kind, (kinds.get(d.kind) ?? 0) + 1);
    if (this.filter.kind && !kinds.has(this.filter.kind)) kinds.set(this.filter.kind, 0);
    const select = root.querySelector(".filters select");
    const options =
      option("", "All kinds", this.filter.kind) +
      [...kinds]
        .sort((a, b) => kindInfo(a[0]).label.localeCompare(kindInfo(b[0]).label))
        .map(([kind, n]) => option(kind, `${kindInfo(kind).label} (${n})`, this.filter.kind))
        .join("");
    // Compared with what was last written: rebuilding would close an open list,
    // and lose the list's scroll.
    if (this._options !== options) select.innerHTML = this._options = options;
    const list = root.querySelector(".list");
    const html = this._listHtml(shown, rooms) || (this.unplaced ? `<p class="hint">${total ? "Nothing matches." : "Every device is on the plan."}</p>` : "");
    if (this._list !== html) {
      const top = list.scrollTop;
      list.innerHTML = this._list = html;
      list.scrollTop = top;
    }
    this._markHolding();
  }

  /** The kind's icon, but CO2 as the plan shows it, not a thermometer. */
  _rowIcon(d) {
    const main = d.kind === "environment" ? mainEntity(this.hass, { device_id: d.device_id, kind: d.kind }) : null;
    return this.hass?.states?.[main]?.attributes?.device_class === "carbon_dioxide" ? "mdi:molecule-co2" : kindInfo(d.kind).icon;
  }

  _listHtml(shown, rooms) {
    const row = (d) => {
      const sub = [d.manufacturer, d.model].filter(Boolean).join(" ") + (d.placed_entities?.length ? " · partly placed" : "");
      const name = d.name || kindInfo(d.kind).label;
      return `<li>
          <button type="button" class="row" data-device="${escape(d.device_id)}" aria-pressed="false">
            <ha-icon icon="${this._rowIcon(d)}"></ha-icon><span>${escape(name)}<small>${escape(sub)}</small></span></button>
          <span class="grip" data-device="${escape(d.device_id)}" title="Drag onto the plan"><ha-icon icon="mdi:drag"></ha-icon></span></li>`;
    };
    return groupDevices(shown, this.areaName, (id) => rooms.has(id))
      .map(
        (area) => `<section class="area"><h4>${escape(area.name)}${area.area_id && !area.onPlan ? " (no room on the plan)" : ""}</h4>${area.kinds
          .map((k) => `<h5>${escape(kindInfo(k.kind).label)}</h5><ul>${k.devices.map(row).join("")}</ul>`)
          .join("")}</section>`
      )
      .join("");
  }

  /**
   * The held device's row is marked, with "Room" and "Place in room" straight
   * after it, without rebuilding the list: nothing moves under the pointer.
   */
  _markHolding() {
    if (this._sheet) return this._renderDock();
    const root = this.shadowRoot;
    const list = root.querySelector(".list");
    if (!list.querySelector) return;
    const id = this.holding?.device_id ?? null;
    const rowOf = (device) => (device ? list.querySelector(`.row[data-device="${CSS.escape(device)}"]`) : null);
    const old = list.querySelector(".place");
    const row = rowOf(id);
    if (old && old.dataset.for === id) return;
    if (old) {
      const focused = old.contains(root.activeElement);
      const back = rowOf(old.dataset.for);
      back?.setAttribute("aria-pressed", "false");
      old.remove();
      if (focused) (back ?? root.querySelector('input[type="search"]')).focus({ preventScroll: true });
    }
    if (!id) return;
    row?.setAttribute("aria-pressed", "true");
    // Filtered out of the list, it goes at the top instead.
    if (row) row.parentElement.insertAdjacentHTML("afterend", `<li class="place" data-for="${escape(id)}">${this._placeControls()}</li>`);
    else list.insertAdjacentHTML("afterbegin", `<div class="place" data-for="${escape(id)}">${this._placeControls()}</div>`);
  }

  _placeControls() {
    const rooms = planRooms(this.data.building);
    const own = areaRooms(this.data.building).get(this.holding.area_id);
    const floors = new Set(rooms.map((r) => r.floor_id)).size;
    const label = (r) => `${this.areaName(r.area_id) || r.name || "A room"}${floors > 1 && r.floor_name ? `, ${r.floor_name}` : ""}`;
    return `<p>Placing ${escape(this.holding.name || kindInfo(this.holding.kind).label)}. Press the plan where it is, or choose a room.</p>
      <label>Room<select name="room">${rooms.map((r) => option(r.id, label(r), own?.id ?? rooms[0]?.id)).join("")}</select></label>
      <button type="button" class="primary" name="put">Place in room</button>
      <button type="button" name="cancel">Cancel</button>`;
  }

  /** A field the user is in, or has typed in and not saved: leave it alone. */
  _holds(slot) {
    const field = slot.querySelector("input, select");
    return Boolean(field && (field === this.shadowRoot.activeElement || (field.defaultValue !== undefined && field.value !== field.defaultValue)));
  }

  /** The bar, a part at a time, so a refresh changes only what may be changed. */
  _renderPanel() {
    const root = this.shadowRoot;
    const panel = root.querySelector(".panel");
    const placement = this.holding ? null : this._placement();
    const key = placement?.id ?? "";
    // A refusal of the column's own stays until the next change or another
    // device: the page's note comes and goes with each refresh.
    if (this._key !== key) this.refused = "";
    const said = this.refused || this.note;
    const note = said ? `<p class="warn">${escape(said)}</p>` : "";
    const parts = [["note", note], ...(placement ? this._deviceParts(placement) : [["hint", this._sheet ? SHEET_HINT : HINT]])];
    if (this._key !== key) {
      const focused = panel.contains?.(root.activeElement);
      this._key = key;
      this._parts = new Map(parts);
      panel.innerHTML = parts.map(([name, html]) => `<div data-slot="${name}">${html}</div>`).join("");
      if (focused) this.focusSearch();
      return;
    }
    for (const [name, html] of parts) {
      if (this._parts.get(name) === html) continue;
      const slot = panel.querySelector(`[data-slot="${name}"]`);
      // A refused choice goes back even under the focus, which stays.
      const forced = this._forced?.delete(name) && slot?.querySelector("select");
      if (!slot || (!forced && this._holds(slot))) continue;
      const focused = slot.contains?.(root.activeElement);
      slot.innerHTML = html;
      this._parts.set(name, html);
      // The button pressed has gone ("Use the usual"): on to what it filled in.
      // "It's right" goes on to the kind: a text box would raise a keyboard.
      if (focused) (slot.querySelector("button, input, select") ?? panel.querySelector(name === "guess" ? '[name="kind"]' : '[name="y"]'))?.focus({ preventScroll: true });
    }
  }

  _deviceParts(p) {
    const { name, problem } = describe(p);
    const info = kindInfo(p.kind);
    const floor = (this.data.building.floors || []).find((f) => f.id === p.floor_id);
    const room = (floor?.rooms || []).find((r) => r.id === p.room_id);
    const where = room ? `In ${this.areaName(room.area_id) || room.name || "a room"}` : "Not inside one room";
    const usual = usualHeight(p.kind, floor);
    const number = (field, value, placeholder) => `<label>${FIELDS[field]}<input name="${field}" type="text" inputmode="decimal" autocomplete="off"
          value="${typeof value === "number" ? Number(value) : ""}" placeholder="${escape(placeholder)}" data-device="${escape(p.id)}"></label>`;
    // What the user didn't say shows only as a placeholder, never as a value.
    const assumed = (value, marked) => (marked ? [null, `${value}, assumed`] : [value, "not said"]);
    const directional = info.directional || [p.rotation, p.fov, p.reach].some((v) => typeof v === "number");
    const kinds = option("", p.kind_default ? `${info.label} (assumed)` : "Work it out", p.kind_default ? "" : p.kind) +
      Object.entries(KINDS).map(([k, { label }]) => option(k, label, p.kind_default ? "" : p.kind)).join("") +
      (!p.kind_default && p.kind && !Object.hasOwn(KINDS, p.kind) ? option(p.kind, info.label, p.kind) : "");
    // One floor shows at a time, so another is chosen here rather than
    // dragged to.
    // Only floors the plan shows, so nothing is moved out of sight, and the
    // one the device is on, shown or not.
    const floors = drawnFloors(this.data.building, this.data.areas, this.data.floors).filter((f) => shownPlain(f) || f.id === p.floor_id);
    if (floor && !floors.some((f) => f.id === floor.id)) floors.push({ id: floor.id, name: this.data.floors?.find((f) => f.floor_id === floor.ha_floor)?.name || floor.name });
    const onFloor = floors.length > 1
      ? `<label>Floor<select name="floor_id" data-device="${escape(p.id)}">${floors.map((f) => option(f.id, f.name || "Unnamed floor", p.floor_id)).join("")}</select></label>`
      : "";
    return [
      ["what", `<div class="what">${escape(name)}<p class="hint">${escape(where)}</p></div>`],
      ["floor_id", onFloor],
      ["problem", !problem ? "" : p.orphaned || p.disabled
        ? `<p class="warn">${escape(problem)}. It stays here until you remove it.</p>`
        : `<p class="warn">${escape(problem)} <a href="/config/devices/device/${encodeURIComponent(p.device_id)}" data-navigate>Open its device page</a></p>`],
      ["guess", p.estimated ? `<p class="hint">Its position is a guess. Move it to where it is, or say it's right.</p><button type="button" name="confirm">It's right</button>` : ""],
      ["kind", `<label>Kind<select name="kind" data-device="${escape(p.id)}">${kinds}</select></label>`],
      ["y", number("y", p.y, "not said")],
      ["usual", typeof p.y !== "number" && usual !== null ? `<button type="button" name="usual" data-height="${usual}">Use the usual ${usual} m</button>` : ""],
      ["rotation", directional ? number("rotation", p.rotation, "not said") : ""],
      ["fov", directional ? number("fov", ...assumed(p.fov, p.fov_default)) : ""],
      ["reach", directional ? number("reach", ...assumed(p.reach, p.reach_default)) : ""],
      ["heading", directional ? `<p class="hint">Heading 0 faces down the plan, 90 left.</p>` : ""],
      ...tapParts(this.hass, p),
      ["actions", `<button type="button" name="remove">Remove from the plan</button> <button type="button" name="close">Close</button>`],
    ];
  }

  /** A field of the bar changed: only that one is saved; emptied, forgotten. */
  _onChange(event) {
    const field = event.target;
    if (field.closest(".filters")) {
      if (field.type !== "search") {
        this.filter.kind = field.value;
        this.render();
      }
      return;
    }
    const name = field.getAttribute("name");
    const id = field.dataset.device;
    if (!id) return;
    if (name === "floor_id") {
      // The same place, a floor up or down: the floors are drawn in one frame.
      this._ask({ do: "save", placement: { id, floor_id: field.value, estimated: false } });
      return;
    }
    if (name === "kind" || name === "tap") {
      this._ask({ do: "save", placement: { id, [name]: field.value || null } });
      return;
    }
    const [min, max] = LIMITS[name];
    const what = FIELDS[name].replace(/ \(.*/, "");
    let value = parseNumber(field.value);
    if (name === "rotation" && typeof value === "number") value = ((value % 360) + 360) % 360;
    if (value === undefined || (value !== null && !(value >= min && value <= max))) {
      this.refused = value === undefined ? `${what} takes a number, such as 1.5. It hasn't been changed.` : `${what} goes from ${min} to ${max}.`;
      this.say(this.refused);
      this.render();
      return;
    }
    this.refused = "";
    // Saved, so a refresh may draw over it again.
    field.value = field.defaultValue = value === null ? "" : String(value);
    this._ask({ do: "save", placement: { id, [name]: value } });
  }

  _onClick(event) {
    const button = event.target.closest?.("button");
    if (!button) return this._follow(event);
    if (button.classList.contains("row")) {
      // A press that dragging() followed has been answered; a key's click
      // (no detail) never has.
      if (!(this._pressed && event.detail)) this._choose(this._device(button.dataset.device));
      return;
    }
    const name = button.getAttribute("name");
    if (button.getAttribute("aria-disabled") === "true") return;
    if (name === "bermuda") this._askBermuda();
    else if (name === "auto") this._autoPlace();
    else if (name === "guesses") this._askGuesses(true);
    else if (name === "guesses-keep") this._askGuesses(false);
    else if (name === "devices") this._open();
    else if (name === "dismiss") this._shut();
    else if (name === "guesses-go") this._removeGuesses();
    else if (name === "confirm") this._ask({ do: "save", placement: { id: this.picked, estimated: false } });
    else if (name === "cancel") this._ask({ do: "hold", device: null });
    else if (name === "close") this._ask({ do: "close" });
    else if (name === "remove") this._ask({ do: "delete", id: this.picked });
    else if (name === "usual") this._ask({ do: "save", placement: { id: this.picked, y: Number(button.dataset.height) } });
    else if (name === "receiver") {
      this._choose(this._device(button.dataset.device));
      // Its "Place in room" is by its row, perhaps far down the list.
      this.shadowRoot.querySelector(".place")?.scrollIntoView?.({ block: "nearest" });
    } else if (name === "put") this.putInRoom(this.shadowRoot.querySelector('select[name="room"]')?.value);
  }

  /** A link in here is out of the page's reach: navigate as it does. */
  _follow(event) {
    const link = event.target.closest?.("a[data-navigate]");
    if (!link) return;
    event.preventDefault();
    history.pushState(null, "", link.getAttribute("href"));
    globalThis.dispatchEvent(new CustomEvent("location-changed", { detail: { replace: false } }));
  }

  /** The safe answer has the focus, and what asked gets it back. */
  _askGuesses(asking) {
    this.asking = asking;
    this.render();
    this.shadowRoot.querySelector(`.auto [name="${asking ? "guesses-keep" : "guesses"}"]`)?.focus({ preventScroll: true });
  }

  _removeGuesses() {
    this.asking = false;
    this._shut();
    this._ask({ do: "remove-guesses" });
    this.render();
    const auto = this.shadowRoot.querySelector('.auto [name="auto"]');
    if (auto && !auto.hidden) auto.focus({ preventScroll: true });
    else this.focusSearch();
  }

  _choose(device) {
    const same = !device || this.holding?.device_id === device.device_id;
    // Out of the way, so the plan can be pressed.
    this._shut();
    this._ask({ do: "hold", device: same ? null : device });
  }

  /** Place the held device in a room without pressing the plan. */
  putInRoom(roomId) {
    const room = planRooms(this.data.building).find((r) => r.id === roomId);
    if (!room || !this.holding) return;
    const taken = this._taken().filter((p) => p.floor_id === room.floor_id).map((p) => [p.x, p.z]);
    const [spot] = roomSpots(room.points, taken, 1);
    if (spot) {
      // The page chose this spot, so it's a guess.
      this._ask({ do: "place", device: this.holding, at: { floor_id: room.floor_id, x: spot[0], z: spot[1], estimated: true } });
      return;
    }
    this.refused = "There is no free spot left in that room. Press the plan where the device is instead.";
    this.say(this.refused);
    this.render();
  }

  _onKey(event) {
    if (event.key === "Escape" && this.asking) {
      event.preventDefault();
      this._askGuesses(false);
      return;
    }
    if (event.key !== "Escape" || this.holding || !this.picked || !event.target.closest(".panel")) return;
    event.preventDefault();
    this._ask({ do: "close" });
  }

  /**
   * Drag from the tray onto the plan: with a mouse by the whole row, with a
   * finger by the grip, so the list still scrolls.
   */
  _onPointerDown(event) {
    // Another finger down mid-drag: a pinch, not a drag. It goes back.
    if (this._cancelDrag) {
      event.preventDefault();
      this._cancelDrag();
      return;
    }
    this._pressed = false;
    // Nothing can be dragged from a sheet onto the plan under it.
    if (this._sheet) return;
    const grip = event.target.closest?.(".grip");
    const source = grip ?? (event.pointerType === "mouse" ? event.target.closest?.(".row") : null);
    if (!source || event.button !== 0) return;
    const device = this._device(source.dataset.device);
    if (!device) return;
    this._pressed = true;
    let ghost = null;
    let point = null;
    // On a phone the plan is above the tray, often off screen: held near an
    // edge, a drag scrolls the page to it.
    let edge = 0;
    let scrolling = null;
    const scroll = () => {
      if (edge) scroller(this).scrollBy(0, edge * SCROLL_STEP);
      scrolling = requestAnimationFrame(scroll);
    };
    const end = () => {
      cancelAnimationFrame(scrolling);
      ghost?.remove();
      ghost = null;
    };
    dragging(this, event, {
      move: (e) => {
        if (!ghost) {
          ghost = document.createElement("div");
          ghost.className = "ghost";
          ghost.innerHTML = `<ha-icon icon="${kindInfo(device.kind).icon}"></ha-icon>${escape(device.name || kindInfo(device.kind).label)}`;
          this.shadowRoot.append(ghost);
          scroll();
        }
        point = [e.clientX, e.clientY];
        edge = e.clientY < EDGE ? -1 : e.clientY > innerHeight - EDGE / 2 ? 1 : 0;
        ghost.style.left = `${e.clientX}px`;
        ghost.style.top = `${e.clientY}px`;
        ghost.classList.toggle("off", !this.at(...point));
      },
      drop: () => {
        const dragged = Boolean(point);
        const at = dragged ? this.at(...point) : null;
        end();
        this.render();
        if (at) this._ask({ do: "place", device, at: { floor_id: at.floor_id, x: at.x, z: at.z } });
        // Not moved: a choice, as a click is.
        else if (!dragged) this._choose(device);
      },
      cancel: end,
    });
  }

  /**
   * A handle being dragged on the plan: its box follows. Set as the box's own
   * value, so a refresh doesn't take it for typing and leave it.
   */
  preview(id, field, value) {
    const input = this.shadowRoot.querySelector(`input[name="${field}"][data-device="${CSS.escape(id)}"]`);
    if (input) input.value = input.defaultValue = value === null ? "" : String(value);
  }

  /** Fields whose save was refused: draw them again, though the plan is the same. */
  forget(fields) {
    for (const name of fields) {
      this._parts?.delete(name);
      (this._forced ??= new Set()).add(name);
    }
  }

  /** A device picked on the plan: the place beside it is scrolled to its bar. */
  showBar() {
    // Below the plan, the page stays where it is.
    if (this.hasAttribute?.("below")) return;
    const panel = this.shadowRoot.querySelector(".panel");
    const column = scroller(this);
    if (column === globalThis.document?.scrollingElement) return;
    column.scrollTop += panel.getBoundingClientRect().top - column.getBoundingClientRect().top;
  }

  /** From a device on the plan to its bar, without Tab through the whole list. */
  focusBar() {
    this.shadowRoot.querySelector(".panel")?.querySelector("button, input, select")?.focus();
  }

  focusSearch() {
    // Shut away in its sheet, the search box can't have it.
    if (this._sheet && !this._sheet.open) return this._dockFocus();
    this.shadowRoot.querySelector('input[type="search"]')?.focus({ preventScroll: true });
  }
}

if (!customElements.get("aod-device-tray")) customElements.define("aod-device-tray", AodDeviceTray);

// --- The page's side of it (area-occupancy-panel.js) ---

/** Where the column goes: the plan's right-hand place (below it when stacked). */
export const DEVICES_SLOT = `<div data-device-tray slot="side"></div>`;

/** What the plan element is to show of the editor's state. */
export function planState(state, plan) {
  plan.devices = Boolean(state.devices);
  plan.picked = state.devices ? (state.picked ?? null) : null;
  plan.holding = state.devices ? (state.holding ?? null) : null;
  plan.coverage = coverageOn(state);
  plan.placing = state.devices ? (state.placing ?? []) : [];
  plan.style.cursor = plan.holding ? "crosshair" : "";
}

/** Before the card is replaced: which of the column or plan had the focus. */
export function holdFocus(page) {
  const state = page._plan;
  if (!state?.devices) return;
  state.trayFocus = state.tray?.shadowRoot.activeElement ?? null;
  const id = page._planElement()?.shadowRoot.activeElement?.dataset?.device;
  if (id) state.focus = id;
}

/** A card's slot renders a frame or two after it is made. */
const soon = (run) => (globalThis.requestAnimationFrame ? requestAnimationFrame(() => requestAnimationFrame(run)) : run());

/**
 * Give the focus back after a redraw, or on to the device just placed or
 * closed: never leave it on the page's body.
 */
function restoreFocus(page) {
  const state = page._plan;
  const { trayFocus } = state;
  const id = state.data.placements?.some((p) => p.id === state.focus) ? state.focus : null;
  if (!trayFocus && !id) return;
  state.trayFocus = null;
  if (id) state.focus = null;
  soon(() => {
    // Its button may have gone meanwhile (auto-place with nothing left).
    if (trayFocus?.isConnected && !trayFocus.hidden) trayFocus.focus({ preventScroll: true });
    else if (trayFocus) {
      const other = state.tray?.shadowRoot.querySelector(".auto button:not([hidden])");
      if (other) other.focus({ preventScroll: true });
      else state.tray?.focusSearch();
    }
    if (!id) return;
    // Only from where it was parked: never taken from something else in use.
    const at = state.tray?.shadowRoot.activeElement;
    if (!at || at.type === "search" || at.name === "devices") page._planElement()?.shadowRoot.querySelector(deviceSelector(id))?.focus({ preventScroll: true });
  });
}

/** Hand the column what it shows, making it or moving it into the card first. */
export function syncDevices(page) {
  const state = page._plan;
  const slot = state.devices ? page._content?.querySelector("[data-device-tray]") : null;
  if (!slot || !state.data) return;
  const tray = (state.tray ??= document.createElement("aod-device-tray"));
  if (tray.parentElement !== slot) slot.append(tray);
  if (state.unplacedFor !== state.data) {
    // Each plan fetched may have changed what's left to place.
    const fetched = (state.unplacedFor = state.data);
    page._hass
      .callWS({ type: UNPLACED })
      .then((reply) => {
        if (state.unplacedFor !== fetched) return;
        state.unplaced = reply.devices;
        state.listed = fetched;
        syncDevices(page);
      })
      .catch((err) => {
        if (state.unplacedFor !== fetched) return;
        state.note = `Couldn't list the devices: ${errorText(err)}`;
        state.listed = fetched;
        syncDevices(page);
      });
  }
  // Busy from the click until the plan saved after it and its list are in.
  if (state.auto?.from && state.auto.from !== state.data && state.listed === state.data) state.auto = null;
  const placements = state.data.placements || [];
  // On the plan now: no longer on its way.
  state.placing = (state.placing ?? []).filter((entry) => !placements.some((p) => p.id === entry.id));
  // Gone from the plan, or placed elsewhere: nothing left to have picked.
  if (state.picked && !state.saving && !state.loading && !placements.some((p) => p.id === state.picked)) state.picked = null;
  tray.areaName = (id) => page._hass.areas?.[id]?.name ?? state.data.areas.find((a) => a.area_id === id)?.area_name ?? "";
  tray.at = (x, y) => {
    const plan = page._planElement();
    return plan ? planPoint(plan, x, y) : null;
  };
  // Below the plan when the two don't fit side by side.
  const stacked = page._planElement()?.hasAttribute?.("stacked");
  if (stacked !== undefined) tray.toggleAttribute("below", stacked);
  const note = state.note ?? "";
  Object.assign(tray, { hass: page._hass, data: state.data, unplaced: state.unplaced ?? null, placing: state.placing, picked: state.picked ?? null, holding: state.holding ?? null, note, busy: Boolean(state.auto) });
  tray.render();
  // Once each: a refresh mustn't read the same note out again.
  if (state.say) tray.say(state.say);
  else if (note && note !== state.saidNote) tray.say(note);
  state.saidNote = note;
  state.say = "";
  restoreFocus(page);
}

/** The plan and the column again, after a change to what's picked or held. */
function refresh(page) {
  const plan = page._planElement();
  if (plan) {
    planState(page._plan, plan);
    if (!plan._dragging) plan._renderDrawn();
  }
  syncDevices(page);
}

/** Show the held device's floor; on a phone, where the plan may be far above, the plan too. */
function showPlan(page, device) {
  const plan = page._planElement();
  if (!plan) return;
  const room = areaRooms(page._plan.data.building).get(device.area_id);
  if (room) plan.showFloor?.(room.floor_id);
  if (page._plan.tray?.hasAttribute?.("below")) plan.scrollIntoView({ block: "center" });
}

/** A device's name as it is said: a placement's, or one still in the list. */
const named = (item) => (item ? item.name || kindInfo(item.kind).label : "The device");

/** What the plan or the column asks for. */
export function onPlanDevice(page, detail) {
  const state = page._plan;
  // Only the box follows a drag: nothing is saved, and the note stays.
  if (detail.do === "preview") {
    state.tray?.preview(detail.id, detail.field, detail.value);
    return;
  }
  state.note = "";
  const placed = (id) => (state.data?.placements || []).find((p) => p.id === id);
  const change = (message, kept, failed) =>
    page._changePlan(message, undefined, kept, (error) => {
      state.note = error;
      failed?.();
      const plan = page._planElement();
      // Back where the server has it, but for saves still on their way.
      if (plan) redraft(plan, state.pending ?? []);
      refresh(page);
      return true;
    });
  const { do: action } = detail;
  if (action === "pick") {
    state.picked = detail.id;
    if (detail.id) state.holding = null;
    const plan = page._planElement();
    if (plan) planState(state, plan);
    // No redraw of the plan: the press that picked may still be down.
    syncDevices(page);
    if (detail.id) state.tray?.showBar();
  } else if (action === "edit") {
    state.tray?.focusBar();
  } else if (action === "close") {
    state.focus = state.picked;
    state.picked = null;
    state.tray?.focusSearch();
    refresh(page);
  } else if (action === "hold") {
    state.holding = detail.device;
    if (detail.device) {
      state.picked = null;
      state.say = `Placing ${named(detail.device)}. Press the plan where it is, or choose a room.`;
    }
    refresh(page);
    if (detail.device) showPlan(page, detail.device);
  } else if (action === "place") {
    const entry = { device: detail.device, at: detail.at };
    state.holding = null;
    (state.placing ??= []).push(entry);
    // Parked in the search box until the plan shows it.
    state.tray?.focusSearch();
    refresh(page);
    // "Place in room" may be on another floor than the one shown.
    page._planElement()?.showFloor?.(detail.at.floor_id);
    change(
      { type: SAVE, placement: { device_id: detail.device.device_id, ...detail.at } },
      (reply) => {
        entry.id = state.picked = state.focus = reply.placement.id;
        state.say = `${named(detail.device)} placed.`;
        const plan = page._planElement();
        if (plan) planState(state, plan);
      },
      () => (state.placing = state.placing.filter((one) => one !== entry))
    );
  } else if (action === "save") {
    if (detail.placement.floor_id) page._planElement()?.showFloor?.(detail.placement.floor_id);
    syncDevices(page);
    const moved = "x" in detail.placement;
    const name = named(placed(detail.placement.id));
    // A floor without a place is the tray's Floor choice.
    const to = !moved && detail.placement.floor_id;
    const floor = to && (drawnFloors(state.data.building, state.data.areas, state.data.floors).find((f) => f.id === to)?.name || "another floor");
    const pending = (state.pending ??= new Set());
    pending.add(detail.placement);
    change(
      { type: SAVE, placement: detail.placement },
      () => {
        pending.delete(detail.placement);
        if (moved) state.say = `${name} moved.`;
        else if (to) state.say = `${name} moved to ${floor}.`;
      },
      () => {
        pending.delete(detail.placement);
        state.tray?.forget(Object.keys(detail.placement));
      }
    );
  } else if (action === "delete" && detail.id) {
    const name = named(placed(detail.id));
    state.picked = null;
    state.tray?.focusSearch();
    refresh(page);
    change({ type: DELETE, placement_id: detail.id }, () => (state.say = `${name} removed from the plan.`));
  } else if ((action === "auto" && detail.places?.length) || action === "remove-guesses") {
    if (state.auto) return;
    const run = (state.auto = {});
    state.holding = null;
    if (action === "remove-guesses" && placed(state.picked)?.estimated) state.picked = null;
    refresh(page);
    const message = action === "auto" ? { type: SAVE_MANY, placements: detail.places.map((p) => ({ ...p, estimated: true })) } : { type: REMOVE_GUESSES };
    const devices = (n) => `${n} device${n === 1 ? "" : "s"}`;
    change(
      message,
      (reply) => {
        // What's drawn now is older than this save: wait for the next.
        run.from = state.data;
        if (action !== "auto") {
          state.say = `${devices(reply.placement_ids.length)} removed from the plan.`;
          return;
        }
        const [first] = reply.refused;
        state.note = [detail.note, first ? `${reply.refused.length} couldn't be placed: ${first.reason}.` : ""].filter(Boolean).join(" ");
        state.say = `${devices(reply.ids.length)} auto-placed. ${state.note}`.trim();
      },
      () => (state.auto = null)
    );
  }
}
