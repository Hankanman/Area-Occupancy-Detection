// Placing devices (#936): the column beside the floor plan, and how the page
// joins it to the plan. The column holds the picked device's bar and the tray
// of devices not on the plan yet. It is beside the plan (below it when there
// isn't the width), never above, so nothing it shows can move the plan under
// a pointer. It outlives the card's redraws, keeping the search and filter.

import { escape } from "./floor-plan-shared.js";
import { deviceSelector, planPoint } from "./floor-plan-placements.js";
import { KINDS, areaRooms, describe, filterDevices, freeSpots, groupDevices, kindInfo, planRooms, usualHeight } from "./placement-edit.js";
import { sheet } from "./styles.js";

const UNPLACED = "area_occupancy/floor_plan/list_unplaced";
const SAVE = "area_occupancy/floor_plan/save_placement";
const DELETE = "area_occupancy/floor_plan/delete_placement";

/** The bar's numbers: field, label, lowest, highest, step. */
const FIELDS = {
  y: ["Height (m)", 0, 20, 0.05],
  rotation: ["Heading (°)", 0, 359, 5],
  fov: ["Field of view (°)", 10, 360, 5],
  reach: ["Range (m)", 0.5, 50, 0.5],
};

const style = sheet(`
:host { display: flex; flex-direction: column; gap: var(--ha-space-3, 12px); max-height: calc(100vh - 160px); min-height: 360px; overflow-y: auto;
  color: var(--primary-text-color); font-size: var(--ha-font-size-m, 14px); }
.box { border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-md, 8px); padding: var(--ha-space-3, 12px); }
.panel { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px) var(--ha-space-3, 12px); align-items: end; flex: none; }
.what { flex-basis: 100%; font-weight: var(--ha-font-weight-medium, 500); overflow-wrap: anywhere; }
.hint { flex-basis: 100%; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); margin: 0; font-weight: normal; }
.warn { flex-basis: 100%; margin: 0; padding: var(--ha-space-2, 8px); border-radius: var(--ha-border-radius-sm, 4px);
  background: color-mix(in srgb, var(--warning-color, #ffa600) 14%, transparent); }
label { display: flex; flex-direction: column; gap: 4px; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
input, select { font: inherit; font-size: var(--ha-font-size-m, 14px); height: 40px; box-sizing: border-box; padding: 6px 8px;
  color: var(--primary-text-color); background: var(--card-background-color, transparent);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-sm, 4px); max-width: 100%; }
input[type="number"] { width: 8.5em; }
button { font: inherit; cursor: pointer; border-radius: var(--ha-border-radius-sm, 4px); border: 1px solid transparent;
  background: transparent; color: var(--primary-color); min-height: 40px; padding: 6px 12px; }
button.primary { background: var(--primary-color); color: var(--text-primary-color, #fff); }
input:focus-visible, select:focus-visible, button:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 1px; }
/* Never squashed: under a tall bar the whole column scrolls instead. */
.tray { display: flex; flex-direction: column; gap: var(--ha-space-2, 8px); flex: 1 0 320px; min-height: 0; }
.tray h3 { margin: 0; font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-medium, 500); }
.filters { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); }
.filters input { flex: 1 1 8em; min-width: 0; }
.list { overflow-y: auto; flex: 1; min-height: 0; overscroll-behavior: contain; }
.area { content-visibility: auto; contain-intrinsic-size: auto 200px; }
h4 { margin: var(--ha-space-3, 12px) 0 var(--ha-space-1, 4px); font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-medium, 500); }
h5 { margin: var(--ha-space-2, 8px) 0 0; font-size: var(--ha-font-size-s, 12px); font-weight: normal; color: var(--secondary-text-color); }
ul { list-style: none; margin: 0; padding: 0; }
li { display: flex; align-items: stretch; }
.row { flex: 1; min-width: 0; display: flex; align-items: center; gap: var(--ha-space-3, 12px); text-align: start;
  color: var(--primary-text-color); min-height: 44px; -webkit-user-select: none; user-select: none; }
.row ha-icon { flex: none; --mdc-icon-size: 20px; color: var(--state-icon-color, #44739e); }
.row span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.row small { display: block; color: var(--secondary-text-color); overflow: hidden; text-overflow: ellipsis; }
.row:hover, li.holding .row { background: var(--secondary-background-color); }
.grip { flex: none; width: 44px; display: flex; align-items: center; justify-content: center; cursor: grab; touch-action: none;
  color: var(--secondary-text-color); -webkit-user-select: none; user-select: none; }
.ghost { position: fixed; z-index: 20; pointer-events: none; translate: -50% -50%; display: flex; gap: 6px; align-items: center;
  padding: 6px 12px; border-radius: 999px; white-space: nowrap; background: var(--card-background-color, #fff);
  border: 2px solid var(--primary-color); box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3); }
.ghost.off { border-style: dashed; opacity: 0.7; }
`);

const option = (value, label, chosen) => `<option value="${escape(value)}"${value === chosen ? " selected" : ""}>${escape(label)}</option>`;

/** How near the window's edge a drag scrolls the page, and by how much. */
const EDGE = 90;
const SCROLL_STEP = 14;

/** What scrolls the plan: its nearest scrollable ancestor, through slots. */
function scroller(node) {
  for (let n = node; n; n = n.assignedSlot ?? n.parentNode ?? n.host) {
    if (n.scrollHeight > n.clientHeight && /auto|scroll/.test(getComputedStyle(n).overflowY)) return n;
  }
  return document.scrollingElement;
}

class AodDeviceTray extends HTMLElement {
  constructor() {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.adoptedStyleSheets = [style];
    root.innerHTML = `<div class="panel box"></div>
      <div class="tray box"><h3 aria-live="polite"></h3>
        <div class="filters"><input type="search" placeholder="Search" aria-label="Search devices">
          <select aria-label="Kind"></select></div>
        <div class="list"></div></div>`;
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
  }

  _ask(detail) {
    this.dispatchEvent(new CustomEvent("plan-device", { detail, bubbles: true, composed: true }));
  }

  _device(id) {
    return (this.unplaced || []).find((d) => d.device_id === id) ?? null;
  }

  _placement() {
    return (this.data?.placements || []).find((p) => p.id === this.picked) ?? null;
  }

  /** The devices the search and filter show. */
  shown() {
    return filterDevices(this.unplaced, this.filter, this.areaName);
  }

  /** Draw what changed. Nothing is redrawn under a finger that's dragging. */
  render() {
    if (this._dragging || !this.data) return;
    this._renderPanel();
    this._renderList();
  }

  _renderList() {
    const root = this.shadowRoot;
    const rooms = areaRooms(this.data.building);
    const shown = this.shown();
    const total = this.unplaced?.length ?? 0;
    const title =
      this.unplaced === null || this.unplaced === undefined
        ? "Finding devices…"
        : `${total} device${total === 1 ? "" : "s"} not on the plan${shown.length === total ? "" : `, ${shown.length} shown`}`;
    const heading = root.querySelector(".tray h3");
    if (heading.textContent !== title) heading.textContent = title;
    const kinds = new Map();
    for (const d of this.unplaced || []) kinds.set(d.kind, (kinds.get(d.kind) ?? 0) + 1);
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
    const groups = groupDevices(shown, this.areaName, (id) => rooms.has(id));
    const row = (d) => {
      const sub = [d.manufacturer, d.model].filter(Boolean).join(" ") + (d.placed_entities?.length ? " · partly placed" : "");
      const name = d.name || kindInfo(d.kind).label;
      return `<li${this.holding?.device_id === d.device_id ? ' class="holding"' : ""}>
          <button type="button" class="row" data-device="${escape(d.device_id)}" aria-pressed="${this.holding?.device_id === d.device_id}">
            <ha-icon icon="${kindInfo(d.kind).icon}"></ha-icon><span>${escape(name)}<small>${escape(sub)}</small></span></button>
          <span class="grip" data-device="${escape(d.device_id)}" title="Drag onto the plan"><ha-icon icon="mdi:drag"></ha-icon></span></li>`;
    };
    const list =
      groups
        .map(
          (area) => `<section class="area"><h4>${escape(area.name)}${area.area_id && !area.onPlan ? " (no room on the plan)" : ""}</h4>${area.kinds
            .map((k) => `<h5>${escape(kindInfo(k.kind).label)}</h5><ul>${k.devices.map(row).join("")}</ul>`)
            .join("")}</section>`
        )
        .join("") || (this.unplaced ? `<p class="hint">${total ? "Nothing matches." : "Every device is on the plan."}</p>` : "");
    if (this._list !== list) root.querySelector(".list").innerHTML = this._list = list;
  }

  _renderPanel() {
    const panel = this.shadowRoot.querySelector(".panel");
    const note = this.note ? `<p class="warn" role="alert">${escape(this.note)}</p>` : "";
    const placement = this._placement();
    const html = note + (this.holding ? this._holdingPanel() : placement ? this._devicePanel(placement) : `<p class="hint">Drag a device from the list onto the plan, or select it and then press the plan. Select one on the plan to change it; drag it, or use the arrow keys, to move it.</p>`);
    if (this._panel === html) return;
    const focused = this.shadowRoot.activeElement;
    const name = focused && panel.contains(focused) ? focused.getAttribute("name") : null;
    panel.innerHTML = this._panel = html;
    if (name) panel.querySelector(`[name="${name}"]`)?.focus({ preventScroll: true });
  }

  _holdingPanel() {
    const rooms = planRooms(this.data.building);
    const own = areaRooms(this.data.building).get(this.holding.area_id);
    const floors = new Set(rooms.map((r) => r.floor_id)).size;
    const label = (r) => `${this.areaName(r.area_id) || r.name || "A room"}${floors > 1 && r.floor_name ? `, ${r.floor_name}` : ""}`;
    return `<div class="what">Placing ${escape(this.holding.name || kindInfo(this.holding.kind).label)}
        <p class="hint">Press the plan where it is, or choose a room.</p></div>
      <label>Room<select name="room">${rooms.map((r) => option(r.id, label(r), own?.id ?? rooms[0]?.id)).join("")}</select></label>
      <button type="button" class="primary" name="put">Place in room</button>
      <button type="button" name="cancel">Cancel</button>`;
  }

  _devicePanel(p) {
    const { name, problem } = describe(p);
    const info = kindInfo(p.kind);
    const floor = (this.data.building.floors || []).find((f) => f.id === p.floor_id);
    const room = (floor?.rooms || []).find((r) => r.id === p.room_id);
    const where = room ? `In ${this.areaName(room.area_id) || room.name || "a room"}` : "Not inside one room";
    const usual = usualHeight(p.kind, floor);
    const number = (field, value, placeholder) => {
      const [label, min, max, step] = FIELDS[field];
      return `<label>${label}<input name="${field}" type="number" inputmode="decimal" min="${min}" max="${max}" step="${step}"
          value="${typeof value === "number" ? Number(value) : ""}" placeholder="${escape(placeholder)}" data-device="${escape(p.id)}"></label>`;
    };
    // What the user didn't say shows only as a placeholder, never as a value.
    const assumed = (value, marked) => (marked ? [null, `${value}, assumed`] : [value, "not said"]);
    const directional = info.directional || [p.rotation, p.fov, p.reach].some((v) => typeof v === "number");
    const kinds = option("", p.kind_default ? `${info.label} (assumed)` : "Work it out", p.kind_default ? "" : p.kind) +
      Object.entries(KINDS).map(([k, { label }]) => option(k, label, p.kind_default ? "" : p.kind)).join("") +
      (!p.kind_default && p.kind && !Object.hasOwn(KINDS, p.kind) ? option(p.kind, info.label, p.kind) : "");
    return `<div class="what">${escape(name)}<p class="hint">${escape(where)}</p></div>
      ${problem ? `<p class="warn">${escape(problem)}. It stays here until you remove it.</p>` : ""}
      <label>Kind<select name="kind" data-device="${escape(p.id)}">${kinds}</select></label>
      ${number("y", p.y, "not said")}
      ${typeof p.y !== "number" && usual !== null ? `<button type="button" name="usual" data-height="${usual}">Use the usual ${usual} m</button>` : ""}
      ${directional ? number("rotation", p.rotation, "not said") + number("fov", ...assumed(p.fov, p.fov_default)) + number("reach", ...assumed(p.reach, p.reach_default)) : ""}
      ${directional ? `<p class="hint">Heading 0 faces down the plan, 90 left.</p>` : ""}
      <button type="button" name="remove">Remove from the plan</button>
      <button type="button" name="close">Close</button>`;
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
    if (name === "kind") {
      this._ask({ do: "save", placement: { id, kind: field.value || null } });
      return;
    }
    const [label, min, max] = FIELDS[name];
    const raw = String(field.value).replace(",", ".").trim();
    let value = raw ? Number(raw) : null;
    if (name === "rotation" && value !== null) value = ((value % 360) + 360) % 360;
    if (value !== null && !(value >= min && value <= (name === "rotation" ? 360 : max))) {
      this.note = `${label.replace(/ \(.*/, "")} goes from ${min} to ${max}.`;
      this.render();
      return;
    }
    this._ask({ do: "save", placement: { id, [name]: value } });
  }

  _onClick(event) {
    const button = event.target.closest?.("button");
    if (!button) return;
    if (button.classList.contains("row")) {
      // The end of a drag is not a choice; a key's click (no detail) always is.
      if (this._dragged && event.detail) return;
      const same = this.holding?.device_id === button.dataset.device;
      this._ask({ do: "hold", device: same ? null : this._device(button.dataset.device) });
      return;
    }
    const name = button.getAttribute("name");
    if (name === "cancel") this._ask({ do: "hold", device: null });
    else if (name === "close") this._ask({ do: "pick", id: null });
    else if (name === "remove") this._ask({ do: "delete", id: this.picked });
    else if (name === "usual") this._ask({ do: "save", placement: { id: this.picked, y: Number(button.dataset.height) } });
    else if (name === "put") this.putInRoom(this.shadowRoot.querySelector('select[name="room"]')?.value);
  }

  /** Place the held device in a room without pressing the plan. */
  putInRoom(roomId) {
    const room = planRooms(this.data.building).find((r) => r.id === roomId);
    if (!room || !this.holding) return;
    const taken = (this.data.placements || []).filter((p) => p.floor_id === room.floor_id).map((p) => [p.x, p.z]);
    const [spot] = freeSpots(room.points, taken, 1);
    if (spot) this._ask({ do: "place", device: this.holding, at: { floor_id: room.floor_id, x: spot[0], z: spot[1] } });
  }

  _onKey(event) {
    if (event.key !== "Escape") return;
    if (this.holding) this._ask({ do: "hold", device: null });
    else if (this.picked && event.target.closest(".panel")) this._ask({ do: "pick", id: null });
  }

  /**
   * Drag from the tray onto the plan: with a mouse by the whole row, with a
   * finger by the grip, so the list still scrolls.
   */
  _onPointerDown(event) {
    this._dragged = false;
    const grip = event.target.closest?.(".grip");
    const source = grip ?? (event.pointerType === "mouse" ? event.target.closest?.(".row") : null);
    if (!source || event.button !== 0) return;
    const device = this._device(source.dataset.device);
    if (!device) return;
    const [fromX, fromY] = [event.clientX, event.clientY];
    let ghost = null;
    // On a phone the plan is above the tray, often off screen: held near an
    // edge, a drag scrolls the page to it.
    let edge = 0;
    let scrolling = null;
    const scroll = () => {
      if (edge) scroller(this).scrollBy(0, edge * SCROLL_STEP);
      scrolling = requestAnimationFrame(scroll);
    };
    const onMove = (e) => {
      if (e.pointerId !== event.pointerId) return;
      if (!ghost) {
        if (Math.hypot(e.clientX - fromX, e.clientY - fromY) < 6) return;
        this._dragging = this._dragged = true;
        ghost = document.createElement("div");
        ghost.className = "ghost";
        ghost.innerHTML = `<ha-icon icon="${kindInfo(device.kind).icon}"></ha-icon>${escape(device.name || kindInfo(device.kind).label)}`;
        this.shadowRoot.append(ghost);
        scroll();
      }
      edge = e.clientY < EDGE ? -1 : e.clientY > innerHeight - EDGE / 2 ? 1 : 0;
      ghost.style.left = `${e.clientX}px`;
      ghost.style.top = `${e.clientY}px`;
      ghost.classList.toggle("off", !this.at(e.clientX, e.clientY));
    };
    const stop = () => {
      removeEventListener("pointermove", onMove);
      removeEventListener("pointerup", onUp);
      removeEventListener("pointercancel", onCancel);
      removeEventListener("keydown", onEscape, true);
      cancelAnimationFrame(scrolling);
      ghost?.remove();
      ghost = null;
      this._dragging = false;
      this.render();
    };
    const onCancel = (e) => {
      if (e.pointerId === event.pointerId) stop();
    };
    const onEscape = (e) => {
      if (e.key === "Escape") stop();
    };
    const onUp = (e) => {
      if (e.pointerId !== event.pointerId) return;
      const dragged = Boolean(ghost);
      const at = dragged ? this.at(e.clientX, e.clientY) : null;
      stop();
      if (at) this._ask({ do: "place", device, at: { floor_id: at.floor_id, x: at.x, z: at.z } });
      // A tap on the grip is a choice too: its touchstart held back the click.
      else if (!dragged && grip) this._ask({ do: "hold", device });
    };
    addEventListener("pointermove", onMove);
    addEventListener("pointerup", onUp);
    addEventListener("pointercancel", onCancel);
    addEventListener("keydown", onEscape, true);
  }

  focusSearch() {
    this.shadowRoot.querySelector('input[type="search"]').focus({ preventScroll: true });
  }
}

if (!customElements.get("aod-device-tray")) customElements.define("aod-device-tray", AodDeviceTray);

// --- The page's side of it (area-occupancy-panel.js) ---

/** The plan and the column it goes in: side by side, or one under the other. */
export const devicesLayout = (plan) =>
  `<div style="display:flex; flex-wrap:wrap; align-items:flex-start; gap:var(--ha-space-4, 16px)">
     <div style="flex:999 1 560px; min-width:0">${plan}</div>
     <div data-device-tray style="flex:1 1 320px; min-width:0; position:sticky; inset-block-start:var(--ha-space-2, 8px)"></div>
   </div>`;

/** What the plan element is to show of the editor's state. */
export function planState(state, plan) {
  plan.devices = Boolean(state.devices);
  plan.picked = state.devices ? (state.picked ?? null) : null;
  plan.holding = state.devices ? (state.holding ?? null) : null;
  plan.style.cursor = plan.holding ? "crosshair" : "";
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
        syncDevices(page);
      })
      .catch((err) => {
        if (state.unplacedFor !== fetched) return;
        state.note = `Couldn't list the devices: ${err?.message ?? err}`;
        syncDevices(page);
      });
  }
  // Gone from the plan, or placed elsewhere: nothing left to have picked.
  if (state.picked && !state.saving && !state.loading && !(state.data.placements || []).some((p) => p.id === state.picked)) state.picked = null;
  tray.areaName = (id) => page._hass.areas?.[id]?.name ?? state.data.areas.find((a) => a.area_id === id)?.area_name ?? "";
  tray.at = (x, y) => {
    const plan = page._planElement();
    return plan ? planPoint(plan, x, y) : null;
  };
  Object.assign(tray, { data: state.data, unplaced: state.unplaced ?? null, picked: state.picked ?? null, holding: state.holding ?? null, note: state.note ?? "" });
  tray.render();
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

/** What the plan or the column asks for. */
export function onPlanDevice(page, detail) {
  const state = page._plan;
  state.note = "";
  const change = (message, kept) =>
    page._changePlan(message, undefined, kept, (error) => {
      state.note = error;
      const plan = page._planElement();
      if (plan) plan._drafts = null; // back where the server has it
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
  } else if (action === "hold") {
    state.holding = detail.device;
    if (detail.device) state.picked = null;
    refresh(page);
  } else if (action === "place") {
    state.holding = null;
    refresh(page);
    change({ type: SAVE, placement: { device_id: detail.device.device_id, ...detail.at } }, (reply) => {
      state.picked = reply.placement.id;
      const plan = page._planElement();
      if (!plan) return;
      planState(state, plan);
      plan._focusAfter = deviceSelector(reply.placement.id);
    });
  } else if (action === "save") {
    syncDevices(page);
    change({ type: SAVE, placement: detail.placement });
  } else if (action === "delete" && detail.id) {
    state.picked = null;
    refresh(page);
    change({ type: DELETE, placement_id: detail.id }, () => state.tray?.focusSearch());
  }
}
