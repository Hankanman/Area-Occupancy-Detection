// The page's side of it (area-occupancy-panel.js): placing devices (#936) as
// the page does it, joining the column (device-tray.js) to the plan element.
// It shows the editor's state on both, keeps the focus through redraws, lists
// what is left to place and saves what either asks for. It imports the column,
// never the other way round.

import { redraft } from "./floor-plan-shared.js";
import { coverageOn } from "./floor-plan-coverage.js";
import { drawnFloors } from "./plan-geometry.js";
import { deviceSelector, planPoint } from "./floor-plan-placements.js";
import { areaRooms, kindInfo } from "./placement-edit.js";
import { errorText } from "./errors.js";
import { plural } from "./format.js";
import "./device-tray.js";

const UNPLACED = "area_occupancy/floor_plan/list_unplaced";
const SAVE = "area_occupancy/floor_plan/save_placement";
const DELETE = "area_occupancy/floor_plan/delete_placement";
const SAVE_MANY = "area_occupancy/floor_plan/save_placements";
const REMOVE_GUESSES = "area_occupancy/floor_plan/remove_guesses";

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
    change(
      message,
      (reply) => {
        // What's drawn now is older than this save: wait for the next.
        run.from = state.data;
        if (action !== "auto") {
          state.say = `${plural(reply.placement_ids.length, "device")} removed from the plan.`;
          return;
        }
        const [first] = reply.refused;
        state.note = [detail.note, first ? `${reply.refused.length} couldn't be placed: ${first.reason}.` : ""].filter(Boolean).join(" ");
        state.say = `${plural(reply.ids.length, "device")} auto-placed. ${state.note}`.trim();
      },
      () => (state.auto = null)
    );
  }
}
