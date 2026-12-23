// Devices on the drawn plan (#936): a layer of it (see DRAWN_LAYERS in
// floor-plan-drawn.js). Each placed device is an icon at its position. While
// devices are being placed (el.devices) they can be picked, dragged and moved
// with the arrow keys, and a device held from the tray (el.holding) goes where
// the plan is pressed. Changes are asked of the page as "plan-device" events.

import { coneKey, conePointerDown, coneStates, conesSvg, drawHandles, handleSelector, handlesHtml } from "./floor-plan-coverage.js";
import { PX_PER_M, ask, drafts, escape, findPlacement as find, placementsOn } from "./floor-plan-shared.js";
import { isShown } from "./floor-plan-floors.js";
import { dragging, metres } from "./floor-plan-outline.js";
import { describe, kindInfo, mainEntity, mm } from "./placement-edit.js";

/** An arrow key's step, and with Shift (m). */
const STEP = 0.05;
const FINE_STEP = 0.01;

export const deviceSelector = (id) => `.device[data-device="${CSS.escape(id)}"]`;

/** The focused device's selector, to focus its replacement after a redraw. */
export function focusedDevice(el) {
  const { device: id, for: cone, handle } = el.shadowRoot.activeElement?.dataset ?? {};
  if (handle !== undefined) return handleSelector(cone, handle);
  return id === undefined ? null : deviceSelector(id);
}

function marker(el, placement, px) {
  const [x, y] = px([placement.x, placement.z]);
  const said = describe(placement);
  const { name } = said;
  // Gone or disabled matters to everyone; what Bermuda makes of it only while
  // placing: it still works, and says so live.
  const gone = placement.orphaned || placement.disabled;
  const problem = gone || el.devices ? said.problem : null;
  const guess = placement.estimated ? ", position guessed" : "";
  const label = `${name}, ${kindInfo(placement.kind).label}${guess}${problem ? `: ${problem[0].toLowerCase()}${problem.slice(1)}` : ""}`;
  const icon = placement.orphaned ? "mdi:help" : placement.disabled ? "mdi:power-plug-off-outline" : kindInfo(placement.kind).icon;
  const flag = !problem ? "" : gone ? "gone" : "warn";
  const classes = ["device", placement.estimated ? "estimated" : "", flag, el.devices && el.picked === placement.id ? "selected" : ""].filter(Boolean).join(" ");
  // A heading is drawn only when somebody said it: 0 faces down the plan.
  const facing = typeof placement.rotation === "number" ? `<i class="facing" style="rotate:${Number(placement.rotation)}deg"></i>` : "";
  // A button to place it, or to use it (floor-plan-live.js); only a reminder
  // while rooms are edited.
  const tag = el._outlines && !el.devices ? "span" : "button";
  return `<${tag} class="${classes}" ${el.devices ? `type="button" aria-pressed="${el.picked === placement.id}"` : tag === "button" ? `type="button"` : `role="img"`}
      data-device="${escape(placement.id)}" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px" aria-label="${escape(label)}" title="${escape(label)}">
      ${facing}<ha-icon class="device-icon" icon="${icon}"></ha-icon></${tag}>`;
}

/** A device just put down, shown while its save is on its way. */
function ghost({ device, at, id }, el, floorId, px) {
  if (at.floor_id !== floorId || (el._plan?.placements || []).some((p) => p.id === id)) return "";
  const [x, y] = px([at.x, at.z]);
  return `<span class="device pending" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px" aria-hidden="true">
      <ha-icon class="device-icon" icon="${kindInfo(device.kind).icon}"></ha-icon></span>`;
}

/** Each device's own icon, once Home Assistant's states say which. */
function updateIcons(el) {
  if (!el._hass) return;
  // Looked up once: this runs on every state change, and a home can have hundreds.
  const placed = new Map((el._plan?.placements || []).map((p) => [p.id, p]));
  for (const node of el.shadowRoot.querySelectorAll(".device:not(.gone, .pending)")) {
    const placement = placed.get(node.dataset.device);
    const state = placement && el._hass.states[mainEntity(el._hass, placement)];
    if (!state) continue;
    let icon = node.querySelector("ha-state-icon");
    if (!icon) {
      icon = document.createElement("ha-state-icon");
      icon.className = "device-icon";
      node.querySelector(".device-icon").replaceWith(icon);
    }
    if (icon.stateObj !== state) icon.stateObj = state;
  }
}

/** The floor and place under a point of the window, or null off the plan. */
export function planPoint(el, clientX, clientY) {
  // Covered (by the page's header, say) is off the plan, whatever is behind.
  const hit = el.shadowRoot.elementFromPoint?.(clientX, clientY);
  if (hit !== undefined && !hit?.closest?.(".plan")) return null;
  for (const plan of el.shadowRoot.querySelectorAll(".plan")) {
    // The other floors lie in the same place, unseen.
    if (!isShown(el, plan.dataset.floor)) continue;
    // What shows of it: a plan wider than the card scrolls.
    const [box, seen] = [plan.getBoundingClientRect(), plan.parentElement.getBoundingClientRect()];
    if (clientX < Math.max(box.left, seen.left) || clientX > Math.min(box.right, seen.right)) continue;
    if (clientY < box.top || clientY > box.bottom) continue;
    const at = metres(el, { clientX, clientY }, plan.dataset.floor);
    if (at) return { floor_id: plan.dataset.floor, x: mm(at[0]), z: mm(at[1]), plan };
  }
  return null;
}

/** Pick a device (or none), shown at once; the page is told. */
export function pickDevice(el, id) {
  el.picked = id;
  for (const node of el.shadowRoot.querySelectorAll("button.device")) {
    const on = node.dataset.device === id;
    node.classList.toggle("selected", on);
    node.setAttribute("aria-pressed", String(on));
  }
  drawHandles(el);
  ask(el, { do: "pick", id });
}

/** Draw the device where it now is, and ask the page to keep it. */
function move(el, placement, to) {
  drafts(el).set(placement.id, { ...drafts(el).get(placement.id), ...to, estimated: false });
  el._focusAfter = deviceSelector(placement.id);
  el._renderDrawn();
  ask(el, { do: "save", placement: { id: placement.id, ...to } });
}

/** Follow a press on a device: a press picks it, a drag moves it. */
function onPointerDown(el, event) {
  const node = event.target.closest?.("button.device");
  if (!el.devices || !node) return false;
  if (event.button !== 0 || el.holding) return true;
  event.preventDefault();
  const id = node.dataset.device;
  const placement = find(el, id);
  if (!placement) return true;
  // Focused first, so a number being typed in the bar is saved before the bar
  // changes. Then picked without a redraw: taking away what a finger is on
  // would leave the browser free to scroll instead.
  node.focus({ preventScroll: true });
  pickDevice(el, id);
  const start = metres(el, event, placement.floor_id);
  const home = { left: node.style.left, top: node.style.top };
  let to = null;
  let moved = false;
  dragging(el, event, {
    move: (e) => {
      moved = true;
      node.classList.add("dragging");
      // They belong to where it was.
      for (const handles of el.shadowRoot.querySelectorAll(".cone-handles")) handles.innerHTML = "";
      const at = start && planPoint(el, e.clientX, e.clientY);
      // Off the plan it goes back where it was: removing is a button.
      if (!at) {
        to = null;
        Object.assign(node.style, home);
        return;
      }
      // Held where it was taken, not jumped to its middle. Another floor is
      // chosen in its bar: only one is on screen.
      to = { floor_id: placement.floor_id, x: mm(placement.x + at.x - start[0]), z: mm(placement.z + at.z - start[1]) };
      const origin = el._frames[placement.floor_id];
      Object.assign(node.style, { left: `${(to.x - origin.x) * PX_PER_M}px`, top: `${(to.z - origin.z) * PX_PER_M}px` });
    },
    drop: () => {
      if (to && (to.x !== placement.x || to.z !== placement.z)) move(el, placement, to);
      else if (moved) el._renderDrawn();
    },
  });
  return true;
}

function onClick(el, event) {
  if (!el.devices) return false;
  // A handle's press is its own: it mustn't put the device down.
  if (event.target.closest?.(".cone-handle")) return true;
  if (el.holding) {
    const at = event.target.closest?.(".plan") && planPoint(el, event.clientX, event.clientY);
    // A key has no place to give: the tray's "Place in" is for those.
    if (at && event.detail !== 0) ask(el, { do: "place", device: el.holding, at: { floor_id: at.floor_id, x: at.x, z: at.z } });
    return true;
  }
  const node = event.target.closest?.("button.device");
  if (node) {
    pickDevice(el, node.dataset.device);
    return true;
  }
  // Placing devices, a press on a room doesn't leave for its area.
  if (el.picked && event.target.closest?.(".plan")) pickDevice(el, null);
  return Boolean(event.target.closest?.(".plan, .chip"));
}

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

function onKey(el, event) {
  if (!el.devices) return false;
  const node = event.target.closest?.("button.device");
  const placement = node && find(el, node.dataset.device);
  if (!placement) return false;
  const way = ARROWS[event.key];
  if (way) {
    event.preventDefault();
    if (el.picked !== placement.id) pickDevice(el, placement.id);
    const step = event.shiftKey ? FINE_STEP : STEP;
    move(el, placement, { floor_id: placement.floor_id, x: mm(placement.x + way[0] * step), z: mm(placement.z + way[1] * step) });
  } else if (event.key === "Delete" || event.key === "Backspace") {
    event.preventDefault();
    ask(el, { do: "delete", id: placement.id });
  } else if (event.key === "Escape") {
    event.preventDefault();
    pickDevice(el, null);
  } else if (event.key === "Enter" && el.picked === placement.id) {
    // Picked already: on to its bar.
    event.preventDefault();
    if (!event.repeat) ask(el, { do: "edit" });
  } else {
    // Enter and Space click a button themselves; keep them from the layers below.
    return event.key === "Enter" || event.key === " ";
  }
  return true;
}

export const placementsLayer = {
  /** Coverage cones (#938), under the icons. */
  svg: conesSvg,
  /** Where the floor's devices are, so its frame holds those outside every room. */
  points: (el, floor) => placementsOn(el, floor.id).map((p) => [p.x, p.z]),
  html(el, { floor, px }) {
    return `<div class="devices${el.devices ? " placing" : ""}${el._outlines ? " faded" : ""}">${placementsOn(el, floor.id)
      .map((p) => marker(el, p, px))
      .concat((el.devices ? (el.placing ?? []) : []).map((entry) => ghost(entry, el, floor.id, px)))
      .join("")}${el.devices ? `<div class="cone-handles" data-floor="${escape(floor.id)}">${handlesHtml(el, floor.id)}</div>` : ""}</div>`;
  },
  states(el) {
    updateIcons(el);
    coneStates(el);
  },
  click: onClick,
  key: (el, event) => (el.devices && coneKey(el, event)) || onKey(el, event),
  pointerdown: (el, event) => (el.devices && conePointerDown(el, event)) || onPointerDown(el, event),
};
