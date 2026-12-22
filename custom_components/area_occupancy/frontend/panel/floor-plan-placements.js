// Devices on the drawn plan (#936): a layer of it (see DRAWN_LAYERS in
// floor-plan-drawn.js). Each placed device is an icon at its position. While
// devices are being placed (el.devices) they can be picked, dragged and moved
// with the arrow keys, and a device held from the tray (el.holding) goes where
// the plan is pressed. Changes are asked of the page as "plan-device" events.

import { escape, PX_PER_M } from "./floor-plan-shared.js";
import { metres } from "./floor-plan-outline.js";
import { describe, kindInfo, mainEntity } from "./placement-edit.js";

/** An arrow key's step, and with Shift (m). */
const STEP = 0.05;
const FINE_STEP = 0.01;

export const deviceSelector = (id) => `.device[data-device="${CSS.escape(id)}"]`;

/** The focused device's selector, to focus its replacement after a redraw. */
export function focusedDevice(el) {
  const id = el.shadowRoot.activeElement?.dataset?.device;
  return id === undefined ? null : deviceSelector(id);
}

/** Positions moved but not yet fetched back: they die with the plan they're of. */
function drafts(el) {
  if (el._drafts?.plan !== el._plan) el._drafts = { plan: el._plan, at: new Map() };
  return el._drafts.at;
}

/** The floor's placements, where they're drawn now. */
function placementsOn(el, floorId) {
  const moved = drafts(el);
  return (el._plan?.placements || [])
    .map((p) => ({ ...p, ...moved.get(p.id) }))
    .filter((p) => p.floor_id === floorId);
}

const find = (el, id) => {
  const stored = (el._plan?.placements || []).find((p) => p.id === id);
  return stored ? { ...stored, ...drafts(el).get(id) } : null;
};

const ask = (el, detail) => el.dispatchEvent(new CustomEvent("plan-device", { detail, bubbles: true, composed: true }));

const mm = (v) => Math.round(v * 100) / 100;

function marker(el, placement, px) {
  const [x, y] = px([placement.x, placement.z]);
  const { name, problem } = describe(placement);
  const label = `${name}, ${kindInfo(placement.kind).label}${problem ? `: ${problem[0].toLowerCase()}${problem.slice(1)}` : ""}`;
  const icon = placement.orphaned ? "mdi:help" : placement.disabled ? "mdi:power-plug-off-outline" : kindInfo(placement.kind).icon;
  const classes = ["device", problem ? "gone" : "", el.devices && el.picked === placement.id ? "selected" : ""].filter(Boolean).join(" ");
  // A heading is drawn only when somebody said it: 0 faces down the plan.
  const facing = typeof placement.rotation === "number" ? `<i class="facing" style="rotate:${Number(placement.rotation)}deg"></i>` : "";
  const tag = el.devices ? "button" : "span";
  return `<${tag} class="${classes}" ${el.devices ? `type="button" aria-pressed="${el.picked === placement.id}"` : `role="img"`}
      data-device="${escape(placement.id)}" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px" aria-label="${escape(label)}" title="${escape(label)}">
      ${facing}<ha-icon class="device-icon" icon="${icon}"></ha-icon></${tag}>`;
}

/** Each device's own icon, once Home Assistant's states say which. */
function updateIcons(el) {
  if (!el._hass) return;
  // Looked up once: this runs on every state change, and a home can have hundreds.
  const placed = new Map((el._plan?.placements || []).map((p) => [p.id, p]));
  for (const node of el.shadowRoot.querySelectorAll(".device:not(.gone)")) {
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
  for (const plan of el.shadowRoot.querySelectorAll(".plan")) {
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
  ask(el, { do: "pick", id });
}

/** Draw the device where it now is, and ask the page to keep it. */
function move(el, placement, to) {
  drafts(el).set(placement.id, to);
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
  // Picked without a redraw: taking away what a finger is on would leave the
  // browser free to scroll instead.
  pickDevice(el, id);
  node.focus({ preventScroll: true });
  const [fromX, fromY] = [event.clientX, event.clientY];
  const start = metres(el, event, placement.floor_id);
  const home = { parent: node.parentElement, left: node.style.left, top: node.style.top };
  let to = null;
  el.setPointerCapture(event.pointerId);
  el._dragging = true;
  const onMove = (e) => {
    // A press that hasn't gone anywhere isn't a move.
    if (!to && Math.hypot(e.clientX - fromX, e.clientY - fromY) < 5) return;
    const at = planPoint(el, e.clientX, e.clientY);
    if (!at || !start) return;
    // Held where it was taken, not jumped to its middle; on another floor, centred.
    const same = at.floor_id === placement.floor_id;
    to = {
      floor_id: at.floor_id,
      x: same ? mm(placement.x + at.x - start[0]) : at.x,
      z: same ? mm(placement.z + at.z - start[1]) : at.z,
    };
    const origin = el._frames[at.floor_id];
    // Re-attached only to change floors: it loses the focus Escape goes to.
    const layer = at.plan.querySelector(".devices") ?? at.plan;
    if (node.parentElement !== layer) {
      layer.append(node);
      node.focus({ preventScroll: true });
    }
    node.style.left = `${(to.x - origin.x) * PX_PER_M}px`;
    node.style.top = `${(to.z - origin.z) * PX_PER_M}px`;
    node.classList.add("dragging");
  };
  const stop = () => {
    el.removeEventListener("pointermove", onMove);
    el.removeEventListener("pointerup", onUp);
    el.removeEventListener("pointercancel", onCancel);
    el.removeEventListener("lostpointercapture", onCancel);
    el._dragging = false;
    el._cancelDevice = null;
  };
  const onCancel = () => {
    if (!el._dragging) return;
    stop();
    home.parent.append(node);
    Object.assign(node.style, { left: home.left, top: home.top });
    el._renderDrawn();
  };
  const onUp = () => {
    stop();
    if (to && (to.x !== placement.x || to.z !== placement.z || to.floor_id !== placement.floor_id)) move(el, placement, to);
    else if (to) el._renderDrawn();
  };
  el.addEventListener("pointermove", onMove);
  el.addEventListener("pointerup", onUp);
  el.addEventListener("pointercancel", onCancel);
  el.addEventListener("lostpointercapture", onCancel);
  el._cancelDevice = onCancel;
  return true;
}

function onClick(el, event) {
  if (!el.devices) return false;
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
  if (el._cancelDevice) {
    if (event.key === "Escape") el._cancelDevice();
    event.preventDefault();
    return true;
  }
  if (event.key === "Escape" && el.holding) {
    event.preventDefault();
    ask(el, { do: "hold", device: null });
    return true;
  }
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
  } else {
    // Enter and Space click a button themselves; keep them from the layers below.
    return event.key === "Enter" || event.key === " ";
  }
  return true;
}

export const placementsLayer = {
  // Coverage cones (#938) are to be drawn here, under the icons.
  svg: () => "",
  /** Where the floor's devices are, so its frame holds those outside every room. */
  points: (el, floor) => placementsOn(el, floor.id).map((p) => [p.x, p.z]),
  html(el, { floor, px }) {
    return `<div class="devices${el.devices ? " placing" : ""}${el._outlines ? " faded" : ""}">${placementsOn(el, floor.id)
      .map((p) => marker(el, p, px))
      .join("")}</div>`;
  },
  states: updateIcons,
  click: onClick,
  key: onKey,
  pointerdown: onPointerDown,
};
