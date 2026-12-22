// Devices on the plan as things to use (#937): a layer of the drawn plan, above
// the placements layer whose icons it works on. In the plain view only (never
// while rooms are edited or devices placed) each icon shows its live state, a
// tap runs the device's default action, and a hold, a right-click, Shift+Enter
// or the menu key opens all its entities beside it.

import { layoutLabels } from "./floor-plan-labels.js";
import { closeDialog, focusDialog, openDialog, updateDialog } from "./device-dialog.js";
import { faceEntities, look, tapAction } from "./live-devices.js";
import { callEntity, moreInfo, notify } from "./live-actions.js";

/** How long a press is a hold, and how far it may wander and still be one. */
export const HOLD_MS = 500;
const SLOP = 8;

const live = (el) => !el.devices && !el._outlines;
const nodeOf = (el, event) => (live(el) ? (event.target.closest?.("button.device") ?? null) : null);
const placementOf = (el, id) => (el._plan?.placements || []).find((p) => p.id === id);

/** What each icon last showed, to touch only those whose states changed. */
const shown = new WeakMap();

function paint(el) {
  const hass = el._hass;
  if (!hass?.states || !live(el)) return;
  let placed;
  const readings = () => el.shadowRoot.querySelectorAll(".device .badge").length;
  const had = readings();
  for (const node of el.shadowRoot.querySelectorAll(".device:not(.gone)")) {
    const before = shown.get(node);
    const same =
      before?.ids.length && before.entities === hass.entities && before.ids.every((id, i) => hass.states[id] === before.states[i]);
    if (same) continue;
    placed ??= new Map((el._plan?.placements || []).map((p) => [p.id, p]));
    const placement = placed.get(node.dataset.device);
    if (!placement) continue;
    const ids = faceEntities(hass, placement);
    shown.set(node, { entities: hass.entities, ids, states: ids.map((id) => hass.states[id]) });
    show(node, look(hass, placement, ids));
  }
  // A reading that came or went changes what the names have to keep clear of.
  if (el._drawn && readings() !== had) layoutLabels(el);
}

function show(node, face) {
  node.classList.toggle("on", Boolean(face?.active));
  node.classList.toggle("moving", Boolean(face?.moving));
  node.classList.toggle("unavailable", Boolean(face?.unavailable));
  if (face?.colour) node.style.setProperty("--live", face.colour);
  else node.style.removeProperty("--live");
  let badge = node.querySelector(".badge");
  if (face?.badge) {
    if (!badge) {
      badge = node.ownerDocument.createElement("span");
      badge.className = "badge";
      badge.setAttribute("aria-hidden", "true");
      node.append(badge);
    }
    badge.textContent = face.badge;
  } else badge?.remove();
  // The name with its state, for a screen reader and the pointer.
  node.dataset.label ??= node.getAttribute("aria-label") ?? "";
  const label = face ? `${node.dataset.label}: ${face.text}` : node.dataset.label;
  node.setAttribute("aria-label", label);
  node.setAttribute("title", label);
}

/** The device's default action, or what stands in for one. */
function tap(el, id) {
  const placement = placementOf(el, id);
  const hass = el._hass;
  if (!placement || !hass) return;
  const action = tapAction(hass, placement);
  if (action.type === "run") {
    callEntity(hass, action.domain, action.service, action.entity_id).catch((err) => notify(el, hass, action.entity_id, err));
  } else if (action.type === "info") moreInfo(el, action.entity_id);
  else openDialog(el, id);
}

/** The press being timed, if any: stop it. */
function release(el) {
  el._press?.();
  el._press = null;
}

/** Time a press on an icon: held still long enough, it opens the dialog. */
function onPointerDown(el, event) {
  const node = nodeOf(el, event);
  if (!node) return false;
  release(el);
  el._swallow = false;
  if (event.button !== 0 || event.isPrimary === false) return true;
  const { clientX, clientY, pointerId } = event;
  const at = node.getBoundingClientRect();
  // Given up as a hold, a press isn't a tap either.
  const spoil = () => {
    el._swallow = true;
    release(el);
  };
  const listeners = {
    pointermove: (e) => e.pointerId === pointerId && Math.hypot(e.clientX - clientX, e.clientY - clientY) > SLOP && spoil(),
    pointerup: () => release(el),
    // The browser took the press to scroll.
    pointercancel: spoil,
    // A second finger: a pinch, not a hold.
    pointerdown: (e) => e.pointerId !== pointerId && spoil(),
    wheel: spoil,
  };
  const timer = setTimeout(() => {
    // A press this long is never a tap, whether or not it opens anything.
    spoil();
    // Scrolled or redrawn from under the pointer: not held.
    const now = node.getBoundingClientRect();
    if (node.isConnected === false || Math.hypot(now.left - at.left, now.top - at.top) > SLOP) return;
    openDialog(el, node.dataset.device);
    // A finger let go after a hold puts the focus on the icon: take it back.
    globalThis.addEventListener("pointerup", () => setTimeout(() => focusDialog(el)), { capture: true, once: true });
  }, HOLD_MS);
  for (const [type, fn] of Object.entries(listeners)) globalThis.addEventListener(type, fn, true);
  el._press = () => {
    clearTimeout(timer);
    for (const [type, fn] of Object.entries(listeners)) globalThis.removeEventListener(type, fn, true);
  };
  return true;
}

function onClick(el, event) {
  const node = nodeOf(el, event);
  if (!node) return false;
  // Letting go after a hold, or a drift, is not a tap. (A key's click has no detail.)
  const spoilt = el._swallow && event.detail !== 0;
  el._swallow = false;
  if (!spoilt) tap(el, node.dataset.device);
  return true;
}

/** A right-click, the menu key, or the long press some browsers report as one. */
function onContextMenu(el, event) {
  const node = nodeOf(el, event);
  if (!node) return false;
  event.preventDefault();
  if (el._press) el._swallow = true;
  release(el);
  openDialog(el, node.dataset.device);
  return true;
}

function onKey(el, event) {
  const node = nodeOf(el, event);
  if (!node) return false;
  if ((event.key === "Enter" && event.shiftKey) || event.key === "ContextMenu") {
    event.preventDefault();
    openDialog(el, node.dataset.device);
    return true;
  }
  if (event.key !== "Enter" && event.key !== " ") return false;
  // A key held down doesn't switch a light over and over.
  if (event.repeat) event.preventDefault();
  return true;
}

export const liveLayer = {
  svg: () => "",
  states(el) {
    if (!live(el)) {
      release(el);
      closeDialog(el);
    }
    paint(el);
    updateDialog(el);
  },
  click: onClick,
  key: onKey,
  contextmenu: onContextMenu,
  pointerdown: onPointerDown,
};
