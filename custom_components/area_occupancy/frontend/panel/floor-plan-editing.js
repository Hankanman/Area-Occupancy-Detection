// What the drawn plan's editors (floor-plan-*.js) share: numbering saves, the
// floors as last kept, a pointer's place, and following a drag.

import { PX_PER_M } from "./floor-plan-shared.js";

/**
 * Outline saves, numbered across the page: a refusal names its save, and
 * only the latest one's counts, however many elements have come and gone.
 */
let outlineSaves = 0;

/** Number a save about to be made: the element's latest. */
export function nextSave(el) {
  outlineSaves += 1;
  el._saveSeq = outlineSaves;
  return outlineSaves;
}

/**
 * The plan's floors as the user has them: the plan last fetched, with the
 * rooms changed since (el._kept: id -> {seq, and what changed}), whose saves
 * are still on their way. Another room may be changed before they're back.
 */
export function keptFloors(el) {
  const floors = el._plan?.building?.floors || [];
  if (!el._kept?.size) return floors;
  const changed = (r) => {
    const { seq, ...changes } = el._kept.get(r.id) ?? {};
    return { ...r, ...changes };
  };
  return floors.map((f) => ({ ...f, rooms: (f.rooms || []).map(changed) }));
}

/** A pointer's place on a drawn floor, in metres. */
export function metres(el, event, floorId) {
  const plan = el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floorId)}"]`);
  const origin = el._frames[floorId];
  if (!plan || !origin) return null;
  const box = plan.getBoundingClientRect();
  const scale = box.width / Number(plan.dataset.width) || 1;
  return [origin.x + (event.clientX - box.left) / scale / PX_PER_M, origin.z + (event.clientY - box.top) / scale / PX_PER_M];
}

/**
 * How far a room may go: its middle stays inside the floor's frame, whichever
 * end it's held by, so it's never lost from sight.
 */
export function middleInFrame(el, floorId, points, by) {
  const frame = el._frames[floorId];
  return ["x", "z"].map((side, axis) => {
    const own = points.map((p) => p[axis]);
    const middle = (Math.min(...own) + Math.max(...own)) / 2;
    const size = (axis ? frame.height : frame.width) / PX_PER_M;
    return Math.min(frame[side] + size - middle, Math.max(frame[side] - middle, by[axis]));
  });
}

/** How far a press goes before it's a drag (screen pixels): a finger shakes more. */
const SLACK = 4;
const TOUCH_SLACK = 10;

/**
 * Follow a press until it's let go (`drop`), or taken away (`cancel`: nothing
 * is saved). `move` isn't called until the press has gone somewhere.
 */
export function dragging(el, event, { move, drop, cancel }) {
  const { pointerId, clientX, clientY } = event;
  const slack = event.pointerType === "touch" ? TOUCH_SLACK : SLACK;
  let gone = false;
  el.setPointerCapture(pointerId);
  el._dragging = true;
  const onMove = (e) => {
    if (e.pointerId !== pointerId) return;
    gone = gone || Math.hypot(e.clientX - clientX, e.clientY - clientY) >= slack;
    if (gone) move(e);
  };
  const stop = () => {
    el.removeEventListener("pointermove", onMove);
    el.removeEventListener("pointerup", onUp);
    el.removeEventListener("pointercancel", onCancel);
    el.removeEventListener("lostpointercapture", onCancel);
    globalThis.removeEventListener?.("keydown", onEscape, true);
    el._dragging = false;
    el._cancelDrag = null;
  };
  const onCancel = (e) => {
    if (!el._dragging || (e && e.pointerId !== pointerId)) return;
    stop();
    cancel?.();
    el._outlinePoints = null;
    el._renderDrawn();
  };
  const onUp = (e) => {
    if (e.pointerId !== pointerId) return;
    stop();
    drop();
  };
  // From the window: a press takes the focus nowhere, so the key may not
  // come to the plan at all.
  const onEscape = (e) => {
    if (e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    onCancel();
  };
  globalThis.addEventListener?.("keydown", onEscape, true);
  el.addEventListener("pointermove", onMove);
  el.addEventListener("pointerup", onUp);
  el.addEventListener("pointercancel", onCancel);
  el.addEventListener("lostpointercapture", onCancel);
  el._cancelDrag = () => onCancel();
}

/** A layer's handler, run only while the rooms' outlines are being edited. */
export const whileEditing = (handler) => (el, event) => Boolean(el._outlines) && handler(el, event);
