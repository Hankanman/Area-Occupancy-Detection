// Lining the house outline up with the rooms (#948): dragged by its line, or
// with "Move the outline" on by anything on the plan. It's drawn as moved at
// once; the server does the same sum and keeps north and the anchor true.

import { dragging, keptFloors, metres, middleInFrame, nextSave } from "./floor-plan-outline.js";
import { shownOutline } from "./floor-plan-osm.js";
import { FINE, GRID, moveRoom, wallLines } from "./outline-edit.js";

/** The plan's own limit, metres either way. */
const MAX_COORD = 1000;
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

const mm = (v) => Math.round(v * 1000);

/**
 * The corners turned by quarters clockwise about the middle of their box,
 * then shifted. In whole millimetres, exactly as the server does it: the next
 * move says what it moved from.
 */
export function moved(points, dx, dz, turns = 0) {
  const ints = points.map(([x, z]) => [mm(x), mm(z)]);
  // Twice the middle, so half a millimetre is exact. With one odd side the
  // corners round one way, and the next turn undoes it: turns never creep.
  const [mx, mz] = [0, 1].map((axis) => {
    const own = ints.map((p) => p[axis]);
    return Math.min(...own) + Math.max(...own);
  });
  const half = turns % 2 && (mx + mz) % 2 ? (mx % 2 ? -1 : 1) : 0;
  return ints.map(([x, z]) => {
    let [u, v] = [2 * x - mx, 2 * z - mz];
    for (let i = 0; i < turns; i += 1) [u, v] = [-v, u];
    return [((u + mx + half) / 2 + mm(dx)) / 1000, ((v + mz + half) / 2 + mm(dz)) / 1000];
  });
}

/** A shift that keeps every corner on the plan. */
function onPlan(points, by) {
  return by.map((d, axis) => {
    const own = points.map((p) => p[axis]);
    return mm(Math.min(MAX_COORD - Math.max(...own), Math.max(-MAX_COORD - Math.min(...own), d))) / 1000;
  });
}

/** Draw the outline moved, and ask the page to keep the move. */
function commit(el, [dx, dz], turns = 0) {
  const points = shownOutline(el);
  if (!points || (!dx && !dz && !turns)) return el._renderDrawn();
  el._osmDraft = moved(points, dx, dz, turns);
  el._note = "";
  const seq = nextSave(el);
  el._renderDrawn();
  el.dispatchEvent(new CustomEvent("outline-move", { detail: { points, dx, dz, turns, seq }, bubbles: true, composed: true }));
}

/** Whether the mode is still on: drawing a room or a picture ends it. */
export const moving = (el) => Boolean(el._osmMove && el._outlines && !el._trace && !el._pic?.open && shownOutline(el));

/** "Move the outline": nothing else on the plan is picked while it's on. */
export function startMoving(el) {
  if (!el._outlines || !shownOutline(el)) return;
  el._trace = null;
  el._pic = {};
  el._outlineRoom = el._outlinePoints = el._outlineCorner = el._outlineWall = null;
  el._opening = el._openingDraft = el._removing = el._resketch = null;
  el._note = "";
  el._osmMove = true;
  el._focusAfter = ".editor";
  el._renderDrawn();
}

function stopMoving(el) {
  el._osmMove = false;
  el._focusAfter = ".editor";
  el._renderDrawn();
}

export function moveBar(el) {
  if (!el._osmMove) return "";
  return `<div class="editor moving" role="group" tabindex="-1" aria-label="Move the outline">
      <div class="what">Move the outline <span class="hint">Drag anywhere on the plan. Its walls line up with your rooms; hold Shift to move it freely. Arrow keys move it 5 cm, or 1 cm with Shift. Rooms don't move.</span></div>
      <button type="button" data-osm-move="turn">Turn</button>
      <button type="button" data-osm-move="done">Done moving</button>
    </div>`;
}

function drag(el, event) {
  const floorId = event.target.closest(".plan")?.dataset.floor;
  const start = metres(el, event, floorId);
  const from = shownOutline(el);
  if (!start || !from) return;
  event.preventDefault();
  const floor = keptFloors(el).find((f) => f.id === floorId);
  const lines = wallLines((floor?.rooms ?? []).map((r) => r.points));
  // Kept on the element: a move refused meanwhile is dropped from here too.
  el._osmBefore = el._osmDraft;
  let by = [0, 0];
  dragging(el, event, {
    move(e) {
      const to = metres(el, e, floorId);
      if (!to) return;
      const want = middleInFrame(el, floorId, from, [to[0] - start[0], to[1] - start[1]]);
      // Lined up as a room would be, then only the shift is kept.
      const lined = moveRoom(from, want, lines, e.shiftKey);
      by = onPlan(from, [0, 1].map((axis) => mm(lined[0][axis] - from[0][axis]) / 1000));
      el._osmDraft = moved(from, ...by);
      el._renderDrawn();
    },
    cancel() {
      el._osmDraft = el._osmBefore;
    },
    drop() {
      el._osmDraft = el._osmBefore;
      commit(el, by);
    },
  });
}

/** Above the room and door editors, so the mode takes every press on the plan. */
export const osmMoveLayer = {
  focus(el) {
    const node = el._osmMove ? el.shadowRoot.activeElement : null;
    if (!node?.closest?.(".editor.moving")) return null;
    return node.dataset.osmMove ? `[data-osm-move="${node.dataset.osmMove}"]` : ".editor";
  },
  pointerdown(el, event) {
    if (!el._outlines) return false;
    const taken = el._osmMove ? event.target.closest?.(".plan") : event.target.closest?.(".osm-hit");
    if (!taken) return false;
    if (event.button === 0) drag(el, event);
    return true;
  },
  click(el, event) {
    if (!el._outlines) return false;
    const action = event.target.closest?.("[data-osm-move]")?.dataset.osmMove;
    if (action === "turn") commit(el, [0, 0], 1);
    else if (action === "done") stopMoving(el);
    else return Boolean(event.target.closest?.(".osm-hit") || (el._osmMove && event.target.closest?.(".plan")));
    return true;
  },
  key(el, event) {
    if (!el._osmMove || event.target.matches?.("input, select")) return false;
    const arrow = ARROWS[event.key];
    if (event.key === "Escape") {
      event.preventDefault();
      stopMoving(el);
    } else if (arrow) {
      event.preventDefault();
      const step = event.shiftKey ? FINE : GRID;
      const points = shownOutline(el);
      if (points) commit(el, onPlan(points, [arrow[0] * step, arrow[1] * step]));
    }
    // No other key reaches the shape editor meanwhile.
    return true;
  },
};
