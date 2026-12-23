// "Draw a room" (#942): a room traced by pressing its corners, then named.
// The sums at the top have no DOM; the rest is a layer of the drawn plan
// (DRAWN_LAYERS). It saves as the outline editor does ("outline-save"), and
// the server checks the outline.
//
// The state is el._trace, which goes with the selection to the element that
// replaces this one: {floor, rooms (ids there at the start), points and
// free (which corners were placed with Shift), cursor (metres), closed, what
// (the choice made), name, note, seq, drawn (the corners as pressed, when
// closing slid one), sent}. `sent` is the plan it was sent from; "lost" while
// a dropped connection leaves it unknown whether it was saved, "unsure" after.

import { keptFloors, metres, nextSave, houseOf } from "./floor-plan-outline.js";
import { PX_PER_M, escape } from "./floor-plan-shared.js";
import { goToFloor, isShown, showFloor } from "./floor-plan-floors.js";
import { ALIGN, FINE, GRID, houseLines, overlaps, snapTo, wallLines } from "./outline-edit.js";
import { bounds, contains, drawnBy, edgeDistance, notOnPlan } from "./plan-geometry.js";
import { planFloor } from "./room-edit.js";

/** A press this close to a corner (screen pixels) is that corner. */
const CLOSE_PX = 14;
/** Two presses on one place within this long: a double-click. */
const DOUBLE_MS = 450;
/** How far the keyboard's crosshair goes with each arrow (metres). */
const STEP = 0.1;
/** Room round a floor's rooms to draw the next one in (metres). */
const SPACE = 3;
/** How far the last corner slides to square up the closing wall (metres). */
const SLIDE = 0.5;
/** The server's own limit on a room's corners. */
const MAX_CORNERS = 200;
/** A device this near a wall counts as in the room (metres). */
const ON_WALL = 0.05;
/** What's on the plan that no key or press reaches while a room is drawn. */
const UNDER = ".room, .o-wall, .o-corner, .o-reach, .o-opening";

const mm = (v) => Math.round(v * 1000) / 1000 + 0;
const equal = (a, b) => Math.abs(a[0] - b[0]) < 1e-6 && Math.abs(a[1] - b[1]) < 1e-6;

/**
 * Where a corner pressed at `at` goes, after `points`: onto the other rooms'
 * (`lines`) and this one's own wall lines, else the grid, then level or
 * upright with the last corner. `free`: any angle, on a finer grid, and past
 * the `house` outline. One of this room's own lines in reach beats the
 * outline, however near: a square room matters more than an approximate guide.
 */
export function nextCorner(points, at, lines, free = false, house = []) {
  const own = wallLines([points]);
  const grid = free ? FINE : GRID;
  const last = points[points.length - 1];
  // The shorter way off the last corner is given up, to keep the wall square.
  const axis = !last || free ? null : Math.abs(at[0] - last[0]) >= Math.abs(at[1] - last[1]) ? 1 : 0;
  const placed = at.map((v, i) => (i === axis ? last[i] : v));
  return ["xs", "zs"].map((side, i) => {
    if (i === axis) return last[i];
    const mine = own[side].some((line) => Math.abs(line - at[i]) <= ALIGN + 1e-6);
    return snapTo(at[i], [...lines[side], ...own[side]], grid, free || mine ? [] : houseLines(house, i, placed[1 - i]));
  });
}

/** The length of the wall to `to` from the last corner, as words. */
export const wallTo = (points, to) => {
  const last = points[points.length - 1];
  return last && to ? `${Math.hypot(to[0] - last[0], to[1] - last[1]).toFixed(2)} m` : "";
};

const level = (a, b) => Math.abs(a[1] - b[1]) < 1e-6;
const upright = (a, b) => Math.abs(a[0] - b[0]) < 1e-6;

/** Whether the wall that closes the outline is at an angle. */
export const slanted = (points) => points.length > 2 && !level(points[0], points[points.length - 1]) && !upright(points[0], points[points.length - 1]);

const side = (p, q, r) => Math.sign(Math.round(((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) * 1e6));
const between = (p, a, b) => side(a, b, p) === 0 && [0, 1].every((i) => p[i] >= Math.min(a[i], b[i]) - 1e-9 && p[i] <= Math.max(a[i], b[i]) + 1e-9);

/** Whether an outline's walls cross, touch or run back over each other, as the server judges it. */
export function crosses(points) {
  const n = points.length;
  const edge = (i) => [points[i], points[(i + 1) % n]];
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      const [a, b] = edge(i);
      const [c, d] = edge(j);
      // Neighbours share a corner, and may only meet there.
      if (j === i + 1 ? between(d, a, b) || between(a, c, d) : i === 0 && j === n - 1 ? between(c, a, b) || between(b, c, d) : false) return true;
      if (j === i + 1 || (i === 0 && j === n - 1)) continue;
      const across = side(c, d, a) * side(c, d, b) < 0 && side(a, b, c) * side(a, b, d) < 0;
      if (across || between(a, c, d) || between(b, c, d) || between(c, a, b) || between(d, a, b)) return true;
    }
  }
  return false;
}

/**
 * The corners with the last one slid along its own wall, to square up the
 * closing one. Left alone when that's too far, when its wall is at an angle,
 * when it was placed freely (`free`), when it sits on a wall line of one of
 * the `others` rooms, or when sliding would cross a wall or a room.
 */
export function squared(points, free = false, others = []) {
  if (free || !slanted(points)) return points;
  const [first, before, last] = [points[0], points[points.length - 2], points[points.length - 1]];
  const axis = level(before, last) ? 0 : upright(before, last) ? 1 : null;
  if (axis === null || Math.abs(last[axis] - first[axis]) > SLIDE) return points;
  // Put there to meet that room: moving it would leave a gap.
  const lines = wallLines(others);
  if ((axis ? lines.zs : lines.xs).some((line) => Math.abs(line - last[axis]) < 1e-6)) return points;
  const to = last.map((v, i) => (i === axis ? first[i] : v));
  if (points.some((p) => equal(p, to))) return points;
  const slid = [...points.slice(0, -1), to];
  if (crosses(slid) && !crosses(points)) return points;
  return others.some((other) => overlaps(slid, other) && !overlaps(points, other)) ? points : slid;
}

/** How many devices are in the room as it is that the new outline leaves out. */
export function leftOutside(placements, floorId, was, now) {
  const inside = (points, p) => contains(points, p.x, p.z) || edgeDistance(points, p.x, p.z) <= ON_WALL;
  return (placements || []).filter((p) => p.floor_id === floorId && inside(was, p) && !inside(now, p)).length;
}

/** A choice made that the plan no longer offers: back to none, and said. */
export function recheck(trace, plan) {
  if (!trace.what) return;
  const { off, redraw } = choicesFor(plan, trace.floor);
  if ([...off.map((a) => `area:${a.area_id}`), ...redraw.map((r) => `room:${r.id}`)].includes(trace.what)) return;
  Object.assign(trace, { what: "", note: "The area you chose isn't free any more. Choose another, or type a name." });
}

/** The room holding the outline sent, if it's on the plan: its reply may have found no one. */
export const kept = (trace, plan) =>
  trace.sent
    ? (planFloor(plan.building, trace.floor)?.rooms || []).find((r) => r.points.length === trace.points.length && r.points.every((p, i) => equal(p, trace.points[i])))
    : undefined;

/** The connection dropped as the room was saved: say so, and hold it until that's known. */
export function lost(trace) {
  Object.assign(trace, { sent: "lost", note: "The connection to Home Assistant dropped. Checking whether the room was saved once it's back." });
}

/** Looked again, and the room isn't there: offer to send it again. */
export function unsaved(trace) {
  Object.assign(trace, { sent: "unsure", note: "The connection dropped, and the room isn't on the plan. Try again." });
}

/**
 * What a traced outline can be on a floor: the areas with no room yet that
 * belong there, and the rooms there whose shape is still the sketch's.
 */
export function choicesFor(plan, floorId) {
  const floor = planFloor(plan.building, floorId);
  const areas = [...(plan.areas || []), ...(plan.other_areas || [])];
  const off = [...notOnPlan(plan.building, plan.areas), ...(plan.other_areas || [])].filter(
    (a) => !a.floor_id || !floor?.ha_floor || a.floor_id === floor.ha_floor
  );
  const redraw = (floor?.rooms || [])
    .filter((r) => r.area_id && !r.measured)
    .map((r) => ({ id: r.id, area_id: r.area_id, name: areas.find((a) => a.area_id === r.area_id)?.area_name ?? r.name }));
  return { off, redraw };
}

/** What to save for the outline drawn: save_outline's fields, or what's missing. */
export function tracedRoom(trace, plan) {
  const { off, redraw } = choicesFor(plan, trace.floor);
  const base = { floor_id: trace.floor, points: trace.points, measured: true };
  const what = trace.what || "";
  if (what.startsWith("area:")) {
    const area = off.find((a) => `area:${a.area_id}` === what);
    if (area) return { fields: { ...base, area_id: area.area_id, add: true } };
  } else if (what.startsWith("room:")) {
    const room = redraw.find((r) => `room:${r.id}` === what);
    if (room) return { fields: { ...base, room_id: room.id } };
  } else {
    const name = String(trace.name ?? "").trim();
    if (name) return { fields: { ...base, name, add: true } };
  }
  return { missing: "Choose an area, or type a name for a room without one." };
}

/** Why a drawing can't go on with the plan as it now is; "" if it can. */
export function ended(trace, plan) {
  if (drawnBy(plan)) return `${drawnBy(plan)} now draws the plan, so the room you were drawing was dropped.`;
  const floor = planFloor(plan.building, trace.floor);
  const ids = new Set((floor?.rooms || []).map((r) => r.id));
  if ((!floor && trace.rooms.length) || trace.rooms.some((id) => !ids.has(id))) {
    return "A room on that floor was removed, so the room you were drawing was dropped.";
  }
  return "";
}

/** End the drawing, saying why if there's a reason. */
export function stop(el, note = "") {
  const floor = el._trace?.floor;
  el._trace = null;
  if (note) el._note = note;
  else if (floor) el._focusAfter = `[data-trace="start"][data-floor-id="${CSS.escape(floor)}"]`;
}

const editable = (el) => Boolean(el._outlines) && !drawnBy(el._plan);
const on = (el, floorId) => (el._trace?.floor === floorId ? el._trace : null);
/** Sent, with no answer and no new plan since: nothing else may be done to it. */
const waiting = (el) => Boolean(el._trace?.sent) && (el._trace.sent === el._plan || el._trace.sent === "lost");
const rooms = (el) => keptFloors(el).find((f) => f.id === el._trace.floor)?.rooms || [];

/** The next corner if pressed at `at`: the first one, when it's on that. */
function aim(el, at, free) {
  const { points } = el._trace;
  const near = CLOSE_PX / PX_PER_M / Number(el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(el._trace.floor)}"]`)?.dataset.scale || 1);
  if (points.length >= 3 && Math.hypot(at[0] - points[0][0], at[1] - points[0][1]) <= near) return [...points[0]];
  return nextCorner(points, at, wallLines(rooms(el).map((r) => r.points)), free, houseOf(el));
}

/** Say something to a screen reader, and on the page. */
function say(el, text) {
  const node = el.shadowRoot.querySelector("[data-trace-says]");
  if (node) node.textContent = text;
}

function redraw(el, focus, said) {
  if (focus) el._focusAfter = focus;
  el._renderDrawn();
  // In a region just drawn, a change is what gets announced.
  if (said) setTimeout(() => say(el, said));
}

const SURFACE = '[data-trace="surface"]';
/** Further than any screen reaches round a plan (plan pixels). */
const SURROUND = 20000;

function start(el, floorId) {
  // One drawing at a time, and the one begun may be out of sight: back to it
  // rather than lose it.
  const begun = el._trace;
  if (begun?.points.length && begun.floor !== floorId) {
    goToFloor(el, begun.floor);
    el._note = "Finish or stop the room you're drawing on this floor first.";
    redraw(el, SURFACE);
    return;
  }
  el._outlineRoom = el._outlinePoints = el._removing = el._resketch = null;
  el._outlineCorner = el._outlineWall = el._opening = el._openingDraft = null;
  el._pic = {};
  el._note = "";
  // A reply still on its way for an earlier change isn't this drawing's.
  nextSave(el);
  const floor = keptFloors(el).find((f) => f.id === floorId) ?? planFloor(el._plan.building, floorId);
  el._trace = { floor: floorId, rooms: (floor?.rooms || []).map((r) => r.id), points: [], free: [], cursor: null, closed: false, what: "", name: "" };
  redraw(el, SURFACE, "Drawing a room. Press each corner in turn.");
}

/** Every corner is in: ask what the room is. */
function close(el) {
  const trace = el._trace;
  if (trace.points.length < 3) {
    trace.note = "A room needs at least three corners.";
    redraw(el, SURFACE);
    return;
  }
  const points = squared(trace.points, trace.free[trace.points.length - 1], rooms(el).map((r) => r.points));
  Object.assign(trace, { closed: true, cursor: null, note: "", drawn: points === trace.points ? null : trace.points, points });
  redraw(el, 'select[name="trace-what"]', `${trace.points.length} corners. Now choose what the room is.`);
  // The bar may be a screen's height down: bring it, and what has focus, up.
  setTimeout(() => {
    const behavior = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
    el.shadowRoot.querySelector(".trace-panel")?.scrollIntoView?.({ block: "nearest", behavior });
  });
}

/** A corner at `at`, or the outline closed if that's where it is. */
function place(el, at, free) {
  const trace = el._trace;
  const to = aim(el, at, free);
  const { points } = trace;
  if (points.length >= 3 && equal(to, points[0])) return close(el);
  const full = points.length >= MAX_CORNERS;
  if (full || points.some((p) => equal(p, to))) {
    trace.note = full ? `A room can have at most ${MAX_CORNERS} corners. Finish it, or take some back.` : "There's a corner there already.";
    redraw(el, SURFACE, trace.note);
    return undefined;
  }
  const length = wallTo(points, to);
  trace.points = [...points, to];
  trace.free = [...trace.free.slice(0, points.length), free];
  trace.cursor &&= to;
  trace.note = "";
  redraw(el, SURFACE, `Corner ${trace.points.length} placed.${length ? ` Wall ${length}.` : ""}`);
  return undefined;
}

function takeBack(el) {
  const trace = el._trace;
  // Back to the corners as they were pressed.
  if (trace.closed) Object.assign(trace, { closed: false, note: "", points: trace.drawn ?? trace.points, drawn: null });
  else {
    trace.points = trace.points.slice(0, -1);
    if (trace.cursor) trace.cursor = trace.points[trace.points.length - 1] ?? trace.cursor;
  }
  redraw(el, SURFACE, `${trace.points.length} corner${trace.points.length === 1 ? "" : "s"}.`);
}

/** Send the outline, named. The drawing stays until the server has taken it. */
function add(el) {
  const trace = el._trace;
  if (waiting(el)) return;
  const { fields, missing } = tracedRoom(trace, el._plan);
  if (missing) {
    trace.note = missing;
    redraw(el, 'input[name="trace-name"]');
    return;
  }
  Object.assign(trace, { note: "", sent: el._plan });
  trace.seq = nextSave(el);
  el._note = "";
  redraw(el, ".trace-panel");
  el.dispatchEvent(new CustomEvent("outline-save", { detail: { ...fields, traced: true, seq: trace.seq }, bubbles: true, composed: true }));
}

/** The line to where the next corner would go, without redrawing the plan. */
function preview(el, to) {
  const { points, floor } = el._trace;
  const origin = el._frames[floor];
  const last = points[points.length - 1];
  const find = (name) => el.shadowRoot.querySelector(`.trace ${name}`);
  if (!origin) return;
  const px = ([x, z]) => [(x - origin.x) * PX_PER_M, (z - origin.z) * PX_PER_M];
  const line = find(".t-next");
  const label = find(".t-length");
  const [x2, y2] = to ? px(to) : [0, 0];
  const [x1, y1] = to && last ? px(last) : [x2, y2];
  for (const [key, value] of Object.entries({ x1, y1, x2, y2 })) line?.setAttribute(key, value);
  if (label) {
    label.setAttribute("x", (x1 + x2) / 2);
    label.setAttribute("y", (y1 + y2) / 2 - 6);
    label.textContent = to ? wallTo(points, to) : "";
  }
}

/** The mouse over the plan: the line follows it. A finger scrolls instead. */
function onMove(el, event) {
  const trace = el._trace;
  if (!trace || trace.closed || event.pointerType === "touch" || !event.target.closest?.(SURFACE)) return false;
  const at = metres(el, event, trace.floor);
  if (at && trace.points.length) preview(el, aim(el, at, event.shiftKey));
  return true;
}

function onClick(el, event) {
  if (!editable(el)) return false;
  const trace = el._trace;
  // The floor's re-sketch ends a drawing on it: its walls are about to move.
  const sketch = event.target.closest?.('[data-resketch="go"]');
  if (trace && sketch?.dataset.floorId === trace.floor) {
    stop(el, "The floor was re-sketched, so the room you were drawing was dropped.");
    return false;
  }
  if (trace && event.target.closest?.(SURFACE)) {
    if (trace.closed) return true;
    // A click made by a key has no place to give.
    const at = event.detail === 0 ? null : metres(el, event, trace.floor);
    if (!at) return true;
    trace.cursor = null;
    const again = el._tracePress && event.timeStamp - el._tracePress.at < DOUBLE_MS && Math.hypot(event.clientX - el._tracePress.x, event.clientY - el._tracePress.y) < CLOSE_PX;
    el._tracePress = { at: event.timeStamp, x: event.clientX, y: event.clientY };
    if (again) {
      el._tracePress = null;
      close(el);
    } else place(el, at, event.shiftKey);
    return true;
  }
  // Rooms, walls and doors on any floor are out of reach while drawing.
  if (trace && event.target.closest?.(UNDER)) return true;
  const button = event.target.closest?.("[data-trace]");
  if (!button) return Boolean(event.target.closest?.(".trace-panel"));
  const action = button.dataset.trace;
  if (action === "show" && trace) {
    showFloor(el, trace.floor);
    el.shadowRoot.querySelector(SURFACE)?.focus({ preventScroll: true });
    return true;
  }
  // Until the answer is in, the drawing sent stays as it is.
  if (waiting(el)) return true;
  if (action === "start") start(el, button.dataset.floorId);
  else if (!trace) return true;
  else if (action === "stop") {
    stop(el);
    el._renderDrawn();
  } else if (action === "back") takeBack(el);
  else if (action === "close") close(el);
  else if (action === "add") add(el);
  return true;
}

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

function onKey(el, event) {
  const trace = el._trace;
  if (!trace || !editable(el) || !isShown(el, trace.floor)) return false;
  const typing = event.target.matches?.("input, select");
  const surface = event.target.closest?.(SURFACE);
  if (event.key === "Escape") {
    event.preventDefault();
    if (waiting(el)) return true;
    stop(el);
    el._renderDrawn();
  } else if (event.target.closest?.(UNDER)) {
    // Tab still moves on; no other key acts on what's under the drawing.
    if (event.key === "Tab") return false;
    event.preventDefault();
  } else if (event.key === "Backspace" && !typing) {
    event.preventDefault();
    takeBack(el);
  } else if (event.key === "Enter" && event.target.matches?.('input[name="trace-name"]')) {
    event.preventDefault();
    add(el);
  } else if (surface && !trace.closed && ARROWS[event.key]) {
    event.preventDefault();
    const [dx, dz] = ARROWS[event.key];
    const origin = el._frames[trace.floor];
    const from = trace.cursor ?? trace.points[trace.points.length - 1] ?? [origin.x + origin.width / PX_PER_M / 2, origin.z + origin.height / PX_PER_M / 2];
    const step = event.shiftKey ? FINE : STEP;
    // Where the plan fits its space, no further than what's in view.
    const low = el._fills ? [origin.x, origin.z] : [-Infinity, -Infinity];
    const high = el._fills ? [origin.x + origin.width / PX_PER_M, origin.z + origin.height / PX_PER_M] : [Infinity, Infinity];
    trace.cursor = [dx, dz].map((d, axis) => mm(Math.min(high[axis], Math.max(low[axis], from[axis] + d * step))));
    const to = aimFromKeys(el, event.shiftKey);
    showCross(el);
    preview(el, to);
    say(el, trace.points.length ? `Wall ${wallTo(trace.points, to)}` : `Crosshair ${to[0].toFixed(2)}, ${to[1].toFixed(2)}`);
  } else if (surface && event.key === "Enter") {
    event.preventDefault();
    if (event.repeat || trace.closed) return true;
    // With the crosshair out, Enter places a corner there; on the first or
    // the last corner, and with a mouse in use, it closes the room.
    if (!trace.cursor) close(el);
    else {
      const last = trace.points[trace.points.length - 1];
      if (last && equal(aimFromKeys(el, event.shiftKey), last)) close(el);
      else place(el, trace.cursor, event.shiftKey);
    }
  } else {
    // Enter and Space press a button themselves: nothing below hears them.
    return Boolean(surface || event.target.closest?.(".trace-panel, [data-trace]"));
  }
  return true;
}

/**
 * Where the keyboard's next corner goes. The arrows are exact already, so
 * only squared to the last corner, unless Shift: snapping would hold the
 * crosshair on a line it is trying to leave.
 */
function aimFromKeys(el, free) {
  const { points, cursor } = el._trace;
  const last = points[points.length - 1];
  if (!last || free) return cursor;
  const axis = Math.abs(cursor[0] - last[0]) >= Math.abs(cursor[1] - last[1]) ? 1 : 0;
  return cursor.map((v, i) => (i === axis ? last[i] : v));
}

function showCross(el) {
  const { floor, cursor } = el._trace;
  const origin = el._frames[floor];
  const node = el.shadowRoot.querySelector(".trace .t-cross");
  if (node && cursor) node.setAttribute("transform", `translate(${(cursor[0] - origin.x) * PX_PER_M} ${(cursor[1] - origin.z) * PX_PER_M})`);
}

/** The choice made, or the name typed: kept, as the card can be replaced. */
function onChange(el, event) {
  const field = event.target.closest?.('[name="trace-what"], [name="trace-name"]');
  if (!field || !el._trace) return false;
  if (field.getAttribute("name") === "trace-what") {
    el._trace.what = field.value;
    redraw(el, 'select[name="trace-what"]');
  } else el._trace.name = field.value;
  return true;
}

function onInput(el, event) {
  const field = event.target.closest?.('[name="trace-name"]');
  if (!field || !el._trace) return false;
  el._trace.name = field.value;
  return true;
}

function drawing(el, { floor, px, origin }) {
  const trace = on(el, floor.id);
  if (!trace || !editable(el)) return "";
  const at = trace.points.map(px);
  const path = at.map((p) => p.join(",")).join(" ");
  const cross = trace.cursor ? px(trace.cursor) : null;
  // Past the plan's frame where it fits the space, whose edges cut it off.
  const past = el._fills ? SURROUND : 0;
  return `<g class="trace">
      <rect class="t-surface" data-trace="surface" x="${-past}" y="${-past}" width="${origin.width + 2 * past}" height="${origin.height + 2 * past}" tabindex="0" role="application"
        aria-label="Draw the room's corners. Arrow keys move the crosshair, Enter places a corner, Backspace takes one back, Escape stops."></rect>
      <${trace.closed ? "polygon" : "polyline"} class="t-walls${trace.closed ? " closed" : ""}" points="${path}"></${trace.closed ? "polygon" : "polyline"}>
      <line class="t-next" x1="0" y1="0" x2="0" y2="0"></line>
      ${at.map(([x, y], i) => `<circle class="t-corner${i ? "" : " first"}" cx="${x}" cy="${y}" r="${i ? 4 : 7}"></circle>`).join("")}
      ${cross ? `<path class="t-cross" transform="translate(${cross[0]} ${cross[1]})" d="M-12 0H12M0 -12V12"></path>` : `<path class="t-cross"></path>`}
      <text class="t-length" x="0" y="0"></text>
    </g>`;
}

const option = (value, label, chosen) => `<option value="${escape(value)}"${value === chosen ? " selected" : ""}>${escape(label)}</option>`;

/** The bar under the floor being drawn on. */
function panel(el, floor) {
  const trace = on(el, floor.id);
  if (!trace || !editable(el)) return "";
  const held = waiting(el) ? " disabled" : "";
  const button = (action, label, plain = true) => `<button type="button"${plain ? ' class="plain"' : ""} data-trace="${action}"${held}>${label}</button>`;
  const n = trace.points.length;
  let body;
  if (!trace.closed) {
    const hint = n < 3
      ? `Press each corner in turn. Walls stay square; hold Shift for any angle. ${n} placed.`
      : `${n} corners, last wall ${wallTo(trace.points.slice(0, -1), trace.points[n - 1])}. Press the first one, double-click or press Enter to finish.`;
    body = `<div class="what">Draw a room <span class="hint">${hint}</span></div>
      ${n >= 3 ? button("close", "Finish", false) : ""}${n ? button("back", "Take back a corner") : ""}${button("stop", "Stop")}`;
  } else {
    const { off, redraw: again } = choicesFor(el._plan, floor.id);
    const picked = again.find((r) => `room:${r.id}` === trace.what);
    const outside = picked ? leftOutside(el._plan.placements, planFloor(el._plan.building, floor.id)?.id, planFloor(el._plan.building, floor.id)?.rooms.find((r) => r.id === picked.id).points, trace.points) : 0;
    const devices = outside ? ` ${outside} device${outside === 1 ? "" : "s"} will be outside it, and no longer count${outside === 1 ? "s" : ""} as in this room.` : "";
    const group = (label, options) => (options ? `<optgroup label="${label}">${options}</optgroup>` : "");
    body = `<div class="what">What is this room?</div>
      <label>Area<select name="trace-what">
        ${option("", "A room without an area", trace.what)}
        ${group("Not on the plan yet", off.map((a) => option(`area:${a.area_id}`, a.area_name, trace.what)).join(""))}
        ${group("Redraw a room not measured yet", again.map((r) => option(`room:${r.id}`, r.name, trace.what)).join(""))}
      </select></label>
      ${trace.what ? "" : `<label>Name<input name="trace-name" type="text" maxlength="100" value="${escape(trace.name)}"></label>`}
      ${picked ? `<span class="hint replaces">${escape(`${picked.name} already has a room here. This outline replaces it; its doors and windows move with its walls.${devices}`)}</span>` : ""}
      ${slanted(trace.points) ? `<span class="hint slant">The last wall is slanted.</span>` : ""}
      ${button("add", picked ? "Replace its outline" : "Add room", false)}${button("back", "Back to drawing")}${button("stop", "Stop")}`;
  }
  return `<div class="editor trace-panel" role="group" tabindex="-1" aria-label="${escape(`Drawing a room on ${floor.name || "the plan"}`)}">
      ${body}
      <div class="trace-note" role="status">${escape(trace.note || "")}</div>
      <div class="visually-hidden" role="status" data-trace-says></div>
    </div>`;
}

export const traceLayer = {
  /**
   * Stacked, space to draw beside the rooms there were. Elsewhere the frame
   * stays as it is: the whole space round the plan can be drawn on.
   */
  points(el, floor) {
    const trace = on(el, floor.id);
    if (!trace || !floor.rooms.length || el._fills) return [];
    const b = bounds(floor.rooms.filter((r) => trace.rooms.includes(r.id)).flatMap((r) => r.points));
    return trace.rooms.length ? [[b.minX - SPACE, b.minZ - SPACE], [b.maxX + SPACE, b.maxZ + SPACE]] : [];
  },
  svg: drawing,
  /** Out of Tab's way, as out of the pointer's, while a room is drawn. */
  update(el) {
    if (!el._trace || !editable(el)) return;
    for (const node of el.shadowRoot.querySelectorAll(".room[tabindex], .o-opening[tabindex]")) node.removeAttribute("tabindex");
  },
  title(el, floor) {
    if (!editable(el)) return "";
    const here = on(el, floor.id);
    // On another floor: why its rooms don't answer, and the way back.
    if (el._trace && !here) {
      const name = el._floors?.find((f) => f.id === el._trace.floor)?.name || "another floor";
      const notice = `<span class="trace-elsewhere">You're drawing a room on ${escape(name)}.
        <button type="button" class="floor-action" data-trace="show" data-floor-id="${escape(floor.id)}">Show it</button></span>`;
      // With no corner yet there's nothing to lose: a drawing can start here.
      // While one is being saved, the button shows as out of use.
      if (el._trace.points.length && !waiting(el)) return notice;
      return `${notice}<button type="button" class="floor-action" data-trace="start" data-floor-id="${escape(floor.id)}"${waiting(el) ? " disabled" : ""}>Draw a room</button>`;
    }
    return `<button type="button" class="floor-action" data-trace="${here ? "stop" : "start"}" data-floor-id="${escape(floor.id)}"${waiting(el) ? " disabled" : ""}>${here ? "Stop drawing" : "Draw a room"}</button>`;
  },
  below: panel,
  click: onClick,
  change: onChange,
  input: onInput,
  key: onKey,
  move: onMove,
  // A press on the drawing is its own: no room or handle under it drags.
  pointerdown: (el, event) => Boolean(el._trace && event.target.closest?.(`${SURFACE}, ${UNDER}`)),
};
