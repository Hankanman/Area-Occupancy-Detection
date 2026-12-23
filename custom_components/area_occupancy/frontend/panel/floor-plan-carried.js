// The ticked carried devices on the drawn plan (#1076): a layer of it. Bermuda
// knows which room a phone, watch or tag is in, so each room's devices sit
// together in a row under its name, never as a spot on the floor (a rough
// guess at where in it is floor-plan-position.js's circle). The plan says who carries what (`plan.carried`); where each one is
// comes from its Area sensor's live state.

import { places, within } from "./floor-plan-labels.js";
import { drawPositions, unwatchPositions } from "./floor-plan-position.js";
import { moreInfo } from "./live-actions.js";
import { placeOpenings } from "./plan-geometry.js";
import { PX_PER_M, escape } from "./floor-plan-shared.js";

const ICON = "mdi:cellphone-marker";
// On screen (px): a marker's height with its air, the space between two, the
// widest a marker gets, and "+2" or an icon alone.
const HIGH = 28;
const GAP = 6;
const WIDEST = 130;
// A name is cut shorter before it's left out: these widths still show some of it.
const CUTS = [WIDEST, 100, 74];
const SMALL = 48;
const STEP = 4;

/** Each ticked device, and the area its sensor puts it in now (or none). */
export function carriedNow(hass, carried = []) {
  // Someone with two ticked devices: their name wouldn't tell them apart.
  const has = new Map();
  for (const person of carried.flatMap((d) => d.people)) has.set(person, (has.get(person) ?? 0) + 1);
  return carried.map((device) => {
    const state = hass.states[device.area_sensor];
    const attributes = state?.attributes ?? {};
    const known = state && !["unavailable", "unknown"].includes(state.state) && !attributes.restored;
    const areaId = (known && attributes.area_id) || null;
    const owner = device.people.length === 1 && has.get(device.people[0]) === 1 ? hass.states[device.people[0]]?.attributes?.friendly_name : null;
    const name = device.name || "Unknown device";
    return { id: device.device_id, entity: device.area_sensor, name, label: owner || name, areaId, area: areaId && (hass.areas?.[areaId]?.name ?? state.state) };
  });
}

/** What no marker can say: who can't be placed, and who is off the plan. */
export function carriedAway(devices, drawn) {
  const lost = devices.filter((d) => !d.areaId).map((d) => d.name);
  const off = devices.filter((d) => d.areaId && !drawn.has(d.areaId)).map((d) => `${d.name} (${d.area})`);
  return [lost.length && `Not found: ${lost.join(", ")}`, off.length && `Not on the plan: ${off.join(", ")}`].filter(Boolean).join(" · ");
}

/** Whether a wall runs through a box: its corners alone miss a U's notch. */
function walled(points, [x0, y0, x1, y1]) {
  return points.some(([ax, ay], i) => {
    const [bx, by] = points[(i + 1) % points.length];
    let [from, to] = [0, 1];
    for (const [p, q] of [[ax - bx, ax - x0], [bx - ax, x1 - ax], [ay - by, ay - y0], [by - ay, y1 - ay]]) {
      if (p === 0 && q <= 0) return false;
      if (p < 0) from = Math.max(from, q / p);
      else if (p > 0) to = Math.min(to, q / p);
    }
    return from < to;
  });
}

const over = ([x, y], w, h, b) => x - w / 2 < b.x1 && x + w / 2 > b.x0 && y - h / 2 < b.y1 && y + h / 2 > b.y0;

/**
 * The free place for a w by h row nearest `at`, wholly in the room, clear of
 * the `blocked` boxes; up and down are tried before across. Null if none.
 */
export function carriedSpot(points, at, w, h, blocked, step = STEP) {
  // Half a pixel in, so a row flush with a wall still fits.
  const inside = ([x, y]) => [x - w / 2 + 0.5, y - h / 2 + 0.5, x + w / 2 - 0.5, y + h / 2 - 0.5];
  const free = (spot) => within(spot, w, h, points) && !walled(points, inside(spot)) && !blocked.some((b) => over(spot, w, h, b));
  if (free(at)) return at;
  return places(points, [w, h], step, ([x, y]) => Math.abs(y - at[1]) + 2 * Math.abs(x - at[0])).find(free) ?? null;
}

/**
 * For a row with no free place: its middle in the room, so it's never taken
 * for the next room's, and off the other `rows` if it can be.
 */
function centred(points, at, w, h, rows, step) {
  const spots = places(points, [0, 0], step, (p) => Math.hypot(p[0] - at[0], p[1] - at[1])).filter((p) => within(p, 1, 1, points));
  return spots.find((p) => !rows.some((b) => over(p, w, h, b))) ?? spots[0] ?? at;
}

// CJK, full-width forms and emoji take about an em; the rest a little over half.
const FULL_WIDTH = /[\u1100-\u115F\u2E80-\uA4CF\uAC00-\uD7A3\uF900-\uFAFF\uFE30-\uFE4F\uFF00-\uFF60\uFFE0-\uFFE6\u{20000}-\u{3FFFD}]|\p{Extended_Pictographic}/u;
const textWidth = (text) => [...text].reduce((sum, char) => sum + (FULL_WIDTH.test(char) ? 12 : 7), 0);
const wide = (device, cut) => Math.min(cut, Math.max(44, 34 + textWidth(device.label)));
const box = (points) => {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
};

/** The floor a door needs: what its leaf sweeps, or a step either side of a gap. */
function doorways({ floor, px, wall }) {
  return placeOpenings(floor, wall)
    .filter((o) => o.type !== "window")
    .map((o) => {
      const swings = o.type === "door" && o.style !== "passage";
      const [near, far] = !swings ? [0.2, -o.depth - 0.2] : o.swing === "in" ? [o.width, -o.depth] : [0, -o.depth - o.width];
      const corner = (along, into) => px([o.c[0] + o.u[0] * along + o.n[0] * into, o.c[1] + o.u[1] * along + o.n[1] * into]);
      return box([-1, 1].flatMap((side) => [near, far].map((into) => corner((side * o.width) / 2, into))));
    });
}

const marker = (d, short, cut = WIDEST) =>
  `<button type="button" class="carried" data-carried="${escape(d.id)}" data-entity="${escape(d.entity)}"
    aria-label="${escape(`${d.label === d.name ? d.name : `${d.label}, ${d.name}`}, in ${d.area}`)}" title="${escape(`${d.name}: ${d.area}`)}"${cut < WIDEST ? ` style="max-width:${cut}px"` : ""}>
    <ha-icon icon="${ICON}"></ha-icon>${short ? "" : `<span dir="auto">${escape(d.label)}</span>`}</button>`;

const more = (devices, hidden, key, open, area) =>
  `<button type="button" class="carried more" data-carried-more="${escape(key)}" aria-expanded="${open}"
    aria-label="${escape(`Show all carried devices in ${area} (${hidden === devices.length ? hidden : `${hidden} more`})`)}">
    ${hidden === devices.length ? `<ha-icon icon="${ICON}"></ha-icon>${hidden}` : `+${hidden}`}</button>`;

/**
 * One room's row: the widest cut of names at which every device fits, else the
 * widest that shows the most of them, then "+N". In a room too small for any,
 * an icon (with a count), whatever is there. `rows` are the other rooms' rows,
 * which it keeps off.
 */
function row(el, devices, key, points, at, blocked, rows, unzoom) {
  const high = HIGH * unzoom;
  const spot = (w) => carriedSpot(points, at, w * unzoom, high, [...blocked, ...rows], STEP * unzoom);
  let best = { shown: 0, where: null, cut: WIDEST, width: SMALL };
  for (const cut of CUTS) {
    for (let shown = devices.length; shown > best.shown; shown -= 1) {
      const rest = shown < devices.length ? SMALL + GAP : 0;
      const width = devices.slice(0, shown).reduce((sum, d) => sum + wide(d, cut), rest) + GAP * (shown - 1);
      const where = spot(width);
      if (where) best = { shown, where, cut, width };
    }
    if (best.shown === devices.length) break;
  }
  const { shown, cut, width } = best;
  const [x, y] = best.where ?? spot(SMALL) ?? centred(points, at, width * unzoom, high, rows, STEP * unzoom);
  rows.push({ x0: x - (width * unzoom) / 2, x1: x + (width * unzoom) / 2, y0: y - high / 2, y1: y + high / 2 });
  const alone = !shown && devices.length === 1;
  const rest = !alone && shown < devices.length;
  const open = rest && el._carriedOpen === key;
  const parts = devices.slice(0, shown).map((d) => marker(d, false, cut));
  if (alone) parts.push(marker(devices[0], true));
  if (rest) parts.push(more(devices, devices.length - shown, key, open, devices[0].area));
  return { x, y, html: parts.join(""), listed: open };
}

/** A box's place, kept inside the plan: `size` is its size on screen (px). */
const inPlan = ([x, y], [w, h], [width, height], unzoom) =>
  [x, y].map((v, i) => {
    const half = ([w, h][i] * unzoom) / 2;
    return Math.max(half, Math.min([width, height][i] - half, v)).toFixed(1);
  });

/** Everyone in a room, under its "+N" and inside the plan. */
function fullList(devices, [x, y], size, unzoom) {
  // Rows of 44 and 4 between; a list taller than the plan scrolls.
  const tall = Math.min(devices.length * 48 + 6, size[1] / unzoom);
  const [left, top] = inPlan([x, y + (HIGH / 2 + 2 + tall / 2) * unzoom], [WIDEST + 20, tall], size, unzoom);
  return `<div class="carried-list" role="group" aria-label="${escape(`Carried devices in ${devices[0].area}`)}"
    style="left:${left}px;top:${top}px;max-height:${Math.floor(tall)}px">${devices.map((d) => marker(d)).join("")}</div>`;
}

function layoutFloor(el, view, plan, layer, devices) {
  const unzoom = 1 / (Number(plan.dataset.scale) || 1);
  const groups = [...plan.querySelectorAll(".room")];
  const names = groups.filter((g) => g._box).map((g) => g._box);
  const icons = (plan._icons ?? []).map(({ x, y, r }) => ({ x0: x - r, x1: x + r, y0: y - r, y1: y + r }));
  // Not again for what's laid out already: this runs on every state change.
  const laid = JSON.stringify([unzoom, el._carriedOpen, devices, names, icons]);
  if (layer._laid === laid) return;
  layer._laid = laid;
  const blocked = [...names.map((b) => ({ x0: b.x - b.w / 2, x1: b.x + b.w / 2, y0: b.y - b.h / 2, y1: b.y + b.h / 2 })), ...icons, ...doorways(view)];
  const size = [Number(plan.dataset.width), Number(plan.dataset.height)];
  // One room per area: indoors before out, then the largest.
  const rooms = new Map();
  for (const room of [...view.floor.rooms].sort((a, b) => a.outdoor - b.outdoor || b.size - a.size)) {
    if (room.area_id && !rooms.has(room.area_id)) rooms.set(room.area_id, room);
  }
  const rows = [];
  let listing = null;
  const html = [...rooms].map(([areaId, room]) => {
    const here = devices.filter((d) => d.areaId === areaId);
    if (!here.length) return "";
    const name = groups.find((g) => g.dataset.room === room.id)?._box;
    const at = name ? [name.x, name.y + name.h / 2 + (HIGH / 2 + 2) * unzoom] : view.px(room.label);
    const key = `${view.floor.id}:${areaId}`;
    const { x, y, html: markers, listed } = row(el, here, key, room.points.map(view.px), at, blocked, rows, unzoom);
    if (listed) listing = key;
    const all = listed ? fullList(here, [x, y], size, unzoom) : "";
    return `<div class="carried-row" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px">${markers}</div>${all}`;
  });
  // Everyone fits now, or has left: the list is closed, not waiting to return.
  if (el._carriedOpen?.startsWith(`${view.floor.id}:`) && el._carriedOpen !== listing) el._carriedOpen = null;
  redraw(el, layer, html.join(""));
}

/** New markers in place of the old, keeping focus and the list's scroll. */
function redraw(el, layer, html) {
  const active = el.shadowRoot.activeElement;
  const focused = active && layer.contains?.(active) ? focusSelector(active) : null;
  const scroll = layer.querySelector(".carried-list")?.scrollTop ?? el._carriedScroll;
  layer.innerHTML = html;
  const list = layer.querySelector(".carried-list");
  if (list && scroll) {
    list.scrollTop = scroll;
    el._carriedScroll = 0;
  }
  if (!focused) return;
  // Gone from the list, the same device in the row.
  const target = layer.querySelector(focused) ?? layer.querySelector(focused.replace(".carried-list", ".carried-row"));
  target?.focus({ preventScroll: true });
}

/** A marker or "+N" by what it is and where: the same control once redrawn. */
function focusSelector(node) {
  const { carried, carriedMore } = node?.dataset ?? {};
  if (carriedMore !== undefined) return `[data-carried-more="${CSS.escape(carriedMore)}"]`;
  if (carried === undefined) return null;
  return `${node.closest?.(".carried-list") ? ".carried-list" : ".carried-row"} [data-carried="${CSS.escape(carried)}"]`;
}

/** The focused marker's selector, for when the plan itself is redrawn. */
export const focusedCarried = (el) => focusSelector(el.shadowRoot.activeElement);

/** Every floor's markers and the line under them, as things are now. */
export function layoutCarried(el) {
  // Nobody ticked any more: no circles to listen for.
  if (el._plan && !el._plan.carried) unwatchPositions(el);
  if (!el._plan?.carried || !el._hass?.states) return;
  const devices = carriedNow(el._hass, el._plan.carried);
  const drawn = new Set();
  for (const view of el._views ?? []) {
    for (const room of view.floor.rooms) if (room.area_id) drawn.add(room.area_id);
    const plan = el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(view.floor.id)}"]`);
    const layer = plan?.querySelector?.(".carried-markers");
    if (layer) layoutFloor(el, view, plan, layer, devices);
  }
  // Round the markers as they now lie, and again when the server says more.
  drawPositions(el, devices, layoutCarried);
  const note = el.shadowRoot.querySelector(".carried-away");
  const says = carriedAway(devices, drawn);
  if (note && note.textContent !== says) note.textContent = says;
}

/** Not while rooms are edited or devices placed: they'd be in the way. */
const shows = (el) => Boolean(el._plan?.carried && !el._outlines && !el.devices);

/** The line's place, beside the plan with what else isn't on it. */
export const carriedNote = (el) => (shows(el) ? `<div class="offplan carried-away" role="status"></div>` : "");

function toggle(el, key) {
  el._carriedOpen = key;
  el._carriedScroll = 0;
  layoutCarried(el);
}

const closeList = (el) => {
  if (el._carriedOpen) toggle(el, null);
};

export const carriedLayer = {
  html(el, { floor }) {
    if (!shows(el)) return "";
    // The names move with the zoom and the readings: the markers follow them.
    el._labelsLaid = layoutCarried;
    el._floorShown = closeList;
    // The plan is being redrawn: where the list was scrolled to goes with it.
    el._carriedScroll = el.shadowRoot?.querySelector(".carried-list")?.scrollTop ?? el._carriedScroll;
    return `<div class="carried-markers" data-floor="${escape(floor.id)}"></div>`;
  },
  states: layoutCarried,
  click(el, event) {
    const button = event.target.closest?.("button.carried");
    if (!button) {
      if (!event.target.closest?.(".carried-list")) closeList(el);
      return false;
    }
    const key = button.dataset.carriedMore;
    if (key) toggle(el, el._carriedOpen === key ? null : key);
    else moreInfo(el, button.dataset.entity);
    return true;
  },
  key(el, event) {
    if (event.key !== "Escape" || !el._carriedOpen) return false;
    event.preventDefault();
    const more = focusSelector({ dataset: { carriedMore: el._carriedOpen } });
    toggle(el, null);
    el.shadowRoot.querySelector(more)?.focus({ preventScroll: true });
    return true;
  },
};
