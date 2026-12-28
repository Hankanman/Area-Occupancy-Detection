// Roughly where in its room a phone or tag is (#1077): a soft circle as big as
// the uncertainty, clipped to the room. It surrounds the device's marker or is
// joined to it by a dashed line. Where a room has two, each carries its name if
// there is clear floor for it, else a line from its marker says whose it is.
// Never a dot: the answer is often well out. The server works it out and pushes it (panel/position.py). It is drawn only for a marker that is
// on show, in the room that marker is in, and takes no taps.

import { walled, within } from "./floor-plan-labels.js";
import { escape } from "./html.js";
import { PX_PER_M } from "./floor-plan-shared.js";
import { pathOf } from "./plan-geometry.js";

const POSITIONS = "area_occupancy/floor_plan/positions";
const CAVEAT = "Shaded circle: a rough guess, often well out";

/** Under the icons and names; filled as the server says. */
export const positionsLayer = {
  svg(el, { floor }) {
    return el._plan?.positions && !el._outlines && !el.devices ? `<g class="positions" data-floor="${escape(floor.id)}" aria-hidden="true" pointer-events="none"></g>` : "";
  },
};

export const positionsLegend = (el) =>
  el._plan?.positions && el._plan.carried && !el._outlines && !el.devices ? `<span><i class="k-rough"></i>Rough guess at where a phone or tag is, often well out</span>` : "";

/** Stop listening, and forget what was said. */
export function unwatchPositions(el) {
  const watching = el._watching;
  el._watching = null;
  el._positions = [];
  watching?.then((stop) => stop?.()).catch(() => {});
}

function watchPositions(el, redraw) {
  const connection = el._hass?.connection;
  if (!el._plan?.positions || el._outlines || el.devices || el.isConnected === false || !connection?.subscribeMessage) {
    if (el._watching) unwatchPositions(el);
    return;
  }
  if (el._watching) return;
  const watching = connection.subscribeMessage(
    (message) => {
      if (el._watching !== watching) return;
      el._positions = message.positions ?? [];
      redraw(el);
    },
    { type: POSITIONS }
  );
  el._watching = watching;
  // Refused (an older backend still running): the plan is as it was.
  watching.catch(() => {});
}

/** The point of a marker in plan pixels: its row is centred on its place. */
function middle(marker, unzoom) {
  const row = marker.parentElement;
  const off = (marker.offsetLeft ?? 0) + (marker.offsetWidth ?? 0) / 2 - (row.offsetWidth ?? 0) / 2;
  return [parseFloat(row.style.left) + off * unzoom, parseFloat(row.style.top)];
}

const box = (x, y, w, h) => ({ x0: x - w / 2, x1: x + w / 2, y0: y - h / 2, y1: y + h / 2 });
const overlap = (a, b) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

/** What a circle's name must keep off: room names, device icons and markers. */
function taken(plan, unzoom) {
  const names = [...plan.querySelectorAll(".room")].flatMap((g) => (g._box ? [box(g._box.x, g._box.y, g._box.w, g._box.h)] : []));
  const icons = (plan._icons ?? []).map(({ x, y, r }) => box(x, y, 2 * r, 2 * r));
  const rows = [...plan.querySelectorAll(".carried-row")].map((row) =>
    box(parseFloat(row.style.left), parseFloat(row.style.top), (row.offsetWidth ?? 0) * unzoom, (row.offsetHeight ?? 24) * unzoom)
  );
  return [...names, ...icons, ...rows];
}

/**
 * Clear floor for a name, near the top or bottom of its circle and wholly in
 * the room; null when there is none. What it takes is added to `blocked`.
 */
export function nameSpot(name, [cx, cy], r, points, blocked, unzoom) {
  // At 11 px: about 6.5 a letter, an em for CJK and emoji.
  const w = [...name].reduce((sum, c) => sum + (c.codePointAt(0) < 0x2000 ? 6.5 : 11), 6) * unzoom;
  const h = 14 * unzoom;
  const ys = points.map((p) => p[1]);
  const heights = [Math.max(cy - r, Math.min(...ys)) + h, Math.min(cy + r, Math.max(...ys)) - h];
  for (const y of heights) {
    for (const x of [cx, cx - r / 2, cx + r / 2]) {
      const spot = box(x, y, w, h);
      if (!within([x, y], w + 4 * unzoom, h, points) || walled(points, [spot.x0, spot.y0, spot.x1, spot.y1]) || blocked.some((b) => overlap(spot, b))) continue;
      blocked.push(spot);
      return [x, y];
    }
  }
  return null;
}

/** One circle, clipped to its room, tied to its marker. */
function circle({ position, room, at, name }, view, key, unzoom, blocked) {
  const [cx, cy] = view.px([position.x, position.z]);
  const r = position.radius * PX_PER_M;
  const n = (v) => v.toFixed(1);
  const spot = name ? nameSpot(name, [cx, cy], r, room.points.map(view.px), blocked, unzoom) : null;
  // A circle round its own marker needs no line, unless another is in the room
  // and its name didn't fit. The line takes the shortest way to the edge: never
  // to the middle, which would point at a spot.
  const [dx, dy] = [at[0] - cx, at[1] - cy];
  const far = Math.hypot(dx, dy);
  const [ux, uy] = far > 0.5 ? [dx / far, dy / far] : [0, 1];
  const tie =
    far > r || (name && !spot)
      ? `<line class="rough-tie" x1="${n(at[0])}" y1="${n(at[1])}" x2="${n(cx + ux * r)}" y2="${n(cy + uy * r)}" style="stroke-width:${n(1.5 * unzoom)}px;stroke-dasharray:${n(4 * unzoom)} ${n(3 * unzoom)}"></line>`
      : "";
  const label = spot ? `<text class="rough-name" x="${n(spot[0])}" y="${n(spot[1] + 4 * unzoom)}" style="font-size:${n(11 * unzoom)}px">${escape(name)}</text>` : "";
  return `<clipPath id="rough-${key}"><path d="${pathOf(room.points, view.origin, PX_PER_M)}"></path></clipPath>
    <g data-device="${escape(position.device_id)}">
      <g clip-path="url(#rough-${key})"><circle class="rough" cx="${n(cx)}" cy="${n(cy)}" r="${n(r)}" style="stroke-width:${n(1.5 * unzoom)}px;stroke-dasharray:${n(5 * unzoom)} ${n(4 * unzoom)}"></circle></g>
      ${tie}${label}
    </g>`;
}

/** Mark a marker as the one with a circle, or give it back its own words. */
function tie(marker, on) {
  if (Boolean(marker._plain) === on) return;
  const set = (words) => {
    marker.setAttribute("title", words.title);
    marker.setAttribute("aria-label", words.label);
  };
  if (on) {
    marker._plain = { title: marker.getAttribute("title") ?? "", label: marker.getAttribute("aria-label") ?? "" };
    set({ title: `${marker._plain.title}. ${CAVEAT}`, label: `${marker._plain.label}. ${CAVEAT}` });
  } else {
    set(marker._plain);
    marker._plain = null;
  }
  marker.classList.toggle("rough", on);
}

/**
 * Every floor's circles, after its markers are laid out. `devices` is where
 * each marker says its device is now: the server's room must match it.
 */
export function drawPositions(el, devices, redraw) {
  watchPositions(el, redraw);
  // No circles for this plan: nothing of theirs to look for or clear.
  if (!el._plan?.positions) return;
  for (const [index, view] of (el._views ?? []).entries()) {
    const plan = el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(view.floor.id)}"]`);
    const layer = plan?.querySelector?.("g.positions");
    if (!layer) continue;
    const unzoom = 1 / (Number(plan.dataset.scale) || 1);
    const shown = (el._positions ?? []).flatMap((position) => {
      const marker = position.floor_id === view.floor.id ? plan.querySelector(`.carried-row [data-carried="${CSS.escape(position.device_id)}"]`) : null;
      const room = view.floor.rooms.find((r) => r.id === position.room_id && r.area_id === position.area_id);
      if (!marker || !room || devices.find((d) => d.id === position.device_id)?.areaId !== position.area_id) return [];
      return [{ position, room, marker, at: middle(marker, unzoom) }];
    });
    const tied = new Set(shown.map((s) => s.marker));
    for (const marker of plan.querySelectorAll(".carried[data-carried]")) tie(marker, tied.has(marker));
    // Two circles in a room would otherwise be anyone's.
    const several = (s) => shown.some((other) => other !== s && other.room === s.room);
    const name = (s) => (several(s) ? devices.find((d) => d.id === s.position.device_id).label : null);
    const blocked = shown.some(several) ? taken(plan, unzoom) : [];
    const html = shown.map((s, i) => circle({ ...s, name: name(s) }, view, `${index}-${i}`, unzoom, blocked)).join("");
    if (layer._drawn !== html) layer.innerHTML = layer._drawn = html;
  }
}
