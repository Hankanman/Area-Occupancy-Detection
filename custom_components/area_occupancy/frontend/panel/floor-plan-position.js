// Roughly where in its room a phone or tag is (#1077): a soft circle as big as
// the uncertainty, clipped to the room. It surrounds the device's marker or is
// joined to it by a dashed line, and carries the name where a room has two.
// Never a dot: the answer is often well out. The server works it out and pushes it (panel_position.py). It is drawn only for a marker that is
// on show, in the room that marker is in, and takes no taps.

import { PX_PER_M, escape } from "./floor-plan-shared.js";
import { pathOf } from "./plan-geometry.js";

const POSITIONS = "area_occupancy/floor_plan/positions";
const CAVEAT = "Shaded circle: a rough guess, often well out";

/** Under the icons and names; filled as the server says. */
export const positionsLayer = {
  svg(el, { floor }) {
    return el._plan?.positions && !el._outlines && !el.devices ? `<g class="positions" data-floor="${escape(floor.id)}" aria-hidden="true"></g>` : "";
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

/** One circle, clipped to its room, tied to its marker. */
function circle({ position, room, at, name }, view, key, unzoom) {
  const [cx, cy] = view.px([position.x, position.z]);
  const r = position.radius * PX_PER_M;
  const n = (v) => v.toFixed(1);
  // A circle round its own marker needs no line. From outside, the shortest way
  // to the edge: never to the middle, which would point at a spot.
  const [dx, dy] = [at[0] - cx, at[1] - cy];
  const far = Math.hypot(dx, dy);
  const tie =
    far > r
      ? `<line class="rough-tie" x1="${n(at[0])}" y1="${n(at[1])}" x2="${n(cx + (dx / far) * r)}" y2="${n(cy + (dy / far) * r)}" style="stroke-width:${n(1.5 * unzoom)}px;stroke-dasharray:${n(4 * unzoom)} ${n(3 * unzoom)}"></line>`
      : "";
  // Just inside the top of the circle, or of the room where that cuts it.
  const top = Math.max(cy - r, Math.min(...room.points.map((p) => view.px(p)[1]))) + 16 * unzoom;
  const label = name ? `<text class="rough-name" x="${n(cx)}" y="${n(top)}" style="font-size:${n(11 * unzoom)}px">${escape(name)}</text>` : "";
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
    const html = shown.map((s, i) => circle({ ...s, name: name(s) }, view, `${index}-${i}`, unzoom)).join("");
    if (layer._drawn !== html) layer.innerHTML = layer._drawn = html;
  }
}
