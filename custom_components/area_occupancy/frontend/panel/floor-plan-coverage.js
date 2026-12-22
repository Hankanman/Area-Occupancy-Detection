// What motion sensors, presence sensors and cameras on the drawn plan can see
// (#938): their cones (plan-sight.js has the geometry), edged boldly while the
// sensor is active, and the handles that turn and size the picked one's. The cones are
// only a picture: nothing here touches occupancy.

import { metres, dragging } from "./floor-plan-outline.js";
import { isActive } from "./live-devices.js";
import { PX_PER_M, ask, drafts, escape, findPlacement, placementsOn } from "./floor-plan-shared.js";
import { LIMITS, describe, mainEntity, mm } from "./placement-edit.js";
import { pathOf } from "./plan-geometry.js";
import { coverages } from "./plan-sight.js";

const SIGHTED = new Set(["motion", "presence", "camera"]);

/** A device that could have a cone: one that's gone or disabled sees nothing. */
export const sighted = (p) => SIGHTED.has(p.kind) && !p.orphaned && !p.disabled;

/** All round: it needs no heading. */
const full = (p) => p.fov >= 360;
const said = (p) => typeof p.rotation === "number";
const assumed = (p) => Boolean(p.fov_default || p.reach_default);

/** Whether coverage shows: on while placing, off otherwise, until the button says. */
export const coverageMode = (state) => (state.devices ? "placing" : "view");
export const coverageOn = (state) => state.coverage?.[coverageMode(state)] ?? Boolean(state.devices);

/** The button's press: what it was, the other way, for this mode. */
export function toggleCoverage(state) {
  const on = !coverageOn(state);
  state.coverage = { ...state.coverage, [coverageMode(state)]: on };
  return on;
}

// --- Geometry, kept ---

// floor id -> the walls its cones were worked out against, and each device's
// cone. Kept here, not on the element: the page replaces that.
const kept = new Map();

const keyOf = (p) => JSON.stringify([p.x, p.z, p.rotation ?? null, p.fov ?? null, p.reach ?? null, p.kind]);

/**
 * The cones of a floor's devices: [{placement, points}], only for those that
 * have one. Each is worked out again only when what it depends on changes: the
 * floor's walls and openings, or the device's own place and numbers.
 */
export function conesOf(floor, wall, placements) {
  let entry = kept.get(floor.id);
  if (entry?.floor !== floor || entry.wall !== wall) {
    // A plan fetched again is a new object, usually with the same walls.
    const walls = JSON.stringify([wall, (floor.rooms || []).map((r) => [r.points, r.outdoor === true]), floor.openings, floor.walls]);
    entry = { floor, wall, walls, cones: entry?.walls === walls ? entry.cones : new Map() };
    kept.set(floor.id, entry);
  }
  const want = placements.filter(sighted);
  const misses = want.filter((p) => entry.cones.get(p.id)?.key !== keyOf(p));
  if (misses.length) {
    coverages(floor, misses, wall).forEach((points, i) => entry.cones.set(misses[i].id, { key: keyOf(misses[i]), points }));
  }
  return want.flatMap((placement) => {
    const { points } = entry.cones.get(placement.id);
    return points ? [{ placement, points }] : [];
  });
}

/** The floor as stored: drawnFloors()'s copy drops `walls` and `outdoor`. */
const storedFloor = (el, id) => (el._plan?.building?.floors || []).find((f) => f.id === id);

const conePath = ({ placement, points }, origin) =>
  `<path class="cone${assumed(placement) ? " assumed" : ""}" data-for="${escape(placement.id)}" d="${pathOf(points, origin, PX_PER_M)}"></path>`;

/**
 * A mask that leaves each room's name and figures bare, so no cone is drawn
 * behind them. Sized by the letters, roughly: what the room layer writes.
 */
function labelMask(id, { floor, px, origin }) {
  const hole = (x, y, width, height) =>
    `<rect fill="#000" x="${(x - width / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${width.toFixed(1)}" height="${height}" rx="4"></rect>`;
  const holes = floor.rooms.map((room) => {
    const [x, y] = px(room.label);
    // The figures' line, as the room layer has it: only a tracked room that isn't small.
    const detail = Boolean(room.area) && room.size >= 2.5;
    return hole(x, detail ? y - 16 : y - 9, String(room.name).length * 8 + 8, 18) + (detail ? hole(x, y + 4, 112, 16) : "");
  });
  return `<mask id="${id}" maskUnits="userSpaceOnUse" x="0" y="0" width="${origin.width}" height="${origin.height}">
      <rect fill="#fff" width="${origin.width}" height="${origin.height}"></rect>${holes.join("")}</mask>`;
}

/** A floor's cones, under the icons and clear of the names. Nothing of them takes a press. */
export function conesSvg(el, view) {
  const { floor, origin, wall, editing } = view;
  const stored = storedFloor(el, floor.id);
  if (!el.coverage || editing || !stored) return "";
  const cones = conesOf(stored, wall, placementsOn(el, floor.id));
  // An <svg> of its own, which clips a long range to the floor's frame.
  const mask = `cone-mask-${String(floor.id).replace(/[^\w-]/g, "_")}`;
  return `<svg class="coverage" width="${origin.width}" height="${origin.height}" aria-hidden="true">${labelMask(mask, view)}<g class="cones" mask="url(#${mask})">${cones.map((c) => conePath(c, origin)).join("")}</g></svg>`;
}

// --- Live state ---

/** "active", "idle", or "unknown" for a sensor that says neither. */
export function activity(hass, placement) {
  // A camera's motion sensor says more than whether it's recording.
  const motion = placement.kind === "camera" && !placement.entity_id ? mainEntity(hass, { ...placement, kind: "motion" }) : null;
  const id = motion ?? mainEntity(hass, placement);
  const state = id ? hass.states[id] : undefined;
  if (!state || state.state === "unavailable" || state.state === "unknown") return "unknown";
  // Active as the device's icon has it.
  return isActive({ ...state, entity_id: id }) ? "active" : "idle";
}

/** Mark the cones of active sensors: classes only, nothing is worked out. */
export function coneStates(el) {
  if (!el._hass || !el.coverage) return;
  const nodes = el.shadowRoot.querySelectorAll(".cone[data-for]");
  if (!nodes.length) return;
  const placed = new Map((el._plan?.placements || []).map((p) => [p.id, p]));
  for (const node of nodes) {
    const placement = placed.get(node.dataset.for);
    if (!placement) continue;
    const now = activity(el._hass, placement);
    node.classList.toggle("active", now === "active");
    node.classList.toggle("unknown", now === "unknown");
  }
}

/** What the legend says of the cones, when there are devices to have them. */
export function coverageLegend(el) {
  const list = el.coverage ? (el._plan?.placements || []).filter(sighted) : [];
  if (!list.length) return "";
  const unsaid = list.some((p) => !said(p) && !full(p));
  return `<span><i class="k-cone"></i>What a sensor can see</span>
        <span><i class="k-cone active"></i>Sensor active</span>
        <span><i class="k-cone assumed"></i>Field of view or range assumed</span>
        ${unsaid ? `<span>No cone: heading not said</span>` : ""}`;
}

// --- The picked device's handles ---

const HANDLES = {
  rotation: { label: "Heading", icon: "mdi:rotate-right", unit: "degrees", step: 5, fine: 1, away: 46 },
  fov: { label: "Field of view", icon: "mdi:angle-acute", unit: "degrees", step: 5, fine: 1, away: 74 },
  reach: { label: "Range", icon: "mdi:arrow-expand-horizontal", unit: "metres", step: 0.25, fine: 0.05, away: 106 },
};

export const handleSelector = (id, field) => `.cone-handle[data-for="${CSS.escape(id)}"][data-handle="${field}"]`;

/** A value within the bar's limits, at the handle's precision. */
export function limited(field, value) {
  if (field === "rotation") return ((Math.round(value) % 360) + 360) % 360;
  const [min, max] = LIMITS[field];
  const rounded = field === "fov" ? Math.round(value) : Math.round(value * 20) / 20;
  return mm(Math.min(max, Math.max(min, rounded)));
}

/**
 * Which handles a device has, and where: {field, angle (the plan's: 0 down,
 * clockwise), far (plan pixels)}. With no heading there's only the one that
 * says it, put where there's room, not where the sensor is thought to face.
 */
export function handleSpots(p, origin) {
  if (!sighted(p)) return [];
  const sized = typeof p.fov === "number" && typeof p.reach === "number";
  const reach = sized ? p.reach * PX_PER_M : 0;
  if (!said(p)) {
    if (sized && full(p)) return [{ field: "reach", angle: 270, far: reach }];
    return [{ field: "rotation", angle: (p.z - origin.z) * PX_PER_M < origin.height / 2 ? 0 : 180, far: 0 }];
  }
  const turn = { field: "rotation", angle: p.rotation, far: 0 };
  if (!sized) return [turn];
  return [turn, { field: "fov", angle: p.rotation + Math.min(p.fov, 360) / 2, far: reach * 0.6 }, { field: "reach", angle: p.rotation, far: reach }];
}

/** Where a handle goes: at least a fixed way out on screen, and on the plan. */
function place(p, { field, angle, far }, origin) {
  const radians = ((angle + 90) * Math.PI) / 180;
  const out = `max(${far.toFixed(1)}px, ${HANDLES[field].away}px * var(--unzoom, 1))`;
  const along = (from, part, size) =>
    `clamp(16px * var(--unzoom, 1), ${from.toFixed(1)}px + ${part.toFixed(4)} * ${out}, ${size.toFixed(1)}px - 16px * var(--unzoom, 1))`;
  const left = along((p.x - origin.x) * PX_PER_M, Math.cos(radians), origin.width);
  return `left:${left};top:${along((p.z - origin.z) * PX_PER_M, Math.sin(radians), origin.height)}`;
}

const valueText = (p, field) =>
  typeof p[field] !== "number" ? "not said" : `${p[field]} ${HANDLES[field].unit}${p[`${field}_default`] ? ", assumed" : ""}`;

/** The handles on a floor: the picked device's, while placing with cones shown. */
export function handlesHtml(el, floorId) {
  const origin = el._frames?.[floorId];
  const p = el.devices && el.coverage && !el.holding && el.picked ? findPlacement(el, el.picked) : null;
  if (!origin || !p || p.floor_id !== floorId) return "";
  return handleSpots(p, origin)
    .map((spot) => {
      const { field } = spot;
      const info = HANDLES[field];
      const [min, max] = LIMITS[field];
      const label = `${info.label} of ${describe(p).name}`;
      const now = typeof p[field] === "number" ? ` aria-valuenow="${Number(p[field])}"` : "";
      return `<div class="cone-handle${field === "rotation" && !said(p) ? " unsaid" : ""}" role="slider" tabindex="0" data-for="${escape(p.id)}" data-handle="${field}"
          aria-label="${escape(label)}" title="${escape(label)}" aria-valuemin="${min}" aria-valuemax="${max}"${now} aria-valuetext="${escape(valueText(p, field))}"
          style="${place(p, spot, origin)}"><ha-icon icon="${info.icon}"></ha-icon></div>`;
    })
    .join("");
}

/** The handles again after a pick, without redrawing the plan under a press. */
export function drawHandles(el) {
  for (const node of el.shadowRoot.querySelectorAll(".cone-handles")) node.innerHTML = handlesHtml(el, node.dataset.floor);
}

/** A dragged device's cone and handles as they are now; the others are left. */
function preview(el, id) {
  const p = findPlacement(el, id);
  const origin = el._frames[p.floor_id];
  const floor = storedFloor(el, p.floor_id);
  const plan = el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(p.floor_id)}"]`);
  const layer = plan?.querySelector("svg.coverage g.cones");
  if (layer && floor) {
    const [cone] = conesOf(floor, el._wall, [p]);
    const node = layer.querySelector(`.cone[data-for="${CSS.escape(id)}"]`);
    if (node && cone) node.setAttribute("d", pathOf(cone.points, origin, PX_PER_M));
    else if (cone) {
      layer.insertAdjacentHTML("beforeend", conePath(cone, origin));
      coneStates(el);
    }
    // Sized by hand now: no longer drawn as assumed.
    node?.classList.toggle("assumed", assumed(p));
  }
  for (const spot of handleSpots(p, origin)) {
    const node = plan?.querySelector(handleSelector(id, spot.field));
    if (!node) continue;
    node.setAttribute("style", place(p, spot, origin));
    node.setAttribute("aria-valuetext", valueText(p, spot.field));
    if (typeof p[spot.field] === "number") node.setAttribute("aria-valuenow", String(p[spot.field]));
  }
}

const changes = (field, value) => ({ [field]: value, ...(field === "rotation" ? {} : { [`${field}_default`]: false }) });

/** Draw the new value and ask the page to keep it, that field alone. */
function commit(el, id, field, value) {
  drafts(el).set(id, { ...drafts(el).get(id), ...changes(field, value) });
  el._focusAfter = handleSelector(id, field);
  el._renderDrawn();
  ask(el, { do: "save", placement: { id, [field]: value } });
}

const towards = (p, at) => (Math.atan2(at[1] - p.z, at[0] - p.x) * 180) / Math.PI - 90;
const between = (a, b) => ((((a - b) % 360) + 540) % 360) - 180;
const away = (p, at) => Math.hypot(at[0] - p.x, at[1] - p.z);

/**
 * What a handle dragged from `from` to `to` (metres) says, or undefined. The
 * heading follows the pointer; the others change by how far it has moved, so
 * that a handle held off its true place doesn't jump.
 */
export function draggedValue(p, field, from, to) {
  if (field === "rotation") return away(p, to) < 0.05 ? undefined : limited(field, towards(p, to));
  if (field === "reach") return limited(field, p.reach + away(p, to) - away(p, from));
  const half = (at) => Math.abs(between(towards(p, at), p.rotation ?? 0));
  return limited(field, p.fov + 2 * (half(to) - half(from)));
}

export function conePointerDown(el, event) {
  const node = event.target.closest?.(".cone-handle");
  if (!node) return false;
  if (event.button !== 0) return true;
  event.preventDefault();
  const { for: id, handle: field } = node.dataset;
  const p = findPlacement(el, id);
  const from = p && metres(el, event, p.floor_id);
  if (!from) return true;
  node.focus({ preventScroll: true });
  const before = drafts(el).get(id);
  let value;
  const restore = () => {
    if (before) drafts(el).set(id, before);
    else drafts(el).delete(id);
    // What was never said, or only assumed, goes back to an empty box.
    ask(el, { do: "preview", id, field, value: p[`${field}_default`] ? null : (p[field] ?? null) });
  };
  dragging(el, event, {
    move: (e) => {
      const at = metres(el, e, p.floor_id);
      const next = at ? draggedValue(p, field, from, at) : undefined;
      if (next === undefined) return;
      value = next;
      drafts(el).set(id, { ...before, ...changes(field, value) });
      preview(el, id);
      ask(el, { do: "preview", id, field, value });
    },
    drop: () => {
      if (value !== undefined && value !== p[field]) commit(el, id, field, value);
      else if (value !== undefined) {
        restore();
        el._renderDrawn();
      }
    },
    cancel: restore,
  });
  return true;
}

const ARROWS = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 };
// With no heading to step from, an arrow says the way it points on the plan.
const POINTS = { ArrowDown: 0, ArrowLeft: 90, ArrowUp: 180, ArrowRight: 270 };

export function coneKey(el, event) {
  const node = event.target.closest?.(".cone-handle");
  if (!node) return false;
  const { for: id, handle: field } = node.dataset;
  const p = findPlacement(el, id);
  if (event.key === "Escape") {
    event.preventDefault();
    el.shadowRoot.querySelector(`.device[data-device="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
    return true;
  }
  if (!p || !Object.hasOwn(ARROWS, event.key)) return true;
  event.preventDefault();
  const step = event.shiftKey ? HANDLES[field].fine : HANDLES[field].step;
  const value = typeof p[field] === "number" ? limited(field, p[field] + ARROWS[event.key] * step) : POINTS[event.key];
  if (value !== p[field]) commit(el, id, field, value);
  return true;
}
