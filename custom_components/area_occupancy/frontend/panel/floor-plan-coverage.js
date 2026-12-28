// What motion sensors, presence sensors and cameras on the drawn plan can see
// (#938): their cones (plan-sight.js has the geometry), edged boldly while the
// sensor is active, and the handles that turn and size the picked one's. The cones are
// only a picture: nothing here touches occupancy.

import { isActive } from "./live-devices.js";
import { escape } from "./html.js";
import { PX_PER_M, ask, drafts, findPlacement, placementsOn } from "./floor-plan-shared.js";
import { LIMITS, describe, mainEntity } from "./placement-edit.js";
import { pathOf, mm } from "./plan-geometry.js";
import { coverages } from "./plan-sight.js";
import { metres, dragging } from "./floor-plan-editing.js";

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
  const list = el.coverage && !el._outlines ? (el._plan?.placements || []).filter(sighted) : [];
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

// Screen pixels: the icon's and a handle's radius, what is kept between two,
// and how near the frame's edge a handle's middle may come.
const ICON = 16;
const GRAB = 14;
const APART = 4;
const EDGE = 16;

/**
 * Where a floor's picked device has its handles, in plan pixels: {field, x, y}.
 * Each is a fixed way out on screen at least, on the frame, and clear of the
 * others and of the icon, so every one can be grabbed. `unzoom` is plan pixels
 * to a screen pixel.
 */
export function handlePlaces(p, origin, unzoom = 1) {
  const centre = [(p.x - origin.x) * PX_PER_M, (p.z - origin.z) * PX_PER_M];
  const inside = (v, size) => Math.min(size - EDGE * unzoom, Math.max(EDGE * unzoom, v));
  const at = (from, angle, far) => [
    inside(from[0] + Math.cos(angle) * far, origin.width),
    inside(from[1] + Math.sin(angle) * far, origin.height),
  ];
  const taken = [{ spot: centre, radius: ICON }];
  const free = (spot) => taken.every((t) => Math.hypot(spot[0] - t.spot[0], spot[1] - t.spot[1]) >= (t.radius + GRAB + APART) * unzoom);
  // The heading's first: it keeps its place, and the others make way.
  return handleSpots(p, origin).map(({ field, angle, far }) => {
    const wanted = at(centre, ((angle + 90) * Math.PI) / 180, Math.max(far, HANDLES[field].away * unzoom));
    let spot = wanted;
    // Rings round where it would be, nearest first, until one is free.
    for (let ring = 1; !free(spot) && ring <= 24; ring += 1) {
      for (let k = 0; k < 24 && !free(spot); k += 1) spot = at(wanted, (k * Math.PI) / 12, ring * 5 * unzoom);
    }
    taken.push({ spot, radius: GRAB });
    return { field, x: spot[0], y: spot[1] };
  });
}

const planOf = (el, floorId) => el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floorId)}"]`);
const unzoomOf = (el, floorId) => 1 / (Number(planOf(el, floorId)?.dataset?.scale) || 1);
const styleOf = ({ x, y }) => `left:${x.toFixed(1)}px;top:${y.toFixed(1)}px`;

/** The picked device, while it has handles on this floor. */
function handled(el, floorId) {
  const p = el.devices && el.coverage && !el.holding && el.picked ? findPlacement(el, el.picked) : null;
  return p && p.floor_id === floorId && el._frames?.[floorId] ? p : null;
}

/** Lay the handles out again, in place: after a drag's step, or a new zoom. */
export function layoutHandles(el) {
  for (const box of el.shadowRoot.querySelectorAll(".cone-handles")) {
    const floorId = box.dataset.floor;
    const p = handled(el, floorId);
    if (!p) continue;
    for (const place of handlePlaces(p, el._frames[floorId], unzoomOf(el, floorId))) {
      box.querySelector(`[data-handle="${place.field}"]`)?.setAttribute("style", styleOf(place));
    }
  }
}

const valueText = (p, field) =>
  typeof p[field] !== "number" ? "not said" : `${p[field]} ${HANDLES[field].unit}${p[`${field}_default`] ? ", assumed" : ""}`;

/** The handles on a floor: the picked device's, while placing with cones shown. */
export function handlesHtml(el, floorId) {
  const p = handled(el, floorId);
  if (!p) return "";
  return handlePlaces(p, el._frames[floorId], unzoomOf(el, floorId))
    .map((spot) => {
      const { field } = spot;
      const info = HANDLES[field];
      const [min, max] = LIMITS[field];
      const label = `${info.label} of ${describe(p).name}`;
      const now = typeof p[field] === "number" ? ` aria-valuenow="${Number(p[field])}"` : "";
      return `<div class="cone-handle${field === "rotation" && !said(p) ? " unsaid" : ""}" role="slider" tabindex="0" data-for="${escape(p.id)}" data-handle="${field}"
          aria-label="${escape(label)}" title="${escape(label)}" aria-valuemin="${min}" aria-valuemax="${max}"${now} aria-valuetext="${escape(valueText(p, field))}"
          style="${styleOf(spot)}"><ha-icon icon="${info.icon}"></ha-icon></div>`;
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
  const plan = planOf(el, p.floor_id);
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
  layoutHandles(el);
  for (const { field } of handleSpots(p, origin)) {
    const node = plan?.querySelector(handleSelector(id, field));
    if (!node) continue;
    node.setAttribute("aria-valuetext", valueText(p, field));
    if (typeof p[field] === "number") node.setAttribute("aria-valuenow", String(p[field]));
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
 * What a handle dragged from `from` to `to` (metres) says, or undefined. Each
 * changes by how far the pointer has moved, so that a handle held off its true
 * place doesn't jump; with no heading yet, the heading is where the pointer is.
 */
export function draggedValue(p, field, from, to) {
  if (field === "rotation") {
    if (away(p, to) < 0.05) return undefined;
    return limited(field, said(p) ? p.rotation + between(towards(p, to), towards(p, from)) : towards(p, to));
  }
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
  let value;
  // Let go of the drag: what shows is what's stored and on its way, as it is
  // now, which may not be what it was when the drag began.
  const restore = () => {
    el._drag = null;
    const now = findPlacement(el, id);
    // What was never said, or only assumed, goes back to an empty box.
    if (now) ask(el, { do: "preview", id, field, value: now[`${field}_default`] ? null : (now[field] ?? null) });
  };
  dragging(el, event, {
    move: (e) => {
      // Removed by somebody else meanwhile: the drag just ends.
      if (!findPlacement(el, id)) {
        el._cancelDrag();
        return;
      }
      const at = metres(el, e, p.floor_id);
      const next = at ? draggedValue(p, field, from, at) : undefined;
      if (next === undefined) return;
      value = next;
      el._drag = { id, changes: changes(field, value) };
      preview(el, id);
      ask(el, { do: "preview", id, field, value });
    },
    drop: () => {
      if (value === undefined) return;
      el._drag = null;
      const now = findPlacement(el, id);
      if (now && value !== now[field]) commit(el, id, field, value);
      else {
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
  // A heading goes round, so it has no lowest or highest.
  const end = field === "rotation" ? undefined : { Home: 0, End: 1 }[event.key];
  if (!p || (end === undefined && !Object.hasOwn(ARROWS, event.key))) return true;
  event.preventDefault();
  const step = event.shiftKey ? HANDLES[field].fine : HANDLES[field].step;
  const value =
    end !== undefined ? LIMITS[field][end] : typeof p[field] === "number" ? limited(field, p[field] + ARROWS[event.key] * step) : POINTS[event.key];
  if (value !== p[field]) commit(el, id, field, value);
  return true;
}
