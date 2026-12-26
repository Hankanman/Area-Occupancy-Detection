// Placing doors and windows on a room's walls (#933): pure functions in
// metres. The server checks an opening before keeping it (set_opening in
// floor_plan/openings.py); these keep it sensible while it's being placed.

import { GRID, snapTo } from "./outline-edit.js";
import { drawnFloors, placeOpenings, wallThickness } from "./plan-geometry.js";

/**
 * What can be put on a wall, by the name the editor uses. A gap with no door
 * is NeonPlan's "passage": a door by type, told apart by its style.
 */
export const KINDS = {
  door: { label: "Door", type: "door", style: null, width: 0.8 },
  passage: { label: "Opening", type: "door", style: "passage", width: 1 },
  window: { label: "Window", type: "window", style: null, width: 1.2 },
  garage: { label: "Garage door", type: "garage", style: null, width: 2.4 },
};

/** Which of KINDS a stored or placed opening is. */
export const kindOf = (o) =>
  o.type === "window" || o.type === "garage" ? o.type : o.style === "passage" ? "passage" : "door";

const SLACK = 0.0005;
const mm = (v) => Math.round(v * 1000) / 1000 + 0;

/** The nearest offset that keeps the whole width on a wall this long. */
const fit = (length, width, offset) => {
  const half = Math.min(width, length) / 2;
  return mm(Math.min(length - half, Math.max(half, offset)));
};

/**
 * An opening's middle, dragged to `offset` along its wall: on the grid, or
 * the wall's own middle when close to it (not with a finer grid).
 */
export function slide(length, width, offset, grid = GRID) {
  return fit(length, width, snapTo(offset, grid < GRID ? [] : [length / 2], grid));
}

/** Which way an arrow key moves an opening along its wall: 1, -1 or 0. */
export function alongWall(key, u) {
  const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[key];
  if (!move) return 0;
  const along = move[0] * u[0] + move[1] * u[1];
  // Across the wall (or nearly): not a move along it.
  return Math.abs(along) < 0.5 ? 0 : Math.sign(along);
}

/**
 * Where a new opening of this width fits on wall `edge` of a room: the place
 * nearest the wall's middle clear of the others there, from either side.
 * `placed` is the floor's openings (placeOpenings), `reach` how thick a wall
 * can be. Null when there's no room.
 */
export function freePlace(room, edge, width, placed, reach) {
  const a = room.points[edge];
  const b = room.points[(edge + 1) % room.points.length];
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (width > length + SLACK) return null;
  // Its direction and which way is into the room, as anything on it has.
  const [self] = placeOpenings({ rooms: [room], openings: [{ room_id: room.id, edge, offset: 0, width }] }, reach);
  if (!self) return null;
  const { u, n } = self;
  const taken = [];
  for (const o of placed) {
    const [dx, dz] = [o.c[0] - a[0], o.c[1] - a[1]];
    if (o.room_id === room.id) {
      if (o.edge !== edge) continue;
    } else {
      // The same wall from its other side, as the server tells it: the rooms
      // back onto each other, within a wall's thickness.
      const depth = dx * n[0] + dz * n[1];
      if (o.n[0] * n[0] + o.n[1] * n[1] > -0.99 || depth > SLACK || depth < -reach - SLACK) continue;
    }
    const along = dx * u[0] + dz * u[1];
    taken.push([along - o.width / 2, along + o.width / 2]);
  }
  const middle = length / 2;
  const half = width / 2;
  const clear = (at) =>
    at - half >= -SLACK && at + half <= length + SLACK && taken.every(([from, to]) => at + half <= from + SLACK / 2 || at - half >= to - SLACK / 2);
  // Both ways to the millimetre: the nearer can round into its neighbour.
  const places = [middle, half, length - half, ...taken.flatMap(([from, to]) => [from - half, to + half])]
    .flatMap((at) => [Math.floor(at * 1000 + 1e-6) / 1000, Math.ceil(at * 1000 - 1e-6) / 1000])
    .filter(clear)
    .sort((p, q) => Math.abs(p - middle) - Math.abs(q - middle));
  return places.length ? fit(length, width, places[0]) : null;
}

/** Device classes that say whether a door, window or garage door is open. */
const CONTACT_CLASSES = new Set(["door", "window", "garage_door", "opening", "garage", "gate"]);

/**
 * The sensors an opening can be linked to: those in the room's own area
 * first, each list by name. The one already linked is always offered, even
 * if Home Assistant no longer has it.
 */
export function contactChoices(hass, areaId, current) {
  const near = [];
  const rest = [];
  for (const [id, state] of Object.entries(hass?.states ?? {})) {
    const domain = id.split(".")[0];
    if (id !== current && !((domain === "binary_sensor" || domain === "cover") && CONTACT_CLASSES.has(state.attributes?.device_class))) continue;
    const entity = hass.entities?.[id];
    if (entity?.hidden && id !== current) continue;
    const area = entity?.area_id ?? hass.devices?.[entity?.device_id]?.area_id;
    (areaId && area === areaId ? near : rest).push({ id, name: state.attributes?.friendly_name || id });
  }
  if (current && !hass?.states?.[current]) near.push({ id: current, name: current });
  const byName = (a, b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id);
  return { near: near.sort(byName), rest: rest.sort(byName) };
}

/**
 * Doors that led to another room before a room was reshaped and lead outside
 * after it, as a sentence for people; "" when there are none. A door that was
 * itself moved along its wall isn't one: that was meant. Both plans are the
 * floor_plan command's result.
 */
export function partedDoors(before, after) {
  const read = (plan) => {
    const floors = drawnFloors(plan.building, plan.areas);
    return {
      doors: floors.flatMap((floor) => placeOpenings(floor, wallThickness(plan.building))),
      rooms: new Map(floors.flatMap((f) => f.rooms.map((r) => [r.id, r]))),
    };
  };
  const [was, is] = [read(before), read(after)];
  const now = new Map(is.doors.map((o) => [o.id, o]));
  const reshaped = (id) => JSON.stringify(was.rooms.get(id)?.points) !== JSON.stringify(is.rooms.get(id)?.points);
  return was.doors
    .filter((o) => o.type !== "window" && o.beyond && is.rooms.has(o.beyond) && now.has(o.id) && !now.get(o.id).beyond)
    .filter((o) => reshaped(o.room_id) || reshaped(o.beyond))
    .map((o) => `The ${KINDS[kindOf(o)].label.toLowerCase()} from ${is.rooms.get(now.get(o.id).room_id).name} no longer leads to ${is.rooms.get(o.beyond).name}. It has been kept where it is.`)
    .join(" ");
}
