// Putting rooms on the plan and taking them off (#932): pure functions over
// the floor_plan command's result. No DOM, so it is tested under node.

import { OUTDOOR_PURPOSES } from "./floor-layout.js";
import { newRoom } from "./outline-edit.js";

/** The server's floor for areas on no Home Assistant floor. */
export const HOME_FLOOR = /^aod-home(-\d+)?$/;
/** How far apart floors stand when only their level is known (metres). */
const STOREY = 2.5;

/** The plan's floor a floor id names: its own id, or its Home Assistant floor. */
export function planFloor(building, floorId) {
  const floors = building?.floors || [];
  return floors.find((f) => f.id === floorId) || floors.find((f) => f.ha_floor === floorId) || null;
}

/**
 * The floors a new room can go on, lowest first: {id, name, elevation,
 * planned}. The plan's own, then Home Assistant floors it doesn't have yet.
 * The floor for areas on no HA floor is offered only when there is no other.
 */
export function floorChoices(plan) {
  const planned = plan.building?.floors || [];
  const others = plan.other_areas || [];
  const haName = new Map([
    ...others.filter((a) => a.floor_id).map((a) => [a.floor_id, a.floor_name]),
    ...(plan.floors || []).map((f) => [f.floor_id, f.name]),
  ]);
  const level = new Map((plan.floors || []).map((f) => [f.floor_id, f.level]));
  const choices = planned
    .filter((f) => !(f.ha_floor === null || f.ha_floor === undefined) || !HOME_FLOOR.test(f.id))
    .map((f) => ({ id: f.id, name: haName.get(f.ha_floor) || f.name || f.id, elevation: Number(f.elevation) || 0, planned: true }));
  for (const [id, name] of haName) {
    if (planned.some((f) => f.ha_floor === id || f.id === id)) continue;
    choices.push({ id, name: name || id, elevation: (Number(level.get(id)) || 0) * STOREY, planned: false });
  }
  if (!choices.length) {
    const home = planned.find((f) => HOME_FLOOR.test(f.id));
    return [{ id: home?.id || "aod-home", name: home?.name || "Home", elevation: 0, planned: Boolean(home) }];
  }
  return choices.sort((a, b) => a.elevation - b.elevation || b.planned - a.planned || a.name.localeCompare(b.name));
}

/**
 * The floor picked unless the user says otherwise: the lowest of the house
 * that isn't below ground, so a garden doesn't go in the cellar.
 */
export function defaultFloor(choices) {
  return (choices.find((f) => f.elevation >= 0) || choices[choices.length - 1]).id;
}

/** A new room's outline on a floor: right of every room there, so clear of them. */
export function spotOn(building, floor) {
  return newRoom((floor?.rooms || []).map((r) => r.points));
}

/** What to save to give an area (of AOD or not) a room: save_outline's fields. */
export function addArea(plan, area, chosenFloor) {
  // On its own HA floor if it has one; else on the floor chosen.
  const floor = area.floor_id
    ? (plan.building?.floors || []).find((f) => f.ha_floor === area.floor_id)
    : planFloor(plan.building, chosenFloor);
  return {
    area_id: area.area_id,
    ...(area.floor_id ? {} : { floor_id: chosenFloor }),
    points: spotOn(plan.building, floor),
    measured: false,
    // Refused if it has a room by now: this page may be out of date.
    add: true,
    ...(OUTDOOR_PURPOSES.has(area.purpose) ? { outdoor: true } : {}),
  };
}

/** What to save to add a room that is no area's, or null without a name. */
export function addNamed(plan, name, floorId) {
  const clean = String(name ?? "").trim();
  if (!clean) return null;
  return { name: clean, floor_id: floorId, points: spotOn(plan.building, planFloor(plan.building, floorId)), measured: false, add: true };
}

const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** The doors and windows that go when a room does, as words; "" for none. */
export function goesWith(floor, roomId) {
  const mine = (floor?.openings || []).filter((o) => o.room_id === roomId);
  const windows = mine.filter((o) => o.type === "window").length;
  const garage = mine.filter((o) => o.type === "garage").length;
  // A doorless opening is a door by type only.
  const open = mine.filter((o) => o.type !== "window" && o.type !== "garage" && o.style === "passage").length;
  const doors = mine.length - windows - garage - open;
  const parts = [];
  if (doors) parts.push(count(doors, "door"));
  if (open) parts.push(count(open, "opening"));
  if (garage) parts.push(count(garage, "garage door"));
  if (windows) parts.push(count(windows, "window"));
  return parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}` : parts[0] || "";
}
