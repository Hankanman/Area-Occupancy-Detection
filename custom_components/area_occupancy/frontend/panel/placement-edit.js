// What devices on the floor plan need that isn't drawing (#936): the kinds,
// the icon to show, the tray's list, and where to put a device in a room.
// Pure: no DOM, so it is tested under node.

import { escape } from "./floor-plan-shared.js";
import { bounds, contains, edgeDistance, labelPoint, polygonArea } from "./plan-geometry.js";

/** Kind: its name, icon, the height usual for it, and whether it faces a way. */
export const KINDS = {
  motion: { label: "Motion", icon: "mdi:motion-sensor", height: 2.2, directional: true },
  presence: { label: "Presence", icon: "mdi:radar", height: 1.5, directional: true },
  door: { label: "Door", icon: "mdi:door" },
  window: { label: "Window", icon: "mdi:window-closed-variant" },
  camera: { label: "Camera", icon: "mdi:cctv", directional: true },
  media: { label: "Media", icon: "mdi:speaker" },
  light: { label: "Light", icon: "mdi:lightbulb", height: "ceiling" },
  environment: { label: "Environment", icon: "mdi:thermometer", height: 1.5 },
  bluetooth_proxy: { label: "Bluetooth proxy", icon: "mdi:bluetooth" },
  zigbee: { label: "Zigbee coordinator", icon: "mdi:zigbee" },
  zwave: { label: "Z-Wave controller", icon: "mdi:z-wave" },
  thread: { label: "Thread router", icon: "mdi:graph-outline" },
  wifi_access_point: { label: "Wi-Fi access point", icon: "mdi:wifi" },
  other: { label: "Other", icon: "mdi:devices" },
};

/** The lowest and highest of a device's numbers, in the bar and on the plan. */
export const LIMITS = { y: [0, 20], rotation: [0, 360], fov: [10, 360], reach: [0.5, 50] };

/** A kind the page doesn't know (the list is open) reads as itself. */
export const kindInfo = (kind) =>
  (Object.hasOwn(KINDS, kind ?? "") ? KINDS[kind] : null) ?? { label: kind ? String(kind).replace(/_/g, " ") : "Unknown kind", icon: KINDS.other.icon };

/** The height usual for a kind on this floor (m), to suggest, or null. */
export function usualHeight(kind, floor) {
  const height = kindInfo(kind).height;
  return height === "ceiling" ? Number(floor?.height) || 2.5 : (height ?? null);
}

/** Which of a device's entities stands for it, by kind: domain, classes. */
const MAIN = {
  motion: [["binary_sensor", ["motion", "occupancy", "presence", "moving"]]],
  presence: [["binary_sensor", ["occupancy", "presence", "motion"]]],
  door: [["binary_sensor", ["door", "garage_door", "opening"]], ["cover", ["door", "garage", "gate"]]],
  window: [["binary_sensor", ["window", "opening"]], ["cover", ["window"]]],
  camera: [["camera"]],
  media: [["media_player"]],
  light: [["light"]],
  environment: [["climate"], ["sensor", ["temperature", "humidity", "carbon_dioxide", "illuminance", "aqi", "pm25"]]],
  other: [["switch"], ["fan"], ["lock"], ["cover"], ["vacuum"]],
};

const indexes = new WeakMap();

/** hass.entities by device, worked out once for each registry HA hands over. */
function byDevice(entities) {
  let index = indexes.get(entities);
  if (!index) {
    index = new Map();
    for (const entry of Object.values(entities)) {
      if (!entry.device_id || entry.entity_category || entry.hidden) continue;
      if (!index.has(entry.device_id)) index.set(entry.device_id, []);
      index.get(entry.device_id).push(entry.entity_id);
    }
    indexes.set(entities, index);
  }
  return index;
}

/**
 * The entity whose icon a placement shows: the one placed, else the device's
 * main one for its kind, else null (the kind's icon).
 */
export function mainEntity(hass, placement) {
  if (placement.entity_id) return hass?.states?.[placement.entity_id] ? placement.entity_id : null;
  if (!placement.device_id || !hass?.entities) return null;
  const ids = byDevice(hass.entities).get(placement.device_id) ?? [];
  for (const [domain, classes] of Object.hasOwn(MAIN, placement.kind) ? MAIN[placement.kind] : []) {
    const found = ids.find((id) => id.startsWith(`${domain}.`) && hass.states[id] && (!classes || classes.includes(hass.states[id].attributes?.device_class)));
    if (found) return found;
  }
  return null;
}

/** What the plan calls a placement, and what's wrong with it, if anything. */
export function describe(placement) {
  // One that's gone has no name or kind left: its entity id, if it had one.
  const name = placement.name || (placement.orphaned ? placement.entity_id || "A removed device" : kindInfo(placement.kind).label);
  const problem = placement.orphaned ? "No longer in Home Assistant" : placement.disabled ? "Disabled" : (placement.bermuda_problem ?? null);
  return { name, problem };
}

/** Bermuda's receivers with nothing of theirs on the plan, or on its way. */
export function missingReceivers(data, placing = []) {
  // `receiver` is the backend's word for it; one just placed hasn't got it yet.
  const held = (data.placements || []).map((p) => p.receiver ?? (p.entity_id ? null : p.device_id));
  const on = new Set([...held, ...placing.map((entry) => entry.device.device_id)]);
  return (data.receivers || []).filter((r) => !on.has(r.device_id));
}

export const MISSING = "Bluetooth receivers not on the plan:";

/**
 * The Bermuda sensors an admin must turn on for a rough position in the room
 * (#1077), per carried device. Home Assistant has them off; AOD leaves them.
 */
export function sensorsNote(data, cls = "hint", slot = "") {
  return (data.distance_sensors || [])
    .map((d) => `<p class="${cls}"${slot}>To show roughly where ${escape(d.name)} is in a room, turn on: ${escape(d.sensors.join(", "))}. <a href="/config/devices/device/${encodeURIComponent(d.device_id)}" data-navigate>Open its device page</a></p>`)
    .join("");
}

/** Opens the step-by-step Bermuda setup (#1109). */
export const GUIDE_BUTTON = `<ha-button appearance="plain" data-bermuda>Set up Bermuda</ha-button>`;

/** Whether the plan should offer it: Bermuda is installed, and nobody carries anything yet. */
export const guideWanted = (data) => Boolean(data.bermuda && !data.carried?.length);

/**
 * What another tool's plan lacks or has wrong for Bermuda, to be put right
 * there or in Home Assistant: nothing is placed from here.
 */
export function receiverNote(data) {
  const missing = missingReceivers(data).map((r) => r.name);
  const wrong = (data.placements || [])
    .filter((p) => p.bermuda_problem)
    .map((p) => `<p class="secondary" slot="side">${escape(describe(p).name)}: ${escape(p.bermuda_problem)} <a href="/config/devices/device/${encodeURIComponent(p.device_id)}" data-navigate>Open its device page</a></p>`);
  const off = sensorsNote(data, "secondary", ` slot="side"`);
  const note = (missing.length ? `<p class="secondary" slot="side">${MISSING} ${escape(missing.join(", "))}</p>` : "") + wrong.join("") + off;
  return note && data.bermuda ? `${note}<div slot="side">${GUIDE_BUTTON}</div>` : note;
}

/** The plan's rooms with their floor's name, lowest floor first. */
export function planRooms(building) {
  return (building?.floors || []).flatMap((floor) =>
    (floor.rooms || []).filter((room) => (room.points || []).length >= 3).map((room) => ({ ...room, floor_id: floor.id, floor_name: floor.name || "" }))
  );
}

/** Each area's room on the plan: its first, as the editor has it. */
export function areaRooms(building) {
  const rooms = new Map();
  for (const room of planRooms(building)) if (room.area_id && !rooms.has(room.area_id)) rooms.set(room.area_id, room);
  return rooms;
}

/** Those the search and the kind filter show: every word, anywhere. */
export function filterDevices(devices, { search = "", kind = "" } = {}, areaName = () => "") {
  const words = search.trim().toLowerCase().split(/\s+/).filter(Boolean);
  return (devices || []).filter((d) => {
    if (kind && d.kind !== kind) return false;
    if (!words.length) return true;
    const text = [d.name, d.manufacturer, d.model, areaName(d.area_id), kindInfo(d.kind).label].join(" ").toLowerCase();
    return words.every((word) => text.includes(word));
  });
}

/**
 * The tray's list: by area, then kind, then name. Areas with a room on the
 * plan first, as their devices have somewhere to go; no area last.
 */
export function groupDevices(devices, areaName, onPlan) {
  const areas = new Map();
  for (const device of devices) {
    const id = device.area_id ?? "";
    if (!areas.has(id)) areas.set(id, new Map());
    const kinds = areas.get(id);
    if (!kinds.has(device.kind)) kinds.set(device.kind, []);
    kinds.get(device.kind).push(device);
  }
  const rank = (id) => (!id ? 2 : onPlan(id) ? 0 : 1);
  const named = (d) => String(d.name ?? "");
  return [...areas]
    .map(([id, kinds]) => ({
      area_id: id || null,
      name: id ? areaName(id) || id : "No area",
      onPlan: rank(id) === 0,
      kinds: [...kinds]
        .map(([kind, list]) => ({ kind, devices: [...list].sort((a, b) => named(a).localeCompare(named(b))) }))
        .sort((a, b) => kindInfo(a.kind).label.localeCompare(kindInfo(b.kind).label)),
    }))
    .sort((a, b) => rank(a.area_id) - rank(b.area_id) || a.name.localeCompare(b.name));
}

/** A length or place in metres, to the millimetre: the plan's one rounding. */
export const mm = (v) => Math.round(v * 1000) / 1000;

/** A typed number: "1.5", "1,5" or ".5". Null when empty, undefined when it isn't one. */
export function parseNumber(text) {
  const typed = String(text).trim();
  if (!typed) return null;
  return /^-?(\d+([.,]\d*)?|[.,]\d+)$/.test(typed) ? Number(typed.replace(",", ".")) : undefined;
}

/** How far from the walls to keep, widest first: a narrow room takes less. */
const MARGINS = [0.35, 0.2, 0.08, 0.02, 0.005];

/** The most grid points looked at, however big or slanted the room. */
export const MAX_CELLS = 4000;

/** Places to choose from, [x, z, metres from a wall], each measured once. */
function candidates(points, count) {
  const box = bounds(points);
  const [width, depth] = [box.maxX - box.minX, box.maxZ - box.minZ];
  const step = Math.max(Math.min(0.25, Math.sqrt(polygonArea(points) / (4 * count + 16))), Math.sqrt((width * depth) / MAX_CELLS), Math.max(width, depth) / 1000, 0.02);
  const found = [];
  const offer = (x, z) => {
    if (contains(points, x, z)) found.push([x, z, edgeDistance(points, x, z)]);
  };
  for (let x = box.minX + step / 2; x < box.maxX; x += step) {
    for (let z = box.minZ + step / 2; z < box.maxZ; z += step) offer(x, z);
  }
  if (found.length >= count * 2) return found;
  // A sliver the grid steps over: look just inside each wall as well.
  points.forEach(([ax, az], i) => {
    const [bx, bz] = points[(i + 1) % points.length];
    const length = Math.hypot(bx - ax, bz - az);
    const n = Math.min(200, Math.ceil(length / 0.1));
    for (let k = 0; k < n && length; k += 1) {
      const t = (k + 0.5) / n;
      for (const side of [0.01, -0.01]) offer(ax + (bx - ax) * t - (side * (bz - az)) / length, az + (bz - az) * t + (side * (bx - ax)) / length);
    }
  });
  return found;
}

/** Half the width and depth, in metres, kept clear round a room's name. */
const LABEL = [0.85, 0.5];

/** The floor, in square metres, a device's icon wants to itself. */
const ICON_AREA = 0.3;

/**
 * `count` places inside a room's outline, spread out: each as far as can be
 * from those `taken` ([x, z]) and from each other. No two the same, and none
 * outside, whatever the room's shape.
 */
export function freeSpots(points, taken, count, keepName = false) {
  if (count < 1 || !points || points.length < 3) return [];
  const all = candidates(points, count);
  const middle = labelPoint(points);
  const spaced = (list) => {
    let found = [];
    for (const margin of MARGINS) {
      found = list.filter((spot) => spot[2] >= margin);
      if (found.length >= count * 2) break;
    }
    return found;
  };
  // Off the room's name while there's room elsewhere for the icons; else
  // anywhere, rather than pile them up at the ends.
  const roomy = polygonArea(points) - 4 * LABEL[0] * LABEL[1] >= count * ICON_AREA;
  let spots = keepName && roomy ? spaced(all.filter((s) => Math.abs(s[0] - middle[0]) >= LABEL[0] || Math.abs(s[1] - middle[1]) >= LABEL[1])) : [];
  if (spots.length < count) {
    // The room's middle is a candidate too: an empty room's first goes there.
    spots = [...spaced(all), middle];
  }
  const gap = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  // How far each is from the nearest one taken; with none, nearest the middle wins.
  const room = spots.map((spot) => (taken.length ? Math.min(...taken.map((t) => gap(spot, t))) : 1000 - gap(spot, middle)));
  const chosen = [];
  while (chosen.length < count) {
    let best = 0;
    for (let i = 1; i < room.length; i += 1) if (room[i] > room[best]) best = i;
    if (room[best] <= 1e-3) break; // nowhere left that isn't on another
    const spot = spots[best];
    const first = !taken.length && !chosen.length;
    chosen.push([mm(spot[0]), mm(spot[1])]);
    for (let i = 0; i < room.length; i += 1) room[i] = first ? gap(spots[i], spot) : Math.min(room[i], gap(spots[i], spot));
  }
  return chosen;
}

/**
 * Places in a room for devices: clear of those `taken` and of the room's name,
 * which the plan draws in its middle and an icon would hide.
 */
export const roomSpots = (points, taken, count) => freeSpots(points, taken, count, true);

/** The most devices one auto-place takes: the server's limit. */
export const MAX_AUTO = 1000;

/**
 * The devices auto-place would take: those whose area has a room. One already
 * placed, whole or in part, was arranged by hand and is left. Cheap: it looks
 * for no spots, so it can run at every keystroke.
 */
export function autoEligible(building, placements, devices) {
  const rooms = areaRooms(building);
  const placed = new Set((placements || []).map((p) => p.device_id));
  return (devices || []).filter((d) => rooms.has(d.area_id) && !d.placed_entities?.length && !placed.has(d.device_id));
}

/** A guess nobody has said anything about: what "Remove guesses" takes. */
export const untouchedGuess = (p) =>
  Boolean(p.estimated) &&
  typeof p.y !== "number" &&
  typeof p.rotation !== "number" &&
  p.kind_default !== false &&
  !p.tap &&
  (p.fov_default || typeof p.fov !== "number") &&
  (p.reach_default || typeof p.reach !== "number");

/**
 * Where auto-place would put these devices: each in its area's room, spread
 * out and clear of what's there. Those of an area with no room are left out,
 * as is one already placed in part, which somebody arranged by hand.
 * At most MAX_AUTO. Returns {places: [{device_id, floor_id, x, z}], left}
 * (`left` not placed).
 */
export function autoPlace(building, placements, devices) {
  const rooms = areaRooms(building);
  const byRoom = new Map();
  for (const device of autoEligible(building, placements, devices).slice(0, MAX_AUTO)) {
    const room = rooms.get(device.area_id);
    if (!byRoom.has(room)) byRoom.set(room, []);
    byRoom.get(room).push(device);
  }
  const taken = new Map();
  for (const p of placements || []) {
    if (!taken.has(p.floor_id)) taken.set(p.floor_id, []);
    taken.get(p.floor_id).push([p.x, p.z]);
  }
  const places = [];
  for (const [room, list] of byRoom) {
    if (!taken.has(room.floor_id)) taken.set(room.floor_id, []);
    const there = taken.get(room.floor_id);
    // One kind together, so a row of lights reads as one.
    const order = [...list].sort((a, b) => String(a.kind).localeCompare(String(b.kind)) || String(a.name).localeCompare(String(b.name)));
    const spots = roomSpots(room.points, there, order.length);
    spots.forEach(([x, z], i) => {
      places.push({ device_id: order[i].device_id, floor_id: room.floor_id, x, z });
      there.push([x, z]);
    });
  }
  return { places, left: (devices?.length ?? 0) - places.length };
}
