// What a device on the floor plan does and shows (#937): what a tap runs, and
// how its icon looks from Home Assistant's states. Pure: no DOM.

import { mainEntity } from "./placement-edit.js";

/**
 * What a tap may do, by domain: only what is listed here. Everything else
 * (locks, covers, alarm panels, valves, sirens, vacuums, buttons, scripts,
 * sensors, anything unknown) opens Home Assistant's more-info.
 */
export const TAP_ACTIONS = {
  light: "toggle",
  switch: "toggle",
  fan: "toggle",
  input_boolean: "toggle",
  humidifier: "toggle",
  media_player: "media_play_pause",
};

/** With several domains on one device, the first of these is the device. */
const ORDER = ["media_player", "fan", "humidifier", "light", "switch", "input_boolean"];
/** The domain a kind is named for goes first. */
const KIND_DOMAIN = { light: "light", media: "media_player" };
/** Kinds that sense: their lights and switches are extras (an LED), not them. */
const SENSING = new Set(["motion", "presence", "door", "window", "camera", "environment"]);
/**
 * What may share a device with its default action. Anything else (a lock, a
 * cover, a thermostat) is what the device is, so no switch beside it stands
 * for it.
 */
const BESIDE = new Set([
  ...Object.keys(TAP_ACTIONS),
  ..."sensor binary_sensor button number select event update text time date datetime device_tracker image scene remote notify".split(" "),
]);
/** MediaPlayerEntityFeature PAUSE and PLAY. */
const PLAYS = 1 | 16384;

export const domainOf = (entityId) => entityId.split(".", 1)[0];

const indexes = new WeakMap();

/** The registry's entries by device, worked out once for each registry. */
function byDevice(entities) {
  let index = indexes.get(entities);
  if (!index) {
    index = new Map();
    for (const entry of Object.values(entities)) {
      if (!entry.device_id) continue;
      if (!index.has(entry.device_id)) index.set(entry.device_id, []);
      index.get(entry.device_id).push(entry);
    }
    indexes.set(entities, index);
  }
  return index;
}

/**
 * The placement's entities as the dialog lists them: the device's (or the one
 * placed, without a device), those hidden or disabled left out. Home
 * Assistant sends no disabled entity to the page.
 */
export function deviceEntries(hass, placement) {
  const all = placement.device_id ? (byDevice(hass?.entities ?? {}).get(placement.device_id) ?? []) : [];
  const entries = all.filter((e) => !e.hidden);
  const own = placement.entity_id;
  if (own && !entries.some((e) => e.entity_id === own) && hass?.states?.[own]) entries.unshift({ entity_id: own });
  return entries.filter((e) => hass.states?.[e.entity_id]);
}

const primary = (hass, placement) => deviceEntries(hass, placement).filter((e) => !e.entity_category).map((e) => e.entity_id);

/** What a tap on the entity itself would do, or null. */
export function actionFor(hass, entityId) {
  const state = hass.states[entityId];
  const service = TAP_ACTIONS[domainOf(entityId)];
  if (!state || !service || state.state === "unavailable") return null;
  if (service === "media_play_pause" && !(Number(state.attributes?.supported_features) & PLAYS)) return null;
  return { domain: domainOf(entityId), service };
}

const info = (entityId) => ({ type: "info", entity_id: entityId });
const run = (hass, entityId) => {
  const action = actionFor(hass, entityId);
  return action ? { type: "run", entity_id: entityId, ...action } : info(entityId);
};

/**
 * What a tap on a placement does: {type: "run", domain, service, entity_id},
 * {type: "info", entity_id}, or {type: "dialog"} where there's no one thing to
 * act on (several equal switches, or nothing there at all).
 */
export function tapAction(hass, placement) {
  if (placement.orphaned || placement.disabled) return { type: "dialog" };
  // An entity placed is what the user meant, whatever else its device has.
  if (placement.entity_id) return hass?.states?.[placement.entity_id] ? run(hass, placement.entity_id) : { type: "dialog" };
  const ids = primary(hass, placement);
  const kind = placement.kind;
  if (!SENSING.has(kind) && ids.every((id) => BESIDE.has(domainOf(id)))) {
    for (const domain of [KIND_DOMAIN[kind], ...ORDER]) {
      const found = ids.filter((id) => domainOf(id) === domain);
      if (found.length > 1) return { type: "dialog" };
      if (found.length) return run(hass, found[0]);
    }
  }
  // Nothing to run: show what the device is about.
  const main = mainEntity(hass, placement);
  const about =
    (SENSING.has(kind) ? main : null) ??
    ids.find((id) => !BESIDE.has(domainOf(id))) ??
    main ??
    ids.find((id) => domainOf(id) === "binary_sensor") ??
    ids.find((id) => domainOf(id) === "sensor") ??
    ids[0];
  return about ? info(about) : { type: "dialog" };
}

/** The entities the icon shows the state of. */
export function faceEntities(hass, placement) {
  if (placement.entity_id) return hass.states[placement.entity_id] ? [placement.entity_id] : [];
  const action = tapAction(hass, placement);
  if (action.type === "run") return [action.entity_id];
  if (action.type === "info") return [action.entity_id];
  // Several equal ones: on when any is.
  const ids = primary(hass, placement);
  const domain = [KIND_DOMAIN[placement.kind], ...ORDER].find((d) => ids.filter((id) => domainOf(id) === d).length > 1);
  return ids.filter((id) => domainOf(id) === domain);
}

const ACTIVE = {
  binary_sensor: ["on"],
  light: ["on"],
  switch: ["on"],
  fan: ["on"],
  input_boolean: ["on"],
  humidifier: ["on"],
  siren: ["on"],
  media_player: ["playing"],
  cover: ["open", "opening", "closing"],
  valve: ["open", "opening", "closing"],
  lock: ["unlocked", "unlocking", "open", "opening"],
  vacuum: ["cleaning", "returning"],
  camera: ["recording", "streaming"],
  alarm_control_panel: ["armed_home", "armed_away", "armed_night", "armed_vacation", "armed_custom_bypass", "arming", "pending", "triggered"],
};
const MOVING = ["motion", "occupancy", "presence", "moving"];

export function isActive(state) {
  const domain = domainOf(state.entity_id);
  if (domain === "climate") return ["heating", "cooling", "drying", "fan"].includes(state.attributes?.hvac_action);
  return Boolean(ACTIVE[domain]?.includes(state.state));
}

const slug = (v) => String(v).toLowerCase().replace(/[^a-z0-9_]+/g, "_");

/** Home Assistant's own colour for an active state, as a theme may set it. */
export function stateColour(state) {
  const rgb = state.attributes?.rgb_color;
  if (domainOf(state.entity_id) === "light" && Array.isArray(rgb) && rgb.length === 3) return `rgb(${rgb.map(Number).join(",")})`;
  const domain = slug(domainOf(state.entity_id));
  const cls = state.attributes?.device_class;
  const names = [
    cls ? `--state-${domain}-${slug(cls)}-${slug(state.state)}-color` : null,
    `--state-${domain}-${slug(state.state)}-color`,
    `--state-${domain}-active-color`,
    "--state-active-color",
  ].filter(Boolean);
  return names.reduceRight((chain, name) => `var(${name}, ${chain})`, "#ffc107");
}

/** A state in words, as Home Assistant writes it where it can. */
export function stateText(hass, state) {
  const unit = state.attributes?.unit_of_measurement;
  return hass.formatEntityState?.(state) ?? [String(state.state).replace(/_/g, " "), unit].filter(Boolean).join(" ");
}

/** How a placement's icon looks: {state, active, moving, unavailable, colour, badge, text}. */
export function look(hass, placement, ids) {
  const states = ids.map((id) => hass.states[id]).filter(Boolean);
  const on = states.find(isActive);
  const state = on ?? states[0];
  if (!state) return null;
  const unavailable = states.every((s) => s.state === "unavailable");
  const value =
    placement.kind === "environment" && domainOf(state.entity_id) === "sensor" && !["unavailable", "unknown"].includes(state.state);
  return {
    active: Boolean(on),
    moving: Boolean(on) && domainOf(state.entity_id) === "binary_sensor" && MOVING.includes(state.attributes?.device_class),
    unavailable,
    colour: on ? stateColour(on) : "",
    badge: value ? stateText(hass, state) : "",
    text: unavailable ? "unavailable" : stateText(hass, state),
  };
}
