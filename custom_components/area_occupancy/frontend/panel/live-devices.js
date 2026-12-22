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
 * What may share a device with a default action. Any other domain (a lock, a
 * cover, a thermostat, one that doesn't exist yet) is what the device is, so
 * nothing on it is switched by a tap.
 */
const BESIDE = new Set([
  ...Object.keys(TAP_ACTIONS),
  ..."sensor binary_sensor button number select event update text time date datetime device_tracker image scene remote notify".split(" "),
]);
/**
 * Binary sensors that say a switch beside them may work a door, a lock or
 * something that guards the home: a relay with no cover or lock entity.
 */
const GUARDS = new Set("garage_door door opening window lock gas smoke carbon_monoxide moisture safety heat running".split(" "));
/** What a light beside it may only be the indicator of. */
const BESIDE_A_LIGHT = ["switch", "fan", "humidifier", "media_player"];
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

/** Every registry entry of the placement's device the page has. */
const registered = (hass, placement) =>
  placement.device_id ? (byDevice(hass?.entities ?? {}).get(placement.device_id) ?? []) : [];

/**
 * The placement's entities as the dialog lists them: the device's (or the one
 * placed, without a device), those hidden or disabled left out. Home
 * Assistant sends no disabled entity to the page.
 */
export function deviceEntries(hass, placement) {
  const entries = registered(hass, placement).filter((e) => !e.hidden);
  const own = placement.entity_id;
  if (own && !entries.some((e) => e.entity_id === own) && hass?.states?.[own]) entries.unshift({ entity_id: own });
  return entries.filter((e) => hass.states?.[e.entity_id]);
}

const primary = (hass, placement) => deviceEntries(hass, placement).filter((e) => !e.entity_category).map((e) => e.entity_id);

/** The device, or what was placed, is disabled: at the fetch or since. */
export const isDisabled = (hass, placement) => Boolean(placement.disabled || hass?.devices?.[placement.device_id]?.disabled_by);

/**
 * What the device is made of, as [domain, device class, category]: every
 * registry entry, hidden and configuration ones too. The plan's own list
 * (`made_of`) has the disabled ones, which the page never gets.
 */
function madeOf(hass, placement) {
  const entries = registered(hass, placement);
  // switch_as_x hides the switch its light, cover or lock stands for.
  const wrapped = entries.some((e) => e.platform === "switch_as_x");
  const live = entries
    .filter((e) => !(wrapped && e.hidden && domainOf(e.entity_id) === "switch"))
    .map((e) => [domainOf(e.entity_id), hass.states[e.entity_id]?.attributes?.device_class ?? null, e.entity_category ?? null]);
  return [...live, ...(placement.made_of ?? [])];
}

/** Nothing the device is made of makes switching it more than it looks. */
const ordinary = (parts) => parts.every(([domain, cls]) => BESIDE.has(domain) && !(domain === "binary_sensor" && GUARDS.has(cls)));

const DEVICE_WORDS = { lock: "a lock", cover: "a cover", valve: "a valve", alarm_control_panel: "an alarm panel", climate: "a thermostat", siren: "a siren", vacuum: "a vacuum", camera: "a camera" };

/** What the device has that stops a tap switching it by itself, as words, or "". */
export function guardedBy(hass, placement) {
  for (const [domain, cls] of madeOf(hass, placement)) {
    if (domain === "binary_sensor" && GUARDS.has(cls)) return `a ${cls.replace(/_/g, " ")} sensor`;
    if (!BESIDE.has(domain)) return DEVICE_WORDS[domain] ?? `a ${domain.replace(/_/g, " ")} entity`;
  }
  return "";
}

/** The entities of the device a tap can be told to work. */
export function tappable(hass, placement) {
  return deviceEntries(hass, placement)
    .map((e) => e.entity_id)
    .filter((id) => actionFor(hass, id) || (TAP_ACTIONS[domainOf(id)] && hass.states[id].state === "unavailable"));
}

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
 * act on. Something is switched only when the registry leaves no doubt.
 */
export function tapAction(hass, placement) {
  if (placement.orphaned || isDisabled(hass, placement)) return { type: "dialog" };
  return placement.tap ? chosen(hass, placement) : automatic(hass, placement);
}

/**
 * The user's own choice: "info", or an entity to work whatever the device is.
 * One that can't be used now opens details, never the automatic choice.
 */
function chosen(hass, placement) {
  const id = placement.tap;
  const entry = hass.entities?.[id];
  const here = id === placement.entity_id || Boolean(entry && placement.device_id && entry.device_id === placement.device_id);
  // run() takes only TAP_ACTIONS domains, whatever the plan says.
  if (id !== "info" && here && !entry?.hidden && hass.states?.[id]) return run(hass, id);
  if (id !== "info" && hass.states?.[id]) return info(id);
  const otherwise = automatic(hass, placement);
  return otherwise.entity_id ? info(otherwise.entity_id) : otherwise;
}

/** What a tap does when the user hasn't said. */
export function automatic(hass, placement) {
  const parts = madeOf(hass, placement);
  const safe = ordinary(parts);
  // An entity placed is what the user meant; a hidden one has another standing for it.
  if (placement.entity_id) {
    const own = placement.entity_id;
    if (!hass?.states?.[own]) return { type: "dialog" };
    return safe && !hass.entities?.[own]?.hidden ? run(hass, own) : info(own);
  }
  const ids = primary(hass, placement);
  const kind = placement.kind;
  if (safe && !SENSING.has(kind)) {
    const chosen = placement.kind_default === false ? KIND_DOMAIN[kind] : null;
    // The device's main feature is a light (the server says which): a tap
    // means that, whatever is beside it, unless the user chose another kind.
    if (ids.includes(placement.main_light) && (!chosen || chosen === "light")) return run(hass, placement.main_light);
    // A light beside a switch or a fan may be its indicator: only the kind
    // the user chose says which is the device.
    const mixed =
      ids.some((id) => domainOf(id) === "light") && parts.some(([domain, , category]) => !category && BESIDE_A_LIGHT.includes(domain));
    for (const domain of mixed ? [chosen] : [KIND_DOMAIN[kind], ...ORDER]) {
      const found = ids.filter((id) => domainOf(id) === domain);
      if (found.length > 1) return { type: "dialog" };
      if (found.length) return run(hass, found[0]);
    }
    if (mixed) return { type: "dialog" };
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
  if (action.entity_id) return [action.entity_id];
  // No one thing: on when any that could be switched is.
  return primary(hass, placement).filter((id) => TAP_ACTIONS[domainOf(id)]);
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
