// What a tap on a device does and how its icon looks
// (frontend/panel/live-devices.js, #937), over made-up devices.
import assert from "node:assert/strict";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { deviceEntries, faceEntities, look, tapAction, TAP_ACTIONS } = await import(`${panel}/live-devices.js`);

/**
 * A home of one device "d": each entity is an id, or [id, registry entry,
 * state, attributes].
 */
export const home = (...entities) => {
  const hass = { entities: {}, states: {}, devices: { d: { name: "Thing" } } };
  for (const spec of entities) {
    const [entity_id, entry = {}, state = "off", attributes = {}] = [spec].flat();
    hass.entities[entity_id] = { entity_id, device_id: "d", ...entry };
    hass.states[entity_id] = { entity_id, state, attributes };
  }
  return hass;
};
const placed = (kind = "other", more = {}) => ({ id: "p", device_id: "d", kind, ...more });

const motion = ["binary_sensor.motion", {}, "off", { device_class: "motion" }];
const identify = "button.identify";
const config = ["switch.led", { entity_category: "config" }];
const diagnostic = ["sensor.rssi", { entity_category: "diagnostic" }];
const speaker = (features = 16385) => ["media_player.speaker", {}, "playing", { supported_features: features }];

const run = (id, service = "toggle") => `run ${service} ${id}`;
const said = (a) => (a.type === "run" ? run(a.entity_id, a.service) : a.type === "info" ? `info ${a.entity_id}` : "dialog");

const TABLE = [
  ["a plug with power sensors", "other", ["switch.plug", "sensor.power", "sensor.energy"], run("switch.plug")],
  ["a light with identify", "light", ["light.lamp", identify], run("light.lamp")],
  ["a switch beside config and diagnostic ones", "other", ["switch.relay", config, diagnostic], run("switch.relay")],
  ["only a config switch", "other", [config, "sensor.power"], "info sensor.power"],
  ["a hidden switch beside the light", "light", ["light.lamp", ["switch.spare", { hidden: true }]], run("light.lamp")],
  ["a two-gang switch", "other", ["switch.left", "switch.right"], "dialog"],
  ["two lights", "light", ["light.a", "light.b"], "dialog"],
  ["a fan", "other", ["fan.desk"], run("fan.desk")],
  ["an input_boolean", "other", ["input_boolean.guest"], run("input_boolean.guest")],
  ["a humidifier", "other", ["humidifier.dry"], run("humidifier.dry")],
  ["a fan with its lamp, as a light", "light", ["fan.ceiling", "light.ceiling"], run("light.ceiling")],
  ["a purifier's fan over its light", "other", ["light.ring", "fan.purifier"], run("fan.purifier")],
  ["a speaker with a status light", "media", ["light.ring", speaker()], run("media_player.speaker", "media_play_pause")],
  ["a player that can't pause", "media", [speaker(128)], "info media_player.speaker"],
  ["a lock", "other", ["lock.front"], "info lock.front"],
  ["a lock with an auto-lock switch", "other", ["switch.auto_lock", "lock.front"], "info lock.front"],
  ["a garage door with its lamp", "other", ["light.opener", "cover.garage"], "info cover.garage"],
  ["a blind", "other", ["cover.blind"], "info cover.blind"],
  ["an alarm panel", "other", ["alarm_control_panel.house"], "info alarm_control_panel.house"],
  ["a valve", "other", ["valve.water"], "info valve.water"],
  ["a siren", "other", ["siren.hall"], "info siren.hall"],
  ["a vacuum", "other", ["vacuum.robot"], "info vacuum.robot"],
  ["a button", "other", ["button.restart"], "info button.restart"],
  ["a script", "other", ["script.night"], "info script.night"],
  ["a thermostat with a switch", "environment", ["climate.trv", "switch.boost"], "info climate.trv"],
  ["something unknown", "other", ["weird.thing", "switch.x"], "info weird.thing"],
  ["a motion sensor", "motion", [motion, identify], "info binary_sensor.motion"],
  ["a presence sensor with an LED light", "presence", ["light.led", motion], "info binary_sensor.motion"],
  ["a door contact", "door", [["binary_sensor.door", {}, "off", { device_class: "door" }]], "info binary_sensor.door"],
  ["an unavailable switch", "other", [["switch.plug", {}, "unavailable"]], "info switch.plug"],
  ["nothing at all", "other", [], "dialog"],
];

test("the default action of a device, by what it has", () => {
  for (const [what, kind, entities, expected] of TABLE) {
    assert.equal(said(tapAction(home(...entities), placed(kind))), expected, what);
  }
});

test("only these domains ever act on a tap", () => {
  assert.deepEqual(Object.keys(TAP_ACTIONS).sort(), ["fan", "humidifier", "input_boolean", "light", "media_player", "switch"]);
});

test("a placed entity is what's meant, whatever else the device has", () => {
  const hass = home("switch.left", "switch.right", "lock.front");
  assert.equal(said(tapAction(hass, placed("other", { entity_id: "switch.right" }))), run("switch.right"));
  assert.equal(said(tapAction(hass, placed("other", { entity_id: "lock.front" }))), "info lock.front");
  assert.equal(said(tapAction(hass, placed("other", { entity_id: "switch.gone" }))), "dialog");
});

test("gone or disabled, a device only says so", () => {
  assert.equal(said(tapAction(home("switch.a"), placed("other", { orphaned: true }))), "dialog");
  assert.equal(said(tapAction(home("switch.a"), placed("other", { disabled: true }))), "dialog");
});

test("the dialog's entities leave out the hidden ones and keep config and diagnostic", () => {
  const hass = home("switch.a", config, diagnostic, ["switch.hidden", { hidden: true }]);
  // Disabled ones: Home Assistant sends the page no registry entry or state.
  hass.entities["switch.disabled"] = { entity_id: "switch.disabled", device_id: "d" };
  assert.deepEqual(deviceEntries(hass, placed()).map((e) => e.entity_id), ["switch.a", "switch.led", "sensor.rssi"]);
});

test("a two-gang switch is on when either is", () => {
  const hass = home("switch.left", ["switch.right", {}, "on"]);
  const ids = faceEntities(hass, placed());
  assert.deepEqual(ids, ["switch.left", "switch.right"]);
  assert.equal(look(hass, placed(), ids).active, true);
});

test("an icon's look: active, a light's colour, motion, unavailable, a reading", () => {
  const face = (kind, ...entities) => {
    const hass = home(...entities);
    return look(hass, placed(kind), faceEntities(hass, placed(kind)));
  };
  const red = face("light", ["light.a", {}, "on", { rgb_color: [255, 0, "0);x:url("] }]);
  assert.equal(red.active, true);
  assert.equal(red.colour, "rgb(255,0,NaN)", "only numbers reach the style");
  assert.match(face("other", ["switch.a", {}, "on"]).colour, /^var\(--state-switch-on-color, var\(--state-switch-active-color, var\(--state-active-color/);
  assert.equal(face("other", "switch.a").active, false);
  assert.equal(face("motion", ["binary_sensor.m", {}, "on", { device_class: "motion" }]).moving, true);
  assert.equal(face("media", speaker()).active, true);
  assert.equal(face("other", ["cover.a", {}, "open"]).active, true);
  assert.equal(face("other", ["switch.a", {}, "unavailable"]).unavailable, true);
  const reading = ["sensor.t", {}, "21.4", { device_class: "temperature", unit_of_measurement: "°C" }];
  assert.equal(face("environment", reading).badge, "21.4 °C");
  assert.equal(face("other", reading).badge, "");
});
