// What a tap on a device does and how its icon looks
// (frontend/panel/live-devices.js, #937), over made-up devices.
import assert from "node:assert/strict";
import test from "node:test";

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { deviceEntries, faceEntities, guardedBy, look, tappable, tapAction, TAP_ACTIONS } = await import(`${panel}/live-devices.js`);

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
  ["a hidden switch beside the light", "light", ["light.lamp", ["switch.spare", { hidden: true }]], "dialog"],
  ["a hidden spare beside the switch", "other", ["switch.main", ["switch.spare", { hidden: true }]], run("switch.main")],
  ["a two-gang switch", "other", ["switch.left", "switch.right"], "dialog"],
  ["two lights", "light", ["light.a", "light.b"], "dialog"],
  ["a fan", "other", ["fan.desk"], run("fan.desk")],
  ["an input_boolean", "other", ["input_boolean.guest"], run("input_boolean.guest")],
  ["a humidifier", "other", ["humidifier.dry"], run("humidifier.dry")],
  ["a fan with its lamp", "light", ["fan.ceiling", "light.ceiling"], "dialog"],
  ["a socket with a status LED", "light", ["switch.socket", "light.led"], "dialog"],
  ["a socket with its LED as config", "other", ["switch.socket", ["light.led", { entity_category: "config" }]], run("switch.socket")],
  ["a purifier with a display light", "other", ["light.display", "fan.purifier"], "dialog"],
  ["a lamp with a config switch", "light", ["light.lamp", config], run("light.lamp")],
  ["a lamp with an effect switch", "light", ["light.lamp", "switch.effect"], "dialog"],
  ["a speaker with a status light", "media", ["light.ring", speaker()], "dialog"],
  ["a television with a power switch", "media", ["switch.power", speaker()], run("media_player.speaker", "media_play_pause")],
  ["a player that can't pause", "media", [speaker(128)], "info media_player.speaker"],
  ["a lock", "other", ["lock.front"], "info lock.front"],
  ["a lock with an auto-lock switch", "other", ["switch.auto_lock", "lock.front"], "info lock.front"],
  ["a garage door with its lamp", "other", ["light.opener", "cover.garage"], "info cover.garage"],
  ["a garage relay with no cover", "other", ["switch.opener", ["binary_sensor.door", {}, "off", { device_class: "garage_door" }]], "info switch.opener"],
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
  assert.equal(said(tapAction(hass, placed("other", { entity_id: "switch.right" }))), "info switch.right", "on a lock's device");
  assert.equal(said(tapAction(home("switch.left", "switch.right"), placed("other", { entity_id: "switch.right" }))), run("switch.right"));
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

/**
 * Every domain Home Assistant has (its platforms, checked against this list by
 * tests/test_panel_devices.py, and its helpers), and one it doesn't have yet.
 */
const DOMAINS = (
  "ai_task air_quality alarm_control_panel assist_satellite binary_sensor button calendar camera climate conversation " +
  "cover date datetime device_tracker event fan geo_location humidifier image image_processing infrared lawn_mower " +
  "light lock media_player notify number radio_frequency remote scene select sensor siren stt switch text time " +
  "timer_list todo tts update vacuum valve wake_word water_heater weather " +
  "automation counter group input_boolean input_button input_datetime input_number input_select input_text person " +
  "schedule script sun timer zone brand_new_domain"
).split(" ");
/** The domains a switch may share a device with and still be switched. */
const HARMLESS = "sensor binary_sensor button number select event update text time date datetime device_tracker image scene remote notify";

test("a switch is only switched beside what is known to be harmless", () => {
  const allowed = new Set([...HARMLESS.split(" "), "switch", ...Object.keys(TAP_ACTIONS)]);
  for (const domain of DOMAINS) {
    const id = `${domain}.other`;
    for (const entry of [{}, { hidden: true }, { entity_category: "config" }, { entity_category: "diagnostic" }]) {
      const action = tapAction(home("switch.relay", [id, entry]), placed());
      if (!allowed.has(domain)) assert.notEqual(action.type, "run", `${domain} ${JSON.stringify(entry)}`);
    }
    // The same when only the plan knows of it: a disabled one.
    const action = tapAction(home("switch.relay"), placed("other", { made_of: [[domain, null, null]] }));
    if (!allowed.has(domain)) assert.notEqual(action.type, "run", `disabled ${domain}`);
    else if (domain !== "light") assert.equal(action.entity_id, "switch.relay", domain);
  }
});

test("a binary sensor that guards something stops a switch beside it", () => {
  for (const cls of "garage_door door opening window lock gas smoke carbon_monoxide moisture safety heat running".split(" ")) {
    for (const entry of [{}, { hidden: true }, { entity_category: "diagnostic" }]) {
      const hass = home("switch.relay", ["binary_sensor.g", entry, "off", { device_class: cls }]);
      assert.equal(tapAction(hass, placed()).type, "info", cls);
      assert.equal(tapAction(hass, placed("other", { entity_id: "switch.relay" })).type, "info", `placed, ${cls}`);
    }
    const action = tapAction(home("switch.relay"), placed("other", { made_of: [["binary_sensor", cls, null]] }));
    assert.equal(action.type, "info", `disabled ${cls}`);
  }
  const plain = home("switch.plug", ["binary_sensor.m", {}, "off", { device_class: "problem" }]);
  assert.equal(tapAction(plain, placed()).type, "run");
});

test("a sensing kind never switches, whoever chose it", () => {
  for (const kind of ["motion", "presence", "door", "window", "camera", "environment"]) {
    for (const kind_default of [true, false]) {
      for (const id of ["switch.a", "light.a"]) {
        assert.notEqual(tapAction(home(id), placed(kind, { kind_default })).type, "run", `${kind} ${id}`);
      }
    }
  }
});

test("a light beside a switch or a fan goes by the kind the user chose, else the dialog", () => {
  const socket = home("switch.socket", "light.led");
  const chosen = (kind) => said(tapAction(socket, placed(kind, { kind_default: false })));
  assert.equal(chosen("light"), run("light.led"));
  assert.equal(chosen("other"), "dialog");
  assert.equal(chosen("media"), "dialog");
  assert.equal(said(tapAction(socket, placed("light", { kind_default: true }))), "dialog");
  // The fan is disabled: what's left may be its indicator.
  assert.equal(said(tapAction(home("light.display"), placed("light", { made_of: [["fan", null, null]] }))), "dialog");
  assert.deepEqual(faceEntities(socket, placed("light")), ["switch.socket", "light.led"]);
});

test("a hidden entity placed, or a device disabled since the plan came, isn't switched", () => {
  const hidden = home(["switch.source", { hidden: true }], "light.wrapper");
  assert.equal(said(tapAction(hidden, placed("light", { entity_id: "switch.source" }))), "info switch.source");
  const off = home("switch.a");
  off.devices.d.disabled_by = "user";
  assert.equal(said(tapAction(off, placed())), "dialog");
});

test("switch_as_x: the switch it stands for doesn't count against its light", () => {
  const hass = home(["switch.source", { hidden: true }], ["light.wrapper", { platform: "switch_as_x" }]);
  assert.equal(said(tapAction(hass, placed("light"))), run("light.wrapper"));
});

test("a light that is the device's main feature is switched, whatever is beside it", () => {
  const main = { main_light: "light.lamp" };
  for (const beside of ["switch.effect", "fan.ceiling", "light.segment"]) {
    const hass = home("light.lamp", beside);
    assert.equal(said(tapAction(hass, placed("light", main))), run("light.lamp"), beside);
    assert.equal(said(tapAction(hass, placed("other", main))), run("light.lamp"), beside);
  }
  // A plug's named LED isn't the main feature; a guard still wins; so does a chosen kind.
  assert.equal(tapAction(home("switch.socket", "light.led"), placed("light", { main_light: null })).type, "dialog");
  assert.notEqual(tapAction(home("light.lamp", "lock.a"), placed("light", main)).type, "run");
  assert.notEqual(tapAction(home("light.lamp", "switch.a"), placed("motion", main)).type, "run");
  const tv = home("light.lamp", ["media_player.tv", {}, "idle", { supported_features: 1 }]);
  assert.equal(said(tapAction(tv, placed("media", { ...main, kind_default: false }))), run("media_player.tv", "media_play_pause"));
  assert.equal(tapAction(home("switch.a"), placed("light", { main_light: "light.gone" })).entity_id, "switch.a");
});

test("a problem sensor leaves a smart plug switching", () => {
  const plug = home("switch.plug", ["binary_sensor.overheat", { entity_category: "diagnostic" }, "off", { device_class: "problem" }]);
  assert.equal(tapAction(plug, placed()).type, "run");
});

test("the user's choice of entity is worked, whatever the device is", () => {
  const hass = home("switch.opener", "lock.latch", ["binary_sensor.door", {}, "off", { device_class: "garage_door" }]);
  const tap = (value, more) => said(tapAction(hass, placed("door", { tap: value, ...more })));
  assert.equal(tap(undefined), "info binary_sensor.door");
  assert.equal(tap("switch.opener"), run("switch.opener"));
  assert.deepEqual(faceEntities(hass, placed("door", { tap: "switch.opener" })), ["switch.opener"]);
  assert.deepEqual(tappable(hass, placed()), ["switch.opener"]);
  assert.equal(guardedBy(hass, placed()), "a lock");
  assert.equal(guardedBy(home("switch.a", ["binary_sensor.d", {}, "off", { device_class: "garage_door" }]), placed()), "a garage door sensor");
  assert.equal(guardedBy(home("switch.a"), placed()), "");
});

test("a choice never runs anything outside what a tap may switch", () => {
  for (const domain of DOMAINS) {
    const hass = home(`${domain}.a`, "switch.b");
    const action = tapAction(hass, placed("other", { tap: `${domain}.a` }));
    if (Object.hasOwn(TAP_ACTIONS, domain) && domain !== "media_player") assert.equal(action.type, "run", domain);
    else assert.equal(action.type, "info", domain);
  }
});

test("a choice that can't be used now opens details, never the automatic one", () => {
  const info = (hass, tap) => {
    const action = tapAction(hass, placed("other", { tap }));
    assert.notEqual(action.type, "run", tap);
    return said(action);
  };
  // "info", on a plug the automatic rule would switch.
  assert.equal(info(home("switch.plug"), "info"), "info switch.plug");
  assert.equal(info(home("switch.left", "switch.right"), "info"), "dialog");
  // Removed, hidden, moved since, unavailable.
  assert.equal(info(home("switch.plug"), "switch.gone"), "info switch.plug");
  assert.equal(info(home("switch.plug", ["switch.hid", { hidden: true }]), "switch.hid"), "info switch.hid");
  assert.equal(info(home("switch.plug", ["switch.moved", { device_id: "e" }]), "switch.moved"), "info switch.moved");
  assert.equal(info(home("switch.plug", ["switch.off", {}, "unavailable"]), "switch.off"), "info switch.off");
  // The device itself disabled or gone still comes first.
  assert.equal(tapAction(home("switch.plug"), placed("other", { tap: "switch.plug", orphaned: true })).type, "dialog");
  // The one entity placed, without a device.
  const alone = home("switch.plug");
  assert.equal(said(tapAction(alone, { id: "p", entity_id: "switch.plug", tap: "switch.plug" })), run("switch.plug"));
});

const { tapParts } = await import(`${panel}/tap-choice.js`);

test("the bar offers automatic in words, details, and each thing a tap can work", () => {
  const hass = home(
    ["switch.socket", {}, "off", { friendly_name: "Gate Socket" }],
    ["media_player.tv", {}, "idle", { friendly_name: "Gate <TV>", supported_features: 1 }],
    ["media_player.mute", {}, "idle", { supported_features: 0 }],
    "lock.latch"
  );
  hass.devices.d.name = "Gate";
  const [[, select], [, hint]] = tapParts(hass, placed("other", { tap: "switch.socket" }));
  const options = [...select.matchAll(/<option value="([^"]*)"( selected)?>([^<]*)<\/option>/g)].map((m) => [m[1], m[3], Boolean(m[2])]);
  assert.deepEqual(options, [
    ["", "Automatic (shows details)", false],
    ["info", "Shows details", false],
    ["switch.socket", "Switches Socket", true],
    ["media_player.tv", "Plays or pauses &lt;TV&gt;", false],
  ]);
  assert.match(hint, /Automatic doesn&#39;t switch this: the device has a lock\./);
  const [[, gone], [, why]] = tapParts(hass, placed("other", { tap: "info", tap_lost: true }));
  assert.match(gone, /<option value="lost" selected>Chosen entity is gone<\/option>/);
  assert.equal(gone.match(/ selected/g).length, 1, "so that Shows details is a change");
  assert.match(why, /can&#39;t be used any more, so a tap shows details or all of the device&#39;s entities/);
  assert.match(tapParts(home("switch.plug"), placed())[0][1], /Automatic \(switches switch\.plug\)/);
  assert.equal(tapParts(home("switch.plug"), placed())[1][1], "");
  for (const gone of [{ orphaned: true }, { disabled: true }]) assert.equal(tapParts(hass, placed("other", gone))[0][1], "");
});
