/**
 * The two things the Bermuda guide changes elsewhere (#1109), both as the
 * signed-in admin, through Home Assistant's own API: Bermuda's device choice,
 * by its options flow, and turning on its distance sensors, in the entity
 * registry. Bermuda's entry and storage are never written directly.
 */
import { noneHtml } from "./bermuda-list.js";
import { errorText } from "./errors.js";
import { escape } from "./setup.js";

const FLOWS = "config/config_entries/options/flow";
const FIELD = "configured_devices";

const flowPath = (id) => `${FLOWS}/${encodeURIComponent(id)}`;

/** Why a call failed: `callApi` puts the server's words in `body`. */
export const reason = (err) => err?.body?.message || errorText(err);

const expect = (ok) => {
  if (!ok) throw new Error("Bermuda's options aren't in the form this page knows.");
};

/** Drop a flow left open. One that has already gone is no loss. */
export const abortFlow = (hass, id) => hass.callApi("DELETE", flowPath(id)).catch(() => {});

/**
 * Bermuda's "Select Devices" form: `{flowId, options, chosen}`, the choices
 * and what is ticked now, both as Home Assistant returns them. Throws, with
 * no flow left open, if the flow is shaped any other way.
 */
export async function openChooser(hass, entryId) {
  const start = await hass.callApi("POST", FLOWS, { handler: entryId });
  const flowId = start?.flow_id;
  try {
    const menu = start?.menu_options;
    expect(start?.type === "menu" && (Array.isArray(menu) ? menu.includes("selectdevices") : menu && "selectdevices" in menu));
    const form = await hass.callApi("POST", flowPath(flowId), { next_step_id: "selectdevices" });
    expect(form?.type === "form" && form.step_id === "selectdevices");
    // Another field would be sent back empty, so only the one known is safe.
    expect(Array.isArray(form.data_schema) && form.data_schema.length === 1);
    const field = form.data_schema[0];
    const select = field.selector?.select;
    expect(field.name === FIELD && select?.multiple && Array.isArray(select.options));
    const options = select.options.map((o) => (typeof o === "string" ? { value: o, label: o } : o));
    expect(options.every((o) => typeof o?.value === "string" && typeof o.label === "string"));
    const saved = field.default ?? field.description?.suggested_value;
    expect(Array.isArray(saved));
    // Every saved device must be one of the choices, or saving would drop it.
    const chosen = saved.map((address) => {
      const match = options.find((o) => o.value.toLowerCase() === String(address).toLowerCase());
      expect(match);
      return match.value;
    });
    return { flowId, options, chosen };
  } catch (err) {
    if (flowId) await abortFlow(hass, flowId);
    throw err;
  }
}

/** Save the choice, which makes Bermuda restart. The flow ends either way. */
export async function saveChooser(hass, chooser, ticks) {
  try {
    const done = await hass.callApi("POST", flowPath(chooser.flowId), { [FIELD]: ticks });
    expect(done?.type === "create_entry");
  } catch (err) {
    await abortFlow(hass, chooser.flowId);
    throw err;
  }
}

/** "[AA:BB] Name" as a name, with the address under it. */
const optionParts = (label) => {
  const [, address, name] = /^\[([^\]]*)\]\s*(.*)$/.exec(label) ?? [];
  return address === undefined ? [label, ""] : [name || address, name ? address : ""];
};

/** The plain list of choices, as Bermuda labels them. */
const plainRows = ({ options, chosen }, ticks, filter) => {
  const first = [...options].sort((a, b) => chosen.includes(b.value) - chosen.includes(a.value));
  const rows = first.map((o) => {
    const [name, address] = optionParts(o.label);
    return `<label class="check carried"${matches(o.label, filter) ? "" : " hidden"} data-label="${escape(o.label)}"><input type="checkbox" data-choice="${escape(o.value)}" data-key="choice-${escape(o.value)}"${ticks.includes(o.value) ? " checked" : ""}>
      <span>${escape(name)} <small class="hint">${escape(address)}</small></span></label>`;
  });
  const any = !options.length || options.some((o) => matches(o.label, filter));
  return rows.length ? rows.join("") + noneHtml(any, true) : "";
};

/**
 * The choosing view: `list`, or Bermuda's own labels with those ticked when it
 * opened first. `help` follows them, and `sort` sits by the search.
 */
export function chooserHtml(chooser, ticks, filter, list, help, sort = "") {
  const rows = list ?? plainRows(chooser, ticks, filter);
  return `<p>Tick the devices Bermuda should follow, then save. Bermuda restarts.</p>
    <div class="choose-bar">
      <input type="search" data-filter data-key="filter" aria-label="Search devices" placeholder="Search ${chooser.options.length} devices" value="${escape(filter)}">
      ${sort}
      <ha-button data-save data-key="save">Save</ha-button>
      <ha-button appearance="plain" data-cancel data-key="cancel">Cancel</ha-button>
    </div>
    <div class="choices">${rows || "<p>Bermuda offers nothing to choose yet.</p>"}</div>
    <p class="hint">${escape(help)}</p>`;
}

/** Whether a choice's label fits what was typed. */
export const matches = (label, filter) => label.toLowerCase().includes(filter.trim().toLowerCase());

/** The off sensors this page may turn on: Bermuda's own default, nobody's choice. */
export const enableable = (data) =>
  data.distances.devices.flatMap((d) => d.off.filter((s) => s.disabled_by === "integration"));

/**
 * Turn on the `listed` sensors that `now` still shows as off by default, so one
 * turned off by hand since they were listed stays off. Returns how many went
 * on, the failures and how long until Home Assistant reloads Bermuda.
 */
export async function enableSensors(hass, listed, now) {
  const still = new Set(enableable(now).map((s) => s.entity_id));
  const result = { on: 0, failed: [], delay: 0 };
  for (const sensor of listed.filter((s) => still.has(s.entity_id))) {
    try {
      const reply = await hass.callWS({
        type: "config/entity_registry/update",
        entity_id: sensor.entity_id,
        disabled_by: null,
      });
      result.on++;
      result.delay = Math.max(result.delay, reply?.reload_delay ?? 0);
    } catch (err) {
      result.failed.push(`${sensor.name} (${errorText(err)})`);
    }
  }
  return result;
}

const count = (n) => `${n} ${n === 1 ? "sensor" : "sensors"}`;

/** What happened, in words. */
export function enabledText({ on, failed, delay }) {
  const parts = [];
  if (on) {
    parts.push(
      `Turned on ${count(on)}. ${delay ? `Home Assistant reloads Bermuda in about ${delay} seconds: wait, then press Check again.` : "Press Check again in a minute."}`
    );
  }
  if (failed.length) parts.push(`Couldn't turn on: ${failed.join(", ")}. Try again, or open the device's page.`);
  return parts.join(" ") || "There was nothing left to turn on.";
}
