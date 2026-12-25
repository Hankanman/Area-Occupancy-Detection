/** People, sleep sensors, the sleep window, away mode and carried devices (#712), admins only. */
import { GUIDE_BUTTON } from "./placement-edit.js";
import { escape, sheetStyle } from "./setup.js";

const NEW_PERSON = {
  person_entity: "",
  sleep_sensors: [],
  sleep_area_id: "",
  confidence_threshold: 75,
  device_tracker: "",
};

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** Only what changed, as the save command takes it. */
export const changedHouse = (before, draft) => {
  // Ticks have no order: unticking and ticking again changes nothing.
  const value = (from, key) => (key === "carried_devices" ? [...(from[key] ?? [])].sort() : from[key]);
  return Object.fromEntries(
    ["sleep_start", "sleep_end", "away_mode_entity", "people", "carried_devices"]
      .filter((key) => !same(value(before, key), value(draft, key)))
      .map((key) => [key, draft[key]])
  );
};

/** The carried-devices checklist, or nothing without a device to list. */
export const carriedHtml = (devices = [], ticked = [], areas = [], name = (id) => id) => {
  if (!devices.length) return "";
  const rows = devices.map((d) => {
    const where = {
      present: areas.find((a) => a.value === d.area_id)?.label ?? "Not found",
      sensor_off: "Area sensor is turned off in Home Assistant",
      missing: "Missing: Bermuda no longer lists it",
    }[d.status];
    // While Bermuda is starting there is nothing to say about where it is.
    const detail = [d.people.map(name).join(", "), where].filter(Boolean).join(" · ");
    return `<label class="check carried"><input type="checkbox" data-carried="${escape(d.device_id)}"${ticked.includes(d.device_id) ? " checked" : ""}>
      <span>${escape(d.name || "Unknown device")}${detail ? ` <small class="hint">${escape(detail)}</small>` : ""}</span></label>`;
  });
  return `<p class="hint">Tick what people carry, not pets, keys left at home or appliances.</p>
    ${rows.join("")}`;
};

/** Tick or untick one device. */
export const tickCarried = (ticked, id, on) => [...ticked.filter((other) => other !== id), ...(on ? [id] : [])];

/** A sheet over the page with what applies to the whole home. */
class HouseSetup extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.adoptedStyleSheets = [sheetStyle];
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="house-title" tabindex="-1">
        <h2 id="house-title">People and house settings</h2>
        <div class="body"><ha-spinner></ha-spinner></div>
        <p class="error" role="alert" hidden></p>
        <div class="actions">
          <ha-button appearance="plain" data-close>Cancel</ha-button>
          <ha-button data-save disabled>Save</ha-button>
        </div>
      </div>`;
    this.shadowRoot.addEventListener("click", (e) => this._onClick(e));
    this.shadowRoot.addEventListener("change", (e) => this._onChange(e));
    this.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this._emit("setup-close");
    });
  }

  focusDialog() {
    this.shadowRoot.querySelector(".sheet").focus();
  }

  /** Show `setup` (from the house command), naming entities via `hass`. */
  open(setup, hass) {
    this._before = setup;
    this._hass = hass;
    this._draft = structuredClone({
      sleep_start: setup.sleep_start,
      sleep_end: setup.sleep_end,
      away_mode_entity: setup.away_mode_entity,
      people: setup.people,
      carried_devices: setup.carried_devices,
    });
    this._render();
    this.shadowRoot.querySelector("[data-save]").removeAttribute("disabled");
  }

  fail(message) {
    this._busy = false;
    const body = this.shadowRoot.querySelector(".body");
    body.inert = false;
    if (!this._before) body.textContent = "";
    const error = this.shadowRoot.querySelector(".error");
    error.textContent = message;
    error.hidden = false;
  }

  _name(entityId) {
    return this._hass.states[entityId]?.attributes?.friendly_name || entityId;
  }

  /** `<option>`s for entity ids, keeping a saved one that is missing now. */
  _options(ids, chosen, none) {
    const all = chosen && !ids.includes(chosen) ? [...ids, chosen] : ids;
    return [`<option value="">${escape(none)}</option>`]
      .concat(
        all
          .map((id) => [id, this._name(id)])
          .sort((a, b) => a[1].localeCompare(b[1]))
          .map(([id, text]) => `<option value="${escape(id)}"${id === chosen ? " selected" : ""}>${escape(text)}</option>`)
      )
      .join("");
  }

  _select(label, attrs, options) {
    return `<fieldset><legend>${escape(label)}</legend><select aria-label="${escape(label)}" ${attrs}>${options}</select></fieldset>`;
  }

  _person(person, index) {
    const { areas, candidates } = this._before;
    const at = (field) => `data-person="${index}" data-field="${field}"`;
    const chips = person.sleep_sensors
      .map(
        (id) => `<button type="button" class="chip" ${at("sleep_sensors")} data-remove="${escape(id)}"
          aria-label="Remove ${escape(this._name(id))}">${escape(this._name(id))} ✕</button>`
      )
      .join("");
    const rest = candidates.sleep_sensors.filter((id) => !person.sleep_sensors.includes(id));
    const rooms = areas
      .map((a) => `<option value="${escape(a.value)}"${a.value === person.sleep_area_id ? " selected" : ""}>${escape(a.label)}</option>`)
      .join("");
    return `<section class="person">
      ${this._select("Person", at("person_entity"), this._options(candidates.person_entity, person.person_entity, "Choose…"))}
      <fieldset><legend>Sleep sensors</legend><div class="chips">${chips}</div>
        <select aria-label="Add a sleep sensor" ${at("sleep_sensors")}>${this._options(rest, "", "Add…")}</select></fieldset>
      ${this._select("Sleeps in", at("sleep_area_id"), `<option value="">Choose…</option>${rooms}`)}
      <fieldset><legend>Asleep at or above (%)</legend>
        <input type="number" min="1" max="100" aria-label="Sleep confidence" ${at("confidence_threshold")}
          value="${Number(person.confidence_threshold)}"></fieldset>
      ${this._select("Phone or tracker (optional)", at("device_tracker"), this._options(candidates.device_tracker, person.device_tracker, "None"))}
      <ha-button appearance="plain" variant="danger" data-drop="${index}">Remove person</ha-button>
    </section>`;
  }

  _render() {
    const draft = this._draft;
    const body = this.shadowRoot.querySelector(".body");
    const scroll = body.scrollTop;
    const time = (label, key) =>
      `<fieldset><legend>${label}</legend><input type="time" step="1" aria-label="${label}" data-key="${key}" value="${escape(draft[key])}"></fieldset>`;
    body.innerHTML = `
      ${time("Sleep starts", "sleep_start")}
      ${time("Sleep ends", "sleep_end")}
      ${this._select(
        "Away mode",
        'data-key="away_mode_entity"',
        this._options(this._before.candidates.away_mode_entity, draft.away_mode_entity, "None")
      )}
      <h3>People</h3>
      ${draft.people.map((p, i) => this._person(p, i)).join("")}
      <ha-button appearance="plain" data-add-person>Add person</ha-button>
      <div class="carried-head"><h3>Carried devices</h3>${this._before.bermuda ? GUIDE_BUTTON : ""}</div>
      ${
        carriedHtml(this._before.devices, draft.carried_devices, this._before.areas, (id) => this._name(id)) ||
        `<p class="hint">Bermuda, a free integration, can say which room a phone, watch or tag is in.</p>`
      }`;
    body.scrollTop = scroll;
  }

  _onChange(event) {
    const el = event.target;
    const { key, person, field } = el.dataset;
    if (key) {
      this._draft[key] = el.value;
      return;
    }
    if (el.dataset.carried) {
      this._draft.carried_devices = tickCarried(this._draft.carried_devices, el.dataset.carried, el.checked);
      return;
    }
    if (person === undefined) return;
    const target = this._draft.people[Number(person)];
    if (field === "sleep_sensors") {
      if (!el.value) return;
      target.sleep_sensors = [...target.sleep_sensors, el.value];
      this._render();
      this.shadowRoot.querySelector(`select[data-person="${person}"][data-field="sleep_sensors"]`)?.focus();
    } else {
      target[field] = field === "confidence_threshold" ? Number(el.value) : el.value;
    }
  }

  _onClick(event) {
    const t = event.target;
    if (t.closest("[data-close]")) return this._emit("setup-close");
    if (!this._before || this._busy) return undefined;
    if (t.closest("[data-bermuda]")) {
      if (Object.keys(changedHouse(this._before, this._draft)).length) {
        return this.fail("Save or cancel your changes first.");
      }
      return this._emit("setup-bermuda");
    }
    const chip = t.closest("[data-remove]");
    const drop = t.closest("[data-drop]");
    if (chip) {
      const target = this._draft.people[Number(chip.dataset.person)];
      target.sleep_sensors = target.sleep_sensors.filter((id) => id !== chip.dataset.remove);
    } else if (drop) {
      this._draft.people.splice(Number(drop.dataset.drop), 1);
    } else if (t.closest("[data-add-person]")) {
      this._draft.people.push(structuredClone(NEW_PERSON));
    } else if (t.closest("[data-save]")) {
      const changes = changedHouse(this._before, this._draft);
      if (!Object.keys(changes).length) return this._emit("setup-close");
      this._busy = true;
      this.shadowRoot.querySelector(".error").hidden = true;
      this.shadowRoot.querySelector(".body").inert = true;
      return this._emit("setup-save", changes);
    } else {
      return undefined;
    }
    this._render();
    this.focusDialog();
    return undefined;
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail, bubbles: true, composed: true }));
  }
}

if (!customElements.get("aod-house-setup")) {
  customElements.define("aod-house-setup", HouseSetup);
}
