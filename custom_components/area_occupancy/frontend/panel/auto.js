/** Auto setup (#712): rooms and sensors worth adding, nothing written until accepted. */
import { escape, sheetStyle } from "./setup.js";

/** What the sheet would do for the ticked proposals. */
export const chosen = (found, ticked) => ({
  areas: found.new_areas
    .filter((a) => ticked.areas.has(a.area_id))
    .map((a) => ({ area_id: a.area_id, purpose: ticked.purposes[a.area_id] ?? a.purpose, sensors: keptSensors(a, ticked) }))
    // A room is tracked from its motion or presence sensors: without one, skip it.
    .filter((a) => a.sensors.motion_sensors?.length),
  additions: found.additions.filter((a) => ticked.additions.has(a.entity_id)),
});

/** A new room's sensors, by field, without the ones unticked (all, if none were touched). */
export const keptSensors = (area, ticked) => {
  const kept = ticked.sensors?.[area.area_id];
  return Object.fromEntries(
    Object.entries(area.sensors)
      .map(([field, ids]) => [field, kept ? ids.filter((id) => kept.has(id)) : ids])
      .filter(([, ids]) => ids.length)
  );
};

/** The pages to walk through: one per new room, then the sensors for existing rooms, then a review. */
export const pages = (found) => [
  ...found.new_areas.map((a) => ({ kind: "room", area_id: a.area_id })),
  ...(found.additions.length ? [{ kind: "additions" }] : []),
  { kind: "review" },
];

/** Existing rooms with sensors proposed for them, in the order found. */
export const additionsByArea = (additions) => {
  const byArea = new Map();
  for (const a of additions) {
    if (!byArea.has(a.area_id)) byArea.set(a.area_id, { name: a.area_name, items: [] });
    byArea.get(a.area_id).items.push(a);
  }
  return [...byArea.values()];
};

class AutoSetup extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.adoptedStyleSheets = [sheetStyle];
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="auto-title" tabindex="-1">
        <h2 id="auto-title">Auto setup</h2>
        <div class="body"><ha-spinner></ha-spinner></div>
        <p class="error" role="alert" hidden></p>
        <div class="actions">
          <ha-button appearance="plain" data-close>Cancel</ha-button>
          <ha-button appearance="plain" data-back hidden>Back</ha-button>
          <ha-button data-next hidden>Next</ha-button>
          <ha-button data-save hidden disabled>Add selected</ha-button>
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

  /** Show what `discover` found, naming entities via `hass`. */
  open(found, hass, purposes) {
    this._found = found;
    this._hass = hass;
    this._purposes = purposes;
    this._pages = pages(found);
    this._page = 0;
    this._ticked = {
      areas: new Set(found.new_areas.map((a) => a.area_id)),
      additions: new Set(found.additions.map((a) => a.entity_id)),
      purposes: {},
      sensors: {},
    };
    this._render();
  }

  fail(message) {
    this._busy = false;
    this.shadowRoot.querySelector(".body").inert = false;
    if (!this._found) this.shadowRoot.querySelector(".body").textContent = "";
    const error = this.shadowRoot.querySelector(".error");
    error.textContent = message;
    error.hidden = false;
  }

  _name(id) {
    return this._hass.states[id]?.attributes?.friendly_name || id;
  }

  _roomPage(a, position, total) {
    const sensors = Object.values(a.sensors).flat();
    const kept = keptSensors(a, this._ticked);
    const hasMotion = Boolean(kept.motion_sensors?.length);
    const purpose = this._ticked.purposes[a.area_id] ?? a.purpose;
    const options = this._purposes
      .map((p) => `<option value="${escape(p.value)}"${p.value === purpose ? " selected" : ""}>${escape(p.label)}</option>`)
      .join("");
    return `
      <p class="hint">Room ${position} of ${total}</p>
      <h3>${escape(a.name)}</h3>
      <p>Area Occupancy Detection will start tracking this room from these sensors.</p>
      <label class="check"><input type="checkbox" data-area="${escape(a.area_id)}"${this._ticked.areas.has(a.area_id) ? " checked" : ""}>
        <strong>Set up ${escape(a.name)}</strong></label>
      <fieldset><legend>What is this room for?</legend>
        <select aria-label="What ${escape(a.name)} is for" data-purpose="${escape(a.area_id)}">${options}</select></fieldset>
      <fieldset><legend>Sensors it will use</legend>
        ${sensors
          .map((id) => {
            const on = Object.values(kept).some((ids) => ids.includes(id));
            return `<label class="check"><input type="checkbox" data-sensor-area="${escape(a.area_id)}" data-sensor="${escape(id)}"${on ? " checked" : ""}>
              <span>${escape(this._name(id))}</span></label>`;
          })
          .join("")}
        ${hasMotion ? "" : `<p class="hint">Keep at least one motion or presence sensor, or this room is skipped.</p>`}</fieldset>`;
  }

  _additionsPage() {
    const reason = (a) =>
      a.reason === "name" ? `Its name fits ${a.area_name}` : `In the ${a.area_name} area in Home Assistant`;
    const groups = additionsByArea(this._found.additions)
      .map(
        (g) => `<fieldset><legend>Add to ${escape(g.name)}</legend>${g.items
          .map(
            (a) => `<label class="check"><input type="checkbox" data-add="${escape(a.entity_id)}"${this._ticked.additions.has(a.entity_id) ? " checked" : ""}>
              <span>${escape(this._name(a.entity_id))} <small class="hint">as ${escape(a.label.toLowerCase())}. ${escape(reason(a))}</small></span></label>`
          )
          .join("")}</fieldset>`
      )
      .join("");
    return `
      <h3>Sensors for rooms you already have</h3>
      <p>These sensors look like they belong in rooms that are already set up. Untick any that don't.</p>
      ${groups}`;
  }

  _reviewPage() {
    const plan = chosen(this._found, this._ticked);
    const rooms = plan.areas.map((a) => {
      const label = this._purposes.find((p) => p.value === a.purpose)?.label ?? a.purpose;
      const names = Object.values(a.sensors).flat().map((id) => this._name(id));
      return `<li><strong>${escape(this._roomName(a.area_id))}</strong> (${escape(label)}): ${escape(names.join(", "))}</li>`;
    });
    const added = plan.additions.map(
      (a) => `<li>${escape(this._name(a.entity_id))} to <strong>${escape(a.area_name)}</strong> as ${escape(a.label.toLowerCase())}</li>`
    );
    this._empty = !rooms.length && !added.length;
    return `
      <h3>Review</h3>
      ${
        this._empty
          ? `<p>Nothing is selected, so nothing will change.</p>`
          : this._tried
          ? `<p>This is what you chose. A save was attempted and failed, so some of it may already have been added.</p>`
          : `<p>This is everything that will be added. Nothing has been changed yet.</p>`
      }
      ${rooms.length ? `<fieldset><legend>Rooms to set up</legend><ul class="plain">${rooms.join("")}</ul></fieldset>` : ""}
      ${added.length ? `<fieldset><legend>Sensors to add to existing rooms</legend><ul class="plain">${added.join("")}</ul></fieldset>` : ""}`;
  }

  _roomName(areaId) {
    return this._found.new_areas.find((a) => a.area_id === areaId)?.name ?? areaId;
  }

  _render() {
    const { new_areas: rooms, additions, skipped } = this._found;
    const body = this.shadowRoot.querySelector(".body");
    const scroll = body.scrollTop;
    const set = (selector, on) => this.shadowRoot.querySelector(selector).toggleAttribute("hidden", !on);
    if (!rooms.length && !additions.length) {
      body.innerHTML = `<p>Nothing to add: every area with a motion or presence sensor is already set up.</p>
        ${skipped.length ? `<p class="hint">Left out, with no motion or presence sensor: ${escape(skipped.join(", "))}.</p>` : ""}`;
      return;
    }
    const page = this._pages[this._page];
    const last = page.kind === "review";
    let html;
    if (page.kind === "room") {
      const a = rooms.find((r) => r.area_id === page.area_id);
      html = this._roomPage(a, this._page + 1, rooms.length);
    } else if (page.kind === "additions") {
      html = this._additionsPage();
    } else {
      html = this._reviewPage();
    }
    body.innerHTML = html + (last && skipped.length ? `<p class="hint">Left out, with no motion or presence sensor: ${escape(skipped.join(", "))}.</p>` : "");
    set("[data-back]", this._page > 0);
    set("[data-next]", !last);
    set("[data-save]", last);
    this.shadowRoot.querySelector("[data-save]").toggleAttribute("disabled", Boolean(last && this._empty));
    body.scrollTop = scroll;
  }

  _onChange(event) {
    const el = event.target;
    const { area, add, purpose, sensor, sensorArea } = el.dataset;
    const flip = (set, key) => (el.checked ? set.add(key) : set.delete(key));
    if (sensor) {
      const room = this._found.new_areas.find((a) => a.area_id === sensorArea);
      const kept = this._ticked.sensors[sensorArea] ?? new Set(Object.values(room.sensors).flat());
      this._ticked.sensors[sensorArea] = kept;
      flip(kept, sensor);
      this._render();
      // The page is drawn afresh: without the focus back, Escape isn't heard.
      this.shadowRoot.querySelector(`[data-sensor="${CSS.escape(sensor)}"][data-sensor-area="${CSS.escape(sensorArea)}"]`)?.focus();
    } else if (area) flip(this._ticked.areas, area);
    else if (add) flip(this._ticked.additions, add);
    else if (purpose) this._ticked.purposes[purpose] = el.value;
  }

  _go(step) {
    this._page = Math.min(Math.max(this._page + step, 0), this._pages.length - 1);
    this.shadowRoot.querySelector(".body").scrollTop = 0;
    this._render();
    this.shadowRoot.querySelector(".sheet").focus();
  }

  _onClick(event) {
    if (event.target.closest("[data-close]")) return this._emit("setup-close");
    if (this._busy || !this._found) return undefined;
    if (event.target.closest("[data-next]")) return this._go(1);
    if (event.target.closest("[data-back]")) return this._go(-1);
    if (!event.target.closest("[data-save]")) return undefined;
    const plan = chosen(this._found, this._ticked);
    if (!plan.areas.length && !plan.additions.length) return this._emit("setup-close");
    this._busy = true;
    this._tried = true;
    this.shadowRoot.querySelector(".error").hidden = true;
    this.shadowRoot.querySelector(".body").inert = true;
    return this._emit("setup-save", plan);
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail, bubbles: true, composed: true }));
  }
}

if (!customElements.get("aod-auto-setup")) {
  customElements.define("aod-auto-setup", AutoSetup);
}
