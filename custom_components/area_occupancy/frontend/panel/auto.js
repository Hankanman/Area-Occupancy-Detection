/** Auto setup (#712): rooms and sensors worth adding, nothing written until accepted. */
import { escape, sheetStyle } from "./setup.js";

/** What the sheet would do for the ticked proposals. */
export const chosen = (found, ticked) => ({
  areas: found.new_areas
    .filter((a) => ticked.areas.has(a.area_id))
    .map((a) => ({ area_id: a.area_id, purpose: ticked.purposes[a.area_id] ?? a.purpose, sensors: a.sensors })),
  additions: found.additions.filter((a) => ticked.additions.has(a.entity_id)),
});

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
          <ha-button data-save disabled>Add selected</ha-button>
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
    this._ticked = {
      areas: new Set(found.new_areas.map((a) => a.area_id)),
      additions: new Set(found.additions.map((a) => a.entity_id)),
      purposes: {},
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

  _render() {
    const { new_areas: rooms, additions, skipped } = this._found;
    const body = this.shadowRoot.querySelector(".body");
    const scroll = body.scrollTop;
    const reason = (a) =>
      a.reason === "name" ? `Its name fits ${a.area_name}` : `In the ${a.area_name} area in Home Assistant`;
    const roomHtml = rooms
      .map((a) => {
        const sensors = Object.values(a.sensors).flat().map((id) => this._name(id));
        const options = this._purposes
          .map((p) => `<option value="${escape(p.value)}"${p.value === (this._ticked.purposes[a.area_id] ?? a.purpose) ? " selected" : ""}>${escape(p.label)}</option>`)
          .join("");
        return `<section class="person">
          <label class="check"><input type="checkbox" data-area="${escape(a.area_id)}"${this._ticked.areas.has(a.area_id) ? " checked" : ""}>
            <strong>${escape(a.name)}</strong></label>
          <select aria-label="Purpose of ${escape(a.name)}" data-purpose="${escape(a.area_id)}">${options}</select>
          <small class="hint">${escape(sensors.join(", "))}</small>
        </section>`;
      })
      .join("");
    const addHtml = additions
      .map(
        (a) => `<label class="check"><input type="checkbox" data-add="${escape(a.entity_id)}"${this._ticked.additions.has(a.entity_id) ? " checked" : ""}>
          <span>${escape(this._name(a.entity_id))} → ${escape(a.area_name)} (${escape(a.label.toLowerCase())})
          <small class="hint">${escape(reason(a))}</small></span></label>`
      )
      .join("");
    const none = !rooms.length && !additions.length;
    body.innerHTML = `
      ${none ? `<p>Nothing to add: every area with a motion or presence sensor is already set up.</p>` : ""}
      ${rooms.length ? `<h3>Rooms to set up</h3>${roomHtml}` : ""}
      ${additions.length ? `<h3>Sensors that look like they belong</h3>${addHtml}` : ""}
      ${skipped.length ? `<p class="hint">Left out, with no motion or presence sensor: ${escape(skipped.join(", "))}.</p>` : ""}`;
    body.scrollTop = scroll;
    this.shadowRoot.querySelector("[data-save]").toggleAttribute("disabled", none);
  }

  _onChange(event) {
    const el = event.target;
    const { area, add, purpose } = el.dataset;
    const flip = (set, key) => (el.checked ? set.add(key) : set.delete(key));
    if (area) flip(this._ticked.areas, area);
    else if (add) flip(this._ticked.additions, add);
    else if (purpose) this._ticked.purposes[purpose] = el.value;
  }

  _onClick(event) {
    if (event.target.closest("[data-close]")) return this._emit("setup-close");
    if (!event.target.closest("[data-save]") || this._busy || !this._found) return undefined;
    const plan = chosen(this._found, this._ticked);
    if (!plan.areas.length && !plan.additions.length) return this._emit("setup-close");
    this._busy = true;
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
