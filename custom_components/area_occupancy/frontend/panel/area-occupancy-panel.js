/*!
 * Area Occupancy — the Occupancy page (#712)
 * ------------------------------------------
 * A sidebar panel registered by the integration (panel.py). Plain ES
 * modules: no build step, no dependencies. It reuses Home Assistant's own
 * elements (app bar, tabs, cards, labels, icons) and theme variables, and
 * styles only what HA has no element for (see STYLE_GUIDE.md).
 *
 * Data comes from the `area_occupancy/overview` websocket subscription: one
 * snapshot straight away, then one on every coordinator refresh.
 */

import { panelStyles } from "./styles.js";

const OVERVIEW = "area_occupancy/overview";

// Icons for drivers whose entity isn't in hass.states (yet).
const TYPE_ICONS = {
  motion: "mdi:motion-sensor",
  media: "mdi:television",
  appliance: "mdi:power-plug",
  door: "mdi:door",
  window: "mdi:window-closed-variant",
  cover: "mdi:window-shutter",
  lock: "mdi:lock",
  sleep: "mdi:bed",
  button: "mdi:gesture-tap-button",
  power: "mdi:flash",
  wifi_clients: "mdi:wifi",
};

const escape = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

const percent = (value) => Math.round((Number(value) || 0) * 100);

const typeLabel = (inputType) =>
  String(inputType || "sensor")
    .replace(/_/g, " ")
    .replace(/^./, (c) => c.toUpperCase());

class AreaOccupancyPanel extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" }).adoptedStyleSheets = panelStyles;
    this._hass = null;
    this._narrow = false;
    this._data = null;
    this._error = null;
    this._unsubscribe = null;
    this._subscribing = false;
    this._renderFrame();
  }

  // --- Properties Home Assistant sets ---

  set hass(hass) {
    this._hass = hass;
    if (this.isConnected) this._subscribe();
    this._updateLiveProperties();
  }

  get hass() {
    return this._hass;
  }

  set narrow(value) {
    this._narrow = Boolean(value);
    this.toggleAttribute("narrow", this._narrow);
    this._appBar?.toggleAttribute("narrow", this._narrow);
  }

  get narrow() {
    return this._narrow;
  }

  set panel(_value) {}

  set route(_value) {}

  connectedCallback() {
    this._subscribe();
  }

  disconnectedCallback() {
    const unsubscribe = this._unsubscribe;
    this._unsubscribe = null;
    if (unsubscribe) {
      Promise.resolve(unsubscribe()).catch(() => {});
    }
  }

  // --- Data ---

  async _subscribe() {
    if (!this._hass || this._unsubscribe || this._subscribing) return;
    this._subscribing = true;
    try {
      this._unsubscribe = await this._hass.connection.subscribeMessage(
        (data) => {
          this._data = data;
          this._error = data.error || null;
          this._renderContent();
        },
        { type: OVERVIEW }
      );
    } catch (err) {
      this._error = err?.message || err?.code || String(err);
      this._renderContent();
    } finally {
      this._subscribing = false;
    }
  }

  // --- Rendering ---

  _renderFrame() {
    this.shadowRoot.innerHTML = `
      <ha-top-app-bar-fixed>
        <div slot="title">Occupancy</div>
        <ha-tab-group slot="subRow">
          <ha-tab-group-tab slot="nav" panel="overview" active>Overview</ha-tab-group-tab>
        </ha-tab-group>
        <div class="content"></div>
      </ha-top-app-bar-fixed>`;
    this._appBar = this.shadowRoot.querySelector("ha-top-app-bar-fixed");
    this._content = this.shadowRoot.querySelector(".content");
    this._content.addEventListener("click", (event) => this._onClick(event));
    this._renderContent();
  }

  _renderContent() {
    const content = this._content;
    if (!content) return;
    if (this._error && !this._data?.areas?.length) {
      content.innerHTML = `
        <ha-alert alert-type="error" title="Could not load occupancy">
          ${escape(this._error)}
        </ha-alert>`;
      return;
    }
    if (!this._data) {
      content.innerHTML = `
        <div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>`;
      return;
    }
    const areas = this._data.areas || [];
    if (!areas.length) {
      content.innerHTML = `
        <div class="empty">
          <ha-icon icon="mdi:home-search-outline"></ha-icon>
          <h3 class="empty-title">No areas yet</h3>
          <p>Add an area in the integration's settings to see it here.</p>
        </div>`;
      return;
    }
    content.innerHTML = `
      <section class="section">
        <h2 class="section-title">Areas</h2>
        <p class="section-intro">How likely each area is to be occupied right now, and what is driving it.</p>
        <div class="cards">${areas.map((area) => this._areaCard(area)).join("")}</div>
      </section>`;
    this._updateLiveProperties();
  }

  _areaCard(area) {
    const probability = percent(area.probability);
    const threshold = percent(area.threshold);
    const occupied = Boolean(area.occupied);
    const status = occupied
      ? `<ha-label class="status occupied" dense><ha-icon slot="icon" icon="mdi:account"></ha-icon>Occupied</ha-label>`
      : `<ha-label class="status" dense><ha-icon slot="icon" icon="mdi:account-off-outline"></ha-icon>Clear</ha-label>`;
    const held = area.held
      ? `<ha-label class="status" dense><ha-icon slot="icon" icon="mdi:door-closed-lock"></ha-icon>Wasp in Box</ha-label>`
      : "";
    const drivers = (area.drivers || []).length
      ? `<ul class="drivers">${area.drivers.map((d) => this._driverRow(d)).join("")}</ul>`
      : `<p class="caption">Nothing is reporting presence right now.</p>`;
    const header = area.occupancy_entity_id
      ? `<h1 class="card-header" data-entity="${escape(area.occupancy_entity_id)}" role="button" tabindex="0">${escape(area.area_name)}</h1>`
      : `<h1 class="card-header">${escape(area.area_name)}</h1>`;
    return `
      <ha-card>
        ${header}
        <div class="card-content">
          <div class="summary">
            <div class="probability-value">${probability}<span class="unit">%</span></div>
            <span>${held}${status}</span>
          </div>
          <div class="meter${occupied ? " occupied" : ""}" role="meter"
               aria-label="Occupancy probability" aria-valuemin="0" aria-valuemax="100"
               aria-valuenow="${probability}"
               style="--value: ${Number(area.probability) || 0}; --threshold: ${Number(area.threshold) || 0}">
            <div class="meter-fill"></div>
            <div class="meter-threshold"></div>
          </div>
          <div class="meter-scale"><span>0%</span><span>Threshold ${threshold}%</span><span>100%</span></div>
          <p class="caption">Learned baseline ${percent(area.prior)}% for this time of week.</p>
          ${drivers}
        </div>
      </ha-card>`;
  }

  _driverRow(driver) {
    const evidence = Number(driver.evidence) || 0;
    const state = driver.decaying ? `fading, ${percent(evidence)}%` : "active";
    return `
      <li class="driver${driver.decaying ? "" : " active"}" data-entity="${escape(driver.entity_id)}">
        <ha-state-icon class="driver-icon" data-entity="${escape(driver.entity_id)}"
          data-fallback="${TYPE_ICONS[driver.input_type] || "mdi:eye"}"></ha-state-icon>
        <div class="driver-text">
          <div class="driver-name">${escape(driver.name)}</div>
          <div class="driver-type">${escape(typeLabel(driver.input_type))} · ${state}</div>
        </div>
        <div class="driver-evidence">
          <div class="meter" style="--value: ${evidence}"><div class="meter-fill"></div></div>
        </div>
      </li>`;
  }

  /** Set the object properties HA's elements read (never attributes). */
  _updateLiveProperties() {
    if (!this._hass || !this._content) return;
    for (const icon of this._content.querySelectorAll("ha-state-icon[data-entity]")) {
      const stateObj = this._hass.states[icon.dataset.entity];
      if (stateObj) {
        // The entity's own icon (domain, device class, state); an icon
        // attribute would override it.
        icon.removeAttribute("icon");
        icon.stateObj = stateObj;
      } else {
        icon.setAttribute("icon", icon.dataset.fallback);
      }
    }
  }

  // --- Interaction ---

  _onClick(event) {
    const target = event.target.closest("[data-entity]");
    if (!target || target.tagName === "HA-STATE-ICON") {
      const row = event.target.closest("li[data-entity]");
      if (!row) return;
      this._moreInfo(row.dataset.entity);
      return;
    }
    this._moreInfo(target.dataset.entity);
  }

  _moreInfo(entityId) {
    this.dispatchEvent(
      new CustomEvent("hass-more-info", {
        detail: { entityId },
        bubbles: true,
        composed: true,
      })
    );
  }
}

if (!customElements.get("area-occupancy-panel")) {
  customElements.define("area-occupancy-panel", AreaOccupancyPanel);
}
