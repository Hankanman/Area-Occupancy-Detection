/*!
 * Area Occupancy — the Occupancy page (#712)
 * ------------------------------------------
 * A sidebar panel registered by the integration (panel.py). Plain ES
 * modules: no build step, no dependencies. It reuses Home Assistant's own
 * elements (app bar, tabs, cards, labels, icons) and theme variables, and
 * styles only what HA has no element for (see STYLE_GUIDE.md).
 *
 * Tabs:
 *   Overview  every area, live (`area_occupancy/overview` subscription:
 *             a snapshot now, then one on every coordinator refresh).
 *   Area      one area in detail (`area_occupancy/area`): its typical week,
 *             each sensor's learned figures, decay and neighbours. Fetched
 *             when shown, then again on overview updates, at most every
 *             AREA_REFRESH_MS.
 */

import { panelStyles } from "./styles.js";

const OVERVIEW = "area_occupancy/overview";
const AREA = "area_occupancy/area";
const AREA_REFRESH_MS = 15000;

// Icons for sensors whose entity isn't in hass.states (yet).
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

// Localised short weekday names, Monday first (AOD's day 0 is Monday).
const DAYS = (() => {
  const format = new Intl.DateTimeFormat(navigator.language || "en", {
    weekday: "short",
  });
  return Array.from({ length: 7 }, (_, d) =>
    format.format(new Date(Date.UTC(2024, 0, 1 + d)))
  );
})();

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

const duration = (seconds) => {
  const s = Math.round(Number(seconds) || 0);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  const rest = s % 60;
  return rest ? `${m} min ${rest} s` : `${m} min`;
};

const number = (value) => {
  const n = Number(value);
  if (!Number.isFinite(n)) return "–";
  return Math.abs(n) >= 100 ? n.toFixed(0) : n.toFixed(1);
};

class AreaOccupancyPanel extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" }).adoptedStyleSheets = panelStyles;
    this._hass = null;
    this._narrow = false;
    this._tab = "overview";
    this._data = null;
    this._error = null;
    this._unsubscribe = null;
    this._subscribing = false;
    this._areaName = null;
    this._detail = null;
    this._detailError = null;
    this._detailFetchedAt = 0;
    this._detailLoading = false;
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
        (data) => this._onOverview(data),
        { type: OVERVIEW }
      );
    } catch (err) {
      this._error = err?.message || err?.code || String(err);
      this._renderContent();
    } finally {
      this._subscribing = false;
    }
  }

  _onOverview(data) {
    this._data = data;
    this._error = data.error || null;
    const names = (data.areas || []).map((a) => a.area_name);
    if (!names.includes(this._areaName)) this._areaName = names[0] ?? null;
    if (this._tab === "area") {
      this._fetchArea();
    } else {
      this._renderContent();
    }
  }

  async _fetchArea(force = false) {
    if (!this._hass || !this._areaName || this._detailLoading) return;
    const fresh = Date.now() - this._detailFetchedAt < AREA_REFRESH_MS;
    if (!force && fresh && this._detail?.area_name === this._areaName) return;
    this._detailLoading = true;
    const requested = this._areaName;
    try {
      const detail = await this._hass.callWS({ type: AREA, area_name: requested });
      if (requested !== this._areaName) return;
      this._detail = detail;
      this._detailError = null;
      this._detailFetchedAt = Date.now();
    } catch (err) {
      if (requested !== this._areaName) return;
      this._detailError = err?.message || err?.code || String(err);
    } finally {
      this._detailLoading = false;
    }
    if (this._tab === "area") this._renderContent();
  }

  // --- Rendering ---

  _renderFrame() {
    this.shadowRoot.innerHTML = `
      <ha-top-app-bar-fixed>
        <div slot="title">Occupancy</div>
        <ha-tab-group slot="subRow" class="page-tabs">
          <ha-tab-group-tab slot="nav" panel="overview" active>Overview</ha-tab-group-tab>
          <ha-tab-group-tab slot="nav" panel="area">Area</ha-tab-group-tab>
        </ha-tab-group>
        <div class="content"></div>
      </ha-top-app-bar-fixed>`;
    this._appBar = this.shadowRoot.querySelector("ha-top-app-bar-fixed");
    this._pageTabs = this.shadowRoot.querySelector(".page-tabs");
    this._content = this.shadowRoot.querySelector(".content");
    this._pageTabs.addEventListener("wa-tab-show", (event) =>
      this._showTab(event.detail?.name)
    );
    this._content.addEventListener("click", (event) => this._onClick(event));
    this._content.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") this._onClick(event);
    });
    this._content.addEventListener("wa-tab-show", (event) => {
      if (!event.target.classList.contains("area-picker")) return;
      this._selectArea(event.detail?.name);
    });
    this._renderContent();
  }

  _showTab(name) {
    if (!name || name === this._tab) return;
    this._tab = name;
    for (const tab of this._pageTabs.querySelectorAll("ha-tab-group-tab")) {
      tab.toggleAttribute("active", tab.getAttribute("panel") === name);
    }
    this._renderContent();
    if (name === "area") this._fetchArea(true);
  }

  _selectArea(name) {
    if (!name || name === this._areaName) return;
    this._areaName = name;
    this._detail = null;
    this._detailError = null;
    this._renderContent();
    this._fetchArea(true);
  }

  _renderContent() {
    const content = this._content;
    if (!content) return;
    content.innerHTML =
      this._renderNotice() ??
      (this._tab === "area" ? this._renderArea() : this._renderOverview());
    this._updateLiveProperties();
  }

  /** Error, loading or empty states shared by every tab, else null. */
  _renderNotice() {
    if (this._error && !this._data?.areas?.length) {
      return `
        <ha-alert alert-type="error" title="Could not load occupancy">
          ${escape(this._error)}
        </ha-alert>`;
    }
    if (!this._data) {
      return `<div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>`;
    }
    if (!(this._data.areas || []).length) {
      return `
        <div class="empty">
          <ha-icon icon="mdi:home-search-outline"></ha-icon>
          <h3 class="empty-title">No areas yet</h3>
          <p>Add an area in the integration's settings to see it here.</p>
        </div>`;
    }
    return null;
  }

  // --- Overview tab ---

  _renderOverview() {
    const areas = this._data.areas;
    return `
      <section class="section">
        <h2 class="section-title">Areas</h2>
        <p class="section-intro">How likely each area is to be occupied right now, and what is driving it. Select an area's name for its details.</p>
        <div class="cards">${areas.map((area) => this._areaCard(area, true)).join("")}</div>
      </section>`;
  }

  _areaCard(area, linkToDetail, extraClass = "") {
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
    const header = linkToDetail
      ? `<h1 class="card-header" data-area="${escape(area.area_name)}" role="button" tabindex="0">${escape(area.area_name)}</h1>`
      : `<h1 class="card-header">${escape(area.area_name)}</h1>`;
    return `
      <ha-card class="${extraClass}">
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
        ${this._icon(driver)}
        <div class="driver-text">
          <div class="driver-name">${escape(driver.name)}</div>
          <div class="driver-type">${escape(typeLabel(driver.input_type))} · ${state}</div>
        </div>
        <div class="driver-evidence">
          <div class="meter" style="--value: ${evidence}"><div class="meter-fill"></div></div>
        </div>
      </li>`;
  }

  _icon(sensor) {
    return `<ha-state-icon class="driver-icon" data-entity="${escape(sensor.entity_id)}"
      data-fallback="${TYPE_ICONS[sensor.input_type] || "mdi:eye"}"></ha-state-icon>`;
  }

  // --- Area tab ---

  _renderArea() {
    const areas = this._data.areas;
    const picker = `
      <ha-tab-group class="area-picker">
        ${areas
          .map(
            (a) => `<ha-tab-group-tab slot="nav" panel="${escape(a.area_name)}"${
              a.area_name === this._areaName ? " active" : ""
            }>${escape(a.area_name)}</ha-tab-group-tab>`
          )
          .join("")}
      </ha-tab-group>`;
    const detail = this._detail?.area_name === this._areaName ? this._detail : null;
    if (!detail) {
      const body = this._detailError
        ? `<ha-alert alert-type="error" title="Could not load ${escape(this._areaName)}">${escape(this._detailError)}</ha-alert>`
        : `<div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>`;
      return `${picker}${body}`;
    }
    // The live figures come from the overview, which updates more often.
    const live = areas.find((a) => a.area_name === detail.area_name) || detail;
    return `
      ${picker}
      <div class="cards">
        ${this._areaCard(live, false)}
        ${this._behaviourCard(detail, live)}
        ${this._weekCard(detail)}
        ${this._sensorsCard(detail)}
      </div>`;
  }

  _behaviourCard(detail, live) {
    const adjacency = detail.adjacency || {};
    const neighbours = (adjacency.neighbours || []).length
      ? adjacency.neighbours.map(escape).join(", ")
      : "None set";
    const modifier = Number(adjacency.decay_modifier) || 1;
    const rows = [
      ["Purpose", escape(typeLabel(detail.purpose))],
      ["Threshold", `${percent(live.threshold)}%`],
      [
        "Decay",
        detail.decay_enabled
          ? `Half-life ${duration(detail.half_life)}${modifier > 1 ? `, slowed ×${number(modifier)} by quiet neighbours` : ""}`
          : "Off",
      ],
      ["Wasp in Box", live.held ? "Holding: the door has been closed since someone arrived" : "Not holding"],
      ["Neighbours", neighbours],
    ];
    if (adjacency.boost_from) {
      rows.push(["Boost", `Raised because someone just left ${escape(adjacency.boost_from)}`]);
    }
    return `
      <ha-card>
        <h1 class="card-header">Behaviour</h1>
        <div class="card-content">
          <dl class="facts">
            ${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}
          </dl>
        </div>
      </ha-card>`;
  }

  _weekCard(detail) {
    const weekly = detail.weekly || {};
    const slots = weekly.slots || {};
    const points = weekly.data_points || {};
    const perDay = Math.max(1, Math.round(1440 / (Number(weekly.slot_minutes) || 60)));
    const values = Object.values(slots).map(Number).filter(Number.isFinite);
    const lo = values.length ? Math.min(...values) : 0;
    const hi = values.length ? Math.max(...values) : 1;
    const span = hi - lo || 1;
    const hourLabels = Array.from({ length: perDay }, (_, i) => {
      const hour = Math.floor((i * 24) / perDay);
      const label = (i * 24) % perDay === 0 && hour % 3 === 0 ? String(hour).padStart(2, "0") : "";
      return `<div class="hour">${label}</div>`;
    }).join("");
    const rows = DAYS.map((day, d) => {
      const cells = Array.from({ length: perDay }, (_, s) => {
        const key = `${d},${s}`;
        const value = Number(slots[key]);
        const weeks = Number(points[key]) || 0;
        const hour = String(Math.floor((s * 24) / perDay)).padStart(2, "0");
        const title = weeks
          ? `${day} ${hour}:00 · ${percent(value)}% · ${weeks} week${weeks === 1 ? "" : "s"} of data`
          : `${day} ${hour}:00 · not learned yet`;
        const classes = ["cell"];
        if (!weeks) classes.push("unlearned");
        if (key === weekly.current_slot) classes.push("now");
        const v = Number.isFinite(value) ? (value - lo) / span : 0;
        return `<div class="${classes.join(" ")}" style="--v: ${v.toFixed(3)}" title="${escape(title)}"></div>`;
      }).join("");
      return `<div class="day">${escape(day)}</div>${cells}`;
    }).join("");
    return `
      <ha-card class="span-all">
        <h1 class="card-header">Typical week</h1>
        <div class="card-content">
          <p class="secondary">How likely the area is to be occupied at each hour of the week, from what it has learned. The outlined cell is now.</p>
          <div class="heatmap" role="img" aria-label="Typical week" style="grid-template-columns: auto repeat(${perDay}, minmax(0, 1fr))">
            <div></div>${hourLabels}${rows}
          </div>
          <div class="heatmap-legend">
            <span>${percent(lo)}%</span><span class="ramp"></span><span>${percent(hi)}%</span>
            <span>· empty outline: not learned yet</span>
          </div>
        </div>
      </ha-card>`;
  }

  _sensorsCard(detail) {
    const sensors = detail.sensors || [];
    const rows = sensors.map((sensor) => this._sensorRow(sensor)).join("");
    return `
      <ha-card class="span-all">
        <h1 class="card-header">Sensors</h1>
        <div class="card-content">
          <p class="secondary">What each sensor reads now, and what AOD has learned about it: how often it is on when the area is occupied and when it is empty, or its typical value in each.</p>
          ${rows ? `<ul class="drivers">${rows}</ul>` : `<p class="caption">No sensors.</p>`}
        </div>
      </ha-card>`;
  }

  _sensorRow(sensor) {
    const state = !sensor.available
      ? "unavailable"
      : sensor.active
        ? "active"
        : sensor.decaying
          ? `fading, ${percent(sensor.evidence)}%`
          : "idle";
    let figures;
    if (sensor.gaussian) {
      const g = sensor.gaussian;
      figures = `
        <span class="primary-figure">Occupied ${number(g.mean_occupied)} ± ${number(g.std_occupied)}</span>
        <span>Empty ${number(g.mean_unoccupied)} ± ${number(g.std_unoccupied)}</span>`;
    } else {
      figures = `
        <span class="primary-figure">On ${percent(sensor.prob_given_true)}% when occupied</span>
        <span>${percent(sensor.prob_given_false)}% when empty</span>`;
    }
    // Motion and sleep sensors are the ground truth the rest learn from,
    // so they keep their fixed figures by design.
    const groundTruth = ["motion", "sleep"].includes(sensor.input_type);
    const learned = groundTruth
      ? "ground truth"
      : sensor.analysis_error
        ? `defaults until learned (${escape(String(sensor.analysis_error).replace(/_/g, " "))})`
        : sensor.likelihood_source === "statistics"
          ? "learned from statistics"
          : "learned";
    const classes = ["driver"];
    if (sensor.active) classes.push("active");
    if (!sensor.available) classes.push("unavailable");
    return `
      <li class="${classes.join(" ")}" data-entity="${escape(sensor.entity_id)}">
        ${this._icon(sensor)}
        <div class="driver-text">
          <div class="driver-name">${escape(sensor.name)}</div>
          <div class="driver-type">${escape(typeLabel(sensor.input_type))} · ${state} · weight ${number(sensor.weight)} · ${learned}</div>
        </div>
        <div class="sensor-figures">${figures}</div>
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
    const areaLink = event.target.closest("[data-area]");
    if (areaLink) {
      event.preventDefault();
      this._areaName = areaLink.dataset.area;
      this._detail = null;
      this._showTab("area");
      return;
    }
    const row = event.target.closest("li[data-entity]");
    if (row && event.type === "click") this._moreInfo(row.dataset.entity);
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
