// The Area tab of the Occupancy page: the area's detail (fetched when shown),
// its state card, the behaviour card and the sensors, typical week and
// all-details sections. The room tracker's section is in page-tracker.js and
// the timeline in page-timeline.js. Methods of the page's element;
// area-occupancy-panel.js puts them on its class.

import { alertHtml, escape, loadingHtml, helpHtml } from "./html.js";
import {
  duration,
  number,
  percent,
  plural,
  typeLabel,
  holding,
  levels,
  collecting,
  historyText,
} from "./format.js";
import { peopleHtml } from "./people.js";
import { areaLayoutHtml, emptySection } from "./area-view.js";
import { shortName } from "./timeline.js";
import { activityLabel } from "./tags.js";
import { errorText } from "./errors.js";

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
  carried_devices: "mdi:cellphone-marker",
};

// Localised short weekday names, Monday first (AOD's day 0 is Monday).
const DAYS = (() => {
  // The dates below are midnight UTC, so they must be formatted in UTC too.
  // In the browser's own timezone, anywhere west of UTC (all of the Americas)
  // sees midnight Monday as Sunday evening, and every row is labelled one day
  // early.
  const format = new Intl.DateTimeFormat(navigator.language || "en", {
    weekday: "short",
    timeZone: "UTC",
  });
  return Array.from({ length: 7 }, (_, d) =>
    format.format(new Date(Date.UTC(2024, 0, 1 + d)))
  );
})();

// Why a sensor's likelihoods weren't learned, in plain words (the codes are
// learning/likelihood_statistics.py's).
const ANALYSIS_REASONS = {
  no_occupied_intervals: "no occupied time recorded yet",
  no_occupied_time: "no occupied time recorded yet",
  no_occupancy_data: "no occupied time recorded yet",
  no_unoccupied_time: "no empty time recorded yet",
  no_sensor_data: "no history for this sensor",
  no_state_changes: "its reading never changed",
  no_active_intervals: "never seen on",
  no_active_during_occupied: "never on while the room was occupied",
  no_occupied_samples: "no readings while occupied",
  no_unoccupied_samples: "no readings while empty",
  insufficient_data: "not enough readings yet",
  too_few_samples: "not enough readings yet",
  too_few_samples_after_filtering: "not enough readings yet",
  zero_samples_after_filtering: "not enough readings yet",
};

/** What is known about a sensor's learning, from its `analysis_error`. */
const learnedText = (sensor) => {
  const error = sensor.analysis_error;
  // It ran and found no link: a result, not a failure to learn (#843).
  if (error === "no_correlation") return "doesn't follow occupancy";
  if (error && error !== "analyzed") {
    const why = ANALYSIS_REASONS[error];
    return why ? `not learned: ${why}` : "not learned yet";
  }
  return sensor.likelihood_source === "statistics" ? "learned from your history" : "learned";
};

// Sensors that read a number: "in its occupied range", not "on".
const NUMERIC_TYPES = new Set([
  "temperature", "humidity", "illuminance", "co2", "co", "sound_pressure", "pressure",
  "air_quality", "voc", "pm25", "pm10", "power", "environmental", "custom_numeric",
  "wifi_clients",
]);

// Sensors on an area's own card; the rest are in its Sensors card.
const CARD_SENSORS = 3;

/**
 * Turn a snake_case key into a label ("history_days" → "History days").
 * Used by the details drill-down, which shows every diagnostics field.
 */
const keyLabel = (key) =>
  // Entity ids and dates as keys stay exactly as written.
  /[.:]/.test(String(key))
    ? String(key)
    : String(key)
        .replace(/_/g, " ")
        .replace(/^./, (c) => c.toUpperCase());

/**
 * One value of the details drill-down, as HTML (escaped). `path` keys each
 * fold, and `open` holds the keys of folds to render open.
 */
const valueHtml = (value, depth, path = "", open = new Set()) => {
  const fold = (key, summary, inner) =>
    `<details class="nested" data-key="${escape(key)}"${open.has(key) ? " open" : ""}><summary>${summary}</summary>${inner}</details>`;
  if (value === null || value === undefined) return `<span class="muted">–</span>`;
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") {
    if (Number.isInteger(value)) return String(value);
    return Math.abs(value) < 1 ? value.toFixed(4) : value.toFixed(2);
  }
  if (typeof value !== "object") return escape(value) || `<span class="muted">(empty)</span>`;
  if (Array.isArray(value)) {
    if (!value.length) return `<span class="muted">none</span>`;
    if (value.every((v) => v === null || typeof v !== "object")) {
      return value.map((v) => valueHtml(v, depth + 1, path, open)).join(", ");
    }
    // A list of records: a table when they share their keys.
    const keys = [...new Set(value.flatMap((v) => (v && typeof v === "object" ? Object.keys(v) : [])))];
    const flat = value.every(
      (v) => v && typeof v === "object" && Object.values(v).every((x) => x === null || typeof x !== "object")
    );
    if (flat && keys.length <= 8) {
      return `<div class="table-scroll"><table class="data-table"><thead><tr>${keys
        .map((k) => `<th>${escape(keyLabel(k))}</th>`)
        .join("")}</tr></thead><tbody>${value
        .map((v) => `<tr>${keys.map((k) => `<td>${valueHtml(v[k], depth + 1, path, open)}</td>`).join("")}</tr>`)
        .join("")}</tbody></table></div>`;
    }
    return value
      .map((v, i) => {
        const key = `${path}/${i}`;
        return fold(key, escape(v?.name || v?.entity_id || `#${i + 1}`), valueHtml(v, depth + 1, key, open));
      })
      .join("");
  }
  const entries = Object.entries(value);
  if (!entries.length) return `<span class="muted">none</span>`;
  return `<dl class="facts">${entries
    .map(([k, v]) => {
      // Deep or large values fold away, so a section opens to its outline.
      const big = v && typeof v === "object" && (depth >= 1 || Object.keys(v).length > 6);
      const key = `${path}/${k}`;
      const inner = valueHtml(v, depth + 1, key, open);
      return `<dt>${escape(keyLabel(k))}</dt><dd>${
        big ? fold(key, Array.isArray(v) ? `${v.length} items` : `${Object.keys(v).length} fields`, inner) : inner
      }</dd>`;
    })
    .join("")}</dl>`;
};

export const areaMethods = {
  async _fetchArea(force = false) {
    if (!this._hass || !this._areaName) return;
    if (this._detailLoading) {
      // A forced refresh (after a backfill) runs once the pending one lands,
      // which may have read the old state.
      if (force) this._detailRefetch = true;
      return;
    }
    const fresh = Date.now() - this._detailFetchedAt < AREA_REFRESH_MS;
    if (!force && fresh && this._detail?.area_name === this._areaName) return;
    this._detailLoading = true;
    const requested = this._areaName;
    try {
      const detail = await this._hass.callWS({ type: AREA, area_name: requested });
      if (requested === this._areaName) {
        this._detail = detail;
        this._detailError = null;
        this._detailFetchedAt = Date.now();
      }
    } catch (err) {
      if (requested === this._areaName) this._detailError = errorText(err);
    } finally {
      this._detailLoading = false;
    }
    // Asked again meanwhile, or the reply is for a room no longer on show.
    if (this._detailRefetch || requested !== this._areaName) {
      this._detailRefetch = false;
      this._fetchArea(true);
      return;
    }
    if (this._tab === "area") this._renderContent();
    this._fetchTimeline();
  },

  _areaCard(area) {
    const probability = percent(area.probability);
    const { threshold: onLevel, clear } = levels(area);
    const threshold = percent(onLevel);
    const occupied = Boolean(area.occupied);
    const tracker = area.tracker;
    // How the probability is made, and the room tracker's progress if not yet.
    const method =
      area.method === "whole_home"
        ? `<ha-label class="status" dense title="Follows people from room to room with every sensor. Experimental; turn it off in People and house settings."><ha-icon slot="icon" icon="mdi:home-account"></ha-icon>Whole-home model</ha-label>`
        : area.method === "tracker"
        ? `<ha-label class="status" dense title="The room tracker learns how this room is used and decides from that"><ha-icon slot="icon" icon="mdi:state-machine"></ha-icon>Room tracker</ha-label>`
        : tracker && !tracker.engaged && collecting(tracker)
          ? `<ha-label class="status" dense title="Until AOD has seen a week of this room, a sensor's evidence fades over a set time after it stops (decay). Then the room tracker, which learns how the room is used, takes over."><ha-icon slot="icon" icon="mdi:timer-sand"></ha-icon>Learning this room · ${escape(historyText(tracker))}</ha-label>`
          : tracker && !tracker.engaged
            ? // Held back for another reason (a stuck-on check, say): no
              // promise of a week; the reason, in the tracker's own words
              // (#824 review).
              `<ha-label class="status" dense title="${escape(tracker.reason || "The room tracker isn't in use")}; a sensor's evidence fades over a set time after it stops instead (decay)"><ha-icon slot="icon" icon="mdi:alert-circle-outline"></ha-icon>Room tracker not in use</ha-label>`
            : `<ha-label class="status" dense title="A sensor's evidence fades over a set time after it stops (decay)"><ha-icon slot="icon" icon="mdi:chart-bell-curve-cumulative"></ha-icon>Fades after activity</ha-label>`;
    const keeps = holding(area)
      ? `<ha-label class="status" dense title="Below the switch-on level but above the clear level: the room stays occupied until the probability falls below ${percent(clear)}%"><ha-icon slot="icon" icon="mdi:pause-circle-outline"></ha-icon>Holding</ha-label>`
      : "";
    const scale =
      clear !== null
        ? `<span>0%</span><span>On ${threshold}% · clear ${percent(clear)}%</span><span>100%</span>`
        : `<span>0%</span><span>Threshold ${threshold}%</span><span>100%</span>`;
    const clearMarker =
      clear !== null ? `<div class="meter-threshold meter-clear" style="--threshold: ${Number(clear) || 0}"></div>` : "";
    const status = occupied
      ? `<ha-label class="status occupied" dense><ha-icon slot="icon" icon="mdi:account"></ha-icon>Occupied</ha-label>`
      : `<ha-label class="status" dense><ha-icon slot="icon" icon="mdi:account-off-outline"></ha-icon>Clear</ha-label>`;
    const held = area.held
      ? `<ha-label class="status" dense title="Wasp in Box: the door closed with someone inside"><ha-icon slot="icon" icon="mdi:door-closed-lock"></ha-icon>Door closed</ha-label>`
      : "";
    // What AOD thinks is happening (#803): clear rooms have none.
    const activity = area.activity
      ? `<div class="activity">
          <ha-icon icon="mdi:run"></ha-icon>
          <span class="activity-name">${escape(
            area.activity.id === "idle" ? "No specific activity" : activityLabel(area.activity.id)
          )}</span>
          <span class="caption">${percent(area.activity.confidence)}% sure</span>
        </div>`
      : "";
    // The strongest few; every sensor, with what it has learned, is in the
    // Sensors card below (#824).
    const all = area.drivers || [];
    const shown = all.slice(0, CARD_SENSORS);
    const more = all.length - shown.length;
    const usual =
      area.method === "whole_home" && all.length
        ? `<p class="caption">What the usual calculation counts now; the whole-home model weighs sensors its own way.</p>`
        : "";
    const drivers = all.length
      ? `${usual}<ul class="drivers">${shown.map((d) => this._driverRow(d, area.area_name)).join("")}</ul>${
          more > 0 ? `<p class="caption">+ ${more} more under Sensors</p>` : ""
        }`
      : `<p class="caption">Nothing is reporting presence.</p>`;
    return `
      <ha-card>
        <div class="card-content">
          <h1 class="visually-hidden">${escape(area.area_name)}</h1>
          <div class="summary">
            <div class="probability-value">${probability}<span class="unit">%</span></div>
            ${peopleHtml(this._hass?.states, area.carried_entity_id)}
            <span>${held}${keeps}${status}</span>
          </div>
          ${activity}
          <div class="meter${occupied ? " occupied" : ""}" role="meter"
               aria-label="Occupancy probability" aria-valuemin="0" aria-valuemax="100"
               aria-valuenow="${probability}"
               style="--value: ${Number(area.probability) || 0}; --threshold: ${Number(onLevel) || 0}">
            <div class="meter-fill"></div>
            <div class="meter-threshold"></div>
            ${clearMarker}
          </div>
          <div class="meter-scale">${scale}</div>
          <div class="method">${method}</div>
          ${
            area.prior_learned
              ? `<p class="caption" title="The learned baseline: how often this area has been occupied at this hour of this day">Usually ${percent(area.prior)}% occupied at this time of week.</p>`
              : ""
          }
          ${drivers}
        </div>
      </ha-card>`;
  },

  _driverRow(driver, areaName = "") {
    const evidence = Number(driver.evidence) || 0;
    // Full evidence isn't the same as "on": a PIR's evidence is held through
    // its motion timeout after it turns off (#824 review). Say "on now" only
    // when the entity says so.
    const live = this._hass?.states?.[driver.entity_id]?.state;
    const now = NUMERIC_TYPES.has(driver.input_type)
      ? "in its occupied range"
      : live === "on"
        ? "on now"
        : live === "off"
          ? "just went off, still counted"
          : "counting fully";
    const state = driver.decaying ? `fading, ${percent(evidence)}% left` : now;
    // Only a fading sensor has a bar: a full one on every active sensor says nothing.
    const bar = driver.decaying
      ? `<div class="driver-evidence"><div class="meter" style="--value: ${evidence}"><div class="meter-fill"></div></div></div>`
      : "";
    return `
      <li class="driver${driver.decaying ? "" : " active"}" data-entity="${escape(driver.entity_id)}">
        ${this._icon(driver)}
        <div class="driver-text">
          <div class="driver-name" title="${escape(driver.name)}">${escape(shortName(driver.name, areaName))}</div>
          <div class="driver-type">${escape(typeLabel(driver.input_type))} · ${state}</div>
        </div>
        ${bar}
      </li>`;
  },

  _icon(sensor) {
    return `<ha-state-icon class="driver-icon" data-entity="${escape(sensor.entity_id)}"
      data-fallback="${TYPE_ICONS[sensor.input_type] || "mdi:eye"}"></ha-state-icon>`;
  },

  // --- Area tab ---

  /**
   * The room's state, why and behaviour in a column that stays put, and one
   * section beside it (#1023). The frame is drawn while the room loads, so
   * nothing moves when it lands.
   */
  _renderArea() {
    return areaLayoutHtml(this._areaParts());
  },

  /** What goes where in the Area tab's frame. */
  _areaParts() {
    const detail = this._shownDetail;
    // The live figures come from the overview, which updates more often.
    const live = this._data.areas.find((a) => a.area_name === this._areaName) || detail;
    return {
      room: this._areaName,
      section: this._section,
      side: `${live ? this._areaCard(live) : ""}${
        detail ? `${this._behaviourCard(detail, live)}${this._areaLinks(detail)}` : ""
      }`,
      content: this._sectionHtml(detail, live),
      help: detail ? this._sectionHelp(detail) : "",
    };
  },

  /** The section's help, shown at the end of the tabs' row. */
  _sectionHelp(detail) {
    const [about, text] =
      {
        sensors: ["the sensors", "What each sensor reads now, and what AOD has learned about it: how often it is on when the area is occupied and when it is empty, or its typical value in each. Motion and sleep sensors are what the others learn from."],
        week: ["the typical week", "How likely the area is to be occupied at each hour of the week, from what AOD has learned. The colours run from 0% to 100% in every room. The outlined cell is now."],
        // Nothing to explain until the tracker has started.
        tracker: detail.tracker_detail
          ? ["the room tracker", "It learns how this room is used (how long visits last, how people arrive and leave, which readings to trust) and then replaces decay. An occupied room stays occupied until the probability falls below the clear level. A presence sensor covering part of the room counts when it's on, but its \"off\" doesn't mean the room is empty."]
          : [],
      }[this._section] ?? [];
    return text ? helpHtml(this._section, about, text, this._open) : "";
  },

  /** The room's own settings, for admins. */
  _areaLinks(detail) {
    return detail.settings && this._hass?.user?.is_admin
      ? `<div class="area-links"><ha-button appearance="plain" data-settings="">Settings</ha-button><ha-button appearance="plain" data-setup="">Sensors and rooms</ha-button></div>`
      : "";
  },

  /** The section on show. */
  _sectionHtml(detail, live) {
    if (!detail) {
      return this._detailError
        ? alertHtml("error", `Could not load ${this._areaName}`, this._detailError)
        : loadingHtml();
    }
    const sections = {
      sensors: () => this._sensorsCard(detail),
      week: () => this._weekCard(detail),
      tracker: () => this._trackerCard(detail, live),
      details: () => this._detailsCard(detail),
    };
    return (
      sections[this._section]?.() ??
      this._timelineCard({ name: detail.area_name, detail }, { ...levels(live), inSection: true })
    );
  },

  _behaviourCard(detail, live) {
    const adjacency = detail.adjacency || {};
    const neighbours = (adjacency.neighbours || []).length
      ? adjacency.neighbours.map(escape).join(", ")
      : "None set";
    const { threshold, clear } = levels(live);
    // Plain words first (#824); the mechanism's name is in the tooltip.
    const fading = detail.decay_enabled
      ? `<span title="Decay, with a half-life of ${escape(duration(detail.half_life))}">A sensor's evidence halves every ${escape(duration(detail.half_life))} after it stops</span>`
      : "Stays as the sensors say, with no fading";
    const rows = [
      ["Purpose", escape(typeLabel(detail.purpose))],
      clear !== null
        ? ["Occupied", `From ${percent(threshold)}%, and stays so until below ${percent(clear)}%`]
        : ["Occupied", `From ${percent(threshold)}%`],
      live.method === "whole_home"
        ? ["After activity", "Clears two minutes after the whole-home model thinks everyone has left"]
        : live.method === "tracker"
        ? ["After activity", `<span title="The room tracker">Learned from how this room is used</span>`]
        : ["After activity", fading],
      // Only while it matters: a door hold that isn't holding is noise.
      ...(live.held ? [["Door closed", `<span title="Wasp in Box">Held occupied: the door has been closed since someone arrived</span>`]] : []),
      ["Neighbours", neighbours],
    ];
    // House-wide context (#690): the rest of the house shifting the odds.
    const odds = Number((detail.context || {}).odds) || 1;
    if (Math.abs(odds - 1) >= 0.05) {
      rows.push([
        "House context",
        odds > 1
          ? `Odds raised ×${number(odds)} by the rest of the house`
          : `Odds lowered ×${number(1 / odds)} by the rest of the house`,
      ]);
    }
    return `
      <ha-card>
        <h2 class="card-header">Behaviour</h2>
        <div class="card-content">
          <dl class="facts">
            ${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}
          </dl>
        </div>
      </ha-card>`;
  },

  /**
   * Everything the diagnostics hold for the area, in collapsed sections:
   * nothing is hidden, but nothing crowds the page either.
   */
  _detailsCard(detail) {
    const details = detail.details;
    if (!details) return emptySection("All details", "No details for this room.");
    const TITLES = {
      area: "Area",
      prior: "Baseline (prior)",
      config: "Settings",
      entities: "Every sensor, in full",
      health: "Health checks",
      room_tracker: "Room tracker, in full",
      prior_statistics: "Baseline learning",
      sensor_statistics: "Sensor learning",
      house_context: "House context",
      accuracy: "Accuracy",
      away: "Away mode",
      door_hold: "Wasp in Box",
      fusion: "Learned sensor weights",
    };
    // "current" is a bag of sections; lift them to the top level, and gather
    // single values (anywhere at the top) into one "Area" section.
    const { current = {}, ...rest } = details;
    const area = {};
    const sections = {};
    for (const [key, value] of Object.entries({ ...current, ...rest })) {
      if (value !== null && typeof value === "object") sections[key] = value;
      else area[key] = value;
    }
    const all = { area, ...sections };
    const panels = Object.entries(all)
      .filter(([, value]) => value !== undefined && value !== null)
      .map(([key, value]) => {
        // Keyed by area too: an open section stays with its own area.
        const id = `details/${detail.area_name}/${key}`;
        return `
        <ha-expansion-panel outlined data-key="${escape(id)}"${this._open.has(id) ? " expanded" : ""}
          header="${escape(TITLES[key] || keyLabel(key))}">
          ${valueHtml(value, 0, id, this._open)}
        </ha-expansion-panel>`;
      })
      .join("");
    return `
      <ha-card class="span-all">
        <h2 class="card-header">All details</h2>
        <div class="card-content details">
          ${panels}
        </div>
      </ha-card>`;
  },

  _weekCard(detail) {
    const weekly = detail.weekly || {};
    const slots = weekly.slots || {};
    const points = weekly.data_points || {};
    const perDay = Math.max(1, Math.round(1440 / (Number(weekly.slot_minutes) || 60)));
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
          ? `${day} ${hour}:00 · ${percent(value)}% · ${plural(weeks, "week")} of data`
          : `${day} ${hour}:00 · not learned yet`;
        const classes = ["cell"];
        if (!weeks) classes.push("unlearned");
        if (key === weekly.current_slot) classes.push("now");
        // One scale for every room, so a small range looks small.
        const v = Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
        return `<div class="${classes.join(" ")}" style="--v: ${v.toFixed(3)}" title="${escape(title)}"></div>`;
      }).join("");
      return `<div class="day">${escape(day)}</div>${cells}`;
    }).join("");
    return `
      <ha-card class="span-all">
        <div class="card-content">
          <h2 class="visually-hidden">Typical week</h2>
          <div class="heatmap" role="img" aria-label="Typical week" style="grid-template-columns: auto repeat(${perDay}, minmax(0, 1fr))">
            <div></div>${hourLabels}${rows}
          </div>
          <div class="heatmap-legend">
            <span>0%</span><span class="ramp"></span><span>100%</span>
            <span>occupied · empty outline: not learned yet</span>
          </div>
        </div>
      </ha-card>`;
  },

  _sensorsCard(detail) {
    const sensors = detail.sensors || [];
    const rows = sensors.map((sensor) => this._sensorRow(sensor, detail.area_name)).join("");
    return `
      <ha-card class="span-all">
        <div class="card-content">
          <h2 class="visually-hidden">Sensors</h2>
          ${rows ? `<ul class="drivers sensor-columns">${rows}</ul>` : `<p class="caption">No sensors.</p>`}
        </div>
      </ha-card>`;
  },

  _sensorRow(sensor, areaName = "") {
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
    // Plain words (#824); the technical source is in the row's tooltip.
    const learned = groundTruth ? "what AOD learns from" : learnedText(sensor);
    const tip = groundTruth
      ? "Motion and sleep sensors are the ground truth the other sensors learn from, so their figures are fixed"
      : `Learned from: ${sensor.likelihood_source || "none"}. Weight is how much this sensor counts against the others (0 to 1).`;
    // Two decimals: weights 0.30 and 0.32 must not both read 0.3.
    const weightText = (value) => Number(value).toFixed(2);
    const weight =
      sensor.learned_weight == null || Math.abs(sensor.learned_weight - sensor.weight) < 0.005
        ? `counts ${number(sensor.weight)}`
        : `counts ${weightText(sensor.weight)}, learned ${weightText(sensor.learned_weight)}`;
    const classes = ["driver"];
    if (sensor.active) classes.push("active");
    if (!sensor.available) classes.push("unavailable");
    return `
      <li class="${classes.join(" ")}" data-entity="${escape(sensor.entity_id)}">
        ${this._icon(sensor)}
        <div class="driver-text">
          <div class="driver-name" title="${escape(sensor.name)}">${escape(shortName(sensor.name, areaName))}</div>
          <div class="driver-type" title="${escape(tip)}">${escape(typeLabel(sensor.input_type))} · ${state} · ${weight} · ${learned}</div>
        </div>
        <div class="sensor-figures">${figures}</div>
      </li>`;
  },
};
