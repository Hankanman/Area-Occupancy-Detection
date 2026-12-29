// The room tracker's section of the Area tab (#743): its card, and the
// backfill from the recorder that the card starts and reports on. Methods of
// the page's element; area-occupancy-panel.js puts them on its class.

import { alertHtml, escape } from "./html.js";
import { agoText, number, percent, plural, typeLabel, collecting, historyText } from "./format.js";
import { shortName } from "./timeline.js";
import { connectionLost, errorText } from "./errors.js";

export const trackerMethods = {
  /**
   * The room tracker (#743): whether it decides the area and why, how sure
   * it is of each state, its stuck-on check, its sensors' coverage (#767),
   * and a backfill from the recorder.
   */
  _trackerCard(detail, live) {
    const t = detail.tracker_detail;
    const areaId = escape(detail.area_id);
    // One backfill at a time across the home (_backfill refuses a second).
    const running = this._backfillState.running === detail.area_id;
    const busy = Boolean(this._backfillState.running);
    // Plain words (#824); the action is still the recorder backfill.
    const button = `<ha-button appearance="plain" data-backfill="${areaId}"${busy ? " disabled" : ""} title="${
      busy && !running ? "Another room is learning from its history" : "Replays this room's recorded history (backfill), so the tracker needn't wait a week"}">
      ${running ? "Learning from history…" : "Learn from past history"}</ha-button>`;
    const outcome = this._backfillOutcome(detail.area_id);
    if (!t) {
      return `
        <ha-card class="span-all">
          <h2 class="card-header">Room tracker</h2>
          <div class="card-content">
            <p class="secondary">Not started yet: it starts on the next update.</p>
            ${outcome}
          </div>
          <div class="card-actions">${button}</div>
        </ha-card>`;
    }
    // Nothing to say while it decides the area, as it should.
    let status = "";
    if (live.method === "whole_home") {
      status = `<ha-alert alert-type="info" title="Not deciding this room">The whole-home model is. The room tracker keeps learning, ready for when it's off.</ha-alert>`;
    } else if (live.method !== "tracker" && t.engaged) {
      status = `<ha-alert alert-type="info" title="Ready, but not in use">Decay is turned off for this area.</ha-alert>`;
    } else if (live.method !== "tracker" && collecting(t)) {
      status = `<ha-alert alert-type="info" title="Learning this room: ${escape(historyText(t))}">It takes over after a week; Learn from past history can do that today.</ha-alert>`;
    } else if (live.method !== "tracker") {
      status = alertHtml("warning", "Not in use", t.reason);
    }

    const stuck =
      t.empty_agreement === null || t.empty_agreement === undefined
        ? "Not checked yet: no long quiet spell in the past week"
        : `Let the room go through ${percent(t.empty_agreement)}% of the past week's long quiet spells (needs over ${percent(1 - t.stuck_share)}%)${
            t.stuck_days ? `; stuck on at ${plural(t.stuck_days, "daily fit")} in a row` : ""
          }`;
    const learned = t.learned_threshold || {};
    const facts = [
      ["Purpose group", escape(typeLabel(t.group))],
      ["History", `${number(t.history_days)} days (needs ${Number(t.engage_days) || 7})`],
      ["Last fit", t.fitted_at ? escape(agoText(t.fitted_at)) : "Not yet"],
      ["Stuck-on check", escape(stuck)],
      ["Levels", `On at ${percent(t.on_threshold)}%, clears below ${percent(t.clear_threshold)}%`],
      // A reason may carry an issue number: that's for us, not the reader.
      ["Learned levels", escape(learned.on == null ? String(learned.reason || "Not learned").replace(/ \(#\d+\)/, "") : `on ${percent(learned.on)}%, clear ${percent(learned.clear)}%`)],
    ];

    // How sure it is of each state now.
    const belief = t.belief || {};
    const states = [
      ["active", "Someone moving", "mdi:walk"],
      ["still", "Someone still", "mdi:seat-recline-normal"],
      ["empty", "Empty", "mdi:account-off-outline"],
      ["phantom", "Motion it doesn't trust", "mdi:ghost-outline"],
    ];
    const beliefRows = states
      .map(
        ([key, label, icon]) => `
        <li class="driver${(key === "active" || key === "still") && Number(belief[key]) >= 0.5 ? " active" : ""}">
          <ha-icon class="driver-icon" icon="${icon}"></ha-icon>
          <div class="driver-text"><div class="driver-name">${label}</div>
            <div class="driver-type">${percent(belief[key])}%</div></div>
          <div class="driver-evidence"><div class="meter" style="--value: ${Number(belief[key]) || 0}"><div class="meter-fill"></div></div></div>
        </li>`
      )
      .join("");

    // Its sensors: kind, and whether each sees the whole room (#767).
    const KINDS = { pir: "Motion (pulses)", presence: "Presence (holds on)", media: "Media" };
    const names = Object.fromEntries((detail.sensors || []).map((s) => [s.entity_id, s.name]));
    const partial = t.partial || {};
    const channelRows = Object.entries(t.channels || {})
      .map(([entityId, kind]) => {
        const coverage = partial[entityId]
          ? `part of the room (${partial[entityId] === "setting" ? "your setting" : "learned"})`
          : kind === "presence"
            ? "whole room"
            : "";
        return `
          <li class="driver" data-entity="${escape(entityId)}">
            ${this._icon({ entity_id: entityId, input_type: kind === "media" ? "media" : "motion" })}
            <div class="driver-text"><div class="driver-name" title="${escape(names[entityId] || entityId)}">${escape(shortName(names[entityId] || entityId, detail.area_name))}</div>
              <div class="driver-type">${escape(KINDS[kind] || kind)}${coverage ? ` · ${escape(coverage)}` : ""}</div></div>
          </li>`;
      })
      .join("");

    return `
      <ha-card class="span-all">
        <div class="card-content">
          <h2 class="visually-hidden">Room tracker</h2>
          ${status}
          ${outcome}
          <div class="tracker-grid">
            <div>
              <h3 class="subheader">Now</h3>
              <ul class="drivers">${beliefRows}</ul>
              <p class="caption">Occupied ("moving" plus "still"): ${percent(t.probability)}%</p>
            </div>
            <div>
              <h3 class="subheader">Sensors it reads</h3>
              <ul class="drivers">${channelRows}</ul>
            </div>
          </div>
          <ha-expansion-panel outlined header="How it's doing" data-key="tracker-facts"${this._open.has("tracker-facts") ? " expanded" : ""}>
            <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>
          </ha-expansion-panel>
        </div>
        <div class="card-actions">${button}</div>
      </ha-card>`;
  },

  /** The last backfill's outcome for this area, if it was this area's. */
  _backfillOutcome(areaId) {
    const state = this._backfillState;
    if (state.area !== areaId) return "";
    if (state.lost) {
      return `<ha-alert alert-type="info" title="Connection dropped">The backfill may still be running; this card updates when the connection is back.</ha-alert>`;
    }
    if (state.error) {
      return alertHtml("error", "Backfill failed", state.error);
    }
    const result = state.result;
    if (!result) return "";
    if (result.backfilled) {
      return `<ha-alert alert-type="success" title="Backfilled">${number(result.history_days)} days of history replayed from the recorder and fitted.</ha-alert>`;
    }
    return alertHtml("info", "Nothing to backfill", result.reason);
  },

  /**
   * Run the backfill action for one area (by HA area id) and show what it
   * did in the tracker card. Its replay and fit take seconds per room.
   */
  async _backfill(areaId) {
    if (this._backfillState.running) return;
    if (this._hass.connection && this._hass.connection.connected === false) {
      // Not sent at all: say so, rather than "it carries on" (#928).
      this._backfillState = {
        running: null, area: areaId, result: null,
        error: "Not connected to Home Assistant. Try again once the connection is back.",
      };
      this._renderContent();
      return;
    }
    this._backfillState = { running: areaId, result: null, error: null };
    this._renderContent();
    try {
      const reply = await this._hass.callWS({
        type: "call_service",
        domain: "area_occupancy",
        service: "backfill_room_tracker",
        service_data: { area_id: areaId },
        return_response: true,
      });
      const areas = reply?.response?.areas || {};
      this._backfillState = { running: null, area: areaId, result: Object.values(areas)[0] || null, error: null };
    } catch (err) {
      if (connectionLost(err)) {
        // The service carries on on the server (#928): fetch the area once
        // the connection is back rather than now, when it would fail too.
        this._backfillState = { running: null, area: areaId, result: null, error: null, lost: true };
        this._renderContent();
        // Left the page meanwhile: nothing to update when it's back (#961).
        if (!this._hass.connection || !this.isConnected) return;
        this._onReconnect("backfill", () => {
          // Back: the card's fresh data replaces the notice.
          if (this._backfillState.area === areaId && this._backfillState.lost) {
            this._backfillState = { ...this._backfillState, lost: false };
          }
          this._fetchArea(true);
        });
        return;
      }
      this._backfillState = { running: null, area: areaId, result: null, error: errorText(err) };
    }
    this._fetchArea(true); // show the new tracker straight away
    this._renderContent();
  },
};
