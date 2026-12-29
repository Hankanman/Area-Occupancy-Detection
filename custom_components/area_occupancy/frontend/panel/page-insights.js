// The Accuracy and Health tabs of the Occupancy page: their fetch, their
// loading and stale states, their cards, and the one-click suggested threshold
// both offer. Methods of the page's element; area-occupancy-panel.js puts them
// on its class.

import { alertHtml, escape, loadingHtml, staleHtml, helpHtml, headerHtml } from "./html.js";
import { agoText, hoursText, percent, typeLabel, collecting, historyText } from "./format.js";
import { accuracyHtml } from "./accuracy.js";
import { distancesRow, problemsHtml } from "./health.js";
import { errorText } from "./errors.js";
import { fetchInto } from "./fetch.js";

export const INSIGHTS = { accuracy: "area_occupancy/accuracy", health: "area_occupancy/health" };
export const INSIGHT_REFRESH_MS = 60000;
// Short names for the health checks (health/monitor.py HealthIssueType).
const ISSUE_LABELS = {
  stuck_active: "Stuck on",
  stuck_inactive: "Not changing",
  unavailable: "Unavailable",
  never_triggered: "Not triggered lately",
  feedback_loop: "Repeats AOD's own answer",
  insufficient_priors: "No learned baseline yet",
  slow_analysis: "Learning is slow",
  correlation_failures: "Sensors not learning",
  prior_above_threshold: "Threshold may be too low",
};
// One plain sentence per issue where its details are a calculation (#824);
// the details stay in the tooltip.
const ISSUE_PLAIN = {
  prior_above_threshold: (issue, area) =>
    issue.suggested_threshold === null || issue.suggested_threshold === undefined
      ? "At its busiest time this room is almost always occupied, so its sensors have little left to decide then."
      : `At its busiest time this room is usually occupied, more often than its ${percent(area.threshold)}% threshold, so its sensors have little left to decide. A threshold of ${percent(issue.suggested_threshold)}% fixes that.`,
};

const LEARNING_ICONS = {
  insufficient_priors: "mdi:chart-bell-curve",
  slow_analysis: "mdi:timer-sand",
  correlation_failures: "mdi:school-outline",
  prior_above_threshold: "mdi:arrow-collapse-up",
};

export const insightMethods = {
  async _fetchInsight(name, force = false) {
    if (!this._hass) return;
    // Opening the tab (force) always tries.
    await fetchInto(this._insights[name], () => this._hass.callWS({ type: INSIGHTS[name] }), {
      force,
      every: INSIGHT_REFRESH_MS,
      done: () => {
        if (this._tab === name || (name === "accuracy" && this._tab === "overview")) this._renderContent();
      },
    });
  },

  /**
   * A one-click "Use 71%" for a suggested threshold (#824), for admins: the
   * Health and Accuracy tabs suggest one, and a suggestion with no way to
   * take it reads as a problem nobody can fix.
   */
  _thresholdButton(areaId, suggested) {
    if (!this._hass?.user?.is_admin || !areaId || suggested === null || suggested === undefined) return "";
    const value = percent(suggested);
    const busy = this._thresholdBusy === areaId;
    return `<ha-button size="small" appearance="filled" data-set-threshold="${escape(areaId)}" data-value="${value}"${busy ? " disabled" : ""}>Use ${value}%</ha-button>`;
  },

  /** Why the last "Use N%" failed, if it did. */
  _thresholdNotice() {
    return this._thresholdError
      ? `<ha-alert alert-type="warning" title="Couldn't change the threshold">${escape(this._thresholdError)}</ha-alert>`
      : "";
  },

  /** Set an area's threshold through the same validated writer automations use. */
  async _setThreshold(areaId, value) {
    if (this._thresholdBusy) return;
    const held = this.shadowRoot?.activeElement?.dataset?.setThreshold === areaId;
    this._thresholdBusy = areaId;
    this._thresholdError = null;
    this._renderContent();
    try {
      await this._hass.callService("area_occupancy", "set_area_option", { area_id: areaId, threshold: Number(value) });
    } catch (err) {
      this._thresholdError = errorText(err);
    }
    this._thresholdBusy = null;
    for (const name of Object.keys(INSIGHTS)) {
      // One in flight may have read the old threshold: again once it lands.
      const state = this._insights?.[name];
      if (state?.loading) state.again = true;
      else this._fetchInsight(name, true);
    }
    // Refused: back to the button that asked, unless the focus has moved on.
    const on = held ? this.shadowRoot.activeElement : null;
    if (held && this._thresholdError && !this._focusLeft() && (!on || on.dataset?.accToggle === `acc-${areaId}`)) {
      this._focusNext = `[data-set-threshold="${CSS.escape(areaId)}"]`;
    }
    this._renderContent();
  },

  /**
   * The section for a link on Health: a row of the room tracker's problems, or
   * a room's name over its issues (its sensors', else wherever it was).
   */
  _healthSection(link) {
    if (link.tagName === "LI") return "tracker";
    const area = this._insights.health.data?.areas?.find((a) => a.area_name === link.dataset.area);
    return area?.issues?.some((issue) => issue.entity_id) ? "sensors" : this._section;
  },

  /** An insight tab's loading or error state, else null. */
  _insightNotice(name, title) {
    const state = this._insights[name];
    if (state.data) return null;
    if (state.error) {
      return alertHtml("error", title, state.error);
    }
    return loadingHtml();
  },

  /** A warning above cached results when the latest refresh failed, else "". */
  _staleNotice(name) {
    const state = this._insights[name];
    if (!state.data || !state.error) return "";
    return staleHtml("Showing results from", state.at, state.error);
  },

  // --- Accuracy tab ---

  _renderAccuracy() {
    const notice = this._insightNotice("accuracy", "Could not load accuracy");
    if (notice) return notice;
    return `
      <section class="section">
        <h1 class="visually-hidden">Accuracy</h1>
        ${this._staleNotice("accuracy")}
        ${this._data?.whole_home === "on" ? alertHtml("info", "These are the usual calculation's scores", "The whole-home model decides your rooms at the moment, and isn't scored yet. Thresholds don't affect it.") : ""}
        ${this._thresholdNotice()}
        ${accuracyHtml(this._insights.accuracy.data, this._open, (id, value) => this._thresholdButton(id, value))}
      </section>`;
  },

  _renderHealth() {
    const notice = this._insightNotice("health", "Could not load health");
    if (notice) return notice;
    const data = this._insights.health.data;
    const areas = data.areas || [];
    const withIssues = areas.filter((a) => (a.issues || []).length);
    const problems = withIssues.map((a) => ({ name: a.area_name, rows: a.issues.map((issue) => this._issueRow(issue, a)).join("") }));
    if (data.enabled && data.distances) {
      problems.push({ name: "Bermuda", house: true, rows: distancesRow(data.distances, this._bermuda && this._hass.user?.is_admin) });
    }
    let status;
    if (!data.enabled) {
      status = `<ha-alert alert-type="info" title="Health checks are off">Turn on sensor health monitoring in the integration's options.</ha-alert>`;
    } else if (!problems.length && !areas.some((a) => Number.isFinite(Date.parse(a.last_check)))) {
      // Nothing found because nothing has looked yet, not because all is well.
      status = `<ha-alert alert-type="info" title="Not checked yet">The first check runs with the next hourly analysis.</ha-alert>`;
    } else if (!problems.length) {
      status = `<ha-alert alert-type="success">No problems found.</ha-alert>`;
    } else {
      status = "";
    }
    status = this._thresholdNotice() + status;
    return `
      <section class="section">
        <h1 class="visually-hidden">Health</h1>
        ${this._staleNotice("health")}
        <div class="cards">
          ${status}
          ${problemsHtml(problems)}
          ${this._trackerProblemsCard()}
          ${this._learningCard(areas)}
        </div>
      </section>`;
  },

  _issueRow(issue, area = {}) {
    const label = ISSUE_LABELS[issue.issue_type] || typeLabel(issue.issue_type);
    const sensor = Boolean(issue.entity_id);
    const icon = sensor
      ? this._icon(issue)
      : `<ha-icon class="driver-icon" icon="${LEARNING_ICONS[issue.issue_type] || "mdi:alert-circle-outline"}"></ha-icon>`;
    const name = sensor ? issue.name : label;
    const kind = sensor ? `${typeLabel(issue.input_type)} · ${label}` : "Learning";
    // One plain sentence and the fix (#824); the full reasoning on hover.
    const plain = ISSUE_PLAIN[issue.issue_type]?.(issue, area);
    const fix = issue.issue_type === "prior_above_threshold" ? this._thresholdButton(area.area_id, issue.suggested_threshold) : "";
    const since = Number(issue.duration_hours) > 0 ? ` · for ${hoursText(issue.duration_hours)}` : "";
    // The text is the control, beside the fix's button rather than round it.
    const more = sensor
      ? ` role="button" tabindex="0" data-more="${escape(`${issue.entity_id}|${issue.issue_type}`)}" aria-label="${escape(`More info: ${name}, ${kind}${since}. ${plain || issue.details}`)}"`
      : "";
    return `
      <li class="driver"${sensor ? ` data-entity="${escape(issue.entity_id)}"` : ""}>
        ${icon}
        <div class="driver-text"${more}>
          <div class="issue-head"><span class="driver-name">${escape(name)}</span><span class="driver-type">${escape(`${kind}${since}`)}</span></div>
          <div class="issue-details" title="${escape(issue.details)}">${escape(plain || issue.details)}</div>
        </div>
        ${fix ? `<div class="issue-fix">${fix}</div>` : ""}
      </li>`;
  },

  /** A room tracker's state in a few words, from the overview's status. */
  _trackerText(name) {
    const area = (this._data?.areas || []).find((a) => a.area_name === name);
    const t = area?.tracker;
    if (!t) return "Not started";
    if (area.method === "tracker") return "Learned, in use";
    if (area.method === "whole_home" && t.engaged) return "Learned; the whole-home model decides for now";
    if (t.engaged) return "Learned (fading after activity is off, so not in use)";
    if (collecting(t)) return `Learning, ${historyText(t)}`;
    return t.reason || "Not in use";
  },

  /** Rooms whose tracker can't take over for a reason other than history. */
  _trackerProblemsCard() {
    const problems = (this._data?.areas || []).filter(
      (a) => a.tracker && !a.tracker.engaged && !collecting(a.tracker)
    );
    if (!problems.length) return "";
    return `
      <ha-card class="span-all">
        <h2 class="card-header">Room tracker</h2>
        <div class="card-content">
          <ul class="drivers health-list">${problems
            .map(
              (a) => `
            <li class="driver" data-area="${escape(a.area_name)}" role="button" tabindex="0">
              <ha-icon class="driver-icon" icon="mdi:state-machine"></ha-icon>
              <div class="driver-text">
                <div class="issue-head"><span class="driver-name">${escape(a.area_name)}</span><span class="driver-type">Using decay instead</span></div>
                <div class="issue-details">${escape(a.tracker.reason)}</div>
              </div>
            </li>`
            )
            .join("")}</ul>
        </div>
      </ha-card>`;
  },

  _learningCard(areas) {
    const rows = areas
      .map((a) => {
        const l = a.learning || {};
        const learnable = Number(l.learnable) || 0;
        // Learned by either route (#824): "0 of 12 (11 from statistics)" read
        // as a contradiction. Older backends send no `learned`.
        const learned = Number.isFinite(Number(l.learned)) && l.learned !== undefined
          ? Number(l.learned)
          : learnable - (Number(l.not_learned) || 0);
        const sensors = learnable ? `${learned} of ${learnable}` : "Motion only";
        return `
          <tr>
            <td>${escape(a.area_name)}</td>
            <td>${escape(sensors)}</td>
            <td>${escape(this._trackerText(a.area_name))}</td>
            <td class="wide">${escape(agoText(a.last_check))}</td>
          </tr>`;
      })
      .join("");
    return `
      <ha-card class="span-all">
        ${headerHtml("Learning", helpHtml("learning", "learning", "Sensors learned counts those that have learned how they behave when the area is occupied and when it's empty; motion and sleep sensors are what they learn from, so they aren't counted. Nor are covers and buttons, which aren't learned. The issues on this tab are also listed under <a href=\"/config/repairs\" data-navigate>Repairs</a>.", this._open))}
        <div class="card-content">
          <div class="table-scroll"><table class="data-table">
            <thead><tr><th>Area</th><th>Sensors learned</th><th>Routine</th><th class="wide">Last checked</th></tr></thead>
            <tbody>${rows}</tbody>
          </table></div>
        </div>
      </ha-card>`;
  },
};
