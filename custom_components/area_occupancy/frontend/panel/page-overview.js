// The Overview tab of the Occupancy page: the home's entities (fetched when
// shown), the summary at the top and one tile per area. Methods of the page's
// element; area-occupancy-panel.js puts them on its class.

import { alertHtml, escape, loadingHtml } from "./html.js";
import { percent, plural, typeLabel, holdingText, levels, collecting, historyText } from "./format.js";
import { factHtml, summaryHtml } from "./overview.js";
import { peopleHtml, peopleText } from "./people.js";
import { activityLabel } from "./tags.js";
import { fetchInto } from "./fetch.js";
import { GUIDE_BUTTON } from "./bermuda-plan-notes.js";
import { INSIGHT_REFRESH_MS } from "./page-insights.js";

const HOME = "area_occupancy/home";

export const overviewMethods = {
  /** The home's entities and its areas' (`area_occupancy/home`), for the overview's timeline. */
  async _fetchHome(force = false) {
    const state = this._home;
    if (!this._hass) return;
    await fetchInto(state, () => this._hass.callWS({ type: HOME }), {
      force,
      // With nothing to show yet, don't hold back.
      every: state.data ? INSIGHT_REFRESH_MS : 0,
      done: () => {
        if (this._tab === "overview") this._renderContent();
        this._fetchTimeline();
      },
    });
  },

  // --- Overview tab ---

  _renderOverview() {
    const areas = this._data.areas;
    const source = this._timelineSource();
    let timeline;
    if (source) {
      timeline = this._timelineCard(source, {
        title: "Home timeline",
        threshold: null,
        probabilityLabel: "Home",
        helpKey: "home-timeline",
        stripToggles: true,
        help: "One strip per room, shaded while it was occupied; the line is the likeliest room's chance. Select a room's name to hide or show it. Double-click the graph to zoom in.",
      });
    } else {
      const error = this._home.error;
      timeline = `
        <ha-card class="span-all timeline-card">
          <h2 class="card-header"><span>Home timeline</span></h2>
          <div class="card-content">${
            error ? alertHtml("error", "Could not load the home", error) : loadingHtml("small")
          }</div>
        </ha-card>`;
    }
    // Answers first (#824): the summary, then each area at a glance, then
    // the history for whoever wants to dig.
    return `
      ${this._wholeHomeNotice()}
      <div class="cards home-summary">${this._homeSummary(areas)}</div>
      <section class="section">
        <h2 class="visually-hidden">Areas</h2>
        <div class="tiles">${areas.map((area) => this._areaTile(area)).join("")}</div>
      </section>
      <section class="section">
        <div class="cards home-timeline">${timeline}</div>
      </section>
      ${
        this._hass?.user?.is_admin
          ? `<div class="house-settings"><ha-button appearance="plain" data-house>People and house settings</ha-button><ha-button appearance="plain" data-auto>Auto setup</ha-button>${this._bermuda ? GUIDE_BUTTON : ""}</div>`
          : ""
      }`;
  },

  /** Whether the experimental whole-home model decides the rooms (#1235). */
  _wholeHomeNotice() {
    const line = (text) => `<p class="caption whole-home"><ha-icon icon="mdi:home-account"></ha-icon><span>${text}</span></p>`;
    return {
      on: line("Rooms are decided by the experimental whole-home model."),
      starting: line("The whole-home model is reading your home's history. Until then the usual calculation decides."),
      failed: alertHtml("warning", "The whole-home model stopped", "The usual calculation decides your rooms. The model tries again in a day, or when Home Assistant restarts; the log says what went wrong."),
    }[this._data?.whole_home] ?? "";
  },

  /**
   * The overview's first answer: what is occupied now, how often AOD has been
   * right, and how far it has got learning the home (#824).
   */
  _homeSummary(areas) {
    const total = areas.length;
    const occupied = areas.filter((a) => a.occupied).length;
    const insight = this._insights.accuracy;
    const scored = (insight.data?.areas || [])
      .map((a) => a.last_month || {})
      .filter((m) => Number(m.days) > 0 && Number.isFinite(Number(m.agreement)) && m.agreement !== null);
    // A few words each; the detail is in the tooltip, and the figure is the link.
    let accuracy;
    if (!insight.data && insight.error) {
      // The first fetch failed: say so, not "no data yet" (#824 review).
      accuracy = { value: "–", label: "accuracy couldn't load", title: String(insight.error) };
    } else if (!insight.data) {
      accuracy = { value: "–", label: "loading accuracy…", title: "Fetching each area's accuracy" };
    } else if (scored.length) {
      const rates = scored.map((m) => percent(m.agreement));
      const low = Math.min(...rates);
      const high = Math.max(...rates);
      // Days are the days scored within the last month, not a run of days
      // ending today, and each area has its own count (#824 review).
      const counts = scored.map((m) => Number(m.days));
      const fewest = Math.min(...counts);
      const most = Math.max(...counts);
      const scoredDays = fewest === most ? plural(most, "scored day") : `${fewest}–${most} scored days each`;
      // Said for what it is (#824): agreement with the area's own sensors,
      // which can miss someone sitting still, not a measure against the truth.
      // After a failed refresh the last figures stay, marked as such.
      const stale = insight.error ? " (may be out of date)" : "";
      // The whole-home model isn't scored yet (#1235).
      const usual = this._data?.whole_home === "on" ? " (usual calculation)" : "";
      accuracy = {
        value: `${low === high ? low : `${low}–${high}`}<span class="unit">%</span>`,
        label: `agreed <span class="with">with <span class="kind">motion </span>sensors </span>this month${usual}${stale}`,
        title: `How often each area's occupied state agreed with its motion and sleep sensors within the last month (${scoredDays}), from the least to the most. Tags you add on an area's timeline give a truer score.${insight.error ? ` The latest refresh failed: ${insight.error}` : ""}`,
      };
    } else {
      accuracy = {
        value: "–",
        label: "accuracy, from today",
        title: "Each hour is scored against the area's motion and sleep sensors as it passes",
      };
    }
    // An area has learned its routine once its room tracker has a week of it.
    const learned = areas.filter((a) => a.method === "tracker" || a.tracker?.engaged).length;
    const learning = areas.filter((a) => a.tracker && !a.tracker.engaged && collecting(a.tracker));
    const furthest = learning.reduce((best, a) => Math.max(best, Number(a.tracker.history_days) || 0), 0);
    const learningTitle = learning.length
      ? `Each area learns its routine over its first week; the furthest along is on ${historyText({ history_days: furthest, engage_days: learning[0].tracker.engage_days })}`
      : "Each area learns its routine over its first week";
    const facts = [
      factHtml(`${occupied}<span class="unit"> of ${total}</span>`, "occupied now", "Areas occupied now"),
      factHtml(accuracy.value, accuracy.label, accuracy.title, "accuracy"),
    ];
    // Day one isn't a failure (#824): while no room has finished, say how far
    // along it is rather than "0 of 9". Once all have, there is nothing to say.
    if (learned === 0 && learning.length) {
      facts.push(factHtml(`day ${Math.floor(furthest)}<span class="unit"> of ${Number(learning[0].tracker.engage_days) || 7}</span>`, learning.length > 1 ? `learning<span class="more"> routines, furthest room</span>` : `learning<span class="more"> its routine</span>`, learningTitle, "health"));
    } else if (learned < total) {
      facts.push(factHtml(`${learned}<span class="unit"> of ${total}</span>`, `<span class="more">routines </span>learned`, learningTitle, "health"));
    }
    return summaryHtml(facts, this._toCheckLine());
  },

  /**
   * "5 moments to check, most in Kitchen" at the summary's end (#788): a link
   * to that area's "Was this right?" list. Nothing while there's none.
   */
  _toCheckLine() {
    const counts = [...this._toCheck()].filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
    if (!counts.length) return "";
    const total = counts.reduce((sum, [, n]) => sum + n, 0);
    const [busiest] = counts[0];
    const where = counts.length === 1 ? `in ${escape(busiest)}` : `most in ${escape(busiest)}`;
    return `<a href="#" class="fact to-check" data-check-area="${escape(busiest)}"
      title="Moments from the last day AOD is least sure of. Saying what really happened teaches it your activities."><span class="value">${total}</span> <span class="label"><span class="more">moment${total === 1 ? "" : "s"} </span>to check, ${where}</span></a>`;
  },

  /**
   * One area on the overview, at a glance (#824): its state, its chance,
   * what it's doing and what says so. The whole tile opens the area.
   */
  _areaTile(area) {
    const occupied = Boolean(area.occupied);
    const probability = percent(area.probability);
    const { threshold: onLevel } = levels(area);
    const chip = (icon, text) =>
      `<ha-label class="status${occupied ? " occupied" : ""}" dense title="${text}"><ha-icon slot="icon" icon="${icon}"></ha-icon><span class="chip-text">${text}</span></ha-label>`;
    const status = occupied ? chip("mdi:account", "Occupied") : chip("mdi:account-off-outline", "Clear");
    // Held open by a closed door, or between the two levels: said ahead of
    // why, where it can't squeeze the room's name.
    const held = [
      area.held ? ["Door closed", "Wasp in Box: the door closed with someone inside"] : null,
      holdingText(area),
    ].filter(Boolean);
    // Only a named activity is news; "no specific activity" isn't.
    const doing = area.activity && area.activity.id !== "idle" ? activityLabel(area.activity.id) : "";
    // Why, in a few words (#824): an occupied room says which kinds of
    // sensor show it ("2 motion, media"), which is shorter than entity names
    // and never cut off; a clear room says what's usual, since naming a
    // sensor on a clear tile reads as if it says someone is there.
    const drivers = area.drivers || [];
    const fading = drivers.length && drivers.every((d) => d.decaying);
    const counts = new Map();
    for (const d of drivers) counts.set(d.input_type, (counts.get(d.input_type) || 0) + 1);
    // The two kinds with the most sensors on, so a busy room isn't cut off.
    const ranked = [...counts].sort((a, b) => b[1] - a[1]);
    const otherSensors = ranked.slice(2).reduce((sum, [, n]) => sum + n, 0);
    const kinds =
      ranked
        .slice(0, 2)
        .map(([type, n]) => `${n > 1 ? `${n} ` : ""}${typeLabel(type).toLowerCase()}`)
        .join(", ") + (otherSensors ? ` and ${otherSensors} more` : "");
    const cause = occupied && drivers.length
      ? `${fading ? "Fading: " : "From "}${escape(kinds)}`
      : // Only an hour AOD has really learned.
        area.prior_learned
        ? `Usually ${percent(area.prior)}% occupied at this time`
        : "";
    const why = held.length
      ? `${held.map(([text, title]) => `<span class="tile-held" title="${title}">${text}</span>`).join("")}${cause ? `<span class="tile-cause">${cause}</span>` : ""}`
      : cause;
    const whyTitle = [...held.map(([, title]) => title), drivers.map((d) => d.name).join(", ")].filter(Boolean).join(". ");
    return `
      <ha-card class="area-tile${occupied ? " occupied" : ""}" data-area="${escape(area.area_name)}" role="button" tabindex="0"
        aria-label="${escape(area.area_name)}: ${occupied ? "occupied" : "clear"}, ${probability}%${held.map(([text]) => `, ${text.toLowerCase()}`).join("")}"
        aria-description="${escape(peopleText(this._hass?.states, area.carried_entity_id))}">
        <div class="tile-head">
          <span class="tile-name" title="${escape(area.area_name)}">${escape(area.area_name)}</span>
          ${status}
        </div>
        <span class="probability-value">${probability}<span class="unit">%</span></span>
        <div class="tile-about">${doing ? `<div class="tile-doing"><ha-icon icon="mdi:run"></ha-icon><span>${escape(doing)}</span></div>` : ""}${
          why ? `<div class="caption tile-why${held.length ? " held" : ""}" title="${escape(whyTitle)}">${why}</div>` : ""
        }${peopleHtml(this._hass?.states, area.carried_entity_id)}</div>
        <div class="meter${occupied ? " occupied" : ""}" role="meter" title="Occupied above ${percent(onLevel)}%"
             aria-label="Occupancy probability" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${probability}"
             style="--value: ${Number(area.probability) || 0}; --threshold: ${Number(onLevel) || 0}">
          <div class="meter-fill"></div><div class="meter-threshold"></div>
        </div>
      </ha-card>`;
  },
};
