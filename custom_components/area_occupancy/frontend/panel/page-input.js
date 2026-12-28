// What a click or a key on the Occupancy page means: the one click handler for
// everything drawn in the content, and closing a card header's help. Methods
// of the page's element; area-occupancy-panel.js puts them on its class.

import { toggleRow } from "./accuracy.js";
import { stepWindow, windowStart } from "./timeline.js";
import { draftFrom, nearestPill } from "./tags.js";
import { followLink } from "./live-actions.js";
import { toggleCoverage } from "./floor-plan-coverage.js";

// How long the Overview's link to the prompts keeps them in view.
const PROMPTS_REVEAL_MS = 10000;
// How far above and below the tag row a finger still means a tag (tags.js).
const ROW_REACH = 10;

export const inputMethods = {
  // --- Interaction ---

  /** A click outside an open help closes it. */
  _closeHelp(event) {
    const path = event.composedPath?.() ?? [];
    for (const help of this._openHelps()) {
      if (!path.includes(help)) this._shutHelp(help);
    }
  },

  _openHelps() {
    return [...(this._content?.querySelectorAll?.("details.help[open]") ?? [])];
  },

  _shutHelp(help) {
    help.open = false;
    // Forgotten now: a redraw may come before `toggle` fires.
    this._open.delete(help.dataset.key);
  },

  /**
   * Escape closes any open help, unless a dialog is up or something else took
   * the key: a drag stops it on the way here, the rest prevent its default,
   * some only after this hears it, so look once it has been round them all.
   */
  _escapeHelp(event) {
    if (event.key !== "Escape" || this._sheet?.isConnected || this._tagEditor?.isConnected) return;
    // From the panel, or with the focus nowhere; never from HA's own dialogs.
    const from = event.composedPath();
    const nowhere = from[0] === globalThis.document?.body;
    if (!nowhere && !from.includes(this)) return;
    const focus = this.shadowRoot.activeElement;
    setTimeout(() => {
      if (event.defaultPrevented) return;
      for (const help of this._openHelps()) {
        if (!focus || help.contains(focus)) help.querySelector("summary").focus();
        this._shutHelp(help);
      }
    });
  },

  /**
   * What was clicked; for a finger in the tag row's reach, the nearest pill,
   * whatever button the browser moved the tap to (#1023).
   */
  _tapped(event) {
    const at = this._tapAt;
    // detail 0 is a keyboard's click, which means what it is on. A tap is not
    // the row's on an open help over it, or outside the card (a tab that the
    // row has scrolled under). The legend's keys may sit outside .timeline.
    const target = event.target;
    if (!at || event.type !== "click" || event.detail === 0 || !target.closest(".timeline-card") || target.closest(".help, .help-text")) return target;
    const row = this._content.querySelector(".tag-row");
    const box = row?.getBoundingClientRect();
    if (!box || at.y < box.top - ROW_REACH || at.y > box.bottom + ROW_REACH) return event.target;
    const pills = [...row.querySelectorAll(".tag-pill")];
    return pills[nearestPill(pills.map((pill) => pill.getBoundingClientRect()), at.x)] ?? event.target;
  },

  _onClick(event) {
    // A neighbour suggestion's button on the floor plan (#934).
    const neighbourButton = event.target.closest("[data-neighbour-suggestion]");
    if (neighbourButton) {
      if (event.type === "click") this._actOnSuggestion(neighbourButton.dataset.neighbourSuggestion, neighbourButton.dataset.key);
      return;
    }
    const target = this._tapped(event);
    const suggestion = target.closest("[data-suggestion]");
    if (suggestion) {
      if (event.type !== "click") return;
      const s = this._tags.suggestions[Number(suggestion.dataset.suggestion)];
      if (s && this._timelineSource()?.detail?.area_id === this._tags.suggestionsArea) {
        this._openTagEditor(draftFrom(s));
      }
      return;
    }
    if (event.target.closest("[data-auto]")) {
      if (event.type === "click") this._openAuto();
      return;
    }
    const guide = event.target.closest("[data-bermuda]");
    if (guide) {
      if (event.type === "click") this._openBermuda("[data-bermuda]", guide.dataset.bermuda);
      return;
    }
    if (event.target.closest("[data-house]")) {
      if (event.type === "click") this._openHouse();
      return;
    }
    if (event.target.closest("[data-setup]")) {
      if (event.type === "click") this._openSetup();
      return;
    }
    if (event.target.closest("[data-settings]")) {
      if (event.type === "click") this._openSettings();
      return;
    }
    const sectionTab = event.target.closest("[data-section]");
    if (sectionTab) {
      // Enter and Space arrive as clicks on a button.
      if (event.type === "click") this._showSection(sectionTab.dataset.section);
      return;
    }
    if (event.target.closest("[data-prompts-toggle]")) {
      if (event.type !== "click") return;
      this._prompts.open = !this._prompts.open;
      this._renderContent();
      return;
    }
    const answer = event.target.closest("[data-prompt-yes], [data-prompt-edit]");
    if (answer) {
      if (event.type !== "click") return;
      const yes = answer.hasAttribute("data-prompt-yes");
      this._answerPrompt(Number(yes ? answer.dataset.promptYes : answer.dataset.promptEdit), yes);
      return;
    }
    if (event.target.closest("[data-tag-accept-all]")) {
      if (event.type !== "click") return;
      this._acceptAll();
      return;
    }
    const tagPill = target.closest("[data-tag-id]");
    if (tagPill) {
      if (event.type !== "click") return;
      const tag = this._tags.list.find((t) => t.id === tagPill.dataset.tagId);
      if (tag) {
        this._openTagEditor({
          tag_id: tag.id,
          start: Date.parse(tag.start),
          end: tag.end ? Date.parse(tag.end) : null,
          occupied: tag.occupied,
          activities: [...(tag.activities || [])],
          note: tag.note || "",
          // Its stored times, to the microsecond, kept while untouched.
          orig: { start: tag.start, end: tag.end },
        });
      }
      return;
    }
    if (event.target.closest("[data-tag-new]")) {
      if (event.type !== "click") return;
      // The last half hour of the window shown, as a start to adjust.
      const end = Math.min(Date.now(), this._timelineEnd ?? Date.now());
      this._openTagEditor({ start: Math.round((end - 30 * 60e3) / 60e3) * 60e3, end: Math.round(end / 60e3) * 60e3, occupied: true });
      return;
    }
    if (followLink(event)) return;
    const planAction = event.target.closest("[data-plan-action]");
    if (planAction) {
      if (event.type !== "click") return;
      if (planAction.dataset.planAction === "arrange") {
        this._plan.editing = !this._plan.editing;
        this._renderPlanFrame();
      } else if (planAction.dataset.planAction === "auto") {
        if (this._arrangeLosses()) this._askArrange(true);
        else this._autoArrange();
      } else if (planAction.dataset.planAction === "auto-go") {
        this._autoArrange();
      } else if (planAction.dataset.planAction === "auto-keep") {
        this._askArrange(false);
      } else if (planAction.dataset.planAction === "outlines") {
        this._toggleOutlines();
      } else if (planAction.dataset.planAction === "sketch") {
        this._restoreSketch();
      } else if (planAction.dataset.planAction === "devices") {
        this._toggleOutlines("devices");
      } else if (planAction.dataset.planAction === "coverage") {
        const on = toggleCoverage(this._plan);
        planAction.textContent = `${on ? "Hide" : "Show"} coverage`;
        const plan = this._planElement();
        if (plan) {
          plan.coverage = on;
          plan._renderDrawn();
        }
      }
      return;
    }
    const rangeButton = event.target.closest("button[data-range]");
    if (rangeButton) {
      // Buttons fire click for Enter and Space themselves.
      if (event.type !== "click") return;
      // The range already shown: nothing to do (a chosen calendar day must
      // stay that day, not become a centred 24 h window).
      if (rangeButton.dataset.range === this._range) return;
      // Looking back, the new range keeps the same moment in the middle;
      // live stays live. From the stored range and end, not the drawn
      // model, so a change made while history is loading keeps it too.
      const end = this._timelineEnd;
      const centre = end !== null ? (windowStart(this._range, end) + end) / 2 : null;
      this._zoomTo(rangeButton.dataset.range, centre);
      return;
    }
    const navButton = event.target.closest("button[data-nav]");
    if (navButton) {
      if (event.type !== "click" || navButton.disabled) return;
      const step = navButton.dataset.nav;
      this._setTimelineEnd(
        step === "now" ? null : stepWindow(this._timelineEnd, this._range, step === "prev" ? -1 : 1)
      );
      return;
    }
    const pickDate = event.target.closest("button[data-pick-date]");
    if (pickDate) {
      if (event.type !== "click") return;
      const input = this._dateProxy;
      const box = pickDate.getBoundingClientRect();
      input.style.left = `${box.left}px`;
      input.style.top = `${box.bottom}px`;
      input.max = pickDate.dataset.max;
      input.value = pickDate.dataset.value;
      try {
        input.showPicker();
      } catch {
        // No showPicker (older browsers): show the field so it can be typed into.
        input.classList.add("typed");
        input.focus();
      }
      return;
    }
    const seriesGroup = event.target.closest("button[data-series-group]");
    if (seriesGroup) {
      if (event.type === "click") this._toggleSeriesGroup(seriesGroup.dataset.seriesGroup);
      return;
    }
    const seriesToggle = event.target.closest("button[data-series-toggle]");
    if (seriesToggle) {
      if (event.type === "click") this._toggleSeries(seriesToggle.dataset.seriesToggle);
      return;
    }
    const backfill = event.target.closest("[data-backfill]");
    if (backfill) {
      if (event.type === "click") this._backfill(backfill.dataset.backfill);
      return;
    }
    const setThreshold = event.target.closest("[data-set-threshold]");
    if (setThreshold) {
      if (event.type === "click") this._setThreshold(setThreshold.dataset.setThreshold, setThreshold.dataset.value);
      return;
    }
    const checkLink = event.target.closest("[data-check-area]");
    if (checkLink) {
      // The area's "Was this right?" list, opened (#788).
      if (event.type === "keydown" && event.key !== "Enter") return;
      event.preventDefault();
      this._areaName = checkLink.dataset.checkArea;
      this._detail = null;
      this._prompts.open = true;
      this._section = "timeline";
      this._showTab("area");
      this._revealedAt = undefined;
      this._toPrompts = Date.now() + PROMPTS_REVEAL_MS;
      this._revealPrompts();
      return;
    }
    const tabLink = event.target.closest("[data-tab]");
    if (tabLink) {
      // Enter follows the link as a click does; other keys (Space scrolls)
      // are left alone. Cancelling the keydown also cancels the browser's own
      // click from Enter, so it has to switch here (#824 review).
      if (event.type === "keydown" && event.key !== "Enter") return;
      event.preventDefault();
      this._showTab(tabLink.dataset.tab);
      return;
    }
    const neighbourRoom = event.target.closest("[data-neighbour-area]");
    if (neighbourRoom) {
      // A button, so Enter and Space arrive as clicks. Already on the Area tab.
      if (event.type !== "click") return;
      this._selectArea(neighbourRoom.dataset.neighbourArea);
      // The button goes with the old room: keep the keyboard on the new one's tab.
      this._areaPicker?.querySelector("ha-tab-group-tab[active]")?.focus();
      return;
    }
    const unfold = event.target.closest("[data-acc-toggle]");
    if (unfold) {
      // A button, so Enter and Space arrive as clicks.
      if (event.type === "click") toggleRow(unfold, this._open);
      return;
    }
    const areaLink = event.target.closest("[data-area]");
    if (areaLink) {
      event.preventDefault();
      if (this._tab === "health") this._section = this._healthSection(areaLink);
      this._areaName = areaLink.dataset.area;
      this._detail = null;
      this._showTab("area");
      return;
    }
    const row = event.target.closest("li[data-entity]");
    // A click anywhere on the row; Enter or Space on a control inside it.
    if (row && (event.type === "click" || event.target.closest("[data-more]"))) {
      event.preventDefault?.();
      this._moreInfo(row.dataset.entity);
    }
  },
};
