// The Floor plan tab's wiring: fetching and saving the plan, what its editors
// send, the card round the floor-plan element (floor-plan.js) and the
// neighbour suggestions. Methods of the page's element;
// area-occupancy-panel.js puts them on its class.

import { alertHtml, escape, loadingHtml } from "./html.js";
import { plural } from "./format.js";
import { connectionLost, errorText } from "./errors.js";
import { GUIDE_BUTTON, guideWanted, receiverNote } from "./bermuda-plan-notes.js";
import { lost, unsaved } from "./floor-plan-trace.js";
import { coverageOn, sighted } from "./floor-plan-coverage.js";
import { DEVICES_SLOT, planState } from "./plan-devices.js";
import { partedDoors } from "./opening-edit.js";
import { drawnBy, isDrawn } from "./plan-geometry.js";
import { SETUP, SETUP_SAVE } from "./page-sheets.js";

const FLOOR_PLAN = "area_occupancy/floor_plan";
const FLOOR_PLAN_SAVE = "area_occupancy/floor_plan/save";
const FLOOR_PLAN_MOVE_AREA = "area_occupancy/floor_plan/move_area";
const FLOOR_PLAN_DISMISS = "area_occupancy/floor_plan/dismiss_suggestion";
const FLOOR_PLAN_OUTLINE = "area_occupancy/floor_plan/save_outline";
const FLOOR_PLAN_OSM_MOVE = "area_occupancy/floor_plan/osm_move";
const FLOOR_PLAN_OPENING = "area_occupancy/floor_plan/save_opening";
const FLOOR_PLAN_DELETE_OPENING = "area_occupancy/floor_plan/delete_opening";
const FLOOR_PLAN_DELETE_ROOM = "area_occupancy/floor_plan/delete_room";
const FLOOR_PLAN_RESKETCH = "area_occupancy/floor_plan/resketch_floor";

export const planMethods = {
  /** Go to the floor plan, with **Place devices** open. */
  async _showPlan() {
    this._showTab("plan");
    await this._fetchPlan();
    const state = this._plan;
    if (state.devices || !state.data) return;
    state.outlines = false;
    await this._toggleOutlines("devices");
  },

  // --- Floor plan ---

  _planElement() {
    return this._content?.querySelector("aod-floor-plan") ?? null;
  },

  /**
   * The plan again, quietly: another admin's change reaches an open page
   * (#937). Never under a drag, something being typed or a room editor;
   * then it waits for the next overview.
   */
  _refreshPlan() {
    const state = this._plan;
    if (this._tab !== "plan" || !state.data) return;
    state.stale = Boolean(state.loading || state.saving || this._planBusy());
    if (state.stale) return;
    state.quiet = true;
    this._fetchPlan();
  },

  _planBusy() {
    const { outlines, editing, tray } = this._plan;
    const field = tray?.shadowRoot?.activeElement;
    const typed = field?.defaultValue !== undefined && field.value !== field.defaultValue;
    return Boolean(outlines || editing || typed || tray?._dragging || this._planElement()?.busy);
  },

  /**
   * Rooms, floors, neighbours and the saved layout (when the tab opens, or
   * again after one in flight): settles once it's in.
   */
  _fetchPlan() {
    const state = this._plan;
    if (!this._hass) return Promise.resolve();
    if (state.loading) {
      // One in flight may be answered too late to count: fetch again after.
      state.again = true;
      return state.pending ?? Promise.resolve();
    }
    state.pending = this._fetchPlanOnce().finally(() => {
      if (!state.loading) state.pending = null;
    });
    return state.pending;
  },

  async _fetchPlanOnce() {
    const state = this._plan;
    state.loading = true;
    state.fetchedAt = Date.now();
    // A quiet fetch changes the page only if the plan has.
    const quiet = state.quiet;
    state.quiet = false;
    let unchanged = false;
    // An edit made while this is in flight is newer than its reply.
    const revision = state.revision ?? 0;
    try {
      const data = await this._hass.callWS({ type: FLOOR_PLAN });
      // Drawn or sketched is the fetched plan's: a save then rewrites the
      // rectangles before the next fetch, and mustn't flip the card.
      data.drawn = isDrawn(data);
      data.bermuda = this._bermuda;
      // A reply older than an edit, or than a save still in flight, is
      // dropped and fetched again once the saves settle: it may hold news
      // the edit didn't (another tool's plan now being the one drawn, say).
      if (quiet && state.data && (this._planBusy() || JSON.stringify(data) === JSON.stringify(state.data))) {
        // Begun on meanwhile: left for the next overview.
        state.stale = this._planBusy();
        unchanged = !state.error;
      } else if (!state.data || (!state.saving && (state.revision ?? 0) === revision)) {
        // A room just reshaped may have left a door leading nowhere.
        if (state.reshaped && state.data) data.notice = partedDoors(state.data, data);
        state.reshaped = false;
        // The first device placed turns the sketch into the drawn plan: said once.
        if (state.devices && state.data && !state.data.drawn && data.drawn && data.placements?.length) {
          state.note = data.notice = "The plan is now drawn as it is, not sketched: devices need rooms that stay put.";
        }
        state.data = data;
        // Nothing is saved from a drawn plan: an old save's error is moot.
        if (data.drawn) state.saveError = null;
      } else {
        state.again = true;
      }
      state.error = null;
    } catch (err) {
      // Unasked for, its failure is no news: the next one tries again.
      if (quiet && state.data) unchanged = true;
      else state.error = errorText(err);
    } finally {
      state.loading = false;
    }
    if (state.again && !state.saving) {
      state.again = false;
      // Chained, so whoever waits on this fetch waits for that one too.
      await this._fetchPlanOnce();
      return;
    }
    if (this._tab === "plan" && !unchanged) this._renderContent();
  },

  /**
   * Whether the plan is drawn only because areas were taken off it, so the
   * sketch can be had back without adding them again.
   */
  _sketchHidden() {
    const data = this._plan.data;
    return Boolean(this._hass?.user?.is_admin && data?.areas_removed && !isDrawn({ ...data, areas_removed: false }));
  },

  /** Back to the sketch, the arrangement as it was: it shows every area. */
  async _restoreSketch() {
    const { data } = this._plan;
    this._plan.outlines = false;
    this._plan.selection = null;
    await this._savePlan(data.rooms ?? {}, data.measured ?? [], { forget_removed: true });
    await this._fetchPlan();
    this._renderPlanFrame();
  },

  /** Keep where the rooms are now; {} goes back to the automatic layout. */
  async _savePlan(rooms, measured = [], more = {}) {
    const state = this._plan;
    state.suggestDone = null;
    state.revision = (state.revision ?? 0) + 1;
    // In place: the element has drawn the move already, and keeping the
    // same object keeps it (and the focus on the moved room) on the next
    // refresh. Only a change in the save's outcome redraws the card.
    if (state.data) {
      state.data.rooms = rooms;
      state.data.measured = measured;
    }
    const before = state.saveError;
    state.saving = (state.saving ?? 0) + 1;
    try {
      await this._hass.callWS({ type: FLOOR_PLAN_SAVE, rooms, measured, ...more });
      state.saveError = null;
    } catch (err) {
      state.saveError = errorText(err);
      // Refused: the plan may have changed under the page (another tool's plan
      // is now the one drawn, say), so show the server's own, once no
      // other save is on its way.
      state.again = true;
    } finally {
      state.saving -= 1;
    }
    if (state.again && !state.saving && !state.loading) {
      state.again = false;
      this._fetchPlan();
    }
    if (this._tab === "plan" && state.saveError !== before) this._renderPlanFrame();
  },

  /**
   * Into or out of editing room shapes (#931). A sketch not saved yet is
   * saved first, so every room it shows is on the plan to be reshaped.
   */
  async _toggleOutlines(mode = "outlines") {
    const state = this._plan;
    state[mode] = !state[mode];
    state.editing = state.asking = false;
    if (state.tray) state.tray.asking = false;
    state.selection = state.picked = state.holding = state.unplacedFor = state.unplaced = state.focus = null;
    state.placing = [];
    state.note = "";
    // Done closes the outline's panel: the next lookup is asked for anew.
    this._osm = null;
    if (state[mode] && state.data && !state.data.drawn) {
      const plan = this._planElement();
      const rooms = plan?.rooms;
      if (rooms && Object.keys(rooms).length) {
        // Its doors go with it, as guesses (#1013).
        await this._savePlan(rooms, state.data.measured ?? [], { doors: plan.doors });
        // Not saved: the sketch stays as it was, and so does the button.
        if (state.saveError) {
          state[mode] = false;
          this._renderPlanFrame();
          return;
        }
      }
      // The plan as saved, before its rooms can be reshaped or added.
      await this._fetchPlan();
    }
    this._renderPlanFrame();
  },

  /**
   * Keep one room, new or changed: save_outline's own fields (room_id, or
   * what a new one is of). The server checks it first.
   */
  async _saveOutline({ seq, traced, ...room }) {
    if (!Array.isArray(room.points)) return;
    this._plan.reshaped = true;
    await this._changePlan(
      { type: FLOOR_PLAN_OUTLINE, ...room, measured: Boolean(room.measured) },
      seq,
      (reply) => {
        // A drawn room is done with once it's kept, a redrawn one too (#942).
        if (traced || !room.room_id) this._planElement()?.roomSaved(reply.room_id, seq);
      },
      // A drawing whose reply was lost may still have been saved: look first.
      (_text, err) => traced && connectionLost(err) && this._checkDrawn(seq)
    );
  },

  /**
   * The connection dropped as a drawn room was saved (#942). Once it's back,
   * fetch the plan: the editor finishes if the room is there, and otherwise
   * offers to try again. True when that's in hand.
   */
  _checkDrawn(seq) {
    const drawing = () => {
      const trace = (this._planElement()?.selection ?? this._plan.selection)?.trace;
      return trace?.seq === seq ? trace : null;
    };
    const connection = this._hass.connection;
    if (!drawing() || !connection) return false;
    lost(drawing());
    this._planElement()?._renderDrawn();
    this._onReconnect("drawn", async () => {
      await this._fetchPlan();
      const trace = drawing();
      if (!trace) return;
      unsaved(trace);
      this._planElement()?._renderDrawn();
    });
    return true;
  },

  async _deleteRoom({ room_id: roomId, seq }) {
    if (!roomId) return;
    await this._changePlan({ type: FLOOR_PLAN_DELETE_ROOM, room_id: roomId }, seq);
  },

  /** Put a floor's rooms back to the sketch (#930), in one save. */
  async _resketchFloor({ floor_id: floorId, rooms, openings, measured, doors, seq }) {
    if (!floorId || !rooms) return;
    // A door on a room that stays may have led into one that moves.
    this._plan.reshaped = true;
    let more = false;
    await this._changePlan({ type: FLOOR_PLAN_RESKETCH, floor_id: floorId, rooms, openings, measured, doors }, seq, undefined, (_text, err) => {
      this._plan.reshaped = false;
      more = err.code === "more_to_lose";
    });
    if (!more) return;
    await this._fetchPlan();
    this._planElement()?.askAgain(floorId, seq);
  },

  /**
   * Keep a move of the house outline (#948). One at a time: each says what it
   * moved from, which is what the one before it left.
   */
  _moveOsmOutline({ seq, ...move }) {
    const before = this._osmMoving ?? Promise.resolve();
    const send = () => {
      this._osmMoving = before.catch(() => {}).then(() => this._hass.callWS({ type: FLOOR_PLAN_OSM_MOVE, ...move }));
      return this._osmMoving;
    };
    return this._changePlan(send, seq, undefined, (_, err) => {
      // The fetch that follows may find no connection: ask again when there is one.
      if (connectionLost(err)) this._onReconnect("outline", () => this._fetchPlan());
    });
  },

  /** Place a door or window, or keep a change to one; the server checks it. */
  async _saveOpening({ opening, seq }) {
    if (!opening) return;
    await this._changePlan({ type: FLOOR_PLAN_OPENING, opening }, seq, (reply) =>
      this._planElement()?.openingSaved(reply.opening, seq)
    );
  },

  async _deleteOpening({ opening_id: openingId, seq }) {
    if (!openingId) return;
    await this._changePlan({ type: FLOOR_PLAN_DELETE_OPENING, opening_id: openingId }, seq);
  },

  /** Send one change from the plan's editors, then show the plan as saved. */
  async _changePlan(message, seq, kept, refused) {
    const state = this._plan;
    state.suggestDone = null; // where a room went is old news once the plan changes
    state.revision = (state.revision ?? 0) + 1;
    state.saving = (state.saving ?? 0) + 1;
    try {
      // A function sends its own, as a picture's upload does (#941).
      const reply = await (typeof message === "function" ? message() : this._hass.callWS(message));
      kept?.(reply);
    } catch (err) {
      const text = connectionLost(err) ? "The connection to Home Assistant dropped. Check the plan, then try again." : errorText(err);
      // A caller that shows the refusal itself says so with true.
      if (refused?.(text, err) !== true) {
        // A change to one room is replaced by a later one; nothing else is.
        const replaced = message.type === FLOOR_PLAN_OUTLINE && Boolean(message.room_id);
        this._planElement()?.outlineRefused(text, seq, !replaced);
      }
    } finally {
      state.saving -= 1;
    }
    // The plan as saved: the new shape, the frame round it, the labels.
    state.again = true;
    if (!state.saving && !state.loading) {
      state.again = false;
      this._fetchPlan();
    }
  },

  /** Redraw the plan's card around a fresh element (its buttons changed). */
  _renderPlanFrame() {
    const plan = this._planElement();
    // Once it's removed, what was picked and typed can't be asked of it.
    if (plan && this._plan.outlines) this._plan.selection = plan.selection;
    if (plan) this._plan.zoomed = plan.zoomed;
    if (plan) plan.remove(); // the fast path in _renderContent no longer applies
    this._renderContent();
  },

  /**
   * What the plan's card shows round the floor plan: while it's unchanged,
   * a refetched plan can go to the element in place (editing shapes).
   */
  _planFrameKey() {
    const state = this._plan;
    const data = state.data;
    if (!data) return "";
    return JSON.stringify([data.source, data.drawn, Boolean(data.location_held), !state.outlines && this._sketchHidden(), state.saveError, state.suggestError, state.suggestDone, data.neighbour_suggestions ?? [], state.asking && this._arrangeLosses(), drawnBy(data) ? receiverNote(data) : "", guideWanted(data)]);
  },

  /**
   * What Auto arrange would forget, in words: "" when there is nothing, as
   * on a sketch nobody has arranged or measured.
   */
  _arrangeLosses() {
    const data = this._plan.data;
    const rooms = Object.keys(data?.rooms ?? {}).length;
    const measured = data?.measured?.length ?? 0;
    // It forgets the deleted assumed doors too (#1013): they come back.
    const deleted = data?.decided_doors?.length ? "your choice of which assumed doors to leave out" : "";
    return [measured ? plural(measured, "measurement") : "", rooms ? `the saved place${rooms === 1 ? "" : "s"} of ${plural(rooms, "room")}` : "", deleted]
      .filter(Boolean)
      .join(", ")
      .replace(/, ([^,]*)$/, " and $1");
  },

  _arrangeQuestion(losses) {
    return `Sketch the whole plan again? You'll lose ${losses}. Your areas, their floors and neighbours stay as they are. This can't be undone.`;
  },

  /** Ask about Auto arrange, or stop asking: the safe answer has the focus. */
  _askArrange(asking) {
    this._plan.asking = asking;
    this._renderPlanFrame();
    this._focusPlanAction(asking ? "auto-keep" : "auto");
  },

  _focusPlanAction(action) {
    const focus = () => this._content?.querySelector(`[data-plan-action="${action}"]`)?.focus();
    // A card's slot renders a frame or two after it is made.
    if (globalThis.requestAnimationFrame) requestAnimationFrame(() => requestAnimationFrame(focus));
    else focus();
  },

  /** The automatic layout is what an unarranged plan shows: forget the saved rooms. */
  _autoArrange() {
    this._plan.editing = this._plan.asking = false;
    this._savePlan({}).then(() => {
      // The server has forgotten the deleted doors: the sketch shows them now.
      if (!this._plan.saveError) delete this._plan.data?.decided_doors;
      this._renderPlanFrame();
      this._focusPlanAction("auto");
    });
  },

  _renderPlan() {
    const state = this._plan;
    state.frameKey = this._planFrameKey();
    if (!state.data) {
      if (state.error) {
        return alertHtml("error", "Could not load the floor plan", state.error);
      }
      return loadingHtml();
    }
    const admin = Boolean(this._hass?.user?.is_admin);
    // The stored plan drawn as it is (#970): read-only here, so no arranging.
    const drawn = state.data.drawn ?? isDrawn(state.data);
    // A drawn plan has no arranging: leave it, or rooms stop opening and
    // the arranging help stays with no button to close it.
    if (drawn) state.editing = false;
    const tool = drawnBy(state.data);
    // Shapes are edited on AOD's own plan only; another tool's is edited there.
    if (tool) state.outlines = false;
    // Devices are placed by admins, on AOD's own plan.
    if (tool || !admin) state.devices = false;
    const noNeighbours = !drawn && state.data.areas.every((a) => !a.neighbours.length);
    const buttons = [];
    if (admin && !drawn && !state.outlines && !state.devices) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="arrange">${state.editing ? "Done" : "Arrange rooms"}</ha-button>`,
        `<ha-button appearance="plain" data-plan-action="auto"
            title="Forget the arrangement and any measurements, and sketch the plan again">Auto arrange</ha-button>`
      );
    }
    if (admin && !tool && !state.editing && !state.devices) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="outlines"
            title="Give rooms any shape, and place doors and windows">${state.outlines ? "Done" : "Edit plan"}</ha-button>`
      );
    }
    if (drawn && !tool && !state.outlines && !state.devices && this._sketchHidden()) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="sketch"
            title="Show every area again, in the sketch">Back to the sketch</ha-button>`
      );
    }
    if (admin && !tool && !state.editing && !state.outlines) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="devices">${state.devices ? "Done" : "Place devices"}</ha-button>`
      );
    }
    // Until a device is ticked: a note about receivers has its own button.
    const note = tool && admin ? receiverNote(state.data) : "";
    if (admin && !note && !state.editing && !state.outlines && !state.devices && guideWanted(state.data)) {
      buttons.push(GUIDE_BUTTON);
    }
    // Cones are of the drawn plan, and out of the way while rooms are edited.
    if ((drawn || state.devices) && !state.outlines && (state.devices || (state.data.placements || []).some(sighted))) {
      buttons.push(
        `<ha-button appearance="plain" data-plan-action="coverage"
            title="What motion sensors, presence sensors and cameras can see">${coverageOn(state) ? "Hide" : "Show"} coverage</ha-button>`
      );
    }
    // Nothing left to lose, or no sketch any more: nothing to ask about.
    const losses = state.asking && admin && !drawn && !state.outlines && !state.devices ? this._arrangeLosses() : "";
    state.asking = Boolean(losses);
    let ask = "";
    if (losses) {
      // The question stands for the buttons until it's answered.
      buttons.length = 0;
      ask = `<div class="plan-ask" role="alertdialog" aria-label="Sketch the plan again?" aria-describedby="plan-ask-says">
          <span id="plan-ask-says">${escape(this._arrangeQuestion(losses))}</span>
          <ha-button appearance="plain" data-plan-action="auto-go">Auto arrange</ha-button>
          <ha-button appearance="plain" data-plan-action="auto-keep">Keep</ha-button>
        </div>`;
    }
    return `
      <div class="section">
        <ha-card class="plan-card" tabindex="-1" role="region" aria-label="Floor plan">
          <div class="card-content">
            <h1 class="visually-hidden">Floor plan</h1>
            <aod-floor-plan>
              <div class="plan-actions" slot="actions">${buttons.join("")}</div>
              ${state.saveError ? `<ha-alert slot="alert" alert-type="warning" title="Couldn't save the layout">${escape(state.saveError)}</ha-alert>` : ""}
              <div slot="ask">${ask}
                ${noNeighbours ? `<ha-alert alert-type="info">No neighbours set, so rooms stand apart: add them in each area's Adjacent Areas.</ha-alert>` : ""}
              </div>
              ${tool ? `<p class="secondary" slot="side">To change the plan, edit it in ${tool}.</p>` : ""}
              ${note}
              ${state.outlines ? `<p class="secondary" slot="side">Changes save for everyone at once, with no undo.</p>` : ""}
              ${admin && (state.outlines || (tool && state.data.location_held)) ? `<div data-osm-slot slot="side"></div>` : ""}
              ${state.devices ? DEVICES_SLOT : ""}
              <div slot="side">${admin ? this._renderPlanSuggestions() : ""}</div>
            </aod-floor-plan>
          </div>
        </ha-card>
      </div>`;
  },

  /**
   * Where the plan's doors and the areas' neighbours disagree (#934), and
   * areas drawn on another floor than their own (#1194), each with a fix and a
   * way to stop being asked. Nothing changes until a button is pressed.
   */
  _renderPlanSuggestions() {
    const state = this._plan;
    // The sketch goes by Home Assistant's floors already.
    const list = (state.data.neighbour_suggestions || []).filter((s) => s.kind !== "floor" || state.data.drawn);
    if (!list.length && !state.suggestError && !state.suggestDone) return "";
    const nameOf = new Map(state.data.areas.map((a) => [a.area_id, a.area_name]));
    const name = (id) => `<b>${escape(nameOf.get(id) ?? id)}</b>`;
    const tool = drawnBy(state.data);
    const kinds = {
      add: ["mdi:door-open", "Make neighbours"],
      no_door: ["mdi:wall", "Not neighbours"],
      floor: ["mdi:stairs", "Move room"],
    };
    const rows = list
      .map((s) => {
        const [a, b] = s.areas;
        const [icon, fix] = kinds[s.kind] ?? kinds.no_door;
        const busy = state.suggestBusy === s.key ? " disabled" : "";
        const text =
          s.kind === "floor"
            ? `<b>${escape(s.area_name)}</b> is on ${escape(s.to)} in Home Assistant, but drawn on ${escape(s.from)}.`
            : s.kind === "add"
            ? `${name(a)} and ${name(b)}: a door joins them on the plan, but they aren't set as neighbours.`
            : `${name(a)} and ${name(b)} are set as neighbours, but no door joins them on the plan.
               <span class="secondary">If a door or opening joins them, add it${tool ? ` in ${tool}` : " to the plan"} instead.</span>`;
        return `
          <div class="plan-suggestion">
            <ha-icon icon="${icon}"></ha-icon>
            <div class="plan-suggestion-text">${text}</div>
            <div class="plan-suggestion-actions">
              <ha-button appearance="plain" data-neighbour-suggestion="apply" data-key="${escape(s.key)}"${busy}>${fix}</ha-button>
              <ha-button appearance="plain" data-neighbour-suggestion="dismiss" data-key="${escape(s.key)}"${busy}>Dismiss</ha-button>
            </div>
          </div>`;
      })
      .join("");
    return `
      <ha-card class="plan-suggestions" tabindex="-1">
        <div class="card-header">${list.some((s) => s.kind === "floor") || (!list.length && state.suggestDone) ? "Suggestions" : "Doors and neighbours"}</div>
        <div class="card-content">
          ${state.suggestDone ? `<ha-alert alert-type="info" role="status">${escape(state.suggestDone)}</ha-alert>` : ""}
          ${state.suggestError ? `<ha-alert alert-type="warning" title="Couldn't make that change">${escape(state.suggestError)}</ha-alert>` : ""}
          ${rows}
        </div>
      </ha-card>`;
  },

  /** Apply or dismiss one neighbour suggestion, then fetch the plan again. */
  async _actOnSuggestion(action, key) {
    const state = this._plan;
    const suggestion = (state.data?.neighbour_suggestions || []).find((s) => s.key === key);
    if (!suggestion || state.suggestBusy) return;
    state.suggestBusy = key;
    state.suggestError = state.suggestDone = null;
    this._renderPlanFrame();
    try {
      if (action === "dismiss") {
        await this._hass.callWS({ type: FLOOR_PLAN_DISMISS, key });
      } else if (suggestion.kind === "floor") {
        const { aside } = await this._hass.callWS({ type: FLOOR_PLAN_MOVE_AREA, area_id: suggestion.areas[0] });
        if (aside) {
          state.suggestDone = `${suggestion.area_name} is beside the other rooms on ${suggestion.to}, as another room was in its place. Drag it into place in Edit plan.`;
        }
      } else {
        const [a, b] = suggestion.areas;
        // Each area's neighbours as saved now, not as the plan was fetched:
        // an earlier change, here or elsewhere, mustn't be written back over.
        const saved = async (id) => (await this._hass.callWS({ type: SETUP, area_id: id })).adjacent_areas ?? [];
        const keep = (id, list) => {
          const area = state.data.areas.find((x) => x.area_id === id);
          if (area) area.neighbours = [...list];
        };
        if (suggestion.kind === "add") {
          // Neighbours are mutual: saving one side sets the other too.
          const list = [...new Set([...(await saved(a)), b])];
          await this._hass.callWS({ type: SETUP_SAVE, area_id: a, adjacent_areas: list });
          keep(a, list);
          keep(b, [...new Set([...(state.data.areas.find((x) => x.area_id === b)?.neighbours ?? []), a])]);
        } else {
          // Either side listing the other makes them neighbours. One save
          // clears both (neighbours are mirrored), so stop at the first: a
          // second could undo someone restoring the pair meanwhile.
          for (const [from, to] of [[a, b], [b, a]]) {
            const list = await saved(from);
            if (!list.includes(to)) continue;
            await this._hass.callWS({ type: SETUP_SAVE, area_id: from, adjacent_areas: list.filter((n) => n !== to) });
            break;
          }
          for (const [from, to] of [[a, b], [b, a]]) {
            keep(from, (state.data.areas.find((x) => x.area_id === from)?.neighbours ?? []).filter((n) => n !== to));
          }
        }
      }
      // Gone from the list now; the fetch below brings the server's own.
      state.data.neighbour_suggestions = state.data.neighbour_suggestions.filter((s) => s.key !== key);
    } catch (err) {
      state.suggestError = errorText(err);
    } finally {
      state.suggestBusy = null;
    }
    this._renderPlanFrame();
    // Keep the keyboard's place: the same button after a failure, else the
    // next suggestion, else the card. A frame later, once the new card has
    // rendered its buttons (one not yet rendered can't take focus).
    requestAnimationFrame(() => {
      const root = this._content;
      // Only when focus was lost with the old button, not moved on (to
      // another control here, or the sidebar).
      if (!root || this.shadowRoot.activeElement || this._focusLeft()) return;
      const again = state.suggestError
        ? root.querySelector(`[data-neighbour-suggestion="${CSS.escape(action)}"][data-key="${CSS.escape(key)}"]`)
        : null;
      const target =
        again || root.querySelector("[data-neighbour-suggestion]") || root.querySelector("ha-card.plan-suggestions") || root.querySelector("ha-card.plan-card");
      try {
        target?.focus({ preventScroll: true });
      } catch {
        // Not rendered yet after all: focus stays on the page.
      }
    });
    this._fetchPlan();
  },

  /** Hand a new floor plan element everything it draws from. */
  _fillPlan(plan, selection) {
    // Home Assistant first: the editor lists its floors as it draws.
    if (this._hass) plan.hass = this._hass;
    // Areas next: a plan given its rooms then notes no movement.
    plan.areas = this._data?.areas ?? [];
    plan.outlines = Boolean(this._plan.outlines);
    planState(this._plan, plan);
    plan.zoomed = this._plan.zoomed;
    plan.selection = selection;
    plan.plan = this._plan.data;
    plan.editing = this._plan.editing;
  },
};
