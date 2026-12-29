// The dialogs the Occupancy page puts up: area settings, sensors and rooms,
// people and house, auto setup and the Bermuda guide, and what each saves. The
// tag editor is in page-tags.js. Methods of the page's element;
// area-occupancy-panel.js puts them on its class.

import { callWhenLoaded, errorText } from "./errors.js";
import { additionsByArea } from "./auto.js";

export const SETUP = "area_occupancy/area/setup";
export const SETUP_SAVE = "area_occupancy/area/setup/save";
const HOUSE = "area_occupancy/house";
const DISCOVER = "area_occupancy/discover";
const AREA_CREATE = "area_occupancy/area/create";
const HOUSE_SAVE = "area_occupancy/house/save";

export const sheetMethods = {
  /**
   * Put a dialog up, one at a time, with the page behind it out of reach (so
   * Tab stays in it). `back` puts the focus back once it closes.
   */
  _showModal(el, back) {
    this._sheet = el;
    this._sheetBack = back;
    this.shadowRoot.append(el);
    this._appBar.inert = true;
  },

  /** Take `el` down, if it is still the one up: a late reply's may not be. */
  _closeModal(el, refocus = true) {
    if (el !== this._sheet) return;
    el.remove();
    this._sheet = null;
    this._appBar.inert = false;
    if (refocus) this._sheetBack?.();
  },

  /** A refresh has redrawn the card while a dialog was up: find the button again. */
  _refocus(selector) {
    this._focusTarget(this._body, selector)?.focus();
  },

  /** Open the settings sheet for the area on show. */
  _openSettings() {
    const detail = this._shownDetail;
    if (!detail?.settings || this._sheet?.isConnected) return;
    // A fresh element each time, so a late reply can't touch a later one.
    const sheet = document.createElement("aod-area-settings");
    sheet.addEventListener("settings-close", () => this._closeModal(sheet));
    sheet.addEventListener("settings-save", (e) => this._saveSettings(sheet, detail.area_id, e.detail));
    this._showModal(sheet, () => this._refocus("[data-settings]"));
    sheet.open(detail.area_name, detail.settings, this._data?.whole_home === "on");
  },

  /** Save through the same validated writer automations use. */
  async _saveSettings(sheet, areaId, changes) {
    try {
      await this._hass.callService("area_occupancy", "set_area_option", {
        area_id: areaId,
        ...changes,
      });
    } catch (err) {
      if (sheet.isConnected) sheet.fail(errorText(err));
      return;
    }
    this._closeModal(sheet);
    this._fetchArea(true);
  },

  /** Open the sensors and neighbouring rooms of the area on show. */
  _openSetup() {
    const detail = this._shownDetail;
    if (!detail?.settings) return;
    const area = { area_id: detail.area_id };
    this._openSheet("aod-area-setup", "[data-setup]", {
      load: { type: SETUP, ...area },
      save: { type: SETUP_SAVE, ...area },
      show: (sheet, setup) => sheet.open(detail.area_name, setup, this._hass),
      saved: () => this._fetchArea(true),
    });
  },

  /** Open the people and home-wide settings. */
  _openHouse() {
    this._openSheet("aod-house-setup", "[data-house]", {
      load: { type: HOUSE },
      save: { type: HOUSE_SAVE },
      show: (sheet, setup) => sheet.open({ ...setup, bermuda: this._bermuda }, this._hass),
      saved: () => this._fetchHome(true),
    });
  },

  /**
   * The step-by-step Bermuda setup (#1109). Closing it goes back to
   * ``opener``: the button it was opened from, or the device tray.
   */
  _openBermuda(opener = "[data-house]", step = "") {
    if (this._sheet?.isConnected) return;
    const guide = document.createElement("aod-bermuda-guide");
    guide.addEventListener("setup-close", () => {
      this._closeModal(guide);
      // Its ticks may have been saved.
      this._fetchHome(true);
      this._refreshPlan();
      // Its distance sensors row is looked at again 2 s after they come on.
      if (this._tab === "health") setTimeout(() => this._tab === "health" && this._fetchInsight("health", true), 3000);
    });
    guide.addEventListener("setup-place", () => {
      this._closeModal(guide, false);
      this._showPlan();
    });
    this._showModal(guide, typeof opener === "string" ? () => this._refocus(opener) : () => opener.focusBermuda());
    guide.focusDialog();
    guide.open(this._hass, step);
  },

  /** Open auto setup: what Home Assistant's areas suggest adding. */
  _openAuto() {
    this._openSheet("aod-auto-setup", "[data-auto]", {
      load: { type: DISCOVER },
      save: (plan, wanted) =>
        this._applyAuto(plan, wanted).catch((err) => {
          // Cancelled on the way: the rooms already made still have to show.
          if (wanted()) throw err;
        }),
      show: async (sheet, found) => {
        // Purposes come with an area's own setup; any configured one lists them.
        const first = this._data?.areas?.[0];
        const setup = first
          ? await this._hass.callWS({ type: SETUP, area_id: first.area_id })
          : { purposes: [] };
        sheet.open(found, this._hass, setup.purposes);
      },
      saved: () => this._fetchHome(true),
    });
  },

  /**
   * Create the ticked rooms, then add the ticked sensors to their areas. Stops
   * once no longer `wanted`: cancelling the sheet cancels what isn't saved yet.
   */
  async _applyAuto({ areas, additions }, wanted = () => true) {
    for (const area of areas) {
      if (!wanted()) return;
      await callWhenLoaded(this._hass, { type: AREA_CREATE, ...area }, wanted);
    }
    for (const { items } of additionsByArea(additions)) {
      const areaId = items[0].area_id;
      if (!wanted()) return;
      const setup = await callWhenLoaded(this._hass, { type: SETUP, area_id: areaId }, wanted);
      const sensors = {};
      for (const a of items) {
        const field = setup.fields.find((f) => f.key === a.field);
        sensors[a.field] ??= [...field.selected];
        if (!sensors[a.field].includes(a.entity_id)) sensors[a.field].push(a.entity_id);
      }
      if (!wanted()) return;
      await callWhenLoaded(this._hass, { type: SETUP_SAVE, area_id: areaId, sensors }, wanted);
    }
  },

  /** A modal sheet that loads over the websocket and saves its changes back. */
  async _openSheet(tag, opener, { load, save, show, saved }) {
    if (this._sheet?.isConnected) return;
    // A fresh element each time, so a late reply can't touch a later one.
    const sheet = document.createElement(tag);
    const close = () => this._closeModal(sheet);
    sheet.addEventListener("setup-close", close);
    sheet.addEventListener("setup-save", async (e) => {
      try {
        const wanted = () => sheet.isConnected;
        if (typeof save === "function") await save(e.detail, wanted);
        else await callWhenLoaded(this._hass, { ...save, ...e.detail }, wanted);
      } catch (err) {
        if (sheet.isConnected) sheet.fail(errorText(err));
        return;
      }
      if (sheet.isConnected) close();
      saved();
    });
    sheet.addEventListener("setup-bermuda", () => {
      close();
      this._openBermuda(opener);
    });
    this._showModal(sheet, () => this._refocus(opener));
    sheet.focusDialog();
    try {
      const data = await this._hass.callWS(load);
      if (sheet.isConnected) await show(sheet, data);
    } catch (err) {
      if (sheet.isConnected) sheet.fail(errorText(err));
    }
  },
};
