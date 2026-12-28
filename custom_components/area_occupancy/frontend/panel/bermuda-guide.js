/**
 * The step-by-step Bermuda setup (#1109), admins only. It shows what the
 * bermuda_setup command says, one step at a time; the server works out each
 * step's state. bermuda-steps.js has their markup and bermuda-guide-styles.js
 * the stylesheet. It saves the Carried devices setting, and through
 * bermuda-actions.js Bermuda's device choice and distance sensors, and through
 * bermuda-names.js new devices' names. While the choices are on screen,
 * bermuda-list.js keeps their signals up to date.
 */
import * as actions from "./bermuda-actions.js";
import { findSays, newFind, startFind, takeReading } from "./bermuda-find.js";
import * as list from "./bermuda-list.js";
import { firstName, nameDevice, nameField, nameWhenThere, namingSays, namingSeen, watchNaming } from "./bermuda-names.js";
import { follow, newWalk, walkDevices, walkNow } from "./bermuda-walk.js";
import { callWhenLoaded, errorText } from "./errors.js";
import { followLink } from "./live-actions.js";
import { escape, focusWhenDrawn } from "./html.js";
import { AodSheet, sameSet, sheetStyle } from "./sheet-element.js";
import { STEPS, firstUnfinished, listHtml, stepHtml } from "./bermuda-steps.js";
import { guideStyle } from "./bermuda-guide-styles.js";

const SETUP = "area_occupancy/bermuda_setup";
const HOUSE_SAVE = "area_occupancy/house/save";
/** How often the signals are read while the choices are on screen. */
const POLL_MS = 5000;
/** And while finding which one a device is. */
const FIND_MS = 2000;

class BermudaGuide extends AodSheet {
  constructor() {
    super([sheetStyle, guideStyle], null);
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="guide-title" tabindex="-1">
        <header><h2 id="guide-title">Set up Bermuda</h2>
          <button type="button" class="close" data-close aria-label="Close"><ha-icon icon="mdi:close"></ha-icon></button></header>
        <div class="columns"><ol aria-label="Steps"></ol><div class="body" tabindex="-1"><ha-spinner></ha-spinner></div></div>
        <p class="naming-now" role="status" hidden></p>
        <p class="error" role="alert" hidden></p>
        <p class="say" role="status"></p>
        <div class="actions">
          <ha-button appearance="plain" data-refresh>Check again</ha-button>
          <ha-button appearance="plain" data-back disabled>Back</ha-button>
          <ha-button data-next disabled>Next</ha-button>
        </div>
      </div>`;
    this.shadowRoot.addEventListener("input", (e) => this._onFilter(e));
    this.addEventListener("keydown", (e) => {
      // These keys also end the composing of a Japanese or Chinese word.
      if (e.isComposing) return;
      const on = this.shadowRoot.activeElement?.dataset;
      if (e.key === "Enter" && this._renaming && !this._busy && on?.key === "rename-text") return this._saveRename();
      if (e.key !== "Escape") return;
      // Escape leaves a name's box first, then the guide.
      if (this._renaming) return this._busy ? undefined : this._rename();
      if (on?.naming !== undefined) return this._focus(".body");
      this._emit("setup-close");
    });
    // Not under a name being typed: Save reads it again.
    this._onFocus = () => (this._renaming ? undefined : this.refresh());
    this._onShown = () => {
      if (globalThis.document.hidden) return this._unwatch();
      // The device may have moved meanwhile: listen from away afresh.
      if (this._find?.stage === "away") this._find = startFind();
      this._watch();
    };
    this._choices = [];
    /** Whether People's save turns on the distance sensors too. */
    this._withDistances = true;
    /** Names for what was just ticked: `{name, typed}` by choice. */
    this._names = new Map();
    this._filter = "";
    this._sort = "";
    // Counts the times the chooser was left, to drop a late reply.
    this._left = 0;
  }

  connectedCallback() {
    globalThis.addEventListener?.("focus", this._onFocus);
    globalThis.document?.addEventListener("visibilitychange", this._onShown);
    this._unwatchNaming = watchNaming(() => {
      this._sayNaming();
      // It may be listed, or named, now.
      this.refresh();
    });
    this._sayNaming();
    // Put back on the page: what leaving it dropped is drawn afresh.
    if (this._data) this._render();
  }

  _sayNaming() {
    const node = this.shadowRoot.querySelector(".naming-now");
    node.textContent = namingSays();
    node.hidden = !node.textContent;
  }

  /** The page passes states on: what the walk test reads. */
  set hass(hass) {
    this._hass = hass;
    this._paintWalk();
  }

  disconnectedCallback() {
    this._unwatchNaming?.();
    namingSeen();
    this._stopWalk();
    globalThis.removeEventListener?.("focus", this._onFocus);
    globalThis.document?.removeEventListener("visibilitychange", this._onShown);
    this._drop();
  }

  /** Leave the chooser, aborting its flow. */
  _drop() {
    this._left++;
    if (this._chooser) actions.abortFlow(this._hass, this._chooser.flowId);
    this._chooser = null;
    this._unwatch();
    this._found = null;
    this._find = null;
    this._filter = "";
    this._all = false;
    this._error("");
  }

  /** Read the signals again shortly, while the choices are on screen. */
  _watch() {
    if (this._poll || this._reading || !this._chooser || !this._found || globalThis.document?.hidden) return;
    const poll = (this._poll = setTimeout(async () => {
      // One read at a time, even if the page is hidden and shown during it.
      this._reading = true;
      const found = await list.fetchDevices(this._hass);
      this._reading = false;
      // Not for a list that stopped asking while it was read.
      if (this._poll === poll) {
        this._poll = null;
        if (found) {
          this._found = found;
          if (this._find && takeReading(this._find, found)) this._render();
          else list.paint(this.shadowRoot, found, this._context());
        }
      }
      this._watch();
    }, this._find ? FIND_MS : POLL_MS));
  }

  _unwatch() {
    clearTimeout(this._poll);
    this._poll = null;
  }

  /**
   * "Check again" with the choices open: ask Bermuda and Bluetooth again and
   * put the rows in order afresh, keeping what is ticked and searched for.
   */
  async _recheck() {
    const left = this._left;
    this._busy = true;
    this._error("");
    let why = "";
    const [next, found] = await Promise.all([
      actions.openChooser(this._hass, this._data.bermuda.entry_id).catch((err) => {
        why = actions.reason(err);
        return null;
      }),
      list.fetchDevices(this._hass),
    ]);
    this._busy = false;
    if (left !== this._left) return next && actions.abortFlow(this._hass, next.flowId);
    this._notice = "";
    if (next) {
      const kept = this._choices.filter((v) => next.options.some((o) => o.value === v));
      const gone = this._choices.filter((v) => !kept.includes(v));
      if (gone.length) this._notice = this._goneText(gone);
      actions.abortFlow(this._hass, this._chooser.flowId);
      this._chooser = next;
      this._choices = kept;
      if (!found) this._error("Couldn't read the signals again. These are the last ones.");
    } else {
      this._error(`Couldn't check again (${why}). Your ticks are kept.`);
    }
    if (found) this._found = found;
    this._unwatch();
    this._render();
  }

  /** Name the ticked devices Bermuda stopped offering. */
  _goneText(gone) {
    const rows = list.joinRows(this._chooser, this._choices, this._found, this._context());
    const names = gone.map((v) => rows.find((r) => r.value === v)?.title || v);
    return `Bermuda no longer offers ${names.join(", ")}, so ${gone.length === 1 ? "it isn't" : "they aren't"} ticked now.`;
  }

  /** Load and show `step`, by its key, or else the first unfinished one. */
  open(hass, step) {
    this._hass = hass;
    const at = STEPS.findIndex((s) => s.key === step);
    if (at >= 0) this._current = at;
    return this.refresh();
  }

  /** Read the state again, keeping the step on screen and any unsaved ticks. */
  async refresh() {
    // A new reading would redraw the choices under the person's hand.
    if (!this._hass || this._busy || this._chooser) return;
    this._busy = true;
    try {
      const data = await this._call({ type: SETUP });
      // Closed meanwhile: drawing the walk test now would start a timer nothing stops.
      if (this.isConnected === false) return;
      const dirty = this._dirty();
      this._data = data;
      this._current ??= firstUnfinished(data.steps);
      if (!dirty) this._ticks = data.devices.filter((d) => d.ticked).map((d) => d.device_id);
      this._error("");
      this._render();
    } catch (err) {
      this._error(errorText(err));
      if (!this._data) this.shadowRoot.querySelector(".body").textContent = "";
    } finally {
      this._busy = false;
    }
  }

  /** A save reloads the integration, which leaves it not loaded for a moment. */
  _call(message, wait) {
    return callWhenLoaded(this._hass, message, undefined, wait);
  }

  async _choose() {
    const left = this._left;
    const button = this.shadowRoot.querySelector("[data-choose]");
    this._busy = true;
    button?.setAttribute("disabled", "");
    this._notice = "";
    this._renaming = null;
    try {
      const reading = list.fetchDevices(this._hass);
      const chooser = await actions.openChooser(this._hass, this._data.bermuda.entry_id);
      const found = await reading;
      // Closed or moved on while it loaded.
      if (left !== this._left) return actions.abortFlow(this._hass, chooser.flowId);
      this._found = found;
      this._chooser = chooser;
      this._sort = "";
      this._choices = [...chooser.chosen];
      this._names = new Map();
    } catch (err) {
      this._chooserFailed = actions.reason(err);
    } finally {
      this._busy = false;
    }
    if (left !== this._left) return;
    this._render();
    if (this._chooser) this._focus("[data-filter]");
  }

  /** Save the choice. True once the chooser is gone and saved. */
  async _saveChoices() {
    const chooser = this._chooser;
    if (sameSet(chooser.chosen, this._choices)) {
      const refused = await this._nameFollowed(chooser);
      this._error(refused);
      if (refused) return false;
      this._nameNew(chooser);
      this._drop();
      return true;
    }
    this._busy = true;
    let saved = true;
    try {
      await actions.saveChooser(this._hass, chooser, this._choices);
      this._notice = "Saved. Bermuda is restarting; new devices take up to a minute to appear. Then press Check again.";
      // After the choice, which closing the guide meanwhile would lose. One
      // refused is tried again with the new ones, which says so if it fails.
      await this._nameFollowed(chooser);
      this._nameNew(chooser);
    } catch (err) {
      saved = false;
      this._chooserFailed = `Couldn't save (${actions.reason(err)}). Press Check again to see what Bermuda follows.`;
    } finally {
      this._busy = false;
    }
    // The flow is over either way.
    this._chooser = null;
    this._find = null;
    this._unwatch();
    this._filter = "";
    this._all = false;
    return saved;
  }

  /** Name what Bermuda follows already, which needs no waiting. "" or what went wrong. */
  async _nameFollowed(chooser) {
    this._busy = true;
    try {
      for (const [value, { name, typed }] of [...this._names]) {
        const device = this._data.devices.find((d) => d.address === value.toLowerCase());
        const wanted = name.trim();
        if (!device || !typed || !wanted || !chooser.chosen.includes(value) || !this._choices.includes(value)) continue;
        if (wanted !== device.name) await nameDevice(this._hass, device.device_id, wanted);
        device.name = wanted;
        // Done, and still in its box if another is refused.
        this._names.set(value, { name: wanted, typed: false });
      }
      return "";
    } catch (err) {
      return `Couldn't rename it (${errorText(err)}).`;
    } finally {
      this._busy = false;
    }
  }

  /** Give the devices their names, even if the guide is closed meanwhile. */
  _nameNew(chooser) {
    const names = new Map(
      [...this._names]
        .map(([value, { name, typed }]) => [value, { name: name.trim(), typed }])
        .filter(([value, { name, typed }]) => name && this._choices.includes(value) && (typed || !chooser.chosen.includes(value)))
        .map(([value, wanted]) => [value.toLowerCase(), wanted])
    );
    const followed = this._choices.map((value) => value.toLowerCase());
    nameWhenThere(this._hass, () => this._hass.callWS({ type: SETUP }), names, followed);
  }

  async _enable() {
    const listed = actions.enableable(this._data);
    const left = this._left;
    this._busy = true;
    this.shadowRoot.querySelector("[data-enable]")?.setAttribute("disabled", "");
    try {
      const now = await this._call({ type: SETUP });
      const result = await actions.enableSensors(this._hass, listed, now);
      if (left === this._left) this._notice = actions.enabledText(result);
    } catch (err) {
      this._error(errorText(err));
    } finally {
      this._busy = false;
    }
    await this.refresh();
  }

  /** Open the box in the row, or shut it again. */
  _rename(id) {
    const device = this._data.devices.find((d) => d.device_id === id);
    const from = this._renaming?.id;
    this._renaming = device ? { id, text: device.name || "" } : null;
    this._notice = "";
    this._render();
    if (!device) return this._focus(`[data-rename="${CSS.escape(from)}"]`);
    this._focus("[data-rename-text]");
    this.shadowRoot.querySelector("[data-rename-text]").select?.();
  }

  async _saveRename() {
    const { id, text } = this._renaming;
    const name = text.trim();
    const device = this._data.devices.find((d) => d.device_id === id);
    // Nothing typed isn't a name, and Home Assistant would go back to its own.
    if (!name || name === device?.name) return this._rename();
    this._busy = true;
    this._error("");
    try {
      await nameDevice(this._hass, id, name);
      this._renaming = null;
      this._notice = `Renamed to ${name}.`;
      // Shown even if reading it back fails.
      if (device) device.name = name;
      this._render();
    } catch (err) {
      return this._error(`Couldn't rename it (${errorText(err)}).`);
    } finally {
      this._busy = false;
    }
    await this.refresh();
    this._focus(`[data-rename="${CSS.escape(id)}"]`);
  }

  _onFilter(event) {
    if (event.target.dataset?.renameText !== undefined && this._renaming) this._renaming.text = event.target.value;
    const naming = event.target.dataset?.naming;
    if (naming !== undefined) {
      this._names.set(naming, { name: event.target.value, typed: true });
      this._renderNext();
    }
    if (event.target.dataset?.filter === undefined) return;
    this._filter = event.target.value;
    if (this._found) return list.applyView(this.shadowRoot, { filter: this._filter, all: this._all });
    let any = false;
    for (const row of this.shadowRoot.querySelectorAll("[data-label]")) {
      row.hidden = !list.matches(row.dataset.label, this._filter);
      any ||= !row.hidden;
    }
    list.sayNone(this.shadowRoot.querySelector("[data-none]"), any, true);
  }

  _dirty() {
    if (this._chooser) {
      const named = [...this._names].some(([value, { name, typed }]) => typed && name.trim() && this._choices.includes(value));
      return named || !sameSet(this._chooser.chosen, this._choices);
    }
    if (!this._data) return false;
    const saved = this._data.devices.filter((d) => d.ticked).map((d) => d.device_id);
    return !sameSet(saved, this._ticks);
  }

  /** Whether leaving this step has something to save, or sensors to turn on. */
  _pending() {
    return (
      this._dirty() ||
      Boolean(this._data && STEPS[this._current].key === "people" && this._withDistances && actions.enableable(this._data).length)
    );
  }

  /**
   * Save, then read it back, with the step inert until it's on screen so
   * nothing is edited only to be overwritten. `move` goes on a step, or
   * closes after the last one.
   */
  async _saveAndShow(save, move) {
    const body = this.shadowRoot.querySelector(".body");
    body.inert = true;
    try {
      if (!(await save())) return this._render();
      if (move?.last) {
        // Closed by hand while it saved, it has nothing left to close.
        if (this.isConnected) this._emit("setup-close");
        return;
      }
      if (move) {
        this._renaming = null;
        this._current += 1;
      }
      await this.refresh();
    } finally {
      body.inert = false;
      // Inert took the focus, and Escape with it.
      if (!this.shadowRoot.activeElement) body.focus();
    }
  }

  async _save() {
    this._busy = true;
    // What an earlier step said isn't about this save.
    this._notice = "";
    const wanted = STEPS[this._current].key === "people" && this._withDistances && this._ticks.length;
    try {
      if (this._dirty()) await this._call({ type: HOUSE_SAVE, carried_devices: this._ticks });
      // Saved: the next read is the truth.
      this._data = null;
      if (wanted) await this._turnOnNew();
      return true;
    } catch (err) {
      this._error(errorText(err));
      return false;
    } finally {
      this._busy = false;
    }
  }

  /**
   * Turn on the ticked devices' distance sensors with the save. The ticks are
   * saved by now, so a failure is only said: the Distance sensors step, and
   * the repair, still offer it.
   */
  async _turnOnNew() {
    try {
      const now = await this._call({ type: SETUP });
      const listed = actions.enableable(now);
      if (listed.length) this._notice = actions.enabledText(await actions.enableSensors(this._hass, listed, now));
    } catch (err) {
      this._notice = `Saved, but the distance sensors couldn't be turned on (${errorText(err)}). Try again under Distance sensors.`;
    }
  }

  _error(message) {
    const error = this.shadowRoot.querySelector(".error");
    error.textContent = message;
    error.hidden = !message;
  }

  /** Start or carry on the walk while its step is on screen. */
  _walkOn() {
    const devices = this._data.steps.walk === "blocked" ? [] : walkDevices(this._data);
    if (this._walk && !devices.some((d) => d.device_id === this._walk.device)) this._walk = null;
    if (!this._walk && devices.length === 1) this._walk = newWalk(devices[0].device_id);
    if (!this._walk) return;
    this._follow();
    // Only counts the seconds on screen: nothing is asked of the server.
    this._ticking ??= setInterval(() => this._paintWalk(), 1000);
  }

  _stopWalk() {
    clearInterval(this._ticking);
    this._ticking = undefined;
    this._walk = null;
  }

  _follow() {
    const device = this._data.devices.find((d) => d.device_id === this._walk.device);
    return follow(this._walk, this._hass.states[device?.area_sensor], Date.now());
  }

  /** Change only what moves, so focus stays put and only a new room is read out. */
  _paintWalk(cleared = false) {
    if (!this._walk) return;
    const changed = this._follow() || cleared;
    const now = walkNow(this._walk, this._data, this._context(), Date.now());
    const show = (selector, text) => {
      const node = this.shadowRoot.querySelector(selector);
      if (node && node.textContent !== text) node.textContent = text;
    };
    show(".walk-room", now.room);
    show(".walk-for", now.time);
    const log = this.shadowRoot.querySelector(".walk-log");
    if (changed && log) log.innerHTML = now.log;
  }

  _context() {
    const hass = this._hass;
    return {
      app: Boolean(hass.auth?.external),
      ticks: this._ticks,
      renaming: this._renaming,
      withDistances: this._withDistances,
      chooser: this._chooser,
      choices: this._choices,
      filter: this._filter,
      sort: this._sort,
      found: this._found,
      names: this._names,
      find: this._find,
      all: this._all,
      opened: this._opened,
      receiver: (id) => this._data.receivers.find((r) => r.device_id === id)?.name || "a proxy",
      chooserFailed: this._chooserFailed,
      notice: this._notice,
      walk: this._walk,
      now: Date.now(),
      area: (id) => (id ? (hass.areas?.[id]?.name ?? id) : ""),
      name: (id) => hass.states[id]?.attributes?.friendly_name || id,
    };
  }

  _render() {
    const root = this.shadowRoot;
    const key = STEPS[this._current].key;
    const body = root.querySelector(".body");
    const focused = root.activeElement?.dataset?.key;
    const { selectionStart: from, selectionEnd: to } = root.activeElement ?? {};
    const scroll = this._shown === key ? body.scrollTop : 0;
    this._shown = key;
    // Groups the person opened stay open through a redraw.
    this._opened = [...(root.querySelectorAll?.("details[open]:not([data-auto])") ?? [])].map((d) => d.dataset.sum);
    if (key === "walk") this._walkOn();
    else this._stopWalk();
    root.querySelector("ol").innerHTML = listHtml(this._data.steps, this._current);
    const html = stepHtml(key, this._data, this._context());
    body.innerHTML = html;
    // A followed device's name counts only while its box is there to see.
    for (const value of this._names.keys()) {
      if (this._chooser?.chosen.includes(value) && !html.includes(`data-naming="${escape(value)}"`)) this._names.delete(value);
    }
    const say = root.querySelector(".say");
    const words = findSays(this._find, this._chooser, this._choices, this._found, this._context());
    if (say.textContent !== words) say.textContent = words;
    root.querySelector(".sheet").toggleAttribute("data-choosing", Boolean(this._chooser));
    body.scrollTop = scroll;
    root.querySelector("[data-back]").toggleAttribute("disabled", this._current === 0);
    this._renderNext();
    const again = focused && root.querySelector(`[data-key="${focused}"]`);
    focusWhenDrawn(again);
    // Not at the start of a name being typed.
    if (from != null && again?.setSelectionRange) again.setSelectionRange(from, to);
    // A control that went away takes focus with it, and Escape with that. One
    // still to draw itself takes it back from the body when it has.
    if (!root.activeElement) body.focus();
    if (this._chooser) this._watch();
    else this._unwatch();
  }

  /** Open, start or leave the finder; its readings begin afresh. */
  _showFind(find, focus) {
    this._find = find;
    this._unwatch();
    this._render();
    this._focus(focus);
  }

  _focus(selector) {
    focusWhenDrawn(this.shadowRoot.querySelector(selector));
  }

  _renderNext() {
    const next = this.shadowRoot.querySelector("[data-next]");
    next.removeAttribute("disabled");
    const last = this._current === STEPS.length - 1;
    next.textContent = this._pending() ? (last ? "Save and close" : "Save and next") : last ? "Done" : "Next";
  }

  _go(index) {
    this._drop();
    this._renaming = null;
    this._notice = "";
    this._current = index;
    this._render();
    // A screen reader starts the new step from its top.
    this.shadowRoot.querySelector(".body").focus();
  }

  _onChange(event) {
    if (event.target.dataset?.sort !== undefined) {
      this._sort = event.target.value;
      return this._render();
    }
    const choice = event.target.dataset?.choice;
    if (choice !== undefined) {
      this._choices = [...this._choices.filter((other) => other !== choice), ...(event.target.checked ? [choice] : [])];
      this._offerName(event.target, choice);
      this._renderNext();
      return;
    }
    if (event.target.dataset?.withDistances !== undefined) {
      this._withDistances = event.target.checked;
      return this._renderNext();
    }
    const id = event.target.dataset?.carried;
    if (!id) return;
    this._ticks = [...this._ticks.filter((other) => other !== id), ...(event.target.checked ? [id] : [])];
    this._renderNext();
  }

  /** Show or take away the box for a new device's name, moving nothing else. */
  _offerName(box, choice) {
    this._names.delete(choice);
    const row = box.closest?.(".found");
    if (!row) return;
    if (row.nextElementSibling?.classList.contains("naming")) row.nextElementSibling.remove();
    const followed = this._chooser.chosen.includes(choice);
    if (!box.checked || (followed && !this._find)) return;
    const name = followed ? "" : firstName(this._found.get(choice.toLowerCase()));
    if (name) this._names.set(choice, { name, typed: false });
    row.insertAdjacentHTML("afterend", nameField(choice, row.querySelector(".name").textContent, name));
  }

  async _onClick(event) {
    const t = event.target;
    // The companion app has no tabs: go there as Home Assistant does.
    if (followLink(event)) return;
    if (t.closest("[data-close]")) return this._emit("setup-close");
    if (!this._data || this._busy) return t.closest("[data-refresh]") ? this.refresh() : undefined;
    if (t.closest("[data-refresh]")) {
      if (this._chooser && this._found) return this._recheck();
      this._drop();
      this._notice = "";
      this._chooserFailed = "";
      return this.refresh();
    }
    if (t.closest("[data-choose]")) return this._choose();
    if (t.closest("[data-find]")) return this._showFind(newFind(), "[data-find-start]");
    if (t.closest("[data-find-start]")) return this._showFind(startFind(), "[data-find-start]");
    if (t.closest("[data-find-back]")) return this._showFind(null, "[data-find]");
    if (t.closest("[data-more]")) {
      this._all = !this._all;
      return list.applyView(this.shadowRoot, { filter: this._filter, all: this._all });
    }
    if (t.closest("[data-cancel]")) {
      this._drop();
      this._render();
      return this._focus("[data-choose]");
    }
    if (t.closest("[data-save]")) {
      return this._saveAndShow(() => this._saveChoices());
    }
    if (t.closest("[data-enable]")) return this._enable();
    const rename = t.closest("[data-rename]");
    if (rename) return this._rename(rename.dataset.rename);
    if (t.closest("[data-rename-save]")) return this._saveRename();
    if (t.closest("[data-rename-cancel]")) return this._rename();
    const walker = t.closest("[data-walk]");
    if (walker) {
      this._walk = newWalk(walker.dataset.walk);
      return this._render();
    }
    if (t.closest("[data-again]")) {
      this._walk.visits = [];
      return this._paintWalk(true);
    }
    if (t.closest("[data-place]")) return this._emit("setup-place");
    const step = t.closest("[data-step]");
    if (step) return this._go(Number(step.dataset.step));
    if (t.closest("[data-back]")) return this._go(Math.max(0, this._current - 1));
    if (!t.closest("[data-next]")) return;
    const last = this._current === STEPS.length - 1;
    if (this._chooser) return this._saveAndShow(() => this._saveChoices(), { last });
    if (this._pending()) return this._saveAndShow(() => this._save(), { last });
    if (last) return this._emit("setup-close");
    this._go(this._current + 1);
  }
}

if (!customElements.get("aod-bermuda-guide")) {
  customElements.define("aod-bermuda-guide", BermudaGuide);
}
