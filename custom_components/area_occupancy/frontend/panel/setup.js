/** An area's sensors, purpose and neighbouring rooms (#712), admins only. */
import { escape, option } from "./html.js";
import { AodSheet, sameSet, sheetStyle } from "./sheet-element.js";

/**
 * Make sure Home Assistant's `ha-entity-picker` is defined. HA only loads it
 * when something needs it, so ask a card editor to, as custom cards do.
 * Resolves whether it is available; callers keep a plain list if not.
 */
export const loadEntityPicker = async () => {
  if (!customElements.get("ha-entity-picker")) {
    try {
      const helpers = await window.loadCardHelpers?.();
      const card = await helpers?.createCardElement({ type: "entities", entities: [] });
      await card?.constructor?.getConfigElement?.();
    } catch {
      // Not available here: the plain list stays.
    }
  }
  return Boolean(customElements.get("ha-entity-picker"));
};

/** Only what changed, as the save command takes it. */
export const changedSetup = (before, draft) => {
  const changes = {};
  if (draft.purpose !== before.purpose) changes.purpose = draft.purpose;
  if (!sameSet(draft.adjacent_areas, before.adjacent_areas)) {
    changes.adjacent_areas = draft.adjacent_areas;
  }
  const sensors = Object.fromEntries(
    before.fields
      .filter((f) => !sameSet(draft.sensors[f.key], f.selected))
      .map((f) => [f.key, draft.sensors[f.key]])
  );
  if (Object.keys(sensors).length) changes.sensors = sensors;
  return changes;
};

/** A sheet over the page with what an area is made of. */
class AreaSetup extends AodSheet {
  constructor() {
    super([sheetStyle]);
    this._shell("setup-title", "Sensors and rooms", "<ha-button data-save disabled>Save</ha-button>");
  }

  /** Show `setup` (from the area/setup command), naming entities via `hass`. */
  open(areaName, setup, hass) {
    this._before = setup;
    this._hass = hass;
    this._draft = {
      purpose: setup.purpose,
      adjacent_areas: [...setup.adjacent_areas],
      sensors: Object.fromEntries(setup.fields.map((f) => [f.key, [...f.selected]])),
    };
    this.shadowRoot.querySelector("h2").textContent = `${areaName}: sensors and rooms`;
    this._render();
    this.shadowRoot.querySelector("[data-save]").removeAttribute("disabled");
    this.shadowRoot.querySelector("select")?.focus();
    // HA loads its picker lazily: swap it in once it is there.
    if (!customElements.get("ha-entity-picker")) {
      loadEntityPicker().then((ready) => {
        if (!ready || this._before !== setup) return;
        // The redraw replaces the fields: put focus back only if it was in them.
        const body = this.shadowRoot.querySelector(".body");
        const hadFocus = body.contains(this.shadowRoot.activeElement);
        this._render();
        if (hadFocus) this.shadowRoot.querySelector("select")?.focus();
      });
    }
  }

  fail(message) {
    super.fail(message);
    if (!this._before) this.shadowRoot.querySelector(".body").textContent = "";
  }

  /** Chips for what is chosen (press to remove) and a list to add from. */
  _picker(field, label, chosen, options, name, entities = false) {
    const chips = chosen
      .map(
        (id) => `<button type="button" class="chip" data-field="${escape(field)}" data-remove="${escape(id)}"
          aria-label="Remove ${escape(name(id))}">${escape(name(id))} ✕</button>`
      )
      .join("");
    const rest = options
      .filter((id) => !chosen.includes(id))
      .map((id) => [id, name(id)])
      .sort((a, b) => a[1].localeCompare(b[1]));
    // Sensors get Home Assistant's own entity picker once it has loaded;
    // rooms, and any browser without it, keep the plain list.
    const useHa = entities && customElements.get("ha-entity-picker");
    const add = useHa
      ? rest.length
        ? `<ha-entity-picker data-add="${escape(field)}" data-include="${escape(rest.map(([id]) => id).join(","))}"
            label="Add to ${escape(label)}"></ha-entity-picker>`
        : ""
      : rest.length
      ? `<select data-add="${escape(field)}" aria-label="Add to ${escape(label)}">
          <option value="">Add…</option>
          ${rest.map(([id, text]) => `<option value="${escape(id)}" title="${escape(id)}">${escape(text)}</option>`).join("")}
        </select>`
      : "";
    return `<fieldset><legend>${escape(label)}</legend><div class="chips">${chips}</div>${add}</fieldset>`;
  }

  _render() {
    const { purposes, neighbours, fields } = this._before;
    const draft = this._draft;
    const rooms = Object.fromEntries(neighbours.map((n) => [n.area_id, n.name]));
    const body = this.shadowRoot.querySelector(".body");
    const scroll = body.scrollTop;
    body.innerHTML = `
      <fieldset><legend>Purpose</legend>
        <select data-purpose aria-label="Purpose">
          ${purposes.map((p) => option(p.value, p.label, draft.purpose)).join("")}
        </select></fieldset>
      ${
        neighbours.length
          ? this._picker("adjacent_areas", "Neighbouring rooms", draft.adjacent_areas, Object.keys(rooms), (id) => rooms[id] ?? id)
          : ""
      }
      ${fields
        .filter((f) => f.candidates.length || draft.sensors[f.key].length)
        .map((f) => this._picker(f.key, f.label, draft.sensors[f.key], f.candidates, (id) => this._name(id), true))
        .join("")}`;
    this._wirePickers(body);
    body.scrollTop = scroll;
  }

  /** Focus a field's Add control; HA's picker is focused through its inner control. */
  _focusAdd(field) {
    const el = this.shadowRoot.querySelector(`[data-add="${CSS.escape(field)}"]`);
    if (!el) return;
    if (el.localName !== "ha-entity-picker") return el.focus();
    Promise.resolve(el.updateComplete).then(() => {
      const inner = el.shadowRoot?.querySelector("ha-combo-box, ha-picker-combo-box, input");
      (inner?.focus ? inner : el).focus();
    });
  }

  /** Give each Home Assistant picker its entities, and listen for a choice. */
  _wirePickers(body) {
    for (const picker of body.querySelectorAll("ha-entity-picker[data-add]")) {
      picker.hass = this._hass;
      picker.includeEntities = picker.dataset.include.split(",");
      picker.value = "";
      picker.addEventListener("value-changed", (e) => {
        const id = e.detail?.value;
        if (!id) return;
        const field = picker.dataset.add;
        this._set(field, (list) => (list.includes(id) ? list : [...list, id]));
        this._focusAdd(field);
      });
    }
  }

  _set(field, change) {
    if (field === "adjacent_areas") this._draft.adjacent_areas = change(this._draft.adjacent_areas);
    else this._draft.sensors[field] = change(this._draft.sensors[field]);
    this._render();
  }

  _onChange(event) {
    const select = event.target;
    // The HA picker reports through value-changed, not here.
    if (select.localName === "ha-entity-picker") return;
    if (select.hasAttribute("data-purpose")) this._draft.purpose = select.value;
    const field = select.dataset.add;
    if (!field || !select.value) return;
    const id = select.value;
    this._set(field, (list) => [...list, id]);
    // The re-render replaced the list: keep focus on it.
    this._focusAdd(field);
  }

  _onClick(event) {
    if (event.target.closest("[data-close]")) return this._emit("setup-close");
    const chip = event.target.closest("[data-remove]");
    if (chip) {
      const { field, remove } = chip.dataset;
      this._set(field, (list) => list.filter((id) => id !== remove));
      this._focusAdd(field);
      return undefined;
    }
    if (!event.target.closest("[data-save]") || this._busy || !this._before) return undefined;
    const changes = changedSetup(this._before, this._draft);
    if (!Object.keys(changes).length) return this._emit("setup-close");
    this._busy = true;
    // Edits made now would be lost when the save closes the sheet.
    this.shadowRoot.querySelector(".body").inert = true;
    this.shadowRoot.querySelector(".error").hidden = true;
    return this._emit("setup-save", changes);
  }
}

if (!customElements.get("aod-area-setup")) {
  customElements.define("aod-area-setup", AreaSetup);
}
