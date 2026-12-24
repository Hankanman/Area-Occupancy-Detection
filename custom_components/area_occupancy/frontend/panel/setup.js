/** An area's sensors, purpose and neighbouring rooms (#712), admins only. */
import { sheet } from "./styles.js";

export const escape = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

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

const same = (a, b) => a.length === b.length && a.every((x) => b.includes(x));

/** Only what changed, as the save command takes it. */
export const changedSetup = (before, draft) => {
  const changes = {};
  if (draft.purpose !== before.purpose) changes.purpose = draft.purpose;
  if (!same(draft.adjacent_areas, before.adjacent_areas)) {
    changes.adjacent_areas = draft.adjacent_areas;
  }
  const sensors = Object.fromEntries(
    before.fields
      .filter((f) => !same(draft.sensors[f.key], f.selected))
      .map((f) => [f.key, draft.sensors[f.key]])
  );
  if (Object.keys(sensors).length) changes.sensors = sensors;
  return changes;
};

const css = `
:host { position: fixed; inset: 0; z-index: 10; display: grid; place-items: center; }
.backdrop { position: absolute; inset: 0; background: rgb(0 0 0 / .32); }
.sheet {
  position: relative; box-sizing: border-box; display: flex; flex-direction: column;
  width: min(560px, calc(100vw - 32px)); max-height: calc(100vh - 32px);
  background: var(--card-background-color, #fff);
  color: var(--primary-text-color, #141414);
  border-radius: var(--ha-border-radius-lg, 12px);
  box-shadow: 0 8px 32px rgb(0 0 0 / .3);
  font-family: var(--ha-font-family-body, Roboto, sans-serif);
  font-size: var(--ha-font-size-m, 14px);
}
h2 { margin: 0; padding: var(--ha-space-6, 24px) var(--ha-space-6, 24px) var(--ha-space-3, 12px); font-size: var(--ha-font-size-xl, 20px); font-weight: var(--ha-font-weight-normal, 400); }
.body { overflow: auto; padding-inline: var(--ha-space-6, 24px); }
fieldset { border: none; margin: 0 0 var(--ha-space-4, 16px); padding: 0; min-width: 0; }
legend { font-weight: var(--ha-font-weight-medium, 500); margin-block-end: var(--ha-space-1, 4px); padding: 0; }
.carried-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--ha-space-2, 8px); }
.carried-head h3 { margin-block: 0; }
.carried-head ha-button { --ha-button-height: 44px; }
.carried-head + .hint { margin-block-start: 0; }
.check input { flex: none; margin-block-start: 3px; }
.check { display: flex; gap: var(--ha-space-2, 8px); align-items: start; margin-block-end: var(--ha-space-2, 8px); }
.check.carried { min-height: 44px; align-items: center; cursor: pointer; overflow-wrap: anywhere; }
.check.carried input { margin-block-start: 0; }
.hint { display: block; color: var(--secondary-text-color, #5e5e5e); font-size: var(--ha-font-size-s, 12px); }
[hidden] { display: none !important; }
ul.plain { margin: 0; padding-inline-start: var(--ha-space-5, 20px); }
ul.plain li { margin-block-end: var(--ha-space-1, 4px); }
h3 { font-size: var(--ha-font-size-l, 16px); font-weight: var(--ha-font-weight-medium, 500); }
.person { border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); padding: var(--ha-space-3, 12px); margin-block-end: var(--ha-space-3, 12px); }
select, input:not([type="checkbox"]) {
  box-sizing: border-box; width: 100%; font: inherit; padding: var(--ha-space-2, 8px);
  color: var(--primary-text-color, #141414);
  background: var(--secondary-background-color, #f5f5f5);
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-sm, 4px);
}
.chips { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); margin-block-end: var(--ha-space-2, 8px); }
.chips:empty { display: none; }
.chip {
  font: inherit; font-size: var(--ha-font-size-s, 12px); cursor: pointer; max-width: 100%;
  color: var(--primary-text-color, #141414);
  background: color-mix(in srgb, var(--primary-color, #009ac7) 12%, transparent);
  border: 1px solid var(--primary-color, #009ac7);
  border-radius: var(--ha-border-radius-pill, 9999px);
  padding: var(--ha-space-1, 4px) var(--ha-space-3, 12px);
  overflow-wrap: anywhere;
}
button:focus-visible, select:focus-visible, input:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 1px; }
.error { color: var(--error-color, #db4437); padding-inline: var(--ha-space-6, 24px); margin: var(--ha-space-2, 8px) 0 0; }
.actions { display: flex; justify-content: flex-end; gap: var(--ha-space-2, 8px); padding: var(--ha-space-4, 16px) var(--ha-space-6, 24px); }
`;
export const sheetStyle = sheet(css);

/** A sheet over the page with what an area is made of. */
class AreaSetup extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.adoptedStyleSheets = [sheetStyle];
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="setup-title" tabindex="-1">
        <h2 id="setup-title">Sensors and rooms</h2>
        <div class="body"><ha-spinner></ha-spinner></div>
        <p class="error" role="alert" hidden></p>
        <div class="actions">
          <ha-button appearance="plain" data-close>Cancel</ha-button>
          <ha-button data-save disabled>Save</ha-button>
        </div>
      </div>`;
    this.shadowRoot.addEventListener("click", (e) => this._onClick(e));
    this.shadowRoot.addEventListener("change", (e) => this._onChange(e));
    this.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this._emit("setup-close");
    });
  }

  /** Take focus while loading, so Escape works. */
  focusDialog() {
    this.shadowRoot.querySelector(".sheet").focus();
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
    this._busy = false;
    this.shadowRoot.querySelector(".body").inert = false;
    const error = this.shadowRoot.querySelector(".error");
    error.textContent = message;
    error.hidden = false;
    if (!this._before) this.shadowRoot.querySelector(".body").textContent = "";
  }

  _name(entityId) {
    return this._hass.states[entityId]?.attributes?.friendly_name || entityId;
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
          ${purposes
            .map((p) => `<option value="${escape(p.value)}"${p.value === draft.purpose ? " selected" : ""}>${escape(p.label)}</option>`)
            .join("")}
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

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail, bubbles: true, composed: true }));
  }
}

if (!customElements.get("aod-area-setup")) {
  customElements.define("aod-area-setup", AreaSetup);
}
