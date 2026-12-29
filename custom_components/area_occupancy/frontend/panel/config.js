/** Changing an area's settings from the page (#712), admins only. */
import { escape } from "./html.js";
import { AodSheet, sheetBaseStyle } from "./sheet-element.js";
import { sheet } from "./styles.js";

/**
 * The keys the form changed, as `set_area_option` takes them. Untouched
 * settings are left out, so nothing else in the area is rewritten.
 */
export const changedSettings = (before, after) =>
  Object.fromEntries(Object.entries(after).filter(([key, value]) => before[key] !== value));

const css = `
.sheet { width: min(480px, calc(100vw - 32px)); overflow: auto; padding: var(--ha-space-6, 24px); }
h2 { margin: 0 0 var(--ha-space-4, 16px); }
.field { display: block; margin-block-end: var(--ha-space-4, 16px); }
.field > span { display: block; font-weight: var(--ha-font-weight-medium, 500); margin-block-end: var(--ha-space-1, 4px); }
.hint { display: block; color: var(--secondary-text-color, #5e5e5e); font-size: var(--ha-font-size-s, 12px); }
.check { display: flex; gap: var(--ha-space-2, 8px); align-items: start; }
input[type="number"] {
  box-sizing: border-box; width: 100%; font: inherit; padding: var(--ha-space-2, 8px);
  color: var(--primary-text-color, #141414);
  background: var(--secondary-background-color, #f5f5f5);
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-sm, 4px);
}
input:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 1px; }
.actions { justify-content: flex-end; }
.error { color: var(--error-color, #db4437); }
`;
const style = sheet(css);

/** A sheet over the page with one area's tunables. */
class AreaSettings extends AodSheet {
  constructor() {
    super([sheetBaseStyle, style], "settings-close");
  }

  /** Open for `areaName` with its stored `settings` (from the area detail). */
  open(areaName, settings, wholeHome = false) {
    this._settings = settings;
    this._busy = false;
    const { limits } = settings;
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <form class="sheet" role="dialog" aria-modal="true" aria-labelledby="settings-title" novalidate>
        <h2 id="settings-title">${escape(areaName)} settings</h2>
        <label class="field"><span>Occupancy threshold (%)</span>
          <input type="number" name="threshold" min="${Number(limits.threshold[0])}" max="${Number(limits.threshold[1])}"
            step="any" required value="${Number(settings.threshold)}">
          <small class="hint">The room is occupied at or above this probability.${wholeHome ? " Not used while the whole-home model is on." : ""}</small></label>
        <label class="field check"><input type="checkbox" name="decay_enabled"${settings.decay_enabled ? " checked" : ""}>
          <span>Fade out after activity stops<small class="hint">Decay: the probability falls gradually.</small></span></label>
        <label class="field"><span>Half-life (seconds)</span>
          <input type="number" name="decay_half_life" min="0" max="${Number(limits.half_life[1])}" step="any" required
            value="${Number(settings.decay_half_life)}">
          <small class="hint">0 uses the purpose's value, ${Number(settings.purpose_half_life)} s.</small></label>
        <label class="field"><span>Minimum baseline (0 to 1)</span>
          <input type="number" name="min_prior_override" min="0" max="1" step="any" required
            value="${Number(settings.min_prior_override)}">
          <small class="hint">A floor under the learned baseline. 0 turns it off.</small></label>
        <label class="field check"><input type="checkbox" name="closed_door_hold"${settings.closed_door_hold ? " checked" : ""}>
          <span>Wasp in Box<small class="hint">Hold the room while its door stays closed after activity.</small></span></label>
        <p class="error" role="alert" hidden></p>
        <div class="actions">
          <ha-button appearance="plain" data-close>Cancel</ha-button>
          <ha-button data-save>Save</ha-button>
        </div>
      </form>`;
    this.shadowRoot.querySelector("input").focus();
  }

  _values() {
    const inputs = this.shadowRoot.querySelectorAll("input");
    return Object.fromEntries(
      [...inputs].map((i) => [i.name, i.type === "checkbox" ? i.checked : Number(i.value)])
    );
  }

  _onClick(event) {
    if (event.target.closest("[data-close]")) return this._emit("settings-close");
    if (!event.target.closest("[data-save]") || this._busy) return undefined;
    if (!this.shadowRoot.querySelector("form").checkValidity()) {
      return this.fail("One of the values is outside its range.");
    }
    const changes = changedSettings(this._settings, this._values());
    if (!Object.keys(changes).length) return this._emit("settings-close");
    this._busy = true;
    return this._emit("settings-save", changes);
  }

}

if (!customElements.get("aod-area-settings")) {
  customElements.define("aod-area-settings", AreaSettings);
}
