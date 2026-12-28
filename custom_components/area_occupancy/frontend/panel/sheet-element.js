// What the page's dialogs share (#1208): the sheet over the page, its CSS, and
// how it closes, fails and speaks to the page.

import { sheet } from "./styles.js";

/** The backdrop and the card over it. Each dialog sets its own size and layout. */
export const sheetBaseCss = `
:host { position: fixed; inset: 0; z-index: 10; display: grid; place-items: center; }
.backdrop { position: absolute; inset: 0; background: rgb(0 0 0 / .32); }
.sheet {
  position: relative; box-sizing: border-box; max-height: calc(100vh - 32px);
  background: var(--card-background-color, #fff);
  color: var(--primary-text-color, #141414);
  border-radius: var(--ha-border-radius-lg, 12px);
  box-shadow: 0 8px 32px rgb(0 0 0 / .3);
  font-family: var(--ha-font-family-body, Roboto, sans-serif);
  font-size: var(--ha-font-size-m, 14px);
}
h2 { font-size: var(--ha-font-size-xl, 20px); font-weight: var(--ha-font-weight-normal, 400); }
.actions { display: flex; gap: var(--ha-space-2, 8px); }
`;
export const sheetBaseStyle = sheet(sheetBaseCss);

const formCss = `
.sheet { display: flex; flex-direction: column; width: min(560px, calc(100vw - 32px)); }
h2 { margin: 0; padding: var(--ha-space-6, 24px) var(--ha-space-6, 24px) var(--ha-space-3, 12px); }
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
.actions { justify-content: flex-end; padding: var(--ha-space-4, 16px) var(--ha-space-6, 24px); }
`;
/** A sheet with a form in a body that scrolls: area, house and auto set-up. */
export const sheetStyle = sheet(sheetBaseCss + formCss);

/** Whether two lists hold the same things, in any order. */
export const sameSet = (a, b) => a.length === b.length && a.every((x) => b.includes(x));

/**
 * A dialog over the page: its shadow root and sheets, clicks and changes handed
 * to `_onClick` and `_onChange`, and Escape sending `closeEvent` (null: the
 * dialog handles its own keys).
 */
export class AodSheet extends HTMLElement {
  constructor(styles, closeEvent = "setup-close") {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.adoptedStyleSheets = styles;
    this.shadowRoot.addEventListener("click", (e) => this._onClick(e));
    if (this._onChange) this.shadowRoot.addEventListener("change", (e) => this._onChange(e));
    if (closeEvent) {
      this.addEventListener("keydown", (e) => {
        if (e.key === "Escape") this._emit(closeEvent);
      });
    }
  }

  /** The frame of a form sheet: a title, a body still loading, Cancel and `buttons`. */
  _shell(titleId, title, buttons) {
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="${titleId}" tabindex="-1">
        <h2 id="${titleId}">${title}</h2>
        <div class="body"><ha-spinner></ha-spinner></div>
        <p class="error" role="alert" hidden></p>
        <div class="actions">
          <ha-button appearance="plain" data-close>Cancel</ha-button>
          ${buttons}
        </div>
      </div>`;
  }

  /** Take focus while loading, so Escape works. */
  focusDialog() {
    this.shadowRoot.querySelector(".sheet").focus();
  }

  /** Show why a load or save failed, and allow another try. */
  fail(message) {
    this._busy = false;
    const body = this.shadowRoot.querySelector(".body");
    if (body) body.inert = false;
    const error = this.shadowRoot.querySelector(".error");
    error.textContent = message;
    error.hidden = false;
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail, bubbles: true, composed: true }));
  }

  /** An entity's friendly name, from the `hass` the dialog was opened with. */
  _name(entityId) {
    return this._hass.states[entityId]?.attributes?.friendly_name || entityId;
  }
}
