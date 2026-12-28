// The Bermuda guide's stylesheet (bermuda-guide.js): the sheet, the list of
// steps and what the steps hold, on a wide screen and a phone.

import { sheet } from "./styles.js";

const css = `
/* Over the floor plan's bar and docked dialog (z-index 30), on a phone too. */
:host { z-index: 31; }
.sheet { width: min(760px, calc(100vw - 32px)); height: min(620px, calc(100vh - 32px)); }
header { display: flex; align-items: center; justify-content: space-between; gap: var(--ha-space-2, 8px); padding: var(--ha-space-3, 12px) var(--ha-space-3, 12px) var(--ha-space-2, 8px) var(--ha-space-6, 24px); }
header h2 { padding: 0; }
.close, .step { font: inherit; color: inherit; background: none; border: 0; cursor: pointer; border-radius: var(--ha-border-radius-md, 8px); }
.close { width: 44px; height: 44px; flex: none; }
.columns { flex: 1; min-height: 0; display: grid; grid-template-columns: 210px minmax(0, 1fr); border-block: 1px solid var(--divider-color, #0000001f); }
ol { list-style: none; margin: 0; padding: var(--ha-space-2, 8px); border-inline-end: 1px solid var(--divider-color, #0000001f); overflow: auto; }
.step { display: flex; align-items: center; gap: var(--ha-space-3, 12px); width: 100%; min-height: 48px; padding: var(--ha-space-1, 4px) var(--ha-space-2, 8px); text-align: start; }
.step ha-icon { flex: none; color: var(--secondary-text-color, #5e5e5e); }
.step.done ha-icon { color: var(--success-color, #43a047); }
.step small { display: block; color: var(--secondary-text-color, #5e5e5e); font-size: var(--ha-font-size-s, 12px); }
.step[aria-current] { background: color-mix(in srgb, var(--primary-color, #009ac7) 14%, transparent); font-weight: var(--ha-font-weight-medium, 500); }
@media (hover: hover) { .step:hover, .close:hover { background: var(--secondary-background-color, #e5e5e5); } }
.close:focus-visible { outline: 2px solid var(--primary-color, #009ac7); }
.body { padding-block: var(--ha-space-4, 16px); line-height: 1.5; overflow-wrap: anywhere; }
.body:focus { outline: none; }
.body h3 { margin: 0 0 var(--ha-space-3, 12px); }
.body h3 .hint { display: inline; margin-inline-start: var(--ha-space-2, 8px); font-weight: var(--ha-font-weight-normal, 400); }
.body p { margin: 0 0 var(--ha-space-3, 12px); }
.body p.hint { font-size: var(--ha-font-size-m, 14px); }
.body ha-alert { display: block; margin-block-end: var(--ha-space-3, 12px); }
.body > .link { display: inline-flex; align-items: center; min-height: 44px; margin-block-end: var(--ha-space-2, 8px); }
.body > ha-button { display: block; width: fit-content; margin-block-end: var(--ha-space-3, 12px); }
a { color: var(--primary-color, #009ac7); }
.rows { list-style: none; margin: 0 0 var(--ha-space-3, 12px); padding: 0; }
.rows li { display: flex; align-items: center; justify-content: space-between; gap: var(--ha-space-3, 12px); min-height: 44px; border-block-end: 1px solid var(--divider-color, #0000001f); }
.rows .hint { display: block; }
.rows .link { flex: none; display: inline-flex; align-items: center; min-height: 44px; }
.check.carried { margin: 0; }
.check.carried input { width: 20px; height: 20px; }
.check[hidden] { display: none; }
.check.found { align-items: flex-start; padding-block: 3px; margin: 0; line-height: 1.3; border-block-end: 1px solid var(--divider-color, #0000001f); }
.check.found input { flex: none; margin-block-start: 1px; }
.found .about { flex: 1; min-width: 0; }
.found .top { display: flex; align-items: baseline; justify-content: space-between; gap: var(--ha-space-3, 12px); }
.found .name { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: var(--ha-font-weight-medium, 500); }
.found .signal { flex: none; white-space: nowrap; font-size: var(--ha-font-size-s, 12px); }
.found .sub { display: block; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color, #5e5e5e); }
.found .address { margin-inline-start: var(--ha-space-1, 4px); font-size: 11px; font-family: var(--ha-font-family-code, monospace); }
.chip { display: inline-block; padding-inline: 6px; border: 1px solid; border-radius: 999px; line-height: 16px; }
.signal[data-level="strong"] .chip { border-color: var(--success-color, #43a047); background: color-mix(in srgb, var(--success-color, #43a047) 22%, transparent); }
.signal[data-level="fair"] .chip { border-color: var(--warning-color, #ffa600); background: color-mix(in srgb, var(--warning-color, #ffa600) 22%, transparent); }
.signal[data-level="weak"] .chip { border-color: var(--error-color, #db4437); background: color-mix(in srgb, var(--error-color, #db4437) 22%, transparent); }
.body h4 { margin: var(--ha-space-2, 8px) 0 0; }
.choose-bar select { flex: none; width: auto; height: 44px; box-sizing: border-box; font: inherit; color: inherit; background: var(--card-background-color, #fff); padding-inline: var(--ha-space-2, 8px); border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
/* Room for the choices, at a size that doesn't follow what's in them. */
@media (min-width: 601px) {
  .sheet[data-choosing] { width: min(1000px, calc(100vw - 32px)); height: 90vh; }
  [data-choosing] .body { padding-block: var(--ha-space-2, 8px); }
  /* The bar sticks at the body's padding, or its top is cut off. */
  [data-choosing] .choose-bar { top: calc(-1 * var(--ha-space-2, 8px)); }
  [data-choosing] .body h3, [data-choosing] .body h3 ~ p { margin-block-end: var(--ha-space-1, 4px); }
}
.body summary { min-height: 44px; display: flex; align-items: center; gap: var(--ha-space-2, 8px); cursor: pointer; }
.body summary::before { content: "▸"; }
details[open] > summary::before { content: "▾"; }
.body section > ha-button, .body [data-more] { display: block; width: fit-content; }
.check.carried { min-height: 44px; align-items: center; }
.choose-bar { position: sticky; top: calc(-1 * var(--ha-space-4, 16px)); z-index: 1; display: flex; flex-wrap: wrap; align-items: center; gap: var(--ha-space-2, 8px); padding-block: var(--ha-space-2, 8px); background: var(--card-background-color, #fff); }
.found[hidden] + .naming { display: none; }
.also { margin-block-start: var(--ha-space-2, 8px); padding-block-start: var(--ha-space-2, 8px); border-block-start: 1px solid var(--divider-color, #0000001f); }
.naming { padding-block: var(--ha-space-1, 4px) var(--ha-space-2, 8px); padding-inline-start: 32px; }
.renaming { flex: 1; min-width: 0; }
.naming input, .renaming input { width: min(360px, 100%); height: 44px; box-sizing: border-box; font: inherit; color: inherit; background: none; padding-inline: var(--ha-space-3, 12px); border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
.say { position: absolute; width: 1px; height: 1px; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
.find-actions { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); margin-block-start: var(--ha-space-3, 12px); }
.walk-who { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); margin-block-end: var(--ha-space-3, 12px); }
.walk-who button { min-height: 44px; padding-inline: var(--ha-space-4, 16px); font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
.walk-who button[aria-pressed="true"] { border-color: var(--primary-color, #009ac7); background: color-mix(in srgb, var(--primary-color, #009ac7) 14%, transparent); }
.body p.walk-room { margin: 0; font-size: 40px; line-height: 1.2; font-weight: var(--ha-font-weight-bold, 700); }
.body p.walk-for { font-size: 24px; min-height: 1.5em; }
.choose-bar input { flex: 1 1 160px; min-width: 0; height: 44px; box-sizing: border-box; font: inherit; color: inherit; background: none; padding-inline: var(--ha-space-3, 12px); border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
.actions { align-items: center; padding-block: var(--ha-space-3, 12px); padding-inline: var(--ha-space-4, 16px); }
.actions [data-refresh] { margin-inline-end: auto; }
ha-button { --ha-button-height: 44px; }
.naming-now:not([hidden]) { margin: 0; padding-block: var(--ha-space-2, 8px); padding-inline: var(--ha-space-4, 16px); border-block-start: 1px solid var(--divider-color, #0000001f); }
.error:not([hidden]) { margin: 0; padding-block: var(--ha-space-2, 8px); }
@media (max-width: 600px) {
  .sheet { width: 100vw; height: 100vh; height: 100dvh; max-height: none; border-radius: 0; padding-block: env(safe-area-inset-top) env(safe-area-inset-bottom); }
  header { padding-inline-start: var(--ha-space-4, 16px); }
  .columns { grid-template-columns: minmax(0, 1fr); grid-template-rows: auto minmax(0, 1fr); }
  ol { display: flex; justify-content: space-between; border-inline-end: 0; border-block-end: 1px solid var(--divider-color, #0000001f); overflow: visible; }
  .step { justify-content: center; flex: 0 1 48px; min-width: 0; }
  .step .words { display: none; }
  .found .top { flex-direction: column; align-items: flex-start; gap: 0; }
  .found .name, .found .signal { white-space: normal; }
  .body { padding-inline: var(--ha-space-4, 16px); }
  .actions { padding-inline: var(--ha-space-2, 8px); gap: var(--ha-space-1, 4px); }
}
`;
export const guideStyle = sheet(css);
