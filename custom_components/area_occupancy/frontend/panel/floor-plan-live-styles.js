// The look of the devices' icons in the plain view (#937): live state, and
// that they're buttons. Adopted after floor-plan-styles.js.

import { sheet } from "./styles.js";

export const liveStyle = sheet(`
/* A finger may scroll from an icon; only the browser's long-press menu goes. */
button.device { font: inherit; cursor: pointer; touch-action: manipulation; -webkit-touch-callout: none; }
.devices:not(.placing) button.device::before { content: ""; position: absolute; inset: calc(-6px * var(--unzoom, 1)); border-radius: 50%; }
.device.on { border-color: color-mix(in srgb, var(--live) 80%, var(--primary-text-color));
  background: color-mix(in srgb, var(--live) 40%, var(--card-background-color, #fff)); }
.device.on .device-icon { color: color-mix(in srgb, var(--live) 55%, var(--primary-text-color)); }
.device.unavailable { opacity: 0.45; }
.device.moving::after { content: ""; position: absolute; inset: calc(-2px * var(--unzoom, 1)); border-radius: 50%;
  border: calc(2px * var(--unzoom, 1)) solid var(--live); pointer-events: none; animation: device-pulse 1.6s ease-out infinite; }
@keyframes device-pulse { from { scale: 1; opacity: 0.9; } to { scale: 1.7; opacity: 0; } }
.device .badge { position: absolute; inset-block-start: 100%; left: 50%; translate: -50% 0; white-space: nowrap; pointer-events: none;
  margin-block-start: calc(1px * var(--unzoom, 1)); padding: 0 calc(4px * var(--unzoom, 1));
  font-size: calc(11px * var(--unzoom, 1)); line-height: 1.4; font-variant-numeric: tabular-nums;
  color: var(--primary-text-color); background: var(--card-background-color, #fff);
  border: calc(1px * var(--unzoom, 1)) solid var(--divider-color); border-radius: calc(8px * var(--unzoom, 1)); }
/* Carried devices (#1076): a row under the room's name, never a spot. */
/* Placed devices lie over the markers, so a tap on one never goes to a marker's wider reach. */
.plan:has(.carried-markers) :is(.devices, svg.names) { z-index: 1; }
.carried-row { position: absolute; display: flex; gap: 6px; width: max-content; translate: -50% -50%; scale: var(--unzoom, 1); }
.carried { position: relative; display: inline-flex; align-items: center; justify-content: center; gap: 4px; box-sizing: border-box;
  min-width: 44px; max-width: 130px; height: 24px; padding: 0 8px; cursor: pointer; touch-action: manipulation;
  font: inherit; font-size: var(--ha-font-size-s, 12px); line-height: 1; white-space: nowrap; color: var(--primary-text-color);
  background: var(--card-background-color, #fff); border: 1px solid var(--primary-color); border-radius: var(--ha-border-radius-pill, 9999px); }
.carried ha-icon { --mdc-icon-size: 16px; display: flex; flex: none; color: var(--primary-color); }
.carried span { overflow: hidden; text-overflow: ellipsis; line-height: 1.4; }
.carried:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
.carried-list { position: absolute; z-index: 2; display: flex; flex-direction: column; gap: 4px; width: max-content; padding: 4px;
  box-sizing: border-box; overflow-y: auto; overscroll-behavior: contain;
  translate: -50% -50%; scale: var(--unzoom, 1); background: var(--card-background-color, #fff);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-md, 8px); box-shadow: var(--ha-card-box-shadow, 0 4px 12px rgba(0,0,0,0.25)); }
.carried-list .carried { flex: none; height: 44px; justify-content: flex-start; }
.offplan.carried-away:empty { display: none; }
/* Roughly where a phone or tag is (#1077): soft, dashed like its marker, and
   never in the way of a tap. */
.positions { pointer-events: none; }
.positions .rough { fill: var(--primary-color); fill-opacity: 0.16; stroke: var(--primary-color); stroke-opacity: 0.55; }
.positions .rough-tie { stroke: var(--primary-color); }
.positions .rough-name { fill: var(--secondary-text-color); text-anchor: middle; }
.carried.rough { border-style: dashed; }
.legend .k-rough { width: 14px; height: 14px; border-radius: 50%; border: 1px dashed var(--primary-color);
  background: color-mix(in srgb, var(--primary-color) 16%, transparent); }
@media (pointer: coarse) { .carried-row .carried::after { content: ""; position: absolute; inset: -11px 0; } }
@media (prefers-reduced-motion: reduce) {
  .device.moving::after { animation: none; scale: 1.3; opacity: 0.6; }
}
`);
