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
@media (prefers-reduced-motion: reduce) {
  .device.moving::after { animation: none; scale: 1.3; opacity: 0.6; }
}
`);
