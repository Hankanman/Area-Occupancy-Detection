// What the plan asks of Home Assistant for a device (#937). Home Assistant
// decides who may: a refusal is shown, never worked round.

import { errorText } from "./errors.js";

/** Call a service on one entity, leaving its refusal for us to show. */
export const callEntity = (hass, domain, service, entityId) =>
  Promise.resolve().then(() => hass.callService(domain, service, { entity_id: entityId }, undefined, false));

export const moreInfo = (el, entityId) =>
  el.dispatchEvent(new CustomEvent("hass-more-info", { detail: { entityId }, bubbles: true, composed: true }));

export const refusal = (hass, entityId, err) =>
  `Couldn't control ${hass.states[entityId]?.attributes?.friendly_name ?? entityId}: ${errorText(err)}`;

/** Home Assistant's own toast. */
export const notify = (el, hass, entityId, err) =>
  el.dispatchEvent(
    new CustomEvent("hass-notification", { detail: { message: refusal(hass, entityId, err) }, bubbles: true, composed: true })
  );

/** A device's page in Home Assistant. */
export const devicePage = (id) => `/config/devices/device/${encodeURIComponent(id)}`;

/**
 * A press on an `a[data-navigate]`: go there as Home Assistant does, with no
 * reload. True when the event was one.
 */
export function followLink(event) {
  const link = event.target.closest?.("a[data-navigate]");
  if (!link) return false;
  event.preventDefault();
  history.pushState(null, "", link.getAttribute("href"));
  globalThis.dispatchEvent(new CustomEvent("location-changed", { detail: { replace: false } }));
  return true;
}
