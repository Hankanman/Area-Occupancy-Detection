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
