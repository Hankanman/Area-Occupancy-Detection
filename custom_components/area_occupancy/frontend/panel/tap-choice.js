// "A tap" in a placed device's bar (#937): automatic, details only, or one of
// the device's entities to work. Markup only; device-tray.js saves it.

import { shortName } from "./device-dialog.js";
import { automatic, domainOf, guardedBy, tappable } from "./live-devices.js";
import { escape } from "./floor-plan-shared.js";

const verb = (id) => (domainOf(id) === "media_player" ? "plays or pauses" : "switches");

/** The bar's parts for a placement, as [slot, html]; none where a tap has no say. */
export function tapParts(hass, placement) {
  // Gone or disabled, a tap only opens the dialog.
  if (!hass?.states || placement.orphaned || placement.disabled) return [["tap", ""], ["tapHint", ""]];
  const device = hass.devices?.[placement.device_id];
  const deviceName = device?.name_by_user || device?.name || placement.name;
  const named = (id) => shortName(hass, { entity_id: id }, deviceName);
  const auto = automatic(hass, placement);
  const words = auto.type === "run" ? `${verb(auto.entity_id)} ${named(auto.entity_id)}` : auto.type === "info" ? "shows details" : "shows all entities";
  const ids = tappable(hass, placement);
  // A chosen entity with no state just now stays listed, as what is stored.
  if (placement.tap && placement.tap !== "info" && !ids.includes(placement.tap)) ids.push(placement.tap);
  const options = [["", `Automatic (${words})`], ["info", "Shows details"], ...ids.map((id) => [id, `${verb(id)[0].toUpperCase()}${verb(id).slice(1)} ${named(id)}`])];
  // A lost choice is its own line, so that picking anything else is a change.
  if (placement.tap_lost) options.unshift(["lost", "Chosen entity is gone"]);
  const picked = placement.tap_lost ? "lost" : (placement.tap ?? "");
  const listed = options
    .map(([value, label]) => `<option value="${escape(value)}"${value === picked ? " selected" : ""}>${escape(label)}</option>`)
    .join("");
  const guard = guardedBy(hass, placement);
  const hint = placement.tap_lost
    ? "The entity chosen for a tap can't be used any more, so a tap shows details or all of the device's entities."
    : guard && ids.length
      ? `Automatic doesn't switch this: the device has ${guard}.`
      : "";
  return [
    ["tap", `<label>A tap<select name="tap" data-device="${escape(placement.id)}">${listed}</select></label>`],
    ["tapHint", hint ? `<p class="hint">${escape(hint)}</p>` : ""],
  ];
}
