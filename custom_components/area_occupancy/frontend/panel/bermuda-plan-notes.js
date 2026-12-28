// What the plan, the device column and the house settings say about Bermuda:
// receivers not on the plan, sensors still to turn on, and the way into the
// guide (bermuda-guide.js). Markup only; what is missing is worked out by
// placement-edit.js, which this reads and which knows nothing of it.

import { describe, missingReceivers } from "./placement-edit.js";
import { escape } from "./html.js";
import { devicePage } from "./live-actions.js";

export const MISSING = "Bluetooth receivers not on the plan:";

/**
 * The Bermuda sensors an admin must turn on for a rough position in the room
 * (#1077), per carried device. Home Assistant has them off; AOD leaves them.
 */
export function sensorsNote(data, cls = "hint", slot = "") {
  return (data.distance_sensors || [])
    .map((d) => `<p class="${cls}"${slot}>To show roughly where ${escape(d.name)} is in a room, turn on: ${escape(d.sensors.join(", "))}. <a href="${devicePage(d.device_id)}" data-navigate>Open its device page</a></p>`)
    .join("");
}

/** Opens the step-by-step Bermuda setup (#1109). */
export const GUIDE_BUTTON = `<ha-button appearance="plain" data-bermuda>Set up Bermuda</ha-button>`;

/** Whether the plan should offer it: Bermuda is installed, and nobody carries anything yet. */
export const guideWanted = (data) => Boolean(data.bermuda && !data.carried?.length);

/**
 * What another tool's plan lacks or has wrong for Bermuda, to be put right
 * there or in Home Assistant: nothing is placed from here.
 */
export function receiverNote(data) {
  const missing = missingReceivers(data).map((r) => r.name);
  const wrong = (data.placements || [])
    .filter((p) => p.bermuda_problem)
    .map((p) => `<p class="secondary" slot="side">${escape(describe(p).name)}: ${escape(p.bermuda_problem)} <a href="${devicePage(p.device_id)}" data-navigate>Open its device page</a></p>`);
  const off = sensorsNote(data, "secondary", ` slot="side"`);
  const note = (missing.length ? `<p class="secondary" slot="side">${MISSING} ${escape(missing.join(", "))}</p>` : "") + wrong.join("") + off;
  return note && data.bermuda ? `${note}<div slot="side">${GUIDE_BUTTON}</div>` : note;
}
