/**
 * Naming a device as it is ticked (#1127). Bermuda only registers a device some
 * while after its choice is saved, so names are kept here until then and given
 * through Home Assistant's own device registry, as the signed-in admin. They
 * outlive the guide, not the page.
 */
import { errorText } from "./errors.js";
import { escape } from "./setup.js";

const EVERY_MS = 5000;
/** About three minutes: Bermuda says up to one, on a quick machine. */
const TRIES = 36;

/** The name to start with: only a phone's, whose own name says whose it is. */
export const firstName = (data) => (data?.kind === "phone" ? data.name || "" : "");

/** The box under a newly ticked row. */
export const nameField = (value, title, name) =>
  `<div class="naming"><input type="text" data-naming="${escape(value)}" data-key="naming-${escape(value)}" maxlength="100" autocomplete="off"
    aria-label="${escape(`Name for ${title}`)}" placeholder="Give it a name (optional)" value="${escape(name)}"></div>`;

/** A followed device's row while it is renamed (#1148). */
export const renameRow = (device, text) =>
  `<li><span class="renaming"><input type="text" data-rename-text data-key="rename-text" maxlength="100" autocomplete="off"
    aria-label="${escape(`New name for ${device.name || "Unknown device"}`)}" value="${escape(text)}"></span>
    <ha-button data-rename-save data-key="rename-save">Save</ha-button><ha-button appearance="plain" data-rename-cancel data-key="rename-cancel">Cancel</ha-button></li>`;

/** Give a device its name in Home Assistant. */
export const nameDevice = (hass, deviceId, name) =>
  hass.callWS({ type: "config/device_registry/update", device_id: deviceId, name_by_user: name });

/** Names waiting for their device, by Bermuda's address in lower case. */
const waiting = new Map();
const watchers = new Set();
let problem = "";
let tries = 0;
let running = false;

const say = (words) => {
  problem = words;
  watchers.forEach((watcher) => watcher());
};

/** What to tell of the naming, whichever guide or step is open: "" for nothing. */
export const namingSays = () => {
  if (problem || !waiting.size) return problem;
  const names = [...waiting.values()].map((w) => w.name).join(", ");
  return `Naming ${names} once Bermuda has added ${waiting.size === 1 ? "it" : "them"}. This takes up to a minute: keep this page open.`;
};

/** Call back whenever that changes, until the function returned is called. */
export const watchNaming = (watcher) => {
  watchers.add(watcher);
  return () => watchers.delete(watcher);
};

/** A problem that was on screen isn't told again. */
export const namingSeen = () => {
  problem = "";
};

/**
 * Take over the names of a save: `names` maps an address to `{name, typed}`;
 * one not typed never replaces a name given before. `followed` is every address
 * now ticked, so a name still waiting for one unticked since is dropped.
 * `setup` reads the guide's state. Resolves once nothing is waiting.
 */
export async function nameWhenThere(hass, setup, names, followed, wait = (ms) => new Promise((done) => setTimeout(done, ms))) {
  for (const address of waiting.keys()) if (!followed.includes(address)) waiting.delete(address);
  names.forEach((wanted, address) => waiting.set(address, wanted));
  tries = 0;
  say("");
  // One round at a time: an earlier save's goes on with these.
  if (running) return;
  running = true;
  const failed = [];
  while (waiting.size && tries++ < TRIES) {
    await wait(EVERY_MS);
    let devices;
    try {
      ({ devices } = await setup());
    } catch {
      continue; // restarting, or away for a moment
    }
    for (const device of devices) {
      const wanted = waiting.get(device.address);
      if (!wanted) continue;
      waiting.delete(device.address);
      if (device.name === wanted.name || (device.named && !wanted.typed)) continue;
      try {
        await nameDevice(hass, device.device_id, wanted.name);
      } catch (err) {
        failed.push(`${wanted.name} (${errorText(err)})`);
      }
    }
  }
  running = false;
  failed.push(...[...waiting.values()].map((w) => `${w.name} (Bermuda hasn't added it yet)`));
  waiting.clear();
  say(failed.length ? `Couldn't name ${failed.join(", ")}. Once it's listed under Devices, press Rename.` : "");
}
