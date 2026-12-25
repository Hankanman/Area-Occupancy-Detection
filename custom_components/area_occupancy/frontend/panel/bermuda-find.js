/**
 * "Which one is this?" (#1127): the device whose signal rises when it is held
 * next to a proxy. First a few readings with it kept away, then how far each
 * device has risen since. Nothing is stored, and nothing new is asked for:
 * these are the list's own readings, only more often.
 */
import { joinRows, rowHtml } from "./bermuda-list.js";

/** Readings taken with the device away before it is brought close. */
export const AWAY_READINGS = 3;
/** Held close, it is at least this strong, and this much stronger than before. */
const CLOSE = -70;
const RISE = 15;
/** What a proxy that didn't hear it before is taken to have heard. */
const UNHEARD = -95;
/** Older than this, a reading isn't from beside the proxy. */
const NOW = 20;
const SHOWN = 4;
/** Ahead of the next by this much, it is the likely one. */
const CLEAR_LEAD = 10;
/** Readings without a match before saying what may be wrong. */
const PATIENCE = 8;

export const newFind = () => ({ stage: "ready", readings: 0, away: new Map(), rises: new Map() });

/** Start, or start again, listening with the device away. */
export const startFind = () => ({ ...newFind(), stage: "away" });

const spot = (value, receiver) => `${value} ${receiver}`;

/** Take in one reading. True if what is on screen should be drawn again. */
export function takeReading(find, found) {
  if (find.stage === "ready") return false;
  const before = matches(find).join();
  find.readings++;
  for (const [value, d] of found) {
    // A beacon's sender is the same device twice; the beacon is the one to tick.
    if (d.beacon) continue;
    for (const { device_id, rssi } of d.signals) {
      const key = spot(value, device_id);
      if (find.stage === "away") {
        find.away.set(key, Math.max(rssi, find.away.get(key) ?? rssi));
        continue;
      }
      const rise = rssi - (find.away.get(key) ?? UNHEARD);
      if (d.age === null || d.age > NOW || rssi < CLOSE || rise < RISE) continue;
      // The most it has risen, so the order settles instead of jumping about.
      find.rises.set(value, Math.max(rise, find.rises.get(value) ?? 0));
    }
  }
  if (find.stage === "away") {
    if (find.readings < AWAY_READINGS) return false;
    find.stage = "close";
    find.readings = 0;
    return true;
  }
  return before !== matches(find).join() || find.readings === PATIENCE;
}

/** The devices that rose most, the likeliest first. */
export const matches = (find) =>
  [...find.rises]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, SHOWN)
    .map(([value]) => value);

const lead = (find, [first, second]) => find.rises.get(first) - find.rises.get(second) >= CLEAR_LEAD;

const button = (key, text, plain = false) =>
  `<ha-button${plain ? ' appearance="plain"' : ""} data-${key} data-key="${key}">${text}</ha-button>`;

function closeHtml(find, chooser, ticks, found, ctx) {
  const values = matches(find);
  const steps = `<p><strong>Now hold it right next to a proxy.</strong> Keep it there for up to half a minute.</p>`;
  if (!values.length) {
    const stuck =
      find.readings >= PATIENCE
        ? `<p class="hint">Nothing has come closer yet. Try another proxy, or start again from further away. A phone may send nothing until its BLE transmitter is on.</p>`
        : "";
    return `${steps}<p role="status">Listening…</p>${stuck}`;
  }
  const rows = joinRows(chooser, ticks, found, ctx, new Set(values));
  const row = (value) => rows.find((r) => r.value.toLowerCase() === value);
  let said = "More than one came closer. Put down anything else you're carrying and start again, or tick the one you know.";
  if (values.length === 1) said = "This is probably it. Tick it to have Bermuda follow it.";
  else if (lead(find, values)) said = "The first one is probably it. Tick it to have Bermuda follow it.";
  return `${steps}<p role="status">${said}</p>
    ${values
      .map(row)
      .filter(Boolean)
      .map((r) => rowHtml(r, "", ctx, false))
      .join("")}`;
}

/** The finder, in place of the list. */
export function findHtml(find, chooser, ticks, found, ctx) {
  const back = button("find-back", "Back to the list", true);
  if (find.stage === "ready") {
    return `<h4>Which one is this?</h4>
      <p>Take the device at least 3 metres from every proxy, and put down anything else that uses Bluetooth. Then press Start.</p>
      <div class="find-actions">${button("find-start", "Start")}${back}</div>`;
  }
  const body =
    find.stage === "away"
      ? `<p role="status"><strong>Stay there for a few seconds…</strong></p>`
      : closeHtml(find, chooser, ticks, found, ctx);
  return `<h4>Which one is this?</h4>${body}
    <div class="find-actions">${button("find-start", "Start again", true)}${back}</div>`;
}

export const findButton = button("find", "Which one is this?", true);
