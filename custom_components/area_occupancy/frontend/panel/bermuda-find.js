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
      find.rises.set(value, { rise: Math.max(rise, find.rises.get(value)?.rise ?? 0), changes: d.changes === true });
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

/**
 * The devices that rose most, the likeliest first. One that keeps changing its
 * address may only have taken a new one, so it counts when nothing else rose.
 */
export function matches(find) {
  const all = [...find.rises].sort((a, b) => b[1].rise - a[1].rise || a[0].localeCompare(b[0]));
  const fixed = all.filter(([, m]) => !m.changes);
  return (fixed.length ? fixed : all).slice(0, SHOWN).map(([value]) => value);
}

const button = (key, text, plain = false) =>
  `<ha-button${plain ? ' appearance="plain"' : ""} data-${key} data-key="${key}">${text}</ha-button>`;

/** The matches as rows, for those there is still something to say about. */
function matchRows(find, chooser, ticks, found, ctx) {
  const values = matches(find);
  const rows = joinRows(chooser, ticks, found, ctx, new Set(values));
  return values.map((value) => rows.find((r) => r.value.toLowerCase() === value)).filter(Boolean);
}

function verdict(find, rows) {
  const [first, second] = rows.map((r) => find.rises.get(r.value.toLowerCase()));
  if (!first) return "Listening…";
  if (first.changes) {
    return "What came closer keeps changing its address, so ticking it won't last. If it's your phone or watch, set it up with Home Assistant's Private BLE Device.";
  }
  const next = rows[0].ticked && !rows[0].fresh ? "Bermuda follows it already: give it a name below if it needs one." : "Tick it to have Bermuda follow it.";
  if (!second) return `This is probably it. ${next}`;
  if (first.rise - second.rise >= CLEAR_LEAD) return `The first one is probably it. ${next}`;
  return "More than one came closer. Put down anything else you're carrying and start again, or tick the one you know.";
}

const STAY = "Stay there for a few seconds…";
const CLOSER = "Now hold it right next to a proxy.";

/** What a screen reader should be told now, in a place that is never redrawn. */
export function findSays(find, chooser, ticks, found, ctx) {
  if (!find || find.stage === "ready") return "";
  if (find.stage === "away") return STAY;
  const rows = matchRows(find, chooser, ticks, found, ctx);
  return rows.length ? `${verdict(find, rows)} ${rows[0].title}` : CLOSER;
}

function closeHtml(find, chooser, ticks, found, ctx) {
  const rows = matchRows(find, chooser, ticks, found, ctx);
  const stuck =
    !rows.length && find.readings >= PATIENCE
      ? `<p class="hint">Nothing has come closer yet. Try another proxy, or start again from further away. A phone may send nothing until its BLE transmitter is on.</p>`
      : "";
  return `<p><strong>${CLOSER}</strong> Keep it there for up to half a minute.</p>
    <p>${verdict(find, rows)}</p>${stuck}${rows.map((r) => rowHtml(r, "", ctx, false)).join("")}`;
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
      ? `<p><strong>${STAY}</strong></p>`
      : closeHtml(find, chooser, ticks, found, ctx);
  return `<h4>Which one is this?</h4>${body}
    <div class="find-actions">${button("find-start", "Start again", true)}${back}</div>`;
}

export const findButton = button("find", "Which one is this?", true);
