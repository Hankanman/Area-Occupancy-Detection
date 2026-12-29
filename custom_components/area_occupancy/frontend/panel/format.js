// How the page writes numbers and times, and reads typed ones (#1208). Pure:
// no DOM, so it is tested under node. The time priors card ships on its own
// and keeps its own.

/** A 0..1 share as a whole percentage (no sign). */
export const percent = (value) => Math.round((Number(value) || 0) * 100);

/** "1 sensor", "2 sensors". */
export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** A reading: whole from 100 up, else to one decimal; a dash for none. */
export const number = (value) => {
  const n = Number(value);
  if (!Number.isFinite(n)) return "–";
  return Math.abs(n) >= 100 ? n.toFixed(0) : n.toFixed(1);
};

/** A typed number: "1.5", "1,5" or ".5". Null when empty, undefined when it isn't one. */
export function parseNumber(text) {
  const typed = String(text).trim();
  if (!typed) return null;
  return /^-?(\d+([.,]\d*)?|[.,]\d+)$/.test(typed) ? Number(typed.replace(",", ".")) : undefined;
}

// --- Lengths of time -------------------------------------------------------

/** A setting's seconds: "45 s", "2 min 30 s". */
export const duration = (seconds) => {
  const s = Math.round(Number(seconds) || 0);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  const rest = s % 60;
  return rest ? `${m} min ${rest} s` : `${m} min`;
};

/** A running count, so whole seconds gone by: "45 s", "2 min 0 s", "1 h 5 min". */
export const walkDuration = (ms) => {
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
};

/** Roughly how long, from hours: "20 min", "5 h", "3 days". */
export const hoursText = (hours) => {
  const h = Number(hours) || 0;
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min`;
  if (h < 48) return `${Math.round(h)} h`;
  return `${Math.round(h / 24)} days`;
};

/** Wrong time, to the minute: "25 min", "1 h 30 min". */
export const minutesText = (minutes) => {
  const raw = Number(minutes) || 0;
  // Seconds of error shouldn't read as none.
  if (raw > 0 && raw < 0.5) return "under 1 min";
  const m = Math.round(raw);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  return m % 60 ? `${h} h ${m % 60} min` : `${h} h`;
};

/** A total in one figure, from seconds: "25 min", "1.5 h". */
export const totalText = (seconds) => {
  const m = (Number(seconds) || 0) / 60;
  return m >= 90 ? `${(m / 60).toFixed(1)} h` : m > 0 && m < 1 ? "under 1 min" : `${Math.round(m)} min`;
};

/** A period's length as it is read out: "25 min", "2 h 0 min". */
export function lengthText(ms) {
  const minutes = Math.round(ms / 60e3);
  if (minutes < 1) return "under a minute";
  const hours = Math.floor(minutes / 60);
  return hours ? `${hours} h ${minutes % 60} min` : `${minutes} min`;
}

// --- How long ago ----------------------------------------------------------

/** Since an ISO time: "just now", "5 h ago", "never". */
export const agoText = (iso) => {
  const then = Date.parse(iso);
  if (!Number.isFinite(then)) return "never";
  const minutes = Math.round((Date.now() - then) / 60000);
  if (minutes < 1) return "just now";
  return `${hoursText(minutes / 60)} ago`;
};

/** A signal's age in seconds: "12 seconds ago", "3 minutes ago". */
export const secondsAgo = (seconds) => {
  if (seconds < 10) return "just now";
  if (seconds < 60) return `${seconds} seconds ago`;
  return `${plural(Math.round(seconds / 60), "minute")} ago`;
};

// --- Clock times and dates -------------------------------------------------

/** A time of day as the browser writes it, with the weekday if asked. */
export const clockTime = (t, lang = navigator.language || "en", weekday = undefined) =>
  new Intl.DateTimeFormat(lang, { weekday, hour: "2-digit", minute: "2-digit" }).format(new Date(t));

const pad = (n) => String(n).padStart(2, "0");

/** A 24-hour "18:42" (or "18:42:05"), as the tag editor writes times. */
export const clock24 = (ms, seconds) => {
  const d = new Date(ms);
  return `${pad(d.getHours())}:${pad(d.getMinutes())}${seconds ? `:${pad(d.getSeconds())}` : ""}`;
};

/** A local date as the value of an <input type="date">. */
export const dateValue = (t) => {
  const d = new Date(t);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
};

// <input type="datetime-local"> works in local time, without a zone.
export const localValue = (ms) => `${dateValue(ms)}T${clock24(ms, true)}`;

// The sensor is already called "Carried devices"; say where it's from instead.
const TYPE_NAMES = { carried_devices: "Bermuda" };

export const typeLabel = (inputType) =>
  TYPE_NAMES[inputType] ||
  String(inputType || "sensor")
    .replace(/_/g, " ")
    .replace(/^./, (c) => c.toUpperCase());

/** What decides an area by two levels, if anything does: the whole-home model or its room tracker. */
const decider = (area) => ({ whole_home: area?.whole_home, tracker: area?.tracker })[area?.method] ?? null;

/**
 * The levels an area decides by: with two, switch-on and clear (it holds its
 * last state between them); on decay, the one threshold.
 */
export const levels = (area) => {
  const by = decider(area);
  return by
    ? { threshold: by.on_threshold, clear: by.clear_threshold }
    : { threshold: area?.threshold ?? null, clear: null };
};

/** Whether an occupied area is only still so: under its switch-on level. */
export const holding = (area) => Boolean(decider(area)?.holding);

/** What to call that, and why; null if it isn't so. */
export const holdingText = (area) => {
  if (!holding(area)) return null;
  const { clear_threshold: clear } = decider(area);
  return area.method === "whole_home" && Number(area.probability) < Number(clear)
    ? ["Clearing", "The whole-home model thinks everyone has left; the room clears two minutes after that"]
    : ["Holding", `Below the switch-on level but above the clear level: the room stays occupied until the probability falls below ${percent(clear)}%`];
};

/** Whether a room's tracker is still waiting for its week of history. */
export const collecting = (tracker) => String(tracker.reason).startsWith("collecting");

/** "day 4 of 7" for a room still collecting history. */
export const historyText = (tracker) =>
  `day ${Math.floor(Number(tracker.history_days) || 0)} of ${Number(tracker.engage_days) || 7}`;
