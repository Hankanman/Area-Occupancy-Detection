// The area timeline: one graph, one time axis, everything that moves an
// area's occupancy (#712).
//
// A single 0–100% plot. The area's occupancy probability is the bold line,
// over its threshold (dashed). Each on/off sensor has its own horizontal
// strip of the plot (the shown ones share the height, in the key's order),
// shaded in its colour wherever it was active as AOD reads it (its active
// states), so no two overlap; each numeric sensor is a thin line scaled to its own
// range over the window (the tooltip gives its real value). The legend turns
// series on and off and, on hover, picks one out; hovering the plot reads
// every visible series at one moment.
//
// History comes from Home Assistant's recorder
// (`history/history_during_period`), so nothing new is stored. Plain
// functions over plain data: the panel fetches, this module draws.

import { sheet } from "./styles.js";

/** Time ranges the chart offers, longest last. */
export const RANGES = [
  // Short enough to place a tag to the minute (#788).
  { key: "15m", label: "15 min", ms: 15 * 60e3, tick: 2 * 60e3 },
  { key: "1h", label: "1 h", ms: 3600e3, tick: 10 * 60e3 },
  { key: "6h", label: "6 h", ms: 6 * 3600e3, tick: 3600e3 },
  { key: "24h", label: "24 h", ms: 24 * 3600e3, tick: 3 * 3600e3 },
];
export const DEFAULT_RANGE = "24h";

// Series order (and so colour): the strongest, fastest signals first,
// numeric ones last.
const TYPE_ORDER = [
  "motion", "sleep", "media", "appliance", "door", "window", "cover", "lock",
  "button", "wifi_clients", "carried_devices", "power",
];

// Colour says what kind of sensor a series is: each family of input types
// has one hue (light and dark steps), and several sensors of one family are
// shades of it (SHADES). The families were checked for colour-vision
// deficiency in this order; red and green (air and appliances) are close
// for deuteranopes, but one is always a line and the other a strip, and the
// key and tooltip name every series. "Other" is grey on purpose.
// The probability line is the theme's accent (--primary-color), drawn
// thickest; humidity's blue is deeper and always a thin line beside it.
const FAMILIES = {
  temperature: ["#ef6c1a", "#e8772a"], // orange
  humidity: ["#1f7ad6", "#4b8fe0"], // blue
  air: ["#d93a3a", "#e05555"], // red
  motion: ["#00a88f", "#0fa58c"], // teal
  light: ["#e0a400", "#c99106"], // yellow
  sleep: ["#7048e0", "#9b87f0"], // violet
  appliance: ["#2e9e3e", "#3aae4a"], // green
  media: ["#d6409f", "#e060ae"], // magenta
  openings: ["#a5642a", "#b8763a"], // brown
  // Grey, a little darker in dark mode so it stays behind the bright lines
  other: ["#7a7f87", "#6b7178"],
};

const FAMILY_OF = {
  temperature: "temperature",
  humidity: "humidity",
  co2: "air",
  co: "air",
  voc: "air",
  air_quality: "air",
  pm25: "air",
  pm10: "air",
  motion: "motion",
  illuminance: "light",
  sleep: "sleep",
  appliance: "appliance",
  power: "appliance",
  media: "media",
  door: "openings",
  window: "openings",
  cover: "openings",
  lock: "openings",
};

// The second, third… sensor of a family: lighter, darker, then further each way.
const SHADES = ["", "white 35%", "black 30%", "white 60%", "black 50%"];

/** A family's colour for its `shade`-th sensor, as a CSS value. */
const familyColour = (family, shade) => {
  const base = `var(--family-${family})`;
  const mix = SHADES[shade % SHADES.length];
  return mix ? `color-mix(in oklab, ${base}, ${mix})` : base;
};

// Categorical colours for series that aren't sensors (the home timeline's
// rooms), validated for colour-vision deficiency in this order. Past seven
// they repeat, and a repeated room's band is hatched.
const PALETTE = [
  ["#f47230", "#e76624"], // orange
  ["#00b894", "#00a888"], // aqua
  ["#f2a600", "#d28e05"], // yellow
  ["#ee7fac", "#e24d8b"], // magenta
  ["#008a17", "#0aac23"], // green
  ["#6a4ce2", "#9887ef"], // violet
  ["#ec4647", "#eb6263"], // red
];

const UNAVAILABLE = new Set(["unavailable", "unknown", ""]);

const escape = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

const rangeOf = (key) => RANGES.find((r) => r.key === key) || RANGES[RANGES.length - 1];

/** Local midnight at the start of the day holding `t`. */
export function startOfDay(t) {
  const d = new Date(t);
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

/** Local midnight `days` days after the one at `t` (DST-safe: by date, not ms). */
export function addDays(t, days) {
  const d = new Date(startOfDay(t));
  d.setDate(d.getDate() + days);
  return d.getTime();
}

/** A local date as the value of an <input type="date">. */
export const dateValue = (t) => {
  const d = new Date(t);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
};

/**
 * Where the window ends after a step back (-1) or forward (+1).
 * `end` is null for the live window (ending now). A whole-day window steps
 * by calendar day, and the first step back from live lands on yesterday;
 * shorter windows step by their own length. Null again once it reaches now.
 */
export function stepWindow(end, rangeKey, direction, now = Date.now()) {
  const range = rangeOf(rangeKey);
  if (end === null && direction > 0) return null;
  let next;
  if (range.key === "24h") {
    if (end === null) {
      next = startOfDay(now); // yesterday, the whole day
    } else if (direction < 0) {
      // A midnight end steps a day back; any other end snaps to its midnight.
      next = end === startOfDay(end) ? addDays(end, -1) : startOfDay(end);
    } else {
      next = addDays(end, 1);
    }
  } else {
    next = (end ?? now) + direction * range.ms;
  }
  return next >= now ? null : next;
}

/**
 * Where a window ending at `end` starts. A whole day ending at midnight runs
 * from the midnight before, so a clock-change day is its true 23 or 25 hours;
 * anything else is the range's length back.
 */
export function windowStart(rangeKey, end) {
  const range = rangeOf(rangeKey);
  if (range.key === "24h" && end === startOfDay(end)) return addDays(end, -1);
  return end - range.ms;
}

/** The next shorter range than `rangeKey`, or null at the shortest. */
export function zoomInRange(rangeKey) {
  const i = RANGES.findIndex((r) => r.key === rangeKey);
  return i > 0 ? RANGES[i - 1].key : null;
}

/**
 * Where a `rangeKey` window centred on `centre` ends (#788): to the minute,
 * or null (live) once it would reach now. Zooming keeps the moment in view.
 */
export function centredEnd(centre, rangeKey, now = Date.now()) {
  const range = rangeOf(rangeKey);
  const rounded = Math.round((centre + range.ms / 2) / 60e3) * 60e3;
  // A 24 h end landing on midnight reads as a calendar day (`windowStart`),
  // which on a clock-change day is 23 or 25 hours and moves the centre. Of
  // the minutes either side that make a plain window, take the one whose
  // midpoint is nearest the centre.
  const plain = (e) => windowStart(rangeKey, e) === e - range.ms;
  const end = plain(rounded)
    ? rounded
    : [rounded - 60e3, rounded + 60e3]
        .filter(plain)
        .reduce((best, e) =>
          Math.abs(e - range.ms / 2 - centre) < Math.abs(best - range.ms / 2 - centre) ? e : best
        );
  return end >= now ? null : end;
}

/** The history request for one area over one window ending at `end`. */
export function historyRequest(detail, rangeKey, end = Date.now()) {
  const ids = [
    detail.probability_entity_id,
    ...(detail.sensors || []).map((s) => s.entity_id),
  ].filter(Boolean);
  return {
    type: "history/history_during_period",
    start_time: new Date(windowStart(rangeKey, end)).toISOString(),
    end_time: new Date(end).toISOString(),
    entity_ids: [...new Set(ids)],
    minimal_response: true,
    no_attributes: true,
    significant_changes_only: false,
  };
}

/** Recorder rows as [{t, s}], oldest first, the first clamped to `start`. */
function points(rows, start) {
  const out = [];
  for (const row of rows || []) {
    const t = Math.max(start, Number(row.lu ?? row.lc) * 1000);
    if (!Number.isFinite(t)) continue;
    // Same instant as the previous row (the clamped start state): keep the later.
    if (out.length && out[out.length - 1].t === t) out.pop();
    out.push({ t, s: String(row.s ?? "") });
  }
  return out;
}

/** The state in force at `t`, or null before the first row. */
export function stateAt(pts, t) {
  let lo = 0;
  let hi = pts.length - 1;
  let found = null;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].t <= t) {
      found = pts[mid];
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found ? found.s : null;
}

/**
 * A button's presses as pulse-length bands. ``button`` and ``event``
 * states are the press timestamp itself (the action lives in the
 * ``event_type`` attribute), so every row is a press, shaded for the
 * area's button pulse duration and clipped to the window. The state's
 * own timestamp is used rather than the row time, so a state carried
 * in from before the window can't paint a band at its edge.
 */
// An ISO datetime, not Date.parse's loose reading: "1" would parse as
// January 2001.
const ISO_DATETIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/;

/** A state that is a timestamp, as epoch ms; NaN otherwise. */
function stateTimeMs(state) {
  return ISO_DATETIME.test(state) ? Date.parse(state) : NaN;
}

function pressSegments(pts, start, end, pulseMs) {
  const out = [];
  for (const p of pts) {
    if (UNAVAILABLE.has(p.s)) continue;
    const at = stateTimeMs(p.s);
    if (!Number.isFinite(at)) continue;
    const from = Math.max(at, start);
    const to = Math.min(at + pulseMs, end);
    if (to > from) out.push({ from, to });
  }
  return out;
}

/** Runs of one classification: [{from, to, kind}], adjacent runs merged. */
function runs(pts, end, classify) {
  const out = [];
  pts.forEach((p, i) => {
    const to = i + 1 < pts.length ? pts[i + 1].t : end;
    if (to <= p.t) return;
    const kind = classify(p.s);
    const last = out[out.length - 1];
    if (last && last.kind === kind && last.to === p.t) last.to = to;
    else out.push({ from: p.t, to, kind });
  });
  return out;
}

/**
 * One entity's history as runs of `classify(state)` covering `start`..`end`,
 * with `none` where nothing is known: before its first row and after `until`.
 */
export function stateRuns(rows, start, end, until, classify) {
  const pts = points(rows, start).filter((p) => p.t < until);
  const out = runs(pts, until, classify);
  const gap = (from, to) => {
    if (to <= from) return;
    const at = out.findIndex((r) => r.from >= to);
    out.splice(at < 0 ? out.length : at, 0, { from, to, kind: "none" });
  };
  const known = out.length ? out[0].from : until;
  gap(start, known);
  gap(Math.max(start, until), end);
  return out;
}

function isActive(sensor, state) {
  if (sensor.active_range) {
    const v = Number(state);
    const [min, max] = sensor.active_range.map(Number);
    return Number.isFinite(v) && v >= min && v <= max;
  }
  const active = sensor.active_states || ["on"];
  return active.includes(semanticState(state, active));
}

/**
 * A binary sensor's on/off as open/closed when its active states are
 * open/closed (doors, windows), as utils.map_binary_state_to_semantic reads
 * it. Other states (a cover's open, closing) pass through unchanged.
 */
function semanticState(state, active) {
  if (!active.includes("open") && !active.includes("closed")) return state;
  if (state === "on") return "open";
  if (state === "off") return "closed";
  return state;
}

/**
 * Everything the graph draws, from the history response and the area detail.
 * Times are epoch milliseconds. Each sensor is a series with a fixed index
 * (its colour), so hiding one never repaints the rest.
 *
 * `detail.sensors` may also be series made by the caller (the home timeline
 * passes one band per room and one line per room's probability) with
 * optional fields: `colour` (a palette slot, so a room's band and line
 * match), `percent` (a 0–100% line on the graph's own axis, not scaled),
 * `active_label` / `idle_label` (tooltip words). `detail.keep_order` keeps
 * them in the order given.
 */
export function buildModel(history, detail, rangeKey, now = Date.now()) {
  const range = rangeOf(rangeKey);
  const end = now;
  const start = windowStart(rangeKey, end);
  const probability = points(history?.[detail.probability_entity_id], start);

  const order = (s) => {
    if (s.active_range) return TYPE_ORDER.length + 1;
    const i = TYPE_ORDER.indexOf(s.input_type);
    return i < 0 ? TYPE_ORDER.length : i;
  };
  const sensors = [...(detail.sensors || [])];
  if (!detail.keep_order) {
    sensors.sort((a, b) => order(a) - order(b) || String(a.name).localeCompare(String(b.name)));
  }
  // How many of each family came before: the next one's shade.
  const shadesUsed = {};
  const series = sensors
    .map((sensor, index) => {
      const pts = points(history?.[sensor.entity_id], start);
      // A learned numeric sensor is read by its learned figures, not its
      // active range, so it is a line; an unlearned one is still a line,
      // since its value says more than the range test.
      const numeric = Boolean(sensor.active_range);
      const pulseMs =
        sensor.input_type === "button"
          ? (Number(sensor.button_pulse_duration) || 5) * 1000
          : 0;
      const segments = numeric
        ? []
        : pulseMs
          ? pressSegments(pts, start, end, pulseMs)
          : runs(pts, end, (s) => (UNAVAILABLE.has(s) ? "off" : isActive(sensor, s) ? "on" : "off"))
              .filter((r) => r.kind === "on");
      const values = numeric ? pts.map((p) => Number(p.s)).filter(Number.isFinite) : [];
      // A caller's explicit slot (a room) takes the categorical palette;
      // a sensor takes its family's hue, shaded by how many came before.
      let colour;
      let repeat = false;
      if (sensor.colour !== undefined) {
        colour = `var(--series-${sensor.colour % PALETTE.length})`;
        repeat = sensor.colour >= PALETTE.length;
      } else {
        const family = FAMILY_OF[sensor.input_type] ?? "other";
        const shade = shadesUsed[family] ?? 0;
        shadesUsed[family] = shade + 1;
        colour = familyColour(family, shade);
      }
      return {
        sensor,
        index,
        colour,
        repeat,
        pts,
        numeric,
        segments,
        min: values.length ? Math.min(...values) : 0,
        max: values.length ? Math.max(...values) : 1,
      };
    });
  return { start, end, range, probability, series };
}

const xPct = (t, model) => ((t - model.start) / (model.end - model.start)) * 100;

/** A step path through the points in a 1000×100 viewBox, null y breaking it. */
function stepPath(pts, model, yOf) {
  const x = (t) => (xPct(t, model) * 10).toFixed(1);
  let d = "";
  let open = false;
  pts.forEach((p, i) => {
    const y = yOf(p.s);
    const nextT = i + 1 < pts.length ? pts[i + 1].t : model.end;
    if (y === null) {
      open = false;
      return;
    }
    const yy = y.toFixed(1);
    d += open ? ` V${yy}` : ` M${x(p.t)} ${yy}`;
    d += ` H${x(nextT)}`;
    open = true;
  });
  return d.trim();
}

const probabilityY = (s) => {
  const v = Number(s);
  return UNAVAILABLE.has(s) || !Number.isFinite(v) ? null : 100 - Math.min(100, Math.max(0, v));
};

function numericY(series) {
  // A percentage reads on the graph's own 0–100% axis.
  if (series.sensor.percent) return probabilityY;
  const { lo, hi } = numericBounds(series.min, series.max);
  return (s) => {
    const v = Number(s);
    return UNAVAILABLE.has(s) || !Number.isFinite(v) ? null : 100 - ((v - lo) / (hi - lo)) * 100;
  };
}

/** Share of a numeric series' own values added beyond its lowest and highest. */
export const NUMERIC_PADDING = 0.3;

/**
 * The scale a numeric line is drawn on: its lowest and highest values over
 * the window, each pushed out by NUMERIC_PADDING of its own size (20 °C at
 * the top makes the top 26; 20 at the bottom makes it 14). Scaling to the
 * bare range made a 0.2 °C wobble fill the graph; with the padding, small
 * drift stays small and a real jump still stands out. A value at zero has
 * no size to pad by, so the range's own span (or 1) is used instead.
 */
export function numericBounds(min, max) {
  const span = max - min;
  const pad = (v) => NUMERIC_PADDING * (Math.abs(v) || span || 1);
  return { lo: min - pad(min), hi: max + pad(max) };
}

/**
 * One on/off series' bands, in its own horizontal strip: strip `slot` of
 * `slots`, top to bottom in the key's order, so no two series overlap.
 */
function bandsHtml(series, model, slot, slots) {
  const top = (slot / slots) * 100;
  const height = 100 / slots;
  return series.segments
    .map((r) => {
      const width = ((r.to - r.from) / (model.end - model.start)) * 100;
      return `<div class="band${series.repeat ? " repeat" : ""}" data-series="${series.index}"
        style="--c: ${series.colour}; inset-block-start: ${top.toFixed(3)}%; height: ${height.toFixed(3)}%; inset-inline-start: ${xPct(r.from, model).toFixed(3)}%; width: max(1px, ${width.toFixed(3)}%)"></div>`;
    })
    .join("");
}

/**
 * Faint rules between the strips, and each strip's name at its start (`named`
 * false where the names have a column of their own).
 */
function stripsHtml(bandSeries, areaName, named = true) {
  const slots = bandSeries.length;
  const names = stripNames(bandSeries.map((s) => s.sensor.name), areaName);
  return bandSeries
    .map((s, slot) => {
      const top = (slot / slots) * 100;
      const name = named ? `<span class="strip-name" dir="auto">${stripLabel(names[slot], names)}</span>` : "";
      return `<div class="strip" data-series="${s.index}" style="inset-block-start: ${top.toFixed(3)}%; height: ${(100 / slots).toFixed(3)}%">
        ${name}</div>`;
    })
    .join("");
}

/**
 * A name too long for its place is cut at its end, but where others start the
 * same ("Master Bedroom", "Master Bathroom") it's in two parts and the start
 * they share is cut first: what follows tells them apart.
 */
function nameHtml(name, names) {
  const words = (text) => text.trim().split(/\s+/);
  const own = words(name);
  const shared = (other) => {
    const at = own.findIndex((word, i) => word.toLowerCase() !== words(other)[i]?.toLowerCase());
    return at < 0 ? 0 : at;
  };
  const cut = Math.max(0, ...names.map(shared));
  const [head, tail] = [own.slice(0, cut).join(" "), own.slice(cut).join(" ")];
  return `<span class="room-text" dir="auto">${head ? `<span class="name-head">${escape(head)}</span>&nbsp;` : ""}<span class="name-tail">${escape(tail)}</span></span>`;
}

/** Where the tooltip starts, in the plot's pixels: beside the cursor, and never off the chart. */
export function tooltipStart(x, plot, before, tip) {
  const at = (x / 100) * plot;
  const [after, ahead] = [at + 12, at - 12 - tip];
  // The usual side, unless only the other has room.
  const beside = x < 55 ? (after > plot - tip && ahead >= -before ? ahead : after) : ahead < -before && after <= plot - tip ? after : ahead;
  return Math.max(-before, Math.min(plot - tip, beside));
}

/**
 * The names of the strips as a column outside the plot, one slot a strip, each
 * a button that shows or hides its own series.
 */
function stripNamesHtml(bandSeries, areaName, hidden) {
  const names = bandSeries.map((s) => shortName(s.sensor.name, areaName));
  const slots = bandSeries
    .map((s, slot) => {
      const on = !hidden.has(s.sensor.entity_id);
      const mark = on ? swatch(s) : `<ha-icon icon="mdi:eye-off-outline"></ha-icon>`;
      return `<div class="strip-slot"><button type="button" class="strip-toggle" data-series-toggle="${escape(s.sensor.entity_id)}"
        data-series-index="${s.index}" aria-pressed="${on}" title="${on ? "Hide" : "Show"} ${escape(s.sensor.name)}">
        <span class="room-name">${mark}${nameHtml(names[slot], names)}</span></button></div>`;
    })
    .join("");
  return `<div class="strip-names" role="group" aria-label="Rooms shown">${slots}</div>`;
}

const localOffset = (t) => new Date(t).getTimezoneOffset() * 60e3;

/** Tick times on local round times between ``start`` and ``end``.
 *
 *  Each tick is placed with its own zone offset, so a 24 h window over a
 *  clock change keeps its 3-hourly labels on 00:00, 03:00, 06:00 rather
 *  than an hour off after the change (#886). A candidate placed with an
 *  offset counts only if that is the offset in force at it. */
export function axisTicks(start, end, tick, offsetAt = localOffset) {
  const ticks = [];
  let from = start;
  while (from < end) {
    let next = Infinity;
    for (const offset of new Set([offsetAt(from), offsetAt(from + tick)])) {
      // A candidate past the change has the other offset; walk it along its
      // own grid until it lands where its offset is in force (autumn's 3 h
      // ticks would otherwise stop at midnight).
      let t = Math.ceil((from - offset) / tick) * tick + offset;
      while (t < from + 2 * tick && offsetAt(t) !== offset) t += tick;
      if (t >= from && offsetAt(t) === offset) next = Math.min(next, t);
    }
    if (!Number.isFinite(next) || next >= end) break;
    ticks.push(next);
    from = next + 1;
  }
  return ticks;
}

function timeAxis(model, narrow) {
  // Half as many labels on a phone, so they don't run into each other.
  const tick = model.range.tick * (narrow ? 2 : 1);
  const format = new Intl.DateTimeFormat(navigator.language || "en", {
    hour: "2-digit",
    minute: "2-digit",
  });
  const labels = [];
  for (const t of axisTicks(model.start, model.end, tick)) {
    const p = xPct(t, model);
    if (p < 3 || p > 97) continue; // keep clear of the edges
    labels.push(`<span style="inset-inline-start: ${p.toFixed(3)}%">${escape(format.format(t))}</span>`);
  }
  return labels.join("");
}

/** Whether `t` is within a button press's band. */
const pressedAt = (series, t) =>
  series.sensor.input_type === "button" && (series.segments ?? []).some((r) => t >= r.from && t < r.to);

/** A series' state at `t` as text: with its unit, or "active" / its state. */
export function readout(series, state, hass, t) {
  if (state === null) return "–";
  if (UNAVAILABLE.has(state)) return "unavailable";
  if (series.numeric) {
    const v = Number(state);
    if (!Number.isFinite(v)) return state;
    if (series.sensor.percent) return `${Math.round(v)}%`;
    const unit = hass?.states?.[series.sensor.entity_id]?.attributes?.unit_of_measurement;
    const text = Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1);
    return unit ? `${text} ${unit}` : text;
  }
  if (series.sensor.input_type === "button") {
    // button and event states are the press timestamp: "pressed" only while
    // the press counts.
    if (!Number.isFinite(stateTimeMs(state))) return state.replace(/_/g, " ");
    return pressedAt(series, t) ? "pressed" : "–";
  }
  if (isActive(series.sensor, state)) return series.sensor.active_label ?? "active";
  return series.sensor.idle_label ?? state.replace(/_/g, " ");
}

/** The probability at `t` as text. */
export function probabilityAt(model, t) {
  const s = stateAt(model.probability, t);
  if (s === null) return "–";
  const v = Number(s);
  return Number.isFinite(v) ? `${Math.round(v)}%` : "unavailable";
}

/** "Living Room Motion 1" reads as "Motion 1" under the Living Room tab. */
export function shortName(name, areaName) {
  const text = String(name ?? "");
  const prefix = `${areaName} `.toLowerCase();
  return areaName && text.toLowerCase().startsWith(prefix) && text.length > prefix.length
    ? text.slice(prefix.length)
    : text;
}

/**
 * A strip's name, which sits over the graph: the room's name goes wherever it
 * is in the sensor's ("Multisensor 1 Living Room Motion 1").
 */
export function stripName(name, areaName) {
  const text = String(name ?? "");
  if (!areaName) return text;
  const room = areaName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return text.replace(new RegExp(`(^|\\s+)${room}(?=\\s|$)`, "gi"), "").trim() || text;
}

/** A room's strip names, the room's name kept where two would read the same. */
function stripNames(names, areaName) {
  let shown = names.map((name) => stripName(name, areaName));
  // A name given back can match another's short one: look again until none do.
  for (let changed = true; changed; ) {
    const lower = shown.map((text) => text.toLowerCase());
    const next = shown.map((text, i) =>
      lower.indexOf(lower[i]) === lower.lastIndexOf(lower[i]) ? text : String(names[i] ?? "")
    );
    changed = next.some((text, i) => text !== shown[i]);
    shown = next;
  }
  return shown;
}

/**
 * A name in parts, so that cutting it keeps what tells it from the `others`.
 * The start is cut first; the ending begins no later than the word that
 * differs ("… zone 1 motion sensor") and is cut after it; a closing number
 * or letter is never cut.
 */
function stripLabel(name, others) {
  const words = name.split(/\s+/);
  let kept = 2;
  for (const other of others) {
    const theirs = other.toLowerCase().split(/\s+/);
    let same = 0;
    while (same < words.length && words.at(-1 - same).toLowerCase() === theirs.at(-1 - same)) same++;
    if (same < words.length) kept = Math.max(kept, same + 1);
  }
  let head = words.slice(0, -kept).join(" ");
  // Too short to be worth cutting.
  if (head.length < 5) head = "";
  let tail = head ? ` ${words.slice(-kept).join(" ")}` : name;
  const [, rest, end] = /^(.*\S)(\s+\S{1,3})$/.exec(tail) ?? [];
  if (end) tail = rest;
  if (!head && !end) return escape(name);
  const part = (cls, text) => (text ? `<span class="strip-${cls}">${escape(text)}</span>` : "");
  return part("head", head) + part("tail", tail) + part("end", end);
}

const swatch = (series) =>
  `<span class="key ${series.numeric ? "line" : "fill"}${series.repeat ? " repeat" : ""}" style="--c: ${series.colour}"></span>`;

/** The tooltip's contents at time `t`: the probability, then each shown series. */
export function tooltipHtml(model, t, { hidden, hass, areaName, probabilityLabel = "Probability" }) {
  // Past windows name the day too; the live one is plainly today.
  const time = new Date(t).toLocaleString(navigator.language || "en", {
    weekday: model.live ? undefined : "short",
    day: model.live ? undefined : "numeric",
    month: model.live ? undefined : "short",
    hour: "2-digit",
    minute: "2-digit",
    second: model.range.ms <= 3600e3 ? "2-digit" : undefined,
  });
  const rows = model.series
    .filter((s) => !hidden.has(s.sensor.entity_id))
    .map((s) => {
      const state = stateAt(s.pts, t);
      const active = !s.numeric && state !== null && (pressedAt(s, t) || isActive(s.sensor, state));
      return `<div class="tip-row${active || s.numeric ? "" : " idle"}">${swatch(s)}<span class="tip-name">${escape(shortName(s.sensor.name, areaName))}</span><span class="tip-value">${escape(readout(s, state, hass, t))}</span></div>`;
    })
    .join("");
  return `
    <div class="tip-time">${escape(time)}</div>
    <div class="tip-row strong"><span class="key line probability"></span><span class="tip-name">${escape(probabilityLabel)}</span><span class="tip-value">${escape(probabilityAt(model, t))}</span></div>
    ${rows}`;
}

/** The range picker, and the graph with its legend (empty without a model). */
export function timelineHtml(
  model,
  {
    threshold, // null: no threshold line (the home has none of its own)
    clear = null, // the room tracker's clear level: a second line, the band between shaded
    rangeKey,
    hidden,
    areaName = "",
    narrow = false,
    end = null,
    now = Date.now(),
    probabilityLabel = "Probability",
    // Strip names, in a column of their own, show and hide their series (the
    // home's rooms): a hidden one keeps its strip, and the key doesn't name
    // them a second time.
    stripToggles = false,
    tags = "", // the tag band (tags.js), under the time axis
    // Further rows on the same time axis (neighbours.js). With them, the key
    // and captions sit between the graph and these rows, so the key stays by
    // the graph however many there are.
    under = "",
  }
) {
  const picker = `
    <div class="range-picker" role="group" aria-label="Time range">
      ${RANGES.map(
        (r) => `<button type="button" data-range="${r.key}" aria-pressed="${r.key === rangeKey}">${r.label}</button>`
      ).join("")}
    </div>`;
  const nav = navHtml(rangeKey, end, now);
  if (!model) return { picker, nav, body: "" };
  const shown = model.series.filter((s) => !hidden.has(s.sensor.entity_id));
  const bandSeries = (stripToggles ? model.series : shown).filter((s) => !s.numeric);
  const bands = bandSeries
    .map((s, slot) => (hidden.has(s.sensor.entity_id) ? "" : bandsHtml(s, model, slot, bandSeries.length)))
    .join("");
  const strips = stripsHtml(bandSeries, areaName, !stripToggles);
  const lines = shown
    .filter((s) => s.numeric)
    .map(
      (s) => `<path class="series-line" data-series="${s.index}"
        style="--c: ${s.colour}" d="${stepPath(s.pts, model, numericY(s))}"></path>`
    )
    .join("");
  const probability = stepPath(model.probability, model, probabilityY);
  const hasThreshold = threshold !== null && threshold !== undefined;
  const th = (100 - Math.min(1, Math.max(0, Number(threshold) || 0)) * 100).toFixed(2);
  // Between the clear and switch-on levels the room keeps its last state.
  // Only when clear sits below switch-on: equal or reversed levels hold nothing.
  const hasClear = hasThreshold && clear !== null && clear !== undefined && Number(clear) < Number(threshold);
  const cl = (100 - Math.min(1, Math.max(0, Number(clear) || 0)) * 100).toFixed(2);
  const holdBand = hasClear
    ? `<div class="hold-band" style="inset-block-start: ${th}%; block-size: ${(cl - th).toFixed(2)}%"></div>
       <div class="threshold-line clear-line" style="inset-block-start: ${cl}%"></div>`
    : "";
  // The home's per-room probability lines share one key entry (#824): one
  // per room filled a phone screen.
  const grouped = model.series.filter((s) => s.sensor.input_type === "probability");
  // A room's probability goes with its room: with none shown there is nothing
  // for the key to do.
  const roomHidden = (s) => Boolean(s.sensor.room) && hidden.has(s.sensor.room);
  const group = grouped.length > 1
    ? `<button type="button" class="series-toggle" data-series-group="probability"${grouped.every(roomHidden) ? " disabled" : ""}
        aria-pressed="${grouped.some((s) => !hidden.has(s.sensor.entity_id))}"
        title="Each room's probability, as a line in the room's colour on the same 0–100% scale">
        <span class="key line" style="--c: var(--secondary-text-color, #5e5e5e)"></span><span>Each room's probability</span></button>`
    : "";
  const legend = model.series
    .filter((s) => !group || s.sensor.input_type !== "probability")
    .filter((s) => !stripToggles || s.numeric)
    .map((s) => {
      const on = !hidden.has(s.sensor.entity_id);
      const scaled = s.numeric && !s.sensor.percent ? " · on its own scale (its range ± 30%)" : "";
      return `<button type="button" class="series-toggle" data-series-toggle="${escape(s.sensor.entity_id)}"
        data-series-index="${s.index}" aria-pressed="${on}"${roomHidden(s) ? " disabled" : ""} title="${escape(s.sensor.name)}${scaled}">
        ${swatch(s)}<span>${escape(shortName(s.sensor.name, areaName))}</span></button>`;
    })
    .join("");
  const keyHtml = `
    <div class="series-legend">
      <span class="fixed"><span class="key line probability"></span>${escape(probabilityLabel)}</span>
      ${
        hasClear
          ? `<span class="fixed"><span class="key threshold"></span>Switch on</span>
             <span class="fixed" title="Once occupied, the room stays occupied until the probability falls below the clear level"><span class="key hold"></span>Holds occupied</span>
             <span class="fixed"><span class="key threshold clear"></span>Clear</span>`
          : hasThreshold
            ? `<span class="fixed"><span class="key threshold"></span>Threshold</span>`
            : ""
      }
      ${legend}
      ${group}
    </div>
    ${(() => {
      const firsts = [model.probability, ...model.series.map((s) => s.pts)]
        .filter((pts) => pts.length)
        .map((pts) => pts[0].t);
      if (!firsts.length) {
        return `<p class="caption">No history for this period (Home Assistant keeps 10 days by default).</p>`;
      }
      // A new install (#824): history covering only the last sliver of the
      // window reads as an empty graph, so say why and when it begins.
      const first = Math.min(...firsts);
      const span = model.end - model.start;
      if (first - model.start > span * 0.75) {
        const when = new Intl.DateTimeFormat(navigator.language || "en", { hour: "2-digit", minute: "2-digit" }).format(first);
        return `<p class="caption history-note">History starts at ${escape(when)}, when AOD began recording.</p>`;
      }
      return "";
    })()}`;
  const marks = `
        <div class="gridline" style="inset-block-start: 50%"></div>
        ${holdBand}
        ${hasThreshold ? `<div class="threshold-line" style="inset-block-start: ${th}%"></div>` : ""}
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
          ${lines}
          <path class="probability-halo" d="${probability}"></path>
          <path class="probability-line" d="${probability}"></path>
        </svg>`;
  // The empty cells under the names and the 0-100% labels.
  const gutter = stripToggles ? "<div></div><div></div>" : "<div></div>";
  const body = `
    <div class="timeline${stripToggles ? " strip-toggles" : ""}"${stripToggles ? ` style="--strips: ${bandSeries.length}"` : ""}>
      ${stripToggles ? stripNamesHtml(bandSeries, areaName, hidden) : ""}
      <div class="y-axis" aria-hidden="true"><span>100%</span><span>50%</span><span>0%</span></div>
      <div class="plot" role="img" aria-label="Occupancy probability and sensors over the last ${escape(model.range.label)}">
        ${strips}${bands}${marks}
        <div class="cursor"></div>
        <div class="tag-selection"></div>
        <div class="tooltip" role="status"></div>
      </div>
      ${gutter}
      <div class="time-axis">${timeAxis(model, narrow)}</div>
      ${tags ? `<div></div>${tags}` : ""}
      ${under ? `<div class="timeline-key">${keyHtml}</div>${under}` : ""}
    </div>
    ${under ? "" : keyHtml}`;
  return { picker, nav, body };
}

/** What the window covers, in words: "Last 24 h", "Sun 29 Nov", "29 Nov 06:00 – 12:00". */
export function windowLabel(rangeKey, end, now = Date.now()) {
  const range = rangeOf(rangeKey);
  if (end === null) return `Last ${range.label}`;
  const lang = navigator.language || "en";
  const start = windowStart(rangeKey, end);
  const day = (t) =>
    new Intl.DateTimeFormat(lang, {
      weekday: "short",
      day: "numeric",
      month: "short",
      year: new Date(t).getFullYear() === new Date(now).getFullYear() ? undefined : "numeric",
    }).format(t);
  if (start === startOfDay(start) && end === addDays(start, 1)) return day(start);
  const time = (t) => new Intl.DateTimeFormat(lang, { hour: "2-digit", minute: "2-digit" }).format(t);
  return startOfDay(start) === startOfDay(end - 1)
    ? `${day(start)}, ${time(start)} – ${time(end)}`
    : `${day(start)} ${time(start)} – ${day(end)} ${time(end)}`;
}

/** Previous / date / next / now: paging the window back and forth through history. */
function navHtml(rangeKey, end, now) {
  const shown = end ?? now;
  return `
    <div class="window-nav" role="group" aria-label="Period shown">
      <button type="button" class="nav-button" data-nav="prev" aria-label="Earlier" title="Earlier">
        <ha-icon icon="mdi:chevron-left"></ha-icon>
      </button>
      <!-- Opens the browser's date picker on the panel's date field, which
           lives outside the content so a refresh can't close it -->
      <button type="button" class="window-label" data-pick-date
        data-value="${dateValue(end === null ? shown : shown - 1)}" data-max="${dateValue(now)}"
        title="Choose a day">
        <ha-icon icon="mdi:calendar"></ha-icon><span>${escape(windowLabel(rangeKey, end, now))}</span>
      </button>
      <button type="button" class="nav-button" data-nav="next" aria-label="Later" title="Later"${end === null ? " disabled" : ""}>
        <ha-icon icon="mdi:chevron-right"></ha-icon>
      </button>
      <button type="button" class="now-button" data-nav="now"${end === null ? " disabled" : ""}>Now</button>
    </div>`;
}

const seriesVars = [
  ...PALETTE.map(([light, dark], i) => `--series-${i}: light-dark(${light}, ${dark});`),
  ...Object.entries(FAMILIES).map(
    ([family, [light, dark]]) => `--family-${family}: light-dark(${light}, ${dark});`
  ),
].join("\n  ");

export const timelineCss = `
.timeline-card {
  ${seriesVars}
}
.timeline-card .card-header { flex-wrap: wrap; }
.range-picker {
  display: inline-flex;
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-pill, 9999px);
  overflow: hidden;
  font-size: var(--ha-font-size-s, 12px);
}
.range-picker button {
  font: inherit;
  color: var(--secondary-text-color, #5e5e5e);
  background: none;
  border: none;
  padding: var(--ha-space-1, 4px) var(--ha-space-3, 12px);
  cursor: pointer;
}
.range-picker button + button { border-inline-start: 1px solid var(--divider-color, #0000001f); }
.range-picker button[aria-pressed="true"] {
  color: var(--primary-color, #009ac7);
  background: color-mix(in srgb, var(--primary-color, #009ac7) 12%, transparent);
  font-weight: var(--ha-font-weight-medium, 500);
}
.range-picker button:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: -2px; }
.timeline-controls {
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: var(--ha-space-2, 8px);
  margin-block-end: var(--ha-space-3, 12px);
}

/* Paging through history: ‹ [date] › Now */
.window-nav { display: inline-flex; align-items: center; gap: var(--ha-space-1, 4px); }
.window-nav button {
  font: inherit; color: var(--primary-text-color, #141414);
  background: none; border: none; cursor: pointer;
  border-radius: var(--ha-border-radius-pill, 9999px);
}
@media (hover: hover) { .window-nav button:hover:not(:disabled) { background: color-mix(in srgb, var(--primary-text-color, #141414) 8%, transparent); } }
.window-nav button:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 1px; }
.window-nav button:disabled { color: var(--disabled-text-color, #bdbdbd); cursor: default; }
.nav-button { display: inline-grid; place-items: center; width: 36px; height: 36px; padding: 0; }
.window-label {
  display: inline-flex; align-items: center; gap: var(--ha-space-2, 8px);
  padding: var(--ha-space-1, 4px) var(--ha-space-3, 12px);
  font-weight: var(--ha-font-weight-medium, 500);
  font-variant-numeric: tabular-nums; white-space: nowrap;
}
.window-label ha-icon { --mdc-icon-size: 18px; color: var(--secondary-text-color, #5e5e5e); }
/* The panel's one date field: rendered (showPicker needs that) but
   invisible, moved under the label each time it opens */
.date-proxy {
  position: fixed; width: 1px; height: 1px; opacity: 0;
  pointer-events: none; border: 0; padding: 0; margin: 0;
}
/* Shown and typed into only where the browser has no showPicker */
.date-proxy.typed {
  width: auto; height: auto; opacity: 1; pointer-events: auto; z-index: 3;
  padding: var(--ha-space-1, 4px); font: inherit;
  color: var(--primary-text-color, #141414);
  background: var(--card-background-color, #fff);
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-sm, 4px);
}
.now-button {
  font-size: var(--ha-font-size-s, 12px) !important;
  padding: var(--ha-space-1, 4px) var(--ha-space-3, 12px);
  border: 1px solid var(--divider-color, #0000001f) !important;
}

.timeline {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  column-gap: var(--ha-space-2, 8px);
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  font-variant-numeric: tabular-nums;
  user-select: none;
}
.timeline .y-axis {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  text-align: end;
  margin-block: -0.6em;
}
.timeline .plot {
  position: relative;
  height: 260px;
  border-block-end: 1px solid var(--divider-color, #0000001f);
  cursor: crosshair;
  /* a sideways drag on a phone reads the graph, an upward one scrolls */
  touch-action: pan-y;
}
:host([narrow]) .timeline .plot { height: 200px; }
.timeline .plot svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none; }
/* SVG x runs left to right whatever the text direction; the bands, cursor
   and labels are placed with logical properties, so mirror the lines in a
   right-to-left layout to keep time running the same way for all of them.
   The panel sets [rtl] from the computed direction (HA sets it through CSS,
   not only the dir attribute, so :dir() can disagree with the layout). */
.timeline[rtl] .plot svg { transform: scaleX(-1); }
.gridline, .threshold-line { position: absolute; inset-inline: 0; pointer-events: none; }
.gridline { border-block-start: 1px solid var(--divider-color, #0000001f); }
.threshold-line { border-block-start: 1px dashed var(--primary-text-color, #141414); opacity: .55; }
/* The room tracker's clear level: dotted, and the band up to the switch-on
   level (where the room keeps its last state) faintly shaded. */
.threshold-line.clear-line { border-block-start-style: dotted; }
.hold-band {
  position: absolute; inset-inline: 0; pointer-events: none;
  background: var(--primary-color, #009ac7); opacity: .07;
}

/* Each on/off series has its own strip (top and height set inline), so
   bands never overlap and can be stronger than a full-height wash */
.band {
  position: absolute; pointer-events: none;
  background: color-mix(in srgb, var(--c) 42%, transparent);
}
.strip {
  position: absolute; inset-inline: 0; pointer-events: none;
  border-block-start: 1px solid color-mix(in srgb, var(--divider-color, #0000001f) 60%, transparent);
  display: flex; align-items: center;
  overflow: hidden;
}
.strip:first-child { border-block-start: none; }
/* Names above the bands, ringed in the card colour so they read over them */
.strip { z-index: 1; }
.strip-name {
  padding-inline-start: var(--ha-space-1, 4px);
  /* Readable at 1080p (#824): 10px was too small to read */
  font-size: var(--ha-font-size-s, 12px); line-height: 1;
  font-weight: var(--ha-font-weight-medium, 500);
  color: var(--primary-text-color, #141414);
  white-space: nowrap;
  text-shadow:
    0 0 2px var(--card-background-color, #fff),
    0 0 2px var(--card-background-color, #fff),
    0 0 3px var(--card-background-color, #fff);
}
/* Too thin for a name: rely on the key and the tooltip */
:host([narrow]) .strip-name { display: none; }
.band.repeat {
  background: repeating-linear-gradient(45deg,
    color-mix(in srgb, var(--c) 40%, transparent) 0 2px, transparent 2px 6px);
}
/* Numeric lines: solid and thin, so the probability (2.5px) leads.
   Shades of one family are told apart by their names in the key and tooltip. */
.series-line { fill: none; stroke: var(--c); stroke-width: 1px; vector-effect: non-scaling-stroke; stroke-linejoin: round; }
/* The probability is the theme's accent colour, the boldest line */
.probability-line { fill: none; stroke: var(--primary-color, #009ac7); stroke-width: 2.5px; vector-effect: non-scaling-stroke; stroke-linejoin: round; }
/* A ring in the card colour keeps the probability legible over the bands */
.probability-halo { fill: none; stroke: var(--card-background-color, #fff); stroke-width: 5px; vector-effect: non-scaling-stroke; stroke-linejoin: round; opacity: .8; }

/* Picking one series out from the key */
.timeline.focusing [data-series]:not(.focus) { opacity: .12; }
.timeline.focusing .band.focus { background: color-mix(in srgb, var(--c) 70%, transparent); }
.timeline.focusing .series-line.focus { stroke-width: 2px; }

.cursor {
  position: absolute; inset-block: 0; width: 0; display: none; pointer-events: none;
  border-inline-start: 1px solid var(--primary-text-color, #141414); opacity: .6;
}
.tooltip {
  position: absolute; inset-block-start: var(--ha-space-2, 8px); display: none; pointer-events: none;
  z-index: 2; box-sizing: border-box; width: max-content; min-width: 160px; max-width: 260px;
  padding: var(--ha-space-2, 8px) var(--ha-space-3, 12px);
  background: var(--card-background-color, #fff);
  color: var(--primary-text-color, #141414);
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-md, 8px);
  box-shadow: 0 2px 8px rgb(0 0 0 / .15);
}
.timeline.hovering .cursor, .timeline.hovering .tooltip { display: block; }
.tip-time { font-weight: var(--ha-font-weight-medium, 500); margin-block-end: var(--ha-space-1, 4px); }
.tip-row { display: flex; align-items: center; gap: var(--ha-space-2, 8px); line-height: 1.6; }
.tip-row.idle { color: var(--secondary-text-color, #5e5e5e); }
.tip-row.strong { font-weight: var(--ha-font-weight-medium, 500); }
.tip-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tip-value { white-space: nowrap; }

.time-axis { position: relative; height: 20px; }
.time-axis span { position: absolute; inset-block-start: 4px; transform: translateX(-50%); white-space: nowrap; }
/* Centred on its tick: placed from the right in RTL, so shifted the other way */
.timeline[rtl] .time-axis span { transform: translateX(50%); }

/* Above any further rows, the key is a row of the chart's own grid */
.timeline-key { grid-column: 1 / -1; min-width: 0; }
.timeline-key > p { user-select: text; } /* as outside the grid */

/* Key: swatches beside text in the text colour, never coloured text */
.series-legend {
  display: flex; flex-wrap: wrap; align-items: center;
  gap: var(--ha-space-1, 4px) var(--ha-space-2, 8px);
  margin-block-start: var(--ha-space-3, 12px);
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}
.series-legend .fixed { display: inline-flex; align-items: center; gap: 6px; padding-inline-end: var(--ha-space-2, 8px); }
.series-toggle {
  display: inline-flex; align-items: center; gap: 6px;
  font: inherit; color: var(--primary-text-color, #141414);
  background: none; cursor: pointer;
  border: 1px solid var(--divider-color, #0000001f);
  border-radius: var(--ha-border-radius-pill, 9999px);
  padding: 2px var(--ha-space-2, 8px);
}
.series-toggle[aria-pressed="false"] { color: var(--secondary-text-color, #5e5e5e); border-style: dashed; }
.series-toggle[aria-pressed="false"] .key { opacity: .3; }
.series-toggle:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 1px; }
.key { display: inline-block; flex: none; width: 12px; }
.key.fill { height: 10px; border-radius: 2px; background: color-mix(in srgb, var(--c) 55%, transparent); box-shadow: inset 0 0 0 1px var(--c); }
.key.fill.repeat { background: repeating-linear-gradient(45deg, var(--c) 0 2px, transparent 2px 4px); }
.key.line { height: 0; border-block-start: 2px solid var(--c); }
.key.line.probability { border-block-start: 3px solid var(--primary-color, #009ac7); }
.key.threshold { height: 0; border-block-start: 1px dashed var(--primary-text-color, #141414); }
.key.threshold.clear { border-block-start-style: dotted; }
.key.hold { height: 8px; background: var(--primary-color, #009ac7); opacity: .25; }

/* A finger (#1023): each control reaches 44px both ways without growing, and
   the rows and gaps make room so no two reaches meet */
@media (pointer: coarse) {
  /* Overflow would clip the reach, so the end buttons round themselves */
  .range-picker { overflow: visible; }
  .range-picker button:first-child { border-start-start-radius: inherit; border-end-start-radius: inherit; }
  .range-picker button:last-child { border-start-end-radius: inherit; border-end-end-radius: inherit; }
  .range-picker button { min-width: 44px; }
  .range-picker button, .window-nav button, .series-toggle, .timeline-controls ha-button { position: relative; }
  .range-picker button::after, .window-nav button::after, .series-toggle::after, .timeline-controls ha-button::after {
    content: ""; position: absolute; inset: min(0px, calc((100% - 44px) / 2));
  }
  .timeline-card .header-end { min-height: 44px; }
  .timeline-card .card-header { padding-block: var(--ha-space-1, 4px) 0; }
  /* Where the header's controls and the next ones wrap above each other */
  :host([narrow]) .timeline-card .card-header { padding-block-end: var(--ha-space-1, 4px); }
  .series-legend { row-gap: var(--ha-space-5, 20px); margin-block: var(--ha-space-5, 20px) 0; }
  /* With no neighbouring rooms, "Was this right?" is what follows the key */
  .series-legend ~ .prompts { margin-block-start: var(--ha-space-3, 12px); }
}
`;

export const timelineStyle = sheet(timelineCss);
