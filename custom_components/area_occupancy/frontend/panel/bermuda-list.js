/**
 * Bermuda's device choices with what Home Assistant knows of each (#1127): the
 * bermuda_devices command joined on the choice's value. Rows are put in order
 * once, when drawn; after that only their words change, so nothing moves under
 * a finger. Names are broadcast by strangers' devices: escape all of them.
 */
import { nameField } from "./bermuda-names.js";
import { escape } from "./setup.js";

const DEVICES = "area_occupancy/bermuda_devices";
const STRONG = -65;
const FAIR = -80;
/** Older than this, a device isn't being heard now. */
const LATELY = 120;

export const HELP =
  "Phone or watch not listed? Turn on the BLE transmitter sensor in the Home Assistant Android app, or set it up with Home Assistant's Private BLE Device, which Bermuda picks up by itself.";

/** What was heard, by lower-case value; null if it can't be had. */
export async function fetchDevices(hass) {
  try {
    const reply = await hass.callWS({ type: DEVICES });
    return reply?.devices?.length ? new Map(reply.devices.map((d) => [d.value.toLowerCase(), d])) : null;
  } catch {
    return null;
  }
}

/** Bermuda's label for a choice, taken apart. Its stand-in names are dropped. */
export function parseLabel(label, value) {
  const parts = /^iBeacon:\s*(\S+)\s*(?:\[[^\]]*\])?\s*(.*)$/.exec(label) ?? /^\[([^\]]*)\]\s*(.*)$/.exec(label);
  let name = (parts ? parts[2] : label).trim();
  // Its "(Random MAC)" isn't used: it marks fixed addresses too.
  name = name.replace(/\s*\((Random MAC|saved)\)$/, "");
  const plain = (text) => text.toLowerCase().replace(/[^0-9a-z]/g, "");
  if (plain(name).endsWith(plain(value)) || /^bermuda_/i.test(name)) name = "";
  return { address: parts?.[1] || value, name };
}

const ago = (seconds) => {
  if (seconds < 10) return "just now";
  if (seconds < 60) return `${seconds} seconds ago`;
  const minutes = Math.round(seconds / 60);
  return minutes === 1 ? "1 minute ago" : `${minutes} minutes ago`;
};

const where = (signal, ctx) => (signal.area_id ? `in ${ctx.area(signal.area_id)}` : `by ${ctx.receiver(signal.device_id)}`);

/** How well it is heard and when. The room is left out under its own heading. */
export function signalParts(data, under, ctx) {
  const best = data?.signals[0];
  const age = data?.age ?? null;
  if (!best) {
    const rest = age === null ? "Not heard now" : age <= LATELY ? `Heard ${ago(age)}` : `Not heard since ${ago(age)}`;
    return { level: "", word: "", dbm: "", rest };
  }
  const word = best.rssi >= STRONG ? "Strong" : best.rssi >= FAIR ? "Fair" : "Weak";
  const place = best.device_id === under ? "" : where(best, ctx);
  return { level: word.toLowerCase(), word, dbm: `${best.rssi} dBm`, rest: [place, ago(age ?? 0)].filter(Boolean).join(" · ") };
}

// The word is there so that colour isn't the only sign.
const signalHtml = ({ word, dbm, rest }) =>
  `${word ? `${word} <span class="chip">${dbm}</span> ` : ""}${escape(rest)}`;

const guessed = (data) => (data?.likely?.strong ? data.likely.name || "a device in Home Assistant" : "");

const titleOf = (data, labelName) =>
  (guessed(data) && `Probably ${guessed(data)}`) ||
  data?.name ||
  labelName ||
  (data?.maker_certain && data.maker) ||
  data?.type ||
  "Unnamed device";

const REASONS = { address: "their network addresses are close", name: "the same name" };

const capital = (text) => `${text[0].toUpperCase()}${text.slice(1)}`;

const withArticle = (name) => `${/^[aeiou]/i.test(name) ? "an" : "a"} ${name}`;

/** The lines that stay as drawn: whose it is, what it is, and any warning. */
function notes(row, ctx) {
  const d = row.data;
  if (!d) return [];
  const lines = [];
  if (d.kind === "phone") {
    lines.push(d.people.length ? `Carried by ${d.people.map(ctx.name).join(" and ")}.` : "A phone running the app.");
  }
  if (!row.offered) lines.push("Bermuda doesn't offer it yet. Once a proxy hears it, press Check again.");
  if (d.kind === "phone") {
    if (!d.transmitting) lines.push("Its BLE transmitter is off.");
    if (d.power === "ultraLow" || d.power === "low") {
      lines.push("Its transmitting power is low. A higher setting helps proxies hear it, but uses more battery.");
    }
  }
  if (d.kind === "known" && d.area_id) lines.push(`${ctx.area(d.area_id)}.`);
  if (d.likely && !d.likely.strong) {
    lines.push(`Could be ${d.likely.name || "a device in Home Assistant"}: the only ${d.maker} device in ${ctx.area(d.likely.area_id)}.`);
  }
  // With a guess for a title, the device's own name moves down here.
  const same = (a, b) => a.replace(/\s+/g, "").toLowerCase() === b.replace(/\s+/g, "").toLowerCase();
  const own = guessed(d) && row.own && !same(row.own, guessed(d)) ? row.own : "";
  const what = [own, d.maker_certain ? d.maker : "", d.type].filter((t) => t && t !== row.title);
  if (d.maker && !d.maker_certain) what.push(`Maybe ${d.maker.endsWith(" chip") ? withArticle(d.maker) : d.maker}, going by its address`);
  if (d.kind === "beacon") what.push("Beacon");
  // Only our own words get a capital: a broadcast name stays as sent.
  if (guessed(d)) what.push(what.length ? REASONS[d.likely.reason] : capital(REASONS[d.likely.reason]));
  if (what.length) lines.push(`${what.join(" · ")}.`);
  if (row.changing) lines.push("Changes its address, so ticking it won't last.");
  if (d.beacon) lines.push("Sends a beacon that's listed too. Tick the beacon instead.");
  return lines;
}

/**
 * One row for every choice, and for every phone Bermuda doesn't offer yet.
 * `also` holds the lower-case values of others to list all the same.
 */
export function joinRows({ options, chosen }, ticks, found, ctx, also = new Set()) {
  const offered = new Set(options.map((o) => o.value.toLowerCase()));
  const unoffered = [...found.values()]
    .filter((d) => (d.kind === "phone" || also.has(d.value.toLowerCase())) && !offered.has(d.value.toLowerCase()))
    .map((d) => ({ value: d.value, label: "", offered: false }));
  return [...options.map((o) => ({ ...o, offered: true })), ...unoffered].map((o) => {
    const data = found.get(o.value.toLowerCase());
    const label = parseLabel(o.label || o.value, o.value);
    const best = data?.signals[0];
    const saved = chosen.includes(o.value);
    const ticked = ticks.includes(o.value);
    const changing = data?.changes === true;
    const quiet = data?.age == null || data.age > LATELY || Boolean(best && best.rssi < FAIR);
    const row = {
      ...o,
      data,
      saved: saved || ticked,
      ticked,
      /** Ticked just now: it can be named. */
      fresh: ticked && !saved,
      changing,
      address: label.address,
      own: data?.name || label.name,
      title: titleOf(data, label.name),
      hide: !(saved || ticked) && data?.kind !== "phone" && (quiet || changing || Boolean(data?.beacon)),
    };
    row.notes = notes(row, ctx);
    row.search = [row.title, o.label, o.value, data?.maker, data?.type, data?.likely?.name, ...row.notes, best && where(best, ctx)]
      .filter(Boolean)
      .join(" ");
    return row;
  });
}

const strongest = (row) => row.data?.signals[0]?.rssi ?? -999;
const byStrength = (a, b) => strongest(b) - strongest(a) || a.title.localeCompare(b.title);

export const SORTS = { "": "Grouped", signal: "Strongest signal", heard: "Last heard" };

// An old strength says nothing about where a device is now.
const nowStrength = (row) => (row.data?.age <= LATELY ? strongest(row) : -999);
const COMPARE = {
  signal: (a, b) => nowStrength(b) - nowStrength(a) || a.title.localeCompare(b.title),
  heard: (a, b) => (a.data?.age ?? 1e12) - (b.data?.age ?? 1e12) || byStrength(a, b),
};

export const sortHtml = (sort) =>
  `<select data-sort data-key="sort" aria-label="Sort devices">${Object.entries(SORTS)
    .map(([value, text]) => `<option value="${value}"${value === sort ? " selected" : ""}>${text}</option>`)
    .join("")}</select>`;

/** `[{title, under, rows}]` in the order to show them, and the changing ones. */
export function groupRows(rows, ctx, sort = "") {
  if (sort) return { groups: [{ title: SORTS[sort], rows: [...rows].sort(COMPARE[sort]) }], changing: [] };
  const chosen = [];
  const phones = [];
  const known = [];
  const likely = [];
  const quiet = [];
  const changing = [];
  const proxies = new Map();
  for (const row of rows) {
    const best = row.data?.signals[0];
    if (row.saved) chosen.push(row);
    else if (row.data?.kind === "phone") phones.push(row);
    else if (row.data?.kind === "known") known.push(row);
    else if (row.data?.likely?.strong) likely.push(row);
    else if (row.changing) changing.push(row);
    else if (!best) quiet.push(row);
    else {
      const title = `Heard best ${where(best, ctx)}`;
      if (!proxies.has(title)) proxies.set(title, { title, under: best.device_id, rows: [] });
      proxies.get(title).rows.push(row);
    }
  }
  const groups = [
    { title: "Chosen", rows: chosen },
    { title: "Phones", rows: phones },
    { title: "In Home Assistant", rows: known },
    { title: "Probably in Home Assistant", rows: likely },
    ...[...proxies.values()]
      .map((g) => ({ ...g, rows: g.rows.sort(byStrength) }))
      .sort((a, b) => strongest(b.rows[0]) - strongest(a.rows[0])),
    { title: "Not heard now", rows: quiet },
  ]
    .filter((g) => g.rows.length)
    .map((g) => ({ ...g, rows: g.rows.sort(byStrength) }));
  return { groups, changing: changing.sort(byStrength) };
}

/** "38 Google devices that keep changing address", by maker, most first. */
export function changingSums(rows) {
  const sums = new Map();
  for (const row of rows) {
    const d = row.data;
    const key = (d?.maker_certain && d.maker) || d?.type || "";
    if (!sums.has(key)) sums.set(key, { maker: Boolean(d?.maker_certain && d.maker), key, rows: [] });
    sums.get(key).rows.push(row);
  }
  return [...sums.values()]
    .sort((a, b) => b.rows.length - a.rows.length || a.key.localeCompare(b.key))
    .map(({ key, maker, rows: its }) => {
      const s = its.length === 1 ? "" : "s";
      let what = `other device${s}`;
      if (key.endsWith(" chip")) what = `device${s} with ${withArticle(key)}`;
      else if (maker) what = `${key} device${s}`;
      else if (key) what = `${key}${s}`;
      return { key, text: `${its.length} ${what} that keep${its.length === 1 ? "s" : ""} changing address`, rows: its };
    });
}

export const rowHtml = (row, under, ctx, hidden) => {
  const signal = signalParts(row.data, under, ctx);
  return `<label class="check carried found"${hidden ? " hidden" : ""}${row.hide ? " data-hide" : ""}${guessed(row.data) ? " data-guess" : ""} data-value="${escape(row.value)}" data-under="${escape(under)}" data-label="${escape(row.search)}">
    <input type="checkbox"${row.offered ? ` data-choice="${escape(row.value)}" data-key="choice-${escape(row.value)}"` : " disabled"}${row.ticked ? " checked" : ""}>
    <span class="about"><span class="top"><span class="name">${escape(row.title)}</span>
      <span class="signal" data-level="${signal.level}">${signalHtml(signal)}</span></span>
      <small class="sub">${row.notes.length ? `${escape(row.notes.join(" "))} ` : ""}<span class="address">${escape(row.address)}</span></small></span></label>${row.fresh || (ctx.find && row.ticked) ? nameField(row.value, row.title, ctx.names?.get(row.value)?.name ?? "") : ""}`;
};

export const moreText = (count, all) =>
  all ? "Show fewer" : Number(count) ? `Show ${count} more` : "Show changing devices";

/** Say why no row is in view, or nothing while one is. */
export function sayNone(node, any, filtering) {
  if (!node) return;
  node.hidden = any;
  node.textContent = any ? "" : filtering ? "Nothing matches your search." : "Only weak, quiet or changing devices were found.";
}

export const noneHtml = (any, filtering) => {
  const node = {};
  sayNone(node, any, filtering);
  return `<p class="hint" role="status" data-none${any ? " hidden" : ""}>${node.textContent}</p>`;
};

// Changing rows stay shut in their groups, so they aren't part of "more".
function moreHtml(rows, changing, { all }, filtering) {
  const count = rows.filter((r) => r.hide && !changing.includes(r)).length;
  const moving = changing.filter((r) => r.hide).length;
  if (!count && !moving) return "";
  const one = moving === 1;
  const note = count
    ? `Weak and quiet devices are hidden${moving ? `, and ${moving} that keep${one ? "s" : ""} changing address` : ""}.`
    : `${moving} device${one ? " that keeps" : "s that keep"} changing address ${one ? "is" : "are"} hidden.`;
  return `<p class="hint"${filtering || all ? " hidden" : ""} data-more-note>${note} Searching finds them too.</p>
    <ha-button appearance="plain" data-more data-key="more"${filtering ? " hidden" : ""} data-count="${count}">${moreText(count, all)}</ha-button>`;
}

const matches = (label, filter) => label.toLowerCase().includes(filter.trim().toLowerCase());

/** The list under the search bar. `view` is `{filter, all}`. */
export function foundHtml(chooser, ticks, found, view, ctx) {
  const rows = joinRows(chooser, ticks, found, ctx);
  const { groups, changing } = groupRows(rows, ctx, view.sort);
  const filtering = Boolean(view.filter.trim());
  const shown = (row) => (filtering ? matches(row.search, view.filter) : view.all || !row.hide || row.ticked);
  const draw = (list, under = "") => list.map((row) => rowHtml(row, under, ctx, !shown(row))).join("");
  const section = (title, list, inner) =>
    `<section data-group${list.some(shown) ? "" : " hidden"}><h4>${escape(title)}</h4>${inner}</section>`;
  const sums = changingSums(changing)
    .map(
      (sum) =>
        // "auto" marks one a search opened, which clearing it may close.
        `<details data-group data-sum="${escape(sum.key)}"${filtering ? " open data-auto" : view.opened?.includes(sum.key) ? " open" : ""}${sum.rows.some(shown) ? "" : " hidden"}><summary>${escape(sum.text)}</summary>${draw(sum.rows)}</details>`
    )
    .join("");
  return (
    groups.map((g) => section(g.title, g.rows, draw(g.rows, g.under))).join("") +
    (changing.length ? section("Changing address", changing, `<p class="hint">Ticking one of these won't last.</p>${sums}`) : "") +
    noneHtml(!rows.length || rows.some(shown), filtering) +
    moreHtml(rows, changing, view, filtering)
  );
}

/** Show what a search or "Show more" asks for, without redrawing. */
export function applyView(root, { filter, all }) {
  const filtering = Boolean(filter.trim());
  let any = false;
  for (const row of root.querySelectorAll(".found")) {
    const ticked = row.querySelector("input").checked;
    row.hidden = !(filtering ? matches(row.dataset.label, filter) : all || ticked || !("hide" in row.dataset));
    any ||= !row.hidden;
  }
  for (const group of root.querySelectorAll("[data-group]")) {
    group.hidden = !group.querySelector(".found:not([hidden])");
    if (group.localName !== "details") continue;
    // A search opens the groups. Afterwards only those it opened close again,
    // and never over a ticked box.
    if (filtering) {
      if (!group.open) group.dataset.auto = "";
      group.open = true;
    } else if (group.querySelector("input:checked")) {
      group.open = true;
    } else if ("auto" in group.dataset) {
      group.open = false;
      delete group.dataset.auto;
    }
  }
  sayNone(root.querySelector("[data-none]"), any, filtering);
  const more = root.querySelector("[data-more]");
  if (!more) return;
  more.hidden = filtering;
  root.querySelector("[data-more-note]").hidden = filtering || all;
  more.textContent = moreText(more.dataset.count, all);
}

/** Bring the signals and names up to date where they are. */
export function paint(root, found, ctx) {
  const set = (node, text) => {
    if (node && node.textContent !== text) node.textContent = text;
  };
  for (const row of root.querySelectorAll(".found")) {
    const data = found.get(row.dataset.value.toLowerCase());
    const signal = signalParts(data, row.dataset.under, ctx);
    const node = row.querySelector(".signal");
    const html = signalHtml(signal);
    if (node.innerHTML !== html) {
      node.innerHTML = html;
      node.dataset.level = signal.level;
    }
    if (data?.name && !("guess" in row.dataset)) set(row.querySelector(".name"), data.name);
  }
}
