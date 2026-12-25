/**
 * Bermuda's device choices with what Home Assistant knows of each (#1127): the
 * bermuda_devices command joined on the choice's value. Rows are put in order
 * once, when drawn; after that only their words change, so nothing moves under
 * a finger. Names are broadcast by strangers' devices: escape all of them.
 */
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
export function signalText(data, under, ctx) {
  const best = data?.signals[0];
  const heard = data?.age != null;
  if (!best) return heard && data.age <= LATELY ? `Heard ${ago(data.age)}` : heard ? `Not heard since ${ago(data.age)}` : "Not heard now";
  const strength = best.rssi >= STRONG ? "Strong" : best.rssi >= FAIR ? "Fair" : "Weak";
  const place = best.device_id === under ? "" : ` ${where(best, ctx)}`;
  return `${strength}, ${best.rssi} dBm${place} · ${ago(data.age ?? 0)}`;
}

const titleOf = (data, labelName) =>
  data?.name || labelName || (data?.maker_certain && data.maker) || data?.type || "Unnamed device";

const likelyText = (likely, data, ctx) => {
  const name = likely.name || "a device in Home Assistant";
  if (likely.reason === "address") return `Probably ${name}: their network addresses are close.`;
  if (likely.reason === "name") return `Probably ${name}: the same name.`;
  return `Could be ${name}: the only ${data.maker} device in ${ctx.area(likely.area_id)}.`;
};

const withArticle = (name) => `${/^[aeiou]/i.test(name) ? "an" : "a"} ${name}`;

/** The lines that stay as drawn: whose it is, what it is, and any warning. */
function notes(row, ctx) {
  const d = row.data;
  if (!d) return [];
  const lines = [];
  if (d.kind === "phone") {
    lines.push(d.people.length ? `Carried by ${d.people.map(ctx.name).join(" and ")}.` : "A phone running the app.");
    if (!row.offered) lines.push("Bermuda doesn't offer it yet. Once a proxy hears it, press Check again.");
    if (!d.transmitting) lines.push("Its BLE transmitter is off.");
    if (d.power === "ultraLow" || d.power === "low") {
      lines.push("Its transmitting power is low. A higher setting helps proxies hear it, but uses more battery.");
    }
  }
  if (d.kind === "known" && d.area_id) lines.push(`${ctx.area(d.area_id)}.`);
  if (d.likely) lines.push(likelyText(d.likely, d, ctx));
  const what = [d.maker_certain ? d.maker : "", d.type].filter((t) => t && t !== row.title);
  if (d.maker && !d.maker_certain) what.push(`Maybe ${d.maker.endsWith(" chip") ? withArticle(d.maker) : d.maker}, going by its address`);
  if (d.kind === "beacon") what.push("Beacon");
  if (what.length) lines.push(`${what.join(" · ")}.`);
  if (row.changing) lines.push("Changes its address, so ticking it won't last.");
  if (d.beacon) lines.push("Sends a beacon that's listed too. Tick the beacon instead.");
  return lines;
}

/** One row for every choice, and for every phone Bermuda doesn't offer yet. */
export function joinRows({ options, chosen }, ticks, found, ctx) {
  const offered = new Set(options.map((o) => o.value.toLowerCase()));
  const unoffered = [...found.values()]
    .filter((d) => d.kind === "phone" && !offered.has(d.value.toLowerCase()))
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
      changing,
      address: label.address,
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

/** `[{title, under, rows}]` in the order to show them, and the changing ones. */
export function groupRows(rows, ctx) {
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
      return { text: `${its.length} ${what} that keep${its.length === 1 ? "s" : ""} changing address`, rows: its };
    });
}

const rowHtml = (row, under, ctx, hidden) =>
  `<label class="check carried found"${hidden ? " hidden" : ""}${row.hide ? " data-hide" : ""} data-value="${escape(row.value)}" data-under="${escape(under)}" data-label="${escape(row.search)}">
    <input type="checkbox"${row.offered ? ` data-choice="${escape(row.value)}" data-key="choice-${escape(row.value)}"` : " disabled"}${row.ticked ? " checked" : ""}>
    <span><span class="name">${escape(row.title)}</span>
      <small class="hint signal">${escape(signalText(row.data, under, ctx))}</small>
      ${row.notes.length ? `<small class="hint">${escape(row.notes.join(" "))}</small>` : ""}
      <small class="hint address">${escape(row.address)}</small></span></label>`;

export const moreText = (count, all) => (all ? "Show fewer" : `Show ${count} more`);

const matches = (label, filter) => label.toLowerCase().includes(filter.trim().toLowerCase());

/** The list under the search bar. `view` is `{filter, all}`. */
export function foundHtml(chooser, ticks, found, view, ctx) {
  const rows = joinRows(chooser, ticks, found, ctx);
  const { groups, changing } = groupRows(rows, ctx);
  const filtering = Boolean(view.filter.trim());
  const shown = (row) => (filtering ? matches(row.search, view.filter) : view.all || !row.hide || row.ticked);
  const draw = (list, under = "") => list.map((row) => rowHtml(row, under, ctx, !shown(row))).join("");
  const section = (title, list, inner) =>
    `<section data-group${list.some(shown) ? "" : " hidden"}><h4>${escape(title)}</h4>${inner}</section>`;
  const sums = changingSums(changing)
    .map(
      (sum) =>
        `<details data-group${filtering ? " open" : ""}${sum.rows.some(shown) ? "" : " hidden"}><summary>${escape(sum.text)}</summary>${draw(sum.rows)}</details>`
    )
    .join("");
  const hidden = rows.filter((r) => r.hide).length;
  return (
    groups.map((g) => section(g.title, g.rows, draw(g.rows, g.under))).join("") +
    (changing.length ? section("Changing address", changing, `<p class="hint">Ticking one of these won't last.</p>${sums}`) : "") +
    (hidden
      ? `<p class="hint"${filtering ? " hidden" : ""} data-more-note>Weak, quiet and changing devices are hidden. Searching finds them too.</p>
        <ha-button appearance="plain" data-more data-key="more"${filtering ? " hidden" : ""} data-count="${hidden}">${moreText(hidden, view.all)}</ha-button>`
      : "")
  );
}

/** Show what a search or "Show more" asks for, without redrawing. */
export function applyView(root, { filter, all }) {
  const filtering = Boolean(filter.trim());
  for (const row of root.querySelectorAll(".found")) {
    const ticked = row.querySelector("input").checked;
    row.hidden = !(filtering ? matches(row.dataset.label, filter) : all || ticked || !("hide" in row.dataset));
  }
  for (const group of root.querySelectorAll("[data-group]")) {
    group.hidden = !group.querySelector(".found:not([hidden])");
    if (group.localName === "details") group.open = filtering;
  }
  const more = root.querySelector("[data-more]");
  if (!more) return;
  more.hidden = filtering;
  root.querySelector("[data-more-note]").hidden = filtering;
  more.textContent = moreText(more.dataset.count, all);
}

/** Bring the signals and names up to date where they are. */
export function paint(root, found, ctx) {
  const set = (node, text) => {
    if (node && node.textContent !== text) node.textContent = text;
  };
  for (const row of root.querySelectorAll(".found")) {
    const data = found.get(row.dataset.value.toLowerCase());
    set(row.querySelector(".signal"), signalText(data, row.dataset.under, ctx));
    if (data?.name) set(row.querySelector(".name"), data.name);
  }
}
