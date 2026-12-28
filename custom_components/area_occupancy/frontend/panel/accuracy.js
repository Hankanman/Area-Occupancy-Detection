/**
 * The Accuracy tab's table (#1023): one row per room, so a house fits one
 * screen. A row unfolds to the rest: each day, exact minutes and what the
 * household's own tags say.
 */
import { escape } from "./html.js";
import { minutesText, percent, plural, totalText } from "./format.js";
import { sheet } from "./styles.js";

const CHART_DAYS = 30;

const known = (value) => value !== null && value !== undefined && Number.isFinite(Number(value));

/** A rate as a whole percentage, or a dash when there is none. */
const rate = (value) => (known(value) ? `${percent(value)}<span class="unit">%</span>` : "–");

/** The ISO date `back` days before `iso` (both plain dates). */
const daysBefore = (iso, back) => {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() - back);
  return d.toISOString().slice(0, 10);
};

const shortDate = (iso) =>
  new Intl.DateTimeFormat(navigator.language || "en", {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  }).format(new Date(`${iso}T00:00:00Z`));

/** The last CHART_DAYS days of an area, oldest first, in minutes. */
const monthDays = (area, today) => {
  const byDate = new Map((area.days || []).map((d) => [d.date, d]));
  return Array.from({ length: CHART_DAYS }, (_, i) => {
    const date = daysBefore(today, CHART_DAYS - 1 - i);
    const day = byDate.get(date);
    return {
      date,
      scored: Boolean(Number(day?.scored_seconds)),
      right: Boolean(day?.right_all_day),
      // Days arrive in exact seconds; shown in minutes.
      on: (Number(day?.false_on_seconds) || 0) / 60,
      off: (Number(day?.false_off_seconds) || 0) / 60,
    };
  });
};

/**
 * One scale for every room, so a taller bar means more wrong time wherever it
 * is: the worst day of either kind, rounded up to a tidy label.
 */
const chartTop = (areas, today) => {
  const most = Math.max(
    10,
    ...areas.filter((a) => a.last_month?.days).flatMap((a) => monthDays(a, today).map((d) => Math.max(d.on, d.off)))
  );
  const step = most <= 60 ? 10 : most <= 240 ? 30 : 60;
  return Math.ceil(most / step) * step;
};

const dayText = (d) =>
  !d.scored
    ? "no data"
    : d.right
      ? "right all day"
      : `occupied while empty ${minutesText(d.on)} · clear while someone was there ${minutesText(d.off)}`;

/**
 * Wrong time per day: occupied while empty above the line, clear while someone
 * was there below it, so which is which never rests on colour.
 */
const bars = (days, top) => {
  // Any error at all stays visible, at least 1px.
  const part = (kind, minutes) =>
    minutes > 0 ? `<i class="${kind}" style="height: max(1px, ${((minutes / top) * 100).toFixed(2)}%)"></i>` : "";
  return days
    .map((d) => {
      const kind = !d.scored ? " unscored" : d.right ? " right" : "";
      const inside = d.scored && !d.right
        ? `<span class="up">${part("false-on", d.on)}</span><span class="down">${part("false-off", d.off)}</span>`
        : "";
      return `<div class="bar${kind}" title="${escape(shortDate(d.date))} · ${dayText(d)}">${inside}</div>`;
    })
    .join("");
};

const totals = (month) =>
  `occupied while empty ${minutesText((Number(month.false_on_seconds) || 0) / 60)} · clear while someone was there ${minutesText((Number(month.false_off_seconds) || 0) / 60)}`;

const suggestion = (area) => {
  const month = area.last_month || {};
  const suggested = month.suggested_threshold;
  const threshold = percent(area.threshold);
  // Offered only when it would have done strictly better (#824 review): a tie
  // resolves to the lowest candidate, which would be a "fix" for nothing.
  // Older backends send no suggestion_improves: keep them as they were.
  const improves = month.suggestion_improves ?? true;
  return !month.days || !known(suggested) || percent(suggested) === threshold || !improves
    ? null
    : { value: suggested, percent: percent(suggested), threshold };
};

const fitted = (s) => `A threshold of ${s.percent}% would have fitted this month better than its ${s.threshold}%.`;

/** The row's one line about the household's tags, under the agreement. */
const taggedShort = (c) => {
  if (!c) return "";
  const tags = Number(c.tags);
  if (tags > 0) {
    return Number(c.checked_seconds) > 0 && known(c.agreement)
      ? `${percent(c.agreement)}% by you`
      : plural(tags, "tag");
  }
  const accepted = Number(c.accepted?.tags) || 0;
  return accepted > 0 ? `${accepted} accepted` : "";
};

/**
 * The area scored against the household's own tags (#773): the figure the
 * sensors can't give, since it sees what they miss.
 */
const checkedByYou = (area) => {
  const c = area.checked_by_you;
  // Never tagged, or the check failed: the tab's one line says how (#824).
  if (!c) return "";
  const tags = Number(c.tags);
  const periods = Number(c.checked_seconds) > 0;
  const moments = Number(c.moments) > 0 ? ` · ${Number(c.moments_agreed)} of ${plural(Number(c.moments), "moment")} right` : "";
  // Accepted suggestions only repeat what AOD said, so they sit apart (#788).
  const a = c.accepted;
  const accepted = a && Number(a.tags) > 0
    ? `<p class="caption">Also ${plural(Number(a.tags), "accepted suggestion")}${Number(a.checked_seconds) > 0 ? `, ${escape(totalText(a.checked_seconds))}` : ""}, not counted above.</p>`
    : "";
  const body = tags === 0
    ? `<p class="caption">None of your own tags in the last month.</p>`
    : `<div class="figures">
        <div class="figure">
          <div class="value">${periods ? rate(c.agreement) : "–"}</div>
          <div class="label">Right, checked by you: ${plural(tags, "tag")}${periods ? `, ${escape(totalText(c.checked_seconds))}` : ""}${escape(moments)}</div>
        </div>
        <div class="figure">
          <div class="value">${escape(totalText(c.false_on_seconds))}</div>
          <div class="label"><span class="swatch false-on"></span>Occupied when you said clear</div>
        </div>
        <div class="figure">
          <div class="value">${escape(totalText(c.false_off_seconds))}</div>
          <div class="label"><span class="swatch false-off"></span>Clear when you said occupied</div>
        </div>
      </div>`;
  return `<h3>Checked by you</h3>${body}${accepted}`;
};

const detail = (area, days, top) => {
  const month = area.last_month || {};
  if (!month.days) {
    return `<p class="caption">No accuracy yet: it appears once AOD has run for a while.</p>${checkedByYou(area)}`;
  }
  const scored = Number(month.days);
  const unrated = [
    [month.false_on_rate, "empty", "Shown occupied while empty"],
    [month.false_off_rate, "occupied", "Shown clear while someone was there"],
  ]
    .filter(([value]) => !known(value))
    .map(([, what, label]) => `<p class="caption">${label}: not rated, it needs an hour of ${what} time first.</p>`)
    .join("");
  const s = suggestion(area);
  const list = [...days]
    .reverse()
    .map((d) => {
      const text = !d.scored || d.right
        ? dayText(d)
        : [
            [d.on, "▲", "occupied while empty"],
            [d.off, "▼", "clear while someone was there"],
          ]
            .filter(([minutes]) => minutes > 0)
            .map(([minutes, mark, what]) => `<span aria-hidden="true">${mark}</span><span class="visually-hidden">${what}</span> ${minutesText(minutes)}`)
            .join(" ");
      return `<li><span>${escape(shortDate(d.date))}</span> <span>${text}</span></li>`;
    })
    .join("");
  return `
    <p>Agreed with its motion sensors on ${plural(scored, "scored day")} this month. In all: ${totals(month)}.</p>
    ${unrated}
    ${s ? `<p>${fitted(s)}</p>` : ""}
    ${checkedByYou(area)}
    <h3>Each day</h3>
    <div class="acc-big" role="img" aria-label="Wrong time per day, listed below">
      <div class="y-axis"><span>${minutesText(top)}</span><span>0</span><span>${minutesText(top)}</span></div>
      <div class="acc-bars">${bars(days, top)}</div>
      <div class="x-axis"><span>${escape(shortDate(days[0].date))}</span><span>Today</span></div>
    </div>
    <ol class="acc-days" reversed>${list}</ol>`;
};

const row = (area, today, top, open, thresholdButton, index) => {
  const month = area.last_month || {};
  const name = escape(area.area_name);
  const key = `acc-${area.area_id || area.area_name}`;
  const shown = open.has(key);
  const id = `acc-detail-${index}`;
  const days = monthDays(area, today);
  const s = suggestion(area);
  const button = s ? thresholdButton(area.area_id, s.value) : "";
  const you = taggedShort(area.checked_by_you);
  // An empty line beside it keeps the row's three figures level.
  const level = you ? `<span class="acc-you blank" aria-hidden="true">&nbsp;</span>` : "";
  const cell = (label, value, what) =>
    `<td role="cell" class="acc-figure"><span class="acc-label" aria-hidden="true">${label}</span>${
      !month.days || known(value)
        ? `<span class="value">${month.days ? rate(value) : "–"}</span>`
        : `<span class="value" title="Needs an hour of ${what} time before it is rated">–<span class="visually-hidden"> not rated yet</span></span>`
    }${level}</td>`;
  const chart = month.days
    ? `<div class="acc-bars" role="img" aria-label="Last ${CHART_DAYS} days: ${totals(month)}">${bars(days, top)}</div>`
    : `<span class="secondary">No data yet</span>`;
  const better = !s
    ? ""
    : button
      ? `<span class="secondary acc-now">now ${s.threshold}%</span>${button}`
      : `<span class="secondary" aria-hidden="true">${s.percent}% is better</span><span class="visually-hidden">${fitted(s)}</span>`;
  return `
    <tr role="row" class="acc-row">
      <th role="rowheader" scope="row" class="acc-name"><h2><button type="button" data-area="${name}" title="Open ${name}"><span>${name}</span></button></h2></th>
      <td role="cell" class="acc-figure"><span class="acc-label" aria-hidden="true">Agreed</span><span class="value">${rate(month.days ? month.agreement : null)}</span><span class="acc-you">${escape(you)}</span></td>
      ${cell("▲ Of empty time", month.false_on_rate, "empty")}
      ${cell("▼ Of occupied time", month.false_off_rate, "occupied")}
      <td role="cell" class="acc-chart">${chart}</td>
      <td role="cell" class="acc-better">${better ? `<div>${better}</div>` : ""}</td>
      <td role="cell" class="acc-more"><button type="button" data-acc-toggle="${escape(key)}" aria-expanded="${shown}" aria-controls="${id}" aria-label="Details for ${name}" title="Details for ${name}"><ha-icon icon="mdi:chevron-down"></ha-icon></button></td>
    </tr>
    <tr role="row" class="acc-detail" id="${id}"${shown ? "" : " hidden"}><td role="cell" colspan="7">${detail(area, days, top)}</td></tr>`;
};

/**
 * The tab's card. `open` holds the unfolded rows' keys; `thresholdButton` is
 * the panel's own "Use N%", which is empty for people who can't take it.
 */
export const accuracyHtml = (data, open, thresholdButton) => {
  const areas = data.areas || [];
  const top = chartTop(areas, data.today);
  return `
    <ha-card>
      <div class="card-content acc">
        <table role="table" class="acc-table">
          <caption class="visually-hidden">Accuracy by room over the last month</caption>
          <colgroup><col class="c-name"><col class="c-agreed"><col class="c-figure"><col class="c-figure"><col class="c-chart"><col class="c-better"><col class="c-more"></colgroup>
          <thead role="rowgroup"><tr role="row">
            <th role="columnheader" scope="col">Room</th>
            <th role="columnheader" scope="col">Agreed</th>
            <th role="columnheader" scope="col">▲ Of empty time, shown occupied</th>
            <th role="columnheader" scope="col">▼ Of occupied time, shown clear</th>
            <th role="columnheader" scope="col" class="acc-chart">Wrong time, last ${CHART_DAYS} days</th>
            <th role="columnheader" scope="col">Better threshold</th>
            <th role="columnheader" scope="col"><span class="visually-hidden">Details</span></th>
          </tr></thead>
          <tbody role="rowgroup">${areas.map((a, i) => row(a, data.today, top, open, thresholdButton, i)).join("")}</tbody>
        </table>
        <div class="acc-key">
          <span><span class="swatch false-on"></span>▲ Occupied while empty</span>
          <span><span class="swatch false-off"></span>▼ Clear while occupied</span>
          <span><span class="swatch right"></span>Right all day</span>
          <span><span class="swatch unscored"></span>No data</span>
          <span>Same scale: ${minutesText(top)} each way</span>
        </div>
        <p class="caption acc-note">Scored against motion and sleep sensors, which can miss someone sitting still. Tag a period on an area's timeline to check it yourself.</p>
      </div>
    </ha-card>`;
};

/** Unfold or fold a row in place, and remember it for the next redraw. */
export const toggleRow = (button, open) => {
  const key = button.dataset.accToggle;
  const show = button.getAttribute("aria-expanded") !== "true";
  if (show) open.add(key);
  else open.delete(key);
  button.setAttribute("aria-expanded", String(show));
  button.closest("tr").nextElementSibling.hidden = !show;
};

/* Rows as blocks: phones, and a panel too narrow for seven columns */
const stacked = `
  .acc-table, .acc-table tbody, .acc-table td, .acc-table th { display: block; }
  .acc-table colgroup { display: none; }
  .acc-table thead {
    position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);
  }
  .acc-table tr.acc-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--ha-space-1, 4px) var(--ha-space-2, 8px);
    padding-block: var(--ha-space-2, 8px);
    border-block-start: 1px solid var(--divider-color, #0000001f);
  }
  .acc-table tr.acc-row > * { padding: 0; border: 0; height: auto; }
  .acc-table tr.acc-detail:not([hidden]) { display: block; }
  .acc-table .acc-name { grid-column: 1 / 3; grid-row: 1; }
  .acc-table .acc-more { grid-column: 3; grid-row: 1; justify-self: end; }
  /* Labels, figures and tag lines level across the three, however they wrap */
  .acc-table .acc-figure {
    display: grid; grid-row: 2 / span 3; grid-template-rows: subgrid;
    row-gap: 0; align-content: start; text-align: start;
  }
  .acc-table .acc-chart { grid-row: 5; }
  .acc-table .acc-better { grid-row: 6; }
  .acc-table .acc-label { display: block; }
  .acc-table .acc-you.blank { display: none; }
  .acc-table .acc-chart { visibility: visible; font-size: inherit; }
  .acc-table .acc-chart > * { display: revert; }
  .acc-table .acc-chart > .acc-bars { display: grid; }
  .acc-table tbody tr.acc-row:first-child { border-block-start: 0; }
  .acc-table .acc-chart, .acc-table .acc-better { grid-column: 1 / -1; }
  .acc-table .acc-better > div { justify-content: flex-start; }
  .acc-table .acc-better:empty { display: none; }
  .acc-table .acc-now { position: static; width: auto; height: auto; overflow: visible; clip-path: none; }
`;

export const accuracyCss = `
/* Headline figures: a big number over a short label */
.figures {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: var(--ha-space-4, 16px);
  margin-block-end: var(--ha-space-4, 16px);
}
.figure .value {
  font-size: var(--ha-font-size-2xl, 24px);
  line-height: var(--ha-line-height-condensed, 1.2);
  font-variant-numeric: tabular-nums;
}
.figure .value .unit {
  font-size: var(--ha-font-size-m, 14px);
  color: var(--secondary-text-color, #5e5e5e);
  margin-inline-start: 2px;
}
.figure .label {
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}
.acc { container-type: inline-size; }
ha-card > .card-content.acc { padding: var(--ha-space-1, 4px) var(--ha-space-2, 8px) var(--ha-space-3, 12px); }
.acc-table {
  width: 100%;
  table-layout: fixed;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
.acc-table .c-name { width: 17%; }
.acc-table .c-agreed { width: calc(76px * var(--ha-font-size-scale, 1)); }
.acc-table .c-figure { width: 104px; }
.acc-table .c-better { width: calc(160px * var(--ha-font-size-scale, 1)); }
.acc-table .c-more { width: 52px; }
.acc-table thead th {
  text-align: start;
  vertical-align: bottom;
  font-weight: var(--ha-font-weight-medium, 500);
  font-size: var(--ha-font-size-s, 12px);
  line-height: var(--ha-line-height-condensed, 1.2);
  color: var(--secondary-text-color, #5e5e5e);
  padding: var(--ha-space-2, 8px) var(--ha-space-1, 4px);
  /* The headings stay in view over a long list of rooms */
  position: sticky;
  inset-block-start: 0;
  z-index: 1;
  background: var(--ha-card-background, var(--card-background-color, #fff));
  box-shadow: inset 0 -1px var(--divider-color, #0000001f);
}
/* Tabbing back up mustn't leave the focus under them */
.acc-table button, .acc-table ha-button { scroll-margin-block-start: 5em; }
.acc-table .acc-row > * {
  height: 48px;
  padding: 1px var(--ha-space-1, 4px);
  border-block-start: 1px solid var(--divider-color, #0000001f);
  vertical-align: middle;
  text-align: start;
}
.acc-name h2 { margin: 0; font: inherit; }
.acc-name button, .acc-more button {
  font: inherit;
  color: inherit;
  background: none;
  border: 0;
  padding: 0;
  cursor: pointer;
  border-radius: var(--ha-border-radius-sm, 4px);
}
.acc-name button { display: flex; align-items: center; width: 100%; min-height: 32px; text-align: start; font-weight: var(--ha-font-weight-medium, 500); }
.acc-name button span {
  display: -webkit-box;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  overflow: hidden;
  overflow-wrap: anywhere;
  line-height: var(--ha-line-height-condensed, 1.2);
}
.acc-more button { width: 44px; height: 32px; }
.acc-more ha-icon { display: inline-block; transition: rotate var(--ha-animation-duration-normal, .25s); }
.acc-more button[aria-expanded="true"] ha-icon { rotate: 180deg; }
.acc-name button:focus-visible, .acc-more button:focus-visible { outline: 2px solid var(--primary-color, #009ac7); }
.acc-figure .value { display: block; font-size: var(--ha-font-size-l, 16px); line-height: 1.25; }
.acc-figure .unit { font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color, #5e5e5e); margin-inline-start: 1px; }
.acc-you, .acc-label, .acc-better .secondary {
  font-size: var(--ha-font-size-s, 12px);
  line-height: var(--ha-line-height-condensed, 1.2);
  color: var(--secondary-text-color, #5e5e5e);
}
.acc-you { display: block; }
.acc-label { display: none; }
.acc-chart .secondary { font-size: var(--ha-font-size-s, 12px); }
.acc-better > div { display: flex; align-items: center; justify-content: flex-end; gap: var(--ha-space-2, 8px); }
.acc-better ha-button { flex: none; }

.acc-bars { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr); gap: 1px; height: 36px; }
.acc-bars .bar { display: flex; flex-direction: column; }
.acc-bars .up, .acc-bars .down { flex: 1; min-height: 0; display: flex; flex-direction: column; }
.acc-bars .up { justify-content: flex-end; border-block-end: 1px solid var(--divider-color, #0000001f); }
.acc-bars i { display: block; }
.acc-bars .false-on, .swatch.false-on { background: var(--warning-color, #ffa600); }
.acc-bars .false-off, .swatch.false-off { background: var(--error-color, #db4437); }
/* A day with nothing wrong: a short tick on the line */
.acc-bars .bar.right { justify-content: center; }
.acc-bars .bar.right::before, .swatch.right { background: var(--success-color, #43a047); }
.acc-bars .bar.right::before { content: ""; height: 3px; }
.acc-bars .bar.unscored, .swatch.unscored {
  background: repeating-linear-gradient(135deg, transparent 0 3px, var(--secondary-text-color, #5e5e5e) 3px 4px);
  opacity: 0.18;
}
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-inline-end: 4px; }
.acc-note { margin: var(--ha-space-1, 4px) var(--ha-space-1, 4px) 0; }
.acc-key {
  display: flex;
  flex-wrap: wrap;
  gap: var(--ha-space-1, 4px) var(--ha-space-4, 16px);
  padding: var(--ha-space-2, 8px) var(--ha-space-1, 4px) 0;
  border-block-start: 1px solid var(--divider-color, #0000001f);
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}

.acc-detail > td { padding: var(--ha-space-2, 8px) var(--ha-space-1, 4px) var(--ha-space-4, 16px); }
.acc-detail p { margin: 0 0 var(--ha-space-2, 8px); }
.acc-detail h3 { margin: var(--ha-space-3, 12px) 0 var(--ha-space-2, 8px); font-size: var(--ha-font-size-m, 14px); font-weight: var(--ha-font-weight-medium, 500); }
.acc-detail .figures { margin-block-end: var(--ha-space-2, 8px); }
.acc-big {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: var(--ha-space-1, 4px) var(--ha-space-2, 8px);
  max-width: 900px;
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
}
.acc-big .acc-bars { height: 120px; gap: 2px; }
.acc-big .y-axis { display: flex; flex-direction: column; justify-content: space-between; text-align: end; }
.acc-big .x-axis { grid-column: 2; display: flex; justify-content: space-between; }
.acc-days {
  list-style: none;
  margin: var(--ha-space-3, 12px) 0 0;
  padding: 0;
  columns: 220px;
  column-gap: var(--ha-space-6, 24px);
  font-size: var(--ha-font-size-s, 12px);
}
.acc-days li { display: flex; gap: var(--ha-space-2, 8px); break-inside: avoid; padding-block: 1px; }
.acc-days li > span:first-child { flex: none; min-width: 6ch; color: var(--secondary-text-color, #5e5e5e); }

@media (hover: hover) {
  .acc-name button:hover span { text-decoration: underline; color: var(--primary-color, #009ac7); }
  .acc-more button:hover { background: var(--secondary-background-color, #e5e5e5); }
}
@media (pointer: coarse) {
  .acc-name button { min-height: 44px; }
  .acc-more button { height: 44px; }
  .acc-better ha-button { --ha-button-height: 44px; }
}
@media (prefers-reduced-motion: reduce) { .acc-more ha-icon { transition: none; } }
/* Widths in em, so HA's larger text narrows the columns sooner.
   A tablet with the sidebar open: give the chart the room. The threshold in
   use stays in the unfolded row, and for screen readers. */
@container (max-width: 61em) {
  .acc-table .c-name { width: 16%; }
  .acc-table .c-agreed { width: calc(72px * var(--ha-font-size-scale, 1)); }
  .acc-table .c-better { width: calc(104px * var(--ha-font-size-scale, 1)); }
  .acc-now { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
}
/* A small tablet with the sidebar open: keep the rows, and leave the chart
   to the unfolded one */
@container (max-width: 50em) {
  .acc-table .c-name { width: auto; }
  .acc-table .c-chart { width: 0; }
  .acc-table .acc-chart { visibility: hidden; padding-inline: 0; font-size: 0; }
  .acc-table .acc-chart > * { display: none; }
}
@media (max-width: 759px) {${stacked}}
@container (max-width: 539px) {${stacked}}
`;

export const accuracyStyle = sheet(accuracyCss);
