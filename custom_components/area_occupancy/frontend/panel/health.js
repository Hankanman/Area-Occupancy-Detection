// The Health tab's problems (#1023): one card above the learning table, a room
// a row with its name beside its issues, so many fit and none takes no space.

import { escape } from "./html.js";
import { sheet } from "./styles.js";

/**
 * `rooms` are [{ name, rows }], `rows` our own HTML. Nothing for none. One with
 * `house` isn't a room, so its name leads nowhere.
 */
export function problemsHtml(rooms) {
  if (!rooms.length) return "";
  return `
    <ha-card class="span-all health-problems">
      <div class="card-content">${rooms
        .map(
          ({ name, rows, house }) => `
        <div class="health-room">
          <h2 class="health-name"${house ? " data-house-problem" : ` data-area="${escape(name)}" role="button" tabindex="0"`}>${escape(name)}</h2>
          <ul class="drivers health-list">${rows}</ul>
        </div>`
        )
        .join("")}
      </div>
    </ha-card>`;
}

/** Bermuda's distance sensors are off (#1146): `problem` as the repair says it, `fix` for who may. */
export const distancesRow = (problem, fix) => `
      <li class="driver">
        <ha-icon class="driver-icon" icon="mdi:map-marker-distance"></ha-icon>
        <div class="driver-text">
          <div class="issue-head"><span class="driver-name">Distance sensors are off</span><span class="driver-type">${escape(problem.devices)}</span></div>
          <div class="issue-details">Bermuda leaves them off. Turn them on to see roughly where in a room each device is.</div>
        </div>
        ${fix ? `<div class="issue-fix"><ha-button appearance="filled" data-bermuda="distances">Turn on</ha-button></div>` : ""}
      </li>`;

export const healthCss = `
.health-problems { container-type: inline-size; }
.health-problems .card-content { padding-block: var(--ha-space-1, 4px); }
.health-room {
  display: grid;
  grid-template-columns: minmax(0, 11em) minmax(0, 1fr);
  align-items: start;
  column-gap: var(--ha-space-4, 16px);
  padding-block: var(--ha-space-1, 4px);
}
.health-room + .health-room { border-block-start: 1px solid var(--divider-color, #0000001f); }
.health-name {
  display: flex;
  align-items: center;
  min-height: 40px;
  margin: 0;
  font-size: var(--ha-font-size-l, 16px);
  font-weight: var(--ha-font-weight-medium, 500);
  line-height: var(--ha-line-height-condensed, 1.2);
  overflow-wrap: anywhere;
}
.health-name[data-area] { cursor: pointer; }
.health-name:focus-visible { outline: 2px solid var(--primary-color, #009ac7); }
@media (hover: hover) { .health-name[data-area]:hover { color: var(--primary-color, #009ac7); } }
.health-list .driver { min-height: 40px; column-gap: var(--ha-space-3, 12px); }
.health-list li[data-entity] { cursor: pointer; }
.issue-head { display: flex; flex-wrap: wrap; align-items: baseline; column-gap: var(--ha-space-2, 8px); }
.issue-head > * { min-width: 0; }
.issue-fix { margin-block-start: var(--ha-space-2, 8px); }
/* Issue rows reuse .drivers; the details wrap under the name */
.issue-details {
  font-size: var(--ha-font-size-s, 12px);
  color: var(--secondary-text-color, #5e5e5e);
  white-space: normal;
}
.health-list .issue-details { line-height: var(--ha-line-height-condensed, 1.2); }
.health-list [data-more]:focus-visible { outline: 2px solid var(--primary-color, #009ac7); outline-offset: 2px; }
@media (pointer: coarse) {
  .health-list [data-more] { min-height: 44px; }
  .health-name { min-height: 44px; }
  .health-list .driver { min-height: 44px; }
  .health-list ha-button { --ha-button-height: 44px; }
}
@container (max-width: 560px) {
  .health-room { grid-template-columns: minmax(0, 1fr); }
  .health-list .driver { grid-template-columns: 24px minmax(0, 1fr); }
  .health-list .issue-fix { grid-column: 2; }
}
`;

export const healthStyle = sheet(healthCss);
