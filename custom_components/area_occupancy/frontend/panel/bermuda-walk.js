/**
 * The walk test (#1109): the room Bermuda gives a carried device now, and the
 * rooms it has given on this walk. Read from the device's "Area" sensor as the
 * page passes states on; nothing is subscribed to or stored.
 */
import { escape } from "./setup.js";

/** Visits kept on screen. */
const SHOWN = 8;
const CANT_TELL = "Bermuda can't tell right now";

/** The ticked devices a walk can follow. */
export const walkDevices = (data) => data.devices.filter((d) => d.ticked && d.area_sensor && d.status !== "missing");

/** The area an "Area" sensor gives, from its attribute: its state is only a name. */
const areaOf = (state) =>
  !state || state.state === "unknown" || state.state === "unavailable" ? null : state.attributes?.area_id || null;

export const newWalk = (device) => ({ device, area: undefined, since: 0, visits: [] });

/** Take in the sensor's state. True if the room changed. */
export function follow(walk, state, now) {
  const area = areaOf(state);
  if (area === walk.area) return false;
  const at = Date.parse(state?.last_changed) || now;
  if (walk.area) walk.visits.unshift({ area: walk.area, ms: Math.max(0, at - walk.since) });
  walk.area = area;
  walk.since = at;
  return true;
}

export const duration = (ms) => {
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
};

/** What changes while walking: the room, how long, and what came before. */
export function walkNow(walk, data, ctx, now) {
  const visits = walk.visits.slice(0, SHOWN).map((v) => {
    const brief = v.ms < data.settle_seconds * 1000;
    return `<li><span>${escape(ctx.area(v.area))}</span><span class="hint">${duration(v.ms)}${brief ? " · brief" : ""}</span></li>`;
  });
  const seen = new Set([walk.area, ...walk.visits.map((v) => v.area)]);
  const left = [...new Set(data.receivers.map((r) => r.area_id).filter((id) => id && !seen.has(id)))].map(ctx.area);
  return {
    room: walk.area ? ctx.area(walk.area) : CANT_TELL,
    time: walk.area ? `for ${duration(now - walk.since)}` : "",
    log:
      (visits.length
        ? `<ul class="rows">${visits.join("")}</ul>` +
          (walk.visits.some((v) => v.ms < data.settle_seconds * 1000)
            ? `<p class="hint">Area Occupancy ignores a brief visit: it counts a room after ${escape(String(data.settle_seconds))} seconds there.</p>`
            : "")
        : "") + (left.length ? `<p class="hint">Not visited yet: ${escape(left.join(", "))}</p>` : ""),
  };
}

/** What has to be done before there is anything to walk with, or "". */
const first = (data) => {
  if (data.steps.walk !== "blocked" && walkDevices(data).length) return "";
  if (data.bermuda.state !== "ready") return "Finish the Bermuda step first.";
  const carried = data.devices.filter((d) => d.ticked);
  if (!carried.length) return "Tick a carried device first, under People.";
  if (!data.receivers.some((r) => r.area_id)) return "Give a proxy an area first, under Bluetooth proxies.";
  return carried.some((d) => d.status === "sensor_off")
    ? "Turn on your carried device's Area sensor first, from its page under Devices."
    : "Your carried devices aren't seen yet. Press Check again in a minute.";
};

/** The step's markup. `ctx.walk` is the walk under way, if a device is chosen. */
export function walkHtml(data, ctx) {
  const blocked = first(data);
  if (blocked) return `<p>${blocked}</p>`;
  const devices = walkDevices(data);
  const { walk } = ctx;
  const name = (d) => escape(d.name || "Unknown device");
  const who =
    devices.length > 1
      ? `<div class="walk-who" role="group" aria-label="Device to walk with">${devices
          .map(
            (d) =>
              `<button type="button" data-walk="${escape(d.device_id)}" data-key="walk-${escape(d.device_id)}" aria-pressed="${d.device_id === walk?.device}">${name(d)}</button>`
          )
          .join("")}</div>`
      : `<p>Carrying <strong>${name(devices[0])}</strong></p>`;
  if (!walk) return `${who}<p>Choose the device you'll carry.</p>`;
  const now = walkNow(walk, data, ctx, ctx.now);
  return `${who}
    <p class="hint">Walk from room to room with it, and keep this screen on.</p>
    <p class="walk-room" role="status">${escape(now.room)}</p>
    <p class="walk-for">${now.time}</p>
    <div class="walk-log">${now.log}</div>
    <ha-button appearance="plain" data-again data-key="again">Start again</ha-button>
    <p class="hint">Wrong room? Check that the proxy there has the right area, or add a proxy nearer.</p>`;
}
