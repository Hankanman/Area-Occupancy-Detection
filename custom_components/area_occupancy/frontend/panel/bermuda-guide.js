/**
 * The step-by-step Bermuda setup (#1109), admins only. It shows what the
 * bermuda_setup command says, one step at a time; the server works out each
 * step's state. It saves the Carried devices setting, and through
 * bermuda-actions.js Bermuda's device choice and distance sensors. While the
 * choices are on screen, bermuda-list.js keeps their signals up to date.
 */
import * as actions from "./bermuda-actions.js";
import { findButton, findHtml, findSays, newFind, startFind, takeReading } from "./bermuda-find.js";
import * as list from "./bermuda-list.js";
import { firstName, nameDevice, nameField, nameWhenThere, namingSays, namingSeen, renameRow, watchNaming } from "./bermuda-names.js";
import { follow, newWalk, walkDevices, walkHtml, walkNow } from "./bermuda-walk.js";
import { errorText } from "./errors.js";
import { escape, sheetStyle } from "./setup.js";
import { sheet } from "./styles.js";

const SETUP = "area_occupancy/bermuda_setup";
const HOUSE_SAVE = "area_occupancy/house/save";
/** How often the signals are read while the choices are on screen. */
const POLL_MS = 5000;
/** And while finding which one a device is. */
const FIND_MS = 2000;

export const STEPS = [
  { key: "bermuda", title: "Bermuda" },
  { key: "receivers", title: "Bluetooth proxies" },
  { key: "devices", title: "Devices" },
  { key: "people", title: "People" },
  { key: "placement", title: "Placement", optional: true },
  { key: "distances", title: "Distance sensors", optional: true },
  // Nothing is saved by it, so it is never one still to do.
  { key: "walk", title: "Walk test", optional: true, anytime: true },
];

const STATES = {
  done: { text: "Done", icon: "mdi:check-circle" },
  todo: { text: "To do", icon: "mdi:circle-outline" },
  blocked: { text: "Later", icon: "mdi:circle-off-outline" },
  open: { text: "Any time", icon: "mdi:walk" },
};

const BERMUDA_PAGE = "/config/integrations/integration/bermuda";
const DOCS = "https://hankanman.github.io/Area-Occupancy-Detection/getting-started/works-well-with/";
const PACK = "https://github.com/Hankanman/Area-Occupancy-Detection/tree/main/extras/nextfloor";

/** Where to open the guide: the first step still to do. */
export const firstUnfinished = (steps = {}) => {
  const at = STEPS.findIndex((step) => !step.anytime && steps[step.key] !== "done");
  return at < 0 ? 0 : at;
};

/** The steps before the optional extras are all done. */
export const roomsReady = (steps = {}) => STEPS.filter((s) => !s.optional).every((s) => steps[s.key] === "done");

const devicePage = (id) => `/config/devices/device/${encodeURIComponent(id)}`;

/** A link to a Home Assistant page: a new tab, so the guide stays put. */
const haLink = (ctx, href, text) =>
  ctx.app
    ? `<a class="link" href="${escape(href)}" data-navigate>${escape(text)}</a>`
    : `<a class="link" href="${escape(href)}" target="_blank" rel="noopener">${escape(text)}</a>`;

const webLink = (href, text) => `<a class="link" href="${escape(href)}" target="_blank" rel="noopener">${escape(text)}</a>`;

const para = (text) => `<p>${text}</p>`;
const hint = (text) => `<p class="hint">${text}</p>`;

/** Rows of a name, what is so about it, and perhaps a link. */
const rows = (items) =>
  items.length
    ? `<ul class="rows">${items
        .map((r) => r.html ?? `<li><span><strong>${escape(r.name)}</strong> <span class="hint">${escape(r.detail)}</span></span>${r.link ?? ""}</li>`)
        .join("")}</ul>`
    : "";

const BERMUDA_STATES = {
  ready: () => para("Bermuda is set up and running."),
  not_installed: (ctx) =>
    para("Bermuda isn't installed. In Home Assistant's Marketplace (HACS), search for <strong>Bermuda</strong>, download it and restart Home Assistant.") +
    haLink(ctx, "/marketplace", "Open the Marketplace"),
  not_set_up: (ctx) =>
    para("Bermuda is installed but not added yet.") + haLink(ctx, "/config/integrations/dashboard/add?domain=bermuda", "Add Bermuda"),
  disabled: (ctx) => para("Bermuda is turned off. Turn it on from its page.") + haLink(ctx, BERMUDA_PAGE, "Open Bermuda"),
  starting: () => para("Bermuda is starting. Wait a moment, then press Check again."),
  failed: (ctx) =>
    para("Bermuda couldn't start. Its page says why, and the logs have more.") + haLink(ctx, BERMUDA_PAGE, "Open Bermuda"),
};

const bermudaStep = (data, ctx) =>
  para("Bermuda is a free integration that works out which room a phone, watch or tag is in, using Bluetooth.") +
  BERMUDA_STATES[data.bermuda.state](ctx);

const receiversStep = (data, ctx) => {
  const intro = para(
    "A Bluetooth proxy is a small gadget, such as an ESP32 board or a Shelly plug, that listens for phones and tags and tells Home Assistant."
  );
  if (!data.receivers.length) {
    return (
      intro +
      para("None found yet. Two or three, in the rooms that matter, make a good start.") +
      webLink("https://esphome.io/projects/?type=bluetooth", "Make one with ESPHome")
    );
  }
  const list = data.receivers.map((r) => ({
    name: r.name,
    detail: [
      ctx.area(r.area_id) || "No area",
      data.bluetooth && !r.known_from.includes("bluetooth") ? "not listening now" : "",
    ]
      .filter(Boolean)
      .join(" · "),
    link: r.area_id ? "" : haLink(ctx, devicePage(r.device_id), "Set its area"),
  }));
  const bare = data.receivers.some((r) => !r.area_id)
    ? hint("Bermuda names a room after its proxy's area, so one without an area can't name a room.")
    : "";
  const uncovered = [...new Set(data.rooms_without_receiver.map((r) => r.name))];
  const advice = uncovered.length
    ? hint(
        `Rooms with no proxy of their own: ${escape(uncovered.join(", "))}. That's normal. Bermuda names the nearest proxy's room instead, so add one where that matters.`
      )
    : "";
  return intro + rows(list) + bare + advice;
};

const deviceDetail = (d, ctx) =>
  ({
    present: ctx.area(d.area_id) ? `In ${ctx.area(d.area_id)}` : "Not in a room right now",
    sensor_off: "Its Area sensor is turned off",
    missing: "Not seen yet",
    waiting: "Waiting for Bermuda",
  })[d.status];

/** Bermuda's sensors take a moment to come back after it starts. */
const startingHint = (data) =>
  data.bermuda.state === "ready" && (!data.devices.length || data.devices.some((d) => d.status === "missing"))
    ? hint(
        "Just after Bermuda starts, devices can take a minute to appear: press Check again. One that stays unseen is no longer listed by Bermuda."
      )
    : "";

/** How to choose in Bermuda's own pages, when it can't be done here. */
const byHand = (ctx) =>
  para("To choose devices, open Bermuda, press <strong>Configure</strong>, then <strong>Select Devices</strong>.") +
  haLink(ctx, BERMUDA_PAGE, "Open Bermuda");

const notice = (ctx) => (ctx.notice ? `<ha-alert alert-type="info" role="status">${escape(ctx.notice)}</ha-alert>` : "");

const devicesStep = (data, ctx) => {
  if (data.bermuda.state !== "ready" && !data.devices.length) return para("Finish the Bermuda step first.");
  if (data.steps.devices === "blocked" && data.bermuda.state === "ready") {
    return para("Add a Bluetooth proxy first: without one, Bermuda hears nothing to choose from.");
  }
  if (ctx.chooser && ctx.find && ctx.found) return notice(ctx) + findHtml(ctx.find, ctx.chooser, ctx.choices, ctx.found, ctx);
  if (ctx.chooser) {
    const view = { filter: ctx.filter, all: ctx.all, sort: ctx.sort, opened: ctx.opened };
    const found = ctx.found && list.foundHtml(ctx.chooser, ctx.choices, ctx.found, view, ctx);
    return notice(ctx) + actions.chooserHtml(ctx.chooser, ctx.choices, ctx.filter, found, list.HELP, found ? list.sortHtml(ctx.sort) + findButton : "");
  }
  const renaming = (d) => ctx.renaming?.id === d.device_id;
  const link = (d) =>
    d.status === "sensor_off"
      ? haLink(ctx, devicePage(d.device_id), "Open its page")
      : `<ha-button appearance="plain" data-rename="${escape(d.device_id)}" data-key="rename-${escape(d.device_id)}" aria-label="${escape(`Rename ${d.name || "Unknown device"}`)}">Rename</ha-button>`;
  const followed = data.devices.map((d) => ({
    html: renaming(d) ? renameRow(d, ctx.renaming.text) : undefined,
    name: d.name || "Unknown device",
    detail: deviceDetail(d, ctx),
    link: d.status === "missing" ? "" : link(d),
  }));
  let choose = byHand(ctx);
  if (data.bermuda.state === "ready" && !ctx.chooserFailed) {
    choose = `<ha-button data-choose data-key="choose">Choose devices</ha-button>`;
  } else if (ctx.chooserFailed) {
    choose = para(`Choosing here didn't work: ${escape(ctx.chooserFailed)}`) + choose;
  }
  // Just after a save the notice says it: an empty list would seem to deny it.
  const lead = data.devices.length ? "Bermuda follows these:" : ctx.notice ? "" : "Bermuda isn't following anything yet.";
  return (
    notice(ctx) +
    (lead ? para(lead) : "") +
    rows(followed) +
    (ctx.notice ? "" : startingHint(data)) +
    choose +
    hint(escape(list.HELP))
  );
};

const peopleStep = (data, ctx) => {
  if (!data.devices.length) {
    return para("There's nothing to tick yet: Bermuda has to follow a device first.") + startingHint(data);
  }
  const checks = data.devices.map((d) => {
    const who = d.people.map(ctx.name).join(", ") || "No person linked";
    return `<label class="check carried"><input type="checkbox" data-carried="${escape(d.device_id)}" data-key="tick-${escape(d.device_id)}"${ctx.ticks.includes(d.device_id) ? " checked" : ""}>
      <span>${escape(d.name || "Unknown device")} <small class="hint">${escape(`${who} · ${deviceDetail(d, ctx)}`)}</small></span></label>`;
  });
  const unlinked = data.devices.some((d) => !d.people.length)
    ? hint(`To show whose a device is, add its tracker to that person. ${haLink(ctx, "/config/person", "Open People")}`)
    : "";
  // Only where they'd be used: with too few proxies placed they show nothing.
  const distances = data.distances.receivers.length
    ? `<label class="check carried also"><input type="checkbox" data-with-distances data-key="with-distances"${ctx.withDistances ? " checked" : ""}>
      <span>Also turn on their distance sensors <small class="hint">To show roughly where in a room they are. Any you turned off yourself stay off.</small></span></label>`
    : "";
  return (
    para("Tick what people carry. A phone isn't a person: it stays on the desk when you go out. Leave out pets and appliances.") +
    checks.join("") +
    distances +
    startingHint(data) +
    unlinked
  );
};

const PLACEMENT_WHY = "Only needed to show roughly <em>where in a room</em> someone is. Knowing which room works without it.";

const placementStep = (data, ctx) => {
  // What the save just before did, if it turned sensors on.
  const why = notice(ctx) + para(PLACEMENT_WHY);
  const { source } = data.plan;
  if (source === "none") {
    return (
      why +
      para("There's no floor plan yet. We recommend <strong>NextFloor</strong>, a free floor plan editor that this page draws live.") +
      webLink(`${DOCS}#nextfloor-or-neonplan-3d`, "How to use NextFloor") +
      para("Or place your proxies now, on this page's own layout of your rooms.") +
      `<ha-button appearance="plain" data-place data-key="place">Place devices</ha-button>`
    );
  }
  if (!data.receivers.length) return why + para("Add a Bluetooth proxy first.");
  const done = data.steps.placement === "done";
  const list = data.receivers.map((r) => ({
    name: r.name,
    detail:
      r.problem ??
      (!r.on_plan
        ? done ? "Not placed (optional)" : "Not placed yet"
        : r.known_from.includes("bermuda") ? "On the plan" : "On the plan · doesn't count until Bermuda knows it"),
  }));
  const goal = done ? "Enough proxies are placed. Any others are optional." : "At least three on one floor are needed.";
  let where;
  if (source === "nextfloor") {
    where =
      para(
        `In <strong>NextFloor</strong>, put each proxy where it really is: add its device, or a Bluetooth proxy model from the free ${webLink(PACK, "sensor pack")}. For a model, pick the proxy's status entity yourself under <strong>State from</strong>. Then press Check again.`
      ) + para(goal);
  } else if (source === "neonplan") {
    where =
      para(`In <strong>NeonPlan 3D</strong>, put each proxy where it really is, then press Check again. ${goal}`) +
      webLink(`${DOCS}#nextfloor-or-neonplan-3d`, "About plans from other tools");
  } else {
    where =
      para(done ? goal : `Put each proxy where it really is. ${goal}`) + `<ha-button data-place data-key="place">Place devices</ha-button>`;
  }
  return why + rows(list) + where;
};

const distancesStep = (data, ctx) => {
  const why = para("Bermuda leaves its <strong>Distance to</strong> sensors off. Turning them on shows roughly where in a room a carried device is.");
  if (data.steps.distances === "blocked") {
    const first =
      data.bermuda.state !== "ready"
        ? "Finish the Bermuda step first."
        : !data.devices.some((d) => d.ticked)
          ? "Tick a carried device first, under People."
          : !data.devices.some((d) => d.ticked && d.status !== "missing")
          ? "Your carried devices aren't seen yet. Press Check again in a minute."
          : "Place at least three proxies on one floor first, under Placement.";
    return why + para(first);
  }
  const name = (id) => data.devices.find((d) => d.device_id === id)?.name || "Unknown device";
  const list = data.distances.devices.map((d) => {
    const names = (by) => d.off.filter((s) => by(s.disabled_by)).map((s) => s.name);
    const ours = names((by) => by === "integration");
    const hand = names((by) => by === "user");
    const other = names((by) => by !== "integration" && by !== "user");
    const detail = [
      ours.length ? `Off: ${ours.join(", ")}` : "",
      hand.length ? `Turned off by hand, so left alone: ${hand.join(", ")}` : "",
      other.length ? `Off with their device or Bermuda: ${other.join(", ")}` : "",
    ].filter(Boolean);
    if (detail.length) {
      return { name: name(d.device_id), detail: detail.join(". "), link: haLink(ctx, devicePage(d.device_id), "Open its page") };
    }
    // Three receivers give a position; Bermuda makes a sensor for each it hears.
    return { name: name(d.device_id), detail: d.found >= 3 ? "All on" : "Bermuda hasn't made them yet. Check again in a minute." };
  });
  const ready = actions.enableable(data).length;
  const button = ready
    ? para(`This turns on the ${ready === 1 ? "sensor" : `${ready} sensors`} listed as off above, and nothing else.`) +
      `<ha-button data-enable data-key="enable">Turn on ${ready === 1 ? "1 sensor" : `${ready} sensors`}</ha-button>`
    : "";
  return why + notice(ctx) + rows(list) + button;
};

const BODIES = {
  walk: walkHtml,
  bermuda: bermudaStep,
  receivers: receiversStep,
  devices: devicesStep,
  people: peopleStep,
  placement: placementStep,
  distances: distancesStep,
};

/**
 * One step's markup. `ctx` gives names (`area(id)`, `name(entityId)`), the
 * ticks as edited, whether this is the companion app and, for the walk test,
 * the walk and the time now.
 */
export const stepHtml = (key, data, ctx) => {
  const step = STEPS.find((s) => s.key === key);
  const ready =
    roomsReady(data.steps) && ((step.optional && !step.anytime) || key === "people")
      ? `<ha-alert alert-type="success">Room detection is set up. The rest are optional extras.</ha-alert>`
      : "";
  return `<h3>${escape(step.title)}${step.optional ? ` <span class="hint">Optional</span>` : ""}</h3>${ready}${BODIES[key](data, ctx)}`;
};

/** The list of steps and their state. */
export const listHtml = (steps, current) =>
  STEPS.map((step, i) => {
    const state = STATES[steps[step.key]] ?? STATES.todo;
    const about = [state.text, step.optional ? "optional" : ""].filter(Boolean).join(", ");
    return `<li><button type="button" class="step ${escape(steps[step.key])}" data-step="${i}" data-key="step-${i}"
      title="${escape(`${step.title}: ${about}`)}" aria-label="${escape(`${i + 1}. ${step.title}: ${about}`)}"${i === current ? ' aria-current="step"' : ""}>
      <ha-icon icon="${state.icon}"></ha-icon><span class="words">${escape(step.title)}<small>${escape(about)}</small></span></button></li>`;
  }).join("");

const sameSet = (a, b) => a.length === b.length && a.every((x) => b.includes(x));

const css = `
/* Over the floor plan's bar and docked dialog (z-index 30), on a phone too. */
:host { z-index: 31; }
.sheet { width: min(760px, calc(100vw - 32px)); height: min(620px, calc(100vh - 32px)); }
header { display: flex; align-items: center; justify-content: space-between; gap: var(--ha-space-2, 8px); padding: var(--ha-space-3, 12px) var(--ha-space-3, 12px) var(--ha-space-2, 8px) var(--ha-space-6, 24px); }
header h2 { padding: 0; }
.close, .step { font: inherit; color: inherit; background: none; border: 0; cursor: pointer; border-radius: var(--ha-border-radius-md, 8px); }
.close { width: 44px; height: 44px; flex: none; }
.columns { flex: 1; min-height: 0; display: grid; grid-template-columns: 210px minmax(0, 1fr); border-block: 1px solid var(--divider-color, #0000001f); }
ol { list-style: none; margin: 0; padding: var(--ha-space-2, 8px); border-inline-end: 1px solid var(--divider-color, #0000001f); overflow: auto; }
.step { display: flex; align-items: center; gap: var(--ha-space-3, 12px); width: 100%; min-height: 48px; padding: var(--ha-space-1, 4px) var(--ha-space-2, 8px); text-align: start; }
.step ha-icon { flex: none; color: var(--secondary-text-color, #5e5e5e); }
.step.done ha-icon { color: var(--success-color, #43a047); }
.step small { display: block; color: var(--secondary-text-color, #5e5e5e); font-size: var(--ha-font-size-s, 12px); }
.step[aria-current] { background: color-mix(in srgb, var(--primary-color, #009ac7) 14%, transparent); font-weight: var(--ha-font-weight-medium, 500); }
@media (hover: hover) { .step:hover, .close:hover { background: var(--secondary-background-color, #e5e5e5); } }
.close:focus-visible { outline: 2px solid var(--primary-color, #009ac7); }
.body { padding-block: var(--ha-space-4, 16px); line-height: 1.5; overflow-wrap: anywhere; }
.body:focus { outline: none; }
.body h3 { margin: 0 0 var(--ha-space-3, 12px); }
.body h3 .hint { display: inline; margin-inline-start: var(--ha-space-2, 8px); font-weight: var(--ha-font-weight-normal, 400); }
.body p { margin: 0 0 var(--ha-space-3, 12px); }
.body p.hint { font-size: var(--ha-font-size-m, 14px); }
.body ha-alert { display: block; margin-block-end: var(--ha-space-3, 12px); }
.body > .link { display: inline-flex; align-items: center; min-height: 44px; margin-block-end: var(--ha-space-2, 8px); }
.body > ha-button { display: block; width: fit-content; margin-block-end: var(--ha-space-3, 12px); }
a { color: var(--primary-color, #009ac7); }
.rows { list-style: none; margin: 0 0 var(--ha-space-3, 12px); padding: 0; }
.rows li { display: flex; align-items: center; justify-content: space-between; gap: var(--ha-space-3, 12px); min-height: 44px; border-block-end: 1px solid var(--divider-color, #0000001f); }
.rows .hint { display: block; }
.rows .link { flex: none; display: inline-flex; align-items: center; min-height: 44px; }
.check.carried { margin: 0; }
.check.carried input { width: 20px; height: 20px; }
.check[hidden] { display: none; }
.check.found { align-items: flex-start; padding-block: 3px; margin: 0; line-height: 1.3; border-block-end: 1px solid var(--divider-color, #0000001f); }
.check.found input { flex: none; margin-block-start: 1px; }
.found .about { flex: 1; min-width: 0; }
.found .top { display: flex; align-items: baseline; justify-content: space-between; gap: var(--ha-space-3, 12px); }
.found .name { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: var(--ha-font-weight-medium, 500); }
.found .signal { flex: none; white-space: nowrap; font-size: var(--ha-font-size-s, 12px); }
.found .sub { display: block; font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color, #5e5e5e); }
.found .address { margin-inline-start: var(--ha-space-1, 4px); font-size: 11px; font-family: var(--ha-font-family-code, monospace); }
.chip { display: inline-block; padding-inline: 6px; border: 1px solid; border-radius: 999px; line-height: 16px; }
.signal[data-level="strong"] .chip { border-color: var(--success-color, #43a047); background: color-mix(in srgb, var(--success-color, #43a047) 22%, transparent); }
.signal[data-level="fair"] .chip { border-color: var(--warning-color, #ffa600); background: color-mix(in srgb, var(--warning-color, #ffa600) 22%, transparent); }
.signal[data-level="weak"] .chip { border-color: var(--error-color, #db4437); background: color-mix(in srgb, var(--error-color, #db4437) 22%, transparent); }
.body h4 { margin: var(--ha-space-2, 8px) 0 0; }
.choose-bar select { flex: none; width: auto; height: 44px; box-sizing: border-box; font: inherit; color: inherit; background: var(--card-background-color, #fff); padding-inline: var(--ha-space-2, 8px); border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
/* Room for the choices, at a size that doesn't follow what's in them. */
@media (min-width: 601px) {
  .sheet[data-choosing] { width: min(1000px, calc(100vw - 32px)); height: 90vh; }
  [data-choosing] .body { padding-block: var(--ha-space-2, 8px); }
  /* The bar sticks at the body's padding, or its top is cut off. */
  [data-choosing] .choose-bar { top: calc(-1 * var(--ha-space-2, 8px)); }
  [data-choosing] .body h3, [data-choosing] .body h3 ~ p { margin-block-end: var(--ha-space-1, 4px); }
}
.body summary { min-height: 44px; display: flex; align-items: center; gap: var(--ha-space-2, 8px); cursor: pointer; }
.body summary::before { content: "▸"; }
details[open] > summary::before { content: "▾"; }
.body section > ha-button, .body [data-more] { display: block; width: fit-content; }
.check.carried { min-height: 44px; align-items: center; }
.choose-bar { position: sticky; top: calc(-1 * var(--ha-space-4, 16px)); z-index: 1; display: flex; flex-wrap: wrap; align-items: center; gap: var(--ha-space-2, 8px); padding-block: var(--ha-space-2, 8px); background: var(--card-background-color, #fff); }
.found[hidden] + .naming { display: none; }
.also { margin-block-start: var(--ha-space-2, 8px); padding-block-start: var(--ha-space-2, 8px); border-block-start: 1px solid var(--divider-color, #0000001f); }
.naming { padding-block: var(--ha-space-1, 4px) var(--ha-space-2, 8px); padding-inline-start: 32px; }
.renaming { flex: 1; min-width: 0; }
.naming input, .renaming input { width: min(360px, 100%); height: 44px; box-sizing: border-box; font: inherit; color: inherit; background: none; padding-inline: var(--ha-space-3, 12px); border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
.say { position: absolute; width: 1px; height: 1px; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
.find-actions { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); margin-block-start: var(--ha-space-3, 12px); }
.walk-who { display: flex; flex-wrap: wrap; gap: var(--ha-space-2, 8px); margin-block-end: var(--ha-space-3, 12px); }
.walk-who button { min-height: 44px; padding-inline: var(--ha-space-4, 16px); font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
.walk-who button[aria-pressed="true"] { border-color: var(--primary-color, #009ac7); background: color-mix(in srgb, var(--primary-color, #009ac7) 14%, transparent); }
.body p.walk-room { margin: 0; font-size: 40px; line-height: 1.2; font-weight: var(--ha-font-weight-bold, 700); }
.body p.walk-for { font-size: 24px; min-height: 1.5em; }
.choose-bar input { flex: 1 1 160px; min-width: 0; height: 44px; box-sizing: border-box; font: inherit; color: inherit; background: none; padding-inline: var(--ha-space-3, 12px); border: 1px solid var(--divider-color, #0000001f); border-radius: var(--ha-border-radius-md, 8px); }
.actions { align-items: center; padding-block: var(--ha-space-3, 12px); padding-inline: var(--ha-space-4, 16px); }
.actions [data-refresh] { margin-inline-end: auto; }
ha-button { --ha-button-height: 44px; }
.naming-now:not([hidden]) { margin: 0; padding-block: var(--ha-space-2, 8px); padding-inline: var(--ha-space-4, 16px); border-block-start: 1px solid var(--divider-color, #0000001f); }
.error:not([hidden]) { margin: 0; padding-block: var(--ha-space-2, 8px); }
@media (max-width: 600px) {
  .sheet { width: 100vw; height: 100vh; height: 100dvh; max-height: none; border-radius: 0; padding-block: env(safe-area-inset-top) env(safe-area-inset-bottom); }
  header { padding-inline-start: var(--ha-space-4, 16px); }
  .columns { grid-template-columns: minmax(0, 1fr); grid-template-rows: auto minmax(0, 1fr); }
  ol { display: flex; justify-content: space-between; border-inline-end: 0; border-block-end: 1px solid var(--divider-color, #0000001f); overflow: visible; }
  .step { justify-content: center; flex: 0 1 48px; min-width: 0; }
  .step .words { display: none; }
  .found .top { flex-direction: column; align-items: flex-start; gap: 0; }
  .found .name, .found .signal { white-space: normal; }
  .body { padding-inline: var(--ha-space-4, 16px); }
  .actions { padding-inline: var(--ha-space-2, 8px); gap: var(--ha-space-1, 4px); }
}
`;
const guideStyle = sheet(css);

/** Home Assistant's button can't take focus until it has drawn itself. */
const focusOn = (node) => {
  if (node?.updateComplete) node.updateComplete.then(() => node.focus());
  else node?.focus();
};

class BermudaGuide extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.adoptedStyleSheets = [sheetStyle, guideStyle];
    this.shadowRoot.innerHTML = `
      <div class="backdrop" data-close></div>
      <div class="sheet" role="dialog" aria-modal="true" aria-labelledby="guide-title" tabindex="-1">
        <header><h2 id="guide-title">Set up Bermuda</h2>
          <button type="button" class="close" data-close aria-label="Close"><ha-icon icon="mdi:close"></ha-icon></button></header>
        <div class="columns"><ol aria-label="Steps"></ol><div class="body" tabindex="-1"><ha-spinner></ha-spinner></div></div>
        <p class="naming-now" role="status" hidden></p>
        <p class="error" role="alert" hidden></p>
        <p class="say" role="status"></p>
        <div class="actions">
          <ha-button appearance="plain" data-refresh>Check again</ha-button>
          <ha-button appearance="plain" data-back disabled>Back</ha-button>
          <ha-button data-next disabled>Next</ha-button>
        </div>
      </div>`;
    this.shadowRoot.addEventListener("click", (e) => this._onClick(e));
    this.shadowRoot.addEventListener("change", (e) => this._onChange(e));
    this.shadowRoot.addEventListener("input", (e) => this._onFilter(e));
    this.addEventListener("keydown", (e) => {
      // These keys also end the composing of a Japanese or Chinese word.
      if (e.isComposing) return;
      const on = this.shadowRoot.activeElement?.dataset;
      if (e.key === "Enter" && this._renaming && !this._busy && on?.key === "rename-text") return this._saveRename();
      if (e.key !== "Escape") return;
      // Escape leaves a name's box first, then the guide.
      if (this._renaming) return this._busy ? undefined : this._rename();
      if (on?.naming !== undefined) return this._focus(".body");
      this._emit("setup-close");
    });
    // Not under a name being typed: Save reads it again.
    this._onFocus = () => (this._renaming ? undefined : this.refresh());
    this._onShown = () => {
      if (globalThis.document.hidden) return this._unwatch();
      // The device may have moved meanwhile: listen from away afresh.
      if (this._find?.stage === "away") this._find = startFind();
      this._watch();
    };
    this._choices = [];
    /** Whether People's save turns on the distance sensors too. */
    this._withDistances = true;
    /** Names for what was just ticked: `{name, typed}` by choice. */
    this._names = new Map();
    this._filter = "";
    this._sort = "";
    // Counts the times the chooser was left, to drop a late reply.
    this._left = 0;
  }

  connectedCallback() {
    globalThis.addEventListener?.("focus", this._onFocus);
    globalThis.document?.addEventListener("visibilitychange", this._onShown);
    this._unwatchNaming = watchNaming(() => {
      this._sayNaming();
      // It may be listed, or named, now.
      this.refresh();
    });
    this._sayNaming();
    // Put back on the page: what leaving it dropped is drawn afresh.
    if (this._data) this._render();
  }

  _sayNaming() {
    const node = this.shadowRoot.querySelector(".naming-now");
    node.textContent = namingSays();
    node.hidden = !node.textContent;
  }

  /** The page passes states on: what the walk test reads. */
  set hass(hass) {
    this._hass = hass;
    this._paintWalk();
  }

  disconnectedCallback() {
    this._unwatchNaming?.();
    namingSeen();
    this._stopWalk();
    globalThis.removeEventListener?.("focus", this._onFocus);
    globalThis.document?.removeEventListener("visibilitychange", this._onShown);
    this._drop();
  }

  /** Leave the chooser, aborting its flow. */
  _drop() {
    this._left++;
    if (this._chooser) actions.abortFlow(this._hass, this._chooser.flowId);
    this._chooser = null;
    this._unwatch();
    this._found = null;
    this._find = null;
    this._filter = "";
    this._all = false;
    this._error("");
  }

  /** Read the signals again shortly, while the choices are on screen. */
  _watch() {
    if (this._poll || this._reading || !this._chooser || !this._found || globalThis.document?.hidden) return;
    const poll = (this._poll = setTimeout(async () => {
      // One read at a time, even if the page is hidden and shown during it.
      this._reading = true;
      const found = await list.fetchDevices(this._hass);
      this._reading = false;
      // Not for a list that stopped asking while it was read.
      if (this._poll === poll) {
        this._poll = null;
        if (found) {
          this._found = found;
          if (this._find && takeReading(this._find, found)) this._render();
          else list.paint(this.shadowRoot, found, this._context());
        }
      }
      this._watch();
    }, this._find ? FIND_MS : POLL_MS));
  }

  _unwatch() {
    clearTimeout(this._poll);
    this._poll = null;
  }

  /**
   * "Check again" with the choices open: ask Bermuda and Bluetooth again and
   * put the rows in order afresh, keeping what is ticked and searched for.
   */
  async _recheck() {
    const left = this._left;
    this._busy = true;
    this._error("");
    let why = "";
    const [next, found] = await Promise.all([
      actions.openChooser(this._hass, this._data.bermuda.entry_id).catch((err) => {
        why = actions.reason(err);
        return null;
      }),
      list.fetchDevices(this._hass),
    ]);
    this._busy = false;
    if (left !== this._left) return next && actions.abortFlow(this._hass, next.flowId);
    this._notice = "";
    if (next) {
      const kept = this._choices.filter((v) => next.options.some((o) => o.value === v));
      const gone = this._choices.filter((v) => !kept.includes(v));
      if (gone.length) this._notice = this._goneText(gone);
      actions.abortFlow(this._hass, this._chooser.flowId);
      this._chooser = next;
      this._choices = kept;
      if (!found) this._error("Couldn't read the signals again. These are the last ones.");
    } else {
      this._error(`Couldn't check again (${why}). Your ticks are kept.`);
    }
    if (found) this._found = found;
    this._unwatch();
    this._render();
  }

  /** Name the ticked devices Bermuda stopped offering. */
  _goneText(gone) {
    const rows = list.joinRows(this._chooser, this._choices, this._found, this._context());
    const names = gone.map((v) => rows.find((r) => r.value === v)?.title || v);
    return `Bermuda no longer offers ${names.join(", ")}, so ${gone.length === 1 ? "it isn't" : "they aren't"} ticked now.`;
  }

  focusDialog() {
    this.shadowRoot.querySelector(".sheet").focus();
  }

  /** Load and show `step`, by its key, or else the first unfinished one. */
  open(hass, step) {
    this._hass = hass;
    const at = STEPS.findIndex((s) => s.key === step);
    if (at >= 0) this._current = at;
    return this.refresh();
  }

  /** Read the state again, keeping the step on screen and any unsaved ticks. */
  async refresh() {
    // A new reading would redraw the choices under the person's hand.
    if (!this._hass || this._busy || this._chooser) return;
    this._busy = true;
    try {
      const data = await this._call({ type: SETUP });
      // Closed meanwhile: drawing the walk test now would start a timer nothing stops.
      if (this.isConnected === false) return;
      const dirty = this._dirty();
      this._data = data;
      this._current ??= firstUnfinished(data.steps);
      if (!dirty) this._ticks = data.devices.filter((d) => d.ticked).map((d) => d.device_id);
      this._error("");
      this._render();
    } catch (err) {
      this._error(errorText(err));
      if (!this._data) this.shadowRoot.querySelector(".body").textContent = "";
    } finally {
      this._busy = false;
    }
  }

  /** A save reloads the integration, which leaves it not loaded for a moment. */
  async _call(message, wait = 1500) {
    for (let tries = 0; ; tries++) {
      try {
        return await this._hass.callWS(message);
      } catch (err) {
        if (err?.code !== "not_loaded" || tries >= 10) throw err;
        await new Promise((resolve) => setTimeout(resolve, wait));
      }
    }
  }

  async _choose() {
    const left = this._left;
    const button = this.shadowRoot.querySelector("[data-choose]");
    this._busy = true;
    button?.setAttribute("disabled", "");
    this._notice = "";
    this._renaming = null;
    try {
      const reading = list.fetchDevices(this._hass);
      const chooser = await actions.openChooser(this._hass, this._data.bermuda.entry_id);
      const found = await reading;
      // Closed or moved on while it loaded.
      if (left !== this._left) return actions.abortFlow(this._hass, chooser.flowId);
      this._found = found;
      this._chooser = chooser;
      this._sort = "";
      this._choices = [...chooser.chosen];
      this._names = new Map();
    } catch (err) {
      this._chooserFailed = actions.reason(err);
    } finally {
      this._busy = false;
    }
    if (left !== this._left) return;
    this._render();
    if (this._chooser) this._focus("[data-filter]");
  }

  /** Save the choice. True once the chooser is gone and saved. */
  async _saveChoices() {
    const chooser = this._chooser;
    if (sameSet(chooser.chosen, this._choices)) {
      const refused = await this._nameFollowed(chooser);
      this._error(refused);
      if (refused) return false;
      this._nameNew(chooser);
      this._drop();
      return true;
    }
    this._busy = true;
    let saved = true;
    try {
      await actions.saveChooser(this._hass, chooser, this._choices);
      this._notice = "Saved. Bermuda is restarting; new devices take up to a minute to appear. Then press Check again.";
      // After the choice, which closing the guide meanwhile would lose. One
      // refused is tried again with the new ones, which says so if it fails.
      await this._nameFollowed(chooser);
      this._nameNew(chooser);
    } catch (err) {
      saved = false;
      this._chooserFailed = `Couldn't save (${actions.reason(err)}). Press Check again to see what Bermuda follows.`;
    } finally {
      this._busy = false;
    }
    // The flow is over either way.
    this._chooser = null;
    this._find = null;
    this._unwatch();
    this._filter = "";
    this._all = false;
    return saved;
  }

  /** Name what Bermuda follows already, which needs no waiting. "" or what went wrong. */
  async _nameFollowed(chooser) {
    this._busy = true;
    try {
      for (const [value, { name, typed }] of [...this._names]) {
        const device = this._data.devices.find((d) => d.address === value.toLowerCase());
        const wanted = name.trim();
        if (!device || !typed || !wanted || !chooser.chosen.includes(value) || !this._choices.includes(value)) continue;
        if (wanted !== device.name) await nameDevice(this._hass, device.device_id, wanted);
        device.name = wanted;
        // Done, and still in its box if another is refused.
        this._names.set(value, { name: wanted, typed: false });
      }
      return "";
    } catch (err) {
      return `Couldn't rename it (${errorText(err)}).`;
    } finally {
      this._busy = false;
    }
  }

  /** Give the devices their names, even if the guide is closed meanwhile. */
  _nameNew(chooser) {
    const names = new Map(
      [...this._names]
        .map(([value, { name, typed }]) => [value, { name: name.trim(), typed }])
        .filter(([value, { name, typed }]) => name && this._choices.includes(value) && (typed || !chooser.chosen.includes(value)))
        .map(([value, wanted]) => [value.toLowerCase(), wanted])
    );
    const followed = this._choices.map((value) => value.toLowerCase());
    nameWhenThere(this._hass, () => this._hass.callWS({ type: SETUP }), names, followed);
  }

  async _enable() {
    const listed = actions.enableable(this._data);
    const left = this._left;
    this._busy = true;
    this.shadowRoot.querySelector("[data-enable]")?.setAttribute("disabled", "");
    try {
      const now = await this._call({ type: SETUP });
      const result = await actions.enableSensors(this._hass, listed, now);
      if (left === this._left) this._notice = actions.enabledText(result);
    } catch (err) {
      this._error(errorText(err));
    } finally {
      this._busy = false;
    }
    await this.refresh();
  }

  /** Open the box in the row, or shut it again. */
  _rename(id) {
    const device = this._data.devices.find((d) => d.device_id === id);
    const from = this._renaming?.id;
    this._renaming = device ? { id, text: device.name || "" } : null;
    this._notice = "";
    this._render();
    if (!device) return this._focus(`[data-rename="${CSS.escape(from)}"]`);
    this._focus("[data-rename-text]");
    this.shadowRoot.querySelector("[data-rename-text]").select?.();
  }

  async _saveRename() {
    const { id, text } = this._renaming;
    const name = text.trim();
    const device = this._data.devices.find((d) => d.device_id === id);
    // Nothing typed isn't a name, and Home Assistant would go back to its own.
    if (!name || name === device?.name) return this._rename();
    this._busy = true;
    this._error("");
    try {
      await nameDevice(this._hass, id, name);
      this._renaming = null;
      this._notice = `Renamed to ${name}.`;
      // Shown even if reading it back fails.
      if (device) device.name = name;
      this._render();
    } catch (err) {
      return this._error(`Couldn't rename it (${errorText(err)}).`);
    } finally {
      this._busy = false;
    }
    await this.refresh();
    this._focus(`[data-rename="${CSS.escape(id)}"]`);
  }

  _onFilter(event) {
    if (event.target.dataset?.renameText !== undefined && this._renaming) this._renaming.text = event.target.value;
    const naming = event.target.dataset?.naming;
    if (naming !== undefined) {
      this._names.set(naming, { name: event.target.value, typed: true });
      this._renderNext();
    }
    if (event.target.dataset?.filter === undefined) return;
    this._filter = event.target.value;
    if (this._found) return list.applyView(this.shadowRoot, { filter: this._filter, all: this._all });
    let any = false;
    for (const row of this.shadowRoot.querySelectorAll("[data-label]")) {
      row.hidden = !actions.matches(row.dataset.label, this._filter);
      any ||= !row.hidden;
    }
    list.sayNone(this.shadowRoot.querySelector("[data-none]"), any, true);
  }

  _dirty() {
    if (this._chooser) {
      const named = [...this._names].some(([value, { name, typed }]) => typed && name.trim() && this._choices.includes(value));
      return named || !sameSet(this._chooser.chosen, this._choices);
    }
    if (!this._data) return false;
    const saved = this._data.devices.filter((d) => d.ticked).map((d) => d.device_id);
    return !sameSet(saved, this._ticks);
  }

  /** Whether leaving this step has something to save, or sensors to turn on. */
  _pending() {
    return (
      this._dirty() ||
      Boolean(this._data && STEPS[this._current].key === "people" && this._withDistances && actions.enableable(this._data).length)
    );
  }

  /**
   * Save, then read it back, with the step inert until it's on screen so
   * nothing is edited only to be overwritten. `move` goes on a step, or
   * closes after the last one.
   */
  async _saveAndShow(save, move) {
    const body = this.shadowRoot.querySelector(".body");
    body.inert = true;
    try {
      if (!(await save())) return this._render();
      if (move?.last) {
        // Closed by hand while it saved, it has nothing left to close.
        if (this.isConnected) this._emit("setup-close");
        return;
      }
      if (move) {
        this._renaming = null;
        this._current += 1;
      }
      await this.refresh();
    } finally {
      body.inert = false;
      // Inert took the focus, and Escape with it.
      if (!this.shadowRoot.activeElement) body.focus();
    }
  }

  async _save() {
    this._busy = true;
    // What an earlier step said isn't about this save.
    this._notice = "";
    const wanted = STEPS[this._current].key === "people" && this._withDistances && this._ticks.length;
    try {
      if (this._dirty()) await this._call({ type: HOUSE_SAVE, carried_devices: this._ticks });
      // Saved: the next read is the truth.
      this._data = null;
      if (wanted) await this._turnOnNew();
      return true;
    } catch (err) {
      this._error(errorText(err));
      return false;
    } finally {
      this._busy = false;
    }
  }

  /**
   * Turn on the ticked devices' distance sensors with the save. The ticks are
   * saved by now, so a failure is only said: the Distance sensors step, and
   * the repair, still offer it.
   */
  async _turnOnNew() {
    try {
      const now = await this._call({ type: SETUP });
      const listed = actions.enableable(now);
      if (listed.length) this._notice = actions.enabledText(await actions.enableSensors(this._hass, listed, now));
    } catch (err) {
      this._notice = `Saved, but the distance sensors couldn't be turned on (${errorText(err)}). Try again under Distance sensors.`;
    }
  }

  _error(message) {
    const error = this.shadowRoot.querySelector(".error");
    error.textContent = message;
    error.hidden = !message;
  }

  /** Start or carry on the walk while its step is on screen. */
  _walkOn() {
    const devices = this._data.steps.walk === "blocked" ? [] : walkDevices(this._data);
    if (this._walk && !devices.some((d) => d.device_id === this._walk.device)) this._walk = null;
    if (!this._walk && devices.length === 1) this._walk = newWalk(devices[0].device_id);
    if (!this._walk) return;
    this._follow();
    // Only counts the seconds on screen: nothing is asked of the server.
    this._ticking ??= setInterval(() => this._paintWalk(), 1000);
  }

  _stopWalk() {
    clearInterval(this._ticking);
    this._ticking = undefined;
    this._walk = null;
  }

  _follow() {
    const device = this._data.devices.find((d) => d.device_id === this._walk.device);
    return follow(this._walk, this._hass.states[device?.area_sensor], Date.now());
  }

  /** Change only what moves, so focus stays put and only a new room is read out. */
  _paintWalk(cleared = false) {
    if (!this._walk) return;
    const changed = this._follow() || cleared;
    const now = walkNow(this._walk, this._data, this._context(), Date.now());
    const show = (selector, text) => {
      const node = this.shadowRoot.querySelector(selector);
      if (node && node.textContent !== text) node.textContent = text;
    };
    show(".walk-room", now.room);
    show(".walk-for", now.time);
    const log = this.shadowRoot.querySelector(".walk-log");
    if (changed && log) log.innerHTML = now.log;
  }

  _context() {
    const hass = this._hass;
    return {
      app: Boolean(hass.auth?.external),
      ticks: this._ticks,
      renaming: this._renaming,
      withDistances: this._withDistances,
      chooser: this._chooser,
      choices: this._choices,
      filter: this._filter,
      sort: this._sort,
      found: this._found,
      names: this._names,
      find: this._find,
      all: this._all,
      opened: this._opened,
      receiver: (id) => this._data.receivers.find((r) => r.device_id === id)?.name || "a proxy",
      chooserFailed: this._chooserFailed,
      notice: this._notice,
      walk: this._walk,
      now: Date.now(),
      area: (id) => (id ? (hass.areas?.[id]?.name ?? id) : ""),
      name: (id) => hass.states[id]?.attributes?.friendly_name || id,
    };
  }

  _render() {
    const root = this.shadowRoot;
    const key = STEPS[this._current].key;
    const body = root.querySelector(".body");
    const focused = root.activeElement?.dataset?.key;
    const { selectionStart: from, selectionEnd: to } = root.activeElement ?? {};
    const scroll = this._shown === key ? body.scrollTop : 0;
    this._shown = key;
    // Groups the person opened stay open through a redraw.
    this._opened = [...(root.querySelectorAll?.("details[open]:not([data-auto])") ?? [])].map((d) => d.dataset.sum);
    if (key === "walk") this._walkOn();
    else this._stopWalk();
    root.querySelector("ol").innerHTML = listHtml(this._data.steps, this._current);
    const html = stepHtml(key, this._data, this._context());
    body.innerHTML = html;
    // A followed device's name counts only while its box is there to see.
    for (const value of this._names.keys()) {
      if (this._chooser?.chosen.includes(value) && !html.includes(`data-naming="${escape(value)}"`)) this._names.delete(value);
    }
    const say = root.querySelector(".say");
    const words = findSays(this._find, this._chooser, this._choices, this._found, this._context());
    if (say.textContent !== words) say.textContent = words;
    root.querySelector(".sheet").toggleAttribute("data-choosing", Boolean(this._chooser));
    body.scrollTop = scroll;
    root.querySelector("[data-back]").toggleAttribute("disabled", this._current === 0);
    this._renderNext();
    const again = focused && root.querySelector(`[data-key="${focused}"]`);
    focusOn(again);
    // Not at the start of a name being typed.
    if (from != null && again?.setSelectionRange) again.setSelectionRange(from, to);
    // A control that went away takes focus with it, and Escape with that. One
    // still to draw itself takes it back from the body when it has.
    if (!root.activeElement) body.focus();
    if (this._chooser) this._watch();
    else this._unwatch();
  }

  /** Open, start or leave the finder; its readings begin afresh. */
  _showFind(find, focus) {
    this._find = find;
    this._unwatch();
    this._render();
    this._focus(focus);
  }

  _focus(selector) {
    focusOn(this.shadowRoot.querySelector(selector));
  }

  _renderNext() {
    const next = this.shadowRoot.querySelector("[data-next]");
    next.removeAttribute("disabled");
    const last = this._current === STEPS.length - 1;
    next.textContent = this._pending() ? (last ? "Save and close" : "Save and next") : last ? "Done" : "Next";
  }

  _go(index) {
    this._drop();
    this._renaming = null;
    this._notice = "";
    this._current = index;
    this._render();
    // A screen reader starts the new step from its top.
    this.shadowRoot.querySelector(".body").focus();
  }

  _onChange(event) {
    if (event.target.dataset?.sort !== undefined) {
      this._sort = event.target.value;
      return this._render();
    }
    const choice = event.target.dataset?.choice;
    if (choice !== undefined) {
      this._choices = [...this._choices.filter((other) => other !== choice), ...(event.target.checked ? [choice] : [])];
      this._offerName(event.target, choice);
      this._renderNext();
      return;
    }
    if (event.target.dataset?.withDistances !== undefined) {
      this._withDistances = event.target.checked;
      return this._renderNext();
    }
    const id = event.target.dataset?.carried;
    if (!id) return;
    this._ticks = [...this._ticks.filter((other) => other !== id), ...(event.target.checked ? [id] : [])];
    this._renderNext();
  }

  /** Show or take away the box for a new device's name, moving nothing else. */
  _offerName(box, choice) {
    this._names.delete(choice);
    const row = box.closest?.(".found");
    if (!row) return;
    if (row.nextElementSibling?.classList.contains("naming")) row.nextElementSibling.remove();
    const followed = this._chooser.chosen.includes(choice);
    if (!box.checked || (followed && !this._find)) return;
    const name = followed ? "" : firstName(this._found.get(choice.toLowerCase()));
    if (name) this._names.set(choice, { name, typed: false });
    row.insertAdjacentHTML("afterend", nameField(choice, row.querySelector(".name").textContent, name));
  }

  async _onClick(event) {
    const t = event.target;
    const link = t.closest("a[data-navigate]");
    if (link) {
      // The companion app has no tabs: go there as Home Assistant does.
      event.preventDefault();
      history.pushState(null, "", link.getAttribute("href"));
      globalThis.dispatchEvent(new CustomEvent("location-changed", { detail: { replace: false } }));
      return;
    }
    if (t.closest("[data-close]")) return this._emit("setup-close");
    if (!this._data || this._busy) return t.closest("[data-refresh]") ? this.refresh() : undefined;
    if (t.closest("[data-refresh]")) {
      if (this._chooser && this._found) return this._recheck();
      this._drop();
      this._notice = "";
      this._chooserFailed = "";
      return this.refresh();
    }
    if (t.closest("[data-choose]")) return this._choose();
    if (t.closest("[data-find]")) return this._showFind(newFind(), "[data-find-start]");
    if (t.closest("[data-find-start]")) return this._showFind(startFind(), "[data-find-start]");
    if (t.closest("[data-find-back]")) return this._showFind(null, "[data-find]");
    if (t.closest("[data-more]")) {
      this._all = !this._all;
      return list.applyView(this.shadowRoot, { filter: this._filter, all: this._all });
    }
    if (t.closest("[data-cancel]")) {
      this._drop();
      this._render();
      return this._focus("[data-choose]");
    }
    if (t.closest("[data-save]")) {
      return this._saveAndShow(() => this._saveChoices());
    }
    if (t.closest("[data-enable]")) return this._enable();
    const rename = t.closest("[data-rename]");
    if (rename) return this._rename(rename.dataset.rename);
    if (t.closest("[data-rename-save]")) return this._saveRename();
    if (t.closest("[data-rename-cancel]")) return this._rename();
    const walker = t.closest("[data-walk]");
    if (walker) {
      this._walk = newWalk(walker.dataset.walk);
      return this._render();
    }
    if (t.closest("[data-again]")) {
      this._walk.visits = [];
      return this._paintWalk(true);
    }
    if (t.closest("[data-place]")) return this._emit("setup-place");
    const step = t.closest("[data-step]");
    if (step) return this._go(Number(step.dataset.step));
    if (t.closest("[data-back]")) return this._go(Math.max(0, this._current - 1));
    if (!t.closest("[data-next]")) return;
    const last = this._current === STEPS.length - 1;
    if (this._chooser) return this._saveAndShow(() => this._saveChoices(), { last });
    if (this._pending()) return this._saveAndShow(() => this._save(), { last });
    if (last) return this._emit("setup-close");
    this._go(this._current + 1);
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail, bubbles: true, composed: true }));
  }
}

if (!customElements.get("aod-bermuda-guide")) {
  customElements.define("aod-bermuda-guide", BermudaGuide);
}
