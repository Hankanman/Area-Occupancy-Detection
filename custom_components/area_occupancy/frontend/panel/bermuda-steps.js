// What the Bermuda guide (bermuda-guide.js) says: its steps, the markup of each
// one and of the list of them, and where to open it. Markup only: the element
// draws it and answers its buttons, and nothing here knows about the element.

import * as actions from "./bermuda-actions.js";
import { findButton, findHtml } from "./bermuda-find.js";
import * as list from "./bermuda-list.js";
import { renameRow } from "./bermuda-names.js";
import { walkHtml } from "./bermuda-walk.js";
import { devicePage } from "./live-actions.js";
import { escape } from "./html.js";
import { plural } from "./format.js";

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
    ? para(`This turns on the ${ready === 1 ? "sensor" : plural(ready, "sensor")} listed as off above, and nothing else.`) +
      `<ha-button data-enable data-key="enable">Turn on ${plural(ready, "sensor")}</ha-button>`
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
