// The dialog a held device opens (#937): all its entities, beside its icon,
// each with its state and a control where one is safe and simple. It lives
// beside the plan element rather than in it, so a redraw of the plan leaves it,
// and in the browser's top layer, so no card can clip it.

import { callEntity, moreInfo, refusal } from "./live-actions.js";
import { actionFor, deviceEntries, domainOf, isDisabled, stateText, TAP_ACTIONS } from "./live-devices.js";
import { escape } from "./floor-plan-shared.js";
import { dropSheet, makeSheet, useSheets } from "./phone-sheet.js";
import { describe, kindInfo } from "./placement-edit.js";

const GAP = 8;
const WIDTH = 340;
/** Less height than this beside the icon, and it's better over it. */
const SMALLEST = 160;

const css = `
:host { position: fixed; inset: auto; margin: 0; padding: 0; box-sizing: border-box; display: flex; flex-direction: column;
  overflow: hidden; color: var(--primary-text-color); background: var(--card-background-color, #fff);
  border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-lg, 12px);
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.3); font-family: var(--ha-font-family-body, Roboto, Noto, sans-serif);
  font-size: var(--ha-font-size-m, 14px); line-height: var(--ha-line-height-normal, 1.6); z-index: 8; }
header { display: flex; align-items: center; gap: var(--ha-space-2, 8px);
  padding: var(--ha-space-2, 8px) var(--ha-space-2, 8px) var(--ha-space-2, 8px) var(--ha-space-4, 16px);
  border-block-end: 1px solid var(--divider-color); }
h2 { flex: 1; min-width: 0; margin: 0; font-size: var(--ha-font-size-l, 16px); font-weight: var(--ha-font-weight-medium, 500);
  overflow-wrap: anywhere; }
h3 { margin: var(--ha-space-3, 12px) 0 0; font-size: var(--ha-font-size-s, 12px); font-weight: var(--ha-font-weight-medium, 500);
  color: var(--secondary-text-color); }
.body { overflow-y: auto; overscroll-behavior: contain; padding: 0 var(--ha-space-2, 8px) var(--ha-space-2, 8px) var(--ha-space-4, 16px); }
p { margin: var(--ha-space-3, 12px) 0 var(--ha-space-2, 8px); }
ul { list-style: none; margin: 0; padding: 0; }
li { display: flex; align-items: center; gap: var(--ha-space-2, 8px); min-height: 48px; }
button { font: inherit; color: inherit; background: none; border: 0; border-radius: var(--ha-border-radius-sm, 4px);
  cursor: pointer; min-width: 40px; min-height: 40px; padding: 4px; }
button:focus-visible { outline: 2px solid var(--primary-color); outline-offset: -2px; }
.about { flex: 1; min-width: 0; display: flex; align-items: center; gap: var(--ha-space-3, 12px); text-align: start; }
.about ha-state-icon { flex: none; color: var(--state-icon-color, #44739e); }
.about > span { min-width: 0; display: flex; flex-direction: column; line-height: var(--ha-line-height-condensed, 1.2); }
.name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.state { font-size: var(--ha-font-size-s, 12px); color: var(--secondary-text-color); }
ha-switch { flex: none; margin-inline-end: var(--ha-space-2, 8px); }
[hidden] { display: none; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
ha-alert { display: block; margin-block-start: var(--ha-space-2, 8px); }
/* On a narrow screen the sheet is the box (#940): this only fills it. */
:host([data-sheet]) { position: static; min-height: 0; border: 0; border-radius: 0; box-shadow: none; background: none; }
:host([data-sheet]) header { padding-block-start: var(--ha-space-4, 16px); }
:host([data-sheet]) [data-close] { min-width: 44px; min-height: 44px; }
`;

/** The dialog that's open: one at a time. */
let open = null;

/**
 * Where to put a box of `size` beside `anchor` in a window of `view`: right,
 * left, below or above, the first it fits; otherwise the roomier of below and
 * above, shortened. Over the icon only when there's nowhere else.
 */
export function beside(anchor, size, view) {
  const clamp = (v, max) => Math.max(GAP, Math.min(v, max - GAP));
  // Wherever the icon is, the box stays in the window.
  const inside = (spot) => ({
    ...spot,
    left: clamp(spot.left, view.width - size.width),
    top: clamp(spot.top, view.height - Math.min(size.height, spot.maxHeight)),
  });
  const across = clamp(anchor.top - GAP, view.height - size.height);
  const along = clamp((anchor.left + anchor.right - size.width) / 2, view.width - size.width);
  const fit = view.height - 2 * GAP;
  if (size.height <= fit) {
    if (anchor.right + GAP + size.width <= view.width - GAP) return inside({ left: anchor.right + GAP, top: across, maxHeight: fit });
    if (anchor.left - GAP - size.width >= GAP) return inside({ left: anchor.left - GAP - size.width, top: across, maxHeight: fit });
  }
  const below = view.height - anchor.bottom - 2 * GAP;
  const above = anchor.top - 2 * GAP;
  const under = below >= size.height || below >= above;
  const space = under ? below : above;
  if (space < Math.min(SMALLEST, size.height)) return inside({ left: along, top: across, maxHeight: fit });
  const height = Math.min(size.height, space);
  return inside({ left: along, top: under ? anchor.bottom + GAP : anchor.top - GAP - height, maxHeight: space });
}

/** An entity's name without its device's, which heads the dialog. */
export function shortName(hass, entry, deviceName) {
  const full = String(hass.states[entry.entity_id]?.attributes?.friendly_name ?? entry.entity_id);
  return deviceName && full.startsWith(`${deviceName} `) ? full.slice(deviceName.length + 1) : full;
}

/** What the dialog shows: the heading, why there's nothing if so, and the rows. */
export function dialogModel(hass, placement) {
  const { name } = describe(placement);
  const gone = placement.orphaned || (placement.device_id && hass.devices && !hass.devices[placement.device_id]);
  const disabled = isDisabled(hass, placement);
  const entries = gone || disabled ? [] : deviceEntries(hass, placement);
  const message = gone
    ? "This device is no longer in Home Assistant."
    : disabled
      ? "This device is disabled in Home Assistant."
      : entries.length
        ? ""
        : "This device has no entities to show.";
  const deviceName = hass.devices?.[placement.device_id]?.name_by_user || hass.devices?.[placement.device_id]?.name || name;
  const rows = entries.map((entry) => ({
    id: entry.entity_id,
    name: shortName(hass, entry, deviceName),
    group: entry.entity_category ?? "",
  }));
  // What can be worked first.
  const rank = (row) => (TAP_ACTIONS[domainOf(row.id)] ? 0 : 1);
  const groups = [
    ["", ""],
    ["config", "Configuration"],
    ["diagnostic", "Diagnostic"],
  ]
    .map(([key, title]) => ({
      title,
      rows: rows.filter((r) => r.group === key).sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name)),
    }))
    .filter((g) => g.rows.length);
  return { name, kind: kindInfo(placement.kind).label, message, groups };
}

function control(row) {
  const action = TAP_ACTIONS[domainOf(row.id)];
  if (!action) return "";
  const id = escape(row.id);
  return action === "toggle"
    ? `<ha-switch data-toggle="${id}"><span class="sr">${escape(row.name)}</span></ha-switch>`
    : `<button type="button" class="play" data-play="${id}" aria-label="Play or pause ${escape(row.name)}"><ha-icon icon="mdi:play-pause"></ha-icon></button>`;
}

export function dialogHtml(model) {
  const groups = model.groups
    .map(
      (g) => `${g.title ? `<h3>${escape(g.title)}</h3>` : ""}<ul>${g.rows
        .map(
          (row) => `<li data-entity="${escape(row.id)}">
        <button type="button" class="about" data-info="${escape(row.id)}" title="${escape(row.name)}: more information">
          <ha-state-icon></ha-state-icon><span><span class="name">${escape(row.name)}</span><span class="state"></span></span></button>
        ${control(row)}</li>`
        )
        .join("")}</ul>`
    )
    .join("");
  return `<header><h2 id="title">${escape(model.name)}</h2>
    <button type="button" data-close aria-label="Close"><ha-icon icon="mdi:close"></ha-icon></button></header>
    <div class="body"><div class="error"></div>${model.message ? `<p>${escape(model.message)}</p>` : ""}${groups}</div>`;
}

const anchorOf = (el, id) => el.shadowRoot.querySelector(`.device[data-device="${CSS.escape(id)}"]`);
const placementOf = (el, id) => (el._plan?.placements || []).find((p) => p.id === id);

/** The dialog's controls in the order Tab takes them. */
const CONTROLS = "button:not([hidden]), ha-switch:not([hidden])";
const MARKS = ["data-close", "data-toggle", "data-play", "data-info"];

/** A selector for the control, to find it again after a redraw. */
function selectorFor(control) {
  const mark = MARKS.find((m) => control?.hasAttribute?.(m));
  return mark ? `[${mark}="${CSS.escape(control.getAttribute(mark))}"]` : null;
}

/** Bring the rows up to date, redrawing only when the entities listed change. */
function update(dialog) {
  const { el, id, root } = dialog;
  const hass = el._hass;
  const placement = placementOf(el, id);
  if (!placement) return closeDialog(el);
  const model = dialogModel(hass, placement);
  const signature = JSON.stringify(model);
  const active = root.activeElement;
  const focused = selectorFor(active);
  if (signature !== dialog.signature) {
    root.innerHTML = dialogHtml(model);
    dialog.signature = signature;
    dialog.shown = new Map();
    dialog.placed = null;
  }
  for (const row of root.querySelectorAll("li[data-entity]")) {
    const state = hass.states[row.dataset.entity];
    if (!state || dialog.shown.get(row) === state) continue;
    dialog.shown.set(row, state);
    row.querySelector(".state").textContent = stateText(hass, state);
    const icon = row.querySelector("ha-state-icon");
    icon.stateObj = state;
    const usable = Boolean(actionFor(hass, state.entity_id));
    const toggle = row.querySelector("[data-toggle]");
    if (toggle) {
      toggle.checked = state.state === "on";
      toggle.hidden = !usable;
    }
    const play = row.querySelector("[data-play]");
    if (play) play.hidden = !usable;
  }
  // Redrawn or hidden, the focused control is kept, or Close takes its place.
  if (focused && (root.activeElement !== active || active.hidden)) {
    const again = root.querySelector(focused);
    focusWhenDrawn(again && !again.hidden ? again : root.querySelector("[data-close]"));
  }
}

/** Focus a control; a new ha-switch has no input to take it until it has drawn. */
function focusWhenDrawn(control) {
  const focus = () => control.isConnected !== false && control.focus({ preventScroll: true });
  if (control?.updateComplete) control.updateComplete.then(focus);
  else if (control) focus();
}

/** Tab past either end leaves the dialog: back to its icon. */
function onKey(dialog, event) {
  // A key held down doesn't work a control over and over.
  if (event.repeat && (event.key === "Enter" || event.key === " ")) return event.preventDefault();
  // A sheet keeps Tab within itself.
  if (event.key !== "Tab" || dialog.sheet) return;
  const controls = [...dialog.root.querySelectorAll(CONTROLS)];
  if (dialog.root.activeElement !== controls.at(event.shiftKey ? 0 : -1)) return;
  event.preventDefault();
  closeDialog(dialog.el, true);
}

/** Ask for a row's control, and say why if Home Assistant won't. */
function act(dialog, entityId, service) {
  const { el, root } = dialog;
  const hass = el._hass;
  root.querySelector(".error").innerHTML = "";
  callEntity(hass, domainOf(entityId), service, entityId).catch((err) => {
    root.querySelector(".error").innerHTML = `<ha-alert alert-type="error">${escape(refusal(hass, entityId, err))}</ha-alert>`;
    // The switch goes back to what's so.
    dialog.shown = new Map();
    update(dialog);
  });
}

function onClick(dialog, event) {
  const found = (name) => event.target.closest?.(`[data-${name}]`);
  if (found("close")) closeDialog(dialog.el, true);
  else if (found("play")) act(dialog, found("play").dataset.play, "media_play_pause");
  else if (found("info")) {
    const { el } = dialog;
    // Back to the icon first, so Home Assistant's dialog returns focus there.
    const entity = found("info").dataset.info;
    closeDialog(el, true, () => moreInfo(el, entity));
  }
}

/** Close once the icon is scrolled or clipped out of sight. */
function watch(dialog, node) {
  if (node === dialog.watched || !globalThis.IntersectionObserver) return;
  dialog.watched = node;
  dialog.seen?.disconnect();
  dialog.seen = new IntersectionObserver((entries) => {
    if (open === dialog && node.isConnected && !entries.at(-1).isIntersecting) closeDialog(dialog.el);
  });
  dialog.seen.observe(node);
}

function place(dialog) {
  // A sheet is at the foot of the screen, whatever the icon does.
  if (dialog.sheet) return;
  const node = anchorOf(dialog.el, dialog.id);
  if (!node) return;
  watch(dialog, node);
  const anchor = node.getBoundingClientRect();
  const view = { width: globalThis.innerWidth, height: globalThis.innerHeight };
  const at = `${anchor.left} ${anchor.top} ${view.width} ${view.height}`;
  if (at === dialog.placed) return;
  dialog.placed = at;
  const { style } = dialog.host;
  const width = Math.min(WIDTH, view.width - 2 * GAP);
  Object.assign(style, { width: `${width}px`, maxHeight: "none" });
  const spot = beside(anchor, { width, height: dialog.host.offsetHeight }, view);
  Object.assign(style, { left: `${spot.left}px`, top: `${spot.top}px`, maxHeight: `${spot.maxHeight}px` });
}

/** Stop the click that follows a press that only closed the dialog. */
function swallowClick() {
  let later;
  const done = () => {
    clearTimeout(later);
    document.removeEventListener("click", click, true);
    document.removeEventListener("pointerdown", done, true);
  };
  const click = (event) => {
    if (event.detail !== 0) {
      event.stopPropagation();
      event.preventDefault();
    }
    done();
  };
  document.addEventListener("click", click, true);
  // Added during a press, this hears only the next one.
  later = setTimeout(() => document.addEventListener("pointerdown", done, true));
}

export function openDialog(el, id) {
  if (open?.el === el && open.id === id) return;
  closeDialog();
  if (!el._hass || !placementOf(el, id)) return;
  const sheet = useSheets() ? makeSheet(describe(placementOf(el, id)).name) : null;
  const host = document.createElement("div");
  host.className = "aod-device-dialog";
  if (sheet) host.setAttribute("data-sheet", "");
  else {
    host.setAttribute("role", "dialog");
    host.setAttribute("popover", "manual");
  }
  const root = host.attachShadow({ mode: "open" });
  const styles = new CSSStyleSheet();
  styles.replaceSync(css);
  root.adoptedStyleSheets = [styles];
  const dialog = { el, id, host, sheet, root, signature: "", shown: new Map(), placed: null };
  root.addEventListener("click", (e) => onClick(dialog, e));
  root.addEventListener("keydown", (e) => onKey(dialog, e));
  // Focus taken elsewhere takes the dialog with it. Not into its own plan: after
  // a touch hold the browser focuses the icon pressed, seen from here as `el`.
  host.addEventListener("focusout", (e) => {
    const to = e.relatedTarget;
    if (open === dialog && !sheet && to && to !== host && to !== el) closeDialog(el);
  });
  root.addEventListener("change", (e) => {
    const toggle = e.target.closest?.("[data-toggle]");
    if (toggle) act(dialog, toggle.dataset.toggle, toggle.checked ? "turn_on" : "turn_off");
  });
  const outside = (event) => {
    const path = event.composedPath();
    if (path.includes(host)) return;
    closeDialog(el);
    // A press to be rid of it isn't also a press on what's under it.
    if (path.includes(el) && event.button === 0) swallowClick();
  };
  const key = (event) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    closeDialog(el, true);
  };
  // A sheet sees to Escape and the press outside it.
  if (!sheet) {
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("keydown", key, true);
  }
  dialog.dispose = () => {
    dialog.seen?.disconnect();
    document.removeEventListener("pointerdown", outside, true);
    document.removeEventListener("keydown", key, true);
  };
  open = dialog;
  // Beside the plan, so it inherits the theme and a redraw leaves it alone.
  const parent = el.getRootNode();
  (parent === document ? document.body : parent).append(sheet ?? host);
  sheet?.append(host);
  update(dialog);
  if (sheet) {
    sheet.addEventListener("closed", () => open === dialog && closeDialog(el, true));
    sheet.addEventListener("after-show", () => focusDialog(el));
    sheet.open = true;
  } else {
    host.setAttribute("aria-label", describe(placementOf(el, id)).name);
    host.showPopover?.();
    place(dialog);
    focusDialog(el);
  }
  // Follows the icon as the page scrolls, and goes when the plan does.
  const follow = () => {
    if (open !== dialog) return;
    if (!el.isConnected || el.devices || el._outlines) return closeDialog(el);
    place(dialog);
    requestAnimationFrame(follow);
  };
  requestAnimationFrame(follow);
}

export function focusDialog(el) {
  if (open?.el === el && !open.root.activeElement) open.root.querySelector("[data-close]")?.focus({ preventScroll: true });
}

/**
 * Close the dialog (this plan's, or any); `refocus`: back to its icon. `then`
 * runs once it's out of the way.
 */
export function closeDialog(el, refocus = false, then = null) {
  if (!open || (el && open.el !== el)) return;
  const { host, sheet, id, dispose } = open;
  const plan = open.el;
  open = null;
  dispose();
  const gone = () => {
    if (refocus) anchorOf(plan, id)?.focus({ preventScroll: true });
    then?.();
  };
  if (sheet) return dropSheet(sheet, gone);
  host.remove();
  gone();
}

/** Home Assistant's states changed. */
export function updateDialog(el) {
  if (open?.el === el) {
    update(open);
    // Rows may have changed its height.
    if (open) place(open);
  }
}
