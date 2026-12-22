// One floor at a time (#940): the switcher beside the plan, which floor is
// shown, and how large it's drawn. Both the sketch and the drawn plan use it.
// Every floor is drawn, in one frame, and all but one hidden: flipping only
// shows another, so what was typed or half drawn on a floor waits there.
//
// A floor here is {id, ha (its Home Assistant floor), name, icon, level,
// areas (area ids, for who's on it)}, listed top floor first.

import { escape } from "./floor-plan-shared.js";

export const STORE = "area-occupancy-floor";
/** A plan shrinks this far to fit; below, it scrolls, as text can't be read. */
export const MIN_SCALE = 0.55;
const MAX_SCALE = 1.5;
/** Of the window's height: the app bar, the card's words and the floor's name. */
const CHROME = 320;
/** A short window doesn't shrink a plan past this: it scrolls down instead. */
const SHORT_SCALE = 0.85;
/** A card narrower than this has the switcher above the plan. */
export const NARROW = 600;

/** The floor last picked, for a browser that keeps nothing. */
let last = null;

function recall() {
  try {
    const kept = JSON.parse(globalThis.localStorage.getItem(STORE));
    if (Array.isArray(kept)) return kept;
  } catch {
    // Storage is refused, or holds something else.
  }
  return last;
}

function remember(floor) {
  last = [floor.id, floor.ha];
  try {
    globalThis.localStorage.setItem(STORE, JSON.stringify(last));
  } catch {
    // Kept for this page only.
  }
}

/** The ground floor (the lowest at level 0 or above), else the lowest. */
function ground(floors) {
  const levelled = floors.filter((f) => typeof f.level === "number").sort((a, b) => a.level - b.level);
  if (levelled.length) return levelled.find((f) => f.level >= 0) ?? levelled[0];
  return floors.filter((f) => f.id !== "__no_floor__").at(-1) ?? floors[0];
}

/**
 * The floor to show: the one shown already, else the remembered one (by its
 * id, or its Home Assistant floor, which the sketch and the drawn plan share),
 * else the ground floor.
 */
export function chooseFloor(floors, shown, [id, ha] = recall() ?? []) {
  if (floors.some((f) => f.id === shown)) return shown;
  const hit =
    floors.find((f) => f.id === id) ??
    floors.find((f) => ha && (f.ha === ha || f.id === ha)) ??
    floors.find((f) => id && f.ha === id);
  return (hit ?? ground(floors))?.id ?? null;
}

/**
 * The switcher's markup (none for one floor), and each floor's section
 * attributes. Sets el._floors and el._floor.
 */
export function floorView(el, floors) {
  el._floors = floors;
  el._floor = chooseFloor(floors, el._floor);
  const many = floors.length > 1;
  const tabs = many
    ? `<div class="floor-tabs" role="tablist" aria-label="Floors" aria-orientation="vertical">${floors
        .map((f, i) => {
          const shown = f.id === el._floor;
          const name = f.name || `Floor ${floors.length - i}`;
          return `<button type="button" role="tab" class="floor-tab" id="floor-tab-${i}" aria-controls="floor-panel-${i}"
              aria-selected="${shown}" tabindex="${shown ? 0 : -1}" data-floor-tab="${escape(f.id)}">
              ${f.icon ? `<ha-icon icon="${escape(f.icon)}"></ha-icon>` : ""}<span class="floor-name">${escape(name)}</span>
              <span class="floor-who" aria-hidden="true"><ha-icon icon="mdi:account"></ha-icon></span><span class="visually-hidden floor-who-says"></span></button>`;
        })
        .join("")}</div>`
    : "";
  const section = (id) => {
    const i = floors.findIndex((f) => f.id === id);
    const panel = many ? ` role="tabpanel" id="floor-panel-${i}" aria-labelledby="floor-tab-${i}"` : "";
    return `data-floor-panel="${escape(id)}"${panel}${many && id !== el._floor ? " hidden" : ""}`;
  };
  return { tabs, section };
}

/** Whether anyone is on each floor, from the live areas, without a redraw. */
export function floorsUpdate(el) {
  for (const tab of el.shadowRoot.querySelectorAll(".floor-tab")) {
    const floor = el._floors?.find((f) => f.id === tab.dataset.floorTab);
    if (!floor?.areas.length) continue;
    const here = floor.areas.some((id) => el._live.get(id)?.occupied);
    tab.toggleAttribute("data-occupied", here);
    const says = here ? "someone here" : "nobody here";
    tab.title = floor.name ? `${floor.name}: ${says}` : says;
    tab.querySelector(".floor-who-says").textContent = `, ${says}`;
  }
}

/** The floor of what the bar over the plans is about, or null. */
function subject(el) {
  if (el._drawn) {
    if (!el._outlines || (!el._outlineRoom && !el._opening)) return null;
    const holds = (f) =>
      (f.rooms || []).some((r) => r.id === el._outlineRoom) || (el._opening && (f.openings || []).some((o) => o.id === el._opening));
    return el._plan?.building?.floors.find(holds)?.id ?? null;
  }
  return el._editing && el._selected ? el._floorOf.get(el._selected) : null;
}

/**
 * The bar over the plans belongs to its room's floor: out of sight while
 * another is shown, keeping its place (and what's typed in it).
 */
export function hideElsewhere(el) {
  const floor = subject(el);
  for (const bar of el.shadowRoot.querySelectorAll(".editor:not(.trace-panel, .picture-panel, .moving)")) {
    bar.style.visibility = floor && floor !== el._floor ? "hidden" : "";
  }
}

/** Show a floor from the next drawing on, and remember it. */
export function goToFloor(el, id) {
  const floor = el._floors?.find((f) => f.id === id);
  el._floor = id;
  remember(floor ?? { id, ha: null });
}

/** Show a floor of the plan as drawn now. */
export function showFloor(el, id) {
  if (!el._floors?.some((f) => f.id === id)) return;
  const flips = el._floor !== id;
  goToFloor(el, id);
  for (const panel of el.shadowRoot.querySelectorAll("[data-floor-panel]")) panel.hidden = panel.dataset.floorPanel !== id;
  for (const tab of el.shadowRoot.querySelectorAll(".floor-tab")) {
    const on = tab.dataset.floorTab === id;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
  }
  // A plan wider than the card stays where it was scrolled to, across
  // floors. But the first flip opens on the house too, until it's scrolled.
  const first = flips && el._view?.free;
  if (first) el._view.free = false;
  lookAt(el, first);
  hideElsewhere(el);
}

const shownScroller = (el) => el.shadowRoot.querySelector(".floor:not([hidden]) .scroller");

/** Scroll the shown floor to the middle of its indoor rooms. */
function centre(scroller) {
  let rooms = [...scroller.querySelectorAll(".room:not(.outdoor), .tile:not(.k-outdoor)")];
  if (!rooms.length) rooms = [...scroller.querySelectorAll(".room, .tile")];
  if (!rooms.length) return;
  const boxes = rooms.map((r) => r.getBoundingClientRect());
  const seen = scroller.getBoundingClientRect();
  for (const [scroll, low, high, size] of [["scrollLeft", "left", "right", "width"], ["scrollTop", "top", "bottom", "height"]]) {
    const middle = (Math.min(...boxes.map((b) => b[low])) + Math.max(...boxes.map((b) => b[high]))) / 2;
    scroller[scroll] += middle - (seen[low] + seen[size] / 2);
  }
}

/** Put the shown floor where the card was looking, or on its house. */
function lookAt(el, onHouse) {
  const scroller = shownScroller(el);
  if (!scroller?.clientWidth) return;
  if (onHouse) centre(scroller);
  else [scroller.scrollLeft, scroller.scrollTop] = [el._view?.x ?? 0, el._view?.y ?? 0];
  // Read back: the browser keeps it within what there is to scroll.
  el._view = { free: false, ...el._view, x: scroller.scrollLeft, y: scroller.scrollTop, width: scroller.clientWidth };
}

/**
 * After each fit: a plan wider than its scroller opens on the house, and a
 * redraw keeps where it was. Only an untouched plan being looked at is
 * centred again, when its width changes.
 */
export function placeView(el) {
  const width = shownScroller(el)?.clientWidth;
  if (!width) return;
  const fresh = !el._view;
  const again = el._view?.free && el._view.width !== width && !el._outlines && !el._dragging;
  if (fresh) el._view = { free: true };
  lookAt(el, fresh || again);
}

/** A scroll the card didn't make: the user's, so it stays theirs. */
export function viewScrolled(el, event) {
  const scroller = event.target;
  if (!el._view || scroller !== shownScroller(el)) return;
  if (Math.abs(scroller.scrollLeft - el._view.x) <= 1 && Math.abs(scroller.scrollTop - el._view.y) <= 1) return;
  Object.assign(el._view, { x: scroller.scrollLeft, y: scroller.scrollTop, free: false });
}

/** Show the floor something is on, before focus goes to it. */
export function revealFloor(el, node) {
  const panel = node?.closest?.("[data-floor-panel]");
  if (panel?.hidden) showFloor(el, panel.dataset.floorPanel);
}

/** The focused tab's selector, to focus its replacement after a redraw. */
export function focusedTab(el) {
  const id = el.shadowRoot.activeElement?.dataset?.floorTab;
  return id === undefined ? null : `.floor-tab[data-floor-tab="${CSS.escape(id)}"]`;
}

/** A tab pressed: the user's own choice, so nothing owed takes them back. */
function press(el, tab) {
  // Not under a drag: the plan it's on would go.
  if (el._dragging) return;
  el._owed = el._focusAfter = null;
  showFloor(el, tab.dataset.floorTab);
  tab.focus({ preventScroll: true });
}

export function floorClick(el, event) {
  const tab = event.target.closest?.(".floor-tab");
  if (tab) press(el, tab);
  return Boolean(tab);
}

const STEPS = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1 };

/** The tabs pattern's keys. A tab's keys are never the plan's. */
export function floorKey(el, event) {
  const tab = event.target.closest?.(".floor-tab");
  if (!tab) return false;
  const tabs = [...el.shadowRoot.querySelectorAll(".floor-tab")];
  let step = STEPS[event.key];
  // Right to left, the row of tabs runs the other way.
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    if (globalThis.getComputedStyle?.(tab).direction === "rtl") step = -step;
  }
  let to = null;
  if (step !== undefined) to = (tabs.indexOf(tab) + step + tabs.length) % tabs.length;
  else if (event.key === "Home") to = 0;
  else if (event.key === "End") to = tabs.length - 1;
  if (to !== null) {
    event.preventDefault();
    press(el, tabs[to]);
  }
  return true;
}

/**
 * How large a floor is drawn: as wide as its column and as tall as the window
 * allow, within what stays readable.
 */
export function fitScale(width, height, room, viewport) {
  const tall = viewport ? Math.max(SHORT_SCALE, (viewport - CHROME) / height) : MAX_SCALE;
  return Math.max(MIN_SCALE, Math.min(MAX_SCALE, room / width, tall));
}
