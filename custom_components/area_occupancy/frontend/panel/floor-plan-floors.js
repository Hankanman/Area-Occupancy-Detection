// One floor at a time (#940): the switcher beside the plan, which floor is
// shown, and how large it's drawn. Both the sketch and the drawn plan use it.
// Every floor is drawn, in one frame, and all but one hidden: flipping only
// shows another, so what was typed or half drawn on a floor waits there.
//
// A floor here is {id, ha (its Home Assistant floor), name, icon, level,
// areas (area ids, for who's on it)}, listed top floor first.

import { escape } from "./floor-plan-shared.js";
import { HOME_FLOOR } from "./room-edit.js";

export const STORE = "area-occupancy-floor";
/** Stacked, a plan shrinks this far to fit; below, it scrolls, as text can't be read. */
export const MIN_SCALE = 0.55;
export const MAX_SCALE = 1.5;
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

/** Where areas on no floor go: the sketch's group, or the drawn plan's. */
const noFloor = (f) => f.id === "__no_floor__" || (!f.ha && HOME_FLOOR.test(f.id));

/**
 * The ground floor: the lowest at level 0 or above, else the lowest. A floor
 * with no level counts as 0, after one that says 0; then by name, so the
 * sketch and the drawn plan agree whatever order they list floors in.
 */
function ground(floors) {
  const real = floors.filter((f) => !noFloor(f));
  const at = (f) => f.level ?? 0;
  const order = (real.length ? real : [...floors]).sort(
    (a, b) => at(a) - at(b) || (a.level == null) - (b.level == null) || String(a.name).localeCompare(String(b.name))
  );
  return order.find((f) => at(f) >= 0) ?? order[0];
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
  // What goes with a floor elsewhere in the frame: shown and hidden with it.
  const aside = (id) => `data-floor-panel="${escape(id)}"${many && id !== el._floor ? " hidden" : ""}`;
  return { tabs, section, aside };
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
    const holding = (key, id) => el._plan?.building?.floors.find((f) => (f[key] || []).some((item) => item.id === id))?.id;
    // An opening's bar goes before the picked room's, which may be on another
    // floor. One only drafted is where its room is.
    const opening = el._opening ? (holding("openings", el._opening) ?? holding("rooms", el._openingDraft?.room_id)) : null;
    return opening ?? holding("rooms", el._outlineRoom) ?? null;
  }
  return el._editing && el._selected ? el._floorOf.get(el._selected) : null;
}

/** Whether a floor is the one shown: a key only acts on what can be seen. */
export const isShown = (el, floorId) => !el._floor || floorId === el._floor;

/**
 * The picked thing's bar belongs to its room's floor: out of sight while
 * another is shown, keeping what's typed in it.
 */
export function hideElsewhere(el) {
  const floor = subject(el);
  for (const bar of el.shadowRoot.querySelectorAll(".editor:not(.trace-panel, .picture-panel, .moving)")) {
    bar.style.display = floor && floor !== el._floor ? "none" : "";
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
  goToFloor(el, id);
  for (const panel of el.shadowRoot.querySelectorAll("[data-floor-panel]")) panel.hidden = panel.dataset.floorPanel !== id;
  for (const tab of el.shadowRoot.querySelectorAll(".floor-tab")) {
    const on = tab.dataset.floorTab === id;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
  }
  // A plan wider than the card stays where it was scrolled to, so floors
  // stay exactly on top of each other.
  if (el._view) lookAt(el, false);
  hideElsewhere(el);
  // "Add room" is for the floor shown, until another is chosen.
  const add = el._addFloor ? null : el.shadowRoot.querySelector('select[name="add-floor"]');
  if (add) add.value = id;
}

/** Boxes this close (metres) are one building. */
const JOINED = 1;

/**
 * The middle, across, of the house: of the rooms' boxes on every floor, the
 * group that touch with the most floor in it, so a shed down the garden
 * doesn't pull the view off it. Null with no rooms.
 */
export function houseMiddle(boxes) {
  let groups = [];
  for (const b of boxes) {
    const near = (g) => g.some((o) => b.minX - o.maxX <= JOINED && o.minX - b.maxX <= JOINED && b.minZ - o.maxZ <= JOINED && o.minZ - b.maxZ <= JOINED);
    groups = [...groups.filter((g) => !near(g)), [b, ...groups.filter(near).flat()]];
  }
  const area = (g) => g.reduce((sum, b) => sum + (b.maxX - b.minX) * (b.maxZ - b.minZ), 0);
  const house = groups.sort((a, b) => area(b) - area(a))[0];
  return house ? (Math.min(...house.map((b) => b.minX)) + Math.max(...house.map((b) => b.maxX))) / 2 : null;
}

const shownScroller = (el) => el.shadowRoot.querySelector(".floor:not([hidden]) .scroller");

/** Scroll to the house: el._house, in the plan's own pixels. */
function centre(el, scroller) {
  const plan = scroller.querySelector(".plan");
  if (!plan || el._house == null) return;
  const seen = scroller.getBoundingClientRect();
  const at = plan.getBoundingClientRect().left + el._house * (Number(plan.dataset.scale) || 1);
  scroller.scrollLeft += at - (seen.left + seen.width / 2);
}

/** Put the shown floor where the card was looking, or on the house. */
function lookAt(el, onHouse) {
  const scroller = shownScroller(el);
  if (!scroller?.clientWidth) return;
  if (onHouse) centre(el, scroller);
  else scroller.scrollLeft = el._view.x ?? 0;
  // Read back: the browser keeps it within what there is to scroll.
  el._view = { ...el._view, x: scroller.scrollLeft, width: scroller.clientWidth };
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
  if (Math.abs(scroller.scrollLeft - el._view.x) <= 1) return;
  Object.assign(el._view, { x: scroller.scrollLeft, free: false });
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
 * How large a floor is drawn on a stacked card, which may scroll: as wide as
 * the card and as tall as the window allow, within what stays readable. Beside
 * the right-hand place it always fits the space it has instead.
 */
export function fitScale(width, height, room, viewport) {
  const tall = viewport ? Math.max(SHORT_SCALE, (viewport - CHROME) / height) : MAX_SCALE;
  return Math.max(MIN_SCALE, Math.min(MAX_SCALE, room / width, tall));
}
