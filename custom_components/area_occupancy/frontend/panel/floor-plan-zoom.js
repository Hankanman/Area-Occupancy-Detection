// How large the floor plan is drawn, and looking closer (#940).
//
// Unzoomed, the whole frame shows: beside the right-hand place it fits the
// space it has, and stacked it ends within the screen. A pinch, the wheel, a
// double tap, the buttons or + - 0 look closer; a drag then moves the plan
// about in its place. Zoom is only a larger CSS `zoom` on each floor and a
// scroll of its box, so every pointer is read against the plan's own box as
// it is, and names, icons and handles are laid out again for the new size.
//
// What's looked at is {scale, x, z}: the size, and the place in the middle in
// metres, so a redraw, a new frame or another floor shows the same spot.

import { PX_PER_M } from "./floor-plan-shared.js";
import { pickDevice } from "./floor-plan-placements.js";

export const MAX_SCALE = 1.5;
/** Closer than the fit by this much, if that's more than MAX_SCALE. */
const CLOSEST = 4;
/** A landscape phone has little height: the plan isn't drawn lower than this. */
const MIN_HEIGHT = 200;
/** A screen lower than this, held in the fingers, is a phone on its side. */
const SHORT = 500;
/** Stacked and zoomed, the box is never lower than the column of buttons. */
const BUTTONS_TALL = 144;
/** How long the plan takes to slide over the room a pinch left under it (ms). */
const SLIDE = 180;
/** The most one step of a wheel zooms by (a notch is 100 or more; a pinch far less). */
const WHEEL_STEP = 25;
/** A pause this long ends one roll of the wheel, a trackpad's glide included. */
const ROLL_MS = 200;
/** How far a press moves before it pans; two taps this near are a double one. */
const SLOP = 10;
const DOUBLE_MS = 300;
const DOUBLE_PX = 30;
/** A device's icon where they're crowded, and where they aren't (screen px). */
const SMALL = 20;
const FULL = 32;
/** What a tap does something with: not "empty plan". */
const ACTS = ".room[data-area-id], .tile, .device, button, [role='button'], .o-opening, .o-wall, .o-corner, .o-point, .cone-handle, .handle, .t-surface";

const coarse = () => Boolean(globalThis.matchMedia?.("(pointer: coarse)")?.matches);

/** The screen's height with the browser's bars showing, so theirs going changes nothing, and the safe area. */
function screen(el) {
  const probe = globalThis.document?.createElement("div");
  if (!probe || !el.shadowRoot.append) return { height: globalThis.innerHeight || 0, safe: 0 };
  probe.style.cssText = "position:fixed;visibility:hidden;width:0;height:100svh;padding-block-end:env(safe-area-inset-bottom);box-sizing:content-box";
  el.shadowRoot.append(probe);
  const safe = parseFloat(globalThis.getComputedStyle?.(probe).paddingBlockEnd) || 0;
  const height = probe.clientHeight - safe || globalThis.innerHeight || 0;
  probe.remove();
  return { height, safe };
}

export const shortScreen = (el) => coarse() && screen(el).height < SHORT;

/** Where the node is down the page with everything scrolled to the top. */
function pageTop(node) {
  let top = node.getBoundingClientRect().top;
  for (let at = node; at; at = at.parentNode ?? at.host) top += at.scrollTop || 0;
  return top;
}

/** The fit: width by the space given, height by it too, or by the screen's. */
export function fitScale(el, [width, height], room, space, stacked) {
  let tall = space?.clientHeight || 0;
  if (stacked && space?.getBoundingClientRect) {
    const seen = screen(el);
    // The browser's own height less what's above the plan and the safe area.
    tall = seen.height ? Math.max(MIN_HEIGHT, seen.height - seen.safe - pageTop(space) - 4) : 0;
    // How high a zoomed plan's box may grow.
    el._tall = tall;
  }
  return Math.min(MAX_SCALE, room / width, tall ? tall / height : MAX_SCALE);
}

const closest = (el) => Math.max(MAX_SCALE, el._fitted * CLOSEST);

/** The scale to draw at, given the fit: the zoom's, if it's closer. */
export function zoomScale(el, fit) {
  el._fitted = fit;
  if (el._zoom && el._zoom.scale <= fit * 1.01) el._zoom = null;
  return el._zoom ? Math.min(el._zoom.scale, closest(el)) : fit;
}

const floorBox = (el) => el.shadowRoot.querySelector(".floor:not([hidden]) .scroller");

function originOf(el, plan) {
  const floor = plan.dataset.floor;
  if (el._drawn) return el._frames[floor] ?? { x: 0, z: 0 };
  const origin = el._origin[floor];
  return { x: origin?.x ?? 0, z: origin?.y ?? 0 };
}

/**
 * The box a floor is looked at through. Stacked it's as high as the fitted
 * plan; zoomed it grows with the plan, downwards, to what the screen has below
 * it, so it never jumps. Beside the right-hand place it fills its space.
 */
function sizeBox(el, scroller, plan, scale) {
  const stacked = el.hasAttribute?.("stacked");
  const height = Number(plan.dataset.height);
  const high = el._zoom ? Math.max(BUTTONS_TALL, Math.min(height * scale, el._tall || 0)) : height * el._fitted;
  scroller.style.height = stacked ? `${high}px` : "";
  Object.assign(plan.style, { alignSelf: stacked && el._zoom ? "flex-start" : "", marginBlock: stacked && el._zoom ? "0" : "" });
  return stacked && el._zoom ? high : 0;
}

/**
 * Scroll so a point of the plan (its own px) is at a point of the window.
 * Stacked, a plan no higher than its box has nothing to scroll: room is left
 * under it, as much as keeps the point there.
 */
function bring(el, scroller, plan, [px, py], [x, y], scale) {
  const high = sizeBox(el, scroller, plan, scale);
  // CSS `zoom` scales a margin too.
  if (high) plan.style.marginBlockEnd = `${high / scale}px`;
  const at = plan.getBoundingClientRect();
  scroller.scrollLeft += at.left + px * scale - x;
  scroller.scrollTop += at.top + py * scale - y;
  if (high) trim(scroller, plan, scale, high);
}

/** How far a stacked box can scroll with nothing but the plan in it. */
const furthest = (plan, scale, high) => Math.max(0, Number(plan.dataset.height) * scale - high);

/** Leave under the plan only what holds it where it is now. */
function trim(scroller, plan, scale, high = parseFloat(scroller.style.height)) {
  plan.style.marginBlockEnd = `${Math.max(0, scroller.scrollTop - Number(plan.dataset.height) * scale + high) / scale}px`;
}

function halt(el) {
  if (el._slide) globalThis.cancelAnimationFrame(el._slide);
  el._slide = null;
}

/** No room left under any floor: each plan fills its box. */
function tighten(el) {
  halt(el);
  el._loose = false;
  if (!el._zoom || !el.hasAttribute?.("stacked")) return;
  for (const scroller of el.shadowRoot.querySelectorAll(".floor .scroller")) {
    const plan = scroller.querySelector(".plan");
    if (!plan) continue;
    const to = Math.min(scroller.scrollTop, furthest(plan, el._zoom.scale, parseFloat(scroller.style.height)));
    plan.style.marginBlockEnd = "0px";
    scroller.scrollTop = to;
  }
  remember(el);
}

/**
 * The fingers are up: slide the plan down over the room that held the pinched
 * point in place. It starts a frame on, so a drag just dropped is read first.
 */
function slide(el) {
  halt(el);
  const still = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  let from, began;
  const frame = (now) => {
    const scroller = floorBox(el);
    const plan = scroller?.querySelector(".plan");
    if (!el._zoom || !plan || !el.hasAttribute?.("stacked")) return tighten(el);
    from ??= scroller.scrollTop;
    began ??= now;
    const high = parseFloat(scroller.style.height);
    const to = Math.min(from, furthest(plan, el._zoom.scale, high));
    const done = still || to === from ? 1 : Math.min(1, (now - began) / SLIDE);
    if (done === 1) return tighten(el);
    // Fast off the mark, gentle into place.
    scroller.scrollTop = from + (to - from) * (1 - (1 - done) ** 2);
    trim(scroller, plan, el._zoom.scale, high);
    remember(el);
    el._slide = globalThis.requestAnimationFrame(frame);
  };
  el._slide = globalThis.requestAnimationFrame(frame);
}

const middle = (node) => {
  const box = node.getBoundingClientRect();
  return [box.left + box.width / 2, box.top + box.height / 2];
};

/** Keep what's in the middle now, however it came to be there. */
function remember(el) {
  const scroller = floorBox(el);
  const plan = scroller?.querySelector(".plan");
  if (!el._zoom || !plan) return;
  const [x, y] = middle(scroller);
  const at = plan.getBoundingClientRect();
  const origin = originOf(el, plan);
  el._zoom.x = origin.x + (x - at.left) / el._zoom.scale / PX_PER_M;
  el._zoom.z = origin.z + (y - at.top) / el._zoom.scale / PX_PER_M;
}

/** After each fit: the boxes' height, the place looked at, and the buttons. */
export function placeZoom(el) {
  el.toggleAttribute?.("zoomed", Boolean(el._zoom));
  for (const scroller of el.shadowRoot.querySelectorAll(".floor .scroller")) {
    const plan = scroller.querySelector(".plan");
    if (!plan) continue;
    if (!el._zoom) {
      sizeBox(el, scroller, plan, el._fitted);
      scroller.scrollLeft = scroller.scrollTop = 0;
    } else if (el._zoom.x !== undefined) {
      const origin = originOf(el, plan);
      // The box first: its middle is where the place goes.
      sizeBox(el, scroller, plan, el._zoom.scale);
      bring(el, scroller, plan, [(el._zoom.x - origin.x) * PX_PER_M, (el._zoom.z - origin.z) * PX_PER_M], middle(scroller), el._zoom.scale);
    }
  }
  if (!el._loose) tighten(el);
  buttons(el);
}

const BUTTONS = [
  ["in", "mdi:plus", "Zoom in"],
  ["out", "mdi:minus", "Zoom out"],
  ["all", "mdi:fit-to-screen-outline", "Show the whole plan"],
];

/** The buttons, in whichever corner of the plan has the least under them. */
function buttons(el) {
  const space = el.shadowRoot.querySelector(".floors");
  if (!space?.append || !globalThis.document) return;
  let bar = space.querySelector(".zoomer");
  if (!bar) {
    bar = globalThis.document.createElement("div");
    bar.className = "zoomer";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Zoom");
    bar.innerHTML = BUTTONS.map(([action, icon, says]) => `<button type="button" data-zoom="${action}" title="${says}" aria-label="${says}"><ha-icon icon="${icon}"></ha-icon></button>`).join("");
    space.append(bar);
  }
  const small = Boolean(el.hasAttribute?.("stacked"));
  for (const button of bar.querySelectorAll("button")) {
    const action = button.dataset.zoom;
    // Unzoomed only "+" is any use. Stacked it's alone, as one button covers
    // least; beside the right-hand place all three stay where they are.
    button.hidden = action !== "in" && !el._zoom && small;
    button.setAttribute("aria-disabled", String(action === "in" ? (el._zoom?.scale ?? 0) >= closest(el) * 0.99 : !el._zoom));
  }
  // Chosen unzoomed only, so they don't hop about under a finger.
  if (!el._zoom) el._corner = emptiest(el, space, small ? 48 : BUTTONS_TALL);
  [bar.style.alignSelf, bar.style.justifySelf] = el._corner ?? ["end", "end"];
}

function emptiest(el, space, tall) {
  const under = [...(floorBox(el)?.querySelectorAll(".room, .tile, .device") ?? [])].map((node) => node.getBoundingClientRect());
  const box = space.getBoundingClientRect();
  const covered = (corner) => {
    const [block, inline] = corner.split(" ");
    const [left, top] = [inline === "end" ? box.right - 48 : box.left, block === "end" ? box.bottom - tall : box.top];
    return under.reduce((sum, r) => sum + Math.max(0, Math.min(left + 48, r.right) - Math.max(left, r.left)) * Math.max(0, Math.min(top + tall, r.bottom) - Math.max(top, r.top)), 0);
  };
  return ["end end", "end start", "start end", "start start"].map((c) => [covered(c), c]).sort((a, b) => a[0] - b[0])[0][1].split(" ");
}

/**
 * Look at `scale`, the plan's point under [x, y] staying there (or moving to
 * `to`). `settle` false mid-pinch: names are laid out again when it ends.
 */
export function zoomTo(el, scale, [x, y], { to = [x, y], point, settle = true } = {}) {
  const scroller = floorBox(el);
  const plan = scroller?.querySelector(".plan");
  if (!plan || !el._fitted) return;
  const now = Number(plan.dataset.scale) || el._fitted;
  const at = plan.getBoundingClientRect();
  const spot = point ?? [(x - at.left) / now, (y - at.top) / now];
  const next = Math.min(closest(el), Math.max(el._fitted, scale));
  el._zoom = next > el._fitted * 1.01 ? { ...el._zoom, scale: next, x: undefined } : null;
  el.toggleAttribute?.("zoomed", Boolean(el._zoom));
  halt(el);
  // Mid-pinch there may be room under the plan; a step goes straight home.
  el._loose = Boolean(el._zoom) && !settle;
  el._applyScale(el._zoom ? next : el._fitted, settle);
  if (el._zoom) {
    bring(el, scroller, plan, spot, to, next);
    remember(el);
  } else {
    sizeBox(el, scroller, plan, el._fitted);
    scroller.scrollLeft = scroller.scrollTop = 0;
  }
  if (settle) {
    tighten(el);
    el._settleZoom();
  }
}

const step = (el, factor) => {
  const box = floorBox(el);
  if (box) zoomTo(el, (el._zoom?.scale ?? el._fitted) * factor, middle(box));
};

/** A step of zoom, the focus kept if it was on a button that goes. */
function press(el, factor) {
  const had = el.shadowRoot.activeElement?.dataset?.zoom;
  step(el, factor);
  if (!had || el._zoom) return;
  // Stacked and unzoomed only "+" is left.
  if (el.hasAttribute?.("stacked")) el.shadowRoot.querySelector('[data-zoom="in"]')?.focus({ preventScroll: true });
}

const FACTORS = { in: 1.6, out: 1 / 1.6, all: 0 };

/** + - 0 with the focus on the plan; the trace editor keeps its keys. */
export function zoomKey(el, event) {
  const factor = { "+": FACTORS.in, "=": FACTORS.in, "-": FACTORS.out, 0: FACTORS.all }[event.key];
  if (factor === undefined || event.ctrlKey || event.metaKey || event.altKey || el._trace) return false;
  if (!event.target.closest?.(".floors") || event.target.closest("input, select, textarea")) return false;
  event.preventDefault();
  press(el, factor);
  return true;
}

/** The pinch, pan and double tap. Before the plan's own handlers see them. */
export function wireZoom(el) {
  const root = el.shadowRoot;
  const fingers = new Map(); // pointerId -> [x, y] down on the plan now
  let gesture = null; // {from, at, spread, scale, panning, moved, on}
  let swallow = false; // the click that ends a gesture isn't a tap
  let tap = null;

  const pair = () => {
    const [a, b] = [...fingers.values()];
    return { centre: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], spread: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1 };
  };
  const pinch = () => {
    // What the first finger had begun is given back.
    el._cancelDrag?.();
    if (el.devices && el.picked !== gesture.picked) pickDevice(el, gesture.picked);
    const { centre, spread } = pair();
    const plan = floorBox(el)?.querySelector(".plan");
    const at = plan?.getBoundingClientRect();
    const now = Number(plan?.dataset.scale) || el._fitted;
    // The point of the plan between the fingers stays between them.
    const point = at && [(centre[0] - at.left) / now, (centre[1] - at.top) / now];
    Object.assign(gesture, { pinched: true, moved: true, point, spread, scale: el._zoom?.scale ?? el._fitted });
    swallow = true;
    el._pinching = true;
  };
  const move = (event) => {
    if (!fingers.has(event.pointerId) || !gesture) return;
    fingers.set(event.pointerId, [event.clientX, event.clientY]);
    if (fingers.size > 1) {
      const { centre, spread } = pair();
      zoomTo(el, gesture.scale * (spread / gesture.spread), centre, { point: gesture.point, settle: false });
      return;
    }
    const [x, y] = [event.clientX, event.clientY];
    gesture.moved ||= Math.hypot(x - gesture.from[0], y - gesture.from[1]) >= SLOP;
    // Something being dragged moves; so does the page, unzoomed.
    if (!gesture.moved || !el._zoom || el._cancelDrag || el._dragging || gesture.pinched) return;
    swallow = true;
    const box = floorBox(el);
    if (box) {
      box.scrollLeft -= x - gesture.at[0];
      box.scrollTop -= y - gesture.at[1];
      // Never further into what's spare.
      if (el._loose) trim(box, box.querySelector(".plan"), el._zoom.scale);
      remember(el);
    }
    gesture.at = [x, y];
  };
  const end = (event) => {
    if (!fingers.delete(event.pointerId)) return;
    if (fingers.size === 1 && gesture) gesture.at = [...fingers.values()][0];
    if (fingers.size) return;
    for (const [type, fn] of Object.entries(listeners)) globalThis.removeEventListener(type, fn, true);
    const done = gesture;
    gesture = null;
    el._pinching = false;
    if (!done) return;
    if (done.pinched) el._settleZoom();
    // A pinch ended, or a finger that had stopped the slide is up again.
    if (el._loose) slide(el);
    if (done.pinched) return;
    if (event.type === "pointerup" && !done.moved && event.pointerType !== "mouse" && !done.acts && !el._trace) {
      const again = tap && event.timeStamp - tap.at < DOUBLE_MS && Math.hypot(event.clientX - tap.x, event.clientY - tap.y) < DOUBLE_PX;
      tap = again ? null : { at: event.timeStamp, x: event.clientX, y: event.clientY };
      if (again) zoomTo(el, el._zoom ? 0 : Math.max(el._fitted * 2.5, 1), [event.clientX, event.clientY]);
    }
  };
  const listeners = { pointermove: move, pointerup: end, pointercancel: end };

  const down = (event) => {
    if (event.target.closest?.(".zoomer")) return event.stopPropagation();
    if (!event.target.closest?.(".floors") || (event.pointerType === "mouse" && event.button !== 0)) return;
    // A finger down stops the slide where it is, until it lifts: one on a
    // button, or another mouse button, isn't followed, and lets it finish.
    halt(el);
    // A first finger means any press remembered was never let go of.
    if (event.isPrimary !== false) {
      fingers.clear();
      swallow = el._pinching = false;
    }
    fingers.set(event.pointerId, [event.clientX, event.clientY]);
    for (const [type, fn] of Object.entries(listeners)) globalThis.addEventListener(type, fn, true);
    if (fingers.size === 1) {
      const from = [event.clientX, event.clientY];
      gesture = { from, at: from, acts: Boolean(event.target.closest(ACTS)), picked: el.picked };
    } else {
      // The plan's handlers take no second finger.
      event.stopPropagation();
      event.preventDefault();
      if (fingers.size === 2) pinch();
    }
  };
  root.addEventListener("pointerdown", down, true);

  // The browser mustn't take two fingers for a scroll or a zoom of the page,
  // nor Home Assistant a pan for the swipe that opens its sidebar.
  // On the node touched: a redraw may take it off the page mid-gesture.
  const hold = (e) => {
    if (e.touches.length < 2 && !el._zoom) return;
    e.stopPropagation();
    if (e.touches.length > 1 && e.cancelable) e.preventDefault();
  };
  // Gone with the last finger on the node, however it left.
  const lifted = (e) => {
    if (e.targetTouches.length) return;
    e.currentTarget.removeEventListener("touchmove", hold);
    for (const type of ["touchend", "touchcancel"]) e.currentTarget.removeEventListener(type, lifted);
  };
  root.addEventListener(
    "touchstart",
    (event) => {
      if (!event.target.closest?.(".floors")) return;
      hold(event);
      // Adding one already there does nothing: one of each a node.
      event.target.addEventListener("touchmove", hold, { passive: false });
      for (const type of ["touchend", "touchcancel"]) event.target.addEventListener(type, lifted);
    },
    { capture: true, passive: false }
  );
  root.addEventListener(
    "click",
    (event) => {
      const button = event.target.closest?.("[data-zoom]");
      if (button) {
        event.stopPropagation();
        if (button.getAttribute("aria-disabled") !== "true") press(el, FACTORS[button.dataset.zoom]);
      } else if (swallow && event.detail !== 0 && event.target.closest?.(".floors")) {
        event.stopPropagation();
        event.preventDefault();
      }
    },
    true
  );
  let settle = null;
  // One roll of the wheel or a trackpad: when it last moved, and the scale it
  // has asked for, as steps too small to show alone add up.
  let rolled = -Infinity;
  let asked = 0;
  root.addEventListener(
    "wheel",
    (event) => {
      if (!event.target.closest?.(".floors")) return;
      // Something being dragged stays under the pointer.
      if (el._dragging) return event.preventDefault();
      const rolling = event.timeStamp - rolled < ROLL_MS;
      // Sideways, or with Shift, it moves a zoomed plan about.
      const across = !event.ctrlKey && (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY));
      // Nothing to move, or no further out to go: the page's, to scroll by.
      // Not the end of the roll that zoomed out, or the page would jump.
      if (!el._zoom && !event.ctrlKey && !rolling && (across || event.deltaY > 0)) return;
      event.preventDefault();
      // Lines or pages, from some browsers, not pixels.
      const unit = [1, 16, 100][event.deltaMode] ?? 1;
      if (!across) {
        const by = Math.max(-WHEEL_STEP, Math.min(WHEEL_STEP, event.deltaY * unit));
        const from = el._zoom?.scale ?? (rolling ? Math.max(asked, el._fitted) : el._fitted);
        asked = from * Math.exp(-by / 100);
        rolled = event.timeStamp;
        zoomTo(el, asked, [event.clientX, event.clientY], { settle: false });
        clearTimeout(settle);
        settle = setTimeout(() => {
          el._settleZoom();
          if (el._loose) slide(el);
        }, 150);
        return;
      }
      const box = floorBox(el);
      if (!box) return;
      // Some browsers turn a wheel sideways for Shift, others leave that to us.
      const turned = event.shiftKey && !event.deltaX;
      box.scrollLeft += (turned ? event.deltaY : event.deltaX) * unit;
      box.scrollTop += turned ? 0 : event.deltaY * unit;
      if (el._loose) trim(box, box.querySelector(".plan"), el._zoom.scale);
      remember(el);
    },
    { passive: false }
  );
  // A scroll doesn't bubble: caught on its way down. Focus moves the box too.
  root.addEventListener("scroll", (event) => event.target === floorBox(el) && remember(el), true);
}

/**
 * Crowded on a small screen, a device's icon shrinks and its reading goes, and
 * each takes its share of the room between them for a tap. Returns the icon's
 * size as a part of full.
 */
export function sizeIcons(devices, scale, tight) {
  const at = devices.map((node) => [parseFloat(node.style.left), parseFloat(node.style.top)]);
  return devices.map((node, i) => {
    const near = Math.min(...at.map(([x, y], j) => (i === j ? Infinity : Math.hypot(x - at[i][0], y - at[i][1])))) * scale;
    const across = tight ? Math.min(FULL, Math.max(SMALL, near)) : FULL;
    const reach = Math.max(0, (Math.min(44, Math.max(across, near)) - across) / 2);
    node.style.setProperty?.("--size", tight ? String(across / FULL) : "");
    node.style.setProperty?.("--reach", tight ? `${-reach / scale}px` : "");
    node.classList?.toggle("cramped", tight && (near < 48 || scale < 0.6));
    return across / FULL;
  });
}

/** A screen where the plan may be too small to read: stacked, or in the hand. */
export const tight = (el) => Boolean(el.hasAttribute?.("stacked") || coarse());
