// The floor plan's size and zoom (#940): the whole frame on a phone, a pinch
// that isn't a tap, and the same place kept through redraws and floors.
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (v) => v };
globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};
globalThis.HTMLElement ??= class {};
const { MAX_SCALE, fitScale, placeZoom, shortScreen, sizeIcons, wireZoom, zoomKey, zoomScale, zoomTo } = await import(`${PANEL}/floor-plan-zoom.js`);
const { layoutLabels } = await import(`${PANEL}/floor-plan-labels.js`);

/** The frames asked for and not yet drawn. */
const frames = new Map();
let frame = 0;
globalThis.requestAnimationFrame = (run) => (frames.set((frame += 1), run), frame);
globalThis.cancelAnimationFrame = (id) => frames.delete(id);
/** Draw the frames asked for, as at `now` ms. */
const draw = (now) => {
  const due = [...frames.values()];
  frames.clear();
  due.forEach((run) => run(now));
};

/** Listeners by type, as the window's and the shadow root's. */
function listeners() {
  const all = {};
  return {
    addEventListener: (type, fn) => (all[type] ??= new Set()).add(fn),
    removeEventListener: (type, fn) => all[type]?.delete(fn),
    fire: (type, event) => [...(all[type] ?? [])].forEach((fn) => fn(event)),
    count: (type) => all[type]?.size ?? 0,
  };
}

/**
 * A plan of 1000 by 800 in a box 500 wide at (0, 100), 400 high unless sized,
 * so it fits at half size; the box scrolls as far as the plan (and the room
 * left under it) is larger than it.
 */
function card(more = {}) {
  const scroller = {
    style: {},
    clientWidth: 500,
    _left: 0,
    _top: 0,
    get scrollLeft() {
      return this._left;
    },
    set scrollLeft(v) {
      this._left = Math.max(0, Math.min(1000 * scale() - 500, v));
    },
    get scrollTop() {
      return this._top;
    },
    set scrollTop(v) {
      this._top = Math.max(0, Math.min((800 + (parseFloat(plan.style.marginBlockEnd) || 0)) * scale() - tall(), v));
    },
    querySelector: () => plan,
    querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 100, width: 500, height: tall() }),
  };
  const tall = () => parseFloat(scroller.style.height) || 400;
  const plan = { style: {}, dataset: { floor: "g", scale: "0.5", height: "800" }, getBoundingClientRect: () => ({ left: -scroller._left, top: 100 - scroller._top }) };
  const scale = () => Number(plan.dataset.scale);
  const root = {
    ...listeners(),
    activeElement: null,
    querySelector: (s) => (s.endsWith(".scroller") ? scroller : null),
    querySelectorAll: (s) => (s.endsWith(".scroller") ? [scroller] : []),
  };
  const attrs = new Set();
  const el = {
    shadowRoot: root,
    _fitted: 0.5,
    _zoom: null,
    _drawn: true,
    _frames: { g: { x: -2, z: -1 } },
    settled: 0,
    cancelled: 0,
    _applyScale: (s) => (plan.dataset.scale = String(s)),
    _settleZoom() {
      this.settled += 1;
    },
    toggleAttribute: (name, on) => (on ? attrs.add(name) : attrs.delete(name)),
    hasAttribute: (name) => attrs.has(name),
    ...more,
  };
  return { el, plan, scroller, root };
}

/** The plan's point (its own px) under a point of the window. */
const under = ({ plan }, [x, y]) => {
  const at = plan.getBoundingClientRect();
  return [(x - at.left) / Number(plan.dataset.scale), (y - at.top) / Number(plan.dataset.scale)];
};
const near = (a, b) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 0.01, `${a} is not ${b}`));

test("unzoomed the whole frame fits: stacked, within the screen", () => {
  // Beside the right-hand place: the space it has, and no smallest size.
  assert.equal(fitScale({}, [1000, 500], 300, { clientHeight: 400 }, false), 0.3);
  assert.equal(fitScale({}, [500, 2000], 800, { clientHeight: 400 }, false), 0.2);
  assert.equal(fitScale({}, [100, 100], 800, { clientHeight: 400 }, false), MAX_SCALE);
  // Stacked: what the screen has below the plan's top, however far it's scrolled.
  globalThis.innerHeight = 800;
  const el = { shadowRoot: {} };
  const space = (top, scrolled = 0) => ({ getBoundingClientRect: () => ({ top: top - scrolled }), scrollTop: 0, parentNode: { scrollTop: scrolled } });
  assert.equal(fitScale(el, [500, 1184], 390, space(204), true), 0.5);
  assert.equal(fitScale(el, [500, 1184], 390, space(204, 150), true), 0.5);
  // Wider than tall: the width decides.
  assert.equal(fitScale(el, [1000, 500], 390, space(204), true), 0.39);
  // Hardly any height left, as on a phone on its side: not drawn lower than this.
  assert.equal(fitScale(el, [500, 800], 800, space(700), true), 0.25);
  delete globalThis.innerHeight;
});

test("zoomed, the size outlives a new fit; at the fit it's the plan unzoomed", () => {
  const el = { _zoom: { scale: 1.2, x: 1, z: 1 } };
  assert.equal(zoomScale(el, 0.4), 1.2);
  assert.equal(el._fitted, 0.4);
  // Never more than four times the fit, or than the largest size drawn.
  el._zoom = { scale: 9 };
  assert.equal(zoomScale(el, 1), 4);
  assert.equal(zoomScale(el, 0.2), MAX_SCALE);
  // The window grew past what was looked at.
  el._zoom = { scale: 0.7 };
  assert.equal(zoomScale(el, 0.7), 0.7);
  assert.equal(el._zoom, null);
});

test("zooming keeps the point under the fingers, and stops at both ends", () => {
  const made = card();
  const { el, plan, scroller } = made;
  const was = under(made, [200, 260]);
  zoomTo(el, 1.5, [200, 260]);
  assert.equal(plan.dataset.scale, "1.5");
  near(under(made, [200, 260]), was);
  assert.equal(el.hasAttribute("zoomed"), true);
  // Remembered in metres: the middle of the box, from the frame's corner.
  near([el._zoom.x, el._zoom.z], [-2 + under(made, [250, 300])[0] / 72, -1 + under(made, [250, 300])[1] / 72]);
  zoomTo(el, 99, [200, 260]);
  assert.equal(plan.dataset.scale, "2");
  zoomTo(el, 0, [200, 260]);
  assert.deepEqual([el._zoom, plan.dataset.scale, scroller.scrollLeft, el.hasAttribute("zoomed")], [null, "0.5", 0, false]);
});

test("a redraw, another frame and another floor show the same place", () => {
  const made = card();
  const { el, plan, scroller } = made;
  zoomTo(el, 1.5, [400, 400]);
  const looked = under(made, [250, 300]);
  // A new scroller starts at the start.
  scroller._left = scroller._top = 0;
  placeZoom(el);
  near(under(made, [250, 300]), looked);
  // The frame grew a metre to the left: the same metres are in the middle.
  el._frames.g = { x: -3, z: -1 };
  placeZoom(el);
  near(under(made, [250, 300]), [looked[0] + 72, looked[1]]);
  // Stacked, the box keeps the fitted height; unzoomed it isn't scrolled.
  el.toggleAttribute("stacked", true);
  el._zoom = null;
  plan.dataset.scale = "0.5";
  placeZoom(el);
  assert.equal(scroller.style.height, "400px");
  el._zoom = null;
  plan.dataset.scale = "0.5";
  el.toggleAttribute("stacked", false);
  placeZoom(el);
  assert.deepEqual([scroller.style.height, scroller.scrollLeft, scroller.scrollTop], ["", 0, 0]);
});

/** A finger on the plan: on a room unless said otherwise. */
function finger(made, id, [x, y], { on = "room", type = "touch", time = 0 } = {}) {
  const target = {
    closest: (s) => {
      if (s === ".floors") return target;
      if (s === ".zoomer" || s === "[data-zoom]") return null;
      return on === "room" && s.includes(".room") ? target : null;
    },
  };
  const event = { pointerId: id, clientX: x, clientY: y, target, pointerType: type, button: 0, isPrimary: id === 1, timeStamp: time, detail: 1 };
  event.stopPropagation = () => (event.stopped = true);
  event.preventDefault = () => (event.prevented = true);
  return event;
}

/** The window's listeners, for one test. */
function onWindow(run) {
  const window = listeners();
  const was = [globalThis.addEventListener, globalThis.removeEventListener];
  [globalThis.addEventListener, globalThis.removeEventListener] = [window.addEventListener, window.removeEventListener];
  try {
    run(window);
  } finally {
    [globalThis.addEventListener, globalThis.removeEventListener] = was;
  }
}

/** What a click after the gesture reaches: false if it was swallowed. */
const tapped = (made, event) => {
  const click = { ...event, stopped: false };
  click.stopPropagation = () => (click.stopped = true);
  click.preventDefault = () => {};
  made.root.fire("click", click);
  return !click.stopped;
};

test("a pinch zooms about the fingers, gives back a drag and is never a tap", () => {
  onWindow((window) => {
    const made = card();
    const { el, plan } = made;
    const picked = [];
    Object.assign(el, { devices: true, picked: null, _cancelDrag: () => ((el.cancelled += 1), (el._cancelDrag = null)), dispatchEvent: (e) => picked.push(e) });
    wireZoom(el);
    const first = finger(made, 1, [200, 300]);
    made.root.fire("pointerdown", first);
    assert.equal(first.stopped, undefined);
    // The plan's own handlers picked the device the first finger came down on.
    el.picked = "sensor";
    const second = finger(made, 2, [300, 300]);
    made.root.fire("pointerdown", second);
    assert.deepEqual([second.stopped, el.cancelled, el.picked], [true, 1, null]);
    const was = under(made, [250, 300]);
    // Twice as far apart, and both fingers moved 20 down.
    window.fire("pointermove", finger(made, 1, [150, 320]));
    window.fire("pointermove", finger(made, 2, [350, 320]));
    assert.equal(plan.dataset.scale, "1");
    near(under(made, [250, 320]), was);
    assert.equal(el.settled, 0);
    window.fire("pointerup", finger(made, 2, [350, 320]));
    // The finger left neither pans on nor taps.
    const at = under(made, [250, 320]);
    window.fire("pointermove", finger(made, 1, [100, 100]));
    near(under(made, [250, 320]), at);
    window.fire("pointerup", finger(made, 1, [100, 100]));
    assert.equal(el.settled, 1);
    assert.equal(window.count("pointermove"), 0);
    assert.equal(tapped(made, first), false);
  });
});

test("one finger pans a zoomed plan; unzoomed, or dragging, it doesn't", () => {
  onWindow((window) => {
    const made = card();
    const { el, scroller } = made;
    wireZoom(el);
    const swipe = (from, to) => {
      made.root.fire("pointerdown", finger(made, 1, from));
      window.fire("pointermove", finger(made, 1, to));
      window.fire("pointerup", finger(made, 1, to));
    };
    swipe([200, 300], [100, 200]);
    assert.deepEqual([scroller.scrollLeft, tapped(made, finger(made, 1, [0, 0]))], [0, true]);
    zoomTo(el, 1.5, [250, 300]);
    const [left, top] = [scroller.scrollLeft, scroller.scrollTop];
    swipe([200, 300], [150, 270]);
    assert.deepEqual([scroller.scrollLeft - left, scroller.scrollTop - top], [50, 30]);
    assert.equal(tapped(made, finger(made, 1, [0, 0])), false);
    // A small shake is still a tap, and a corner being dragged moves alone.
    swipe([200, 300], [204, 303]);
    assert.equal(tapped(made, finger(made, 1, [0, 0])), true);
    el._cancelDrag = () => {};
    const held = scroller.scrollLeft;
    swipe([200, 300], [100, 300]);
    assert.equal(scroller.scrollLeft, held);
  });
});

test("a double tap on empty plan zooms there, and again shows the whole plan", () => {
  onWindow((window) => {
    const made = card();
    const { el } = made;
    wireZoom(el);
    const tap = (time, more = {}) => {
      made.root.fire("pointerdown", finger(made, 1, [200, 300], { on: "empty", time, ...more }));
      window.fire("pointerup", { ...finger(made, 1, [200, 300], { on: "empty", time, ...more }), type: "pointerup" });
    };
    const up = window.fire;
    window.fire = (type, event) => up(type, { ...event, type });
    tap(1000, { on: "room" });
    tap(1100, { on: "room" });
    assert.equal(el._zoom, null);
    tap(2000);
    tap(3000);
    assert.equal(el._zoom, null);
    tap(3100);
    assert.equal(el._zoom.scale, 1.25);
    tap(4000);
    tap(4100);
    assert.equal(el._zoom, null);
  });
});

test("+ - and 0 zoom with the focus on the plan, never while tracing", () => {
  const { el } = card();
  const press = (key, more = {}, target = { closest: (s) => (s === ".floors" ? {} : null) }) => zoomKey(el, { key, target, preventDefault() {}, ...more });
  assert.equal(press("+"), true);
  assert.equal(el._zoom.scale, 0.8);
  assert.equal(press("-"), true);
  assert.equal(el._zoom, null);
  press("=");
  assert.equal(press("0"), true);
  assert.equal(el._zoom, null);
  assert.equal(press("+", { ctrlKey: true }), false);
  assert.equal(press("+", {}, { closest: () => null }), false);
  el._trace = {};
  assert.equal(press("+"), false);
});

/** A device on the plan at a point, in the plan's px. */
function device(x, y) {
  const set = {};
  const classes = new Set();
  return {
    set, classes,
    dataset: {},
    style: { left: `${x}px`, top: `${y}px`, setProperty: (k, v) => (set[k] = v) },
    classList: { toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)), contains: (c) => classes.has(c) },
    querySelector: () => null,
  };
}

test("crowded on a small screen, icons shrink, readings go and reach is shared", () => {
  // Half size: 50 px apart on screen is 25.
  const nodes = [device(0, 0), device(50, 0), device(400, 0)];
  assert.deepEqual(sizeIcons(nodes, 0.5, true), [25 / 32, 25 / 32, 1]);
  assert.deepEqual(nodes.map((n) => n.classes.has("cramped")), [true, true, true]);
  // Neighbours reach to half way; one alone reaches a finger's worth (44 px).
  assert.equal(nodes[0].set["--reach"], "0px");
  assert.equal(nodes[2].set["--reach"], "-12px");
  // Never under 20 px, and full size with the room zoomed.
  assert.deepEqual(sizeIcons(nodes, 0.1, true).slice(0, 2), [20 / 32, 20 / 32]);
  assert.deepEqual(sizeIcons(nodes, 2, true), [1, 1, 1]);
  assert.equal(nodes[0].classes.has("cramped"), false);
  // A desktop's is left alone.
  assert.deepEqual(sizeIcons(nodes, 0.5, false), [1, 1, 1]);
  assert.equal(nodes[0].set["--size"], "");
});

test("a name there's no space for on a phone is left out, and comes back", () => {
  const text = () => ({ textContent: "", style: {}, attributes: {}, setAttribute() {}, getComputedTextLength() { return this.textContent.length * 8; } });
  const name = text();
  const detail = text();
  const group = { dataset: { room: "r" }, style: { setProperty() {} }, querySelector: (s) => (s === ".name" ? name : detail), getAttribute: () => "room" };
  const plan = { dataset: { floor: "g", scale: "0.25" }, querySelectorAll: (s) => (s === ".room" ? [group] : []), querySelector: () => null };
  const el = {
    hasAttribute: (a) => a === "stacked",
    shadowRoot: { querySelector: () => plan },
    // 2 m square: 144 px of the plan, 36 on screen.
    _views: [{ origin: { x: 0, z: 0 }, floor: { id: "g", rooms: [{ id: "r", name: "Utility room", points: [[0, 0], [2, 0], [2, 2], [0, 2]], label: [1, 1] }] } }],
  };
  layoutLabels(el);
  assert.equal(name.style.display, "");
  plan.dataset.scale = "0.1";
  layoutLabels(el);
  assert.deepEqual([name.style.display, detail.style.display], ["none", "none"]);
  plan.dataset.scale = "1";
  layoutLabels(el);
  assert.deepEqual([name.style.display, name.textContent], ["", "Utility room"]);
  // On a desktop it's cut short, as it was.
  el.hasAttribute = () => false;
  plan.dataset.scale = "0.1";
  layoutLabels(el);
  assert.equal(name.style.display, "");
});

test("stacked and zoomed, the box grows with the plan and the pinched point stays", () => {
  const made = card({ _tall: 600 });
  const { el, plan, scroller } = made;
  el.toggleAttribute("stacked", true);
  const tall = () => parseFloat(scroller.style.height);
  // Fitted: the box is the plan's height, and the button column would spill.
  placeZoom(el);
  assert.equal(tall(), 400);
  // Low in the box, so there's far more above than below; fingers still down.
  const was = under(made, [250, 450]);
  const pinched = (scale) => zoomTo(el, scale, [250, 450], { settle: false });
  pinched(0.6);
  assert.equal(tall(), 480);
  near(under(made, [250, 450]), was);
  // No higher than the screen has below the plan.
  pinched(1.5);
  assert.equal(tall(), 600);
  near(under(made, [250, 450]), was);
  // Room is left under a plan shorter than what the point needs, and no more.
  assert.equal(plan.style.marginBlock, "0");
  pinched(0.6);
  near(under(made, [250, 450]), was);
  assert.equal(parseFloat(plan.style.marginBlockEnd), scroller.scrollTop / 0.6);
  // Never lower than the buttons need, on a short wide plan.
  plan.dataset.height = "100";
  el._tall = 60;
  zoomTo(el, 0.9, [250, 110]);
  assert.equal(tall(), 144);
  // Unzoomed it's the fit's again, with nothing left under the plan.
  zoomTo(el, 0, [250, 110]);
  assert.deepEqual([scroller.style.height, plan.style.marginBlock, scroller.scrollTop], ["50px", "", 0]);
});

/** A box that says where it was told to scroll, and a button column. */
function focusing(bar, { coarse = false } = {}) {
  const made = card();
  const { el, scroller, root } = made;
  const focused = [];
  const zoomer = { display: bar };
  const plus = { parentNode: zoomer, focus: () => focused.push("plus") };
  scroller.focus = () => focused.push("plan");
  const query = root.querySelector;
  root.querySelector = (s) => (s === '[data-zoom="in"]' ? plus : query(s));
  return { ...made, focused, zoomer, scroller, el, coarse };
}

test("the focus on a button that goes moves to +; one that stays keeps it", () => {
  for (const [stacked, key, to] of [[true, "0", ["plus"]], [false, "-", []], [true, "+", []]]) {
    const made = focusing("flex");
    made.el.toggleAttribute("stacked", stacked);
    zoomTo(made.el, 0.8, [200, 300]);
    made.root.activeElement = { dataset: { zoom: "out" } };
    // With the focus on a button the keys work all the same.
    const target = { closest: (s) => (s === ".floors" || s.includes(".zoomer") ? {} : null) };
    assert.equal(zoomKey(made.el, { key, target, preventDefault() {} }), true);
    assert.deepEqual(made.focused, to, `${stacked} ${key}`);
  }
});

test("a wheel's notch is a step, not a leap, and a pinch's small ones pass whole", () => {
  const made = card();
  const { el, plan, root, scroller } = made;
  wireZoom(el);
  const target = { closest: (s) => (s === ".floors" ? {} : null) };
  const wheel = (more) => {
    const event = { target, clientX: 200, clientY: 300, deltaX: 0, deltaY: 0, ctrlKey: true, deltaMode: 0, preventDefault: () => (event.prevented = true), ...more };
    root.fire("wheel", event);
    return event;
  };
  // Unzoomed there's nothing further out, or to the side: the page scrolls.
  assert.equal(wheel({ ctrlKey: false, deltaY: 100 }).prevented, undefined);
  assert.equal(wheel({ ctrlKey: false, deltaX: -100, deltaY: -10 }).prevented, undefined);
  assert.equal(el._zoom, null);
  // Scrolling zooms, with or without Ctrl (#1068), and all the way out again.
  assert.equal(wheel({ ctrlKey: false, deltaY: -120 }).prevented, true);
  near([Number(plan.dataset.scale)], [0.5 * Math.exp(0.25)]);
  assert.equal(wheel({ ctrlKey: false, deltaY: 120 }).prevented, true);
  assert.equal(el._zoom, null);
  wheel({ deltaY: -120 });
  near([Number(plan.dataset.scale)], [0.5 * Math.exp(0.25)]);
  wheel({ deltaY: -4 });
  near([Number(plan.dataset.scale)], [0.5 * Math.exp(0.29)]);
  // Three lines, as Firefox says a notch.
  wheel({ deltaY: -3, deltaMode: 1 });
  near([Number(plan.dataset.scale)], [0.5 * Math.exp(0.54)]);
  // Zoomed, a sideways one moves about, and the place is remembered.
  const [left, x] = [scroller.scrollLeft, el._zoom.x];
  assert.equal(wheel({ ctrlKey: false, deltaX: 2, deltaMode: 1 }).prevented, true);
  assert.equal(scroller.scrollLeft, left + 32);
  near([el._zoom.x], [x + 32 / el._zoom.scale / 72]);
});

test("one roll of the wheel: small steps add up, and the page never jumps at its end (#1068)", () => {
  const made = card();
  const { el, plan, root, scroller } = made;
  wireZoom(el);
  const target = { closest: (s) => (s === ".floors" ? {} : null) };
  const wheel = (timeStamp, more) => {
    const event = { target, clientX: 200, clientY: 300, deltaX: 0, deltaY: 0, deltaMode: 0, timeStamp, preventDefault: () => (event.prevented = true), ...more };
    root.fire("wheel", event);
    return Boolean(event.prevented);
  };
  // Each too small to show alone.
  for (let i = 0; i < 5; i += 1) wheel(1000 + i * 16, { deltaY: -0.5 });
  near([Number(plan.dataset.scale)], [0.5 * Math.exp(0.025)]);
  // Out to the whole plan, and the glide after it is still the plan's.
  assert.equal(wheel(1100, { deltaY: 100 }), true);
  assert.equal(el._zoom, null);
  assert.equal(wheel(1200, { deltaY: 40 }), true);
  assert.equal(wheel(1350, { deltaY: 5 }), true);
  // After a pause the page scrolls again.
  assert.equal(wheel(1700, { deltaY: 100 }), false);
  // Shift with an unturned wheel goes sideways only.
  wheel(3000, { deltaY: -100 });
  const [left, top] = [scroller.scrollLeft, scroller.scrollTop];
  wheel(3010, { deltaY: 30, shiftKey: true });
  assert.deepEqual([scroller.scrollLeft, scroller.scrollTop], [left + 30, top]);
  // A drag isn't zoomed from under the pointer.
  const scale = plan.dataset.scale;
  el._dragging = true;
  assert.equal(wheel(3020, { deltaY: -100 }), true);
  assert.equal(plan.dataset.scale, scale);
});

test("a scroll the browser made, as for focus, is remembered", () => {
  const made = card();
  const { el, scroller, root } = made;
  wireZoom(el);
  zoomTo(el, 1.5, [250, 300]);
  const x = el._zoom.x;
  scroller.scrollLeft += 72 * 1.5;
  root.fire("scroll", { target: scroller });
  near([el._zoom.x], [x + 1]);
});

/** A node that keeps one of each listener, as the DOM does. */
function node() {
  const all = listeners();
  return { ...all, closest: (s) => (s === ".floors" ? {} : null) };
}

test("two fingers on one node are held until both have left it", () => {
  const { el, root } = card();
  wireZoom(el);
  for (const end of ["touchend", "touchcancel"]) {
    const on = node();
    // The second finger's touch is kept from the page as it lands.
    const start = (n) => {
      let stopped = false;
      root.fire("touchstart", { target: on, touches: Array(n), stopPropagation: () => (stopped = true), preventDefault() {} });
      assert.equal(stopped, n > 1);
    };
    const touch = (left) => {
      const event = { touches: [1, 2], cancelable: true, stopPropagation: () => (event.stopped = true), preventDefault: () => (event.prevented = true) };
      on.fire("touchmove", event);
      return Boolean(event.prevented && event.stopped) === left;
    };
    start(1);
    start(2);
    assert.equal(on.count("touchmove"), 1);
    assert.ok(touch(true), "two fingers are neither a scroll nor the page's");
    on.fire(end, { targetTouches: [1], currentTarget: on });
    assert.ok(touch(true), "one still down");
    on.fire(end, { targetTouches: [], currentTarget: on });
    assert.deepEqual([on.count("touchmove"), on.count("touchend"), on.count("touchcancel")], [0, 0, 0]);
  }
  // Unzoomed, one finger is left to scroll the page; zoomed, the plan's.
  const on = node();
  let stopped = 0;
  const one = { touches: [1], stopPropagation: () => (stopped += 1) };
  root.fire("touchstart", { target: on, ...one });
  assert.equal(stopped, 0);
  el._zoom = {};
  on.fire("touchmove", one);
  assert.equal(stopped, 1);
});

test("a press on a zoom button starts no gesture, and reaches no one else", () => {
  onWindow((window) => {
    const { el, root } = card();
    wireZoom(el);
    const target = { closest: (s) => (s === ".zoomer" || s === ".floors" ? {} : null) };
    let stopped = false;
    root.fire("pointerdown", { target, pointerId: 1, button: 0, isPrimary: true, stopPropagation: () => (stopped = true) });
    assert.deepEqual([stopped, window.count("pointermove")], [true, 0]);
  });
});

test("unzoomed every button shows, but stacked only +, and those of no use say so", () => {
  const made = card();
  const { el, root } = made;
  const buttons = ["in", "out", "all"].map((zoom) => ({ dataset: { zoom }, set: {}, setAttribute(k, v) { this.set[k] = v; } }));
  const bar = { style: {}, querySelectorAll: () => buttons };
  const space = { append() {}, querySelector: () => bar, getBoundingClientRect: () => ({ left: 0, top: 0, right: 500, bottom: 400 }) };
  const query = root.querySelector;
  root.querySelector = (s) => (s === ".floors" ? space : query(s));
  const was = globalThis.document;
  globalThis.document = {};
  try {
    const shown = () => buttons.filter((b) => !b.hidden).map((b) => b.dataset.zoom);
    const off = () => buttons.map((b) => b.set["aria-disabled"]);
    placeZoom(el);
    assert.deepEqual([shown(), off()], [["in", "out", "all"], ["false", "true", "true"]]);
    el.toggleAttribute("stacked", true);
    placeZoom(el);
    assert.deepEqual(shown(), ["in"]);
    el.toggleAttribute("stacked", false);
    zoomTo(el, 99, [200, 300], { settle: false });
    placeZoom(el);
    assert.deepEqual([shown(), off()], [["in", "out", "all"], ["true", "false", "false"]]);
  } finally {
    globalThis.document = was;
  }
});

test("a phone on its side is short, and the screen is measured with the bars showing", () => {
  const probe = { style: {}, clientHeight: 0, remove() {} };
  const was = [globalThis.document, globalThis.getComputedStyle, globalThis.matchMedia, globalThis.innerHeight];
  globalThis.document = { createElement: () => probe };
  globalThis.getComputedStyle = () => ({ paddingBlockEnd: "20px" });
  const el = { shadowRoot: { append() {} } };
  const at = (height, coarse) => {
    probe.clientHeight = height + 20;
    globalThis.matchMedia = () => ({ matches: coarse });
    return shortScreen(el);
  };
  try {
    assert.deepEqual([at(390, true), at(720, true), at(390, false)], [true, false, false]);
    assert.match(probe.style.cssText, /height:100svh.*safe-area-inset-bottom/);
    // The browser's small height less the safe area, not the window's.
    globalThis.innerHeight = 900;
    probe.clientHeight = 720;
    const space = { getBoundingClientRect: () => ({ top: 200 }) };
    assert.equal(fitScale(el, [500, 952], 800, space, true), 0.5);
    assert.equal(el._tall, 476);
  } finally {
    [globalThis.document, globalThis.getComputedStyle, globalThis.matchMedia, globalThis.innerHeight] = was;
  }
});

/** A stacked plan just pinched low in its box: 70 px spare under it. */
function pinched(window, more = {}) {
  const made = card({ _tall: 600, ...more });
  const { el, root } = made;
  el.toggleAttribute("stacked", true);
  placeZoom(el);
  wireZoom(el);
  root.fire("pointerdown", finger(made, 1, [220, 450]));
  root.fire("pointerdown", finger(made, 2, [280, 450]));
  window.fire("pointermove", finger(made, 1, [214, 450]));
  window.fire("pointermove", finger(made, 2, [286, 450]));
  made.lift = () => {
    window.fire("pointerup", finger(made, 2, [286, 450]));
    window.fire("pointerup", finger(made, 1, [214, 450]));
  };
  return made;
}

/** Room showing under a plan that has some of itself hidden above. */
const blank = ({ plan, scroller }) =>
  Math.max(0, scroller.scrollTop - Math.max(0, 800 * Number(plan.dataset.scale) - parseFloat(scroller.style.height)));

/** What's remembered is what's in the middle of the box. */
function middled(made) {
  const { el, plan, scroller } = made;
  const [x, y] = under(made, [250, 100 + parseFloat(scroller.style.height) / 2]);
  near([el._zoom.x, el._zoom.z], [-2 + x / 72, -1 + y / 72]);
}

test("after a pinch the plan slides up over the room left under it", () => {
  frames.clear();
  onWindow((window) => {
    const made = pinched(window);
    const { el, plan, scroller } = made;
    near([Number(plan.dataset.scale), blank(made)], [0.6, 70]);
    made.lift();
    // Nothing moves until a frame on: a drag just dropped is read where it was.
    near([blank(made)], [70]);
    draw(1000);
    draw(1090);
    assert.ok(blank(made) > 0 && blank(made) < 35, `eased, ${blank(made)}`);
    draw(1180);
    assert.deepEqual([blank(made), plan.style.marginBlockEnd, frames.size], [0, "0px", 0]);
    middled(made);
    // Neither a redraw, its boxes new, nor another floor brings it back.
    scroller._left = scroller._top = 0;
    placeZoom(el);
    assert.deepEqual([blank(made), plan.style.marginBlockEnd], [0, "0px"]);
    el._frames.g = { x: -3, z: -2 };
    placeZoom(el);
    assert.deepEqual([blank(made), plan.style.marginBlockEnd], [0, "0px"]);
  });
});

test("a redraw during the slide lets it finish", () => {
  frames.clear();
  onWindow((window) => {
    const made = pinched(window);
    made.lift();
    draw(1000);
    draw(1090);
    const left = blank(made);
    placeZoom(made.el);
    near([blank(made)], [left]);
    draw(1180);
    assert.equal(blank(made), 0);
  });
});

test("with reduced motion the plan goes there at once", () => {
  frames.clear();
  const was = globalThis.matchMedia;
  globalThis.matchMedia = (query) => ({ matches: query.includes("reduced-motion") });
  try {
    onWindow((window) => {
      const made = pinched(window);
      made.lift();
      draw(1000);
      assert.deepEqual([blank(made), frames.size], [0, 0]);
    });
  } finally {
    globalThis.matchMedia = was;
  }
});

test("a press on a zoom button, or with another mouse button, lets the slide finish", () => {
  for (const more of [
    { target: { closest: (s) => (s === ".zoomer" || s === ".floors" ? {} : null) } },
    { pointerType: "mouse", button: 2 },
  ]) {
    frames.clear();
    onWindow((window) => {
      const made = pinched(window);
      made.lift();
      draw(1000);
      draw(1060);
      assert.ok(blank(made) > 0);
      made.root.fire("pointerdown", { ...finger(made, 1, [200, 300]), stopPropagation() {}, ...more });
      draw(1200);
      assert.equal(blank(made), 0);
    });
  }
});

test("a finger stops the slide, pans no further into the room, and it goes on after", () => {
  frames.clear();
  onWindow((window) => {
    const made = pinched(window);
    const { scroller, root } = made;
    made.lift();
    draw(1000);
    draw(1060);
    const left = blank(made);
    assert.ok(left > 0);
    root.fire("pointerdown", finger(made, 1, [200, 300]));
    draw(2000);
    assert.deepEqual([blank(made), frames.size], [left, 0]);
    // Up, towards more of the room: none of it.
    window.fire("pointermove", finger(made, 1, [200, 200]));
    near([blank(made)], [left]);
    // Down takes it away, and it can't be had again.
    window.fire("pointermove", finger(made, 1, [200, 230]));
    near([blank(made)], [Math.max(0, left - 30)]);
    window.fire("pointermove", finger(made, 1, [200, 100]));
    near([blank(made)], [Math.max(0, left - 30)]);
    window.fire("pointerup", finger(made, 1, [200, 100]));
    draw(3000);
    draw(3200);
    assert.deepEqual([blank(made), made.plan.style.marginBlockEnd], [0, "0px"]);
    assert.ok(scroller.scrollTop >= 0);
  });
});

test("buttons, keys and a double tap go straight to where nothing is spare", () => {
  frames.clear();
  onWindow((window) => {
    const made = card({ _tall: 600 });
    const { el, plan, root } = made;
    el.toggleAttribute("stacked", true);
    placeZoom(el);
    wireZoom(el);
    const straight = (what) => {
      assert.ok(el._zoom, what);
      assert.deepEqual([blank(made), plan.style.marginBlockEnd, frames.size], [0, "0px", 0], what);
      middled(made);
    };
    const button = { closest: (s) => (s === "[data-zoom]" ? button : null), dataset: { zoom: "in" }, getAttribute: () => "false" };
    root.fire("click", { target: button, stopPropagation() {} });
    straight("button");
    zoomKey(el, { key: "0", target: { closest: (s) => (s === ".floors" ? {} : null) }, preventDefault() {} });
    zoomKey(el, { key: "+", target: { closest: (s) => (s === ".floors" ? {} : null) }, preventDefault() {} });
    straight("key");
    zoomTo(el, 0, [250, 300]);
    for (const time of [1000, 1100]) {
      root.fire("pointerdown", finger(made, 1, [200, 450], { on: "empty", time }));
      window.fire("pointerup", { ...finger(made, 1, [200, 450], { on: "empty", time }), type: "pointerup" });
    }
    straight("double tap");
  });
});

test("a wheel zoom slides into place once it has settled", () => {
  frames.clear();
  const was = [globalThis.setTimeout, globalThis.clearTimeout];
  let later = null;
  globalThis.setTimeout = (run) => ((later = run), 1);
  globalThis.clearTimeout = () => {};
  try {
    const made = card({ _tall: 600 });
    const { el, root } = made;
    el.toggleAttribute("stacked", true);
    placeZoom(el);
    wireZoom(el);
    const target = { closest: (s) => (s === ".floors" ? {} : null) };
    root.fire("wheel", { target, clientX: 250, clientY: 450, deltaX: 0, deltaY: -25, ctrlKey: true, deltaMode: 0, preventDefault() {} });
    assert.ok(blank(made) > 0);
    later();
    draw(1000);
    draw(1200);
    assert.equal(blank(made), 0);
  } finally {
    [globalThis.setTimeout, globalThis.clearTimeout] = was;
  }
});
