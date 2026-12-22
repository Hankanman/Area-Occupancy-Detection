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
const { MAX_SCALE, fitScale, placeZoom, sizeIcons, wireZoom, zoomKey, zoomScale, zoomTo } = await import(`${PANEL}/floor-plan-zoom.js`);
const { layoutLabels } = await import(`${PANEL}/floor-plan-labels.js`);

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
 * A plan of 1000 by 800 in a box 500 by 400 at (0, 100), so it fits at half
 * size; the box scrolls as far as the plan is larger than it.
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
      this._top = Math.max(0, Math.min(800 * scale() - 400, v));
    },
    querySelector: () => plan,
    querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 100, width: 500, height: 400 }),
  };
  const plan = { dataset: { floor: "g", scale: "0.5" }, getBoundingClientRect: () => ({ left: -scroller._left, top: 100 - scroller._top }) };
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
  placeZoom(el, 800, false);
  near(under(made, [250, 300]), looked);
  // The frame grew a metre to the left: the same metres are in the middle.
  el._frames.g = { x: -3, z: -1 };
  placeZoom(el, 800, false);
  near(under(made, [250, 300]), [looked[0] + 72, looked[1]]);
  // Stacked, the box keeps the fitted height; unzoomed it isn't scrolled.
  placeZoom(el, 800, true);
  assert.equal(scroller.style.height, "400px");
  el._zoom = null;
  plan.dataset.scale = "0.5";
  placeZoom(el, 800, false);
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
