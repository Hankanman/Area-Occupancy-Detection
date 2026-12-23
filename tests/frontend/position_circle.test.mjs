// The rough circle of where in its room a phone or tag is (#1077): what is
// drawn from what the server pushes, and when nothing is.
import assert from "node:assert/strict";
import { test } from "node:test";

import { layoutCarried } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-carried.js";
import { DRAWN_LAYERS } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-drawn.js";
import { placementsLayer } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-placements.js";
import { drawPositions, positionsLayer, positionsLegend, unwatchPositions } from "../../custom_components/area_occupancy/frontend/panel/floor-plan-position.js";
import { receiverNote, sensorsNote } from "../../custom_components/area_occupancy/frontend/panel/placement-edit.js";

globalThis.CSS ??= { escape: (s) => String(s) };

const ROOM = { id: "k", area_id: "kitchen", points: [[0, 0], [4, 0], [4, 4], [0, 4]] };
const SAID = { device_id: "a", area_id: "kitchen", floor_id: "g", room_id: "k", x: 1, z: 1, radius: 1 };
const HERE = [{ id: "a", areaId: "kitchen" }];

const element = (attributes) => ({
  attributes: { ...attributes },
  classes: new Set(),
  getAttribute(name) {
    return this.attributes[name] ?? null;
  },
  setAttribute(name, value) {
    this.attributes[name] = value;
  },
  get classList() {
    return { toggle: (name, on) => (on ? this.classes.add(name) : this.classes.delete(name)) };
  },
});

/** A plan at 72 px to the metre with one marker, its row centred on (200, 300). */
function page(more = {}) {
  const marker = Object.assign(element({ title: "Phone: Kitchen", "aria-label": "Phone, in Kitchen" }), {
    offsetLeft: 0,
    offsetWidth: 60,
    parentElement: { offsetWidth: 60, style: { left: "200px", top: "300px" } },
  });
  const layer = { innerHTML: "" };
  const shown = { marker };
  const plan = {
    dataset: { scale: "1" },
    querySelector: (s) => (s === "g.positions" ? layer : s.startsWith(".carried-row") ? shown.marker : null),
    querySelectorAll: () => (shown.marker ? [shown.marker] : []),
  };
  const sent = { subscribed: [], stopped: 0 };
  const el = {
    _plan: { positions: true, carried: [{}] },
    _views: [{ floor: { id: "g", rooms: [ROOM] }, px: ([x, z]) => [x * 72, z * 72], origin: { x: 0, z: 0 } }],
    _hass: {
      connection: {
        subscribeMessage: (callback, message) => {
          sent.subscribed.push(message);
          sent.say = (positions) => callback({ positions });
          return Promise.resolve(() => (sent.stopped += 1));
        },
      },
    },
    shadowRoot: { querySelector: () => plan },
    ...more,
  };
  const draw = (devices = HERE) => drawPositions(el, devices, () => draw(devices));
  return { el, layer, marker, shown, sent, draw };
}

test("a circle as big as the doubt, clipped to the room, tied to its marker", () => {
  const { layer, marker, sent, draw } = page();
  draw();
  assert.deepEqual(sent.subscribed, [{ type: "area_occupancy/floor_plan/positions" }]);
  assert.equal(layer.innerHTML, "");
  sent.say([SAID]);
  assert.match(layer.innerHTML, /<circle class="rough" cx="72.0" cy="72.0" r="72.0"/);
  assert.match(layer.innerHTML, /<clipPath id="rough-0-0"><path d="M0.0,0.0[^"]*"><\/path><\/clipPath>/);
  assert.match(layer.innerHTML, /<g clip-path="url\(#rough-0-0\)"><circle/);
  // From a marker outside it to the circle's edge, never to its middle.
  const [, x1, y1, x2, y2] = layer.innerHTML.match(/x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)"/).map(Number);
  assert.deepEqual([x1, y1], [200, 300]);
  assert.ok(Math.abs(Math.hypot(x2 - 72, y2 - 72) - 72) < 0.2, `ends at ${x2}, ${y2}`);
  assert.ok(marker.classes.has("rough"));
  assert.match(marker.attributes["aria-label"], /in Kitchen\. Shaded circle: a rough guess, often well out$/);
  draw();
  assert.equal(sent.subscribed.length, 1);
});

test("a circle round its own marker needs no line, and one alone no name", () => {
  const { layer, sent, draw } = page();
  draw();
  sent.say([{ ...SAID, x: 2.8, y: 0, z: 4.2, radius: 1 }]);
  assert.match(layer.innerHTML, /<circle/);
  assert.doesNotMatch(layer.innerHTML, /<line|<text/);
});

test("two circles in a room each carry their device's name", () => {
  const { layer, sent, draw } = page();
  const devices = [{ id: "a", areaId: "kitchen", label: "<Robin>" }, { id: "b", areaId: "kitchen", label: "Keys" }];
  draw(devices);
  sent.say([SAID, { ...SAID, device_id: "b", x: 3 }]);
  assert.deepEqual([...layer.innerHTML.matchAll(/<text class="rough-name"[^>]*>([^<]*)</g)].map((m) => m[1]), ["&lt;Robin&gt;", "Keys"]);
});

test("with no answer the marker and plan are as they were", () => {
  const { layer, marker, sent, draw } = page();
  draw();
  sent.say([SAID]);
  sent.say([]);
  assert.equal(layer.innerHTML, "");
  assert.equal(marker.classes.has("rough"), false);
  assert.deepEqual(marker.attributes, { title: "Phone: Kitchen", "aria-label": "Phone, in Kitchen" });
});

test("no circle without its marker on show, or in another room than the marker's", () => {
  const { layer, shown, sent, draw } = page();
  draw();
  sent.say([{ ...SAID, area_id: "hall" }]);
  assert.equal(layer.innerHTML, "");
  sent.say([{ ...SAID, floor_id: "up" }]);
  assert.equal(layer.innerHTML, "");
  // The marker has moved on to another room since the server looked.
  draw([{ id: "a", areaId: "hall" }]);
  sent.say([SAID]);
  draw([{ id: "a", areaId: "hall" }]);
  assert.equal(layer.innerHTML, "");
  // Folded away under "+2", or never drawn: nothing to tie it to.
  shown.marker = null;
  draw();
  assert.equal(layer.innerHTML, "");
});

test("nothing is asked for without positions, while editing or once taken off the page", async () => {
  for (const more of [{ _plan: { carried: [{}] } }, { _outlines: true }, { devices: true }, { isConnected: false }]) {
    const { sent, draw } = page(more);
    draw();
    assert.deepEqual(sent.subscribed, []);
  }
  const { el, layer, sent, draw } = page();
  draw();
  unwatchPositions(el);
  sent.say([SAID]);
  assert.equal(layer.innerHTML, "");
  await Promise.resolve();
  assert.equal(sent.stopped, 1);
});

test("the layer and legend are only there where circles can be", () => {
  const view = { floor: { id: "g" } };
  assert.match(positionsLayer.svg({ _plan: { positions: true } }, view), /class="positions"/);
  assert.match(positionsLegend({ _plan: { positions: true, carried: [{}] } }), /often well out/);
  for (const el of [{ _plan: {} }, { _plan: { positions: true, carried: [{}] }, devices: true }]) {
    assert.equal(positionsLayer.svg(el, view), "");
    assert.equal(positionsLegend(el), "");
  }
});

test("an admin is told which sensors to turn on, escaped, with the device's page", () => {
  const data = { distance_sensors: [{ device_id: "a/b", name: "<Robin>", sensors: ["Distance to Hall", "Distance to Study"] }] };
  const note = sensorsNote(data);
  assert.match(note, /To show roughly where &lt;Robin&gt; is in a room, turn on: Distance to Hall, Distance to Study\./);
  assert.match(note, /href="\/config\/devices\/device\/a%2Fb" data-navigate/);
  // Another tool's plan says it beside the plan.
  assert.match(receiverNote(data), /class="secondary" slot="side">To show roughly/);
  assert.equal(sensorsNote({}), "");
});

test("the plan's own layers draw it, and the markers' layout asks for it", () => {
  const at = DRAWN_LAYERS.indexOf(positionsLayer);
  assert.ok(at >= 0 && at < DRAWN_LAYERS.indexOf(placementsLayer), "under the icons");
  const { el, sent } = page();
  el._plan.carried = [{ device_id: "a", name: "Phone", people: [] }];
  el._hass.states = {};
  el.shadowRoot = { querySelector: () => null };
  layoutCarried(el);
  assert.deepEqual(sent.subscribed, [{ type: "area_occupancy/floor_plan/positions" }]);
});
