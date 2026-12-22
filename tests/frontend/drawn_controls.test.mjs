// The controls a layer puts round a floor's plan are drawn, each in its place.
import assert from "node:assert/strict";
import test from "node:test";

const PANEL = "../../custom_components/area_occupancy/frontend/panel";
globalThis.CSS ??= { escape: (v) => v };
globalThis.HTMLElement ??= class {};
globalThis.requestAnimationFrame ??= (run) => setImmediate(run);
const { DRAWN_LAYERS, renderDrawn } = await import(`${PANEL}/floor-plan-drawn.js`);

const square = [[0, 0], [4, 0], [4, 3], [0, 3]];

/** The drawn plan being edited, as HTML. */
function drawn(state = {}) {
  const node = () => ({ innerHTML: "", dataset: {}, style: {}, setAttribute() {}, toggleAttribute() {}, addEventListener() {}, focus() {}, querySelector: () => null, querySelectorAll: () => [] });
  const wrap = node();
  const el = {
    _outlines: true, _frames: {}, _live: new Map(), _saveSeq: 0, _fit() {}, _hass: { states: {}, user: { is_admin: true } },
    _plan: {
      source: "aod", neighbours: {}, placements: [], floors: [{ floor_id: "ground", name: "Ground" }], areas: [{ area_id: "k", area_name: "Kitchen", floor_id: "ground", neighbours: [] }],
      building: { floors: [{ id: "g", ha_floor: "ground", name: "Ground", rooms: [{ id: "k", area_id: "k", name: "Kitchen", points: square }], openings: [] }] },
    },
    _wrap: wrap,
    shadowRoot: { activeElement: null, contains: () => false, querySelector: (s) => (s === ".wrap" ? wrap : null), querySelectorAll: () => [] },
    ...state,
  };
  renderDrawn(el);
  return wrap.innerHTML || el.shadowRoot.innerHTML;
}

test("a room being drawn has its panel under the plan, to name and add it", () => {
  assert.doesNotMatch(drawn(), /trace-panel/);
  const html = drawn({ _trace: { floor: "g", points: square, closed: true, rooms: ["k"], what: "", name: "" } });
  assert.match(html, /class="scroller"[\s\S]*trace-panel[\s\S]*data-trace="add"[^>]*>Add room</);
});
