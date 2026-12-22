// A shut door doesn't look open (#1013): each state has its own shape, so
// colour isn't needed to tell them apart, and it follows the sensor.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync(css) {
    this.css = css;
  }
};

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { openingLegend, openingsLayer } = await import(`${panel}/floor-plan-openings.js`);
const styles = await import(`${panel}/floor-plan-styles.js`);

const css = Object.values(styles)
  .map((s) => (typeof s === "string" ? s : (s?.css ?? "")))
  .join("\n")
  .replace(/\/\*[\s\S]*?\*\//g, "");

/** Whether the stylesheet shows a part of an opening in a state ("" for no reading). */
function shown(part, state) {
  let display = "inline";
  let weight = -1;
  for (const [, selectors, body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const value = body.match(/(?:^|;)\s*display:\s*(\w+)/)?.[1];
    if (!value) continue;
    for (const selector of selectors.split(",")) {
      const match = selector.trim().match(/^\.opening(\.is-\w+)? \.(\w+)$/);
      if (!match || match[2] !== part || (match[1] && match[1] !== `.${state}`)) continue;
      const specific = match[1] ? 1 : 0;
      if (specific >= weight) [display, weight] = [value, specific];
    }
  }
  return display !== "none";
}

const WALL = 0.1;
const floor = (type, more = {}) => ({
  rooms: [{ id: "a", name: "Hall", points: [[0, 0], [4, 0], [4, 3], [0, 3]] }],
  openings: [{ id: "d", room_id: "a", edge: 0, offset: 2, width: 0.9, type, contact: "binary_sensor.d", ...more }],
});
const svg = (type, more) => openingsLayer.svg({}, { floor: floor(type, more), px: (p) => p.map((v) => v * 100), wall: WALL });

/** The parts drawn for this kind of opening that can be seen in this state. */
const looks = (type, state) =>
  [...svg(type).matchAll(/<\w+ class="(\w+)"/g)].map((m) => m[1]).filter((part) => !["openings", "opening", "cut", "hit"].includes(part) && shown(part, state));

test("open, shut and no reading each look different, by shape", () => {
  assert.deepEqual(looks("door", ""), ["leaf", "swing"]);
  assert.deepEqual(looks("door", "is-open"), ["sector", "leaf", "swing"]);
  assert.deepEqual(looks("door", "is-shut"), ["bar"]);
  assert.deepEqual(looks("window", ""), ["frame", "glass"]);
  assert.deepEqual(looks("window", "is-open"), ["frame", "casement", "casement"]);
  assert.deepEqual(looks("window", "is-shut"), ["frame", "bar"]);
  assert.deepEqual(looks("garage", ""), ["garage"]);
  assert.deepEqual(looks("garage", "is-open"), ["overhead"]);
  assert.deepEqual(looks("garage", "is-shut"), ["bar"]);
});

test("a shut door's bar lies in the wall, across the whole doorway", () => {
  const bar = svg("door", { leaves: 2 }).match(/class="bar" x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)"/).slice(1).map(Number);
  assert.deepEqual(bar.map((v) => Math.round(v)), [155, -5, 245, -5]);
});

test("a door with a sensor is as big to press however it looks, an edited or unlinked one has none", () => {
  const hit = svg("door").match(/class="hit" points="([^"]+)"/)[1];
  assert.deepEqual(hit.split(" ").map((p) => p.split(",").map((v) => Math.round(Number(v)))), [[155, 12], [245, 12], [245, -22], [155, -22]]);
  for (const part of ["", "is-open", "is-shut"]) assert.equal(shown("hit", part), true);
  assert.doesNotMatch(svg("door", { contact: null }), /class="hit"/);
  assert.doesNotMatch(openingsLayer.svg({}, { floor: floor("door"), px: (p) => p, wall: WALL, editing: true }), /class="hit"/);
});

test("an opening follows its sensor", () => {
  const classes = new Set();
  let label = "";
  const node = {
    dataset: { entity: "binary_sensor.d", name: "Door" },
    classList: { toggle: (name, on) => (on ? classes.add(name) : classes.delete(name)) },
    setAttribute: (_, value) => (label = value),
  };
  const el = { _hass: { states: {} }, shadowRoot: { querySelectorAll: () => [node] } };
  for (const [state, is, said] of [
    ["on", ["is-open"], "open"],
    ["off", ["is-shut"], "shut"],
    ["opening", ["is-open"], "open"],
    ["closed", ["is-shut"], "shut"],
    ["unavailable", [], "unknown"],
    ["unknown", [], "unknown"],
    ["stopped", [], "unknown"],
    [undefined, [], "unknown"],
  ]) {
    el._hass.states = state ? { "binary_sensor.d": { state } } : {};
    openingsLayer.states(el);
    assert.deepEqual([[...classes], label], [is, `Door: ${said}`], String(state));
  }
});

test("the key shows the three looks only where a sensor can tell them apart", () => {
  assert.match(openingLegend({ floors: [floor("door")] }), /Open<\/span>[\s\S]*Shut<\/span>[\s\S]*No sensor reading/);
  assert.equal(openingLegend({ floors: [floor("door", { contact: null })] }), "");
});
