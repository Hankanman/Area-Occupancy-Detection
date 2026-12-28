// The Occupancy page's class takes its tabs' methods from the page-*.js
// modules with Object.assign (#1208), which would silently drop one of two
// that shared a name.
import assert from "node:assert/strict";
import test from "node:test";

test("no method name is defined twice across the page's class and modules", async () => {
  globalThis.HTMLElement = class {};
  globalThis.CSSStyleSheet = class {
    replaceSync() {}
  };
  globalThis.customElements = { get: () => undefined, define() {}, whenDefined: () => new Promise(() => {}) };
  // Note what the class has of its own, and each set of methods added to it.
  const assign = Object.assign;
  let own;
  let added;
  Object.assign = (target, ...sources) => {
    if (target?.constructor?.name === "AreaOccupancyPanel" && Object.hasOwn(target, "constructor")) {
      own = Object.getOwnPropertyNames(target);
      added = sources;
    }
    return assign(target, ...sources);
  };
  try {
    await import("../../custom_components/area_occupancy/frontend/panel/area-occupancy-panel.js");
  } finally {
    Object.assign = assign;
  }
  assert.ok(added?.length > 1);
  const names = [own, ...added.map((methods) => Object.keys(methods))].flat();
  assert.deepEqual(names.filter((name, i) => names.indexOf(name) !== i), []);
});
