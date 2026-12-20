// Home Assistant's entity picker in the sensor sheet (frontend/panel/setup.js):
// loaded on demand, with the plain list as the fallback.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSSStyleSheet ??= class {
  replaceSync() {}
};

// The module registers its sheet as a custom element on import.
globalThis.HTMLElement ??= class {};
const defined = new Set();
globalThis.customElements = {
  get: (name) => (defined.has(name) ? {} : undefined),
  define: () => {},
};

const { loadEntityPicker } = await import("../../custom_components/area_occupancy/frontend/panel/setup.js");

test("an already defined picker needs no loading", async () => {
  defined.add("ha-entity-picker");
  globalThis.window = {};
  assert.equal(await loadEntityPicker(), true);
  defined.clear();
});

test("asks a card editor to load the picker", async () => {
  let asked = 0;
  class Card {
    static async getConfigElement() {
      asked += 1;
      defined.add("ha-entity-picker");
    }
  }
  globalThis.window = { loadCardHelpers: async () => ({ createCardElement: async () => new Card() }) };
  assert.equal(await loadEntityPicker(), true);
  assert.equal(asked, 1);
  defined.clear();
});

test("falls back to the plain list when the picker cannot be loaded", async () => {
  globalThis.window = {
    loadCardHelpers: async () => {
      throw new Error("no helpers");
    },
  };
  assert.equal(await loadEntityPicker(), false);
  globalThis.window = {};
  assert.equal(await loadEntityPicker(), false);
});
