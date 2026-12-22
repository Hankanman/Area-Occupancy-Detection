// Bottom sheets on a narrow screen (#940): when they're used, the device list's
// bar at the foot of the screen, and a held device's dialog.
import assert from "node:assert/strict";
import test from "node:test";

globalThis.CSS = { escape: (s) => String(s) };
globalThis.CSSStyleSheet = class {
  replaceSync() {}
};
globalThis.requestAnimationFrame = () => 0;

/** Just enough of a node to move about and listen on. */
class Node {
  constructor(tag = "div") {
    Object.assign(this, { tag, className: "", name: "", children: [], parent: null, heard: new Map(), attributes: new Set(), props: new Map() });
    this.style = { setProperty: (k, v) => this.props.set(k, v), removeProperty: (k) => this.props.delete(k) };
  }
  addEventListener(type, fn) {
    this.heard.set(type, [...(this.heard.get(type) ?? []), fn]);
  }
  removeEventListener() {}
  fire(type, event = {}) {
    for (const fn of this.heard.get(type) ?? []) fn(event);
  }
  setAttribute(name) {
    this.attributes.add(name);
  }
  toggleAttribute(name, on) {
    if (on) this.attributes.add(name);
    else this.attributes.delete(name);
  }
  append(...nodes) {
    for (const node of nodes) this.insert(node, this.children.length);
  }
  before(node) {
    this.parent.insert(node, this.parent.children.indexOf(this));
  }
  replaceWith(node) {
    this.before(node);
    this.remove();
  }
  insert(node, at) {
    node.remove();
    node.parent = this;
    this.children.splice(at, 0, node);
  }
  remove() {
    this.parent?.children.splice(this.parent.children.indexOf(this), 1);
    this.parent = null;
  }
  querySelector(selector) {
    for (const child of this.children) {
      if (selector === child.tag || selector === `.${child.className}`) return child;
      const found = child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
}

let narrow = true;
let registered = true;
let Tray;
globalThis.matchMedia = (query) => ({ matches: narrow && query === "(max-width: 870px)", addEventListener() {}, removeEventListener() {} });
globalThis.customElements = {
  get: (name) => (registered && name === "ha-bottom-sheet" ? class {} : undefined),
  define: (name, cls) => name === "aod-device-tray" && (Tray = cls),
};
globalThis.HTMLElement = class {
  attachShadow() {
    this.listeners = {};
    return (this.shadowRoot = { activeElement: null, querySelector: () => null, addEventListener: (type, fn) => (this.listeners[type] = fn) });
  }
  dispatchEvent(e) {
    this.sent.push(e.detail);
  }
};
globalThis.addEventListener = () => {};

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { dropSheet, makeSheet, useSheets } = await import(`${panel}/phone-sheet.js`);
await import(`${panel}/device-tray.js`);
const { closeDialog, openDialog, updateDialog } = await import(`${panel}/device-dialog.js`);

const LAMP = { device_id: "d9", area_id: "hall", kind: "light", name: "Lamp" };
const DATA = { areas: [], building: { floors: [] }, placements: [] };

test("sheets are for a narrow screen where Home Assistant's is registered, and nowhere else", () => {
  [narrow, registered] = [true, true];
  assert.equal(useSheets(), true);
  narrow = false;
  assert.equal(useSheets(), false);
  [narrow, registered] = [true, false];
  assert.equal(useSheets(), false);
  registered = true;
});

test("a sheet takes 70% of the screen at most, and forgets a swipe once closed", () => {
  globalThis.document = { createElement: (tag) => new Node(tag) };
  const sheet = makeSheet("Devices");
  assert.equal(sheet.tag, "ha-bottom-sheet");
  assert.equal(sheet.accessibleLabel, "Devices");
  assert.equal(sheet.props.get("--ha-bottom-sheet-max-height"), "70dvh");
  sheet.props.set("--dialog-transform", "translateY(489px)");
  sheet.fire("closed");
  assert.equal(sheet.props.has("--dialog-transform"), false);
});

test("a dropped sheet is closed first, and only gone once it has", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  globalThis.document = { createElement: (tag) => new Node(tag) };
  const page = new Node();
  const sheet = makeSheet("x");
  page.append(sheet);
  sheet.open = true;
  let gone = 0;
  dropSheet(sheet, () => (gone += 1));
  assert.deepEqual([sheet.open, sheet.parent, gone], [false, page, 0]);
  sheet.fire("closed");
  t.mock.timers.tick(1000);
  assert.deepEqual([sheet.parent, gone], [null, 1]);
});

/** A tray whose list is in a sheet, with a stand-in for its bar. */
function sheeted(more = {}) {
  const el = new Tray();
  el.sent = [];
  const focus = { count: 0, focus: () => (focus.count += 1) };
  const button = { textContent: "" };
  const dock = {
    innerHTML: "",
    contains: () => false,
    querySelector: (s) => {
      if (s === '[name="devices"]') return dock.innerHTML.includes('name="devices"') ? button : null;
      return s === "select, button" ? focus : null;
    },
  };
  Object.assign(el, { _sheet: { open: true }, _dock: dock, data: DATA, unplaced: [LAMP] }, more);
  return Object.assign(el, { focus, button });
}
const press = (el, name, more = {}) =>
  el.listeners.click({ target: { closest: () => ({ dataset: {}, classList: { contains: () => false }, getAttribute: () => name, ...more }) } });

test("choosing a device shuts the sheet, so the plan can be pressed", () => {
  const el = sheeted();
  press(el, null, { classList: { contains: (c) => c === "row" }, dataset: { device: "d9" } });
  assert.equal(el._sheet.open, false);
  assert.deepEqual(el.sent, [{ do: "hold", device: LAMP }]);
});

test("the bar opens the list, then names the device being placed", () => {
  const el = sheeted({ _sheet: { open: false } });
  el._renderDock();
  assert.match(el._dock.innerHTML, /name="devices" aria-haspopup="dialog"/);
  assert.equal(el.button.textContent, "Devices to place (1)");
  press(el, "devices");
  assert.equal(el._sheet.open, true);
  press(el, "dismiss");
  assert.equal(el._sheet.open, false);
  el.holding = { ...LAMP, name: "<b>" };
  el._renderDock();
  assert.match(el._dock.innerHTML, /class="place"[\s\S]*Placing &lt;b&gt;\.[\s\S]*name="put"[\s\S]*name="cancel"/);
  assert.doesNotMatch(el._dock.innerHTML, /name="devices"/);
  el.refused = "No free spot.";
  el._renderDock();
  assert.match(el._dock.innerHTML, /class="warn">No free spot\./);
});

test("focus goes to the bar while the search box is shut away, and nothing drags from the sheet", () => {
  const el = sheeted({ _sheet: { open: false } });
  el.focusSearch();
  assert.equal(el.focus.count, 1);
  let prevented = false;
  el.listeners.pointerdown({ button: 0, pointerType: "mouse", preventDefault: () => (prevented = true), target: { closest: () => assert.fail("looked for something to drag") } });
  assert.equal(prevented, false);
});

test("auto-placing and removing guesses shut the sheet, to show what they did", () => {
  const placing = sheeted({ render() {}, shown: () => [] });
  placing._autoPlace();
  assert.equal(placing._sheet.open, false);
  const removing = sheeted({ render() {} });
  removing.shadowRoot.querySelector = () => null;
  removing._removeGuesses();
  assert.equal(removing._sheet.open, false);
});

test("the list moves into a sheet on a narrow screen and back out on a wide one", () => {
  globalThis.document = { createElement: (tag) => new Node(tag) };
  const root = new Node();
  const [tray, heading, aside] = [new Node(), new Node("h3"), new Node()];
  [tray.className, aside.className] = ["tray", "panel"];
  tray.append(heading);
  root.append(tray, aside);
  const el = new Tray();
  Object.assign(el, { shadowRoot: root, toggleAttribute: () => {} });
  narrow = false;
  el._arrange();
  assert.deepEqual(root.children, [tray, aside], "a wide screen is left alone");
  narrow = true;
  el._arrange();
  assert.equal(tray.parent.tag, "ha-bottom-sheet");
  assert.equal(root.querySelector(".dock").parent, root);
  assert.equal(heading.parent.className, "head");
  narrow = false;
  el._arrange();
  assert.deepEqual(root.children, [tray, aside]);
  assert.deepEqual(tray.children, [heading]);
  narrow = true;
});

test("a held device's dialog is a sheet: nothing to place, nothing listened for outside it", () => {
  const page = new Node();
  const parts = new Map(["[data-close]", ".error"].map((s) => [s, { innerHTML: "", focus: () => (focused = s) }]));
  let focused = null;
  const made = [];
  const listened = [];
  globalThis.document = {
    createElement: (tag) => {
      const node = new Node(tag);
      node.attachShadow = () => ({ activeElement: null, addEventListener() {}, querySelector: (s) => parts.get(s) ?? null, querySelectorAll: () => [] });
      node.showPopover = () => assert.fail("a sheet is no popover");
      made.push(node);
      return node;
    },
    addEventListener: (type) => listened.push(type),
    removeEventListener() {},
    body: page,
  };
  let back = 0;
  const el = {
    isConnected: true,
    _plan: { placements: [{ id: "p", kind: "other", name: "Plug" }] },
    _hass: { devices: {}, entities: {}, states: {} },
    shadowRoot: { querySelector: () => ({ focus: () => (back += 1), getBoundingClientRect: () => assert.fail("placed beside its icon") }) },
    getRootNode: () => page,
  };
  openDialog(el, "p");
  updateDialog(el);
  const [sheet, host] = made;
  assert.deepEqual([sheet.tag, sheet.parent, host.parent, sheet.open], ["ha-bottom-sheet", page, sheet, true]);
  assert.ok(host.attributes.has("data-sheet"));
  assert.ok(!host.attributes.has("popover"));
  assert.deepEqual(listened, []);
  sheet.fire("after-show");
  assert.equal(focused, "[data-close]");
  // Closed by Home Assistant's sheet itself: Escape, the tap outside, a swipe.
  sheet.open = false;
  sheet.fire("closed");
  assert.deepEqual([sheet.parent, back], [null, 1]);
  closeDialog();
});
