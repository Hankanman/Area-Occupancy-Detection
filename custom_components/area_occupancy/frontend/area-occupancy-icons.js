/*!
 * Area Occupancy — icon set (#860)
 * --------------------------------
 * Home Assistant's sidebar only resolves `mdi:` icons itself. This registers
 * the `aod` icon set so the Occupancy page can use `aod:occupancy`: a solid
 * house with the person from `mdi:walk` (Pictogrammers, Apache 2.0) cut out of
 * it, on the 24x24 grid with a single fill so it follows the sidebar colours.
 *
 * The integration serves this file and loads it on every page, next to the
 * time-priors card. It only adds one key to `window.customIconsets`.
 */
const ICONS = {
  occupancy:
    "M12 2.2L22.5 11.8L19.6 11.8L19.6 21.8L4.4 21.8L4.4 11.8L1.5 11.8L12 2.2z" +
    "M13.01 13.68L15.74 13.68L15.74 12.67L13.71 12.67L12.59 10.81" +
    "C12.42 10.53 12.12 10.34 11.78 10.34C11.67 10.34 11.58 10.35 11.5 10.38" +
    "L8.46 11.33L8.46 14.24L9.47 14.24L9.47 12.18L10.65 11.82L8.46 20.4" +
    "L9.47 20.4L11.08 15.86L12.38 17.6L12.38 20.4L13.39 20.4L13.39 16.81" +
    "L11.99 14.27L12.4 12.66z" +
    "M12.94 10.21C13.5 10.21 13.95 9.76 13.95 9.2C13.95 8.64 13.5 8.19 12.94 8.19" +
    "C12.38 8.19 11.93 8.64 11.93 9.2C11.93 9.76 12.38 10.21 12.94 10.21z",
};

window.customIconsets = window.customIconsets || {};
window.customIconsets.aod = async (name) => ({ path: ICONS[name] ?? "" });

// Home Assistant starts extra modules without waiting for them, so the sidebar
// can mount first. `ha-icon` only looks an icon up when its `icon` property
// changes, so an `aod:` icon drawn before this ran stays blank. Redraw any that
// are already on the page (they sit inside nested shadow roots).
function* iconsIn(root) {
  for (const el of root.querySelectorAll("*")) {
    if (el.localName === "ha-icon" && String(el.icon || "").startsWith("aod:")) {
      yield el;
    }
    if (el.shadowRoot) yield* iconsIn(el.shadowRoot);
  }
}

async function refreshRenderedIcons() {
  for (const el of [...iconsIn(document)]) {
    // Leave icons that already drew, so the later passes don't flicker them.
    if (el.shadowRoot?.querySelector("ha-svg-icon")?.path) continue;
    const icon = el.icon;
    // `ha-icon` falls back to its legacy renderer for an icon set it doesn't
    // know yet, and stays there until told otherwise.
    el._legacy = false;
    el.icon = "";
    await el.updateComplete;
    el.icon = icon;
  }
}

refreshRenderedIcons();
// The sidebar may mount a moment after this script on a slow device.
for (const delay of [1000, 3000]) setTimeout(refreshRenderedIcons, delay);
