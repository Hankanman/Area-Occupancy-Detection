// Bottom sheets on a narrow screen (#940): Home Assistant's own, which is
// modal and brings Escape, the tap outside, a swipe down, the safe area and
// reduced motion with it. Where it isn't registered, nothing changes.

/** Home Assistant's `narrow`. */
export const NARROW_SCREEN = "(max-width: 870px)";

export const useSheets = () => Boolean(globalThis.matchMedia?.(NARROW_SCREEN).matches && globalThis.customElements?.get("ha-bottom-sheet"));

export function makeSheet(label) {
  const sheet = document.createElement("ha-bottom-sheet");
  // What's in it does its own scrolling, under a heading that stays.
  sheet.flexContent = true;
  sheet.accessibleLabel = label;
  sheet.style.setProperty("--ha-bottom-sheet-max-height", "70dvh");
  // Home Assistant leaves a swipe's offset on the sheet: opened again, it
  // would sit that far down the screen.
  sheet.addEventListener("closed", () => sheet.style.removeProperty("--dialog-transform"));
  return sheet;
}

/** Longer than the sheet takes to slide away. */
const SLIDE_MS = 600;

/**
 * Close a sheet and take it off the page. `then` runs once it has gone: until
 * then the page under it takes no focus.
 */
export function dropSheet(sheet, then) {
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    sheet.remove();
    then?.();
  };
  if (!sheet.open) return finish();
  sheet.addEventListener("closed", finish, { once: true });
  sheet.open = false;
  setTimeout(finish, SLIDE_MS);
}
