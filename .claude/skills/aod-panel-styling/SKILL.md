---
name: aod-panel-styling
description: Use when building, restyling or reviewing anything in Area Occupancy Detection's Occupancy page (the sidebar custom panel, #712) or any other front-end it serves — adding a tab, card, list, meter, chip or empty/loading state; choosing colours, spacing or fonts; handling narrow/mobile layout or light/dark themes; deciding whether to use a Home Assistant element (ha-card, ha-top-app-bar-fixed, ha-tab-group, ha-label, ha-alert, ha-state-icon...) or write CSS; or when someone proposes Lit, Node, Vite or a build step. Triggers on "panel", "Occupancy page", "frontend/panel", "styles.js", "STYLE_GUIDE", "looks native", "match HA styling", "dark mode", "narrow", "sidebar page".
---

# AOD panel styling

## What this covers

How the Occupancy page (`custom_components/area_occupancy/frontend/panel/`) is
built and styled so it looks like a native Home Assistant page, and the rules
that keep it that way. The detailed reference, with markup for every class
and the measured variable values, is
`custom_components/area_occupancy/frontend/panel/STYLE_GUIDE.md`; read it
before writing markup. This skill is the short version plus the decisions
behind it.

## Decisions (Seb, 2026-11-29)

- **Native, nothing to build while working.** Plain ES modules served straight
  from a checkout: no Vite, no Lit, no TypeScript, nothing to commit after a
  build. Vanilla custom elements with shadow DOM and constructable stylesheets
  (`adoptedStyleSheets`). If a page feels like it needs a framework, split it
  into smaller vanilla elements instead.
- **One bundled file in a release (#947, 2026-12).** `scripts/release-zip` uses
  esbuild, the only npm dependency, for the release zip alone. So nothing may
  depend on a module's file name, `import.meta.url` or a class's or function's
  `name`: bundling and minifying change them. The entry module and the two
  scripts beside `panel/` keep their names.
- **Reuse Home Assistant first.** Use HA's own elements and theme variables
  for everything HA already has; write CSS only for what it lacks (the
  probability meter, the drivers list, empty and loading states). Assume HA's
  stylesheet and elements are present on the page.
- **No new config options** (Law 3): the page shows data and calls the
  existing validated writers.

## How it fits together

- `panel/page.py` registers the panel with the first loaded config entry and
  removes it with the last (`panel_custom.async_register_panel`,
  `handle_safe_area=True`; `frontend.async_remove_panel`). It serves the whole
  `frontend/panel/` directory as a static path (no cache headers: sibling
  modules have no version in their URL), and the entry module with
  `?v=<integration version>`.
- The element is `area-occupancy-panel.js` (lifecycle, app bar, tabs, routing,
  subscription, render dispatch). Each tab's or job's methods are in a
  `page-*.js` module exporting a plain object, put on the class once with
  `Object.assign`; a new method needs a name no other has
  (`tests/frontend/page_methods.test.mjs`), and can't be a getter, a static or
  a `#` member, or use `super`.
- Data: websocket subscriptions (`area_occupancy/overview`: one snapshot now,
  one per coordinator refresh) and commands fetched when a tab opens
  (`area_occupancy/area`, `/accuracy`, `/health`), refetched on overview
  updates at most every 15 s (area) or 60 s (the others). Live entity state
  comes from `hass.states`.
- `styles.js` exports `panelStyles` (host, app bar tabs, layout, occupancy
  widgets, area, insight (figures, data table), fallback), each also as CSS
  text, and `sheet(cssText)`. The Accuracy table and its day charts are in
  `accuracy.js` (`accuracyStyle`).
- Status colours: wrong-on `--warning-color`, wrong-off `--error-color`,
  right `--success-color`. Links to other HA pages carry `data-navigate` and
  go through `history.pushState` + `location-changed` (no reload).
- For realistic data, build `scripts/harness new --name showcase --profile
  family --days 30 --detach` (a month in the family's nine-room house, lived
  through Home Assistant by the integration's real code, with a TV on a
  timer, a motion sensor that drops out and an appliance that sticks on), or
  restore a saved one (`scripts/harness restore <snapshot> --name showcase`). Its
  sensors keep moving through the routine while it runs; turn
  `input_boolean.harness_pause_simulation` on to hold them still.
  For a state even that doesn't produce, find the element through the shadow
  roots in `browser_evaluate`, edit `panel._insights.<tab>.data` and call
  `panel._renderContent()`.

## Elements

Use (registered on a cold load straight to the panel URL in HA 2026.11):
`ha-top-app-bar-fixed`, `ha-menu-button` (rendered by the app bar itself),
`ha-tab-group` + `ha-tab-group-tab`, `ha-card`, `ha-label`, `ha-alert`,
`ha-spinner`, `ha-icon`, `ha-state-icon`, `ha-relative-time`,
`ha-icon-button`, `ha-button`, `ha-tooltip`, `ha-badge`, `ha-settings-row`,
`ha-expansion-panel`, `ha-switch`, `state-badge`.

Don't use (not defined on a custom panel page): `hass-subpage`,
`ha-progress-bar`, `ha-md-list`, `ha-md-list-item`, `ha-list-item`,
`ha-divider`, `ha-card-header`, `ha-segmented-button`, `ha-button-menu`,
`ha-gauge`.

HA's elements are not a public API. Render immediately (don't wait for
`customElements.whenDefined`): an element defined later upgrades in place and
`fallbackStyle` covers `:not(:defined)`. Re-check the lists when the minimum
HA version moves.

## Rules that are easy to get wrong

1. **Page frame:** `<ha-top-app-bar-fixed>` with
   `<ha-tab-group slot="title" class="page-tabs">` (no title text: the sidebar
   names the page) holding
   `<ha-tab-group-tab slot="nav" panel="…" [active]>`, then
   `<div class="content">` → `.section` → `.cards` of `ha-card`s. This is how
   Developer tools is built, less its title row. The app bar scrolls the page: no extra scroller,
   no `:host` padding. Tab changes arrive as `wa-tab-show`
   (`event.detail.name`).
2. **Narrow:** HA sets `narrow` at ≤870px. Reflect it as an attribute on the
   host *and* on `ha-top-app-bar-fixed`.
3. **Cards:** light-DOM `.card-header`, `.card-content`, `.card-actions`
   inside `ha-card`; `.card-header` is restyled once, compact, in `styles.js`
   (#1023): don't restyle it elsewhere. No titles that repeat a tab, and no
   descriptions by default (STYLE_GUIDE.md, "Words").
4. **Objects are properties, never attributes:** `el.stateObj`, `el.hass`,
   `el.datetime`. Set them again whenever HA hands the panel a new `hass`.
   `ha-state-icon` takes `stateObj` (no `hass`).
5. **Colours only from HA variables** with fallbacks: occupied uses
   `--state-binary_sensor-occupancy-on-color` →
   `--state-binary_sensor-active-color` → `--state-active-color` (HA's own
   chain), fills `--primary-color`, tracks `--secondary-background-color`,
   muted text `--secondary-text-color`. Type and spacing from `--ha-font-*`,
   `--ha-space-*`, `--ha-border-radius-*`.
6. **Escape everything** put into `innerHTML` (names, entity ids, errors);
   coerce numbers with `Number()`. Open details with a `hass-more-info` event
   (`bubbles`, `composed`) rather than navigating.
7. **Logical properties** (`margin-inline-start`, `inset-inline-*`) so
   right-to-left layouts work; respect `prefers-reduced-motion`.

## Checking a change

- **Real look:** a harness instance (`scripts/harness new`), open
  `/area-occupancy`, check light, dark and a ~390px phone viewport. Compare
  against an HA page (Developer tools, Settings) side by side.
- **Without HA:** `python3 -m http.server -d custom_components/area_occupancy/frontend/panel 8800`,
  then `demo.html` (`?dark`, `?light`, `?narrow`); shows our CSS and the
  fallback look only.
- **Syntax:** `node --check <file>.js` (Node only as a checker; nothing ships
  that needs it).
- **Backend:** `tests/test_panel.py` (registration, the overview command).
- Verify a new variable exists before using it: grep the built frontend in
  `.venv/lib/python3.14/site-packages/hass_frontend/frontend_latest/`, or read
  it with `getComputedStyle` on the panel in a harness instance.

## When NOT to use this

- The time-priors Lovelace card (`frontend/area-occupancy-time-priors-card.js`)
  is an older standalone card with its own styles; this skill's rules apply if
  it is reworked, but it doesn't use `styles.js`.
- What data the page should show, or the maths behind it: use
  `aod-architecture-and-config` / `aod-math-reference`.
