# Occupancy panel style guide

The Occupancy panel should look like any other Home Assistant page. It gets
there by **using HA's own elements** for everything HA already has (app bar,
tabs, cards, labels, alerts, spinner, icons) and writing CSS only for what HA
lacks (the probability meter, the drivers list, empty and loading states).
`styles.js` holds that CSS; there is no Lit, no build step and no
dependency.

Everything here was checked against Home Assistant 2026.11 (frontend
`20261028.8`) on a harness instance: element registration, the variable
values below, and screenshots of the markup in light, dark and phone
layouts.

## Using the styles

```js
import { panelStyles } from "./styles.js";

class AreaOccupancyPanel extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" }).adoptedStyleSheets = panelStyles;
  }
  set narrow(value) {
    this.toggleAttribute("narrow", Boolean(value)); // drives :host([narrow])
    this.shadowRoot.querySelector("ha-top-app-bar-fixed")
      ?.toggleAttribute("narrow", Boolean(value));
  }
}
```

| Export | What it covers |
| --- | --- |
| `hostStyle` | `:host` background, text colour, body font, size and line height |
| `appBarStyle` | tabs inside the app bar's sub-row, the way Developer tools styles them |
| `layoutStyle` | `.content`, `.cards`, `.section`, `.section-title`, `.section-intro`, narrow variant |
| `occupancyStyle` | `.meter`, `.summary`, `.probability-value`, `ha-label.status`, `.drivers`, `.secondary`, `.caption`, `.empty`, `.loading` |
| `fallbackStyle` | a plain look for HA elements while (or if) they are not defined |
| `panelStyles` | all five, in cascade order |
| `sheet(cssText)` | builds a `CSSStyleSheet`; each sheet's text is also exported as `hostCss`, `appBarCss`, `layoutCss`, `occupancyCss`, `fallbackCss` |

## HA elements we rely on

HA's elements are registered globally (`customElements`), so they work inside
our shadow root. They are **not a public API**: names, properties and slots
can change between HA releases, so check this list when bumping the minimum
HA version.

| Element | Use | Set from a vanilla element |
| --- | --- | --- |
| `ha-top-app-bar-fixed` | page frame: app bar, scroll area | `narrow` attribute or `.narrow`; slots `title`, `subRow`, `actionItems`, `navigationIcon`; default slot is the scrolling content |
| `ha-menu-button` | sidebar toggle on narrow screens | nothing: the app bar renders it, and it reads HA's state from context (no `.hass` needed in 2026.11) |
| `ha-tab-group`, `ha-tab-group-tab` | tabs | tabs need `slot="nav"`, a `panel` name and `active` on the current one; listen for `wa-tab-show` (`event.detail.name` is the panel name) |
| `ha-card` | cards | light-DOM children `.card-header`, `.card-content`, `.card-actions` (HA's card styles them through `::slotted`) |
| `ha-label` | status pill | `dense` attribute; icon in `slot="icon"`; colours through `--ha-label-*` variables (`styles.js` sets them) |
| `ha-alert` | notices | `alert-type="info" \| "warning" \| "error" \| "success"`, optional `title`; slots `icon`, `action` |
| `ha-spinner` | loading | `size="tiny" \| "small" \| "medium" \| "large"` |
| `ha-icon` | MDI icons | `icon="mdi:…"` |
| `ha-state-icon` | an entity's own icon | `.stateObj = hass.states[id]` (property, not attribute); it gets the rest from context |
| `ha-relative-time` | "2 minutes ago" | `.hass`, `.datetime` (properties) |

Also registered on a cold load and fine to use: `ha-icon-button`, `ha-button`,
`ha-tooltip`, `ha-badge`, `ha-settings-row`, `ha-expansion-panel`,
`ha-assist-chip`, `ha-filter-chip`, `ha-switch`, `state-badge`. **Not**
registered on a custom panel page: `hass-subpage`, `ha-progress-bar`,
`ha-md-list`, `ha-md-list-item`, `ha-list-item`, `ha-divider`,
`ha-card-header`, `ha-segmented-button`, `ha-button-menu`, `ha-gauge`; don't
use those.

Properties that take objects (`hass`, `stateObj`, `datetime`) must be set as
JavaScript properties (`el.stateObj = …`), never as attributes. Set them again
whenever HA hands the panel a new `hass`.

### Are they loaded?

On HA 2026.11 every element in the table is already defined by the time the
panel module is evaluated, on a cold load straight to the panel URL, on
desktop and phone, sidebar docked or hidden (checked with a probe panel). HA
loads them for its own sidebar and dialogs, not for us, so treat that as
likely rather than promised:

1. **Render immediately; don't wait.** An element that is defined later
   upgrades in place, and `fallbackStyle` gives `ha-top-app-bar-fixed`,
   `ha-tab-group-tab`, `ha-card`, `ha-label`, `ha-alert` and the icons a
   plain HA-like look while they are `:not(:defined)`. `demo.html` shows that
   fallback.
2. **Optional nudge.** HA's router can load its Settings panel, which
   uses most of these. The probe confirmed the call works on 2026.11 (it
   defined `ha-panel-config`), but couldn't show it defining anything else,
   because everything was already there. It uses a private method
   (`_getRoutes`), so keep it in a `try` and never let it block rendering:

   ```js
   async function nudgeHaElements() {
     if (customElements.get("ha-card")) return;
     try {
       const resolver = document.createElement("partial-panel-resolver");
       const { routes } = resolver._getRoutes([{ component_name: "config", url_path: "x" }]);
       await routes.x.load();
     } catch { /* fallback CSS covers it */ }
   }
   ```

## Panel registration

`ha-top-app-bar-fixed` already pads for the phone's safe area (notch, home
bar). HA's custom-panel host *also* pads unless told not to, which doubles
the gap in the companion app. Register the panel with
`handle_safe_area=True` (a keyword of
`panel_custom.async_register_panel`).

## Page structure

```html
<ha-top-app-bar-fixed>                       <!-- add narrow when narrow -->
  <div slot="title">Occupancy</div>
  <ha-tab-group slot="subRow">
    <ha-tab-group-tab slot="nav" panel="overview" active>Overview</ha-tab-group-tab>
    <ha-tab-group-tab slot="nav" panel="learning">Learning</ha-tab-group-tab>
  </ha-tab-group>
  <div class="content">
    <section class="section">
      <h2 class="section-title">Areas</h2>
      <p class="section-intro">How likely each area is to be occupied right now.</p>
      <div class="cards">
        <ha-card>…</ha-card>
        <ha-card class="span-all">…</ha-card>   <!-- full-width card -->
      </div>
    </section>
  </div>
</ha-top-app-bar-fixed>
```

- The app bar is the whole page: it is `100vh` tall and scrolls its default
  slot, so don't wrap it in another scroller or give `:host` padding.
- A menu button appears on its own when the sidebar is hidden or the screen
  is narrow. Put toolbar buttons in `slot="actionItems"` (`ha-icon-button`
  with `.path` or `ha-button`).
- Tabs follow Developer tools: the indicator and active text use
  `--app-header-text-color`, inactive tabs are dimmed, no track line. For
  deep links, wrap the label in `<a href="/area-occupancy/learning">`; the
  link then fills the tab. Keyboard focus and arrow-key movement come from
  `ha-tab-group`.
- `.content` is HA's settings column: 1040px wide, 28px by 20px padding.
  Add `.wide` to drop the width cap. `.cards` is a grid that fits as many
  320px-minimum columns as there is room for; `.span-all` makes a card full
  width.

### Narrow mode

HA sets `narrow` on the panel at 870px wide and below
(`(max-width: 870px)`). Reflect it as an attribute on
the host (see the code above) and on `ha-top-app-bar-fixed`. The CSS then:

- tightens `.content` to 16px top and bottom, 8px each side (cards nearly
  edge to edge, as on HA's mobile dashboards) and the grid gap to 8px;
- indents `.section-title` and `.section-intro` by 8px to line up with card
  content;
- shrinks the drivers' evidence meters to 40px.

The grid drops to one column on its own; that doesn't depend on `narrow`.

## Overview contents

### Area card: value, status, meter

```html
<ha-card>
  <h1 class="card-header">Living room</h1>
  <div class="card-content">
    <div class="summary">
      <div class="probability-value">82<span class="unit">%</span></div>
      <ha-label class="status occupied" dense>
        <ha-icon slot="icon" icon="mdi:account"></ha-icon>Occupied
      </ha-label>
    </div>
    <div class="meter occupied" role="meter" aria-label="Occupancy probability"
         aria-valuemin="0" aria-valuemax="100" aria-valuenow="82"
         style="--value: .82; --threshold: .5">
      <div class="meter-fill"></div>
      <div class="meter-threshold"></div>
    </div>
    <div class="meter-scale"><span>0%</span><span>Threshold 50%</span><span>100%</span></div>
  </div>
</ha-card>
```

- `--value` and `--threshold` are 0 to 1 and are clamped. Set them with
  `el.style.setProperty("--value", p)`.
- `.meter`: track `--secondary-background-color`, fill `--primary-color`,
  pill radius `--ha-border-radius-pill`, fill animates over
  `--ha-animation-duration-normal` (off with reduced motion).
- `.meter.occupied` and `ha-label.status.occupied` use HA's colour for an
  "on" occupancy binary sensor: `--state-binary_sensor-occupancy-on-color`,
  then `--state-binary_sensor-active-color`, then `--state-active-color`.
  That is HA's own fallback chain, so a theme that recolours occupancy
  recolours us too.
- `.meter-threshold`: a 2px `--primary-text-color` tick, taller than the
  track. Leave it out for a plain bar.
- Right-to-left layouts work (logical properties throughout).
- `.probability-value`: `--ha-font-size-3xl`, tabular figures; `.unit` is
  `--ha-font-size-l` in `--secondary-text-color`.

### Drivers list

```html
<ul class="drivers">
  <li class="driver active">
    <ha-state-icon class="driver-icon"></ha-state-icon>   <!-- .stateObj set in JS; or <ha-icon icon="mdi:…"> -->
    <div class="driver-text">
      <div class="driver-name">Living room motion</div>
      <div class="driver-type">Motion · on for 2 min</div>
    </div>
    <div class="driver-evidence">
      <div class="meter" style="--value: .9"><div class="meter-fill"></div></div>
      <span>×9.0</span>
    </div>
  </li>
</ul>
```

Rows follow HA's entity rows: 24px icon, 16px gap, 48px minimum height. The
icon is `--state-icon-color` when idle and the occupancy colour when the
row has `.active`. Long names truncate with an ellipsis. The evidence meter is
a 4px, 64px `.meter` (40px when narrow); inactive rows show it in
`--state-inactive-color`.

### Text, empty, loading, notices

```html
<span class="secondary">muted text</span>
<span class="caption">small muted text</span>

<div class="empty">
  <ha-icon icon="mdi:home-search-outline"></ha-icon>
  <h3 class="empty-title">No areas yet</h3>
  <p>Add an area in the integration's settings to see it here.</p>
</div>

<div class="loading"><ha-spinner size="medium"></ha-spinner><span>Loading…</span></div>

<ha-alert alert-type="warning" title="Not enough history">Text</ha-alert>
```

`.empty` and `.loading` work inside a card or on their own.

## Theme variables used

Every variable `styles.js` reads, with its value on a live 2026.11 instance
(default theme, light). Each has a fallback equal to that value.

| Variable | Default (light) | Used for |
| --- | --- | --- |
| `--primary-background-color` | `#fafafa` (dark `#111`) | page |
| `--secondary-background-color` | `#e5e5e5` (dark `#282828`) | meter track, label |
| `--card-background-color` | `#fff` (dark `#1c1c1c`) | fallback card |
| `--primary-text-color` | `#141414` (dark `#e1e1e1`) | text, threshold tick |
| `--secondary-text-color` | `#5e5e5e` (dark `#9b9b9b`) | muted text |
| `--disabled-text-color` | `#bdbdbd` | empty-state icon |
| `--divider-color` | `#0000001f` | fallback borders |
| `--primary-color` | `#009ac7` | meter fill, links |
| `--app-header-background-color`, `--app-header-text-color`, `--app-header-border-bottom` | `#fff`, `#141414`, `1px solid #0000001f` | tabs, fallback bar |
| `--header-height` | `56px` | fallback bar |
| `--state-active-color`, `--state-binary_sensor-active-color` | `#ffc107` | occupied |
| `--state-binary_sensor-occupancy-on-color` | not set by default; a theme may set it | occupied |
| `--state-inactive-color` | `#9e9e9e` | idle evidence |
| `--state-icon-color` | `#44739e` | idle driver icon |
| `--ha-font-family-body` | `Roboto, Noto, sans-serif` | body |
| `--ha-font-size-s` / `-m` / `-l` / `-xl` / `-2xl` / `-3xl` | 12 / 14 / 16 / 20 / 24 / 28px (times the user's font scale) | type scale |
| `--ha-font-weight-normal` / `-medium` | 400 / 500 | |
| `--ha-line-height-condensed` / `-normal` | 1.2 / 1.6 | |
| `--ha-font-smoothing`, `--ha-moz-osx-font-smoothing` | `antialiased`, `grayscale` | |
| `--ha-space-1` … `-8` | 4px steps (1, 2, 3, 4, 5, 6, 8 used) | spacing |
| `--ha-border-radius-sm` / `-md` / `-lg` / `-pill` | 4 / 8 / 12 / 9999px | radii |
| `--ha-animation-duration-normal` | `.25s` | meter animation |
| `--ha-card-background`, `--ha-card-border-*`, `--ha-card-box-shadow`, `--ha-card-header-font-size` | not set by default; theme hooks `ha-card` itself reads | fallback card only |

How they were checked: a probe custom panel on a harness instance read each
variable with `getComputedStyle` on the panel host, in light and dark
(results above). The `ha-card`, `ha-top-app-bar-fixed`, `ha-tab-group`,
`ha-label`, `ha-alert` and `ha-spinner` styles were read from the built
frontend (`hass_frontend/frontend_latest/*.js` in the venv) to copy their
defaults into the fallbacks and to confirm their slots and properties.

## Previewing

- **The real look:** a harness instance (`scripts/harness new`) with the
  panel loaded, then light, dark and a 390px-wide phone viewport.
- **Without HA:** `demo.html`, served over HTTP (modules don't load from
  `file://`):
  `python3 -m http.server -d custom_components/area_occupancy/frontend/panel 8800`,
  then `http://localhost:8800/demo.html` (add `?dark`, `?light` or
  `?narrow`). HA's elements don't exist there, so it shows our CSS plus the
  fallback look.
