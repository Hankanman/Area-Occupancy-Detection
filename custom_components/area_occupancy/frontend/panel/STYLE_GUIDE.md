# Occupancy panel style guide

The Occupancy panel should look like any other Home Assistant page. It gets
there by **using HA's own elements** for everything HA already has (app bar,
tabs, cards, labels, alerts, spinner, icons) and writing CSS only for what HA
lacks (the probability meter, the drivers list, empty and loading states).
`styles.js` holds that CSS; there is no Lit, no build step to work on it (a release bundles it, #947) and no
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
| `layoutStyle` | `.content`, `.cards`, `.section`, `.card-header`, `details.help`, `.visually-hidden`, narrow variant |
| `occupancyStyle` | `.meter`, `.summary`, `.probability-value`, `ha-label.status`, `.drivers`, `.secondary`, `.caption`, `.empty`, `.loading` |
| `areaStyle` | the heatmap, learned sensor figures and area facts |
| `insightStyle` | data tables, on the accuracy and health tabs |
| `fallbackStyle` | a plain look for HA elements while (or if) they are not defined |
| `panelStyles` | all seven, in cascade order |
| `sheet(cssText)` | builds a `CSSStyleSheet`; each sheet's text is also exported as `hostCss`, `appBarCss`, `layoutCss`, `occupancyCss`, `areaCss`, `insightCss`, `fallbackCss` |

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
  <ha-tab-group slot="title" class="page-tabs">
    <ha-tab-group-tab slot="nav" panel="overview" active>Overview</ha-tab-group-tab>
    <ha-tab-group-tab slot="nav" panel="learning">Learning</ha-tab-group-tab>
  </ha-tab-group>
  <div class="content">
    <section class="section">
      <h2 class="visually-hidden">Areas</h2>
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
- The page tabs take the `title` slot: the sidebar already names the page, so
  a title row would only cost height. `.page-tabs` fits them to the bar.
- Tabs follow Developer tools: the indicator and active text use
  `--app-header-text-color`, inactive tabs are dimmed, no track line. Keyboard focus and arrow-key movement come from
  `ha-tab-group`.
- `.content` uses the full width of the page: 16px below the app bar (HA's
  settings pages use 28px, which read as dead space under our tabs), 20px
  each side, 28px at the foot. On the Area tab the room tabs come first
  and are pulled up flush under the page tabs, as a second row. `.cards` is a
  grid that fits as many 320px-minimum columns as there is room for;
  `.span-all` makes a card full width.

### Words

- **No title that repeats a tab** (the page's, or the room's or section's on
  the Area tab).
  Keep it for screen readers: a `.visually-hidden` heading inside the card's
  content (not before it: HA pads `.card-content` differently when it isn't
  first).
- **No description by default.** Keep one, one line long, only where a user
  would go wrong or lose data without it. Text uses its card's width.
- **Useful but not needed every time** goes behind the card header's help:
  `<div class="card-header"><h1 class="card-title">…</h1><span
  class="header-end"><details class="help" data-key="help-…">…</details></span></div>`
  (`helpHtml` and `headerHtml` in the panel). A native disclosure, so keyboard
  and touch both open it; `data-key` keeps it open across refreshes; Escape or
  a click outside closes it.

### Card headers

One compact header on every card: `--ha-font-size-xl` text, `--ha-space-3`
above, `--ha-space-2` below, the content following straight on.

### Narrow mode

HA sets `narrow` on the panel at 870px wide and below
(`(max-width: 870px)`). Reflect it as an attribute on
the host (see the code above) and on `ha-top-app-bar-fixed`. The CSS then:

- tightens `.content` to 16px top and bottom, 8px each side (cards nearly
  edge to edge, as on HA's mobile dashboards) and the grid gap to 8px;
- shrinks the drivers' evidence meters to 40px.

The grid drops to one column on its own; that doesn't depend on `narrow`.

### Bottom sheets

On a narrow screen a list or a dialog goes in HA's `ha-bottom-sheet`, through
`phone-sheet.js`: it is registered on a custom panel page loaded cold (checked
in 2027.1), modal, and brings Escape, the tap outside, a swipe down, the safe
area and reduced motion.

- Use it only when `useSheets()` says so; otherwise keep the wide layout. HA's
  elements aren't a public API.
- Add a close button of our own, and focus it on `after-show`, not a text box.
- Its height stops at `70dvh`. Scroll an element inside it
  (`overflow-y: auto; overscroll-behavior: contain`), under a sticky heading.
- It is modal, so nothing under it can be pressed or dragged to. To work on the
  page behind, close it and leave a fixed bar saying what's going on.
- Make what's in it `inert` while it slides up (and for 400 ms at least), or
  the second tap of a double tap picks whatever arrives under the finger.
- Keep as much room under the page as a fixed bar is high: measure it.
- Don't move an open sheet in the DOM: it stops being modal. Return focus once
  it has `closed`, as the page takes none before.

### Touch and hover

Wall tablets are touch screens (#1023).

- **Under `(pointer: coarse)`, a control's tap area is at least 44px both
  ways.** Grow the reach, not the control: an invisible `::after` with
  `inset: min(0px, calc((100% - 44px) / 2))` on a `position: relative` host.
  Reaches must not meet, so give the room where controls are close (a row's
  `min-height`, a wider gap). An `overflow: hidden` parent clips a reach.
  Nothing changes under a mouse.
- **Every `:hover` rule goes under `@media (hover: hover)`**, or it sticks
  after a tap. Focus styles don't.
- **Tag pills** are as wide as their time, so the shorter one is drawn nearer
  the front (`--z`; hover never raises one), and a tap anywhere in the row's
  reach opens the pill nearest the finger (`nearestPill`).

### The Area tab

`area-view.js` draws it (`areaLayoutHtml`): a column with the room's state,
behaviour and the Settings and Sensors and rooms links, and beside it one
section at a time (Timeline, the default; Sensors; Typical week; Room tracker;
Details), chosen by a row of tabs (`role="tablist"`, arrows, Home and End).
The section chosen stays across rooms and refreshes, and one a room has
nothing for says so in a line (`emptySection`).

- **The page doesn't scroll** where the screen is 560px tall or more: `fitArea`
  gives the frame the height left under the app bar (`--area-height`), and
  `.area-section` is the one scroller, the column only where the screen is too
  short for it. Shorter (a phone on its side), the page scrolls.
- **A redraw never replaces a scroller.** `updateArea` keeps the frame, the
  column and the section, and puts the new cards in their `.area-fill`, which
  holds its height until they have rendered. A replaced or emptied scroller
  loses its place, flickers and drops a touch scroll. A change of room or
  section starts at the top.
- **Too narrow for two columns** (a panel under about 760px, by container
  query, so a docked sidebar counts) it stacks and the page scrolls; the tabs
  wrap.
- A section's tab is its title: its card heading is only heard, and its help
  sits at the end of the tabs' row (`_sectionHelp`). The timeline puts its
  range and help in the row of its other controls (`inSection`), with "Accept
  all 11" and Now shown only away from now.
- A strip's name sits over the graph on a card-coloured plate, so it is kept
  short: the room's name is dropped from it (`stripName`), except where that
  would make two names in a room read alike. A long one is cut at the start
  first, keeping the word that tells it from the others and any closing number
  (`stripLabel`), with `dir="auto"` so right to left doesn't swap the parts.
  The key and the tooltip have the whole name.
- Links in: the Overview's "Moments to check" scrolls to "Was this right?";
  Health opens Sensors for sensor problems, Room tracker for tracker ones.
- Touch: tabs and links are 44px high on `(pointer: coarse)`; the tabs' hover
  style only under `(hover: hover)`.
- Its CSS is `areaViewCss` in `area-view.js`, adopted after the other sheets.
- The typical week's colours run from 0% to 100% in every room, never
  stretched to one room's own range.

## Overview contents

Top to bottom: the summary, the rooms, the home timeline, then the admins'
links. `overview.js` holds its markup helpers and CSS.

### Summary

One `.fact` per answer (a value and a few words, a link where there is a tab
for it), in one line: occupied now, agreement, learning progress, and at the
end the moments to check. A fact that says nothing is left out (learning once
every room has learned, checks when there are none); the end is where a late
one lands, so nothing before it moves. Where the card is narrow, `.kind`,
`.with` and `.more` words are dropped (each fact's full wording is its
tooltip) and the room's name is cut short. "This month" always stays: touch has
no tooltip. A phone lines the facts up two by two, each value over its words.
Values are `dir="ltr"` in effect, so "81–100%" reads the same in any layout.

### Room tiles

Three parts, in the same places whether the room is occupied or clear: name
and state chip; the figure with what it's doing and why beside it; the meter.
An occupied tile is tinted and ringed in the occupancy colour, to be seen from
across a room. `grid-auto-rows: 1fr` and a fixed height for the words
(`.tile-about`) keep one height per width and text size, whatever the rooms
are doing. A clear room with no learned hour says nothing.

Door closed and holding are words ahead of why, not more chips. They are never
cut; the reason after them is shown only where a useful part (6em) fits.

`fitTiles` measures what CSS can't: where a name would be cut the chip shows
its icon alone, and where the held words can't share a line with an activity,
the activity makes way. It runs after a redraw has laid out and on resize. On
a phone the name takes a line, the chip sits beside the figure and why goes
under the meter.

The summary's two tighter wordings are queried in `em`, so they follow Home
Assistant's text size.

## Area tab and shared parts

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

### Area timeline

`timeline.js` draws the Area tab's Timeline section: **one graph** on a
0–100% axis. The probability is the bold `--primary-color` line (the
theme's accent; a card-coloured halo keeps it readable over the bands)
above the dashed threshold.
Each on/off sensor has its own horizontal strip of the plot: the shown
ones share the height evenly, top to bottom in the key's order, each
shaded in its colour (42% mix) wherever it was active as AOD reads it (its
`active_states`), so no two ever overlap. Faint rules divide the strips,
and each strip's name sits at its start above the bands, ringed in the
card colour (hidden when narrow: the key and tooltip name them). Each numeric sensor is a thin
line on its own scale: its lowest and highest values over the window, each
pushed out by 30% of its own size (`NUMERIC_PADDING`; 20 °C at the top
makes the top 26, 20 at the bottom makes it 14; a bound at zero pads by the
range instead). Scaling to the bare range made a 0.2 °C wobble fill the
graph; padded, drift stays small and real jumps stand out. The tooltip gives its real
value, and the key says it is scaled.

- Key: one pill per sensor. Selecting it shows or hides the series (numeric
  sensors start hidden; choices are remembered per browser). Hovering or
  focusing a shown series picks it out and dims the rest.
- Hover: a cursor and a tooltip listing the probability and every shown
  series at that moment.
- Colours say what kind of sensor a series is. Each family of input types
  has one hue (`FAMILIES`, light and dark steps through `light-dark()`):
  temperature orange, humidity blue, air quality (CO₂, CO, VOC, PM) red,
  motion teal, illuminance yellow, sleep violet, appliances and power
  green, media magenta, openings (door, window, cover, lock) brown, and
  anything else grey (a little darker in dark mode). Humidity's blue is
  deeper than the default accent the probability uses, and always a thin
  line beside its 2.5px. A family's second, third… sensor is a lighter, then darker,
  shade of its hue (`SHADES`, `color-mix` in oklab). The family hues pass the
  colour-vision check in their listed order; red and green (air,
  appliances) are close for deuteranopes, but one is always a line and the
  other a strip, and the key and tooltip name every series. Colours follow
  the sensor, not its place in the list, so hiding one repaints nothing.
- Series that aren't sensors (the home timeline's rooms) use seven
  categorical hues instead (`PALETTE`); past seven they repeat, hatched.
- Line weights: probability 2.5px with a halo; numeric lines solid 1px
  (2px when picked out from the key).
- Data: HA's recorder (`history/history_during_period`, minimal, no
  attributes) for the probability sensor and each input. Nothing new is
  stored. `area_occupancy/area` supplies `probability_entity_id` and each
  sensor's `active_states` / `active_range`.
- Ranges: 1 h, 6 h, 24 h (remembered); the live window is refetched at
  most every 30 s while the tab is open.
- Paging: a bar under the description: ‹ and › step the window, the date
  label opens the browser's date picker, and Now returns to live. On 24 h
  the first step back lands on yesterday and then steps whole calendar days
  (a clock-change day is its true 23 or 25 hours); 1 h and 6 h step by their
  own length. Picking a date shows that day midnight to midnight (and
  switches to 24 h); today means live. A past window is fetched once, and
  stays put when the area changes, so rooms compare on the same day. The
  tooltip names the day as well as the time on a past window.
- The date picker opens on one hidden `<input type="date">` kept outside
  `.content` (`showPicker()`, positioned under the label): the content is
  redrawn on every refresh, which would close a picker inside it. Where
  `showPicker` is missing, the field is shown so it can be typed into.
- Narrow: a 200px plot and half the time labels. Names drop the area's
  name ("Motion 1" under Living Room).
- Its CSS is `timelineCss` in `timeline.js`; the panel adopts it before
  `fallbackStyle`.

#### Neighbouring rooms (Area tab)

`neighbours.js` adds one 14px strip per configured neighbour (#838), after
the graph, its tag band and its key with the captions, as rows of
`.timeline`'s own grid, so they share the graph's time axis, window and
zoom. Occupied takes HA's occupancy colour, clear the plain track, no data
a hatch. The room's name (a button that opens it) sits beside its strip,
above it when narrow. Strips are hovered and dragged on as the graph is,
and the cursor and selection run across them all. Every neighbour gets a
row, in name order; one no longer configured is skipped, and with none
there is no section. Their history is a second
`history/history_during_period` request, made after the graph's own.
`neighbour-history.js` keeps it: one request at a time per window, and an
answer for a window no longer on show is dropped. Strips stop at the last
fetch once it is over two minutes old or the refresh failed; a graph
frozen by a failed refresh asks for the rooms up to the same moment.

#### Floor plan tab

One frame for every mode (`floor-plan-frame.js`): a 40px row of controls,
then the plan, then a 280–360px column. Nothing may move or resize the plan
but a change to the plan itself:

- New controls, panels, notices and questions go in the column (`mid`,
  `foot`, or the page's `side`, `ask` and `alert` slots), never above or below
  the plan. It is the only scroller there: nothing in it scrolls by itself. At
  most one short line of help, for what is picked. Why something wasn't saved
  is sticky at the top.
- The mode's way out is **Done**, first in the row.
- The frame takes the rooms of all floors plus `MARGIN`, the same in every
  mode but drawing a room (`DRAW_MARGIN`, the one allowed resize), and is scaled to the space, at most `MAX_SCALE`. Under `STACK` px
  wide, or on a phone on its side, it stacks and the page scrolls; the picked
  thing's controls stick to the foot.
- Unzoomed the whole frame always shows: there is no smallest scale. Stacked,
  it ends within the screen with the page at the top, measured against the
  small viewport (`svh`) and the safe area, so a collapsing address bar moves
  nothing (`floor-plan-zoom.js`).
- Zoom is a larger CSS `zoom` on the floors and a scroll of their boxes, so
  pointer maths reads the plan's own box. It is kept as a place in metres:
  redraws, floors and modes show the same spot; leaving the tab forgets it.
  Stacked and zoomed, the box grows downwards with the plan, as it is pinched,
  up to what the screen has below it and never under the buttons' 144px. While
  fingers are down the point between them stays put, even if that leaves room
  under a plan cut off above. Once a pinch or wheel zoom settles, the plan
  slides over that room in 180ms (at once with reduced motion; a finger stops
  it). Buttons, keys and double tap go straight there, and panning can't reach it.
  A second finger or a pan is never a tap, a hold or a drag. Zoom buttons are
  44px, hidden with a mouse on a wide screen until zoomed.
- The skeleton is built once and only its parts are redrawn, so the column's
  scroll and the slotted content survive.
- Anything that settles after first paint needs a fixed box (the tabs'
  `ha-icon`s): `.floors` is observed, but the plan shouldn't have to jump.
- Names are never under 14px on screen, states never under 12px: drop the
  state, then shorten the name (`floor-plan-labels.js`). Stacked or by touch,
  a name with no space even for that is left out (the room keeps its
  accessible name), and crowded icons shrink to 20px, without their readings,
  sharing the reach between them.
- Icons keep off a room's name: the label moves first, then drops its figure;
  only then are icons drawn aside, to a free place in their own room, never
  while placing. No stored position changes. A name still covered is drawn
  again in `svg.names`, above the icons, taking no pointer events.
- Anything that scrolls is positioned (`.side`, `.floors`, the tray's
  `.list`): visually hidden text is `absolute`, and without that it escapes
  the scroller and lengthens the page.
- A row of controls with nothing in it is collapsed (`nobar`).
- Hover looks go under `@media (hover: hover)`. Under `(pointer: coarse)`,
  buttons, device icons, corners and doors get 44px to press (`::after`, or
  an unseen `.o-reach` shape), looking no different with a mouse.
- The floor's name is said once: on its tab, or in the row if there are no
  tabs.

#### Home timeline (Overview)

The same graph under the Overview's rooms, for the whole home
(`area_occupancy/home`: the All Areas device's probability and occupancy
sensors, and each included area's). The bold line is the home's
probability, which is the highest of its rooms', so there is no threshold
line. Each room has its own strip, shaded in its colour while its occupancy sensor was
on (tooltip: occupied / clear). Each room's probability is a line in the
same colour, off until chosen in the key, on the graph's own 0–100% axis
(`percent: true`, not scaled). The panel builds these as the timeline
module's `sensors` (`colour`, `percent`, `active_label`, `idle_label`,
`keep_order`), so the module has no home-specific code. Range, paging and
series choices are shared with the Area tab's timeline.

With `stripToggles`, the strips' names leave the plot for a column of their
own at its start, before the 0–100% labels, so no data is under a name and no
line crosses one. Each is a button that shows or hides the room's band and its
probability line; the key doesn't name the rooms again. A hidden room keeps its
slot, with a dashed outline and an eye-off icon, so it comes back where it
went. Strips are at least 22px high, 30px on `(pointer: coarse)` and 26px on a
phone (a container under 500px), so a home of many rooms makes a taller plot.
That is under 44px on purpose: at 44px a dozen rooms filled the screen. On a
phone the column is also narrower, and a long name is cut at its end ("Living R…"),
or in the words it shares with another room's start ("M… Bedroom"). The
plot's width is still the time axis, so hover, drag and zoom read it as before,
in either direction.

A room's probability line goes with its room. With no room shown, the "Each
room's probability" key (or a one-room home's own) is disabled.

## Accuracy tab

`accuracy.js` (its own CSS, `accuracyCss`): one card holding one table, a row
per room, so nine rooms, the headings and one key fit 1280×720 (#1023). Add to
the fold, not to the row, or the page starts scrolling.

- Row: room (a heading holding the button that opens it), agreement (the
  household's own tags on a second line under it), the two wrong shares, the
  month's chart, "Use N%" when a threshold would have done better, and the
  unfold button. Rows are 48px; `table-layout: fixed` keeps columns still when
  one unfolds.
- Fold: scored days, exact minutes, unrated shares, the threshold sentence,
  "Checked by you", the larger chart and every day as text. Which rows are
  unfolded is kept in the panel's `_open`, so refreshes leave them.
- Chart: occupied while empty is above the line, clear while someone was there
  below it, so the two never rest on colour alone. **Every room shares one
  scale**, the worst day of either kind, and the key says what it is.
- Narrow, by the card's width: at 61em or less the threshold in use leaves
  the row (screen readers still get it); at 50em the chart does too (the
  unfolded row has it). In em, so HA's larger text does this sooner. Under
  760px of screen, or 540px of card, rows stack;
  the table roles are written out so the semantics survive that.
- The explanation and key sit under the table, so the card starts where the
  other tabs' do. Column headings are sticky. Text may wrap and rows grow with
  HA's larger font sizes: no `nowrap` or fixed line heights in a cell.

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

## Health contents

Problems first, the learning table last. `health.js` draws one card with a row
per room that has issues: its name (a link) beside its issues, each a line of
name, kind and age over its sentence, with any fix at the end. Rooms without
issues take no space. Where an issue names a sensor, its text is a
`role="button"` that opens more-info (click, Enter or Space); the fix's button
is beside it, never inside.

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
