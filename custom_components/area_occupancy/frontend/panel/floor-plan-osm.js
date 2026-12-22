// The house's outline from OpenStreetMap (#948): the panel that shows the map
// and keeps the building picked, and the guide it leaves on the drawn plan. The
// map is fetched by Home Assistant from OpenStreetMap, so none of it is asked
// for until the user agrees.

import { connectionLost, errorText } from "./errors.js";
import { PX_PER_M, escape } from "./floor-plan-shared.js";
import { pathOf } from "./plan-geometry.js";
import { BuildingTiles, ZOOM, measure, toDegrees, toSend } from "./tile-buildings.js";
import { MAP_STYLE, MIN_ZOOM, TileMap } from "./tile-map.js";

const SAVE = "area_occupancy/floor_plan/osm_save";
const REMOVE = "area_occupancy/floor_plan/osm_remove";
const TOKEN = "map_tiles/access_token";
/** Where Home Assistant is before anyone says otherwise (its `met` has the same). */
export const FACTORY_HOME = [52.3731339, 4.8903147];
/** How far from the home position a building may be and still be offered. */
const NEAR_M = 15;
/** The most map tiles of building shapes to want for one view. */
const VIEW_TILES = 12;

/** An ordinary outcome, not an error. */
export const NOT_FOUND =
  "OpenStreetMap doesn't have an outline for this spot. New homes are often missing. You can move the position a little, or carry on without: draw your rooms, or trace them from a picture.";
const NO_HOME = "Home Assistant's home position isn't set. Find your house on the map and click it.";
const NO_TILES = "The buildings couldn't be loaded from the map. Click the map to try again, or try again later.";

const PROBLEMS = {
  invalid_outline: "That shape can't be used as a house's outline. You can still draw your rooms yourself.",
  read_only: "The floor plan comes from NeonPlan 3D, so it can't take an outline here.",
  not_loaded: "Area Occupancy is still loading. Try again in a moment.",
  invalid_format: "This page and the integration don't match. Reload the page.",
  unauthorized: "Only an administrator can do this.",
  unknown_command: "Restart Home Assistant to finish updating Area Occupancy.",
};

/** What went wrong, in plain words. */
export function problem(err) {
  return PROBLEMS[err?.code] ?? errorText(err);
}

/** Home Assistant's home position, or null if nobody has set it. */
export function homeOf({ latitude, longitude } = {}) {
  const [lat, lon] = [Number(latitude), Number(longitude)];
  const unset = [[0, 0], FACTORY_HOME].some(([a, b]) => lat === a && lon === b);
  return Number.isFinite(lat) && Number.isFinite(lon) && !unset ? [lat, lon] : null;
}

/** The stored outline's corners, or null. */
export function outlineOf(building) {
  const points = building?.osm_outline?.points;
  return Array.isArray(points) && points.length >= 3 && points.every((p) => Number.isFinite(p?.[0]) && Number.isFinite(p?.[1]))
    ? points
    : null;
}

/** The floor made up for an outline on a plan with nothing else to draw. */
const GUIDE_FLOOR = "aod-osm";

/** The floors to draw: a plan with an outline and no rooms still shows it. */
export function guideFloors(floors, building) {
  if (floors.length || !outlineOf(building)) return floors;
  return [{ id: GUIDE_FLOOR, name: "", icon: null, openings: [], rooms: [] }];
}

/**
 * The floor the outline belongs to: the lowest with a room indoors, as the
 * server centres it there; without one, the lowest with anything to draw.
 */
export function guideBase(building) {
  const floors = [...(building?.floors ?? [])].sort((a, b) => (a.elevation ?? 0) - (b.elevation ?? 0));
  const floor =
    floors.find((f) => (f.rooms ?? []).some((r) => !r.outdoor)) ??
    floors.find((f) => f.rooms?.length || (f.plan_image && !f.plan_image.hidden));
  return floor?.id ?? GUIDE_FLOOR;
}

/**
 * A quiet guide under the rooms, over any picture: on the lowest floor, and
 * on the one being edited. Only the first is framed for it, so picking a
 * room moves nothing.
 */
export const osmLayer = {
  points(el, floor) {
    const building = el._plan.building;
    return floor.id === guideBase(building) ? (outlineOf(building) ?? []) : [];
  },
  svg(el, { floor, origin, editing }) {
    const points = outlineOf(el._plan.building);
    const drawing = el._trace?.floor === floor.id;
    const edited = drawing || (editing && (floor.id === el._pic?.open || floor.rooms.some((r) => r.id === el._outlineRoom)));
    if (!points || !(edited || floor.id === guideBase(el._plan.building))) return "";
    return `<path class="osm-guide" d="${pathOf(points, origin, PX_PER_M)}" aria-hidden="true"></path>`;
  },
};

/** OpenStreetMap's licence asks for this wherever its geometry is shown. */
export function credit({ attribution, attribution_url: url } = {}) {
  const text = escape(attribution || "© OpenStreetMap contributors");
  const href = String(url || "").startsWith("https://") ? url : "https://www.openstreetmap.org/copyright";
  return `<a class="osm-credit" href="${escape(href)}" target="_blank" rel="noopener noreferrer">${text}</a>`;
}

/** Under the drawn plan: where north is, and whose outline it is. */
export function outlineLegend(building) {
  if (!outlineOf(building)) return "";
  const north = Number(building.settings?.north) || 0;
  return `<span class="osm-north"><svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true" style="transform:rotate(${north}deg)"><path d="M0,-7 L4,5 L0,2 L-4,5 Z"></path></svg>North</span>
        <span>Outline ${credit(building.osm_outline)}</span>`;
}

/** What's known of the building on show: its size. */
export function facts(building) {
  const { area, width, depth } = measure(building);
  // The measurements keep their order right to left.
  return `<span><bdi>${width.toFixed(1)} × ${depth.toFixed(1)} m</bdi>, <bdi>${Math.round(area)} m²</bdi></span>${building.rings.length > 1 ? "<span>Courtyards are left out</span>" : ""}`;
}

/** What is said before anything is asked for. */
export function consent() {
  return `<p>This shows a map so you can click your house. It opens at Home Assistant's home position. Nothing is asked for until you press <b>Agree and show the map</b>.</p>
    <ul>
      <li>The map comes from OpenStreetMap's own servers (tile.openstreetmap.org and vector.openstreetmap.org), run by the OpenStreetMap Foundation.</li>
      <li>Your Home Assistant server asks for it, not your browser.</li>
      <li>They see which part of the map is shown. It opens on your home, so that shows them where it is to within a few houses. Clicking while zoomed out moves the map to the house you clicked, which shows them that too.</li>
      <li>They also see your home's internet address.</li>
      <li>Only the outline you choose is kept: its corners, where north is and where it stands, in the plan in Home Assistant (and so in its backups).</li>
    </ul>
    <p class="hint">New homes are often not on the map yet.</p>
    <div class="actions">
      <ha-button data-osm="agree">Agree and show the map</ha-button>
      <ha-button appearance="plain" data-osm="close">Cancel</ha-button>
    </div>`;
}

const STYLE = `
  :host { display: block; margin-block-start: var(--ha-space-3, 12px); margin-block-end: var(--ha-space-3, 12px); color: var(--primary-text-color);
    font-size: var(--ha-font-size-m, 14px); }
  .panel { border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-md, 8px);
    padding: var(--ha-space-3, 12px) var(--ha-space-4, 16px); }
  .panel:focus-visible { outline: 2px solid var(--primary-color); }
  h3 { margin: 0 0 var(--ha-space-2, 8px); font-size: var(--ha-font-size-l, 16px);
    font-weight: var(--ha-font-weight-medium, 500); }
  ul { margin: 0 0 var(--ha-space-3, 12px); padding-inline-start: 1.2em; }
  a[data-navigate] { color: var(--primary-color); }
  .actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--ha-space-2, 8px); margin-block-start: var(--ha-space-3, 12px); }
  .facts { display: flex; flex-wrap: wrap; column-gap: var(--ha-space-3, 12px); overflow-wrap: anywhere; }
  .hint, .facts > span { color: var(--secondary-text-color); font-size: var(--ha-font-size-s, 12px); }
  .fingers { display: none; }
  @media (pointer: coarse) { .fingers { display: inline; } }
  .osm-credit { color: var(--primary-color); }
  .status:empty { display: none; }
  .status { margin-block-start: var(--ha-space-2, 8px); }
  ha-alert { display: block; margin-block-start: var(--ha-space-2, 8px); }
  ${MAP_STYLE}
`;

const Base = globalThis.HTMLElement ?? class {};

export class AodOsmOutline extends Base {
  constructor() {
    super();
    this._view = "closed"; // closed, consent, picking, saving, confirm
    this._found = null; // the building on show
    this._map = null;
    this._tiles = null;
    this._unset = false; // no home position to open at
    this._picks = 0; // only the newest click counts
    this._outline = null;
    this._only = false; // NeonPlan's plan is drawn: nothing but Remove
    this._error = "";
    this._said = "";
    this._call = 0; // what arrives after the map has gone is dropped
  }

  connectedCallback() {
    if (this.shadowRoot) return;
    const root = this.attachShadow({ mode: "open" });
    // The map and the live region stay while the rest is redrawn.
    root.innerHTML = `<style>${STYLE}</style><div class="frame" tabindex="-1"><div class="head"></div><div class="map-slot"></div><div class="status" role="status" aria-live="polite"></div><div class="body"></div></div>`;
    root.addEventListener("click", (e) => this._onClick(e));
    root.addEventListener("keydown", (e) => this._onKey(e));
    this._render();
  }

  /** Left out of the page (another tab, Done): the map stops with it. */
  disconnectedCallback() {
    // A redraw of the card puts it straight back; only one left out is gone.
    queueMicrotask(() => {
      if (this.isConnected || !["consent", "picking", "saving"].includes(this._view)) return;
      const saving = this._view === "saving";
      this._drop();
      // A save under way finishes and says how it went.
      if (saving) return;
      this._view = "closed";
      this._error = this._said = "";
      this._render();
    });
  }

  set hass(hass) {
    this._hass = hass;
  }

  /** The plan's stored outline, as the floor_plan reply gives it. */
  set outline(outline) {
    const changed = Boolean(outline) !== Boolean(this._outline);
    this._outline = outline;
    if (changed && this._view === "closed") this._render();
  }

  /** Under NeonPlan's plan AOD can only take away what it still holds. */
  set removeOnly(only) {
    if (only === this._only) return;
    this._only = only;
    if (only && this._view !== "confirm") {
      this._drop();
      this._view = "closed";
    }
    this._render();
  }

  _render(focus) {
    const body = this.shadowRoot?.querySelector(".body");
    if (!body) return;
    const alert = this._error ? `<ha-alert alert-type="error">${escape(this._error)}</ha-alert>` : "";
    const open = this._view === "consent" || this._view === "picking" || this._view === "saving";
    const frame = this.shadowRoot.querySelector(".frame");
    frame.className = open ? "frame panel" : "frame";
    this.shadowRoot.querySelector(".head").innerHTML = open ? "<h3>Your house's outline from OpenStreetMap</h3>" : "";
    if (this._view === "confirm") {
      body.innerHTML = `<div class="actions" role="alertdialog" aria-label="Remove the outline?" aria-describedby="osm-remove-says">
          <span id="osm-remove-says">Remove the outline? Getting it back means finding your house on the map again.</span>
          <ha-button data-osm="remove-go">Remove</ha-button>
          <ha-button appearance="plain" data-osm="keep">Keep</ha-button>
        </div>${alert}`;
    } else if (this._view === "closed") {
      const remove = `<ha-button appearance="plain" data-osm="remove">Remove the outline</ha-button>`;
      body.innerHTML = `<div class="actions">
          ${this._only
            ? `<span>Area Occupancy still holds your home's position, from a house outline on its own plan.</span>${remove}`
            : `<ha-button appearance="plain" data-osm="open">Use my house's outline</ha-button>${this._outline ? remove : ""}`}
        </div>${alert}`;
    } else if (this._view === "consent") {
      body.innerHTML = `${consent()}${alert}`;
    } else {
      const saving = this._view === "saving" ? " disabled" : "";
      const home = this._unset ? `<p><a href="/config/general" data-navigate>Set the home position in Home Assistant</a></p>` : "";
      body.innerHTML = `${this._found ? `<p class="facts">${facts(this._found)}</p>` : ""}${home}${alert}
        <div class="actions">
          ${this._found ? `<ha-button data-osm="use"${saving}>Use this outline</ha-button>` : ""}
          <ha-button appearance="plain" data-osm="close"${saving}>Cancel</ha-button>
        </div>
        <p class="hint">Not right? Click your house on the map. <span class="fingers">Move the map with two fingers.</span></p>`;
    }
    this.shadowRoot.querySelector(".status").textContent = this._said;
    if (focus) requestAnimationFrame(() => this.shadowRoot.querySelector(focus)?.focus());
  }

  _open() {
    this._view = "consent";
    this._error = this._said = "";
    // Not on "Agree": a second Enter mustn't send anything.
    this._render(".frame");
  }

  /** Ask before removing, or put the question away. */
  _confirm(asking) {
    this._view = asking ? "confirm" : "closed";
    this._error = this._said = "";
    // The safe answer has the focus, and what asked gets it back.
    this._render(`[data-osm="${asking ? "keep" : "remove"}"]`);
  }

  /** Take the map away, and whatever was being loaded for it. */
  _drop() {
    this._call += 1;
    this._found = null;
    this._tiles?.destroy();
    this._map?.destroy();
    this._map = this._tiles = null;
  }

  _close() {
    if (this._view === "saving") return;
    this._drop();
    this._view = "closed";
    this._error = this._said = "";
    this._render('[data-osm="open"]');
  }

  /** Consent given: the map opens at home, and the house there is outlined. */
  _agree() {
    if (this._view !== "consent") return;
    const home = homeOf(this._hass.config);
    this._unset = !home;
    this._view = "picking";
    this._error = "";
    const token = () => this._hass.callWS({ type: TOKEN });
    const url = (path) => this._hass.hassUrl?.(path) ?? path;
    this._tiles = new BuildingTiles({ token, url });
    this._map = new TileMap({
      centre: home ?? FACTORY_HOME,
      // Far enough out to find a home by hand.
      ...(home ? { pin: home } : { zoom: 5, minZoom: 5 }),
      token,
      url,
      pick: (lat, lon) => this._pick([lat, lon]),
      hover: (place) => this._hover(place),
      moved: (map) => this._wantView(map),
    });
    this.shadowRoot.querySelector(".map-slot").append(this._map.el);
    this._said = home ? "Looking for your house…" : NO_HOME;
    this._render(".frame");
    if (home) this._findHome(home);
  }

  async _findHome(home) {
    const [call, picks] = [this._call, this._picks];
    const current = () => call === this._call && picks === this._picks;
    try {
      const found = await this._tiles.pick(...home, NEAR_M);
      // A click meanwhile is the newer answer.
      if (!current()) return;
      if (found) return this._choose(found);
      this._said = NOT_FOUND;
    } catch {
      if (!current()) return;
      this._error = NO_TILES;
      this._said = "";
    }
    this._render();
  }

  _choose(building) {
    this._found = building;
    this._map.outline = building.rings.map((ring) => ring.map(toDegrees));
    this._error = "";
    this._said = "Is this your house?";
    this._render();
  }

  /** A click on the map: the building there is picked, or nothing changes. */
  async _pick(place) {
    if (this._view !== "picking") return;
    if (this._map.zoom < MIN_ZOOM) return this._map.goTo(place, 4);
    const call = this._call;
    const picks = ++this._picks;
    const current = () => call === this._call && picks === this._picks && this._view === "picking";
    try {
      const found = await this._tiles.pick(...place);
      if (!current()) return;
      if (found) return this._choose(found);
      this._error = "";
      this._said = "There's no building there.";
    } catch {
      if (!current()) return;
      this._error = NO_TILES;
      this._said = "";
    }
    this._render();
  }

  _hover(place) {
    if (this._view !== "picking") return;
    const under = place && this._map.zoom >= MIN_ZOOM ? this._tiles.under(...place) : null;
    this._map.hovered = under ? under.rings.map((ring) => ring.map(toDegrees)) : null;
  }

  /** Have the building shapes for what's on screen, once close enough. */
  _wantView(map) {
    if (!this._tiles || map.zoom < MIN_ZOOM) return;
    // World pixels at the map's zoom to the building tiles they fall in.
    const units = 4096 / (256 * 2 ** (map.zoom - ZOOM));
    const [from, to] = map.corners().map((corner) => corner.map((v) => v * units));
    // A tile that fails is said when its building is wanted.
    this._tiles.need(BuildingTiles.covering(from, to).slice(0, VIEW_TILES)).catch(() => {});
  }

  async _change(message, said) {
    const removing = message.type === REMOVE;
    try {
      await this._hass.callWS(message);
    } catch (err) {
      if (connectionLost(err)) return this._lost(removing);
      // Already gone is what removing asked for.
      if (removing && err?.code === "not_found") return this._done(said);
      this._error = problem(err);
      this._said = "";
      if (this._view === "saving") {
        this._view = this._map ? "picking" : "closed";
      }
      this._render(this._view === "closed" ? '[data-osm="open"]' : ".frame");
      // The plan may not be what the page thinks: fetch it again.
      this.dispatchEvent(new CustomEvent("osm-changed", { bubbles: true, composed: true }));
      return;
    }
    this._done(said);
  }

  /** The call may or may not have arrived: fetch the plan once it can be. */
  _lost(removing) {
    this._drop();
    this._view = "closed";
    this._error = "";
    this._said = `Connection lost. The outline may have been ${removing ? "removed" : "saved"}: the plan is fetched again once the connection is back.`;
    this._render(".actions ha-button");
    const connection = this._hass.connection;
    const changed = () => this.dispatchEvent(new CustomEvent("osm-changed", { bubbles: true, composed: true }));
    const ready = () => {
      connection.removeEventListener("ready", ready);
      // Left the page meanwhile: it fetches the plan afresh when next opened.
      if (this.isConnected) changed();
    };
    connection?.addEventListener("ready", ready);
  }

  _done(said) {
    this._drop();
    this._view = "closed";
    this._error = "";
    this._said = said;
    this._render('[data-osm="open"]');
    this.dispatchEvent(new CustomEvent("osm-changed", { bubbles: true, composed: true }));
  }

  _onClick(event) {
    const link = event.target.closest?.("a[data-navigate]");
    if (link) {
      // Home Assistant's own navigation, as the panel does: no reload.
      event.preventDefault();
      history.pushState(null, "", link.getAttribute("href"));
      window.dispatchEvent(new CustomEvent("location-changed", { detail: { replace: false } }));
      return;
    }
    const action = event.target.closest?.("[data-osm]")?.dataset.osm;
    if (action === "open") this._open();
    else if (action === "close") this._close();
    else if (action === "agree") this._agree();
    else if (action === "remove") this._confirm(true);
    else if (action === "keep") this._confirm(false);
    else if (action === "remove-go" && this._view === "confirm") {
      this._view = "closed";
      this._render();
      this._change({ type: REMOVE }, "The outline has been removed.");
    }
    else if (action === "use" && this._view === "picking" && this._found) {
      this._view = "saving";
      this._render();
      this._change({ type: SAVE, ...toSend(this._found) }, "The outline is on the plan. Draw your rooms inside it.");
    }
  }

  _onKey(event) {
    if (event.key === "Escape" && this._view !== "closed" && this._view !== "saving") {
      event.preventDefault();
      if (this._view === "confirm") this._confirm(false);
      else this._close();
    }
  }
}

if (globalThis.customElements && !customElements.get("aod-osm-outline")) customElements.define("aod-osm-outline", AodOsmOutline);

/**
 * Put the panel in its place on the Floor plan tab: one element for as long
 * as the plan is edited, so a redraw of the card keeps what it was doing.
 */
export function mountOutline(panel) {
  const slot = panel._content?.querySelector("[data-osm-slot]");
  if (!slot) return;
  panel._osm ??= document.createElement("aod-osm-outline");
  panel._osm.hass = panel._hass;
  panel._osm.removeOnly = panel._plan.data?.source === "neonplan";
  panel._osm.outline = panel._plan.data?.building?.osm_outline ?? null;
  if (panel._osm.parentNode !== slot) slot.append(panel._osm);
}
