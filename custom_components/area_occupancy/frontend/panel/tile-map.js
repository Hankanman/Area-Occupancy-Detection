// A small slippy map for picking out a house (#948): plain <img> tiles from Home
// Assistant's own `map_tiles` proxy, so the browser asks nobody else for
// anything. Web Mercator, drag to pan, wheel and buttons to zoom. Made only once
// the user has agreed, and without tiles it still draws the outline.

const TILE = 256;
export const MIN_ZOOM = 15; // buildings show from here in
export const MAX_ZOOM = 19; // as far as the proxy's raster tiles go
/** Further than this between press and release is a drag, not a click. */
const DRAG_PX = 6;
const KEY_STEP = 60;
const WHEEL_STEP = 100;
const MAX_LAT = 85.0511287798;

/** A place in pixels of the whole world at a zoom. */
export function project(lat, lon, zoom) {
  const size = TILE * 2 ** zoom;
  const sin = Math.sin((Math.max(-MAX_LAT, Math.min(MAX_LAT, lat)) * Math.PI) / 180);
  return [((lon + 180) / 360) * size, (0.5 - Math.log((1 + sin) / (1 - sin)) / (4 * Math.PI)) * size];
}

/** The place at a world pixel, the longitude brought back into -180 to 180. */
export function unproject(x, y, zoom) {
  const size = TILE * 2 ** zoom;
  const lat = (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / size))) * 180) / Math.PI;
  const lon = ((((x / size) % 1) + 1) % 1) * 360 - 180;
  return [lat, lon];
}

/** The tiles a view of this size touches, and where each goes in it. */
export function tilesInView([x, y], zoom, width, height) {
  const [left, top] = [x - width / 2, y - height / 2];
  const count = 2 ** zoom;
  const tiles = [];
  for (let row = Math.floor(top / TILE); row * TILE < top + height; row += 1) {
    if (row < 0 || row >= count) continue;
    for (let col = Math.floor(left / TILE); col * TILE < left + width; col += 1) {
      tiles.push({ z: zoom, x: ((col % count) + count) % count, y: row, left: col * TILE - left, top: row * TILE - top });
    }
  }
  return tiles;
}

export const MAP_STYLE = `
  .map { position: relative; overflow: hidden; height: min(360px, 55vh); margin-block-end: var(--ha-space-2, 8px);
    background: var(--secondary-background-color); border: 1px solid var(--divider-color);
    border-radius: var(--ha-border-radius-md, 8px); cursor: crosshair; user-select: none; touch-action: pan-y; }
  .map:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 1px; }
  .map img { position: absolute; inset-block-start: 0; inset-inline-start: 0; width: ${TILE}px; height: ${TILE}px; max-width: none; }
  .map > svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .map > svg path { fill: none; stroke-linejoin: round; }
  .map .halo { stroke: var(--card-background-color, white); stroke-width: 6px; }
  .map .house { stroke: var(--primary-color); stroke-width: 3px; fill: var(--primary-color); fill-opacity: 0.25; fill-rule: evenodd; }
  .map .hover { stroke: var(--primary-color); stroke-width: 2px; fill: var(--primary-color); fill-opacity: 0.12; fill-rule: evenodd; }
  .map .pin { fill: var(--primary-text-color); stroke: var(--card-background-color, white); stroke-width: 2px; }
  .map .cross { display: none; position: absolute; inset: 0; margin: auto; width: 24px; height: 24px; pointer-events: none;
    background: linear-gradient(#000, #000) center / 2px 100% no-repeat, linear-gradient(#000, #000) center / 100% 2px no-repeat; }
  .map:focus-visible .cross { display: block; }
  .map .zoom { position: absolute; inset-block-start: 8px; inset-inline-end: 8px; display: flex; flex-direction: column; gap: 4px; }
  .map button { width: 36px; height: 36px; padding: 0; font: inherit; font-size: 20px; cursor: pointer;
    color: var(--primary-text-color); background: var(--card-background-color);
    border: 1px solid var(--divider-color); border-radius: var(--ha-border-radius-sm, 4px); }
  .map .attribution { position: absolute; inset-block-end: 0; inset-inline-end: 0; padding: 2px 6px; cursor: auto;
    font-size: var(--ha-font-size-s, 12px); color: var(--primary-text-color); background: var(--card-background-color); }
`;

const SKELETON = `<div class="tiles"></div>
  <svg aria-hidden="true"><path class="hover"></path><path class="halo"></path><path class="house"></path><circle class="pin" r="5"></circle></svg>
  <span class="cross"></span>
  <span class="zoom"><button type="button" data-zoom="1" aria-label="Zoom in">+</button><button type="button" data-zoom="-1" aria-label="Zoom out">−</button></span>
  <span class="attribution"><a class="osm-credit" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">© OpenStreetMap contributors</a></span>`;

export class TileMap {
  /**
   * `token` resolves to the proxy's access token. `pick` and `hover` take a
   * place, `hover` null when the pointer leaves; `moved` hears of each redraw.
   * `pin` marks home.
   */
  constructor({ centre, zoom = MAX_ZOOM, minZoom = MIN_ZOOM, pin = null, token, url = (path) => path, pick, hover = () => {}, moved = () => {} }) {
    this.zoom = zoom;
    this.minZoom = minZoom;
    this.centre = project(...centre, this.zoom);
    this._pin = pin;
    this._getToken = token;
    this._url = url;
    this._pick = pick;
    this._hover = hover;
    this._moved = moved;
    this._outline = null;
    this._hovered = null;
    this._images = new Map();
    this._token = null;
    this._mayRefresh = true;
    this._press = null;
    this._wheel = 0;
    this._gone = false;

    const el = (this.el = document.createElement("div"));
    el.className = "map";
    el.tabIndex = 0;
    el.dir = "ltr"; // a map isn't mirrored
    el.setAttribute("role", "application");
    el.setAttribute("aria-label", "Map. Arrow keys move it, plus and minus zoom, Enter picks the house at the centre.");
    el.innerHTML = SKELETON;
    this._layer = el.querySelector(".tiles");
    for (const [type, handler] of [["pointerdown", "down"], ["pointermove", "move"], ["pointerup", "up"], ["pointercancel", "cancel"], ["pointerleave", "leave"], ["keydown", "key"], ["click", "button"]]) {
      el.addEventListener(type, (e) => this[handler](e));
    }
    // One finger scrolls the page; two move the map.
    for (const type of ["touchstart", "touchmove", "touchend"]) el.addEventListener(type, (e) => this.touch(e), { passive: false });
    el.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    this._resize = globalThis.ResizeObserver && new ResizeObserver(() => this.draw());
    this._resize?.observe(el);

    this._fetchToken().then(() => this.draw());
    this.draw();
  }

  /** Nothing is asked for from here on: the user has said stop. */
  destroy() {
    this._gone = true;
    this._resize?.disconnect();
    this.el.remove();
  }

  /** A building's rings of [latitude, longitude], or null. */
  set outline(rings) {
    this._outline = rings;
    this._paths();
  }

  /** The same, for the one under the pointer. */
  set hovered(rings) {
    this._hovered = rings;
    this._paths();
  }

  get size() {
    return [this.el.clientWidth || 600, this.el.clientHeight || 360];
  }

  async _fetchToken() {
    try {
      this._token = (await this._getToken()).token;
    } catch {
      // No tiles: the outline shows on the plain background.
    }
  }

  _src({ z, x, y }) {
    return this._url(`/api/map_tiles/raster/${z}/${x}/${y}.png?token=${encodeURIComponent(this._token)}`);
  }

  /** A token lasts under an hour: fetch a new one, once, when a tile fails. */
  async _failed(image) {
    if (this._gone) return;
    image.style.visibility = "hidden";
    if (image.token !== this._token) return this._reload(image);
    if (!this._mayRefresh) return;
    this._mayRefresh = false;
    const old = this._token;
    await this._fetchToken();
    if (this._gone) return;
    if (this._token !== old) for (const each of this._images.values()) if (each.style.visibility === "hidden") this._reload(each);
  }

  _reload(image) {
    image.token = this._token;
    image.src = this._src(image.tile);
  }

  _loaded(image) {
    image.style.visibility = "";
    if (image.token === this._token) this._mayRefresh = true;
  }

  draw() {
    // A token that arrives late, or a resize, draws nothing once destroyed.
    if (this._gone) return;
    const [width, height] = this.size;
    const wanted = this._token ? tilesInView(this.centre, this.zoom, width, height) : [];
    const kept = new Map();
    for (const tile of wanted) {
      // By where it lands too: a view wider than the world repeats it.
      const key = `${tile.z}/${tile.x}/${tile.y}/${Math.round(tile.left + this.centre[0])}`;
      let image = this._images.get(key);
      if (!image) {
        image = document.createElement("img");
        image.alt = "";
        image.draggable = false;
        image.tile = tile;
        image.addEventListener("error", () => this._failed(image));
        image.addEventListener("load", () => this._loaded(image));
        this._reload(image);
        this._layer.append(image);
      }
      image.style.transform = `translate(${Math.round(tile.left)}px, ${Math.round(tile.top)}px)`;
      kept.set(key, image);
    }
    for (const [key, image] of this._images) if (!kept.has(key)) image.remove();
    this._images = kept;
    this._paths();
    this._moved(this);
  }

  _paths() {
    const house = this.path(this._outline);
    for (const name of [".halo", ".house"]) this.el.querySelector(name).setAttribute("d", house);
    this.el.querySelector(".hover").setAttribute("d", this.path(this._hovered));
    const pin = this.el.querySelector(".pin");
    const [x, y] = this._pin ? this._inView(this._pin) : [-99, -99];
    pin.setAttribute("cx", x.toFixed(1));
    pin.setAttribute("cy", y.toFixed(1));
  }

  _inView([lat, lon]) {
    const [width, height] = this.size;
    const [x, y] = project(lat, lon, this.zoom);
    return [x - this.centre[0] + width / 2, y - this.centre[1] + height / 2];
  }

  /** Rings in the view's pixels. */
  path(rings) {
    return (rings ?? []).map((ring) => `M${ring.map((p) => this._inView(p).map((v) => v.toFixed(1)).join(",")).join(" L")} Z`).join(" ");
  }

  pan(dx, dy) {
    this.centre = [this.centre[0] + dx, this.centre[1] + dy];
    this.draw();
  }

  /** True when the zoom changed. */
  zoomBy(steps) {
    const zoom = Math.max(this.minZoom, Math.min(MAX_ZOOM, this.zoom + steps));
    if (zoom === this.zoom) return false;
    this.centre = this.centre.map((v) => v * 2 ** (zoom - this.zoom));
    this.zoom = zoom;
    this.draw();
    return true;
  }

  /** The place this far from the view's top left, or else at its centre. */
  placeAt(at) {
    const [width, height] = this.size;
    const [x, y] = at ?? [width / 2, height / 2];
    return unproject(this.centre[0] + x - width / 2, this.centre[1] + y - height / 2, this.zoom);
  }

  pickAt(at) {
    this._pick(...this.placeAt(at));
  }

  /** Come closer, keeping this place in the middle. */
  goTo([lat, lon], steps) {
    this.centre = project(lat, lon, this.zoom);
    if (!this.zoomBy(steps)) this.draw();
  }

  /** The world pixels at the view's top left and bottom right. */
  corners() {
    const [width, height] = this.size;
    const [x, y] = this.centre;
    return [
      [x - width / 2, y - height / 2],
      [x + width / 2, y + height / 2],
    ];
  }

  _own(event) {
    return Boolean(event.target.closest?.("button, a"));
  }

  down(event) {
    if (this._own(event) || event.button > 0) return;
    // A second finger makes it a gesture, never a click.
    if (event.isPrimary === false) {
      if (this._press) this._press.dragged = true;
      return;
    }
    const at = [event.clientX, event.clientY];
    this._press = { id: event.pointerId, start: at, last: at, dragged: false };
    this.el.setPointerCapture?.(event.pointerId);
  }

  move(event) {
    const press = this._press;
    const at = [event.clientX, event.clientY];
    if (!press && event.pointerType !== "touch") {
      const box = this.el.getBoundingClientRect();
      this._hover(this._own(event) ? null : this.placeAt([at[0] - box.left, at[1] - box.top]));
    }
    if (!press || press.id !== event.pointerId) return;
    press.dragged ||= Math.hypot(at[0] - press.start[0], at[1] - press.start[1]) > DRAG_PX;
    if (!press.dragged) return;
    // One finger up or down is the page's to scroll.
    const down = event.pointerType === "touch" ? 0 : press.last[1] - at[1];
    if (!this._fingers) this.pan(press.last[0] - at[0], down);
    press.last = at;
  }

  up(event) {
    const press = this._press;
    if (!press || press.id !== event.pointerId) return;
    this._press = null;
    if (press.dragged) return;
    const box = this.el.getBoundingClientRect();
    this.pickAt([event.clientX - box.left, event.clientY - box.top]);
  }

  cancel() {
    this._press = null;
  }

  leave() {
    this._hover(null);
  }

  touch(event) {
    if (event.touches.length !== 2) {
      this._fingers = null;
      return;
    }
    event.preventDefault();
    const [a, b] = event.touches;
    const at = [(a.clientX + b.clientX) / 2, (a.clientY + b.clientY) / 2];
    if (this._fingers) this.pan(this._fingers[0] - at[0], this._fingers[1] - at[1]);
    if (this._press) this._press.dragged = true;
    this._fingers = at;
  }

  /** At the last zoom either way, the page scrolls as usual. */
  wheel(event) {
    const out = event.deltaY > 0;
    if (this.zoom === (out ? this.minZoom : MAX_ZOOM)) return;
    event.preventDefault();
    // A trackpad sends many small turns; a mouse wheel one large one.
    this._wheel += event.deltaMode ? Math.sign(event.deltaY) * WHEEL_STEP : event.deltaY;
    if (Math.abs(this._wheel) < WHEEL_STEP) return;
    this._wheel = 0;
    this.zoomBy(out ? -1 : 1);
  }

  button(event) {
    const steps = event.target.closest?.("[data-zoom]")?.dataset.zoom;
    if (steps) this.zoomBy(Number(steps));
  }

  key(event) {
    if (this._own(event)) return;
    const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (arrows[event.key]) this.pan(...arrows[event.key].map((v) => v * KEY_STEP));
    else if (event.key === "+" || event.key === "=") this.zoomBy(1);
    else if (event.key === "-") this.zoomBy(-1);
    else if (event.key === "Enter") this.pickAt();
    else return;
    event.preventDefault();
  }
}
