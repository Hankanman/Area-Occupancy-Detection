// The buildings in OpenStreetMap's vector tiles (#948), fetched through Home
// Assistant's `map_tiles` proxy. A building cut by a tile's edge is joined up
// again, and until it can be it isn't offered. Each tile's polygons are cut back
// to the tile's own square first, so whatever buffer the server adds, the pieces
// meet without overlapping.

import { decodeLayer, signedArea } from "./mvt.js";
import { project, unproject } from "./tile-map.js";

export const ZOOM = 14;
/** A tile's width in the units all tiles are brought to. */
const T = 4096;
/** Pieces of one wall can differ by this much either side of an edge. */
const SNAP = 2;
/** As far as a rounded crossing of a tile's edge can be off its wall. */
const ROUNDED = 1.5;
/** Tiles kept: beyond this the one longest unwanted goes. */
const MAX_TILES = 40;
const MIN_M2 = 10;
const MAX_M2 = 5000;

/** A place in units of the whole world. */
export function toUnits(lat, lon) {
  return project(lat, lon, ZOOM).map((v) => v * (T / 256));
}

export const toDegrees = ([x, y]) => unproject(x / (T / 256), y / (T / 256), ZOOM);

const unitsPerMetre = (lat) => (T * 2 ** ZOOM) / (40_075_016.686 * Math.cos((lat * Math.PI) / 180));

/** The part of a ring on one side of a line (Sutherland-Hodgman). */
function clip(ring, axis, limit, side) {
  const out = [];
  for (let i = 0; i < ring.length; i += 1) {
    const [a, b] = [ring[i], ring[(i + 1) % ring.length]];
    const [inA, inB] = [(a[axis] - limit) * side >= 0, (b[axis] - limit) * side >= 0];
    if (inA) out.push(a);
    if (inA !== inB) {
      const t = (limit - a[axis]) / (b[axis] - a[axis]);
      const cut = [Math.round(a[0] + t * (b[0] - a[0])), Math.round(a[1] + t * (b[1] - a[1]))];
      cut[axis] = limit;
      out.push(cut);
    }
  }
  return out;
}

const same = (a, b) => a[0] === b[0] && a[1] === b[1];

function clipToTile(ring, x0, y0) {
  let out = clip(ring, 0, x0, 1);
  out = clip(out, 0, x0 + T, -1);
  out = clip(out, 1, y0, 1);
  out = clip(out, 1, y0 + T, -1);
  out = out.filter((p, i) => !same(p, out[(i + 1) % out.length]));
  return out.length >= 3 && signedArea(out) ? out : null;
}

/** The grid line an edge runs along, as [axis, value], or null. */
function onLine(a, b) {
  for (const axis of [0, 1]) if (a[axis] === b[axis] && a[axis] % T === 0) return [axis, a[axis]];
  return null;
}

const edgesOf = (ring) => ring.map((a, i) => [a, ring[(i + 1) % ring.length]]);

export function contains(ring, [x, y]) {
  let inside = false;
  for (const [[ax, ay], [bx, by]] of edgesOf(ring)) {
    if (ay > y !== by > y && x < ax + ((y - ay) * (bx - ax)) / (by - ay)) inside = !inside;
  }
  return inside;
}

function distance(ring, [x, y]) {
  return Math.min(
    ...edgesOf(ring).map(([[ax, ay], [bx, by]]) => {
      const [dx, dy] = [bx - ax, by - ay];
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
      return Math.hypot(x - ax - t * dx, y - ay - t * dy);
    })
  );
}

/** Join directed edges into loops, hugging the inside where loops touch. */
function trace(edges) {
  const from = new Map();
  for (const edge of edges) {
    const key = String(edge[0]);
    from.set(key, [...(from.get(key) ?? []), edge]);
  }
  const used = new Set();
  const loops = [];
  for (const first of edges) {
    if (used.has(first)) continue;
    const loop = [];
    let edge = first;
    while (edge && !used.has(edge)) {
      used.add(edge);
      loop.push(edge[0]);
      const [a, b] = edge;
      const turn = ([, c]) => {
        const [ux, uy, vx, vy] = [b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]];
        return Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy);
      };
      edge = (from.get(String(b)) ?? []).filter((e) => !used.has(e)).sort((p, q) => turn(q) - turn(p))[0];
    }
    // Corners left on a straight wall by the join say nothing. Where a slanted
    // wall crossed a tile's edge, the crossing was rounded to the grid, so it
    // may sit a unit off the wall. That's a point on a grid line with neither
    // wall running along the line: one that does is a corner of the building.
    const corners = loop.filter((p, i) => {
      const [a, b] = [loop[(i + loop.length - 1) % loop.length], loop[(i + 1) % loop.length]];
      const cross = (p[0] - a[0]) * (b[1] - p[1]) - (p[1] - a[1]) * (b[0] - p[0]);
      const along = (q) => [0, 1].some((axis) => p[axis] % T === 0 && q[axis] === p[axis]);
      const crossing = (p[0] % T === 0 || p[1] % T === 0) && !along(a) && !along(b);
      return Math.abs(cross) > (crossing ? ROUNDED * Math.hypot(b[0] - a[0], b[1] - a[1]) : 0);
    });
    if (corners.length >= 3) loops.push(corners);
  }
  return loops;
}

/** Make whole the pieces that meet along tile edges. Each is [outer, ...holes]. */
function join(pieces) {
  // Bring near-equal corners on each grid line together.
  const lines = new Map();
  for (const piece of pieces) {
    for (const ring of piece) {
      for (const p of ring) {
        for (const axis of [0, 1]) {
          if (p[axis] % T) continue;
          const key = `${axis}:${p[axis]}`;
          if (!lines.has(key)) lines.set(key, []);
          lines.get(key).push(p[1 - axis]);
        }
      }
    }
  }
  const snapped = new Map();
  for (const [key, values] of lines) {
    const map = new Map();
    let kept = -Infinity;
    for (const v of [...new Set(values)].sort((a, b) => a - b)) {
      // A tile corner stays where it is.
      if (v - kept > SNAP || v % T === 0) kept = v;
      map.set(v, kept);
    }
    snapped.set(key, map);
  }
  const snap = (p) => [0, 1].map((axis) => snapped.get(`${1 - axis}:${p[1 - axis]}`)?.get(p[axis]) ?? p[axis]);

  const group = pieces.map((_, i) => i);
  const find = (i) => (group[i] === i ? i : (group[i] = find(group[i])));
  const own = pieces.map(() => []); // edges inside a tile
  const shared = new Map(); // bits of grid line -> who runs along them, and which way
  pieces.forEach((piece, i) => {
    for (const ring of piece) {
      for (let [a, b] of edgesOf(ring.map(snap))) {
        if (same(a, b)) continue;
        const line = onLine(a, b);
        if (!line) {
          own[i].push([a, b]);
          continue;
        }
        const [axis, at] = line;
        const [lo, hi] = [a[1 - axis], b[1 - axis]].sort((p, q) => p - q);
        const stops = [...new Set(snapped.get(`${axis}:${at}`).values())].filter((v) => v >= lo && v <= hi).sort((p, q) => p - q);
        const way = b[1 - axis] > a[1 - axis] ? 1 : -1;
        for (let n = 1; n < stops.length; n += 1) {
          const key = `${axis}:${at}:${stops[n - 1]}:${stops[n]}`;
          if (!shared.has(key)) shared.set(key, []);
          shared.get(key).push([i, way]);
        }
      }
    }
  });
  // Pieces running opposite ways along one bit of line are one building.
  for (const users of shared.values()) {
    for (const [i, way] of users) for (const [j, other] of users) if (way !== other) group[find(i)] = find(j);
  }

  const edges = new Map();
  pieces.forEach((_, i) => edges.set(find(i), [...(edges.get(find(i)) ?? []), ...own[i]]));
  for (const [key, users] of shared) {
    const [axis, at, lo, hi] = key.split(":").map(Number);
    const net = new Map();
    for (const [i, way] of users) net.set(find(i), (net.get(find(i)) ?? 0) + way);
    for (const [root, sum] of net) {
      if (!sum) continue;
      const point = (v) => (axis === 0 ? [at, v] : [v, at]);
      edges.get(root).push(sum > 0 ? [point(lo), point(hi)] : [point(hi), point(lo)]);
    }
  }
  const whole = [];
  for (const group_ of edges.values()) {
    const loops = trace(group_);
    const outers = loops.filter((l) => signedArea(l) > 0).map((l) => [l]);
    for (const hole of loops.filter((l) => signedArea(l) < 0)) outers.find(([o]) => contains(o, hole[0]))?.push(hole);
    whole.push(...outers);
  }
  return whole;
}

export class Buildings {
  constructor() {
    this._tiles = new Map(); // "x,y" -> pieces
    this._all = null;
  }

  has(x, y) {
    return this._tiles.has(`${x},${y}`);
  }

  drop(x, y) {
    this._tiles.delete(`${x},${y}`);
    this._all = null;
  }

  add(x, y, polygons, extent) {
    const [x0, y0] = [x * T, y * T];
    const pieces = [];
    for (const [outer, ...holes] of polygons) {
      const place = (ring) => clipToTile(ring.map(([u, v]) => [x0 + Math.round((u * T) / extent), y0 + Math.round((v * T) / extent)]), x0, y0);
      const kept = place(outer);
      if (kept) pieces.push([kept, ...holes.map(place).filter(Boolean)]);
    }
    this._tiles.set(`${x},${y}`, pieces);
    this._all = null;
  }

  /** Every building: its rings, and the tiles it may run on into. */
  all() {
    if (this._all) return this._all;
    const [alone, cut] = [[], []];
    for (const pieces of this._tiles.values()) {
      for (const piece of pieces) (piece.some((ring) => edgesOf(ring).some(([a, b]) => onLine(a, b))) ? cut : alone).push(piece);
    }
    this._all = [...alone, ...join(cut)].map((rings) => {
      const needs = new Map();
      for (const [a, b] of rings.flatMap(edgesOf)) {
        const line = onLine(a, b);
        if (!line) continue;
        const [axis, at] = line;
        const other = Math.floor((a[1 - axis] + b[1 - axis]) / 2 / T);
        for (const near of [at / T - 1, at / T]) {
          const tile = axis === 0 ? [near, other] : [other, near];
          if (!this.has(...tile)) needs.set(String(tile), tile);
        }
      }
      return { rings, needs: [...needs.values()] };
    });
    return this._all;
  }

  /** The building a point is in, not counting its courtyards. */
  at(point) {
    return this.all().find(({ rings: [outer, ...holes] }) => contains(outer, point) && !holes.some((h) => contains(h, point))) ?? null;
  }

  /** The nearest building of a house's size within `reach` units. */
  near(point, reach, fits) {
    let best = null;
    let closest = reach;
    for (const building of this.all()) {
      const d = distance(building.rings[0], point);
      // One still cut may be any size: its tiles are fetched to find out.
      if (d <= closest && (building.needs.length || fits(building))) [best, closest] = [building, d];
    }
    return best;
  }
}

/** What is known of a building's size, in metres. */
export function measure({ rings: [outer] }) {
  const scale = unitsPerMetre(toDegrees(outer[0])[0]);
  const points = outer.map(([x, y]) => [(x - outer[0][0]) / scale, (y - outer[0][1]) / scale]);
  // The box along the longest wall.
  const [a, b] = edgesOf(points).reduce((best, e) => (Math.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1]) > Math.hypot(best[1][0] - best[0][0], best[1][1] - best[0][1]) ? e : best));
  const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const turned = points.map(([x, y]) => [x * Math.cos(angle) + y * Math.sin(angle), y * Math.cos(angle) - x * Math.sin(angle)]);
  const span = (axis) => Math.max(...turned.map((p) => p[axis])) - Math.min(...turned.map((p) => p[axis]));
  return { area: Math.abs(signedArea(points)) / 2, width: span(0), depth: span(1) };
}

const isHouseSized = (building) => {
  const { area } = measure(building);
  return area >= MIN_M2 && area <= MAX_M2;
};

/** A building as the server takes it: metres east and south of its first corner. */
export function toSend({ rings }) {
  const places = rings[0].map(toDegrees);
  const [latitude, longitude] = places[0];
  const phi = (latitude * Math.PI) / 180;
  // Metres in a degree on the WGS84 ellipsoid.
  const north = 111_132.954 - 559.822 * Math.cos(2 * phi) + 1.175 * Math.cos(4 * phi);
  const east = 111_412.84 * Math.cos(phi) - 93.5 * Math.cos(3 * phi);
  const mm = (v) => Math.round(v * 1000) / 1000 + 0;
  const corners = places.map(([lat, lon]) => [mm(((((lon - longitude + 540) % 360) - 180) * east)), mm((latitude - lat) * north)]);
  return { latitude, longitude, corners, holes_dropped: rings.length > 1 };
}

/** The tiles, fetched once each as they're wanted. */
export class BuildingTiles {
  /** `token` resolves to the proxy's access token. */
  constructor({ token, url = (path) => path, fetch = (u) => globalThis.fetch(u) }) {
    this.buildings = new Buildings();
    this._getToken = token;
    this._url = url;
    this._fetch = fetch;
    this._token = null;
    this._loading = new Map(); // least recently wanted first
    this._gone = false;
  }

  /** Nothing is asked for from here on: the user has said stop. */
  destroy() {
    this._gone = true;
  }

  async _get(x, y) {
    const count = 2 ** ZOOM;
    const path = `/api/map_tiles/vector/${ZOOM}/${((x % count) + count) % count}/${y}.mvt`;
    const ask = async () => {
      const { token } = await this._token;
      if (this._gone) throw new Error("closed");
      return this._fetch(this._url(`${path}?token=${encodeURIComponent(token)}`));
    };
    this._token ??= this._getToken();
    const used = this._token;
    let reply = await ask();
    if (reply.status === 403) {
      // Expired: fetch it anew, once, whoever else found out too.
      if (this._token === used) this._token = this._getToken();
      reply = await ask();
    }
    if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
    const layer = decodeLayer(new Uint8Array(await reply.arrayBuffer()), "buildings");
    if (!layer) throw new Error("unreadable tile");
    this.buildings.add(x, y, layer.polygons, layer.extent);
  }

  /** Have these tiles. One that failed stays failed until `retry`. */
  need(tiles) {
    if (this._gone) return Promise.reject(new Error("closed"));
    const wanted = new Set(tiles.map(String));
    return Promise.all(
      tiles.map(([x, y]) => {
        const key = `${x},${y}`;
        let loading = this._loading.get(key);
        if (loading) this._loading.delete(key);
        else {
          this._makeRoom(wanted);
          loading = this._get(x, y).then(
            () => {
              loading.done = true;
            },
            (err) => {
              loading.done = loading.failed = true;
              this._token = null;
              throw err;
            }
          );
        }
        this._loading.set(key, loading);
        return loading;
      })
    );
  }

  _makeRoom(wanted) {
    if (this._loading.size < MAX_TILES) return;
    // One still on its way would only arrive again.
    for (const [key, loading] of this._loading) {
      if (!loading.done || wanted.has(key)) continue;
      this._loading.delete(key);
      this.buildings.drop(...key.split(",").map(Number));
      return;
    }
  }

  retry() {
    for (const [key, loading] of this._loading) if (loading.failed) this._loading.delete(key);
  }

  /** The tiles touching a box of units. */
  static covering([x0, y0], [x1, y1]) {
    const tiles = [];
    for (let y = Math.floor(y0 / T); y <= Math.floor(y1 / T); y += 1) {
      for (let x = Math.floor(x0 / T); x <= Math.floor(x1 / T); x += 1) tiles.push([x, y]);
    }
    return tiles;
  }

  /**
   * The house-sized building at a place, or with `reach` metres the nearest
   * that close; whole, with every tile it needs fetched first. Else null.
   */
  async pick(lat, lon, reach = 0) {
    const point = toUnits(lat, lon);
    const r = reach * unitsPerMetre(lat);
    this.retry();
    await this.need(BuildingTiles.covering([point[0] - r, point[1] - r], [point[0] + r, point[1] + r]));
    for (let tries = 0; tries < 8; tries += 1) {
      const found = this.buildings.at(point) ?? (reach ? this.buildings.near(point, r, isHouseSized) : null);
      if (!found) return null;
      if (!found.needs.length) return isHouseSized(found) ? found : null;
      await this.need(found.needs);
    }
    return null;
  }

  /** The building to highlight under the pointer: a whole one already here. */
  under(lat, lon) {
    const found = this.buildings.at(toUnits(lat, lon));
    return found && !found.needs.length && isHouseSized(found) ? found : null;
  }
}
