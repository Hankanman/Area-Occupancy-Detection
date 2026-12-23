// Reading buildings out of vector tiles (#948): the decoder, joining what a
// tile's edge cuts, and which building is picked. Every tile is made up here.
import assert from "node:assert/strict";
import test from "node:test";
import { blob, buildings, commands, feature, hole, layer, number, rect, tile } from "./mvt_encode.mjs";

const panel = "../../custom_components/area_occupancy/frontend/panel";
const { LIMITS, decodeLayer, signedArea } = await import(`${panel}/mvt.js`);
const { Buildings, BuildingTiles, ZOOM, contains, measure, toDegrees, toSend, toUnits } = await import(`${panel}/tile-buildings.js`);

const decode = (bytes) => decodeLayer(bytes, "buildings");

test("rings are told apart by their winding, and only the named layer is read", () => {
  const rings = [rect(10, 10, 50, 40), hole(20, 20, 30, 30), rect(100, 100, 120, 130)];
  const road = layer("streets", [feature(commands([rect(0, 0, 9, 9)]))], 512);
  const bytes = tile(road, layer("buildings", [feature(commands(rings)), feature([9, 2, 2], 1)], 8192));
  assert.deepEqual(decode(bytes), { extent: 8192, polygons: [[rings[0], rings[1]], [rings[2]]] });
  assert.ok(signedArea(rings[0]) > 0 && signedArea(rings[1]) < 0);
  assert.deepEqual(decode(tile(road)), { extent: 4096, polygons: [] });
  assert.deepEqual(decode(tile(layer("buildings", [feature(commands([rings[0]]), 2)]))).polygons, [], "a line is no building");
  assert.deepEqual(decode(new Uint8Array()), { extent: 4096, polygons: [] });
  // Coordinates run negative in the buffer.
  assert.deepEqual(decode(buildings([rect(-80, -80, 16, 16)])).polygons, [[rect(-80, -80, 16, 16)]]);
});

test("bytes that don't add up are refused, quietly and promptly", () => {
  const good = buildings([rect(10, 10, 50, 40)]);
  const wrap = (geometry, extent) => tile(layer("buildings", [feature(geometry)], extent));
  const bad = {
    "a varint with no end": new Uint8Array(5).fill(255),
    "an endless varint": new Uint8Array(1000).fill(255),
    "a varint past what a number holds": new Uint8Array([...number(1, 1).slice(0, 1), 255, 255, 255, 255, 255, 255, 255, 127]),
    "a length past the end": new Uint8Array([26, 200, 1]),
    "an unknown wire type": new Uint8Array([3]),
    "a short fixed field": new Uint8Array([9, 0]),
    "a huge point count": wrap([9, 2, 2, 8 * 2 ** 30 + 2, 2, 2]),
    "a line with no start": wrap([10, 2, 2]),
    "a close with no ring": wrap([15]),
    "an unknown command": wrap([9, 2, 2, 11]),
    "a move of many": wrap([17, 2, 2, 2, 2]),
    "a far coordinate": wrap(commands([rect(0, 0, 2 ** 21, 4)])),
    "a tiny extent": wrap(commands([rect(0, 0, 9, 9)]), 1),
    // A good tile, padded past the limit.
    "too large": new Uint8Array([...good, ...blob(9, new Array(LIMITS.bytes).fill(0))]),
    // Its last number runs on into the next feature's bytes.
    "a number past its field": tile(layer("buildings", [[...number(3, 3), ...blob(4, [9, 2, 2, 26, 2, 0, 0, 0, 15, 130])], feature([])])),
  };
  for (const [name, bytes] of Object.entries(bad)) assert.equal(decode(bytes), null, name);
  // Cut anywhere, it is refused or read, never thrown.
  for (let n = 0; n < good.length; n += 1) decode(good.subarray(0, n));
  let seed = 1;
  for (let i = 0; i < 3000; i += 1) {
    const junk = Uint8Array.from(good, (b) => ((seed = (seed * 48271) % 2147483647) % 7 ? b : seed % 256));
    decode(junk);
  }
});

test("the number of rings and of points is bounded", () => {
  const many = (rings, corners) => {
    const ring = Array.from({ length: corners }, (_, i) => (i < corners - 1 ? [i, 0] : [0, 5]));
    return buildings(Array.from({ length: rings }, () => ring));
  };
  assert.ok(decode(many(10, 100)));
  const { rings, points } = LIMITS;
  Object.assign(LIMITS, { rings: 9 });
  assert.equal(decode(many(10, 4)), null);
  Object.assign(LIMITS, { rings, points: 999 });
  assert.equal(decode(many(10, 100)), null);
  Object.assign(LIMITS, { points });
});

// A tile somewhere in open sea, and a place in units of the whole world.
const HOME = [-42.123456, -123.654321];
const [TX, TY] = toUnits(...HOME).map((v) => Math.floor(v / 4096));
const world = (x, y) => [TX * 4096 + x, TY * 4096 + y];
const place = (x, y) => toDegrees(world(x, y));
/** Each made tile holds its own copy, buffered by 64, of what is in the world. */
function add(store, dx, rings, buffer = 64) {
  const local = rings.map((ring) =>
    ring.map(([x, y]) => [Math.max(-buffer, Math.min(4096 + buffer, x - dx * 4096)), y])
  );
  store.add(TX + dx, TY, decode(buildings(local)).polygons, 4096);
}
const offset = (ring) => ring.map(([x, y]) => [x - TX * 4096, y - TY * 4096]);
const sorted = (ring) => offset(ring).map(String).sort();

test("a building cut by a tile's edge is joined, whatever the buffer, and waits till then", () => {
  // Across the edge between the two tiles, and reaching well past the buffer.
  const house = rect(3900, 100, 4300, 300);
  for (const buffer of [0, 64, 512]) {
    const store = new Buildings();
    add(store, 0, [house], buffer);
    const [half] = store.all();
    assert.deepEqual(half.needs, [[TX + 1, TY]], `buffer ${buffer}`);
    add(store, 1, [house], buffer);
    assert.equal(store.all().length, 1);
    const [whole] = store.all();
    assert.deepEqual(whole.needs, []);
    assert.deepEqual(sorted(whole.rings[0]), house.map(String).sort());
    assert.ok(signedArea(whole.rings[0]) > 0);
  }
});

test("a U cut twice, and a courtyard cut in two, come out right", () => {
  // Both arms cross into the next tile.
  const u = [[4200, 100], [4200, 160], [4000, 160], [4000, 240], [4200, 240], [4200, 300], [3900, 300], [3900, 100]];
  const store = new Buildings();
  add(store, 0, [u]);
  add(store, 1, [u]);
  assert.equal(store.all().length, 1);
  assert.deepEqual(sorted(store.all()[0].rings[0]), u.map(String).sort());
  const yard = [rect(3900, 500, 4300, 900), hole(4000, 600, 4200, 800)];
  const other = new Buildings();
  add(other, 0, yard);
  add(other, 1, yard);
  const [found, ...rest] = other.all();
  assert.equal(rest.length, 0);
  assert.equal(found.rings.length, 2);
  assert.deepEqual(sorted(found.rings[0]), yard[0].map(String).sort());
  assert.deepEqual(sorted(found.rings[1]), yard[1].map(String).sort());
  assert.equal(other.at(world(4100, 700)), null);
  assert.ok(other.at(world(3950, 700)));
});

test("neighbours stay apart, at a shared wall and at a tile's edge", () => {
  // Two semis sharing a wall, both cut, and one only in the buffer.
  const semis = [rect(3900, 100, 4200, 200), rect(3900, 200, 4200, 300), rect(4100, 600, 4150, 650)];
  const store = new Buildings();
  add(store, 0, semis);
  add(store, 1, semis);
  assert.equal(store.all().length, 3);
  assert.ok(store.all().every((b) => b.needs.length === 0));
  // A wall that lies on the edge itself: whole once the far side is known.
  const flush = rect(3900, 100, 4096, 200);
  const other = new Buildings();
  add(other, 0, [flush]);
  assert.equal(other.all()[0].needs.length, 1);
  add(other, 1, []);
  assert.deepEqual([other.all().length, other.all()[0].needs], [1, []]);
});

test("pieces a unit or two apart at the edge still meet", () => {
  const store = new Buildings();
  store.add(TX, TY, [[rect(3900, 100, 4096, 300)]], 4096);
  store.add(TX + 1, TY, [[rect(0, 101, 200, 299)]], 4096);
  assert.equal(store.all().length, 1);
  // With no sliver of a step left in either wall.
  const [ring] = store.all()[0].rings;
  assert.equal(ring.length, 4, `${offset(ring)}`);
});

/** Tiles served from a made-up world, counting what was asked for. */
function served(rings, { statuses = [] } = {}) {
  const asked = [];
  let tokens = 0;
  const tiles = new BuildingTiles({
    token: async () => ({ token: `t${++tokens}` }),
    fetch: async (url) => {
      asked.push(url);
      const [, x, y] = url.match(/vector\/14\/(\d+)\/(\d+)\.mvt\?token=/).map(Number);
      const status = statuses.shift() ?? 200;
      const local = rings.map((r) => r.map(([u, v]) => [Math.max(-64, Math.min(4160, u - (x - TX) * 4096)), Math.max(-64, Math.min(4160, v - (y - TY) * 4096))]));
      return { status, ok: status === 200, arrayBuffer: async () => buildings(local).buffer };
    },
  });
  return { tiles, asked, tokens: () => tokens };
}
// Units are about 0.44 m here.
const house = rect(2000, 2000, 2030, 2020);

test("the building at a place is picked, else with a reach the nearest within it", async () => {
  const shed = rect(2050, 2000, 2055, 2005);
  const { tiles, asked } = served([house, shed]);
  const found = await tiles.pick(...place(2010, 2010));
  assert.deepEqual(sorted(found.rings[0]), house.map(String).sort());
  assert.equal(asked.length, 1);
  assert.equal(await tiles.pick(...place(2040, 2010)), null, "a click beside it picks nothing");
  assert.ok(await tiles.pick(...place(2040, 2010), 15), "10 units is under 5 m");
  assert.equal(await tiles.pick(...place(2070, 2010), 15), null, "40 units is over 15 m");
  assert.equal(await tiles.pick(...place(2052, 2002)), null, "a shed is no house");
  assert.ok(tiles.under(...place(2010, 2010)));
  assert.equal(tiles.under(...place(2040, 2010)), null);
  assert.equal(asked.length, 1, "nothing more asked for a tile already here");
});

test("a cut building fetches the tile it runs into before it is offered", async () => {
  const long = rect(4000, 2000, 4200, 2040);
  const { tiles, asked } = served([long]);
  await tiles.need([[TX, TY]]);
  assert.equal(tiles.under(...place(4050, 2020)), null, "half is never shown");
  const found = await tiles.pick(...place(4050, 2020));
  assert.deepEqual(sorted(found.rings[0]), long.map(String).sort());
  assert.deepEqual(asked.map((u) => Number(u.match(/14\/(\d+)/)[1]) - TX), [0, 1]);
  assert.ok(tiles.under(...place(4050, 2020)));
});

test("a reach over a tile's edge loads both sides", async () => {
  const { tiles, asked } = served([rect(4110, 2000, 4150, 2030)]);
  assert.ok(await tiles.pick(...place(4090, 2010), 15));
  assert.equal(asked.length, 2);
});

test("an expired token is fetched again once, and a failed tile is asked for again only on a pick", async () => {
  const expired = served([house], { statuses: [403] });
  assert.ok(await expired.tiles.pick(...place(2010, 2010)));
  assert.equal(expired.tokens(), 2);
  assert.match(expired.asked[1], /token=t2$/);
  const refused = served([house], { statuses: [403, 403] });
  await assert.rejects(refused.tiles.pick(...place(2010, 2010)), /HTTP 403/);
  assert.equal(refused.asked.length, 2);
  await assert.rejects(refused.tiles.need([[TX, TY]]));
  assert.equal(refused.asked.length, 2, "a moving view doesn't hammer a failing tile");
  assert.ok(await refused.tiles.pick(...place(2010, 2010)));
});

test("beyond forty tiles the one longest unwanted goes, and picking goes on", async () => {
  const { tiles, asked } = served([house]);
  for (let i = 0; i < 40; i += 1) await tiles.need([[TX + i, TY]]);
  // Wanted again, so not the oldest any more.
  await tiles.need([[TX, TY]]);
  assert.equal(asked.length, 40);
  await tiles.need([[TX + 40, TY]]);
  assert.ok(tiles.buildings.has(TX, TY) && !tiles.buildings.has(TX + 1, TY));
  await tiles.need([[TX + 1, TY]]);
  assert.equal(asked.length, 42, "a dropped tile is asked for again");
  assert.ok(await tiles.pick(...place(2010, 2010)));
  for (let i = 100; i < 140; i += 1) await tiles.need([[TX + i, TY]]);
  assert.equal(tiles.buildings.all().length, 0, "dropped with its buildings");
  assert.ok(await tiles.pick(...place(2010, 2010)));
});

test("a slanted wall cut by a tile's edge gains no corner, and a real one on it stays", () => {
  // Quads whose walls cross the edge at places between grid points.
  for (let lean = 1; lean < 60; lean += 7) {
    const quad = [[4000, 100 + lean], [4200, 137], [4200 - lean, 250], [3990, 205 + lean]];
    const store = new Buildings();
    for (const dx of [0, 1]) store.add(TX + dx, TY, [[quad.map(([x, y]) => [x - dx * 4096, y])]], 4096);
    assert.equal(store.all().length, 1, `${lean}`);
    assert.deepEqual(sorted(store.all()[0].rings[0]), quad.map(String).sort(), `${lean}`);
  }
  // A slight bend that stands on the edge, one wall running along it: a corner.
  const bent = [[3900, 100], [4096, 100], [4096, 200], [4100, 600], [3900, 600]];
  const store = new Buildings();
  add(store, 0, [bent]);
  add(store, 1, [bent]);
  assert.deepEqual(sorted(store.all()[0].rings[0]), bent.map(String).sort());
});

test("nothing is asked for once destroyed, the retry included", async () => {
  let answer;
  const asked = [];
  const slow = new BuildingTiles({ token: () => new Promise((resolve) => (answer = resolve)), fetch: async (u) => asked.push(u) });
  const waiting = slow.need([[TX, TY]]);
  slow.destroy();
  answer({ token: "t" });
  await assert.rejects(waiting, /closed/);
  let tokens = 0;
  slow._getToken = async () => ((tokens += 1), { token: "t" });
  slow._token = null;
  await assert.rejects(slow.need([[TX + 1, TY]]), /closed/);
  assert.equal(tokens, 0, "not even a token");
  // Destroyed while the first reply was coming: no second try.
  const tiles = new BuildingTiles({
    token: async () => ({ token: "t" }),
    fetch: async (u) => {
      asked.push(u);
      tiles.destroy();
      return { status: 403 };
    },
  });
  await assert.rejects(tiles.need([[TX, TY]]), /closed/);
  assert.equal(asked.length, 1);
});

test("sizes and what is sent are in metres from the first corner", () => {
  const building = { rings: [house.map(([x, y]) => world(x, y))] };
  const { area, width, depth } = measure(building);
  // 30 by 20 units of 40075016.686 · cos φ / 2^26 metres.
  const unit = (40_075_016.686 * Math.cos((HOME[0] * Math.PI) / 180)) / 2 ** (ZOOM + 12);
  assert.ok(Math.abs(Math.max(width, depth) - 30 * unit) < 0.05, `${width}`);
  assert.ok(Math.abs(area - 600 * unit * unit) < 1);
  const sent = toSend(building);
  assert.deepEqual(sent.corners[0], [0, 0]);
  assert.ok(Math.abs(sent.corners[1][0] - 30 * unit) < 0.05 && Math.abs(sent.corners[1][1]) < 0.001);
  // South of the first corner is down the page.
  assert.ok(Math.abs(sent.corners[2][1] - 20 * unit) < 0.05, `${sent.corners[2]}`);
  assert.deepEqual([sent.latitude, sent.longitude], toDegrees(building.rings[0][0]));
  assert.equal(sent.holes_dropped, false);
  assert.equal(toSend({ rings: [building.rings[0], building.rings[0]] }).holes_dropped, true);
  assert.ok(contains(building.rings[0], world(2010, 2010)));
});
