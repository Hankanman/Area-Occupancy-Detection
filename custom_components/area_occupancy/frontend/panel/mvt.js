// Just enough of the Mapbox Vector Tile format to read one layer's polygons
// (#948): protobuf fields, the geometry commands, and rings told apart by their
// winding. The bytes come from outside, so every read is bounded, and anything
// that doesn't add up makes the whole tile unreadable.

export const LIMITS = { bytes: 4 * 1024 * 1024, rings: 40_000, points: 400_000 };
/** No coordinate is further out than this, many extents beyond any buffer. */
const MAX_COORDINATE = 1 << 20;
const POLYGON = 3;
const BAD = new Error("unreadable tile");

/** A varint below 2^53, or the tile is refused. */
function varint(reader) {
  let value = 0;
  for (let scale = 1; scale <= 2 ** 49; scale *= 128) {
    if (reader.at >= reader.end) throw BAD;
    const byte = reader.bytes[reader.at++];
    value += (byte & 127) * scale;
    if (byte < 128) {
      if (value > Number.MAX_SAFE_INTEGER) throw BAD;
      return value;
    }
  }
  throw BAD;
}

/** Each field of a message as [number, wire type, value or sub-reader]. */
function* fields(reader) {
  const skip = (length) => {
    if (length > reader.end - reader.at) throw BAD;
    const start = reader.at;
    reader.at += length;
    return { bytes: reader.bytes, at: start, end: reader.at };
  };
  while (reader.at < reader.end) {
    const key = varint(reader);
    const [number, wire] = [Math.floor(key / 8), key % 8];
    if (wire === 0) yield [number, wire, varint(reader)];
    else if (wire === 2) yield [number, wire, skip(varint(reader))];
    else if (wire === 1) yield [number, wire, skip(8)];
    else if (wire === 5) yield [number, wire, skip(4)];
    else throw BAD;
  }
}

const zigzag = (n) => (n % 2 ? -(n + 1) / 2 : n / 2);

/** Twice the area: positive for an outer ring, in the tile's y-down frame. */
export function signedArea(ring) {
  let sum = 0;
  for (let i = 0; i < ring.length; i += 1) {
    const [a, b] = [ring[i], ring[(i + 1) % ring.length]];
    sum += a[0] * b[1] - b[0] * a[1];
  }
  return sum;
}

/** One feature's geometry as polygons of [outer, ...holes]. */
function polygons(reader, budget) {
  const found = [];
  let ring = null;
  let [x, y] = [0, 0];
  while (reader.at < reader.end) {
    const command = varint(reader);
    const [id, count] = [command % 8, Math.floor(command / 8)];
    if (id === 7) {
      if (!ring || count !== 1) throw BAD;
      if (--budget.rings < 0) throw BAD;
      const area = signedArea(ring);
      if (area > 0) found.push([ring]);
      // A hole belongs to the outer ring before it; a flat ring is nothing.
      else if (area < 0 && found.length) found.at(-1).push(ring);
      ring = null;
      continue;
    }
    if ((id !== 1 && id !== 2) || count < 1 || (id === 1 && count !== 1) || (id === 2 && !ring)) throw BAD;
    // Each point takes bytes, so a huge count runs out of them quickly.
    for (let i = 0; i < count; i += 1) {
      if (--budget.points < 0) throw BAD;
      x += zigzag(varint(reader));
      y += zigzag(varint(reader));
      if (Math.abs(x) > MAX_COORDINATE || Math.abs(y) > MAX_COORDINATE) throw BAD;
      if (id === 1) ring = [[x, y]];
      else ring.push([x, y]);
    }
  }
  return found;
}

const text = (reader) => new TextDecoder().decode(reader.bytes.subarray(reader.at, reader.end));

/**
 * The polygons of the layer called `name`, with the layer's extent. A tile
 * without it has none; a tile that can't be read gives null.
 */
export function decodeLayer(bytes, name) {
  if (bytes.length > LIMITS.bytes) return null;
  const budget = { rings: LIMITS.rings, points: LIMITS.points };
  const found = { extent: 4096, polygons: [] };
  try {
    for (const [number, wire, layer] of fields({ bytes, at: 0, end: bytes.length })) {
      if (number !== 3 || wire !== 2) continue;
      let title = "";
      let extent = 4096;
      const features = [];
      for (const [field, type, value] of fields(layer)) {
        if (field === 1 && type === 2) title = text(value);
        else if (field === 2 && type === 2) features.push(value);
        else if (field === 5 && type === 0) extent = value;
      }
      if (title !== name) continue;
      if (extent < 256 || extent > 65536) return null;
      found.extent = extent;
      for (const feature of features) {
        let kind = 0;
        let geometry = null;
        for (const [field, type, value] of fields(feature)) {
          if (field === 3 && type === 0) kind = value;
          else if (field === 4 && type === 2) geometry = value;
        }
        if (kind === POLYGON && geometry) for (const each of polygons(geometry, budget)) found.polygons.push(each);
      }
    }
  } catch (err) {
    if (err !== BAD) throw err;
    return null;
  }
  return found;
}
