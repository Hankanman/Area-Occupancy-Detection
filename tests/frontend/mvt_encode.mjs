// Vector tiles written by hand for the tests (#948): no real tile is kept here.

const varint = (n) => {
  const out = [];
  do {
    out.push(n % 128 | (n >= 128 ? 128 : 0));
    n = Math.floor(n / 128);
  } while (n);
  return out;
};
export const number = (id, value) => [...varint(id * 8), ...varint(value)];
export const blob = (id, bytes) => [...varint(id * 8 + 2), ...varint(bytes.length), ...bytes];
const zig = (n) => (n < 0 ? -2 * n - 1 : 2 * n);

/** Geometry commands for rings, wound as given. */
export function commands(rings) {
  const out = [];
  let [x, y] = [0, 0];
  const to = ([u, v]) => {
    out.push(zig(u - x), zig(v - y));
    [x, y] = [u, v];
  };
  for (const [first, ...rest] of rings) {
    out.push(9);
    to(first);
    out.push(rest.length * 8 + 2);
    rest.forEach(to);
    out.push(15);
  }
  return out;
}

export const feature = (geometry, type = 3) => [...number(3, type), ...blob(4, geometry.flatMap(varint))];
export const layer = (name, features, extent) => [
  ...blob(1, [...new TextEncoder().encode(name)]),
  ...features.flatMap((f) => blob(2, f)),
  ...(extent === undefined ? [] : number(5, extent)),
];
export const tile = (...layers) => new Uint8Array(layers.flatMap((l) => blob(3, l)));
/** A tile whose buildings layer is one feature with these rings. */
export const buildings = (rings, extent = 4096) => tile(layer("buildings", [feature(commands(rings))], extent));

/** A rectangle wound as an outer ring is, or as a hole. */
export const rect = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
export const hole = (...at) => rect(...at).reverse();
