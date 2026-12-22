// How a floor's picture lies on the plan (#941), and the sums that move it.
// No DOM, so it is tested under node.
//
// A picture is {x, z, scale, rotation}: its top-left corner in the plan's
// metres, metres to one of its pixels, and degrees clockwise about that
// corner. `[u, v]` is a place on the picture in its own pixels.

const turn = (degrees, x, z) => {
  const a = (degrees * Math.PI) / 180;
  return [x * Math.cos(a) - z * Math.sin(a), x * Math.sin(a) + z * Math.cos(a)];
};

/** Where a place on the picture is on the plan. */
export function toPlan(picture, [u, v]) {
  const [x, z] = turn(picture.rotation || 0, u * picture.scale, v * picture.scale);
  return [picture.x + x, picture.z + z];
}

/** The place on the picture that lies at a point of the plan. */
export function toPicture(picture, [x, z]) {
  const [u, v] = turn(-(picture.rotation || 0), x - picture.x, z - picture.z);
  return [u / picture.scale, v / picture.scale];
}

/** The picture's four corners on the plan. */
export function corners(picture, width, height) {
  return [[0, 0], [width, 0], [width, height], [0, height]].map((p) => toPlan(picture, p));
}

/** The picture moved so that its place `at` lies at `point` on the plan. */
function pinned(picture, at, point) {
  const [x, z] = toPlan({ ...picture, x: 0, z: 0 }, at);
  return { ...picture, x: point[0] - x, z: point[1] - z };
}

/**
 * Scaled so that `a` to `b` on the picture is `metres` long, with `a` staying
 * where it is. Null when the two are one place or the length isn't one.
 */
export function scaledTo(picture, a, b, metres) {
  const across = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (!(across > 0) || !(metres > 0)) return null;
  return pinned({ ...picture, scale: metres / across }, a, toPlan(picture, a));
}

/** Turned to `rotation` degrees, with the place `about` staying where it is. */
export function rotatedTo(picture, rotation, about) {
  const turned = { ...picture, rotation: ((rotation % 360) + 360) % 360 };
  return pinned(turned, about, toPlan(picture, about));
}

/** Turned the least that makes the line from `a` to `b` level, or upright. */
export function straightened(picture, a, b, upright = false) {
  const now = (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI + (picture.rotation || 0);
  const off = upright ? 90 : 0;
  const wanted = Math.round((now - off) / 180) * 180 + off;
  const middle = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  return rotatedTo(picture, (picture.rotation || 0) + wanted - now, middle);
}

/**
 * Where a new picture starts: over the floor's rooms, its longer side
 * (`long`, in pixels) as long as they are wide, or 10 m with none to go by.
 * Its real size is set from a measured wall.
 */
export function startingPlace(points, long) {
  const xs = points.map((p) => p[0]);
  const zs = points.map((p) => p[1]);
  const wide = points.length ? Math.max(...xs) - Math.min(...xs) : 10;
  return {
    x: points.length ? Math.min(...xs) : 0,
    z: points.length ? Math.min(...zs) : 0,
    scale: Math.min(1, Math.max(1e-5, wide / long)),
  };
}
