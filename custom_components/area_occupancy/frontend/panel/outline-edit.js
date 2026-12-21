// Editing a room's outline (#931): pure functions over corners in metres
// (x right, z down), each returning new corners and leaving its input alone.
// The server checks the result before keeping it (floor_plan/save_outline);
// these only keep the shape sensible while it's being drawn.

/** The grid corners snap to, and the finer one with the free modifier (metres). */
export const GRID = 0.05;
export const FINE = 0.01;
/** How close a wall comes to another room's wall line before it lines up with it. */
export const ALIGN = 0.1;

const EPS = 1e-6;

const mm = (v) => Math.round(v * 1000) / 1000 + 0;

/**
 * A coordinate snapped: to the nearest of `lines` (other rooms' wall lines)
 * within ALIGN, else to the grid.
 */
export function snapTo(value, lines = [], grid = GRID) {
  let best = null;
  for (const line of lines) {
    const gap = Math.abs(line - value);
    if (gap <= ALIGN + EPS && (best === null || gap < Math.abs(best - value))) best = line;
  }
  return mm(best ?? Math.round(value / grid) * grid);
}

/** Every x and every z the other rooms' corners sit on, to line walls up with. */
export function wallLines(rooms) {
  const xs = new Set();
  const zs = new Set();
  for (const points of rooms) {
    for (const [x, z] of points) {
      xs.add(x);
      zs.add(z);
    }
  }
  return { xs: [...xs], zs: [...zs] };
}

const at = (points, i) => points[((i % points.length) + points.length) % points.length];
const index = (points, i) => ((i % points.length) + points.length) % points.length;
const same = (a, b) => Math.abs(a - b) < EPS;

/** Each wall's length, wall i running from corner i to the next. */
export function wallLengths(points) {
  return points.map((p, i) => Math.hypot(at(points, i + 1)[0] - p[0], at(points, i + 1)[1] - p[1]));
}

/**
 * Corner `i` moved to `to`. Unless `free`, a wall to it that was square to
 * the plan stays square: the corner at the wall's other end moves with it
 * (dragging a rectangle's corner resizes the rectangle). A corner partway
 * along a straight wall moves on its own.
 */
export function moveCorner(points, i, to, free = false) {
  const out = points.map((p) => [...p]);
  const [ox, oz] = points[i];
  out[i] = [mm(to[0]), mm(to[1])];
  if (free) return out;
  const prev = at(points, i - 1);
  const next = at(points, i + 1);
  // Partway along a straight wall: nothing square to keep.
  const straight = (same(prev[0], ox) && same(next[0], ox)) || (same(prev[1], oz) && same(next[1], oz));
  if (straight) return out;
  // Each way round: the wall to the next corner, and on along it while it
  // runs straight (corners added partway along), all move with the corner.
  for (const step of [-1, 1]) {
    const [nx, nz] = at(points, i + step);
    const axis = same(nx, ox) ? 0 : same(nz, oz) ? 1 : null;
    if (axis === null) continue;
    const value = points[i][axis];
    for (let k = 1; k < points.length; k += 1) {
      const j = index(points, i + step * k);
      if (j === i || !same(points[j][axis], value)) break;
      out[j][axis] = out[i][axis];
    }
  }
  return out;
}

/**
 * Wall `i` (corner i to i + 1) moved straight out by `by` metres along
 * its normal (positive: towards +x for an upright wall, +z for a level
 * one; any wall moves by its own normal). Where a neighbouring wall ran
 * straight on, a corner is added so the step comes out square.
 * Returns the new corners and the moved wall's new index.
 */
export function moveOutlineWall(points, i, by) {
  const n = points.length;
  const a = points[i];
  const b = at(points, i + 1);
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (!len || !by) return { points: points.map((p) => [...p]), wall: i };
  // A level wall moves in z, an upright one in x, any other along its normal.
  const ux = (b[0] - a[0]) / len;
  const uz = (b[1] - a[1]) / len;
  const [dx, dz] = same(uz, 0) ? [0, by] : same(ux, 0) ? [by, 0] : [-uz * by, ux * by];
  // Whether the wall beyond corner `p` (towards `other`) runs straight on.
  const inLine = (p, other) => {
    const run = Math.hypot(other[0] - p[0], other[1] - p[1]);
    const along = (other[0] - p[0]) * ux + (other[1] - p[1]) * uz;
    return run > EPS && Math.abs(Math.abs(along) - run) < EPS;
  };
  const out = [];
  let wall = i;
  for (let j = 0; j < n; j += 1) {
    const p = points[j];
    const moved = [mm(p[0] + dx), mm(p[1] + dz)];
    if (j === i) {
      // Keep the old corner on a straight-on wall, and step out from it.
      if (inLine(p, at(points, i - 1))) out.push([...p]);
      wall = out.length;
      out.push(moved);
    } else if (j === index(points, i + 1)) {
      out.push(moved);
      if (inLine(p, at(points, i + 2))) out.push([...p]);
    } else {
      out.push([...p]);
    }
  }
  return { points: out, wall };
}

/** A corner added on wall `i` at the point on it nearest `near`. */
export function insertCorner(points, i, near, grid = GRID) {
  const a = points[i];
  const b = at(points, i + 1);
  const dx = b[0] - a[0];
  const dz = b[1] - a[1];
  const len2 = dx * dx + dz * dz;
  if (!len2) return points.map((p) => [...p]);
  const t = Math.max(0, Math.min(1, ((near[0] - a[0]) * dx + (near[1] - a[1]) * dz) / len2));
  let p = [a[0] + t * dx, a[1] + t * dz];
  // On a level or upright wall, snap along it, kept within it.
  const within = (v, lo, hi) => mm(Math.min(Math.max(lo, hi), Math.max(Math.min(lo, hi), v)));
  if (same(dz, 0)) p = [within(snapTo(p[0], [], grid), a[0], b[0]), a[1]];
  else if (same(dx, 0)) p = [a[0], within(snapTo(p[1], [], grid), a[1], b[1])];
  else p = [mm(p[0]), mm(p[1])];
  const out = points.map((q) => [...q]);
  // On a corner already there: nothing to add.
  if ((same(p[0], a[0]) && same(p[1], a[1])) || (same(p[0], b[0]) && same(p[1], b[1]))) return out;
  out.splice(i + 1, 0, p);
  return out;
}

/** Corner `i` removed (a room keeps at least three). */
export function deleteCorner(points, i) {
  if (points.length <= 3) return points.map((p) => [...p]);
  return points.filter((_, j) => j !== i).map((p) => [...p]);
}

/** Whether the outline is a rectangle square to the plan. */
export function isRectangle(points) {
  if (points.length !== 4) return false;
  const xs = new Set(points.map((p) => mm(p[0])));
  const zs = new Set(points.map((p) => mm(p[1])));
  return xs.size === 2 && zs.size === 2 && points.every((p, i) => same(p[0], at(points, i + 1)[0]) || same(p[1], at(points, i + 1)[1]));
}

/**
 * A rectangle as an L: its lower right corner cut out, `share` of its
 * width and depth (on the grid). The commonest room that isn't a rectangle.
 */
export function lShape(points, share = 0.4) {
  const xs = points.map((p) => p[0]);
  const zs = points.map((p) => p[1]);
  const [x0, x1, z0, z1] = [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)];
  const xm = snapTo(x1 - (x1 - x0) * share);
  const zm = snapTo(z1 - (z1 - z0) * share);
  return [
    [x0, z0],
    [x1, z0],
    [x1, zm],
    [xm, zm],
    [xm, z1],
    [x0, z1],
  ].map(([x, z]) => [mm(x), mm(z)]);
}

/**
 * Wall `i` made `length` metres long: its far corner moves along it, and
 * a next wall that was square to it moves too, so it stays square.
 */
export function setWallLength(points, i, length) {
  const a = points[i];
  const b = at(points, i + 1);
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (!len || !(length > 0)) return points.map((p) => [...p]);
  const ux = (b[0] - a[0]) / len;
  const uz = (b[1] - a[1]) / len;
  const dx = ux * (length - len);
  const dz = uz * (length - len);
  const out = points.map((p) => [...p]);
  const j = index(points, i + 1);
  out[j] = [mm(b[0] + dx), mm(b[1] + dz)];
  const k = index(points, i + 2);
  const c = points[k];
  const square = Math.abs((c[0] - b[0]) * ux + (c[1] - b[1]) * uz) < EPS;
  if (square && k !== i) out[k] = [mm(c[0] + dx), mm(c[1] + dz)];
  return out;
}

/** A new room's outline: a square of `size` metres just right of `rooms` (or at the origin). */
export function newRoom(rooms, size = 3) {
  const xs = rooms.flatMap((points) => points.map((p) => p[0]));
  const zs = rooms.flatMap((points) => points.map((p) => p[1]));
  const x = xs.length ? snapTo(Math.max(...xs) + 0.5) : 0;
  const z = zs.length ? snapTo(Math.min(...zs)) : 0;
  return [
    [x, z],
    [x + size, z],
    [x + size, z + size],
    [x, z + size],
  ].map(([px, pz]) => [mm(px), mm(pz)]);
}
