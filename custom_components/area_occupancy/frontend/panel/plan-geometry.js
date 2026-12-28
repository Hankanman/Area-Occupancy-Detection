// The plan as stored, ready to draw (#970): floors of room outlines in
// NeonPlan 3D's building format (#929), from NeonPlan itself (#965) or from
// AOD's own Store. Pure: no DOM, so it is tested under node.
//
// Coordinates are metres, x to the right and z down the plan, as stored;
// drawing maps them straight to the screen's x and y.

/** The smallest box round a set of points: {minX, minZ, maxX, maxZ}. */
export function bounds(points) {
  let minX = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxZ = -Infinity;
  for (const [x, z] of points) {
    if (x < minX) minX = x;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (z > maxZ) maxZ = z;
  }
  return { minX, minZ, maxX, maxZ };
}

/** A length or place in metres, to the millimetre: the plan's one rounding. */
export const mm = (v) => Math.round(v * 1000) / 1000 + 0;

/** Which way each arrow key goes, as [x, z] down the plan. */
export const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

/** Whether the wall from `a` to `b` runs along the plan's x, or down it. */
export const isLevel = (a, b) => Math.abs(a[1] - b[1]) < 1e-6;
export const isUpright = (a, b) => Math.abs(a[0] - b[0]) < 1e-6;

/** The area enclosed (m²), whichever way round the corners run. */
export const polygonArea = (points) => Math.abs(signedArea(points));

/** The outline's signed area: positive when it runs clockwise on screen (z down). */
export function signedArea(points) {
  let twice = 0;
  for (let i = 0; i < points.length; i += 1) {
    const [x1, z1] = points[i];
    const [x2, z2] = points[(i + 1) % points.length];
    twice += x1 * z2 - x2 * z1;
  }
  return twice / 2;
}

/** Whether a point lies inside the outline (even-odd rule). */
export function contains(points, x, z) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i, i += 1) {
    const [xi, zi] = points[i];
    const [xj, zj] = points[j];
    if (zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) inside = !inside;
  }
  return inside;
}

/** The distance from a point to the nearest edge of the outline. */
export function edgeDistance(points, x, z) {
  let best = Infinity;
  for (let i = 0; i < points.length; i += 1) {
    const [ax, az] = points[i];
    const [bx, bz] = points[(i + 1) % points.length];
    const dx = bx - ax;
    const dz = bz - az;
    const length2 = dx * dx + dz * dz;
    const t = length2 ? Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / length2)) : 0;
    best = Math.min(best, Math.hypot(x - (ax + t * dx), z - (az + t * dz)));
  }
  return best;
}

/**
 * Where a room's name goes: the point deepest inside its outline, so an
 * L-shaped room's label sits in one of its arms, never in the corner it
 * doesn't have. A grid search, refined round the best point found. It keeps
 * out of the `avoid` outlines (the house, over a garden that surrounds it).
 */
export function labelPoint(points, avoid = []) {
  const box = bounds(points);
  const inside = (x, z) => contains(points, x, z) && !avoid.some((other) => contains(other, x, z));
  const depthAt = (x, z) => Math.min(edgeDistance(points, x, z), ...avoid.map((other) => edgeDistance(other, x, z)));
  let best = [(box.minX + box.maxX) / 2, (box.minZ + box.maxZ) / 2];
  let bestDepth = inside(...best) ? depthAt(...best) : -1;
  // A seed inside the outline, for arms too thin for the first grid: just
  // inside each wall's middle, on whichever side is the room.
  for (let i = 0; i < points.length && bestDepth < 0; i += 1) {
    const [ax, az] = points[i];
    const [bx, bz] = points[(i + 1) % points.length];
    const len = Math.hypot(bx - ax, bz - az);
    if (!len) continue;
    const step = Math.min(0.05, len / 4);
    for (const side of [1, -1]) {
      const p = [(ax + bx) / 2 - (side * (bz - az) * step) / len, (az + bz) / 2 + (side * (bx - ax) * step) / len];
      if (inside(...p)) {
        best = p;
        bestDepth = depthAt(...p);
        break;
      }
    }
  }
  let cellX = (box.maxX - box.minX) / 16;
  let cellZ = (box.maxZ - box.minZ) / 16;
  let centre = best;
  for (let round = 0; round < 4 && cellX > 0 && cellZ > 0; round += 1) {
    const [cx, cz] = round === 0 ? [box.minX + cellX / 2, box.minZ + cellZ / 2] : [centre[0] - 8 * cellX, centre[1] - 8 * cellZ];
    for (let i = 0; i <= 16; i += 1) {
      for (let j = 0; j <= 16; j += 1) {
        const x = cx + i * cellX;
        const z = cz + j * cellZ;
        if (!inside(x, z)) continue;
        const depth = depthAt(x, z);
        if (depth > bestDepth) {
          bestDepth = depth;
          best = [x, z];
        }
      }
    }
    centre = best;
    cellX /= 8;
    cellZ /= 8;
  }
  // Nothing of it shows: label it as if it lay on its own.
  return bestDepth < 0 && avoid.length ? labelPoint(points) : best;
}

const DRAWN_BY = { neonplan: "NeonPlan 3D", nextfloor: "NextFloor" };

/**
 * The name of the other tool whose plan this is, read live and never edited
 * here; null for AOD's own.
 */
export const drawnBy = (plan) => DRAWN_BY[plan?.source] ?? null;

/**
 * Whether the page draws the stored plan as it is, rather than its own
 * sketch: when another tool draws it, when an AOD area has been taken off
 * the plan (`areas_removed`: the sketch shows every area, and would put it
 * back), or when AOD's plan has a room its
 * rectangle editor doesn't hold. That is a room on no area or on one AOD
 * doesn't track (a cupboard, a hallway), or one of AOD's areas whose room
 * is outdoors or not a rectangle.
 *
 * Decided once per fetch (the panel keeps it as `drawn`): a save changes
 * the rectangles before the plan is fetched again.
 */
export function isDrawn(plan) {
  if (!plan?.building) return false;
  if (drawnBy(plan) || plan.areas_removed) return true;
  // A floor's picture (#941), sent to admins only, lies under the drawn plan.
  if ((plan.building.floors || []).some((f) => f.plan_image && !f.plan_image.hidden)) return true;
  // The sketch draws no devices: one placed needs the drawn view (#936).
  if (plan.placements?.length) return true;
  // The house's outline (#948): the sketch has nowhere to show it.
  if (plan.building.osm_outline) return true;
  const held = plan.rooms || {};
  const aod = new Set((plan.areas || []).map((a) => a.area_id));
  const seen = new Set();
  // The editor holds one rectangle per area: a second room of the same
  // area needs the drawn view too.
  // The sketch shows no opening a person has made: one on a room it holds
  // needs the drawn view, or it would vanish on leaving the editor. Assumed
  // doors are the sketch's own.
  // Only one that can be drawn, or there'd be nothing there to pick and delete.
  const wall = wallThickness(plan.building);
  const doors = new Set((plan.building.floors || []).flatMap((f) => placeOpenings(f, wall).filter((o) => !o.assumed).map((o) => o.room_id)));
  return (plan.building.floors || []).some((f) =>
    (f.rooms || []).some((r) => {
      if (!r.area_id || !aod.has(r.area_id)) return true;
      if (!Object.hasOwn(held, r.area_id) || seen.has(r.area_id) || doors.has(r.id)) return true;
      seen.add(r.area_id);
      return false;
    })
  );
}

/**
 * The floors to draw, the top floor first (as a building reads), each with
 * its rooms: outline, label point, and the AOD area it shows, if any.
 * Outdoor rooms come first, so they are drawn under the house, the largest
 * of them first, so one that lies on another doesn't hide it.
 * `areas` is the floor_plan reply's AOD areas; `haFloors` its HA floors.
 */
export function drawnFloors(building, areas, haFloors = []) {
  const aod = new Map((areas || []).map((a) => [a.area_id, a]));
  const floorName = new Map((haFloors || []).map((f) => [f.floor_id, f]));
  return [...(building?.floors || [])]
    .filter((f) => (f.rooms || []).length || f.plan_image)
    .sort((a, b) => (b.elevation ?? 0) - (a.elevation ?? 0))
    .map((floor) => {
      const ha = floor.ha_floor ? floorName.get(floor.ha_floor) : null;
      const order = [...(floor.rooms || [])].sort(
        (a, b) => Boolean(b.outdoor) - Boolean(a.outdoor) || (a.outdoor ? polygonArea(b.points) - polygonArea(a.points) : 0)
      );
      return {
        id: floor.id,
        ha: floor.ha_floor || null,
        elevation: floor.elevation ?? 0,
        // The Home Assistant floor's level, as the sketch has it; else metres
        // up, where 0 is what a floor nobody levelled was given.
        level: ha?.level ?? (floor.elevation || null),
        name: ha?.name || floor.name || "",
        icon: ha?.icon || null,
        openings: floor.openings || [],
        picture: floor.plan_image || null,
        rooms: order.map((room, i) => {
          const area = room.area_id ? aod.get(room.area_id) || null : null;
          const outdoor = room.outdoor === true;
          // What is drawn over open ground: the smaller ground, and the house.
          const over = outdoor ? order.slice(i + 1).map((r) => r.points) : [];
          return {
            id: room.id,
            name: (ownName(room) && room.name) || area?.area_name || room.name || "",
            area_id: room.area_id || null,
            area,
            points: room.points,
            outdoor,
            ground: outdoor ? GROUNDS.find((g) => g === room.ground) || null : null,
            label: labelPoint(room.points, over),
            size: polygonArea(room.points),
          };
        }),
      };
    });
}

/** What open ground can be, in NeonPlan's and NextFloor's own words. */
const GROUNDS = ["lawn", "wild", "terrace", "path", "driveway", "pool", "bed", "balcony"];

/**
 * Whether open ground goes by the name it has in the plan: a patio and a
 * flowerbed often share one area, the garden. Not a name that's only its kind,
 * which it was given for want of one.
 */
const ownName = (room) => room.outdoor === true && Boolean(room.ground) && String(room.name || "").toLowerCase() !== room.ground;

/** Whether the plan shows a drawn floor when it isn't being edited. */
export const shownPlain = (floor) => floor.rooms.length > 0 || !floor.picture?.hidden;

/** How thick the plan's outside walls are, in metres (NeonPlan's own setting, else a typical 24 cm). */
export const wallThickness = (building) => Math.min(0.6, Math.max(0.05, Number(building?.settings?.wall_exterior) || 0.24));

/**
 * A floor's doors and windows, placed: each sits on its room's edge `edge`
 * (points[edge] to the next corner), its middle `offset` metres along it.
 * Returns, in metres:
 * - `c`, the middle on the room's side of the wall;
 * - `u`, along the wall;
 * - `n`, into the room;
 * - `depth`, through the wall: to the next room indoors when there is one
 *   within `wall`, else `wall` (an outside wall, open ground beyond or not);
 * - `toHinge`, from the middle towards the hinge;
 * - `beyond`, the id of the room through the wall, or null (outside);
 * - `edge`, `offset` and `length`, the wall, the middle along it as drawn, and
 *   the wall's length.
 *
 * Openings in a free-standing wall, on a missing room or edge, or with no
 * width are left out.
 */
export function placeOpenings(floor, wall) {
  const rooms = new Map((floor?.rooms || []).map((r) => [r.id, r]));
  const out = [];
  for (const o of floor?.openings || []) {
    const room = rooms.get(o.room_id);
    const pts = room?.points;
    const width = Number(o.width);
    if (o.wall || !pts || pts.length < 3 || !(width > 0)) continue;
    const edge = Number(o.edge);
    if (!Number.isInteger(edge) || edge < 0 || edge >= pts.length) continue;
    const [ax, az] = pts[edge];
    const [bx, bz] = pts[(edge + 1) % pts.length];
    const len = Math.hypot(bx - ax, bz - az);
    if (!(len > 0)) continue;
    const u = [(bx - ax) / len, (bz - az) / len];
    const w = Math.min(width, len);
    // The middle, kept far enough from the corners that the opening stays
    // on its own wall.
    const along = Math.min(len - w / 2, Math.max(w / 2, Number(o.offset) || 0));
    const c = [ax + u[0] * along, az + u[1] * along];
    // Into the room, from the outline's winding: a probe beside the wall
    // can land on the next wall when the opening sits in a corner.
    const n = signedArea(pts) > 0 ? [-u[1], u[0]] : [u[1], -u[0]];
    // Through the wall: the first step that lands in another room. Indoor
    // rooms first, as the server has it: a garden can lie under the house.
    const others = (floor.rooms || []).filter((r) => r !== room && (r.points || []).length >= 3);
    let depth = wall;
    let beyond = null;
    // Counted in whole centimetres, as the server does: adding 0.01 up drifts
    // past the last step.
    for (const rooms of [others.filter((r) => !r.outdoor), others.filter((r) => r.outdoor)]) {
      for (let k = 1; k <= Math.round(wall * 100) && beyond === null; k += 1) {
        const d = k / 100;
        const x = c[0] - n[0] * d;
        const z = c[1] - n[1] * d;
        const far = rooms.find((r) => contains(r.points, x, z));
        if (far) {
          // Open ground can lie under the wall: it's cut right through.
          depth = far.outdoor ? wall : d;
          beyond = far.id;
        }
      }
    }
    // Hinge "as seen from the room": facing the wall (-n), left is (-n.z, n.x).
    const left = [-n[1], n[0]];
    const toHinge = o.hinge === "right" ? [-left[0], -left[1]] : left;
    out.push({
      id: o.id,
      type: o.type === "window" || o.type === "garage" ? o.type : "door",
      style: o.style || null,
      leaves: Number(o.leaves) === 2 ? 2 : 1,
      swing: o.swing === "out" ? "out" : "in",
      width: w,
      room_id: o.room_id,
      contact: typeof o.contact === "string" && o.contact.includes(".") ? o.contact : null,
      assumed: o.assumed === true,
      c,
      u,
      n,
      depth,
      toHinge,
      beyond,
      edge,
      offset: along,
      length: len,
    });
  }
  return out;
}

/** AOD's areas with no room on the plan, in the reply's order. */
export function notOnPlan(building, areas) {
  const placed = new Set((building?.floors || []).flatMap((f) => (f.rooms || []).map((r) => r.area_id)).filter(Boolean));
  return (areas || []).filter((a) => !placed.has(a.area_id));
}

/** An outline as an SVG path, `scale` pixels to the metre from `origin`. */
export function pathOf(points, origin, scale, closed = true) {
  return `${points.map(([x, z], i) => `${i ? "L" : "M"}${((x - origin.x) * scale).toFixed(1)},${((z - origin.z) * scale).toFixed(1)}`).join(" ")}${closed ? " Z" : ""}`;
}

/**
 * Corners this close (metres) are one, and a corner this close to a wall is on
 * it: plans are rarely exact, and 5 mm is under a pixel.
 */
const NEAR = 0.005;
const keyOf = ([x, z]) => `${x},${z}`;
const byPlace = (p, q) => p[0] - q[0] || p[1] - q[1];

/**
 * The outlines with near corners made one point. Corners are taken in order of
 * place, so neither the rooms' order nor a grid's cells decide what joins, and
 * no point moves further than NEAR. A room's own two corners stay two, so a
 * short wall of its own keeps its length. `at` does the same for a new point.
 */
function weld(outlines) {
  const cells = new Map();
  const at = (p, room) => {
    const [i, j] = [Math.floor(p[0] / NEAR), Math.floor(p[1] / NEAR)];
    let best = null;
    for (let x = i - 1; x <= i + 1; x += 1) {
      for (let z = j - 1; z <= j + 1; z += 1) {
        for (const near of cells.get(`${x},${z}`) || []) {
          const off = Math.hypot(near.point[0] - p[0], near.point[1] - p[1]);
          const own = near.rooms.get(room);
          if (off >= NEAR || (own && Math.hypot(own[0] - p[0], own[1] - p[1]) > 1e-9)) continue;
          if (!best || off < best.off) best = { ...near, off };
        }
      }
    }
    if (!best) {
      best = { point: [p[0], p[1]], rooms: new Map() };
      if (!cells.has(`${i},${j}`)) cells.set(`${i},${j}`, []);
      cells.get(`${i},${j}`).push(best);
    }
    if (room !== undefined) best.rooms.set(room, p);
    return best.point;
  };
  const rooms = outlines.map((points) => points.slice());
  const corners = outlines.flatMap((points, room) => points.map((p, i) => ({ p, room, i })));
  for (const { p, room, i } of corners.sort((a, b) => byPlace(a.p, b.p))) rooms[room][i] = at(p, room);
  return { rooms, at };
}

/**
 * The outlines' edges, each cut wherever a corner lies on it or another edge
 * crosses it. An edge two rooms share is cut once, so both get the same
 * pieces. Returns the outlines through those cuts, and the pieces.
 */
function pieces(outlines) {
  const { rooms, at } = weld(outlines);
  const edges = new Map();
  const sides = rooms.map((points) =>
    points.map((a, i) => {
      const b = points[(i + 1) % points.length];
      const [p, q] = byPlace(a, b) > 0 ? [b, a] : [a, b];
      const key = `${keyOf(p)} ${keyOf(q)}`;
      if (!edges.has(key)) {
        const [dx, dz] = [q[0] - p[0], q[1] - p[1]];
        const [minZ, maxZ] = dz < 0 ? [q[1], p[1]] : [p[1], q[1]];
        edges.set(key, { a: p, b: q, dx, dz, length: Math.hypot(dx, dz), minZ, maxZ, cuts: [] });
      }
      return { edge: edges.get(key), back: p !== a };
    })
  );
  // Left to right, so each edge is only held against those beside it.
  const sorted = [...edges.values()].filter((e) => e.length).sort((e, f) => byPlace(e.a, f.a) || byPlace(e.b, f.b));
  const off = (e, p) => ((p[0] - e.a[0]) * e.dz - (p[1] - e.a[1]) * e.dx) / e.length;
  const along = (e, p) => ((p[0] - e.a[0]) * e.dx + (p[1] - e.a[1]) * e.dz) / (e.length * e.length);
  const cut = (e, p) => {
    const t = along(e, p);
    if (t > 0 && t < 1 && p !== e.a && p !== e.b && Math.abs(off(e, p)) < NEAR) e.cuts.push([t, p]);
  };
  for (let i = 0; i < sorted.length; i += 1) {
    const e = sorted[i];
    for (let j = i + 1; j < sorted.length && sorted[j].a[0] <= e.b[0] + NEAR; j += 1) {
      const f = sorted[j];
      if (f.minZ > e.maxZ + NEAR || f.maxZ < e.minZ - NEAR) continue;
      cut(e, f.a);
      cut(e, f.b);
      cut(f, e.a);
      cut(f, e.b);
      const [c, d] = [off(e, f.a), off(e, f.b)];
      const [g, h] = [off(f, e.a), off(f, e.b)];
      // A true crossing: where a corner is near, it has been cut there.
      if (c * d < 0 && g * h < 0 && Math.min(...[c, d, g, h].map(Math.abs)) >= NEAR) {
        const s = c / (c - d);
        const p = at([f.a[0] + s * f.dx, f.a[1] + s * f.dz]);
        e.cuts.push([along(e, p), p]);
        f.cuts.push([along(f, p), p]);
      }
    }
  }
  const all = new Map();
  for (const e of edges.values()) {
    const points = [e.a, ...e.cuts.sort((p, q) => p[0] - q[0] || byPlace(p[1], q[1])).map(([, p]) => p), e.b];
    e.points = points.filter((p, i) => p !== points[i - 1]);
    for (let i = 1; i < e.points.length; i += 1) {
      const [a, b] = [e.points[i - 1], e.points[i]];
      all.set([keyOf(a), keyOf(b)].sort().join(" "), [a, b]);
    }
  }
  return {
    rooms: sides.map((own) => own.flatMap(({ edge, back }) => (back ? edge.points.slice().reverse() : edge.points).slice(0, -1))),
    pieces: all,
  };
}

/** How far the wall turns from one piece to the next, positive towards +n. */
const turn = ([a, b], [c, d]) =>
  Math.atan2((b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0]), (b[0] - a[0]) * (d[0] - c[0]) + (b[1] - a[1]) * (d[1] - c[1]));

/**
 * Pieces joined end to end. One-way pieces go round the house, taking the
 * sharpest turn indoors where two loops touch; the others go either way,
 * straightest on, and stop at the `ends`.
 */
function chains(segments, oneWay, ends = new Set()) {
  const from = new Map();
  segments.forEach((segment, i) => {
    for (const [a, b] of oneWay ? [segment] : [segment, [segment[1], segment[0]]]) {
      if (!from.has(keyOf(a))) from.set(keyOf(a), []);
      from.get(keyOf(a)).push({ i, segment: [a, b] });
    }
  });
  const used = new Set();
  const walk = (run) => {
    for (;;) {
      const last = run.at(-1);
      const key = keyOf(last[1]);
      if (ends.has(key) || (oneWay && key === keyOf(run[0][0]))) return run;
      const rank = (s) => (oneWay ? turn(last, s) : -Math.abs(turn(last, s)));
      const next = (from.get(key) || []).filter(({ i }) => !used.has(i)).sort((p, q) => rank(q.segment) - rank(p.segment))[0];
      if (!next) return run;
      used.add(next.i);
      run.push(next.segment);
    }
  };
  const out = [];
  segments.forEach((segment, i) => {
    if (used.has(i)) return;
    used.add(i);
    let run = walk([segment]);
    // An inner wall may have been picked up in its middle: back the other way.
    if (!oneWay) run = walk(run.reverse().map(([a, b]) => [b, a]));
    const closed = keyOf(run.at(-1)[1]) === keyOf(run[0][0]);
    const points = run.map(([a]) => a);
    out.push({ points: closed ? points : [...points, run.at(-1)[1]], closed });
  });
  return out;
}

/**
 * A floor's walls as lines to stroke, each {points, closed}: the outside of
 * the indoor rooms taken together, then the walls between them. Stroking each
 * room's own outline would leave its corners' mitres sticking out where the
 * house goes straight on or turns less than the room does.
 */
export function wallStrokes(outlines) {
  const given = outlines.filter((points) => points.length > 2);
  const { rooms, pieces: all } = pieces(given);
  const boxed = rooms.map((points) => ({ points, ...bounds(points) }));
  const indoors = (x, z) => boxed.some((r) => x >= r.minX && x <= r.maxX && z >= r.minZ && z <= r.maxZ && contains(r.points, x, z));
  const outside = [];
  const inner = [];
  // In order of place, so the lines don't change with the rooms' order.
  for (const [, [a, b]] of [...all].sort(([p], [q]) => (p < q ? -1 : 1))) {
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    // Just off the middle: the pieces are exact now, however thin a gap.
    const n = [(-(b[1] - a[1]) * 1e-6) / length, ((b[0] - a[0]) * 1e-6) / length];
    const [left, right] = [1, -1].map((side) => indoors((a[0] + b[0]) / 2 + side * n[0], (a[1] + b[1]) / 2 + side * n[1]));
    // One-way round the house, indoors always on the same side.
    if (left !== right) outside.push(left ? [a, b] : [b, a]);
    else inner.push([a, b]);
  }
  const corners = new Set(outside.flat().map(keyOf));
  return joined(given, chains(outside, true), chains(inner, false, corners));
}

/**
 * The lines to draw, unless the way round the house didn't close: then each
 * room's own outline, which has its corners' mitres but never a bite out.
 */
export function joined(rooms, outside, inner) {
  if (outside.every((line) => line.closed)) return [...outside, ...inner];
  return rooms.map((points) => ({ points, closed: true }));
}
