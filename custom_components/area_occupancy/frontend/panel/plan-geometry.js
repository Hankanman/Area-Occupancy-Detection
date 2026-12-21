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

/** The area enclosed (m²), whichever way round the corners run. */
export function polygonArea(points) {
  let twice = 0;
  for (let i = 0; i < points.length; i += 1) {
    const [x1, z1] = points[i];
    const [x2, z2] = points[(i + 1) % points.length];
    twice += x1 * z2 - x2 * z1;
  }
  return Math.abs(twice) / 2;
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
 * doesn't have. A grid search, refined round the best point found.
 */
export function labelPoint(points) {
  const box = bounds(points);
  let best = [(box.minX + box.maxX) / 2, (box.minZ + box.maxZ) / 2];
  let bestDepth = contains(points, ...best) ? edgeDistance(points, ...best) : -1;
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
      if (contains(points, ...p)) {
        best = p;
        bestDepth = edgeDistance(points, ...p);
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
        if (!contains(points, x, z)) continue;
        const depth = edgeDistance(points, x, z);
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
  return best;
}

/**
 * Whether the page draws the stored plan as it is, rather than its own
 * sketch: when NeonPlan is the source, or when AOD's plan has a room its
 * rectangle editor doesn't hold. That is a room on no area (stairs, say),
 * or one of AOD's areas whose room isn't a rectangle. A room of an area AOD
 * no longer has is left out: it would otherwise take the editor away for
 * good, with nothing on the page to remove it.
 *
 * Decided once per fetch (the panel keeps it as `drawn`): a save changes
 * the rectangles before the plan is fetched again.
 */
export function isDrawn(plan) {
  if (!plan?.building) return false;
  if (plan.source === "neonplan") return true;
  const held = plan.rooms || {};
  const aod = new Set((plan.areas || []).map((a) => a.area_id));
  const seen = new Set();
  // The editor holds one rectangle per area: a second room of the same
  // area needs the drawn view too.
  return (plan.building.floors || []).some((f) =>
    (f.rooms || []).some((r) => {
      if (!r.area_id) return true;
      if (!aod.has(r.area_id)) return false;
      if (!Object.hasOwn(held, r.area_id) || seen.has(r.area_id)) return true;
      seen.add(r.area_id);
      return false;
    })
  );
}

/**
 * The floors to draw, the top floor first (as a building reads), each with
 * its rooms: outline, label point, and the AOD area it shows, if any.
 * `areas` is the floor_plan reply's AOD areas; `haFloors` its HA floors.
 */
export function drawnFloors(building, areas, haFloors = []) {
  const aod = new Map((areas || []).map((a) => [a.area_id, a]));
  const floorName = new Map((haFloors || []).map((f) => [f.floor_id, f]));
  return [...(building?.floors || [])]
    .filter((f) => (f.rooms || []).length)
    .sort((a, b) => (b.elevation ?? 0) - (a.elevation ?? 0))
    .map((floor) => {
      const ha = floor.ha_floor ? floorName.get(floor.ha_floor) : null;
      return {
        id: floor.id,
        name: ha?.name || floor.name || "",
        icon: ha?.icon || null,
        rooms: floor.rooms.map((room) => {
          const area = room.area_id ? aod.get(room.area_id) || null : null;
          return {
            id: room.id,
            name: area?.area_name || room.name || "",
            area_id: room.area_id || null,
            area,
            points: room.points,
            label: labelPoint(room.points),
            size: polygonArea(room.points),
          };
        }),
      };
    });
}

/** One box round every floor's rooms, so the floors share a scale and line up. */
export function planBounds(floors) {
  return bounds(floors.flatMap((f) => f.rooms.flatMap((r) => r.points)));
}

/** AOD's areas with no room on the plan, in the reply's order. */
export function notOnPlan(building, areas) {
  const placed = new Set((building?.floors || []).flatMap((f) => (f.rooms || []).map((r) => r.area_id)).filter(Boolean));
  return (areas || []).filter((a) => !placed.has(a.area_id));
}

/** An outline as an SVG path, `scale` pixels to the metre from `origin`. */
export function pathOf(points, origin, scale) {
  return `${points.map(([x, z], i) => `${i ? "L" : "M"}${((x - origin.x) * scale).toFixed(1)},${((z - origin.z) * scale).toFixed(1)}`).join(" ")} Z`;
}
