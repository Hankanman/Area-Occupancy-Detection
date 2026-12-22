// What the floor plan's modules (floor-plan*.js) share: the drawing scale,
// escaping, a room's box on the sketch, and what a room shows.

export const escape = (text) =>
  String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

// Drawing scale: pixels to a metre. A WC (about 1 x 1.8 m) still has room
// for its name and bar.
export const PX_PER_M = 72;
// The gap between rooms, in pixels: the walls are drawn in it.
export const GAP = 8;
// Between floors drawn side by side.
export const ROW_GAP_PX = 32;

/** A rectangle in metres as a box in pixels, from the plan's origin. */
export const box = (r, origin) => ({
  left: (r.x - origin.x) * PX_PER_M + GAP / 2,
  top: (r.y - origin.y) * PX_PER_M + GAP / 2,
  width: r.w * PX_PER_M - GAP,
  height: r.h * PX_PER_M - GAP,
});

/** A room's centre in pixels. */
export const centre = (r, origin) => {
  const b = box(r, origin);
  return [b.left + b.width / 2, b.top + b.height / 2];
};

/** What the room shows: a state key, its label, and the probability. */
export function roomState(live) {
  if (!live) return { key: "unknown", label: "No data" };
  const t = live.tracker;
  if (live.method === "tracker" && t?.belief) {
    const b = t.belief;
    const occupied = Boolean(live.occupied);
    // The likeliest of the four, but an occupied room is never "empty":
    // a room held on between the levels shows as still.
    const order = ["active", "still", "empty", "phantom"];
    let top = order.reduce((m, k) => ((b[k] ?? 0) > (b[m] ?? 0) ? k : m), "active");
    if (occupied && (top === "empty" || top === "phantom")) top = (b.active ?? 0) >= (b.still ?? 0) ? "active" : "still";
    if (!occupied && (top === "active" || top === "still")) top = "empty";
    const LABELS = { active: "Moving", still: "Still", empty: "Empty", phantom: "Motion it doesn't trust" };
    return { key: top, label: t.holding ? `${LABELS[top]} · holding` : LABELS[top] };
  }
  return live.occupied ? { key: "occupied", label: "Occupied" } : { key: "clear", label: "Clear" };
}

// --- Placed devices (#936), for the layer that draws them and their cones ---

/** Changes not yet fetched back: they die with the plan they're of. */
export function drafts(el) {
  if (el._drafts?.plan !== el._plan) el._drafts = { plan: el._plan, at: new Map() };
  return el._drafts.at;
}

/** The floor's placements, as they're drawn now. */
export function placementsOn(el, floorId) {
  const moved = drafts(el);
  return (el._plan?.placements || [])
    .map((p) => ({ ...p, ...moved.get(p.id) }))
    .filter((p) => p.floor_id === floorId);
}

export const findPlacement = (el, id) => {
  const stored = (el._plan?.placements || []).find((p) => p.id === id);
  return stored ? { ...stored, ...drafts(el).get(id) } : null;
};

/** Ask the page for a change to a device. */
export const ask = (el, detail) => el.dispatchEvent(new CustomEvent("plan-device", { detail, bubbles: true, composed: true }));
