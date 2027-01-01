// What the floor plan's modules (floor-plan*.js) share: the drawing scale,
// a room's box on the sketch, and what a room shows.

/**
 * Space round the rooms (metres), the same in every mode so none moves the
 * plan: room for the outside walls, a door swinging out, and a room dragged.
 */
export const MARGIN = 1;

// Drawing scale: pixels to a metre. A WC (about 1 x 1.8 m) still has room
// for its name and bar.
export const PX_PER_M = 72;
// The gap between rooms, in pixels: the walls are drawn in it.
export const GAP = 8;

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
  // The model knows who is where, not whether they move: a motion sensor says that.
  if (live.method === "whole_home" && live.whole_home?.moving) return { key: "active", label: "Moving" };
  return live.occupied ? { key: "occupied", label: "Occupied" } : { key: "clear", label: "Clear" };
}

/** Leave distrusted motion out of the key while the whole-home model decides: it has no such state. */
export function updateLegend(el) {
  const entry = el.shadowRoot.querySelector('[data-key="phantom"]');
  if (entry) entry.hidden = [...el._live.values()].some((area) => area.method === "whole_home");
}

// --- Placed devices (#936), for the layer that draws them and their cones ---

/** Changes not yet fetched back: they die with the plan they're of. */
export function drafts(el) {
  if (el._drafts?.plan !== el._plan) el._drafts = { plan: el._plan, at: new Map() };
  return el._drafts.at;
}

/** What a saved field means for the drawing: said now, not assumed or guessed. */
function draftOf({ id, ...fields }) {
  const out = { ...fields };
  for (const name of ["fov", "reach"]) if (name in fields) out[`${name}_default`] = false;
  if ("x" in fields) out.estimated = false;
  return out;
}

/** Draw again what is still on its way, after a refusal dropped the drafts. */
export function redraft(el, saves) {
  el._drafts = null;
  for (const save of saves) drafts(el).set(save.id, { ...drafts(el).get(save.id), ...draftOf(save) });
}

/**
 * A placement as it's drawn: as stored, with what's been saved and not yet
 * fetched back, and over both what a drag under way says (`el._drag`).
 */
const drawn = (el, p) => ({ ...p, ...drafts(el).get(p.id), ...(el._drag?.id === p.id ? el._drag.changes : {}) });

/** The floor's placements, as they're drawn now. */
export function placementsOn(el, floorId) {
  return (el._plan?.placements || []).map((p) => drawn(el, p)).filter((p) => p.floor_id === floorId);
}

export const findPlacement = (el, id) => {
  const stored = (el._plan?.placements || []).find((p) => p.id === id);
  return stored ? drawn(el, stored) : null;
};

/** Ask the page for a change to a device. */
export const ask = (el, detail) => el.dispatchEvent(new CustomEvent("plan-device", { detail, bubbles: true, composed: true }));

/** The key to what a room shows, under the sketch and the drawn plan alike. */
export const stateLegend = `<span><i class="tile s-active" style="position:static;width:14px;height:10px;padding:0"></i>Someone moving</span>
        <span><i class="tile s-still" style="position:static;width:14px;height:10px;padding:0"></i>Someone still, or occupied</span>
        <span><i class="tile" style="position:static;width:14px;height:10px;padding:0"></i>Empty</span>
        <span data-key="phantom"><i class="tile s-phantom" style="position:static;width:14px;height:10px;padding:0"></i>Motion it doesn't trust</span>
        <span><i class="k-hold"></i>Staying occupied</span>`;
