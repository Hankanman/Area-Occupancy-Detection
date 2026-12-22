// Doors and windows on the drawn plan: a layer of it (see DRAWN_LAYERS in
// floor-plan-drawn.js).

import { escape } from "./floor-plan-shared.js";
import { placeOpenings } from "./plan-geometry.js";

/** States of a door or window sensor (or a garage door's cover) that mean open. */
const OPEN_STATES = new Set(["on", "open", "opening", "closing"]);
/** And shut. Anything else says nothing: neither open nor shut. */
const SHUT_STATES = new Set(["off", "closed"]);

/**
 * A placed door or window (placeOpenings) as SVG, `px` mapping metres to
 * pixels. The cut clears the wall across its width; a door adds its leaf
 * and swing, a window its frame and glass, a garage door a dashed line.
 *
 * Each also holds what it looks like when its sensor says shut (a bar in the
 * wall) or open (the swing filled in, a window's casements, a garage door's
 * panel); floor-plan-styles.js shows the parts for `is-open`, `is-shut` or,
 * with neither, no reading. Told apart by shape, not only by colour.
 */
function openingSvg(o, px, room, editing) {
  const at = (base, along, into) => [base[0] + o.u[0] * along + o.n[0] * into, base[1] + o.u[1] * along + o.n[1] * into];
  const pt = (p) => px(p).map((v) => v.toFixed(1)).join(",");
  const half = o.width / 2;
  const line = (kind, a, b) => {
    const [from, to] = [px(a), px(b)];
    return `<line class="${kind}" x1="${from[0]}" y1="${from[1]}" x2="${to[0]}" y2="${to[1]}"></line>`;
  };
  // Shut: in the wall, across the gap.
  const bar = line("bar", at(o.c, -half, -o.depth / 2), at(o.c, half, -o.depth / 2));
  // A hair into each room, to clear the rooms' own edges too.
  const lip = 0.02;
  const cut = [at(o.c, -half, lip), at(o.c, half, lip), at(o.c, half, -o.depth - lip), at(o.c, -half, -o.depth - lip)];
  let body = "";
  if (o.type === "window") {
    const face = [at(o.c, -half, 0), at(o.c, half, 0), at(o.c, half, -o.depth), at(o.c, -half, -o.depth)];
    // Open: a casement from each side, ajar into the room.
    const ajar = (side) => line("casement", at(o.c, side * half, 0), at(o.c, side * half * (1 - Math.cos(0.7)), half * Math.sin(0.7)));
    body = `<polygon class="frame" points="${face.map(pt).join(" ")}"></polygon>
      ${line("glass", at(o.c, -half, -o.depth / 2), at(o.c, half, -o.depth / 2))}${bar}${ajar(-1)}${ajar(1)}`;
  } else if (o.type === "garage") {
    // Open: up and over, its panel overhead inside.
    const panel = [at(o.c, -half, 0), at(o.c, -half, 0.4), at(o.c, half, 0.4), at(o.c, half, 0)];
    body = `${line("garage", at(o.c, -half, -o.depth / 2), at(o.c, half, -o.depth / 2))}${bar}
      <polyline class="overhead" points="${panel.map(pt).join(" ")}"></polyline>`;
  } else if (o.style !== "passage") {
    // The leaf drawn open, square to the wall, on the side it swings to;
    // its arc runs from the leaf's end back to the frame it closes on.
    const into = o.swing === "in" ? 1 : -1;
    const face = o.swing === "in" ? 0 : -o.depth;
    const leaf = o.leaves === 2 ? half : o.width;
    const hinges = o.leaves === 2 ? [1, -1] : [1];
    for (const side of hinges) {
      const h = [o.toHinge[0] * side, o.toHinge[1] * side];
      const hinge = [o.c[0] + h[0] * half + o.n[0] * face, o.c[1] + h[1] * half + o.n[1] * face];
      const end = [hinge[0] + o.n[0] * into * leaf, hinge[1] + o.n[1] * into * leaf];
      const shut = [hinge[0] - h[0] * leaf, hinge[1] - h[1] * leaf];
      const [H, E, S] = [px(hinge), px(end), px(shut)];
      const r = Math.hypot(E[0] - H[0], E[1] - H[1]);
      const cross = (E[0] - H[0]) * (S[1] - H[1]) - (E[1] - H[1]) * (S[0] - H[0]);
      const arc = `A${r},${r} 0 0 ${cross > 0 ? 1 : 0} ${S[0]},${S[1]}`;
      body += `<path class="sector" d="M${H[0]},${H[1]} L${E[0]},${E[1]} ${arc} Z"></path>
        <line class="leaf" x1="${H[0]}" y1="${H[1]}" x2="${E[0]}" y2="${E[1]}"></line>
        <path class="swing" d="M${E[0]},${E[1]} ${arc}"></path>`;
    }
    body += bar;
  }
  // With a sensor to press for, the same to press whatever it shows: a shut
  // door between rooms is only a line.
  if (o.contact && !editing) {
    const hit = [at(o.c, -half, 0.12), at(o.c, half, 0.12), at(o.c, half, -o.depth - 0.12), at(o.c, -half, -o.depth - 0.12)];
    body += `<polygon class="hit" points="${hit.map(pt).join(" ")}"></polygon>`;
  }
  const kind = o.assumed ? "Assumed door" : o.type === "window" ? "Window" : o.type === "garage" ? "Garage door" : o.style === "passage" ? "Opening" : "Door";
  const name = room ? `${kind}, ${room}` : kind;
  const link = o.contact ? ` data-entity="${escape(o.contact)}" data-name="${escape(name)}"${editing ? "" : ` tabindex="0" role="button"`}` : "";
  return `<g class="opening o-${o.type}${o.assumed ? " assumed" : ""}"${link}><title>${escape(name)}${o.contact ? ` · ${escape(o.contact)}` : ""}</title>
    <polygon class="cut" points="${cut.map(pt).join(" ")}"></polygon>${body}</g>`;
}

/** Doors and windows with a sensor: open or shut, from its state. */
function updateOpenings(el) {
  const states = el._hass?.states;
  if (!states) return;
  for (const node of el.shadowRoot.querySelectorAll(".opening[data-entity]")) {
    const state = states[node.dataset.entity]?.state;
    const [open, shut] = [OPEN_STATES.has(state), SHUT_STATES.has(state)];
    node.classList.toggle("is-open", open);
    node.classList.toggle("is-shut", shut);
    node.setAttribute("aria-label", `${node.dataset.name}: ${open ? "open" : shut ? "shut" : "unknown"}`);
  }
}

/** A door or window with a sensor opens the sensor's details. True when handled. */
function openSensor(el, event) {
  if (el._outlines) return false; // being edited: a press there isn't about its sensor
  const sensor = event.target.closest?.(".opening[data-entity]");
  if (!sensor) return false;
  el.dispatchEvent(new CustomEvent("hass-more-info", { detail: { entityId: sensor.dataset.entity }, bubbles: true, composed: true }));
  return true;
}

/** The key's entry for guessed doors, when a floor drawn has one. */
export const assumedLegend = (floors, wall) =>
  floors.some((floor) => placeOpenings(floor, wall).some((o) => o.assumed)) ? `<span><i class="k-assumed"></i>Assumed door</span>` : "";

const icon = (body) => `<svg class="k-opening" viewBox="0 0 16 14" aria-hidden="true">${body}</svg>`;

/** The key to a door's three looks, where any has a sensor to tell them apart. */
export function openingLegend(building, states) {
  const openings = (building?.floors || []).flatMap((f) => f.openings || []).filter((o) => o.style !== "passage");
  if (!openings.some((o) => o.contact)) return "";
  // A guess has its own entry: this one is for a door of the home's that says nothing.
  const reads = (o) => OPEN_STATES.has(states?.[o.contact]?.state) || SHUT_STATES.has(states?.[o.contact]?.state);
  const unread = openings.some((o) => !o.assumed && (o.type ?? "door") === "door" && !reads(o));
  const swung = `M2,12 L2,2 A10,10 0 0 1 12,12`;
  return `<span>${icon(`<path class="sector" d="${swung} Z"></path><path class="open" d="M2,12 L2,2"></path><path class="open arc" d="M2,2 A10,10 0 0 1 12,12"></path>`)}Open</span>
        <span>${icon(`<path class="bar" d="M2,12 L14,12"></path>`)}Shut</span>
        ${unread ? `<span>${icon(`<path class="leaf" d="M2,12 L2,2"></path><path class="swing" d="M2,2 A10,10 0 0 1 12,12"></path>`)}No sensor reading</span>` : ""}`;
}

export const openingsLayer = {
  // The room a door swinging out through an outside wall needs round the plan.
  margin(floor, wall) {
    return Math.max(
      0,
      ...placeOpenings(floor, wall)
        // Out through an outside wall: no room beyond it within the wall.
        .filter((o) => o.type === "door" && o.style !== "passage" && o.swing === "out" && o.depth >= wall - 1e-9)
        .map((o) => o.depth + (o.leaves === 2 ? o.width / 2 : o.width) + 0.05)
    );
  },
  svg(el, { floor, px, wall, editing }) {
    const roomName = new Map(floor.rooms.map((r) => [r.id, r.name]));
    return `<g class="openings">${placeOpenings(floor, wall).map((o) => openingSvg(o, px, roomName.get(o.room_id), editing)).join("")}</g>`;
  },
  states: updateOpenings,
  click: openSensor,
  key(el, event) {
    if ((event.key !== "Enter" && event.key !== " ") || !openSensor(el, event)) return false;
    event.preventDefault();
    return true;
  },
};
