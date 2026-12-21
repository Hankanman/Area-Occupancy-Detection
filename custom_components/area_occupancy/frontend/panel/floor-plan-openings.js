// Doors and windows on the drawn plan: a layer of it (see DRAWN_LAYERS in
// floor-plan-drawn.js).

import { escape } from "./floor-plan-shared.js";
import { placeOpenings } from "./plan-geometry.js";

/** States of a door or window sensor (or a garage door's cover) that mean open. */
const OPEN_STATES = new Set(["on", "open", "opening", "closing"]);
/** States that say nothing about the door: neither open nor shut. */
const NO_STATE = new Set([undefined, "unavailable", "unknown"]);

/**
 * A placed door or window (placeOpenings) as SVG, `px` mapping metres to
 * pixels. The cut clears the wall across its width; a door adds its leaf
 * and swing, a window its frame and glass, a garage door a dashed line.
 */
function openingSvg(o, px, room, editing) {
  const at = (base, along, into) => [base[0] + o.u[0] * along + o.n[0] * into, base[1] + o.u[1] * along + o.n[1] * into];
  const pt = (p) => px(p).map((v) => v.toFixed(1)).join(",");
  const half = o.width / 2;
  // A hair into each room, to clear the rooms' own edges too.
  const lip = 0.02;
  const cut = [at(o.c, -half, lip), at(o.c, half, lip), at(o.c, half, -o.depth - lip), at(o.c, -half, -o.depth - lip)];
  let body = "";
  if (o.type === "window") {
    const face = [at(o.c, -half, 0), at(o.c, half, 0), at(o.c, half, -o.depth), at(o.c, -half, -o.depth)];
    body = `<polygon class="frame" points="${face.map(pt).join(" ")}"></polygon>
      <line class="glass" x1="${px(at(o.c, -half, -o.depth / 2))[0]}" y1="${px(at(o.c, -half, -o.depth / 2))[1]}" x2="${px(at(o.c, half, -o.depth / 2))[0]}" y2="${px(at(o.c, half, -o.depth / 2))[1]}"></line>`;
  } else if (o.type === "garage") {
    const [a, b] = [px(at(o.c, -half, -o.depth / 2)), px(at(o.c, half, -o.depth / 2))];
    body = `<line class="garage" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"></line>`;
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
      body += `<line class="leaf" x1="${H[0]}" y1="${H[1]}" x2="${E[0]}" y2="${E[1]}"></line>
        <path class="swing" d="M${E[0]},${E[1]} A${r},${r} 0 0 ${cross > 0 ? 1 : 0} ${S[0]},${S[1]}"></path>`;
    }
  }
  const kind = o.type === "window" ? "Window" : o.type === "garage" ? "Garage door" : o.style === "passage" ? "Opening" : "Door";
  const name = room ? `${kind}, ${room}` : kind;
  const link = o.contact ? ` data-entity="${escape(o.contact)}" data-name="${escape(name)}"${editing ? "" : ` tabindex="0" role="button"`}` : "";
  return `<g class="opening o-${o.type}"${link}><title>${escape(name)}${o.contact ? ` · ${escape(o.contact)}` : ""}</title>
    <polygon class="cut" points="${cut.map(pt).join(" ")}"></polygon>${body}</g>`;
}

/** Doors and windows with a sensor: open or shut, from its state. */
function updateOpenings(el) {
  const states = el._hass?.states;
  if (!states) return;
  for (const node of el.shadowRoot.querySelectorAll(".opening[data-entity]")) {
    const state = states[node.dataset.entity]?.state;
    const open = OPEN_STATES.has(state);
    node.classList.toggle("is-open", open);
    node.setAttribute("aria-label", `${node.dataset.name}: ${NO_STATE.has(state) ? "unknown" : open ? "open" : "shut"}`);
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
