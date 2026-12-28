// The door and window editor (#933): a layer of the drawn plan over the
// shape editor's, on while room shapes are being edited. The geometry is
// opening-edit.js; the element holds what's picked (el._opening, an id), the
// opening as being changed (el._openingDraft) and, until the plan holding them
// comes, every one still being saved (el._keptDoors: id -> {seq, draft}).

import { isShown } from "./floor-plan-floors.js";
import { escape, PX_PER_M } from "./floor-plan-shared.js";
import { dragging, keptFloors, metres, nextSave, outlineTarget } from "./floor-plan-outline.js";
import { FINE, GRID } from "./outline-edit.js";
import { KINDS, alongWall, contactChoices, freePlace, kindOf, slide } from "./opening-edit.js";
import { placeOpenings, wallThickness } from "./plan-geometry.js";

/** The stand-in id of a new opening until the server has named it. */
const NEW = "";

/** The plan's floors with the openings being changed as they're drawn now. */
export function withDraft(el, floors) {
  const drafts = new Map([...(el._keptDoors ?? [])].map(([id, kept]) => [id, kept.draft]));
  if (el._openingDraft) drafts.set(el._openingDraft.id, el._openingDraft);
  if (!drafts.size) return floors;
  return floors.map((floor) => {
    const others = (floor.openings || []).filter((o) => !drafts.has(o.id));
    const here = new Set((floor.rooms || []).map((r) => r.id));
    return { ...floor, openings: [...others, ...[...drafts.values()].filter((d) => here.has(d.room_id))] };
  });
}

/** The opening picked, where it is drawn: {stored, placed, room, floor}. */
function openingTarget(el) {
  if (el._opening === null || el._opening === undefined || !el._plan?.building) return null;
  for (const floor of withDraft(el, keptFloors(el))) {
    const stored = (floor.openings || []).find((o) => o.id === el._opening);
    if (!stored) continue;
    const placed = placeOpenings(floor, wallThickness(el._plan.building)).find((o) => o.id === el._opening);
    const room = (floor.rooms || []).find((r) => r.id === stored.room_id);
    return placed && room ? { stored, placed, room, floor } : null;
  }
  return null;
}

const roomName = (el, room) => el._plan.areas.find((a) => a.area_id === room.area_id)?.area_name || room.name || "a room";

const handle = (id) => `.o-opening[data-opening="${CSS.escape(id)}"]`;

/** Draw the opening as changed, and ask the page to keep it. */
function saveOpening(el, stored, changes, focus) {
  const isNew = stored.id === NEW;
  // A person's change makes a guessed door theirs, as the server will have it.
  el._openingDraft = { ...stored, ...changes, ...(stored.assumed ? { assumed: false } : {}) };
  el._opening = stored.id;
  el._note = "";
  el._focusAfter = focus ?? null;
  const seq = nextSave(el);
  (el._keptDoors ??= new Map()).set(stored.id, { seq, draft: el._openingDraft });
  el._renderDrawn();
  // Only what changed: the server keeps the rest as it is.
  const opening = isNew ? { ...changes } : { id: stored.id, ...changes };
  el.dispatchEvent(new CustomEvent("opening-save", { detail: { opening, seq }, bubbles: true, composed: true }));
}

function removeOpening(el, id) {
  // The opening is gone, so focus goes to the room it was in.
  const gone = el._plan.building.floors.flatMap((f) => f.openings || []).find((o) => o.id === id);
  el._focusAfter = gone ? `.room[data-room-id="${CSS.escape(gone.room_id)}"]` : null;
  el._opening = null;
  el._openingDraft = null;
  el._keptDoors?.delete(id);
  el._note = "";
  const seq = nextSave(el);
  el._renderDrawn();
  el.dispatchEvent(new CustomEvent("opening-delete", { detail: { opening_id: id, seq }, bubbles: true, composed: true }));
}

/** Put a new opening on the wall picked in the shape editor. */
function addOpening(el, kind) {
  const target = outlineTarget(el);
  const edge = el._outlineWall;
  if (!target || edge === null || !KINDS[kind]) return;
  const { room, points } = target;
  // One just added may not be in the stored plan yet.
  const [floor] = withDraft(el, [target.floor]);
  const reach = wallThickness(el._plan.building);
  const placed = placeOpenings(floor, reach);
  const next = points[(edge + 1) % points.length];
  const length = Math.hypot(next[0] - points[edge][0], next[1] - points[edge][1]);
  // A narrower one on a short wall, whole centimetres.
  const width = Math.min(KINDS[kind].width, Math.floor(length * 100 + 1e-6) / 100);
  const offset = freePlace({ ...room, points }, edge, width, placed, reach);
  if (offset === null) {
    el._note = "There's no room for it on this wall.";
    el._focusAfter = `.o-wall[data-wall="${edge}"]`;
    el._renderDrawn();
    return;
  }
  const { type, style } = KINDS[kind];
  el._outlineWall = null;
  const doorway = type === "door" ? { hinge: "left", swing: "in", leaves: 1 } : {};
  saveOpening(el, { id: NEW }, { room_id: room.id, edge, offset, width, type, style, contact: null, ...doorway }, handle(NEW));
}

const option = (value, label, chosen) => `<option value="${escape(value)}"${value === chosen ? " selected" : ""}>${escape(label)}</option>`;

const select = (name, label, options) => `<label>${label}<select name="${name}">${options}</select></label>`;

/** The buttons that put something on the wall picked. */
export const addButtons = () =>
  Object.entries(KINDS)
    .map(([kind, { label }]) => `<button type="button" class="plain" data-opening-add="${kind}">Add ${label.toLowerCase()}</button>`)
    .join("");

/** The picked opening's own bar, or "" when none is. */
export function openingBar(el) {
  const target = openingTarget(el);
  if (!target) return "";
  const { stored, placed, room, floor } = target;
  const beyond = floor.rooms.find((r) => r.id === placed.beyond);
  const kind = kindOf(stored);
  const waiting = stored.id === NEW;
  const { near, rest } = contactChoices(el._hass, room.area_id, stored.contact);
  const list = (items) => items.map((c) => option(c.id, c.name, stored.contact)).join("");
  const sensors =
    option("", "None", stored.contact ?? "") +
    (near.length ? `<optgroup label="${escape(roomName(el, room))}">${list(near)}</optgroup>` : "") +
    (rest.length ? `<optgroup label="${near.length ? "Elsewhere" : "Sensors"}">${list(rest)}</optgroup>` : "");
  // Hinge and swing are as seen from the room it belongs to.
  const doorway =
    kind === "door"
      ? select("leaves", "Doors", option("1", "Single", String(placed.leaves)) + option("2", "Double", String(placed.leaves))) +
        (placed.leaves === 1
          ? select("hinge", "Hinge", option("left", "Left", stored.hinge ?? "left") + option("right", "Right", stored.hinge ?? "left"))
          : "") +
        select("swing", "Opens", option("in", `Into ${roomName(el, room)}`, placed.swing) + option("out", beyond ? `Into ${roomName(el, beyond)}` : "Outwards", placed.swing))
      : "";
  const label = placed.assumed ? "Assumed door" : KINDS[kind].label;
  return `
      <div class="editor openings-editor" role="group" aria-label="${escape(`${label} in ${roomName(el, room)}`)}">
        <div class="what">${label}, ${escape(roomName(el, room))}
          <span class="hint">${placed.assumed ? "Assumed from your neighbour settings when the plan was made. " : ""}Drag it along its wall.</span></div>
        <fieldset${waiting ? " disabled" : ""}>
          ${placed.assumed ? `<button type="button" data-opening-action="keep">Keep this door</button>` : ""}
          ${select("kind", "Type", Object.entries(KINDS).map(([k, { label }]) => option(k, label, kind)).join(""))}
          <label>Width (m)<input name="opening-width" type="number" inputmode="decimal" min="0.3" max="20" step="0.01" value="${Number(stored.width).toFixed(2)}"></label>
          <button type="button" class="plain" data-opening-action="width">Set width</button>
          ${doorway}
          ${select("contact", "Sensor", sensors)}
          <button type="button" class="plain" data-opening-action="delete">Delete</button>
        </fieldset>
        <button type="button" class="plain" data-opening-action="close">Close</button>
      </div>`;
}

function applyWidth(el) {
  const target = openingTarget(el);
  if (!target) return;
  const raw = String(el.shadowRoot.querySelector('.editor input[name="opening-width"]')?.value ?? "").replace(",", ".");
  const width = raw.trim() ? Number(raw) : NaN;
  if (!(width >= 0.3 && width <= 20)) {
    el._note = "A width goes from 0.3 m to 20 m.";
    el._renderDrawn();
    return;
  }
  saveOpening(el, target.stored, { width }, '.editor input[name="opening-width"]');
}

function letGo(el) {
  el._opening = null;
  el._openingDraft = null;
}

function pick(el, id) {
  el._opening = id;
  el._outlineCorner = el._outlineWall = null;
  el._note = "";
  el._focusAfter = handle(id);
}

/** Pick an opening, then drag it along its wall. */
function onPointerDown(el, event) {
  const node = event.target.closest?.(".o-opening");
  if (!node) {
    // A press on the shape editor's own handles: it takes over.
    if (event.target.closest?.(".o-corner, .o-reach[data-corner], .o-wall")) letGo(el);
    return false;
  }
  if (event.button !== 0) return true;
  event.preventDefault();
  const id = node.dataset.opening;
  if (id === NEW) return true;
  const floorId = event.target.closest(".plan")?.dataset.floor;
  const start = metres(el, event, floorId);
  pick(el, id);
  const target = openingTarget(el);
  if (!start || !target) {
    el._renderDrawn();
    return true;
  }
  const { stored, placed } = target;
  let offset = placed.offset;
  // An earlier change still being saved, to go back to if this isn't a move.
  const held = el._openingDraft;
  const move = (e) => {
    const at = metres(el, e, floorId);
    if (!at) return;
    const by = (at[0] - start[0]) * placed.u[0] + (at[1] - start[1]) * placed.u[1];
    // Dragged off the wall, not along it: that isn't a move.
    if (offset === placed.offset && Math.abs(by) * PX_PER_M < 3) return;
    offset = slide(placed.length, placed.width, placed.offset + by, e.shiftKey ? FINE : GRID);
    el._openingDraft = { ...stored, offset };
    el._renderDrawn();
  };
  const cancel = () => {
    el._openingDraft = held;
  };
  const drop = () => {
    if (offset !== placed.offset) {
      saveOpening(el, stored, { offset }, handle(id));
    } else {
      el._openingDraft = held;
      el._focusAfter = handle(id);
      el._renderDrawn();
    }
  };
  dragging(el, event, { move, drop, cancel });
  // Shown as picked without a redraw: taking away what a finger is on, before
  // its touchstart, would leave the browser free to scroll instead.
  for (const other of el.shadowRoot.querySelectorAll(".o-opening.selected")) other.classList.remove("selected");
  node.classList.add("selected");
  return true;
}

function onClick(el, event) {
  const add = event.target.closest?.("[data-opening-add]");
  if (add) {
    addOpening(el, add.dataset.openingAdd);
    return true;
  }
  const action = event.target.closest?.("[data-opening-action]")?.dataset.openingAction;
  if (action) {
    if (action === "delete") removeOpening(el, el._opening);
    else if (action === "width") applyWidth(el);
    else if (action === "keep") {
      const target = openingTarget(el);
      if (target) saveOpening(el, target.stored, {}, handle(el._opening));
    }
    else {
      el._focusAfter = handle(el._opening);
      letGo(el);
      el._renderDrawn();
    }
    return true;
  }
  if (event.target.closest?.(".o-opening, .openings-editor")) return true;
  // A room picked instead: its shape is what's being edited now.
  if (el._opening !== null && event.target.closest?.(".room, [data-add-room]")) {
    letGo(el);
    el._renderDrawn();
  }
  return false;
}

/** A choice made in the bar's lists. */
function onChange(el, event) {
  const field = event.target.closest?.(".openings-editor select");
  const target = field && openingTarget(el);
  if (!target) return false;
  const { name, value } = field;
  const changes =
    name === "kind"
      ? { type: KINDS[value].type, style: KINDS[value].style }
      : name === "leaves"
        ? { leaves: Number(value) }
        : name === "contact"
          ? { contact: value || null }
          : { [name]: value };
  saveOpening(el, target.stored, changes, `.editor select[name="${name}"]`);
  return true;
}

function onKey(el, event) {
  if (event.target.closest?.(".openings-editor")) {
    if (event.key === "Enter" && event.target.matches("input")) {
      event.preventDefault();
      applyWidth(el);
    }
    return true;
  }
  const node = event.target.closest?.(".o-opening");
  if (!node) {
    // A key that picks or moves something else: that's what's edited now.
    if (event.key === "Escape" && el._opening !== null && isShown(el, openingTarget(el)?.floor.id)) {
      // Lets go of the opening first; the room, if picked, takes another.
      event.preventDefault();
      letGo(el);
      el._renderDrawn();
      return true;
    }
    const picks = event.key === "Enter" || event.key === " ";
    if ((picks && event.target.closest?.(".room")) || ((picks || event.key.startsWith("Arrow")) && event.target.closest?.(".o-wall, .o-corner, .o-reach[data-corner]"))) letGo(el);
    return false;
  }
  const id = node.dataset.opening;
  if (id === NEW) return true;
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    pick(el, id);
    el._renderDrawn();
  } else if (event.key === "Escape") {
    event.preventDefault();
    letGo(el);
    el._focusAfter = handle(id);
    el._renderDrawn();
  } else if (event.key === "Delete" || event.key === "Backspace") {
    event.preventDefault();
    removeOpening(el, id);
  } else {
    // Focused but not picked yet: an arrow key picks it too.
    const before = el._opening;
    el._opening = id;
    const target = openingTarget(el);
    const way = target ? alongWall(event.key, target.placed.u) : 0;
    if (!way) {
      el._opening = before;
      return true;
    }
    event.preventDefault();
    const { stored, placed } = target;
    const grid = event.shiftKey ? FINE : GRID;
    // No pull to the wall's middle: a key press must always move it.
    const offset = slide(placed.length, placed.width, placed.offset + way * grid, FINE);
    el._outlineCorner = el._outlineWall = null;
    if (offset === placed.offset) {
      el._focusAfter = handle(id);
      el._renderDrawn();
    } else saveOpening(el, stored, { offset }, handle(id));
  }
  return true;
}

/** A grab area over each opening, wider than the wall it's in. */
function handles(el, { floor, px, wall }) {
  const names = new Map(floor.rooms.map((r) => [r.id, r.name]));
  const pad = 0.12;
  const shapes = placeOpenings(floor, wall).map((o) => {
    const corner = (along, into) => px([o.c[0] + o.u[0] * along + o.n[0] * into, o.c[1] + o.u[1] * along + o.n[1] * into]).map((v) => v.toFixed(1)).join(",");
    const half = o.width / 2;
    const points = [corner(-half, pad), corner(half, pad), corner(half, -o.depth - pad), corner(-half, -o.depth - pad)];
    const label = `${o.assumed ? "Assumed door" : KINDS[kindOf(o)].label}, ${names.get(o.room_id)}, ${o.width.toFixed(2)} m wide`;
    return `<polygon class="o-opening${o.id === el._opening ? " selected" : ""}" data-opening="${escape(o.id)}" points="${points.join(" ")}"
          tabindex="0" role="button" aria-label="${escape(label)}"><title>${escape(label)}</title></polygon>
          <polygon class="o-opening o-reach" data-opening="${escape(o.id)}" points="${points.join(" ")}" aria-hidden="true"></polygon>`;
  });
  return `<g class="opening-edit">${shapes.join("")}</g>`;
}

const whileEditing = (handler) => (el, event) => Boolean(el._outlines) && handler(el, event);

export const openingEditLayer = {
  svg: (el, view) => (view.editing ? handles(el, view) : ""),
  click: whileEditing(onClick),
  change: whileEditing(onChange),
  key: whileEditing(onKey),
  pointerdown: whileEditing(onPointerDown),
};
