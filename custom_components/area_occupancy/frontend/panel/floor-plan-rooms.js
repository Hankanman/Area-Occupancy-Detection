// Which rooms are on the plan (#932): the room bar's Outdoor switch, rename
// and removal, and what can be added under the plan. A layer of the drawn
// plan (see DRAWN_LAYERS), on while it's edited. The logic is room-edit.js.

import { isShown } from "./floor-plan-floors.js";
import { keptFloors, nextSave, outlineTarget, saveRoom } from "./floor-plan-outline.js";
import { escape } from "./floor-plan-shared.js";
import { notOnPlan } from "./plan-geometry.js";
import { addArea, addNamed, defaultFloor, floorChoices, goesWith } from "./room-edit.js";

const areaOf = (el, room) => el._plan.areas.find((a) => a.area_id === room.area_id);

/** The selected room's own controls, for the shape editor's bar. */
export function roomControls(el) {
  const target = outlineTarget(el);
  if (!target) return "";
  const { floor, room } = target;
  const area = areaOf(el, room);
  const name = area?.area_name ?? room.name;
  if (el._removing === room.id) {
    const gone = goesWith(floor, room.id);
    return `<div class="room-controls confirm" role="alertdialog" aria-label="${escape(`Remove ${name} from the plan?`)}">
        <span>Remove ${escape(name)} from the plan? ${gone ? `${escape(gone)} will go with it.` : "It has no doors or windows."}${area ? " Area Occupancy still tracks the area." : ""}</span>
        <button type="button" data-room-action="remove">Remove</button>
        <button type="button" class="plain" data-room-action="keep">Keep</button>
      </div>`;
  }
  // An area's room takes the area's name; only a room of none has its own.
  const rename = room.area_id
    ? ""
    : `<label>Name<input name="room-name" type="text" maxlength="100" value="${escape(room.name)}"></label>
       <button type="button" class="plain" data-room-action="rename">Rename</button>`;
  return `<div class="room-controls">
      ${rename}
      <label class="check"><ha-switch name="outdoor"${room.outdoor ? " checked" : ""} aria-label="Outdoor"></ha-switch>Outdoor</label>
      <button type="button" class="plain" data-room-action="ask-remove">Remove from plan</button>
    </div>`;
}

const option = (choice, chosen) => `<option value="${escape(choice.id)}"${choice.id === chosen ? " selected" : ""}>${escape(choice.name)}</option>`;

/** The floor picked in one of the lists under the plan, while it's a choice. */
function chosen(value, choices) {
  return choices.some((c) => c.id === value) ? value : defaultFloor(choices);
}

/** Whether an add is on its way: the plan it was sent from is still drawn. */
const waiting = (el) => Boolean(el._addingTo) && el._addingTo === el._plan;

const chip = (area, held) =>
  `<button type="button" class="chip add" data-add-room="${escape(area.area_id)}"${held}><ha-icon icon="mdi:plus"></ha-icon><span>${escape(area.area_name)}</span></button>`;

/** What can be added, under the plan while it's edited. */
export function addSection(el) {
  const plan = el._plan;
  const missing = notOnPlan(plan.building, plan.areas);
  const others = plan.other_areas || [];
  const choices = floorChoices(plan);
  const row = (label, content) => (content ? `<div class="offplan"><span>${label}</span>${content}</div>` : "");
  const floorless = [...missing, ...others].some((a) => !a.floor_id);
  const held = waiting(el) ? ` aria-disabled="true"` : "";
  const chips = (areas) => areas.map((a) => chip(a, held)).join("");
  const select = (name, value, label) =>
    `<select name="${name}" aria-label="${label}">${choices.map((c) => option(c, chosen(value, choices))).join("")}</select>`;
  return `<div class="add-rooms" role="group" aria-label="Add to the plan">
      ${row("Add to the plan:", chips(missing))}
      ${row("Other areas:", chips(others))}
      ${floorless ? row("Areas with no floor go on", select("area-floor", el._areaFloor, "Floor for areas with no floor")) : ""}
      ${row(
        "Another room:",
        `<input name="add-name" type="text" maxlength="100" placeholder="Name" aria-label="Name of the new room" value="${escape(el._addName ?? "")}">
         ${select("add-floor", el._addFloor ?? el._floor, "Floor for the new room")}
         <button type="button" class="chip add" data-add-named${held}><ha-icon icon="mdi:plus"></ha-icon><span>Add room</span></button>`
      )}
    </div>`;
}

/**
 * Ask the page to add a room, and pick it once it's on the plan. One at a
 * time: the next would be placed without knowing of this one.
 */
function send(el, fields, focus) {
  el._note = "";
  el._selectAfter = null;
  el._addingTo = el._plan;
  el._focusAfter = focus;
  nextSave(el);
  el.dispatchEvent(new CustomEvent("outline-save", { detail: { ...fields, seq: el._saveSeq }, bubbles: true, composed: true }));
  el._renderDrawn();
}

/** The plan with its rooms where they've just been put, so a new one clears them. */
const asKept = (el) => ({ ...el._plan, building: { ...el._plan.building, floors: keptFloors(el) } });

function add(el, areaId) {
  if (waiting(el)) return;
  const plan = el._plan;
  const area = [...plan.areas, ...(plan.other_areas || [])].find((a) => a.area_id === areaId);
  if (area) send(el, addArea(asKept(el), area, chosen(el._areaFloor, floorChoices(plan))), `[data-add-room="${CSS.escape(areaId)}"]`);
}

function addByName(el) {
  if (waiting(el)) return;
  const typed = el.shadowRoot.querySelector('input[name="add-name"]')?.value ?? el._addName;
  const fields = addNamed(asKept(el), typed, chosen(el._addFloor ?? el._floor, floorChoices(el._plan)));
  if (!fields) {
    el._note = "Give the new room a name.";
    el._focusAfter = 'input[name="add-name"]';
    el._renderDrawn();
    return;
  }
  el._addName = "";
  const input = el.shadowRoot.querySelector('input[name="add-name"]');
  if (input) input.value = "";
  send(el, fields, "[data-add-named]");
}

function rename(el) {
  const target = outlineTarget(el);
  if (!target) return;
  const name = String(el.shadowRoot.querySelector('input[name="room-name"]')?.value ?? "").trim();
  if (!name) {
    el._note = "A room needs a name.";
    el._focusAfter = 'input[name="room-name"]';
    el._renderDrawn();
    return;
  }
  if (name !== target.room.name) saveRoom(el, target.points, { name, focus: 'input[name="room-name"]' });
}

function remove(el) {
  const id = el._removing;
  if (!id) return;
  el._kept?.delete(id);
  el._removing = el._outlineRoom = el._outlinePoints = null;
  el._outlineCorner = el._outlineWall = el._opening = el._openingDraft = null;
  el._note = "";
  // Its own buttons go with it: the bar it was in takes the focus.
  el._focusAfter = ".editor";
  nextSave(el);
  el._renderDrawn();
  el.dispatchEvent(new CustomEvent("room-delete", { detail: { room_id: id, seq: el._saveSeq }, bubbles: true, composed: true }));
}

function ask(el, asking) {
  el._removing = asking ? el._outlineRoom : null;
  // The safe answer has the focus, and what asked gets it back.
  el._focusAfter = `[data-room-action="${asking ? "keep" : "ask-remove"}"]`;
  el._renderDrawn();
}

function onClick(el, event) {
  const area = event.target.closest?.("[data-add-room]");
  if (area) {
    add(el, area.dataset.addRoom);
    return true;
  }
  if (event.target.closest?.("[data-add-named]")) {
    addByName(el);
    return true;
  }
  const action = event.target.closest?.("[data-room-action]")?.dataset.roomAction;
  if (action === "ask-remove" || action === "keep") ask(el, action === "ask-remove");
  else if (action === "remove") remove(el);
  else if (action === "rename") rename(el);
  else return Boolean(event.target.closest?.(".add-rooms, .room-controls"));
  return true;
}

/** The switch turned, or a floor picked. True when one of this layer's. */
function onChange(el, event) {
  const field = event.target.closest?.('[name="outdoor"], [name="area-floor"], [name="add-floor"], [name="room-name"]');
  if (!field) return false;
  const name = field.getAttribute("name");
  if (name === "area-floor") el._areaFloor = field.value;
  else if (name === "add-floor") el._addFloor = field.value;
  else if (name === "outdoor") {
    const target = outlineTarget(el);
    if (target) saveRoom(el, target.points, { outdoor: Boolean(field.checked), focus: '[name="outdoor"]' });
  }
  return true;
}

/** The new room's name, kept as typed: the card can be replaced at any time. */
function onInput(el, event) {
  const field = event.target.closest?.('[name="add-name"]');
  if (!field) return false;
  el._addName = field.value;
  return true;
}

function onKey(el, event) {
  if (el._cancelDrag) return false;
  const asked = el._removing && keptFloors(el).find((f) => f.rooms?.some((r) => r.id === el._removing));
  if (event.key === "Escape" && el._removing && isShown(el, asked?.id)) {
    event.preventDefault();
    ask(el, false);
    return true;
  }
  if (!event.target.closest?.(".add-rooms, .room-controls")) return false;
  if (event.key === "Enter" && event.target.matches?.('input[name="add-name"]')) {
    event.preventDefault();
    addByName(el);
  } else if (event.key === "Enter" && event.target.matches?.('input[name="room-name"]')) {
    event.preventDefault();
    rename(el);
  }
  return true;
}

const whileEditing = (handler) => (el, event) => Boolean(el._outlines) && handler(el, event);

export const roomEditLayer = {
  click: whileEditing(onClick),
  change: whileEditing(onChange),
  input: whileEditing(onInput),
  key: whileEditing(onKey),
};
