// A picture of the real plan under a floor (#941), to draw the rooms over:
// two layers of the drawn plan (see DRAWN_LAYERS). `pictureLayer`, at the
// bottom, draws it; `pictureEditLayer`, on top, is its controls while the plan
// is edited. The sums are picture-geometry.js.
//
// The editor's state is el._pic: `open` (the floor whose controls show),
// `mode` ("move", "scale" or "straighten"), `points` picked on the picture (in
// its pixels), `of` (the picture they were picked on), `asking` (before
// removing), `draft` (changes on their way), `next` (focus owed once an upload
// shows) and `scaled` (the floor whose scale was just set).

import { isShown } from "./floor-plan-floors.js";
import { dragging, keptFloors, metres, nextSave } from "./floor-plan-outline.js";
import { PX_PER_M, escape } from "./floor-plan-shared.js";
import { drawnBy } from "./plan-geometry.js";
import { corners, rotatedTo, scaledTo, startingPlace, straightened, toPicture, toPlan } from "./picture-geometry.js";
import { floorChoices, planFloor } from "./room-edit.js";

const DOMAIN = "area_occupancy";
// A picture is shrunk to this before it's sent: plenty to trace from, and
// quick to draw.
const MAX_SIDE = 4096;
const MAX_BYTES = 10 * 1024 * 1024;
// A scale making a picture wider or deeper than this is a slip.
const MAX_METRES = 500;
const TYPES = ["image/png", "image/jpeg", "image/webp"];

/**
 * Each picture's signed address and size, by media_content_id. An address is
 * good for a day, so it's asked for again well before; a failure sooner.
 */
const loaded = new Map();
/** Floors with an upload on its way: the element and its controls can be replaced meanwhile. */
const uploading = new Set();
const FRESH_MS = 20 * 3600 * 1000;
const RETRY_MS = 30000;

function load(el, id) {
  let entry = loaded.get(id);
  if (!entry) loaded.set(id, (entry = { waiting: new Set() }));
  const age = Date.now() - (entry.at ?? -Infinity);
  if (entry.pending) entry.waiting.add(el);
  if (entry.pending || age < (entry.failed ? RETRY_MS : FRESH_MS)) return;
  entry.pending = true;
  entry.waiting.add(el);
  const done = (fields) => {
    Object.assign(entry, fields, { pending: false, at: Date.now() });
    for (const waiting of entry.waiting) {
      if (waiting.isConnected && !waiting._dragging) waiting._renderDrawn();
    }
    entry.waiting.clear();
  };
  el._hass
    .callWS({ type: "media_source/resolve_media", media_content_id: id })
    .then(({ url }) => {
      const src = el._hass.hassUrl ? el._hass.hassUrl(url) : url;
      const image = new Image();
      image.onload = () => done({ url: src, width: image.naturalWidth, height: image.naturalHeight, failed: false });
      image.onerror = () => done({ failed: true });
      image.src = src;
    })
    .catch(() => done({ failed: true }));
}

/** A floor's picture as stored, with changes on their way; or null. */
function pictureOf(el, floorId) {
  const floor = (el._plan?.building?.floors || []).find((f) => f.id === floorId);
  if (!floor?.plan_image) return null;
  const draft = el._pic?.draft?.floor === floorId ? el._pic.draft.changes : {};
  return { ...floor.plan_image, ...draft };
}

const sizeOf = (picture) => (loaded.get(picture?.media_content_id)?.width ? loaded.get(picture.media_content_id) : null);

const editable = (el) => el._outlines && !drawnBy(el._plan);
const openOn = (el, floorId) => editable(el) && el._pic?.open === floorId;

/** The image element of each floor, kept across redraws so it isn't reloaded. */
function place(el, slot) {
  const floorId = slot.dataset.picture;
  const picture = pictureOf(el, floorId);
  const size = sizeOf(picture);
  const origin = el._frames[floorId];
  if (!size || !origin) return;
  el._images ??= new Map();
  let image = el._images.get(floorId);
  if (!image) {
    image = document.createElementNS("http://www.w3.org/2000/svg", "image");
    image.setAttribute("preserveAspectRatio", "none");
    el._images.set(floorId, image);
  }
  if (image.getAttribute("href") !== size.url) image.setAttribute("href", size.url);
  image.setAttribute("width", size.width);
  image.setAttribute("height", size.height);
  image.setAttribute("opacity", picture.opacity);
  image.setAttribute("transform", transform(picture, origin));
  slot.append(image);
}

const transform = (picture, origin) =>
  `translate(${(picture.x - origin.x) * PX_PER_M} ${(picture.z - origin.z) * PX_PER_M}) rotate(${picture.rotation}) scale(${picture.scale * PX_PER_M})`;

export const pictureLayer = {
  svg(el, { floor, origin }) {
    const picture = pictureOf(el, floor.id);
    if (!picture || picture.hidden) return "";
    // Its own viewport, so a picture bigger than the frame is cut off there.
    return `<svg class="picture" width="${origin.width}" height="${origin.height}" overflow="hidden"><g data-picture="${escape(floor.id)}"></g></svg>`;
  },
  update(el) {
    for (const slot of el.shadowRoot.querySelectorAll("[data-picture]")) place(el, slot);
  },
  states(el) {
    if (!el._hass) return;
    for (const floor of el._plan?.building?.floors || []) {
      if (floor.plan_image) load(el, floor.plan_image.media_content_id);
    }
    pictureLayer.update(el);
  },
};

// --- The controls ---

/** A control's marker: focus goes back to it after a redraw. */
const key = (floorId, name) => `data-pic="${name}" data-floor-id="${escape(floorId)}"`;
const selector = (floorId, name) => `[data-pic="${name}"][data-floor-id="${CSS.escape(floorId)}"]`;

/** Over the plan while a picture is moved or points are picked on it. */
function handles(el, floorId, px) {
  const picture = pictureOf(el, floorId);
  const size = sizeOf(picture);
  const { mode, points = [] } = el._pic ?? {};
  if (!openOn(el, floorId) || !mode || !size || picture.hidden || uploading.has(floorId)) return "";
  const shape = corners(picture, size.width, size.height)
    .map((p) => px(p).join(","))
    .join(" ");
  const label =
    mode === "move"
      ? "The picture. Arrow keys move it, Shift for finer steps."
      : "The picture. Press Enter to add a point, then move it with the arrow keys.";
  const marks = mode === "move" ? [] : points.map((p) => px(toPlan(picture, p)));
  return `<g class="picture-edit">
      <polygon class="o-picture ${mode === "move" ? "moving" : "picking"}" points="${shape}" tabindex="0" role="button" aria-label="${label}" ${key(floorId, "picture")}></polygon>
      ${marks.length === 2 ? `<line class="o-span" x1="${marks[0][0]}" y1="${marks[0][1]}" x2="${marks[1][0]}" y2="${marks[1][1]}"></line>` : ""}
      ${marks
        .map(
          ([x, y], i) => `<g class="o-point" data-point="${i}" tabindex="0" role="button"
          aria-label="Point ${i + 1}. Arrow keys move it, Shift for finer steps." ${key(floorId, `point-${i}`)}>
          <circle class="o-grab" cx="${x}" cy="${y}" r="1"></circle><circle class="o-dot" cx="${x}" cy="${y}" r="9"></circle></g>
        <text class="o-name" x="${x}" y="${y - 16}">${"AB"[i]}</text>`
        )
        .join("")}
    </g>`;
}

const button = (floorId, action, label, plain = true, more = "") =>
  `<button type="button"${plain ? ' class="plain"' : ""} data-pic-action="${action}" ${key(floorId, action)}${more}>${label}</button>`;

const fileInput = (floorId, label) =>
  `<label>${label}<input type="file" name="picture-file" accept="${TYPES.join(",")}" ${key(floorId, "file")}></label>`;

const panel = (floorId, floorName, title, hint, rest) =>
  `<div class="editor picture-panel" role="group" tabindex="-1" aria-label="${escape(`Picture under ${floorName || "the plan"}`)}" ${key(floorId, "panel")}>
      <div class="what">${title}<span class="hint">${hint}</span></div>${rest}</div>`;

/** The open floor's controls, between its name and its plan. */
export function controls(el, floor) {
  if (!openOn(el, floor.id)) return "";
  const id = floor.id;
  const picture = pictureOf(el, id);
  // Replaced by someone else: what was picked belongs to the old one.
  if (el._pic.of && picture && el._pic.of !== picture.media_content_id) Object.assign(el._pic, { of: null, mode: null, points: [] });
  const { mode, points = [], asking } = el._pic;
  // A refusal is said here too: the note over the plan can be out of sight.
  const refused = el._note ? `<div class="picture-note">${escape(el._note)}</div>` : "";
  const make = (title, hint, rest) => panel(id, floor.name, title, hint, `${rest}${refused}`);
  if (uploading.has(id)) return make("Picture", "Uploading…", "");
  if (!picture) {
    return make(
      "Picture of your plan",
      "A photo, scan or screenshot, to draw the rooms over (PNG, JPEG or WebP). For a PDF, take a screenshot of the page. Every signed-in user can see it in Home Assistant's media library.",
      `${fileInput(id, "Choose a picture")}${button(id, "toggle", "Close")}`
    );
  }
  const entry = loaded.get(picture.media_content_id);
  const size = sizeOf(picture);
  if (asking) {
    const file = picture.media_content_id.replace("media-source://media_source/", "");
    return make(
      "Remove the picture from the plan?",
      picture.owned
        ? `Its file (${escape(file)}) is deleted from the media library too.`
        : `Its file (${escape(file)}) stays in the media library.`,
      `${button(id, "remove", "Remove", false)}${button(id, "keep", "Keep")}`
    );
  }
  if (mode === "move") {
    return make("Move the picture", "Drag it, or focus it and use the arrow keys (Shift for finer steps).", button(id, "cancel", "Done", false));
  }
  if (mode === "scale" || mode === "straighten") {
    const scaling = mode === "scale";
    // A point is picked by pressing the plan, under these controls: they are
    // the same height at every step, or the plan would move between presses.
    // So each step's words hold their place, and what can't be done yet is
    // there but off.
    const steps = [
      `Press one end of a wall${scaling ? " you've measured" : ""} on the picture.`,
      "Press the other end on the picture.",
      scaling ? "Type the length between A and B. Drag a point to adjust it, or focus it and use the arrow keys." : "Say which way the line from A to B should run.",
    ];
    const next = `<span class="steps">${steps.map((s, i) => `<span${i === points.length ? "" : ' class="other" aria-hidden="true"'}>${s}</span>`).join("")}</span>`;
    const off = points.length < 2 ? " disabled" : "";
    const act = scaling
      ? `<label>Length (m)<input name="picture-length" type="text" inputmode="decimal" autocomplete="off" ${key(id, "length")}${off}></label>${button(id, "apply", "Set scale", false, off)}`
      : `${button(id, "level", "Make level", false, off)}${button(id, "upright", "Make upright", false, off)}`;
    return make(scaling ? "Set the scale" : "Straighten", next, `${act}${button(id, "cancel", "Cancel")}`);
  }
  const hint = entry?.failed && !size
    ? "The picture couldn't be loaded. Replace it, or remove it."
    : size
      ? `${(size.width * picture.scale).toFixed(2)} × ${(size.height * picture.scale).toFixed(2)} m on the plan. Set its scale from a wall you've measured, then draw the rooms over it.`
      : "Loading…";
  const tools =
    size && !picture.hidden
      ? `${button(id, "scale", "Set scale", false)}${button(id, "straighten", "Straighten")}${button(id, "move", "Move")}
      <label>Rotation (°)<input name="picture-rotation" type="text" inputmode="decimal" autocomplete="off" value="${Number(picture.rotation.toFixed(2))}" ${key(id, "rotation")}></label>
      <label>Opacity<input name="picture-opacity" type="range" min="0.05" max="1" step="0.05" value="${picture.opacity}" ${key(id, "opacity")}></label>`
      : "";
  return make(
    "Picture",
    el._pic.scaled === id && size ? "Scale set. Next, choose Move and line its walls up with your rooms." : hint,
    `${tools}<label class="check"><input name="picture-hidden" type="checkbox"${picture.hidden ? " checked" : ""} ${key(id, "hidden")}>Hide</label>
      ${fileInput(id, "Replace")}${button(id, "ask", "Remove…")}${button(id, "toggle", "Close")}`
  );
}

/**
 * The floors with no frame on the plan, having no room yet: {id, name}. A
 * picture can go under one all the same, to trace its first rooms from.
 */
function bareFloors(el, drawn) {
  const { building } = el._plan;
  const ha = Object.values(el._hass?.floors || {});
  // The floor for areas on none is only for a home with no floors at all.
  const floors = floorChoices(el._plan).filter((f) => f.planned || !(ha.length && f.id === "aod-home"));
  for (const { floor_id: id, name } of ha) {
    if (!planFloor(building, id) && !floors.some((f) => f.id === id)) floors.push({ id, name });
  }
  const shown = new Set(drawn.map((f) => f.id));
  return floors.filter((f) => !shown.has(planFloor(building, f.id)?.id ?? f.id));
}

/** A button for each floor with no room, and the picked one's controls. */
function bare(el, drawn) {
  if (!editable(el)) return "";
  const floors = bareFloors(el, drawn);
  if (!floors.length) return "";
  const open = floors.find((f) => f.id === el._pic?.open);
  const chips = floors
    .map(
      (f) =>
        `<button type="button" class="chip" data-pic-action="toggle" ${key(f.id, "toggle")} aria-expanded="${f === open}"><span>${escape(f.name)}</span></button>`
    )
    .join("");
  return `<div class="offplan bare-floors"><span>Trace a picture under a floor with no rooms:</span>${chips}</div>${open ? controls(el, open) : ""}`;
}

/** Redraw, with focus on one of the open floor's controls. */
function redraw(el, focus) {
  if (focus) el._focusAfter = selector(el._pic.open, focus);
  el._renderDrawn();
}

const send = (el, run) => {
  el._note = "";
  el.dispatchEvent(new CustomEvent("picture-change", { detail: { send: run, seq: nextSave(el) }, bubbles: true, composed: true }));
};

/**
 * Draw the picture as changed, and ask the page to keep it. It names the
 * picture it was made on, so one replaced meanwhile isn't changed.
 */
function save(el, floorId, changes, focus, of = pictureOf(el, floorId)?.media_content_id) {
  const before = el._pic?.draft?.floor === floorId ? el._pic.draft.changes : {};
  el._pic.draft = { floor: floorId, changes: { ...before, ...changes } };
  const hass = el._hass;
  send(el, () => hass.callWS({ type: `${DOMAIN}/floor_plan/set_image`, floor_id: floorId, media_content_id: of, ...changes }));
  redraw(el, focus);
}

/** How the picture lies, after one of the sums, as set_image takes it. */
function lying(picture) {
  const round = (v, to) => Math.round(v * to) / to;
  return { x: round(picture.x, 1000), z: round(picture.z, 1000), scale: round(picture.scale, 1e9), rotation: round(picture.rotation, 1000) % 360 };
}

function refuse(el, note, focus) {
  el._note = note;
  redraw(el, focus);
}

/** Whether a pointer is down somewhere on the page. */
let pressed = false;
for (const [type, down] of [["pointerdown", true], ["pointerup", false], ["pointercancel", false]]) {
  globalThis.addEventListener?.(type, () => (pressed = down), true);
}

/**
 * Run after the click or Tab that left a box has done its work: redrawing
 * on the way would replace what it was aimed at.
 */
function afterPress(run) {
  if (!pressed) return void setTimeout(run);
  const done = () => {
    globalThis.removeEventListener("pointerup", done, true);
    globalThis.removeEventListener("pointercancel", done, true);
    setTimeout(run);
  };
  globalThis.addEventListener("pointerup", done, true);
  globalThis.addEventListener("pointercancel", done, true);
}

/** The typed length, between the two points. */
function applyScale(el) {
  const floorId = el._pic.open;
  const [a, b] = el._pic.points || [];
  const input = el.shadowRoot.querySelector('input[name="picture-length"]');
  const raw = String(input?.value ?? "").replace(",", ".");
  const length = raw.trim() ? Number(raw) : NaN;
  if (!(length >= 0.1 && length <= 1000)) return refuse(el, "A length goes from 0.1 m to 1000 m.", "length");
  const picture = pictureOf(el, floorId);
  const size = sizeOf(picture);
  const scaled = a && b ? scaledTo(picture, a, b, length) : null;
  const vast = scaled && size && Math.max(size.width, size.height) * scaled.scale > MAX_METRES;
  if (!scaled || vast || scaled.scale > 1 || scaled.scale < 1e-5 || Math.abs(scaled.x) > 1000 || Math.abs(scaled.z) > 1000) {
    return refuse(el, "Those points are too close together for that length. Pick them further apart.", "length");
  }
  el._pic.mode = null;
  el._pic.points = [];
  // Used up: a redraw keeps what's still being typed, and focus with it.
  if (input) input.value = "";
  el._pic.scaled = floorId;
  save(el, floorId, lying(scaled), "move", el._pic.of);
}

function applyStraighten(el, upright) {
  const floorId = el._pic.open;
  const [a, b] = el._pic.points || [];
  if (!a || !b) return;
  const turned = straightened(pictureOf(el, floorId), a, b, upright);
  el._pic.mode = null;
  el._pic.points = [];
  save(el, floorId, lying(turned), "straighten", el._pic.of);
}

/**
 * Shrink a chosen file and draw it afresh: that applies a photo's own turn
 * and drops what else it says, such as where it was taken.
 */
async function prepare(file) {
  if (file.type === "application/pdf") throw new Error("A PDF can't be used as it is: take a screenshot of the page and choose that.");
  if (!TYPES.includes(file.type)) throw new Error("Only PNG, JPEG and WebP pictures can be used.");
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw new Error("That file couldn't be read as a picture.");
  }
  const shrink = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * shrink));
  canvas.height = Math.max(1, Math.round(bitmap.height * shrink));
  const context = canvas.getContext("2d");
  // A drawing on nothing would be black lines on a dark theme.
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const encode = (type) => new Promise((done) => canvas.toBlob(done, type, 0.9));
  let blob = await encode(file.type);
  if (blob && blob.size > MAX_BYTES) blob = await encode("image/jpeg");
  if (!blob || blob.size > MAX_BYTES) throw new Error("That picture is too big, even shrunk.");
  return { blob, width: canvas.width, height: canvas.height };
}

async function upload(el, floorId, file) {
  const floor = keptFloors(el).find((f) => f.id === floorId);
  const points = (floor?.rooms || []).flatMap((r) => r.points);
  const hass = el._hass;
  uploading.add(floorId);
  Object.assign(el._pic, { of: null, mode: null, points: [], scaled: null });
  const run = async () => {
    const { blob, width, height } = await prepare(file);
    const query = new URLSearchParams({ floor_id: floorId, ...startingPlace(points, Math.max(width, height)) });
    let reply;
    try {
      reply = await hass.fetchWithAuth(`/api/${DOMAIN}/floor_plan/image?${query}`, { method: "POST", body: blob });
    } catch {
      throw new Error("Couldn't reach Home Assistant, so the picture wasn't uploaded. Check your connection and try again.");
    }
    if (!reply.ok) {
      const body = await reply.json().catch(() => ({}));
      throw new Error(body.message || `The upload failed (${reply.status}).`);
    }
  };
  send(el, () =>
    run().then(
      () => {
        uploading.delete(floorId);
        el._pic.next = floorId;
      },
      (error) => {
        uploading.delete(floorId);
        el._focusAfter = selector(floorId, "file");
        throw error;
      }
    )
  );
  redraw(el, "panel");
}

/** A point at a place on the plan, the first two there are. */
function addPoint(el, at) {
  const points = el._pic.points || [];
  if (points.length >= 2) return;
  el._pic.points = [...points, toPicture(pictureOf(el, el._pic.open), at)];
  redraw(el, el._pic.points.length === 2 && el._pic.mode === "scale" ? "length" : "picture");
}

function onClick(el, event) {
  const picking = event.target.closest?.(".o-picture.picking");
  if (picking) {
    // A key press makes no click on an SVG shape: this is a pointer's.
    const at = metres(el, event, el._pic.open);
    if (at) addPoint(el, at);
    return true;
  }
  const node = event.target.closest?.("[data-pic-action]");
  if (!node) return Boolean(event.target.closest?.(".picture-panel, .picture-edit"));
  const { picAction: action, floorId } = node.dataset;
  const picture = pictureOf(el, floorId);
  if (action === "toggle") {
    const open = el._pic.open === floorId ? null : floorId;
    el._pic = { open };
    el._outlineRoom = el._outlineCorner = el._outlineWall = el._opening = null;
    el._note = "";
    el._focusAfter = `[data-pic-action="toggle"][data-floor-id="${CSS.escape(floorId)}"]`;
    el._renderDrawn();
  } else if (action === "scale" || action === "straighten" || action === "move") {
    Object.assign(el._pic, { mode: action, points: [], of: picture?.media_content_id, scaled: null });
    el._outlineRoom = el._outlineCorner = el._outlineWall = el._opening = null;
    el._note = "";
    redraw(el, "picture");
  } else if (action === "cancel") {
    const was = el._pic.mode;
    Object.assign(el._pic, { mode: null, points: [] });
    el._note = "";
    redraw(el, was);
  } else if (action === "apply") applyScale(el);
  else if (action === "level" || action === "upright") applyStraighten(el, action === "upright");
  else if (action === "ask" || action === "keep") {
    el._pic.asking = action === "ask";
    redraw(el, action === "ask" ? "keep" : "ask");
  } else if (action === "remove" && picture) {
    el._pic.asking = false;
    const hass = el._hass;
    send(el, () => hass.callWS({ type: `${DOMAIN}/floor_plan/remove_image`, floor_id: floorId, media_content_id: picture.media_content_id }));
    redraw(el, "toggle");
  }
  return true;
}

function onChange(el, event) {
  const input = event.target.closest?.(".picture-panel input");
  if (!input) return false;
  const floorId = input.dataset.floorId;
  const picture = pictureOf(el, floorId);
  if (input.name === "picture-file") {
    const file = input.files?.[0];
    if (file) upload(el, floorId, file);
  } else if (input.name === "picture-opacity") {
    save(el, floorId, { opacity: Number(input.value) }, "opacity");
  } else if (input.name === "picture-hidden") {
    save(el, floorId, { hidden: input.checked }, "hidden");
  } else if (input.name === "picture-rotation") {
    const size = sizeOf(picture);
    const typed = input.value.trim();
    const degrees = Number(typed.replace(",", "."));
    if (!size) return true;
    // Read: a redraw on the way mustn't keep it as still being typed.
    input.value = input.defaultValue;
    afterPress(() => {
      if (!typed || !Number.isFinite(degrees)) return refuse(el, "Type the rotation in degrees.");
      // About its middle, so it turns where it is.
      save(el, floorId, lying(rotatedTo(picture, degrees, [size.width / 2, size.height / 2])), null, picture.media_content_id);
    });
  }
  return true;
}

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

function onKey(el, event) {
  const inside = event.target.closest?.(".picture-panel, .picture-edit");
  // A floor with no rooms has its controls under all the floors, always in view.
  const inView = () => isShown(el, el._pic.open) || !el._floors?.some((f) => f.id === el._pic.open);
  if (event.key === "Escape" && el._pic?.open && inView() && (inside || el._pic.mode)) {
    event.preventDefault();
    const was = el._pic.asking ? "ask" : el._pic.mode;
    const floorId = el._pic.open;
    if (was) Object.assign(el._pic, { mode: null, points: [], asking: false });
    else {
      el._pic = {};
      el._focusAfter = `[data-pic-action="toggle"][data-floor-id="${CSS.escape(floorId)}"]`;
    }
    el._note = "";
    if (was) redraw(el, was);
    else el._renderDrawn();
    return true;
  }
  if (!inside) return false;
  const press = event.key === "Enter" || event.key === " ";
  if (event.key === "Enter" && event.target.matches?.('input[name="picture-length"]')) {
    event.preventDefault();
    applyScale(el);
    return true;
  }
  const floorId = el._pic.open;
  const picture = pictureOf(el, floorId);
  const size = sizeOf(picture);
  if (!size) return true;
  if (press && event.target.closest(".o-picture.picking")) {
    event.preventDefault();
    const taken = (el._pic.points || []).length;
    addPoint(el, toPlan(picture, [(size.width * (taken + 1)) / 3, size.height / 2]));
    if (el._pic.points.length > taken) redraw(el, `point-${taken}`);
    return true;
  }
  const way = ARROWS[event.key];
  const point = event.target.closest(".o-point");
  if (way && point) {
    event.preventDefault();
    // Four pixels on screen, or one with Shift.
    const zoom = Number(point.closest(".plan")?.dataset.scale) || 1;
    const step = (event.shiftKey ? 1 : 4) / zoom / PX_PER_M;
    const i = Number(point.dataset.point);
    const [x, z] = toPlan(picture, el._pic.points[i]);
    el._pic.points[i] = toPicture(picture, [x + way[0] * step, z + way[1] * step]);
    redraw(el, `point-${i}`);
  } else if (way && event.target.closest(".o-picture.moving")) {
    event.preventDefault();
    const step = event.shiftKey ? 0.01 : 0.05;
    save(el, floorId, lying({ ...picture, x: picture.x + way[0] * step, z: picture.z + way[1] * step }), "picture");
  }
  return true;
}

/**
 * Drag a point, or the whole picture. Only what's dragged is changed until
 * it's let go: redrawing would take the element from under a finger.
 */
function onPointerDown(el, event) {
  const point = event.target.closest?.(".o-point");
  const moving = event.target.closest?.(".o-picture.moving");
  if (!point && !moving) {
    // Picking: the press is left to scroll, and its click adds the point.
    return Boolean(event.target.closest?.(".picture-edit, .picture-panel"));
  }
  if (event.button !== 0) return true;
  event.preventDefault();
  const floorId = el._pic.open;
  const picture = pictureOf(el, floorId);
  const start = metres(el, event, floorId);
  if (!start || !picture) return true;
  const i = point ? Number(point.dataset.point) : null;
  const held = point ? toPlan(picture, el._pic.points[i]) : [picture.x, picture.z];
  const svg = event.target.closest("svg.drawn");
  let by = [0, 0];
  dragging(el, event, {
    move(e) {
      const to = metres(el, e, floorId);
      if (!to) return;
      by = [to[0] - start[0], to[1] - start[1]];
      const [dx, dy] = [by[0] * PX_PER_M, by[1] * PX_PER_M];
      if (point) {
        point.setAttribute("transform", `translate(${dx} ${dy})`);
        return;
      }
      moving.setAttribute("transform", `translate(${dx} ${dy})`);
      const image = svg?.querySelector("[data-picture] image");
      const origin = el._frames[floorId];
      image?.setAttribute("transform", transform({ ...picture, x: picture.x + by[0], z: picture.z + by[1] }, origin));
    },
    cancel() {},
    drop() {
      const to = [held[0] + by[0], held[1] + by[1]];
      if (point) {
        el._pic.points[i] = toPicture(picture, to);
        redraw(el, `point-${i}`);
      } else if (Math.hypot(...by) * PX_PER_M >= 1) {
        save(el, floorId, lying({ ...picture, x: to[0], z: to[1] }), "picture");
      } else redraw(el, "picture");
    },
  });
  return true;
}

const whileEditing = (handler) => (el, event) => editable(el) && handler(el, event);

export const pictureEditLayer = {
  /**
   * What the floor's frame must take in besides its rooms: the whole picture
   * while the plan is edited, so all of it can be traced, or when there are
   * no rooms to frame. Outside the editor it is cut off at the rooms.
   */
  points(el, floor) {
    const picture = pictureOf(el, floor.id);
    const bare = !floor.rooms.length;
    // In the frame in every mode it's shown in, so no mode changes the frame.
    if (!bare && !(picture && !picture.hidden)) return [];
    const size = sizeOf(picture);
    if (size) return corners(picture, size.width, size.height);
    return bare && picture ? [[picture.x, picture.z], [picture.x + 5, picture.z + 5]] : [];
  },
  /** Where focus goes next: after an upload, on to setting the scale. */
  focus(el) {
    const floorId = el._pic?.next;
    if (!floorId) return null;
    const active = el.shadowRoot.activeElement;
    // Moved elsewhere meanwhile: leave it there.
    const stayed = !active || active.dataset?.pic === "panel";
    if (stayed && openOn(el, floorId)) {
      if (!sizeOf(pictureOf(el, floorId))) return null;
      el._pic.next = null;
      return selector(floorId, "scale");
    }
    el._pic.next = null;
    return null;
  },
  svg: (el, { floor, px, editing }) => (editing ? handles(el, floor.id, px) : ""),
  title(el, floor) {
    if (!editable(el)) return "";
    return `<button type="button" class="floor-action" data-pic-action="toggle" data-pic="toggle" data-floor-id="${escape(floor.id)}" aria-expanded="${el._pic?.open === floor.id}">Picture</button>`;
  },
  above: controls,
  foot: bare,
  click: whileEditing(onClick),
  change: whileEditing(onChange),
  key: whileEditing(onKey),
  pointerdown: whileEditing(onPointerDown),
};
