// The Occupancy page's floor plan: a sketch of the home, one floor at a time
// (floor-plan-floors.js).
//
// Where the rooms go is floor-layout.js: from each area's purpose and
// neighbours it sketches a plausible home in metres (rooms their usual size,
// one outline shared by every floor, neighbours with a wall for a door
// between them, the garden behind and the driveway in front). This draws
// it: rooms to scale, walls where rooms meet, a door where they are
// neighbours. Admins can swap rooms round to fix it; what they settle on is
// saved for everyone in centimetres (the page's own Store, not area config),
// so the same plan can later carry real measurements.
//
// On top: each room's colour is what decides it thinks now (the room
// tracker's moving / still / empty / motion it doesn't trust, or decay's
// occupied / clear), a bar shows the probability against the switch-on and
// clear levels, and a pulse runs between neighbours when someone moves from
// one into the other.
//
// This module is the element: its properties, fitting, live updates and
// handing events to whichever plan is drawn. floor-plan-sketch.js draws and
// arranges the sketch; floor-plan-drawn.js draws the stored plan in layers
// (floor-plan-openings.js, and floor-plan-outline.js's shape editor);
// floor-plan-styles.js and floor-plan-shared.js serve them all.

import { savedDoors, toSaved, floorsOf } from "./floor-layout.js";
import { layoutHandles } from "./floor-plan-coverage.js";
import { ended, kept, recheck, stop } from "./floor-plan-trace.js";
import { drawnEvent, drawnStates, drawnUpdate, renderDrawn } from "./floor-plan-drawn.js";
import { focusedHandle } from "./floor-plan-outline.js";
import { unwatchPositions } from "./floor-plan-position.js";
import { startMoving } from "./floor-plan-osm-move.js";
import { GAP, PX_PER_M, centre, updateLegend } from "./floor-plan-shared.js";
import { NARROW, floorClick, floorKey, goToFloor, showFloor } from "./floor-plan-floors.js";
import { STACK, slotted } from "./floor-plan-frame.js";
import { layoutLabels, layoutTiles } from "./floor-plan-labels.js";
import { fitScale, placeZoom, shortScreen, wireZoom, zoomKey, zoomScale } from "./floor-plan-zoom.js";
import { renderSketch, sketchClick, sketchKey, sketchPointerDown, updateSketch } from "./floor-plan-sketch.js";
import { liveStyle } from "./floor-plan-live-styles.js";
import { planStyle } from "./floor-plan-styles.js";
import { drawnBy, isDrawn } from "./plan-geometry.js";

// A room entering occupied within this long of a neighbour being occupied
// counts as someone moving between them.
export const MOVE_WINDOW_MS = 120000;
const PULSE_MS = 1600;

/** What a finger drags in the editor, rather than scrolling the page. */
const DRAG_HANDLES = ".osm-hit, .osm-moving, .o-opening, .o-wall, .o-corner, .o-reach, .o-point, .o-picture.moving, .room.selected[data-room-id], .device, .cone-handle";

class AodFloorPlan extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" }).adoptedStyleSheets = [planStyle, liveStyle];
    this._plan = null;
    this._live = new Map(); // area_id -> overview area
    this._lastOccupied = new Map(); // area_id -> ms it was last seen occupied
    this._editing = false;
    this._layouts = new Map(); // floor_id -> {area_id: rect in metres}
    this._rects = {}; // area_id -> rect in metres, every floor
    this._origin = {}; // floor_id -> the metres drawn at the plan's top left
    this._floorOf = new Map(); // area_id -> floor_id as drawn
    this._layoutKey = "";
    this._note = ""; // why the last change was refused, if it was
    this._selected = null; // the room whose measurements are being edited
    this._walls = {}; // floor_id -> the movable walls drawn, by index
    // Editing room outlines (#931): on, the room being edited (its id), its
    // corners as being drawn until the save comes back, and what's picked.
    this._outlines = false;
    this._outlineRoom = null;
    this._outlinePoints = null;
    this._outlineCorner = null;
    this._outlineWall = null;
    // The door or window picked (its id), and it as changed until saved.
    this._opening = null;
    this._openingDraft = null;
    this._kept = new Map(); // rooms changed, until the plan holding them comes
    this._keptDoors = new Map(); // and doors and windows
    this._outlineBad = false; // dragged onto another room, right now
    this._selectAfter = null; // a new room's id: picked when it arrives
    this._removing = null; // the room asked about before it's removed
    this._addingTo = null; // the plan an add was sent from, until it changes
    this._resketch = null; // the floor asked about before it's sketched again
    this._addName = ""; // the new room being named, and the floors picked
    this._addFloor = this._areaFloor = null;
    this._pic = {}; // the picture controls' state (floor-plan-picture.js)
    this._trace = null; // the room being drawn (floor-plan-trace.js)
    this._osmMove = false; // "Move the outline" is on
    this._osmDraft = null; // the outline as moved, until the plan holds it
    this._osmBefore = null; // the same, from before the drag under way
    this._frames = {}; // floor id -> where the drawn floor starts, in metres
    this._floor = null; // the floor shown
    this._floors = []; // every floor drawn (floor-plan-floors.js)
    this._zoom = null; // what's looked at closer (floor-plan-zoom.js)
    // First: a pinch or a pan is not the plan's own handlers' to act on.
    wireZoom(this);
    // What the page slots into the frame is its own: none of it is the plan's.
    const own = (type, handle) => this.shadowRoot.addEventListener(type, (e) => slotted(this, e) || handle(e));
    // The page's buttons may come after the plan was fitted.
    own("slotchange", () => this._fit());
    own("click", (e) => this._onClick(e));
    own("change", (e) => this._onChange(e));
    own("input", (e) => this._onInput(e));
    own("keydown", (e) => this._onKey(e));
    own("pointerdown", (e) => this._onPointerDown(e));
    own("contextmenu", (e) => this._drawn && drawnEvent(this, "contextmenu", e));
    own("pointermove", (e) => this._trace && drawnEvent(this, "move", e));
    // A finger on a handle drags it: `touch-action` on part of an SVG isn't
    // honoured everywhere, and the browser would take the press to scroll.
    this.shadowRoot.addEventListener(
      "touchstart",
      (e) => {
        // Not while placing a held device: the tap on an icon is where it goes.
        if ((this._outlines || (this.devices && !this.holding)) && e.target.closest?.(DRAG_HANDLES)) e.preventDefault();
      },
      { passive: false }
    );
    // The plan is as large as the space left for it.
    this._onResize = () => this._fit();
    this._resize = new ResizeObserver(this._onResize);
  }

  connectedCallback() {
    this._resize.observe(this);
    // The window's height changes nothing of the card's own size.
    globalThis.addEventListener?.("resize", this._onResize);
  }

  disconnectedCallback() {
    this._resize.disconnect();
    unwatchPositions(this);
    globalThis.removeEventListener?.("resize", this._onResize);
    // Taken off the page, it's never told the pointer went: let go here.
    this._cancelDrag?.();
  }

  _fit() {
    const width = this.clientWidth;
    // Mid-pinch the zoomed box grows: nothing to fit until the fingers lift.
    if (!width || this._pinching) return;
    // A phone on its side is as wide as a tablet, but too low to fill.
    const short = shortScreen(this);
    this.toggleAttribute?.("short", short);
    this.toggleAttribute?.("narrow", width < NARROW || short);
    const fills = width >= STACK && !short;
    this.toggleAttribute?.("stacked", !fills);
    this.querySelector?.("aod-device-tray")?.toggleAttribute("below", !fills);
    // What the frame holds depends on it, while a room is drawn.
    const changed = this._fills !== fills;
    this._fills = fills;
    if (changed && this._trace) return this._render();
    // The space itself changes too, when what stands beside it does.
    const space = this.shadowRoot.querySelector(".floors");
    if (space !== this._space) {
      if (this._space) this._resize.unobserve?.(this._space);
      if (space) this._resize.observe?.(space);
      this._space = space;
    }
    this.shadowRoot.querySelector(".floor-tabs")?.setAttribute("aria-orientation", width < NARROW || short ? "horizontal" : "vertical");
    // Every floor has the same frame, so one size serves them all.
    const plans = [...this.shadowRoot.querySelectorAll(".plan")];
    if (!plans.length) return;
    // No buttons at all (another tool's plan, mostly): their row goes. That tool's
    // has no floor's name or actions either: stacked, its row needs no height.
    const controls = this.querySelector?.('[slot="actions"] ha-button') ?? this.shadowRoot.querySelector(".bar button, .bar .floor-title");
    this.toggleAttribute?.("nobar", !controls);
    this.toggleAttribute?.("slim", Boolean(drawnBy(this._plan)));
    const size = [Number(plans[0].dataset.width), Number(plans[0].dataset.height)];
    const room = space?.clientWidth || width;
    // Mid-drag the size stays: the plan mustn't change under the pointer.
    if (!this._dragging || !this._scale) this._scale = zoomScale(this, fitScale(this, size, room, space, !fills));
    this._applyScale(this._scale, true);
  }

  /** Every floor at one size; `settle` false while a pinch is changing it. */
  _applyScale(scale, settle) {
    this._scale = scale;
    for (const plan of this.shadowRoot.querySelectorAll(".plan")) {
      plan.style.zoom = String(scale);
      plan.dataset.scale = String(scale);
      // A wall's grab line stays a finger wide (28 px) on screen, however
      // far the plan is zoomed out.
      plan.style.setProperty("--handle-width", String(Math.max(14, 28 / scale)));
      // And a device's icon stays one size.
      plan.style.setProperty("--unzoom", String(1 / scale));
      plan.toggleAttribute?.("data-small", scale < 0.75);
    }
    if (settle) this._settleZoom();
  }

  /** What's laid out in screen pixels, for the size the plan now is. */
  _settleZoom() {
    // The cones' handles keep apart in screen pixels, so the zoom moves them.
    layoutHandles(this);
    if (this._drawn) layoutLabels(this);
    else layoutTiles(this);
    this._placeZoom();
  }

  /** The boxes' height and what's looked at, and the zoom buttons. */
  _placeZoom() {
    if (this.shadowRoot.querySelector(".plan")) placeZoom(this);
  }

  /** What's looked at, to hand to the element that replaces this one. */
  get zoomed() {
    return this._zoom;
  }

  set zoomed(value) {
    this._zoom = value ? { ...value } : null;
  }

  /** The floor_plan command's result: floors, areas, saved rooms. */
  set plan(plan) {
    if (plan !== this._plan && !this._dragging) {
      // A plan fetched again holds what was saved: draw from it.
      this._outlinePoints = null;
      this._openingDraft = this._osmDraft = null;
      this._keptDoors?.clear();
      this._pic = { ...this._pic, draft: null };
      // What the change did that its maker may not have meant, said once.
      if (plan?.notice) {
        // After a refusal's reason, if one is showing, not instead of it.
        this._note = [this._note, plan.notice].filter(Boolean).join(" ");
        plan.notice = "";
      }
      // A room just added: picked once the plan holding it arrives.
      const floors = plan?.building?.floors || [];
      const added = floors.find((f) => (f.rooms || []).some((r) => r.id === this._selectAfter));
      if (added) {
        goToFloor(this, added.id);
        [this._outlineRoom, this._outlineCorner, this._outlineWall] = [this._selectAfter, null, null];
        this._selectAfter = null;
      }
    }
    // A room being drawn outlives a new plan, unless there's nowhere for it.
    const why = plan !== this._plan && this._trace && plan ? ended(this._trace, plan) : "";
    if (why) stop(this, why);
    if (plan !== this._plan && this._trace && plan) {
      const room = kept(this._trace, plan);
      if (room) {
        // As if the reply had come: done, and the room picked.
        goToFloor(this, this._trace.floor);
        this._trace = null;
        [this._outlineRoom, this._outlineCorner, this._outlineWall] = [room.id, null, null];
        this._note = "";
      } else recheck(this._trace, plan);
    }
    // A plan is only handed over once every save is in.
    if (plan !== this._plan) this._kept.clear();
    this._plan = plan;
    this._render();
  }

  /** Editing room outlines (#931): the drawn plan, with handles. */
  set outlines(value) {
    const on = Boolean(value);
    if (on === this._outlines) return;
    this._outlines = on;
    this._outlineRoom = null;
    this._outlinePoints = this._removing = this._resketch = null;
    this._kept.clear();
    this._keptDoors?.clear();
    this._outlineCorner = this._outlineWall = null;
    this._opening = this._openingDraft = null;
    this._pic = {};
    this._trace = this._osmDraft = null;
    this._osmMove = false;
    this._note = "";
    if (this._plan) this._render();
  }

  get outlines() {
    return this._outlines;
  }

  /** Mid-drag, or typing or choosing in the editor's bar: not to be replaced now. */
  get busy() {
    return Boolean(this._dragging || this.shadowRoot.activeElement?.matches?.(".editor input:not([type=file], [type=checkbox]), .editor select, .add-rooms input, .add-rooms select"));
  }

  /**
   * What's picked in the outline editor, and why the last change was
   * refused: the page hands it to the element that replaces this one.
   */
  get selection() {
    return {
      room: this._outlineRoom,
      corner: this._outlineCorner,
      wall: this._outlineWall,
      opening: this._opening,
      note: this._note,
      after: this._selectAfter,
      removing: this._removing,
      addingTo: this._addingTo,
      resketch: this._resketch,
      adding: [this._addName, this._addFloor, this._areaFloor],
      focus: this._focusAfter ?? focusedHandle(this) ?? this._owed,
      seq: this._saveSeq,
      pic: this._pic,
      trace: this._trace,
      moving: this._osmMove,
    };
  }

  set selection(value) {
    if (!value) return;
    this._outlineRoom = value.room ?? null;
    this._outlineCorner = value.corner ?? null;
    this._outlineWall = value.wall ?? null;
    this._opening = value.opening ?? null;
    this._note = value.note ?? "";
    this._selectAfter = value.after ?? null;
    this._removing = value.removing ?? null;
    this._addingTo = value.addingTo ?? null;
    this._resketch = value.resketch ?? null;
    [this._addName, this._addFloor, this._areaFloor] = value.adding ?? ["", null, null];
    this._focusAfter = value.focus ?? null;
    this._saveSeq = value.seq;
    this._pic = value.pic ?? {};
    this._trace = value.trace ?? null;
    this._osmMove = Boolean(value.moving);
  }

  /**
   * The page couldn't keep an outline: put the room back, and say why. Only
   * for the latest save of a room: an outline refused after a later one of
   * the same room is moot. `partial`: the save held only what changed (a
   * door's), so a later one doesn't replace it, and its refusal is still news.
   */
  outlineRefused(message, seq, partial = false) {
    // A room being drawn keeps its corners, and says why beside them.
    if (this._trace && seq !== undefined && this._trace.seq === seq) {
      Object.assign(this._trace, { note: message, sent: null });
      goToFloor(this, this._trace.floor);
      if (this._plan) this._render();
      return;
    }
    const latest = seq === undefined || seq === this._saveSeq;
    const [moved] = [...this._kept].find(([, kept]) => kept.seq === seq) ?? [];
    if (moved !== undefined) this._kept.delete(moved);
    const [door] = [...(this._keptDoors ?? [])].find(([, kept]) => kept.seq === seq) ?? [];
    if (door !== undefined) this._keptDoors.delete(door);
    if (!latest && !partial && moved === undefined) return;
    this._addingTo = null;
    // A drag of the outline must not go back to a move that was refused.
    if (latest) this._osmBefore = null;
    // Mid-drag, or after a later change, what's drawn is newer: only say why.
    if (latest && !this._dragging) {
      if (this._opening === "") {
        // It never came to be: back to the wall it was for.
        const { room_id: room, edge } = this._openingDraft ?? {};
        this._opening = null;
        if (room !== undefined && room === this._outlineRoom) {
          this._outlineWall = edge;
          this._focusAfter = `.o-wall[data-wall="${edge}"]`;
        }
      }
      this._outlinePoints = this._openingDraft = this._osmDraft = null;
      this._pic = { ...this._pic, draft: null };
    }
    this._note = message;
    if (this._plan) this._render();
  }

  /** "Move the outline" (#948), from the card's own controls. */
  moveOutline() {
    startMoving(this);
  }

  /** Show a floor: what was picked elsewhere is on it. */
  showFloor(floorId) {
    showFloor(this, floorId);
  }

  /** More would be lost than the question said: ask again, of the plan now. */
  askAgain(floorId, seq) {
    if (seq !== this._saveSeq || !this._outlines) return;
    this._resketch = floorId;
    this._focusAfter = `[data-resketch="keep"][data-floor-id="${CSS.escape(floorId)}"]`;
    this._render();
  }

  /** A new room was kept: pick it once the plan holding it arrives. */
  roomSaved(roomId, seq) {
    // A drawing begun since is left alone, selection and focus too.
    if (this._trace && this._trace.seq !== seq) return;
    this._trace = null;
    if (seq !== this._saveSeq) return;
    this._selectAfter = roomId;
    this._focusAfter = `.room[data-room-id="${CSS.escape(roomId)}"]`;
  }

  /** A new door or window was kept: pick it by the id it was given. */
  openingSaved(opening, seq) {
    if (seq !== this._saveSeq || this._dragging || this._opening !== "") return;
    // Focus follows it to its new id, unless it has moved on meanwhile.
    const focused = this.shadowRoot.activeElement?.dataset?.opening === "";
    this._opening = opening.id;
    this._openingDraft = opening;
    this._keptDoors?.delete("");
    this._keptDoors?.set(opening.id, { seq, draft: opening });
    if (focused) this._focusAfter = `.o-opening[data-opening="${CSS.escape(opening.id)}"]`;
    if (this._plan) this._render();
  }

  get plan() {
    return this._plan;
  }

  /** The overview's areas, live. Notes movement between neighbours. */
  set areas(areas) {
    const now = Date.now();
    const next = new Map((areas || []).map((a) => [a.area_id, a]));
    const entered = [];
    for (const [id, a] of next) {
      const before = this._live.get(id);
      if (a.occupied && before && !before.occupied) entered.push(id);
    }
    for (const [id, a] of this._live) if (a.occupied) this._lastOccupied.set(id, now);
    this._live = next;
    if (!this._plan) return;
    this._update();
    // Someone moved in from a neighbour that was occupied just now.
    const byId = new Map(this._plan.areas.map((r) => [r.area_id, r]));
    for (const id of entered) {
      for (const n of byId.get(id)?.neighbours ?? []) {
        // Only from a room that has emptied: one still occupied wasn't left.
        if (next.get(n)?.occupied) continue;
        const seen = this._lastOccupied.get(n) ?? 0;
        if (now - seen <= MOVE_WINDOW_MS) this._pulse(n, id);
      }
    }
    for (const [id, a] of next) if (a.occupied) this._lastOccupied.set(id, now);
  }

  set editing(value) {
    const editing = Boolean(value);
    if (editing === this._editing) return;
    this._editing = editing;
    this.toggleAttribute("editing", editing);
    if (!editing) this._selected = null;
    // The walls to drag and the measurements form come and go.
    if (this._plan) this._render();
  }

  get editing() {
    return this._editing;
  }

  /** Every room's rectangle as drawn now, in centimetres: what "save" keeps. */
  get rooms() {
    return toSaved(this._layouts);
  }

  /** The sketch's doors on those rectangles, for leaving it (#1013). */
  get doors() {
    return savedDoors(floorsOf(this._plan), this.rooms, GAP / PX_PER_M, this._plan.decided_doors);
  }

  // --- Drawing ---

  _render() {
    const plan = this._plan;
    if (!plan) {
      this._skeleton = null;
      this.shadowRoot.innerHTML = "";
      return;
    }
    this._drawn = this._outlines || this.devices || (plan.drawn ?? isDrawn(plan));
    if (this._drawn) {
      this._renderDrawn();
      return;
    }
    renderSketch(this);
  }

  /** The drawn plan alone: what the shape editor redraws. */
  _renderDrawn() {
    renderDrawn(this);
  }

  /** Colours, labels and bars from the live data, without redrawing. */
  _update() {
    if (this._drawn) drawnUpdate(this);
    else updateSketch(this);
    updateLegend(this);
  }

  /** Home Assistant, for the door and window sensors' states. */
  set hass(hass) {
    this._hass = hass;
    // For what needs more contrast on a dark theme, which CSS can't ask.
    this.toggleAttribute?.("dark", Boolean(hass?.themes?.darkMode));
    if (this._drawn) drawnStates(this);
  }

  /** A dot running from one room to its neighbour. */
  _pulse(from, to) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const floor = this._floorOf.get(to);
    // Rooms on different floors: no line to run along. Another floor than the
    // one shown: its tab says someone's there.
    if (!floor || this._floorOf.get(from) !== floor || (this._floor && floor !== this._floor)) return;
    const svg = this.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floor)}"] svg.pulses`);
    let ends;
    if (this._drawn) {
      ends = [this._labels.get(from), this._labels.get(to)];
    } else {
      const a = this._rects[from];
      const b = this._rects[to];
      ends = a && b ? [centre(a, this._origin[floor]), centre(b, this._origin[floor])] : [];
    }
    const [start, end] = ends;
    if (!start || !end || !svg) return;
    const [x1, y1] = start;
    const [x2, y2] = end;
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("class", "pulse");
    dot.setAttribute("r", "6");
    dot.setAttribute("cx", String(x1));
    dot.setAttribute("cy", String(y1));
    svg.append(dot);
    const animation = dot.animate(
      [
        { transform: "translate(0, 0)", opacity: 0 },
        { opacity: 1, offset: 0.15 },
        { opacity: 1, offset: 0.85 },
        { transform: `translate(${x2 - x1}px, ${y2 - y1}px)`, opacity: 0 },
      ],
      { duration: PULSE_MS, easing: "ease-in-out" }
    );
    animation.onfinish = () => dot.remove();
  }

  // --- Interaction: handed to whichever plan is drawn ---

  _onClick(event) {
    if (floorClick(this, event)) return;
    if (this._drawn) {
      if (drawnEvent(this, "click", event)) return;
    } else if (sketchClick(this, event)) return;
    const tile = event.target.closest?.(".tile[data-area-id], .room[data-area-id], .chip[data-area-id]");
    if (!tile || this._editing) return;
    this.dispatchEvent(new CustomEvent("area-select", { detail: { area_name: tile.dataset.areaName }, bubbles: true, composed: true }));
  }

  _onChange(event) {
    if (this._drawn) drawnEvent(this, "change", event);
  }

  _onInput(event) {
    if (this._drawn) drawnEvent(this, "input", event);
  }

  _onKey(event) {
    // A key that redraws the sketch mid-drag would take away what's held.
    if (this._dragging && !this._drawn) return;
    if (floorKey(this, event)) return;
    if (this._drawn && drawnEvent(this, "key", event)) return;
    if (zoomKey(this, event)) return;
    if (!this._drawn) sketchKey(this, event);
  }

  _onPointerDown(event) {
    if (this._drawn) drawnEvent(this, "pointerdown", event);
    else sketchPointerDown(this, event);
  }
}

if (!customElements.get("aod-floor-plan")) customElements.define("aod-floor-plan", AodFloorPlan);
