// Keeping device icons off the rooms' names (#1023). Only what is drawn moves,
// never a stored position: first the label, to the nearest place in its room
// that no icon covers, without its figure if need be. Where there is none (a
// tiny room) the name wins, and the icons over it are drawn just off it,
// except while devices are placed, when an icon is where the device is.

import { PX_PER_M } from "./floor-plan-shared.js";

/** An icon's radius on screen (px), with a little air round it. */
const ICON = 18;
/** Text is never drawn smaller than this share of its size at full scale. */
const READABLE = 0.85;
/** The figure's widest words ("Staying · 100%"), at scale 1. */
const DETAIL_WIDTH = 92;
const STEP = 4;

function inside([x, y], points) {
  let is = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [a, b] = [points[i], points[j]];
    if (a[1] > y !== b[1] > y && x < ((b[0] - a[0]) * (y - a[1])) / (b[1] - a[1]) + a[0]) is = !is;
  }
  return is;
}

const hits = ([x, y], w, h, icon) =>
  Math.hypot(Math.max(Math.abs(icon.x - x) - w / 2, 0), Math.max(Math.abs(icon.y - y) - h / 2, 0)) < icon.r;

/**
 * The nearest place to `at` for a w by h label, wholly in the room, with no
 * icon over it; null when there is none. Up and down are tried before across.
 */
export function freeSpot(points, at, w, h, icons) {
  if (!icons.some((icon) => hits(at, w, h, icon))) return at;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const spots = [];
  for (let x = Math.min(...xs) + w / 2; x <= Math.max(...xs) - w / 2; x += STEP) {
    for (let y = Math.min(...ys) + h / 2; y <= Math.max(...ys) - h / 2; y += STEP) spots.push([x, y]);
  }
  const far = ([x, y]) => Math.abs(x - at[0]) * 1.5 + Math.abs(y - at[1]);
  const fits = (spot) =>
    !icons.some((icon) => hits(spot, w, h, icon)) &&
    [-1, 1].every((i) => [-1, 1].every((j) => inside([spot[0] + (i * w) / 2, spot[1] + (j * h) / 2], points)));
  return spots.sort((a, b) => far(a) - far(b)).find(fits) ?? null;
}

/** Each room's label placed, at the plan's scale now. */
export function layoutLabels(el) {
  for (const { floor, origin } of el._views ?? []) {
    const plan = el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floor.id)}"]`);
    if (!plan) continue;
    const unzoom = 1 / (Number(plan.dataset.scale) || 1);
    const px = ([x, z]) => [(x - origin.x) * PX_PER_M, (z - origin.z) * PX_PER_M];
    const icons = [...plan.querySelectorAll(".device")].flatMap((node) => {
      node.style.marginTop = "";
      const [x, y] = [parseFloat(node.style.left), parseFloat(node.style.top)];
      const icon = { node, x, y, r: ICON * unzoom };
      // A reading hangs under its icon, and covers a name just as well.
      return node.querySelector(".badge") ? [icon, { node, x, y: y + 24 * unzoom, r: 12 * unzoom }] : [icon];
    });
    for (const group of plan.querySelectorAll(".room")) {
      const room = floor.rooms.find((r) => r.id === group.dataset.room);
      const name = group.querySelector(".name");
      if (room && name) label(el, group, room.points.map(px), px(room.label), Math.max(1, READABLE * unzoom), icons);
    }
  }
}

function label(el, group, points, [lx, ly], readable, icons) {
  const name = group.querySelector(".name");
  const detail = group.querySelector(".detail");
  const xs = points.map((p) => p[0]);
  const across = Math.max(...xs) - Math.min(...xs);
  group.style.setProperty("--text", "1");
  // A name's width at scale 1: measured, where the browser can.
  const plain = name.getComputedTextLength?.() || name.textContent.length * 7.5;
  // As large as readable asks, but never wider than its room for it.
  const size = Math.max(1, Math.min(readable, (across - 6) / plain));
  group.style.setProperty("--text", String(size));
  const both = { w: Math.max(plain, DETAIL_WIDTH) * size, h: 34 * size };
  const alone = { w: (plain + 4) * size, h: 18 * size };
  const home = (box) => [lx, ly + (box === both ? 3 : 1)];
  let box = detail && both.w <= across ? both : alone;
  let at = freeSpot(points, home(box), box.w, box.h, icons);
  if (!at && box === both) {
    box = alone;
    at = freeSpot(points, home(box), box.w, box.h, icons);
  }
  if (!at) {
    at = home(box);
    if (!el.devices) {
      for (const icon of icons.filter((i) => hits(at, box.w, box.h, i))) {
        // All of it, reading too, wholly above or below the words.
        const own = icons.filter((i) => i.node === icon.node);
        const up = own[0].y < at[1];
        const edge = up ? Math.max(...own.map((i) => i.y + i.r)) : Math.min(...own.map((i) => i.y - i.r));
        icon.node.style.marginTop = `${at[1] + ((up ? -1 : 1) * box.h) / 2 - edge}px`;
      }
    }
  }
  const [x, y] = at;
  name.setAttribute("x", x);
  name.setAttribute("y", y - box.h / 2 + 13 * size);
  if (!detail) return;
  detail.style.display = box === both ? "" : "none";
  detail.setAttribute("x", x);
  detail.setAttribute("y", y + box.h / 2 - 3 * size);
}
