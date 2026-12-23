// A room's name and figure, readable at any zoom and clear of device icons
// (#1023). Text is never drawn under its full size on screen (a name 14px, a
// figure 12px): the figure goes first, then the name is shortened. Only what
// is drawn moves, never a stored position: the label moves to the nearest
// place in its room that no icon covers. Where there is none (a tiny room) the
// name wins: the icons over it go to a free place in their own room, if there
// is one (except while devices are placed, when an icon is where the device
// is), and a name still covered is drawn again above them, with a halo of the
// room's colour.

import { sizeIcons, tight } from "./floor-plan-zoom.js";
import { escape, PX_PER_M } from "./floor-plan-shared.js";

/** An icon's radius on screen (px), with a little air round it. */
const ICON = 18;
/** How finely free places are looked for, on screen (px). */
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

/** The points of a grid over a room's box, nearest first by `far`. */
export function places(points, [w, h], step, far) {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const spots = [];
  for (let x = Math.min(...xs) + w / 2; x <= Math.max(...xs) - w / 2; x += step) {
    for (let y = Math.min(...ys) + h / 2; y <= Math.max(...ys) - h / 2; y += step) spots.push([x, y]);
  }
  return spots.sort((a, b) => far(a) - far(b));
}

/** Whether a wall runs through a box: its corners alone miss a U's notch. */
export function walled(points, [x0, y0, x1, y1]) {
  return points.some(([ax, ay], i) => {
    const [bx, by] = points[(i + 1) % points.length];
    let [from, to] = [0, 1];
    for (const [p, q] of [[ax - bx, ax - x0], [bx - ax, x1 - ax], [ay - by, ay - y0], [by - ay, y1 - ay]]) {
      if (p === 0 && q <= 0) return false;
      if (p < 0) from = Math.max(from, q / p);
      else if (p > 0) to = Math.min(to, q / p);
    }
    return from < to;
  });
}

export const within = ([x, y], w, h, points) =>
  [-1, 1].every((i) => [-1, 1].every((j) => inside([x + (i * w) / 2, y + (j * h) / 2], points)));

/**
 * The nearest place to `at` for a w by h label, wholly in the room, with no
 * icon over it; null when there is none. Up and down are tried before across.
 */
export function freeSpot(points, at, w, h, icons, step = STEP) {
  if (!icons.some((icon) => hits(at, w, h, icon))) return at;
  const far = ([x, y]) => Math.abs(x - at[0]) * 1.5 + Math.abs(y - at[1]);
  const fits = (spot) => !icons.some((icon) => hits(spot, w, h, icon)) && within(spot, w, h, points);
  return places(points, [w, h], step, far).find(fits) ?? null;
}

/**
 * How far to draw one device (its icon, and reading) from where it is, to
 * clear the label and every other icon while staying in its room; null when
 * it can't.
 */
function aside(points, own, label, others, step) {
  const [icon] = own;
  const move = (spot) => own.map((c) => ({ ...c, x: c.x + spot[0] - icon.x, y: c.y + spot[1] - icon.y }));
  const clear = (circle) =>
    within([circle.x, circle.y], circle.r * 2 * 0.7, circle.r * 2 * 0.7, points) &&
    !hits(label.at, label.w, label.h, circle) &&
    !others.some((o) => Math.hypot(o.x - circle.x, o.y - circle.y) < o.r + circle.r);
  const far = ([x, y]) => Math.hypot(x - icon.x, y - icon.y);
  const spot = places(points, [0, 0], step, far).find((at) => move(at).every(clear));
  return spot ? [spot[0] - icon.x, spot[1] - icon.y] : null;
}

/** Each room's label placed, at the plan's scale now. */
export function layoutLabels(el) {
  for (const { floor, origin } of el._views ?? []) {
    const plan = el.shadowRoot.querySelector(`.plan[data-floor="${CSS.escape(floor.id)}"]`);
    if (!plan?.querySelectorAll) continue;
    const devices = [...plan.querySelectorAll(".device")];
    const groups = [...plan.querySelectorAll(".room")];
    // Measuring and searching cost: not again for what's laid out already.
    const laid = JSON.stringify([
      plan.dataset.scale,
      Boolean(el.devices),
      devices.map((node) => [node.dataset.device, node.style.left, node.style.top, Boolean(node.querySelector(".badge"))]),
      tight(el),
      groups.map((group) => [group.querySelector(".detail")?.textContent, group.getAttribute?.("class")]),
    ]);
    if (plan._laid === laid) continue;
    plan._laid = laid;
    const unzoom = 1 / (Number(plan.dataset.scale) || 1);
    const px = ([x, z]) => [(x - origin.x) * PX_PER_M, (z - origin.z) * PX_PER_M];
    // Before the names, which keep clear of the icons as they're drawn.
    const sizes = sizeIcons(devices, 1 / unzoom, tight(el));
    const icons = devices.flatMap((node, i) => {
      node.style.marginBlockStart = node.style.marginInlineStart = "";
      const [x, y] = [parseFloat(node.style.left), parseFloat(node.style.top)];
      const icon = { node, x, y, r: ICON * unzoom * sizes[i] };
      // A reading hangs under its icon, wider than it, and covers a name just
      // as well: three circles along it.
      const reading = [-14, 0, 14].map((dx) => ({ node, x: x + dx * unzoom, y: y + 24 * unzoom, r: 10 * unzoom }));
      return node.querySelector(".badge") && !node.classList?.contains("cramped") ? [icon, ...reading] : [icon];
    });
    let above = "";
    for (const group of groups) {
      const room = floor.rooms.find((r) => r.id === group.dataset.room);
      const name = group.querySelector(".name");
      if (room && name) above += label(el, group, room, room.points.map(px), px(room.label), unzoom, icons);
    }
    const names = plan.querySelector?.("svg.names");
    if (names) names.innerHTML = above;
    // Where the icons ended up, for what else keeps clear of them (#1076).
    plan._icons = icons;
  }
  el._labelsLaid?.(el);
}

/** The name, cut with an ellipsis until it takes no more than `most`. */
function shorten(name, full, most) {
  name.textContent = full;
  const measure = () => name.getComputedTextLength?.() || name.textContent.length * 7.5;
  let width = measure();
  for (let keep = full.length - 1; width > most && keep > 0; keep -= 1) {
    name.textContent = `${full.slice(0, keep).trimEnd()}…`;
    width = measure();
  }
  return width;
}

function label(el, group, room, points, [lx, ly], unzoom, icons) {
  const name = group.querySelector(".name");
  const detail = group.querySelector(".detail");
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const [across, tall] = [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)];
  group.style.setProperty("--text", "1");
  // As large as full size on screen asks, however far the plan is zoomed out.
  const size = Math.max(1, unzoom);
  const full = room.name ?? name.textContent;
  const plain = shorten(name, full, across / size - 4);
  if (detail) detail.style.display = "";
  const figure = detail?.textContent ? detail.getComputedTextLength?.() || detail.textContent.length * 6.5 : 0;
  group.style.setProperty("--text", String(size));
  const both = { w: Math.max(plain, figure) * size, h: 34 * size };
  const alone = { w: (plain + 4) * size, h: 18 * size };
  const home = (box) => [lx, ly + (box === both ? 3 : 1)];
  const roomy = detail && name.textContent === full && both.w <= across && both.h <= tall;
  // Read from a phone, a name cut to a letter or two says less than the colour
  // does: it comes back as the room is zoomed. The room keeps its accessible name.
  const lost = tight(el) && name.textContent !== full && (name.textContent.replace("…", "").length < 3 || plain * size > across || alone.h > tall);
  name.style.display = lost ? "none" : "";
  group._box = null;
  if (lost) {
    if (detail) detail.style.display = "none";
    return "";
  }
  let box = roomy ? both : alone;
  const step = STEP * unzoom;
  let at = freeSpot(points, home(box), box.w, box.h, icons, step);
  if (!at && box === both) {
    box = alone;
    at = freeSpot(points, home(box), box.w, box.h, icons, step);
  }
  if (!at) {
    at = home(box);
    if (!el.devices) clearOff(points, { at, w: box.w, h: box.h }, icons, step);
  }
  const [x, y] = at;
  group._box = { x, y, w: box.w, h: box.h };
  const baseline = y - box.h / 2 + 13 * size;
  name.setAttribute("x", x);
  name.setAttribute("y", baseline);
  if (detail) {
    detail.style.display = box === both ? "" : "none";
    detail.setAttribute("x", x);
    detail.setAttribute("y", y + box.h / 2 - 3 * size);
  }
  if (!icons.some((icon) => hits(at, box.w, box.h, icon))) return "";
  // Not "room", so nothing takes it for one.
  const look = (group.getAttribute?.("class") ?? "").split(" ").filter((c) => c !== "room").join(" ");
  return `<g class="${escape(look)}"><text x="${x}" y="${baseline}" style="font-size:${14 * size}px">${escape(name.textContent)}</text></g>`;
}

/** This room's icons off its label, each to a free place in the room. */
function clearOff(points, label, icons, step) {
  const covering = new Set(icons.filter((i) => hits(label.at, label.w, label.h, i)).map((i) => i.node));
  for (const node of covering) {
    const own = icons.filter((i) => i.node === node);
    if (!inside([own[0].x, own[0].y], points)) continue;
    const others = icons.filter((i) => i.node !== node);
    const by = aside(points, own, label, others, step);
    if (!by) continue;
    node.style.marginInlineStart = `${by[0]}px`;
    node.style.marginBlockStart = `${by[1]}px`;
    // Where it is drawn now is what later labels and icons keep clear of.
    for (const circle of own) [circle.x, circle.y] = [circle.x + by[0], circle.y + by[1]];
  }
}

/** The sketch's tiles: what doesn't fit goes, the figure before the name. */
export function layoutTiles(el) {
  for (const tile of el.shadowRoot.querySelectorAll(".tile[data-area-id]")) {
    const [name, state, pct, mark] = [".name", ".state", ".pct", ".top > ha-icon"].map((s) => tile.querySelector(s));
    const extras = [state, pct, mark].filter(Boolean);
    for (const node of extras) node.hidden = false;
    if (name) name.hidden = false;
    if (state && (state.scrollWidth > state.clientWidth || tile.scrollHeight > tile.clientHeight + 2)) state.hidden = true;
    for (const node of [mark, pct]) if (node && name && name.scrollWidth > name.clientWidth) node.hidden = true;
    // Cut to nothing that can be read: the colour says it, the label stays.
    if (tight(el) && name && name.scrollWidth > name.clientWidth && (name.clientWidth < 3 * 9 * (Number(tile.closest(".plan")?.style.getPropertyValue("--unzoom")) || 1) || tile.scrollHeight > tile.clientHeight + 2)) name.hidden = true;
    fitStairs(tile);
  }
}

/**
 * The line naming what's up or down the stairs, never cut in a word (#1013):
 * one line, else wrapped, else the first name and how many more, else the
 * icon alone. Its title and the tile's description keep every name.
 */
function fitStairs(tile) {
  const line = tile.querySelector(".stairs");
  const text = line?.querySelector("span");
  if (!text) return;
  const { full, first, more } = text.dataset;
  for (const words of Number(more) ? [full, `${first} +${more}`] : [full]) {
    text.textContent = words;
    line.classList.remove("wrap");
    if (text.scrollWidth <= text.clientWidth) return;
    // A second line only where the tile has the height for it.
    const most = Math.max(tile.scrollHeight, tile.clientHeight + 2);
    line.classList.add("wrap");
    if (text.scrollWidth <= text.clientWidth && tile.scrollHeight <= most) return;
  }
  line.classList.remove("wrap");
  text.textContent = "";
}
