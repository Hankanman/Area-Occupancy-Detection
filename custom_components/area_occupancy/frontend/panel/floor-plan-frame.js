// The frame every mode of the floor plan shares (#1023): one row of controls,
// the plan under it and one place at the right (below, when there isn't the
// width) for everything else. The page hands in its own parts as light DOM,
// in the slots "actions", "ask" and "side".

/** A card narrower than this has the right-hand place under the plan. */
export const STACK = 760;

const skeleton = (part) => `
  <div class="bar"><slot name="actions"></slot>${part("bar")}</div>
  <div class="work">
    ${part("view")}
    <div class="side"><slot name="ask"></slot><div class="picked"><slot name="alert"></slot>${part("mid")}</div><slot name="side"></slot>${part("foot")}</div>
  </div>`;

/**
 * Put the parts (name to markup) in the frame. The frame itself is made once,
 * so what's slotted into it stays where it was scrolled to, and so does the
 * right-hand place.
 */
export function paint(el, parts) {
  const root = el.shadowRoot;
  if (el._skeleton?.isConnected) {
    for (const [name, html] of Object.entries(parts)) root.querySelector(`[data-part="${name}"]`).innerHTML = html;
    return;
  }
  root.innerHTML = skeleton((name) => `<div class="part" data-part="${name}">${parts[name] ?? ""}</div>`);
  el._skeleton = root.querySelector(".work");
}

/** Whether an event came from what the page slotted in: none of the plan's. */
export const slotted = (el, event) => Boolean(event.composedPath?.().some((node) => node.parentNode === el));

/** Bring a control in the right-hand place into its view, without moving the page. */
export function seeInSide(el, node) {
  const side = node.closest?.(".side");
  if (!side || side.scrollHeight <= side.clientHeight) return;
  const [box, at] = [side.getBoundingClientRect(), node.getBoundingClientRect()];
  if (at.top < box.top) side.scrollTop -= box.top - at.top;
  else if (at.bottom > box.bottom) side.scrollTop += Math.min(at.bottom - box.bottom, at.top - box.top);
}

/** What scrolls a node: its nearest scrollable ancestor, through slots. */
export function scroller(node) {
  for (let n = node; n; n = n.assignedSlot ?? n.parentNode ?? n.host) {
    if (n.scrollHeight > n.clientHeight && /auto|scroll/.test(getComputedStyle(n).overflowY)) return n;
  }
  return document.scrollingElement;
}

/**
 * Stacked, the picked room's controls stick to the foot of the screen: once,
 * as it's picked, scroll it out from under them, so its corners can be had.
 */
export function uncover(el) {
  const picked = el._outlineRoom ?? null;
  if (picked === el._uncovered) return;
  el._uncovered = picked;
  if (el._fills !== false || picked === null) return;
  const room = el.shadowRoot.querySelector(".room.selected")?.getBoundingClientRect();
  const panel = el.shadowRoot.querySelector(".picked")?.getBoundingClientRect();
  // A corner's reach, and a little over.
  const under = room && panel?.height ? room.bottom - panel.top + 16 : 0;
  if (under > 0) scroller(el).scrollBy({ top: under });
}
