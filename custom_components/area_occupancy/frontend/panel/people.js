// Who is probably in a room (#503): read live from the `people_here` attribute
// of its Carried devices sensor.

const escape = (text) =>
  String(text ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

/** "Probably Alex and Sam", or "" with nobody to name. Plain text. */
export function peopleText(states, entityId) {
  const names = (states?.[entityId]?.attributes?.people_here ?? []).map(
    (id) => states[id]?.attributes?.friendly_name || String(id).replace(/^person\./, "")
  );
  if (!names.length) return "";
  if (names.length === 1) return `Probably ${names[0]}`;
  if (names.length === 2) return `Probably ${names[0]} and ${names[1]}`;
  return `Probably ${names[0]}, ${names[1]} and ${names.length - 2} more`;
}

/** The line's element, empty (and unseen) with nobody; "" without the sensor. */
export function peopleHtml(states, entityId) {
  if (!entityId) return "";
  const text = escape(peopleText(states, entityId));
  return `<div class="caption people" data-people="${escape(entityId)}" title="${text}">${text}</div>`;
}

/** Bring the lines under `root` up to date without a redraw. */
export function updatePeople(root, states) {
  for (const line of root.querySelectorAll("[data-people]")) {
    const text = peopleText(states, line.dataset.people);
    if (line.textContent === text) continue;
    line.textContent = text;
    line.title = text;
    line.closest(".area-tile")?.setAttribute("aria-description", text);
  }
}
