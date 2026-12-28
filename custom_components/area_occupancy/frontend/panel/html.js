// The page's small markup helpers (#1208): everything put into innerHTML is
// escaped with `escape`.

import { clockTime } from "./format.js";

export const escape = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

/** One choice of a `<select>`, picked when `value` is the one `chosen`. */
export const option = (value, label, chosen) =>
  `<option value="${escape(value)}"${value === chosen ? " selected" : ""}>${escape(label)}</option>`;

/** The spinner shown until something lands. */
export const loadingHtml = (size = "medium", text = "Loading…") =>
  `<div class="loading"><ha-spinner size="${size}"></ha-spinner><span>${text}</span></div>`;

/** An alert with a title, over an error or a reason. */
export const alertHtml = (type, title, text) =>
  `<ha-alert alert-type="${type}" title="${escape(title)}">${escape(text)}</ha-alert>`;

/** A warning over cached results, `since` the time they are from. */
export const staleHtml = (since, at, error) =>
  alertHtml("warning", `${since} ${clockTime(at)}`, `The latest refresh failed: ${error}`);

/** Focus a control; a Home Assistant element can't take it until it has drawn. */
export function focusWhenDrawn(control, options) {
  const focus = () => control.isConnected !== false && control.focus(options);
  if (control?.updateComplete) control.updateComplete.then(focus);
  else if (control) focus();
}

/**
 * A card header's help: what is useful to know, but not every time. A native
 * disclosure, so keyboard and touch both open it, and `open` keeps it open
 * across refreshes. `inner` is our own HTML.
 */
export const helpHtml = (key, about, inner, open) =>
  `<details class="help" data-key="help-${key}"${open?.has(`help-${key}`) ? " open" : ""}>
    <summary aria-label="About ${about}" title="About ${about}"><ha-icon icon="mdi:help-circle-outline"></ha-icon></summary>
    <div class="help-text">${inner}</div>
  </details>`;

/** A card header with help at its end; `extra` sits before the help. */
export const headerHtml = (title, help, extra = "") =>
  `<div class="card-header"><h2 class="card-title">${escape(title)}</h2><span class="header-end">${extra}${help}</span></div>`;
