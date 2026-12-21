// The neighbouring rooms' history as fetched for the strips (#838): which
// window it is for, and what is still on its way. No drawing, no DOM.

import { errorText } from "./errors.js";

export class NeighbourHistory {
  /** `refreshMs`: how often a window that can still change is asked again. */
  constructor(refreshMs) {
    this._refreshMs = refreshMs;
    this._held = { key: null, history: null, at: 0, error: null };
    // One request at a time per window, so an older answer can't follow a newer one.
    this._pending = new Set();
    this._asked = null;
    this._tried = 0;
  }

  /** The history (`{history, at, error}`) held for this window, or null. */
  held(key) {
    return this._held.key === key ? this._held : null;
  }

  /**
   * Ask for the window `key`, if it is due. `request` is the history request
   * (null: no room has anything to ask for), `end` the time it runs to,
   * `fixed` a window that no longer moves, `call` sends it and `current` names
   * the window on show when the answer lands. True when the held history
   * changed.
   */
  async fetch({ key, request, end, fixed, call, current }) {
    if (!request) {
      this._asked = null;
      return false;
    }
    if (this._pending.has(key)) return false;
    const held = this.held(key);
    if (fixed && held && !held.error) return false;
    if (this._asked === key && Date.now() - this._tried < this._refreshMs) return false;
    this._asked = key;
    this._tried = Date.now();
    this._pending.add(key);
    let result;
    try {
      result = { history: await call(request), at: end, error: null };
    } catch (err) {
      result = { error: errorText(err) };
    } finally {
      this._pending.delete(key);
    }
    if (key !== current()) {
      // Dropped: coming back to that window asks again at once.
      if (this._asked === key) this._asked = null;
      return false;
    }
    // A failed refresh keeps what this window had.
    this._held = { history: null, at: 0, ...(this.held(key) ?? {}), key, ...result };
    return true;
  }
}
