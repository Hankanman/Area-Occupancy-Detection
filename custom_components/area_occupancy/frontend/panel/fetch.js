/** The page's throttled fetches: one in flight at a time for each. */
import { errorText } from "./errors.js";

/**
 * Fill `state` (`{ data, error, at, tried, loading, again }`) from `call`.
 * Throttled on the last attempt, not the last success, so a failing command
 * isn't retried on every overview update; `force` skips that. A forced call,
 * or one for a state marked stale (`tried` 0), made while another is out runs
 * once that one lands, as it may have read the old state (#1117). `done` runs
 * after each reply.
 */
export async function fetchInto(state, call, { force = false, every = 0, done } = {}) {
  if (state.loading) {
    if (force || state.tried === 0) state.again = true;
    return;
  }
  if (!force && Date.now() - state.tried < every) return;
  state.loading = true;
  state.tried = Date.now();
  try {
    state.data = await call();
    state.error = null;
    state.at = Date.now();
  } catch (err) {
    state.error = errorText(err);
  } finally {
    state.loading = false;
  }
  done?.();
  if (!state.again) return;
  state.again = false;
  await fetchInto(state, call, { force: true, done });
}
