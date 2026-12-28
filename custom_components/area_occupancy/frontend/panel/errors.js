/**
 * Reading the errors `hass.callWS` rejects with (#928).
 *
 * home-assistant-js-websocket rejects in two shapes. A server error rejects
 * with the message's `error`, which is `{ code, message }`. A lost connection
 * rejects every pending command with the whole result message,
 * `{ type: "result", success: false, error: { code: 3, message } }`, which
 * has no top-level `message`, so `String(err)` gave "[object Object]".
 */

/** home-assistant-js-websocket's ERR_CONNECTION_LOST. */
const CONNECTION_LOST = 3;

/** Whether a rejected call failed because the connection dropped. */
export function connectionLost(err) {
  return err?.error?.code === CONNECTION_LOST || err?.code === CONNECTION_LOST;
}

/** Text to show for an error from a call, whatever shape it came in. */
export function errorText(err) {
  if (typeof err === "string") return err;
  const message = err?.message || err?.error?.message;
  if (message) return String(message);
  const code = err?.code ?? err?.error?.code;
  if (code !== undefined && code !== null) return String(code);
  return err instanceof Error ? err.toString() : "Unknown error";
}

/**
 * `hass.callWS`, tried again while the integration is not loaded: a save that
 * reloads it leaves it so for a moment. Give up once no longer `wanted` (a
 * cancelled save must not go through).
 */
export async function callWhenLoaded(hass, message, wanted = () => true, wait = 1500) {
  for (let tries = 0; ; tries++) {
    try {
      return await hass.callWS(message);
    } catch (err) {
      if (err?.code !== "not_loaded" || tries >= 10) throw err;
      await new Promise((resolve) => setTimeout(resolve, wait));
      if (!wanted()) throw err;
    }
  }
}
