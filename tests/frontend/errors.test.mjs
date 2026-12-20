// Reading the errors hass.callWS rejects with (frontend/panel/errors.js, #928).
import assert from "node:assert/strict";
import test from "node:test";

const { connectionLost, errorText } = await import(
  "../../custom_components/area_occupancy/frontend/panel/errors.js"
);

// What home-assistant-js-websocket rejects with for a lost connection.
const LOST = { type: "result", success: false, error: { code: 3, message: "Connection lost" } };

test("a server error shows its message", () => {
  assert.equal(errorText({ code: "not_found", message: "Area not found" }), "Area not found");
});

test("a lost connection shows its nested message, not [object Object]", () => {
  assert.equal(errorText(LOST), "Connection lost");
  assert.ok(connectionLost(LOST));
});

test("a server error isn't a lost connection", () => {
  assert.ok(!connectionLost({ code: "home_assistant_error", message: "Boom" }));
  assert.ok(!connectionLost(undefined));
});

test("other shapes", () => {
  assert.equal(errorText("plain text"), "plain text");
  assert.equal(errorText(new Error("thrown")), "thrown");
  assert.equal(errorText({ code: "unauthorized" }), "unauthorized");
  assert.equal(errorText({}), "Unknown error");
  assert.equal(errorText(null), "Unknown error");
});
