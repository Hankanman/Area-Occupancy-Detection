// "Probably Alex and Sam": who is likely in a room (#503).
import assert from "node:assert/strict";
import test from "node:test";

const { peopleHtml, peopleText, updatePeople } = await import("../../custom_components/area_occupancy/frontend/panel/people.js");

const sensor = "binary_sensor.office_carried_devices";
const home = (...names) => ({
  [sensor]: { attributes: { people_here: names.map((n) => `person.${n.toLowerCase()}`) } },
  ...Object.fromEntries(names.map((n) => [`person.${n.toLowerCase()}`, { attributes: { friendly_name: n } }])),
});

test("one, two and more people", () => {
  assert.equal(peopleText(home("Alex"), sensor), "Probably Alex");
  assert.equal(peopleText(home("Alex", "Sam"), sensor), "Probably Alex and Sam");
  assert.equal(peopleText(home("Alex", "Sam", "Kim"), sensor), "Probably Alex, Sam and 1 more");
  assert.equal(peopleText(home("Alex", "Sam", "Kim", "Jo"), sensor), "Probably Alex, Sam and 2 more");
});

test("nothing with nobody, an unavailable sensor or none at all", () => {
  assert.equal(peopleText(home(), sensor), "");
  assert.equal(peopleText({ [sensor]: { attributes: {} } }, sensor), "");
  assert.equal(peopleText(undefined, sensor), "");
  assert.equal(peopleHtml(home(), undefined), "");
});

test("a person without a name goes by their id", () => {
  assert.equal(peopleText({ [sensor]: { attributes: { people_here: ["person.alex"] } } }, sensor), "Probably alex");
});

test("names are escaped in the markup", () => {
  const html = peopleHtml(home(`<img src=x onerror="a()">`), sensor);
  assert.ok(!html.includes("<img"));
  assert.ok(html.includes("Probably &lt;img src=x onerror=&quot;a()&quot;&gt;"));
});

test("a shown line follows hass without a redraw, as plain text", () => {
  const tile = { setAttribute(name, value) { this[name] = value; } };
  const line = { dataset: { people: sensor }, textContent: "", closest: () => tile };
  const root = { querySelectorAll: () => [line] };
  updatePeople(root, home("A<b>"));
  assert.equal(line.textContent, "Probably A<b>");
  assert.equal(tile["aria-description"], "Probably A<b>");
  updatePeople(root, home());
  assert.equal(line.textContent, "");
});
