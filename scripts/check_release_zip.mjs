// Check a zip from release_zip.py, unpacked: its scripts load, need no other
// file, and define the same elements as the source does (#947).
//
//   node scripts/check_release_zip.mjs <folder>
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const SCRIPTS = ["frontend/panel/area-occupancy-panel.js", "frontend/area-occupancy-icons.js", "frontend/area-occupancy-time-priors-card.js"];

/** What a script gives the page: its elements, their members, and the globals. */
async function offered(file) {
  const elements = {};
  globalThis.CSSStyleSheet = class {
    replaceSync() {}
  };
  globalThis.HTMLElement = class {};
  globalThis.customElements = {
    get: (tag) => elements[tag],
    define: (tag, type) => {
      assert.ok(!elements[tag], `${tag} is defined twice`);
      elements[tag] = type;
    },
    whenDefined: () => new Promise(() => {}),
  };
  globalThis.window = globalThis;
  const before = new Set(Object.keys(globalThis));
  await import(pathToFileURL(file).href);
  return {
    elements: Object.fromEntries(
      Object.entries(elements)
        .sort()
        .map(([tag, type]) => [tag, Object.getOwnPropertyNames(type.prototype).sort()])
    ),
    globals: Object.keys(globalThis).filter((key) => !before.has(key)).sort(),
    icons: Object.keys(globalThis.customIconsets ?? {}).concat(Object.keys(globalThis.customIcons ?? {})).sort(),
  };
}

const [first, only] = process.argv.slice(2);
if (first === "--offered") {
  console.log(JSON.stringify(await offered(only)));
  process.exit(0);
}

const built = resolve(first);
const source = resolve(fileURLToPath(import.meta.url), "../../custom_components/area_occupancy");
assert.deepEqual(readdirSync(resolve(built, "frontend/panel")), ["area-occupancy-panel.js"]);
assert.ok(existsSync(resolve(built, "manifest.json")));
const ask = (file) => {
  // Each in a process of its own, as both define the same elements.
  const run = spawnSync(process.execPath, [fileURLToPath(import.meta.url), "--offered", file], { encoding: "utf8" });
  assert.equal(run.status, 0, run.stderr);
  // The card says hello on the console first.
  return JSON.parse(run.stdout.trim().split("\n").at(-1));
};
for (const script of SCRIPTS) {
  const text = readFileSync(resolve(built, script), "utf8");
  assert.doesNotMatch(text, /(?:^|[;}])import\s*["'{*]|\bimport\(/, `${script} still imports another file`);
  assert.doesNotMatch(text, /import\.meta/, `${script} looks for a file beside it, which a release doesn't have`);
  const [now, then] = [ask(resolve(built, script)), ask(resolve(source, script))];
  assert.deepEqual(now, then, `${script} offers something else than its source`);
  assert.ok(Object.keys(now.elements).length + now.icons.length, `${script} offers nothing`);
  console.log(`${script}: ${Object.keys(now.elements).length} elements, ${now.icons.length} icon sets, ${text.length.toLocaleString("en")} characters`);
}
