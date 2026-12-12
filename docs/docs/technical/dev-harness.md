# Test Harness

`scripts/harness` builds throwaway Home Assistant instances for testing the
integration against a real Home Assistant, rather than against the mocks a
unit test provides.

The harness itself is its own project,
[ha-harness](https://github.com/Hankanman/ha-harness). It knows nothing about
Area Occupancy Detection: it builds a house (mock devices in areas, a family
or a couple living in it, their history lived through Home Assistant) and
installs whichever integrations it is asked to. **Everything generic is
documented there** (its
[guide](https://github.com/Hankanman/ha-harness/blob/main/docs/guide.md)
covers profiles, the household, mock devices and faults, backfill, snapshots,
live simulation, scoring, and the gotchas of driving a real instance). This
page covers only what this repo adds.

Each instance is one directory under `instances/` (gitignored) containing a
generated `configuration.yaml`, a seeded `.storage`, the logs, and a
`harness.json` recording how it was built. Destroying an instance is a single
recursive delete, so nothing is shared with the repo's own `config/`
development instance.

## Why it exists

Unit tests cover the calculation and the configuration handling, and
`scripts/develop` gives one hand-configured instance to click through. Between
those two sits a class of failure neither reaches:

- a selector schema Home Assistant core rejects at render time, so the form
  returns HTTP 400 and the user sees nothing
- a menu step id with no matching `async_step_*` handler behind it
- an entity that ends up filed under the wrong config subentry, or none
- a migration that runs but does not persist
- a learned value that comes out pinned at a probability bound

All of those need a real instance, real storage and the real frontend API.

## How this repo uses it

ha-harness is a dev dependency (`uv sync --extra dev`), pinned to a
[PyPI release](https://pypi.org/project/ha-harness/). Its version is its own
(`YEAR.MONTH.PATCH`) and says nothing about Home Assistant, but each release
pins `homeassistant` and `pytest-homeassistant` exactly, so moving the
ha-harness pin moves those two (and the companion pins beside them) in the
same change. That puts the tests on a newer Home Assistant than the minimum in
`hacs.json`.

The profiles it ships are `family` (the default: two adults and three
children in nine rooms, with a TV on a timer, a motion sensor that drops out
and an appliance that sticks on), `couple`, `home` and `minimal`. Anything
else is a profile in YAML passed by path (`--profile ./my-house.yaml`).
Profiles belong to ha-harness; this repo doesn't keep its own.

| Layer | Where | Knows about Area Occupancy Detection? |
| --- | --- | --- |
| The core: profiles, household, mock devices, history, backfill, live simulation, scoring, snapshots | the `ha-harness` package | No. |
| The bundled `aod` plugin: seeds the integration for the profile, names its Occupancy Status for `score` | `harness.plugins.aod`, in ha-harness | Its config keys only, spelled out, since a downloaded release can't be imported. |
| This repo's tooling: legacy entries, `--seed-db`, the room tracker replay, `verify`, `shots`, upgrade testing | `harness_aod/` | Yes. It imports the integration freely. |

`pyproject.toml` registers `harness_aod:plugin` as `aod` under
`[tool.harness.plugins]`, which replaces the bundled plugin, so `--with aod`
here gets all of the tooling below. `scripts/harness plugins` lists what can
be installed. Changes to the core go to ha-harness as pull requests with
tests, not into this repo.

Everyday use:

```bash
scripts/harness new                            # the family's nine rooms, 14 days lived through HA
scripts/harness new --seed-db                  # the same in seconds, history written into the DB
scripts/harness new --entry-version 18         # a pre-subentry entry, so startup runs the migration
scripts/harness new --name rel --with aod@latest   # the newest release instead of this checkout
scripts/harness verify                         # build, run every check, report, delete
```

## What this repo adds _(aod)_

### The config entry

The bundled plugin writes one subentry per area at the entry version the
installed code writes, with the household's people set up for sleep
detection, Wasp in Box in the bathrooms and, for `family`, away mode on the
vacation switch. Only the keys a profile actually decides are written;
everything else is left absent so the integration's own defaults apply, which
is a standing test that those defaults hold.

Writing the entry is also the only way to get a **historical** entry
version: the config flow can only ever create one at the current
`CONF_VERSION`, so testing the v18 to v19 migration means fabricating a
v18-shaped entry whose areas are still in the legacy `areas` list:

```bash
scripts/harness new --entry-version 18
```

### Database seeding

`new --seed-db` (and always `verify` and the upgrade tests) writes the history
straight into the integration's SQLite database instead of living it through
Home Assistant. Seconds instead of minutes, but only the inputs exist:
accuracy, the shadow learners and health start empty, and Home Assistant's
own history and statistics have nothing in them. The household's devices
(phones, sleep sensors, vacation mode) have no recorder history, so sleep and
away mode only learn from what happens after start; use the backfill (the
default) whenever sleep matters.

Rows go into the integration's old `intervals` table. Since 2026.12.1 the
integration only reads that database to seed its statistics on the upgrade
(see [Where learning is kept](learning-storage.md)), so a seeded instance
starts exactly like an upgraded install: the first start copies the file,
restores its saved state, and the first analysis seeds every series from the
copy. The file itself is never written. The database is stamped with
`DB_SCHEMA_VERSION`, so the copy is adopted rather than judged stale and
recreated.

`--no-priors` seeds the intervals but not the priors they imply, which is the
state a real install is in before its first analysis run.

### Grading the room tracker

To grade the [room tracker](room-tracker.md) on a recording as a home would
run it (shipped defaults, its own daily fit, the live filter and the on/clear
decision) next to the recorded Occupancy Status, and to refit the shipped
defaults from instances' truth:

```bash
python scripts/fit_tracker_defaults.py evaluate instances/family
python scripts/fit_tracker_defaults.py fit instances/a instances/b
```

The replay itself is `harness_aod/tracker_replay.py`. It reads the instance's
recorder and `truth.jsonl` with ha-harness's public scoring helpers.

## Verification

`scripts/harness verify` builds an instance, runs every check and prints a
report. Nothing raises on a failure, so one run reports every problem rather
than only the first, and the exit code is non-zero if any check failed.

| Check | What it holds the integration to |
| --- | --- |
| `entry_loaded` | The seeded entry set up without error. |
| `migration` | A legacy-seeded entry reached the current version, dropped the legacy key, and has one subentry per area. |
| `mock_sensors` | Every entity the config points at exists. |
| `entities` | Every area exposes its entities and none are unavailable. |
| `sensor_response` | Turning a motion sensor on raises that area's probability. |
| `options_flow` | Every reachable options-flow step renders. |
| `subentry_flow` | Every reachable step of an area's reconfigure flow renders. |
| `export_config` | The `export_config` service returns every area with its configured sensors. |
| `analysis` | `run_analysis` completes and derives a prior for every area that is not pinned at a bound. |
| `subentry_linkage` | Each area's entities are filed under that area's subentry, and the aggregates are not. |
| `transitions` | Adjacency rows name real areas (not Home Assistant area ids), and the analysis learned transitions from the seeded history. |

The flow checks walk the menu graph breadth-first, starting a fresh flow for
each path -- a flow is a state machine, so stepping into one spoke rules out
its siblings. Only menu navigation is ever submitted, never form data, so the
walk cannot change the instance's configuration.

## Upgrade testing

`--entry-version 18` tests one thing: that the current code migrates an entry
the *harness* fabricated in the old shape. It cannot catch the upgrade bugs
that matter most, the ones in state a previous release actually wrote: the
config entry its config flow produced, its persisted stores, its database,
and the entity registry after a user has renamed and enabled things. Before
every release, run the real thing:

```bash
# Once per base release: install 2026.8.1's code, let it live a little
scripts/harness upgrade-base --from 2026.8.1

# Then as often as needed: restore that baseline, upgrade, diff
scripts/harness upgrade --to next
scripts/harness upgrade --to working       # the working tree, symlinked
```

`upgrade-base` builds `instances/upgrade` like this:

1. Installs the `--from` ref's integration as a real copy of
   `git archive <ref>`, not the usual symlink to the working tree.
2. Boots once to onboard (`dev` / `devpassword`) and create the recorder
   schema, then backfills the profile's synthetic history into the
   **recorder** rather than the integration's database, so the old code
   imports and learns it itself. Two floors are added so floor sensors exist.
3. Adds the integration through that version's **real config flow**. Each
   form's schema comes back from Home Assistant, and every field the
   profile's area config has a value for is filled in (inside collapsible
   sections too). A few hand-set values are layered on top so the migration
   has to carry them: a custom decay half-life and threshold, a custom motion
   timeout, an area excluded from "All Areas", an inverted door, a minimum
   prior override and wasp-in-box. Config keys the old flow has no field for
   are listed and skipped.
4. Adds a person with sleep detection through the options flow.
5. Makes the changes a user would: enables two areas' diagnostic entities,
   renames and re-ids the "All Areas" occupancy sensor, and moves a threshold slider.
6. Walks the house live (motion on, area by area) so the trajectory tracker,
   statistics and shadow learners have real ticks, then runs the analysis.
7. Captures everything below as `captures/baseline.json` and snapshots the
   stopped instance to `instances/upgrade@baseline`.

`upgrade` restores `instances/upgrade@baseline` (skip with `--no-restore`),
swaps in the `--to` ref, boots it, lets it run for `--settle` seconds, runs
the analysis, captures again, and writes
`captures/baseline--<ref>.md`. It compares:

| Area | Flagged when |
| --- | --- |
| Config entry | An area's stored value changed or disappeared (including areas moving into subentries), or the people config changed. |
| Entity registry | An entity lost its registry entry, or its entity id, name, or enabled/hidden state changed. Keyed by unique id; a unique-id change is reported as a re-key. |
| Entity states | An entity that had a state became `unavailable`/`unknown`. |
| Services | A service disappeared. |
| Persisted stores | A store vanished or lost a non-empty field (fusion, accuracy). Stores the integration deletes on purpose (`RETIRED_STORES`: the online prior and shadow likelihoods, from 2026.12.1) are listed as retired, not flagged. |
| Integration database | Never flagged. Row counts, metadata and priors are reported so a deliberate `DB_SCHEMA_VERSION` reset is visible. |
| Diagnostics | The download fails. |
| Log | Any `ERROR`, or any `WARNING` from the integration, since the upgraded boot. |

Additions are reported but never flagged: new entities, stores and config
keys are what an upgrade is for. When the target writes the working tree's
`CONF_VERSION`, the standard [checks](#verification) run afterwards too
(`--no-checks` skips them), so the `migration` and `subentry_linkage` checks
hold a real old entry to the same bar as a fabricated one. They encode the
working tree's expectations, so they are skipped for any other target.

`scripts/harness upgrade --to <the base's own tag>` is the null test: it
should report no red flags, which is what shows the diff does not cry wolf.
The exit code is non-zero on any red flag or failed check, and the upgraded
instance is left running to poke at.

The config-flow driver speaks the 2026.7-2026.8 single-entry wizard (an
area wizard, then an `add_area` / `finish_setup` menu). Once a release using
subentries becomes the base, `run_config_flow` in `harness_aod/upgrade.py`
needs a subentry-flow branch.

## Documentation screenshots

Screenshots rot: the config flow changes, the pictures do not, and a reader
following a walkthrough goes looking for a button that moved two releases ago.
`scripts/harness shots` re-takes them from a seeded instance, so refreshing the
whole set after a UI change is one command:

```bash
scripts/harness new --name shots --profile family --days 14 --detach
scripts/harness shots --name shots
scripts/harness destroy --name shots
```

It needs Playwright, which is an optional extra (`uv sync --extra shots`);
everything else in the harness works without it. The shot list lives in
`harness_aod/screenshots.py` — each entry is the clicks to reach a screen and
the element to crop to. `--only <name>` re-takes a single one.

Because the shots come from a seeded instance, they show a populated
installation rather than an empty one: nine areas with their devices and
entities, learned values in the summaries, and a live preview with a real
number in it.

## Adding a check

Checks live in `harness_aod/verify.py` and return a `Result`. A live check takes
the instance and a client and is added to `LIVE_CHECKS`. A stopped check takes
only the instance, runs after shutdown (for anything that reads `.storage`),
and is added to `STOPPED_CHECKS`.

The client in ha-harness (`harness.client`) is a small stdlib-only REST
wrapper with helpers for states, services, config entries and the three flow
managers, so a check usually needs no HTTP of its own.
