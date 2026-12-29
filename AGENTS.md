# AGENTS.md

This file provides guidance to coding agents (Claude Code, Cursor, Codex, and others) when working with code in this repository.

## Project Overview

Area Occupancy Detection is a Home Assistant custom integration that intelligently detects room occupancy. It starts from a learned prior for the room and the hour, then adds each active sensor's weighted evidence in log-odds (a logistic model, not Bayes' theorem), so it combines multiple sensor inputs (motion, media devices, appliances, environmental sensors) with learned historical patterns to provide probabilistic occupancy detection.

The integration learns from your patterns over time, uses decay functions to handle stationary occupancy, and provides both binary occupancy status and probability sensors that automations can use.

## Development Commands

### Tools: prefer the file tools over the terminal

Use the editor's own tools for files and keep the terminal for running programs. Shell edits are opaque to review, and every unmatched shell command stops to ask the user for approval.

- **Read** files with the Read tool (use its offset and limit for a range), not `cat`, `head`, `tail` or `sed -n`.
- **Search** with the Grep and Glob tools where you have them, not `grep`, `find` or `rg` in the terminal.
- **Change** files with Edit (an exact replacement) or Write (a new file), not `sed -i`, `awk`, `echo >`, or `cat <<EOF` and `python - <<EOF` scripts. A script is only for a genuinely bulk mechanical change across many files, and say so when you use one.
- **Run** things in the terminal: `uv run ...`, `scripts/...`, `git` and `gh`.
- **One plain command per call.** Don't `cd` (the shell already starts at the repo root and a `cd` persists), don't chain with `&&` or `;`, and don't pipe through `tail` or `grep` to trim output. Allow-lists match a call as a whole, so a compound command prompts even when each part is allowed. Use the tool's own flags instead (for example `uv run basedpyright --level error`), or read the full output.
- **Scratch files** (diffs, JSON dumps, drafts of comments or release notes) go in the session's scratchpad directory, never in the repo.

### Environment Setup

```bash
# Bootstrap environment (installs uv, creates venv, installs dependencies, sets up pre-commit)
scripts/bootstrap

# Manual setup if not using devcontainer
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run: scripts/bootstrap
# 3. Activate: source .venv/bin/activate
```

### Code Quality

```bash
# Lint, format and type-check (ruff format, ruff check --fix, basedpyright)
scripts/lint

# Manual linting
uv run ruff format .
uv run ruff check . --fix
```

### Testing

```bash
# Run all tests with coverage report
scripts/test

# Run specific test file
uv run pytest tests/test_area_area.py

# Run with verbose output
uv run pytest -v

# Run specific test within a file
uv run pytest tests/test_area_area.py::TestAreaMethods::test_probability_with_entities -v
```

### Throwaway Home Assistant instances

`scripts/harness` builds disposable Home Assistant instances seeded with a
config entry, matching HA areas, mock sensor entities and synthetic learned
history, then runs end-to-end checks against the real frontend API. Use it
for anything unit tests cannot see: config/options/subentry flow schemas the
frontend rejects, entity-to-subentry filing, migrations that run but do not
persist, or learned values coming out pinned.

```bash
scripts/harness profiles                      # what can be built: family (default), couple, home, minimal
scripts/harness new                           # the family's nine-room house, 14 days lived through HA (backfill), started
scripts/harness new --entry-version 18        # seed a pre-subentry entry so startup migrates
scripts/harness new --name rel --with aod@latest   # the newest release instead of this checkout (@pre, @<tag>, @ref:next)
scripts/harness new --name showcase --profile family --days 30 --detach  # a month, for the Occupancy page (family has a TV on a timer, a dropping-out and a stuck sensor)
#   new/start/restore keep the sensors moving through the routine while it runs
#   (input_boolean.harness_pause_simulation pauses; --no-simulate opts out)
scripts/harness simulate --name showcase --speed 30   # foreground replay at speed (start it --no-simulate)
scripts/harness snapshot --name showcase --label month   # keep a long backfill (one file, instances/snapshots/)
scripts/harness restore month --name showcase --force --detach   # replace it from the snapshot, backfilling only the gap since
scripts/harness verify                        # build, run every check, report, delete
scripts/harness upgrade-base --from 2026.8.1  # live on a real release (its own config flow)
scripts/harness upgrade --to next             # restore that, upgrade, diff; run before every release
scripts/harness destroy --name dev            # or clean up by hand
```

Instances live in `instances/` (gitignored) and are entirely self-contained;
they never touch the repo's own `config/`. The core is the separate
[ha-harness](https://github.com/Hankanman/ha-harness) package (a dev
dependency, versioned like Home Assistant); change it there with a PR and
tests, not here. AOD-specific tooling goes in `harness_aod/`, registered as
the `aod` plugin in `pyproject.toml`. See
[`docs/docs/technical/dev-harness.md`](docs/docs/technical/dev-harness.md)
for what this repo adds and how to add a check.

### Development Environment

This project uses a **devcontainer** that provides a standalone Home Assistant instance. When opening in VS Code, accept the devcontainer prompt to get:
- Pre-configured development environment
- Home Assistant running with `config/configuration.yaml`
- All dependencies installed
- Pre-commit hooks configured

## Architecture

### High-Level Structure

The integration uses a **single-instance coordinator architecture** that manages multiple areas:

```
AreaOccupancyCoordinator (global singleton)
├── Statistics and Stores (what has been learned)
├── IntegrationConfig (global settings)
└── areas: dict[str, Area]
    └── Area (per-room instance)
        ├── AreaConfig (sensors, weights, thresholds)
        ├── EntityManager (tracks sensor states and evidence)
        ├── Prior (learned probabilities)
        └── Purpose (room type and decay settings)
```

### Where Code Lives

Under `custom_components/area_occupancy/`, code is grouped by what it does:

| Folder | What's in it |
|---|---|
| `area/` | An area, and the all-areas and floor aggregates |
| `data/` | The core model: sensors as evidence, decay, purposes, configuration |
| `learning/` | Priors, likelihoods, fusion, forecasts, house context, and where they're stored |
| `tracker/` | The room tracker and the closed-door hold |
| `whole_home/` | The experimental whole-home model: its starting values, the model, the on/off rule, how it reads sensors (live and from the recorder) what it learns daily, and `live.py`, which runs it beside today's maths and replaces the published figures while House settings' switch is on (#1235) |
| `activity/` | Detected activities, tags and suggestions |
| `health/` | Sensor and pipeline health |
| `floor_plan/` | The plan's format, rooms, doors, devices, pictures, public API |
| `panel/` | The Occupancy page's websocket commands; the page itself is `frontend/panel/` |
| `flow/` | The settings forms, which Home Assistant finds through `config_flow.py` |
| `integrations/` | Code about one other integration, such as `bermuda/` |
| `radio/` | What a radio tells AOD, whichever integration passes it on: `ble/`, and shared position maths |

Home Assistant looks for some files by name (`config_flow.py`, `diagnostics.py`, `repairs.py`, the platforms), so they stay at the top. Keep a new folder's `__init__.py` to its docstring: importing a package from it makes import loops.

### Key Concepts

**Multi-Area Management**: A single coordinator manages all configured areas. Each area has its own device in Home Assistant with associated entities (sensors, binary sensors, numbers).

**Entity Types**: Sensors are classified by `InputType` (MOTION, MEDIA, APPLIANCE, DOOR, WINDOW, ENVIRONMENTAL, POWER, WASP). Each type has different probability contributions and weights.

**Bayesian Calculation**: The core algorithm combines:
- **Prior probabilities**: Learned from historical patterns (time-of-day, day-of-week)
- **Sensor evidence**: Current state of all sensors with type-specific weights
- **Decay**: Gradual probability reduction when no new evidence arrives
- Result: A probability (1-99%) that updates continuously

**Where Learning Is Kept**: hourly totals in Home Assistant's long-term statistics, live state and results in JSON Stores (see `docs/docs/technical/learning-storage.md`). The old SQLite database (`area_occupancy.db`) went in 2027.1.1 (#721): nothing reads it, and only removing the integration deletes it.
- `learning/occupancy_statistics.py`, `learning/prior_statistics.py`: occupied and observed time per hour, and the priors computed from them
- `learning/likelihood_statistics.py`, `learning/sensor_statistics.py`: each sensor's hourly sums, and the likelihoods computed from them
- `learning/statistics_store.py`: reading and writing the recorder's statistics
- `learning/learned_state.py`: the Store that restores priors, likelihoods, decay and evidence at startup
- `learning/recorder_seed.py`: seeds a new area or sensor from the recorder's history

**Analysis Pipeline**: Every hour, `run_full_analysis()` runs 10 steps in order. A step that fails is logged and the rest still run:
1. Sensor health check → per-entity anomalies raised as HA repair issues
2. Recalculate priors → areas and zones, from long-term statistics
3. Learn likelihoods → each sensor against the area's occupied time
4. Seed transitions → once, adjacent-area movement from the recorder's history
5. Shadow metrics → accuracy against the ground truth, learned fusion weights
6. Learn activities → fit the detected-activity model
7. Pipeline health check → per-area calculation anomalies as repair issues
8. Refresh coordinator → publish the new probabilities
9. Save the learned state
10. Distance sensors check → a repair when Bermuda's are off and would be used

### Critical Files

- `coordinator.py`: Main coordinator managing lifecycle, timers, and multi-area orchestration
- `source_entities.py`: Listens to every area's sensors, and follows their entity id changes
- `orphaned_areas.py`: Removes what areas deleted in Home Assistant leave behind, at set-up
- `area/zones.py`: All Areas and each floor, with their members and statistics keys
- `tracker/room_trackers.py`, `tracker/door_holds.py`: Each area's room tracker and decision, and its closed-door holds
- `area/area.py`: Per-area logic, encapsulates configuration, entities, priors, and calculations
- `data/entity.py`: Entity tracking, state management, evidence detection (380+ lines)
- `learning/analysis.py`: Orchestrates the full analysis pipeline
- `learning/analysis_schedule.py`: The analysis timer, first run, back-off and one run at a time
- `learning/area_statistics.py`: Seeds the areas' and zones' statistics and puts likelihoods in use
- `learning/prior.py`: Prior probability calculations from historical patterns
- `data/config.py`: Configuration management for both integration-level and area-level settings
- `data/decay.py`: Time-based probability decay implementation
- `data/purpose.py`: Room purpose definitions (social, work, sleep, etc.) with default decay settings
- `learning/transitions.py` + `learning/adjacency.py`: Live room-to-room transition counts, and the snapshot of configured neighbours
- `learning/recorder_seed.py`, `learning/prior_statistics.py`, `learning/sensor_statistics.py`: What is learned and where it is kept
- `utils.py`: Sigmoid/logit-space probability calculations, state mapping utilities

### Configuration Flow

The integration uses Home Assistant's config flow with a **subentry-per-area architecture** (`CONF_VERSION` 19 and later):
- Each area is a config subentry of the single entry; `config_helpers.iter_area_subentries()` is the only place that knows this, so callers iterate areas without caring how they are stored
- Each area's subentry data contains: `area_id`, sensor lists, weights, thresholds, decay settings
- `AreaSubentryFlowHandler` provides the native add/reconfigure/delete on the integration page; the options flow keeps the same wizard for area management plus global settings and people
- Per-area entities are registered with `config_subentry_id` so devices and entities group under their area
- The pre-19 shape (`config_entry.data[CONF_AREAS]`, a list) only survives in `migrations.py`
- Changes trigger `async_update_options()` which handles area lifecycle (create/update/delete)
- Validation and list transforms that do not need `hass` live in `config_helpers.py` (`validate_area_config`, `validate_threshold`, `validate_decay_half_life`, `apply_symmetric_adjacency`, `update_area_in_list`, duration conversion, shared `THRESHOLD_*`/`WEIGHT_*` bounds). Every writer of area configuration (the flows, the threshold `number` entity, any future service or websocket API) must validate through it rather than re-implementing rules

### State Management

**Entity State Tracking**:
- Single state listener for all entities across all areas (`SourceEntities.async_track` in `source_entities.py`)
- On state change, finds affected areas and checks if entity has new evidence
- Triggers coordinator refresh only if setup is complete and evidence detected

**Timers**:
- **Decay timer**: Every 10 seconds, refreshes if any area has decay enabled
- **Analysis timer**: Every hour, runs the full analysis pipeline
- **Save timer**: Every 10 minutes, saves the Stores

### Testing Architecture

Tests use `pytest-homeassistant`, Home Assistant's official test package (its version must match the `homeassistant` pin), with extensive mocking:
- `tests/conftest.py`: Shared fixtures for Home Assistant and the coordinator
- Coverage: 85% enforced in CI (`fail_under` in pyproject.toml); aim for 90%+ on core calculation modules
- Tests organized by component: area, coordinator, statistics, entities, config flow, etc.
- Mock Home Assistant services, entity states, recorder data
- Use `pytest-cov` for coverage reporting
- `tests/test_harness_aod.py` covers the AOD plugin and tooling (the core's
  own tests live in ha-harness). The instance-level checks run through
  `scripts/harness verify`, not pytest
- The frontend has its own tests in `tests/frontend/`, run with
  `node --test tests/frontend/` (also in CI)
- The panel's source runs in the browser as it is, so editing it needs no
  build. Only the release zip carries it bundled: `scripts/release-zip` builds
  and checks that zip, in CI for every PR and again for each release

## Dependency Rules

- No runtime npm dependencies.
- One npm dev dependency: esbuild, at an exact version, which bundles the
  Occupancy page for a release. Install it with `npm ci --ignore-scripts`.
  Don't add others: write our own minimal code instead.
- Third-party code copied into the repo keeps its LICENSE, records the
  upstream commit SHA it came from and a short review note, and is updated only
  by a deliberate PR.
- Every `uses:` in a workflow is pinned to a full commit SHA, with the version
  (or branch) in a trailing comment. Dependabot keeps the pins up to date.

## Important Development Notes

### Recorder Reads

Reading the recorder's history or statistics blocks, so it runs in the recorder's own executor, never in the event loop:
```python
await get_instance(hass).async_add_executor_job(read)
```

The recorder raises `SQLAlchemyError` when a read fails; catch it and keep the last learned values.

### Configuration Migrations

When updating `CONF_VERSION`, implement migration in `migrations.py`. Migrations must:
- Handle both data and options dicts
- Preserve all user settings
- Log migration steps
- Be idempotent (safe to run multiple times)

`CONF_VERSION` is the config-entry format only: bumping it never touches what has been learned. The Stores have their own format; a key added to one must be optional when read, and an older version must still be able to read what a newer one writes.

### Entity Evidence

Entity evidence is detected by comparing current state to previous state and checking against active states:
```python
entity.has_new_evidence()  # Returns True if entity state changed and is now "active"
```

This prevents unnecessary coordinator refreshes and ensures decay works correctly.

### Time Handling

The integration uses timezone-aware datetimes throughout:
- Store and compare in UTC: `to_utc(dt)` from `time_utils.py`
- Convert to local for bucketing/display: `to_local(dt, timezone)`
- Time priors are bucketed by local time (day-of-week, hour) for accurate pattern learning

### Virtual Sensors

"Wasp in Box" is a virtual sensor for bathrooms: when someone enters (door closes) with no motion, it maintains high occupancy probability. Useful for rooms where motion sensors can't see the entire space.

### Performance Considerations

- Nothing slow runs per tick: totals are counted in memory, and only completed hours are written
- The analysis reads hourly rows, not raw states; raw history is only read to seed a new series
- Correlation analysis requires minimum 50 samples for reliability

### Issues Before Pull Requests

Every pull request needs an issue first (see `CONTRIBUTING.md`). For agents this means:

- **Don't open a pull request for work that has no issue.** Search the open issues first, and if one fits, work from it and link it in the PR body (`Closes #N`, or `Part of #N` for one step of several).
- **A new feature or behaviour change with no agreed issue: propose it, then stop.** Draft a feature-request issue (the problem, the proposed solution, alternatives, open questions) and leave it for the maintainer to discuss. Don't write the code until the approach is agreed in the issue. If you're asked to build something that conflicts with an open pull request or issue, say so before starting.
- **A bug fix:** a bug issue, however short, comes first, so the fix has a record of what was wrong.
- **Exceptions:** Dependabot updates and the maintainer's release PRs (which merge `next` into `main`).
- **UI changes:** add screenshots at 1080p (a 1920×1080 viewport) to the PR body.
- **Keep each pull request to one concern and a few hundred changed lines of code** (tests and lock files aside). Past about 500, split it.
  - **A larger feature is a series of PRs**, each `Part of #N`, each working on its own and leaving `next` releasable. Plan the steps in the issue before starting.
  - **A bug found along the way** gets its own issue and PR, not a commit in an unrelated one.
  - **Don't mix in refactors, renames, reformatting or dependency bumps.**

  Check the size before opening a PR (`git diff --stat origin/next...HEAD`; in a fork, fetch the upstream repository's `next` and compare with that), and split rather than explain.

### Branch and Release Strategy

- Two-line model since 2026-07: `main` holds the current stable release only; `next` is the integration branch
- Feature and fix branches PR to `next` and are squash-merged; `next` merges to `main` with a merge commit when a stable release is cut
- Pre-releases are tagged from `next`, never from `main`
- A repository ruleset requires PRs to `main`; the historical `dev`/`preview` flow is retired
- Versioning is CalVer: `YYYY.M.N` (e.g. `2026.7.1`), with `-preN` suffixes for pre-releases
- Version stored in three files that must always match: `pyproject.toml`, `const.py` (`DEVICE_SW_VERSION`), and `manifest.json` — the release workflow hard-fails if `manifest.json` doesn't equal the release tag
- GitHub Releases are the changelog of record (`CHANGELOG.md` is retired); release notes are hand-written narrative
- Pre-releases are published with the GitHub prerelease flag and soak on the maintainer's install before GA

### Pre-commit Hooks

Pre-commit runs ruff formatting and linting automatically. If it fails:
1. Review the changes it made
2. Stage the changes: `git add -u`
3. Commit again

### Code Style

- Use ruff for formatting and linting (matches Home Assistant core standards)
- basedpyright type-checks `custom_components/area_occupancy` (config in `pyproject.toml`, recommended mode). Findings that existed when it was added are in `.basedpyright/baseline.json`, so only new ones fail. Fix some and shrink the baseline with `uv run basedpyright --writebaseline`; don't add suppressions to hide new findings. `Any` is allowed, as in Home Assistant's own APIs.
- Full type annotations required
- The dev/test environment runs Python 3.14 (`.python-version`, required by the pinned `homeassistant` test dependency). Shipped code must import on the Python of the oldest supported HA: `hacs.json`'s minimum, HA 2026.11.0, needs 3.14, so `[tool.ruff] target-version = "py314"` (and PEP 758's unparenthesised `except`) is safe. Lowering the HA minimum below a 3.14-only release means lowering the target too
- Google-style docstrings for public APIs
- Log at appropriate levels: debug for internals, info for user-visible events, warning/error for issues
- Use `_LOGGER` from module-level `logging.getLogger(__name__)`

## Common Workflows

### Adding a New Sensor Type

1. Add `InputType` enum value to `data/entity_type.py`
2. Add default probabilities to `const.py`
3. Update `EntityFactory` in `data/entity.py` to handle new type
4. Add configuration keys to `const.py` (e.g., `CONF_NEW_TYPE_SENSORS`)
5. Update the settings forms in `flow/schemas.py` to allow sensor selection
6. Add weight configuration (e.g., `CONF_WEIGHT_NEW_TYPE`)
7. Write tests

### Modifying Probability Calculation

1. Core calculation is a sigmoid/logit-space model in `utils.py::sigmoid_probability()`, combined via `presence_probability()`, `environmental_confidence()`, and `combined_probability()`; entrypoint is `Area._base_probability()` in `area/area.py`
2. Prior calculation in `learning/prior.py`
3. Decay implementation in `data/decay.py`
4. Evidence detection in `data/entity.py::Entity.has_new_evidence()`
5. Update tests in `tests/test_utils.py` or similar
6. Ensure 100% coverage for calculation changes

### Debugging Learning Issues

Download the diagnostics first: `storage`, and each area's `prior_statistics` and `sensor_statistics`, say what has been seeded and written. Enable debug logging in Home Assistant's `configuration.yaml`:
```yaml
logger:
  default: info
  logs:
    custom_components.area_occupancy: debug
```

Check for:
- `Step N: … FAILED` lines, with a traceback
- `Prior for area … deferred`: not enough observed time yet
- A sensor's `analysis_error` (insufficient data)
