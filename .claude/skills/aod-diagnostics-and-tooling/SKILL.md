---
name: aod-diagnostics-and-tooling
description: Use when you need to MEASURE what Area Occupancy Detection is actually doing instead of guessing — downloading and reading the HA diagnostics export, interpreting a health/repair issue, or reading hourly-analysis debug logs. Load this before answering "why is this area stuck occupied", "is the prior learned correctly", "what does this repair mean", or "how do I reproduce this probability by hand".
---

# AOD Diagnostics and Tooling

## What this covers

The three instruments this project has for observing real runtime state
instead of eyeballing code: the HA **diagnostics export** (a JSON snapshot,
no debug logging required), the **health/repairs system** (structured
anomaly detection, not just log noise), **debug log** interpretation (which
lines mean what during the hourly analysis pipeline).

## When NOT to use this

For the underlying Bayesian math those numbers come from (sigmoid pipeline,
logit combination, decay formula), use `aod-math-reference`. For
*why* a number is wrong and how to fix the code, use
`aod-debugging-and-history`. For where learning is kept, see `aod-architecture-and-config`. For the
open-ended campaign to actually improve prior/likelihood accuracy using
these tools, see `aod-debugging-and-history`.

---

## 1. The diagnostics export

**How to download**: Home Assistant UI → **Settings → Devices & Services**
→ click the **Area Occupancy Detection** integration card → **⋮** menu →
**Download diagnostics**. Produces a JSON file. Implemented in
`custom_components/area_occupancy/diagnostics.py`
(`async_get_config_entry_diagnostics`); user-facing walkthrough already
exists at `docs/docs/technical/diagnostics.md` — this section is the
ground-truth field reference, cross-checked against the source.

Each area subsection is captured in its own `try/except`
(`diagnostics.py:_area_snapshot`) — if one subsection fails, you get a
sibling `<section>_error` key instead of losing the whole dump. That design
choice matters when triaging: a partial diagnostic is still useful, read
past the error key for the rest.

### Top-level shape

```
{
  "integration": { ... },
  "areas": [ { ... one per configured area ... } ],
  "storage": { ... }
}
```

### `integration`

| Field | Meaning |
|---|---|
| `version` | `DEVICE_SW_VERSION` (matches `manifest.json`) |
| `config_version` / `config_version_minor` | Config-entry schema version (`CONF_VERSION`/`CONF_VERSION_MINOR`) — a *different* versioning axis from the release version, used by `migrations.py` |
| `entry_id` / `entry_title` | HA config entry identifier and label |
| `setup_complete` | `true` once the coordinator finished its first analysis cycle |
| `area_count` | Number of configured areas |
| `sleep_start` / `sleep_end` | Configured sleep window (integration-level) |
| `people_count` | Number of configured people for sleep-presence tracking |

### `areas[]`

Each entry has `area_name`, `area_id`, `purpose`, `threshold`, then these
subsections:

#### `current`

The live snapshot at the moment the diagnostic ran.

| Field | Meaning |
|---|---|
| `probability` | `area.probability()` — computed occupancy probability, 0.0-1.0 |
| `occupied` | `probability >= threshold` |
| `decay_factor` | Average decay multiplier across all entities |
| `active_entity_count` / `decaying_entity_count` / `entity_count` | Sensor counts |
| `adjacency` | Present only if the adjacent-areas feature has fired this tick — see below |

**`adjacency` sub-block** (shipped in PR #454, merged 2026-07-06 — now on
`main`. Omitted entirely, not a null field, when there's no boost/modifier
yet — e.g. before the first `update()` tick, or the area has no configured
neighbours):

| Field | Meaning |
|---|---|
| `boost.fired` | Whether the transition lookup ran for this area this tick. The `boost` block is only present when the area's own presence sensor turned on within 60 s after the most recent departure from another area and is still on; `fired` with a `logit_contribution` of 0 means the lookup ran but found no reason to raise the area |
| `boost.trajectory_prev` / `trajectory_prev_prev` | The 2-hop trajectory used to look up the transition probability: the two areas, other than this one, most recently left within the 300 s window. An area is left when its motion, media and sleep sensors go quiet, not when its probability drops below the threshold |
| `boost.hour_of_week` | 0-167 bucket (day-of-week × 24 + hour) used for the lookup |
| `boost.raw_probability` | The learned/fallback transition probability before gain is applied |
| `boost.fallback_level` | Which of the 6 smoothing levels answered the lookup — `2hop_hour_of_week`, `2hop_hour_of_day`, `2hop_unbucketed`, `1hop_hour_of_week`, `1hop_unbucketed`, or `static_default` (the constant `DEFAULT_INFLUENCE_WEIGHTS["adjacent"] = 0.3`, observed/total forced to 0 to signal "no learned data") |
| `boost.observed_count` / `total_count` | How many observations backed the chosen level |
| `boost.logit_contribution` | `ADJACENCY_BOOST_GAIN (0.5) * max(0, logit(raw_probability) - logit(0.5))`, and 0 at `static_default` — the actual amount added to the area's logit-space probability this tick. Never negative |
| `decay_modifier.fired` | Whether a decay half-life stretch was applied |
| `decay_modifier.silence_score` | Σ over silent neighbours of `(1 - P_neighbour_lagged) * P(target→neighbour \| trajectory)`, clamped to [0,1] |
| `decay_modifier.decay_modifier` | `min(1 + 0.75*silence_score, 1.75)` — the multiplier stretching this area's decay half-life (max +75%) |
| `decay_modifier.silent_neighbours[]` | Per-neighbour `(neighbour, lagged_probability, transition_probability)` breakdown — read this to see *which* neighbour is holding this area's decay open. `transition_probability` is 0 for an exit with nothing learned (`static_default`) |

A `boost.fallback_level` of `static_default` with `observed_count`/`total_count`
both 0 means the adjacency feature has no learned data for that pair yet.
Since #565 that has no effect: `logit_contribution` is 0, and such an exit
counts as 0 in `silence_score`. On 2026.9.2 and earlier the 0.3 default was
used as a real probability (a −0.42 logit boost, and a 0.3 exit weight in
`silence_score`), so a `static_default` row with a non-zero
`logit_contribution` comes from an old version.

#### `prior`

From `Prior.diagnostic_snapshot()` (`learning/prior.py`) — surfaces which term
is driving occupancy, most useful when an area looks "stuck" with no active
evidence:

| Field | Meaning |
|---|---|
| `prior_value` | Effective prior used in the current calculation (post-combination, post-floor) |
| `global_prior` | Long-run learned probability (`null` if not learned yet) |
| `time_prior` | Day-of-week + time-slot specific learned prior |
| `min_prior_floor_applied` | `none`, `purpose`, or `override` — which floor (if any) raised the value. A non-`none` floor here plus a probability sitting suspiciously close to `threshold` is a strong signal the floor (not learned evidence) is what's keeping the area "occupied" |
| `threshold` | Configured occupancy threshold for the area |

A floor can never push the prior to or above `threshold` by itself (capped
at `threshold - 0.01`, see `learning/prior.py`, fix for issue #435) — so if the
area actually reads *occupied* purely from prior with no evidence, that came
from a genuinely learned value, not the floor.

#### `config`

Sensor counts (not entity IDs) per type, decay settings, wasp-in-box
settings, per-type weights, `min_prior_override`, `motion_timeout`. Shape
only — cross-reference `aod-architecture-and-config` for what each value means.

#### `entities[]`

One row per configured sensor:

| Field | Meaning |
|---|---|
| `entity_id` | The HA entity |
| `input_type` | `motion`, `media`, `door`, `temperature`, etc. |
| `weight` | Configured per-type weight (not `effective_weight` — the diagnostic exposes raw `weight`; `effective_weight = weight * information_gain` is computed at calculation time, not persisted here) |
| `prob_given_true` / `prob_given_false` | Likelihoods used in the Bayesian update — learned via correlation analysis if available, else the `EntityType` default |
| `evidence` | Current state contribution: `true` / `false` / `null` (unavailable/unknown) |
| `previous_evidence` | What it was before the last transition — used by `has_new_evidence()` to decide whether to start/stop decay |
| `last_updated` | ISO-8601 UTC timestamp of the last evidence transition |
| `analysis_error` | Why correlation analysis was skipped or failed. Verified exact values (`data/entity_type.py::AnalysisStatus`): `not_analyzed` (hasn't run yet), `motion_sensor_excluded` (by design — motion always uses configured priors, never learned correlation), `analyzed` (ran; check `correlation_type`/`correlation_strength` for the result). Correlation-*failure* strings (`too_few_samples`, `no_occupied_intervals`, etc.) live in `learning/likelihood_statistics.py::CORRELATION_FAILURE_ERRORS`, a different, larger set than the 3-value `AnalysisStatus` enum — don't conflate the two when reading this field |
| `correlation_strength` | Cached learned Pearson correlation or binary-likelihood strength (`null` if not learned) |
| `correlation_type` | `strong_positive`, `positive`, `strong_negative`, `negative`, `none`, or `binary_likelihood` |
| `learned_active_range` | Learned numeric active-range override for environmental sensors (`null` if not learned; a `null` end is open) |
| `learned_gaussian_params` | `mean_occupied`/`std_occupied`/`mean_unoccupied`/`std_unoccupied` for continuous-likelihood sensors (`null` if not learned) |
| `decay.is_decaying` / `half_life` / `decay_start` / `decay_factor` | Current decay state for this entity |

#### `health`

The **cached** output of the last health check (no re-check triggered) —
see §2 for the full issue-type/threshold reference. Same array shape as the
HA Repairs UI shows; `issue_type` distinguishes sensor-scope
(`stuck_active`, etc., with `entity_id`/`input_type` populated) from
pipeline-scope (`insufficient_priors`, etc., both `null`).

### `storage`

| Field | Meaning |
|---|---|
| `backend` | Always `statistics` |
| `migrated_from_database` | Always `true` since 2027.1.1; kept so that the fields stay the same |
| `all_seeded` | Whether every area, sensor, zone and the transitions have been seeded |
| `zones` | Per zone: whether its statistics are `seeded` and `ready` |

Each area's `current` block also has `prior_statistics` and `sensor_statistics`.

### Privacy

Contains: HA entity IDs, current sensor evidence, learned priors/weights,
config shape, area names. Does **not** contain: HA access tokens, user
account info, raw recorder history. Entity IDs/area names are still
user-identifying strings — review before attaching to a public issue.

---

## 2. Health / repairs as a diagnostic

Implemented in `custom_components/area_occupancy/health/monitor.py`. Two
independent check families, both surfaced as HA repair issues
(Settings → Repairs) and both cached into the diagnostics export's
`health` section without re-running:

- **Sensor-scope** (per-entity): `stuck_active`, `stuck_inactive`,
  `unavailable`, `never_triggered`
- **Pipeline-scope** (per-area, `entity_id`/`input_type` both `null`):
  `insufficient_priors`, `stale_intervals_cache`, `slow_analysis`,
  `correlation_failures`

`InputType.SLEEP` is excluded from **all** health checks
(`_EXCLUDED_TYPES`). `media_player.*` entities are exempt from the
`unavailable` check specifically (TVs powering off is normal, not a fault —
this was the #466 complaint).

### Sensor-scope thresholds

| Check | Base threshold | Purpose multiplier | Notes |
|---|---|---|---|
| `stuck_active` — motion | 8h | ×6 sleeping / ×4 relaxing / ×3 working | Was 2h; raised because mmWave/presence sensors legitimately stay on for hours in bedrooms/offices (#465, #468) |
| `stuck_active` — media | 12h | same multiplier table | |
| `stuck_active` — appliance | 24h | same | |
| `stuck_active` — door | 48h | same | |
| `stuck_active` — window | 72h | same | |
| `stuck_active` — cover | 24h | same | |
| `stuck_inactive` — motion | 7 days | none | |
| `stuck_inactive` — media | 14 days | none | |
| `stuck_inactive` — appliance | 28 days | none | |
| `stuck_inactive` — door/window/cover/power | 14 days each | none | |
| `unavailable` | 1h | none | Offline means `unavailable` or gone from HA, not `unknown`. Clock starts when the state listener sees the sensor go offline (or a check first sees it offline) *this HA session*, not persisted `last_updated` — avoids false trips when a source integration is just slow to load at startup. Sensor-scope repairs are taken down by `HealthMonitor.entity_changed` on the sensor's state change, not at the next hourly check |
| `never_triggered` | 7 days | none | Uses persisted `last_updated`; only for `_STUCK_CHECK_TYPES` (binary + power + motion + cover) |

Purpose multiplier table (`_PURPOSE_STUCK_ACTIVE_MULTIPLIER`, applies only
to `stuck_active`): `SLEEPING` ×6 (8h→48h), `RELAXING` ×4 (8h→32h),
`WORKING` ×3 (8h→24h). Purposes not listed use the base threshold
(multiplier 1.0).

### Pipeline-scope thresholds

| Check | Threshold | Grace period |
|---|---|---|
| `insufficient_priors` | No `global_prior` after grace | 7 days (`PRIORS_TRAINING_GRACE_PERIOD`) |
| `stale_intervals_cache` | Cache older than 25h, or never populated past grace | Same 7-day grace for the "never populated" case |
| `slow_analysis` | Last full cycle > 180,000ms (3 min) | n/a — deliberately conservative; large installs can legitimately exceed 30s on a first warm cycle |
| `correlation_failures` | ≥50% of correlatable entities have a real (not soft/expected) `analysis_error` | Same 7-day grace |

### Exemptions / suppression the user controls

- **Ignored repairs survive condition flaps.** If a user clicks "Ignore" in
  HA's Repairs UI, the monitor won't delete-then-recreate the issue when the
  underlying condition briefly clears and recurs (e.g. TV unavailable again
  the next night) — `HealthMonitor._is_ignored()` checks
  `IssueEntry.dismissed_version is not None` and preserves the ignore across
  flap cycles (fix for the pattern behind #472/#473).
- **Integration-level off-switch.** `health_enabled` (coordinator-level
  toggle, PR #472) — when `False`, `clear_all_issues()` deletes every active
  repair without resetting the in-memory unavailable-since clock, so
  re-enabling later doesn't cause every currently-unavailable sensor to trip
  instantly.
- There is **no per-sensor suppression** yet (requested in open issue #466)
  and **no vacation-aware suppression** yet (requested in open issue #485) —
  don't describe either as shipped; re-check with `gh issue view 466` /
  `gh issue view 485`.

---

## 3. Debug log interpretation

Enable per AGENTS.md's standard snippet:

```yaml
logger:
  default: info
  logs:
    custom_components.area_occupancy: debug
```

### Step timings (every hourly analysis cycle)

Each pipeline step logs its own timing
(`learning/analysis.py::_run_step`):

```
Step 2: recalculate_priors completed in 842.13 ms
```

On failure: `Step %d: %s FAILED in %.2f ms` (via `_LOGGER.exception`, so a
full traceback follows). At the end of a full cycle:

```
Full analysis completed: 10/10 steps succeeded in 4213.87 ms
```

or, with failures: `Analysis completed: 9/10 steps succeeded (FAILED: learn_likelihoods) in ... ms`. A cycle cancelled by
`EVENT_HOMEASSISTANT_STOP` mid-run logs
`Analysis cancelled mid-run after ... ms — shutdown in progress` instead —
deliberately not counted toward the slow-analysis health threshold.

The 10 steps are listed in `aod-architecture-and-config`. Re-verify:
`grep -n "total_steps" custom_components/area_occupancy/learning/analysis.py`.

### Prior calculation

One line per area says what the last analysis did (`learning/analysis.py::start_prior_analysis`):

```
Prior for area %s from statistics: %.4f
Prior for area %s deferred: %.1fh observed (warm-up %dh)
```

To check the number, sum the area's hourly rows yourself: occupied over
observed seconds in the last 60 days, up to now (see
`docs/docs/technical/global-prior-flow.md`). A window that stops short of now
is the #483 pattern: it drops time known to be empty and inflates the prior.

---

## 4. The simulator (removed)

The Flask simulator (`simulator/`, `main.py`) and its docs page were removed
in 2026.11.2: they added nothing for users. To check a predicted probability,
compute it by hand from the diagnostics export (see `aod-math-reference`), or
replay recorded sensor timelines through the real classes in a scratch
script.

## Provenance and maintenance

Re-verified 2026-07-06 against `main` at `17b71d2` (post merge-wave; integration
release version is still 2026.5.17 in `pyproject.toml` line 7 /
`manifest.json` line 20 / `const.py` `DEVICE_SW_VERSION` — none of this
wave's merges are in a tagged release yet). `feat/adjacent-areas` (PR #454)
merged into `main` 2026-07-06 — the `adjacency`
diagnostics sub-block, and the six-level transition-lookup smoothing
described in §1 are now on `main` and generally available; the feature
remains unvalidated on real homes (still worth treating as a candidate
signal, not ground truth, until it's watched running for a while).

Re-verification commands, by volatile fact category:

- **Diagnostics export shape**: `sed -n '1,410p' custom_components/area_occupancy/diagnostics.py` (re-read `_area_snapshot`, `_entity_snapshot`, `_adjacency_snapshot`)
- **Health thresholds**: `grep -n "THRESHOLD\|MULTIPLIER" custom_components/area_occupancy/health/monitor.py`
- **Adjacent-areas / PR #454 merge state**: `gh pr view 454 --json state,mergeStateStatus,mergeable` (confirmed MERGED 2026-07-06)
- **Prior quiet-tail fix / PR #491 merge state**: `gh pr view 491 --json state,mergeable`
- **`AnalysisStatus` exact values**: `grep -n "NOT_ANALYZED\|MOTION_EXCLUDED\|ANALYZED =" custom_components/area_occupancy/data/entity_type.py`
- **Correlation failure-error set**: `grep -n "CORRELATION_FAILURE_ERRORS" -A 20 custom_components/area_occupancy/learning/likelihood_statistics.py`
- **Adjacency constants**: `grep -n "ADJACENCY_" custom_components/area_occupancy/const.py`
- **Open per-sensor-suppression / vacation-suppression issues**: `gh issue view 466`, `gh issue view 485`
