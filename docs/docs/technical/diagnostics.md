# Diagnostics

The integration ships with Home Assistant's standard **diagnostics** export so you can capture a complete snapshot of its runtime state without enabling DEBUG logging. This is the fastest way to figure out why occupancy "looks wrong" — and the right thing to attach when opening a GitHub issue.

## How to download

1. Go to **Settings → Devices & Services**.
2. Click **Area Occupancy Detection**.
3. Open the **⋮** menu next to the integration card and choose **Download diagnostics**.

You'll get a JSON file you can open in any text editor.

## What's in it

The export is grouped into three sections.

### `integration`

Metadata about the integration itself — useful for confirming versions when reporting bugs.

| Field | Meaning |
|---|---|
| `version` | Integration software version (matches `manifest.json`) |
| `config_version` / `config_version_minor` | Schema version of your stored config |
| `entry_id` / `entry_title` | The HA config entry identifier and label |
| `setup_complete` | `true` once the coordinator finished its first analysis cycle |
| `area_count` | Number of configured areas |
| `sleep_start` / `sleep_end` | Configured sleep window |
| `people_count` | Number of configured people for sleep tracking |

### `areas`

One entry per configured area. Each entry has these subsections — and if any subsection fails to capture, you'll see a sibling `<section>_error` field so the rest of the dump still comes through.

#### `current`

The live calculation snapshot at the moment the diagnostic ran.

| Field | Meaning |
|---|---|
| `probability` | Computed occupancy probability (0.0–1.0) |
| `occupied` | Whether `probability >= threshold` |
| `decay_factor` | Average decay multiplier across all entities |
| `active_entity_count` | How many sensors are currently in their "active" state |
| `decaying_entity_count` | How many sensors are currently mid-decay |
| `entity_count` | Total sensors configured for the area |

`current` also carries five **shadow-mode** blocks. Each is marked `shadow_mode: true`: computed and recorded, but never used by the live probability. They exist to gather evidence before any of them is allowed to change behaviour.

- **`accuracy`** (#499): how well the area's decisions matched the live ground truth. The top-level numbers cover the last 24 hours: agreement, calibration error, false-on and false-off rates, and a suggested threshold. A rate (and the suggestion) stays blank until the window has at least an hour of that truth class. That window lives in memory and restarts with Home Assistant, so each hour's results are also added to a per-day tally of seconds that survives restarts (90 days kept): `history` shows the last 14 days, and `last_30_days` pools the seconds of the last 30 into one figure, which is the one to judge the suggested threshold by. While an area fades out after its motion timeout and the ground truth is "empty", the time is neither right nor wrong (it is the configured hold): it is left out of the rates and reported as `fade_seconds`. A sensor that stays active all day doesn't stop that: environmental readings (a temperature sensor whose range covers the room's everyday values) and standing states (a door left open) don't count as something holding the area on, so the fade still counts as a fade. An active motion, media, sleep, appliance, power, Wi-Fi, button or custom sensor does, and then the time is scored as usual.
- **`online_prior`** (#500): a continuously updated estimate of the area's prior, compared with the live prior the hourly analysis computes from statistics (`live_prior`, `diff`, `diff_history`, `days_within_tolerance`). `daily_history` holds the per-day comparisons made against the old database before 2026.12.1; with the database gone, no new days are added. It restarts automatically when the area's motion, media or sleep sensors (or their active states) change, or when the rule for what counts as occupied or the area's motion timeout changes, because statistics from another sensor set never line up again.
- **`away`** (#584, live): the area's away prior, the baseline it uses while the house is away. `away_prior` is the value now (1% until the area has been through some away time, then learned), `away_hours` is how long the phones or the away mode entity have said away, `engaged_hours` is how much of that the house actually read away (people moving about end it for 30 minutes), and `occupied_away_hours` is how much of that the area's motion sensors were on (bridged by its motion timeout). `engaged` is true while the house reads away. The top-level `household` block shows what the phones say (`anyone_home`), whether the away mode entity is on, whether the house reads away, and `last_override`, when people moving about last ended away (motion in two rooms within 5 minutes; then motion anywhere keeps it ended for 30 minutes).
- **`likelihood_shadow`** (#603): each sensor's likelihoods learned tick by tick against the live ground truth. Binary sensors get `p(active | occupied)` and `p(active | empty)`; numeric sensors get the mean and spread of their readings in each state, plus their correlation with occupancy. Each sits beside the live value the hourly analysis learned from statistics for the same sensor, with the day's largest gap (`max_diff`) and how many days running it has stayed within `diff_tolerance` (`days_within_tolerance`).
- **`continuity`** (#558, shadow): for open-plan rooms (no closed-door hold, decay on), whether "don't clear a room because motion lost you, clear it when you're seen leaving" would do better than today's decay. Each time the room's sensors go quiet while it reads occupied, an episode starts. It ends as `resumed` (the sensors fired again with no exit seen: the person never left), `exits` (a door of the room opened, or a neighbouring room lit up within 60 s), or `unexplained` (neither within two hours: they left by a way nothing watches). `missed_hold_rate_live` and `missed_hold_rate_continuity` are the share of resumed episodes in which each model had already cleared the room. `false_hold_rate` and `false_hold_minutes` count unexplained episodes in which continuity would have kept the room occupied longer than today. `recovered_minutes` is the occupied time continuity would have added while the person was still there. Continuity would decay on `1 + 2 × silence` times the room's half-life (at most 30 minutes) until an exit, and its clear time is estimated by scaling today's by the ratio of the two half-lives. It stays shadow until an area has 14 days and 50 episodes with a false-hold rate of at most 5%.
- **`shower_stretch`** (#676, shadow): for areas with a humidity sensor and decay on, whether decaying more slowly while Showering (or Bathing) is detected would do better than today. An episode opens while the room's sensors are quiet, it reads occupied, Showering is detected and humidity is less than 1.5 points below its peak (at 1.5 points it counts as falling); it counts from when the sensors went quiet. Gaps today's model rode through aren't counted. The rest end as `resumed` (the sensors fired again within 18 minutes: the person was still there) or `ended` (they didn't: the person left). `false_vacancies_live` counts resumed episodes in which today's model had already cleared the room. For each candidate multiplier of the half-life (`x1.5`, `x2`), the stretched room clears at today's clear time × the multiplier, or when humidity falls if that is sooner (never before today's). `false_vacancies_avoided` counts the false vacancies it would still have been holding through, and `extra_occupancy_minutes` (and `mean_extra_minutes_per_exit`) the time it would have kept the room occupied after the person left.
- **`door_hold`** (#558, #705): [Wasp in Box](../features/wasp-in-box.md), the closed-door hold. `enabled` is the area's setting. With door sensors:
  - `held_since` is when the current hold began
  - `held_from` is what the maximum duration counts from: the last motion seen behind the closed door, or the arming time when a stronger signal (media, an appliance, mmWave) armed the hold without motion
  - `fade_from` is set while the hold fades after its maximum duration
  - the last motion and door state it saw are included too
- **`fusion`** (#501): learned per-sensor weights, reported once the area has `min_samples` ticks. For each sensor, `learned_weight` is what the learner has arrived at, `effective_weight` is the live pipeline's weight (configured weight × information gain, so `0` when the sensor's learned likelihoods carry no information), and `samples` is how many ticks that sensor contributed. A sensor removed from the area, or whose active states change, is forgotten.
    - `calibration`: whether the learned weights would do better than today's. Each hour, before the learner trains on the new ticks, it scores them twice against the ground truth: once with the live probability (`live`), and once with the learned weights swapped into it and everything else unchanged (`learned`). Each side reports `expected_calibration_error`, `agreement`, `false_on_rate` and `false_off_rate` (as in `accuracy`, deciding at the area's threshold; a rate needs an hour of its class) over the last `days` (up to 30), plus `daily` calibration error for each. Scoring starts once the weights are reported (`min_samples`). Learned weights become a promotion candidate only if `learned` beats `live` here over a month.

The export also has a top-level **`transitions`** block: whether the learned transitions (which room people go to next) have been seeded, and how many chains they hold. They are counted live from each area's ground-truth label and drive the adjacency boost.

#### `prior`

The learned prior breakdown — surfaces *which term* is driving the occupancy probability, especially useful when an area appears stuck without active evidence.

| Field | Meaning |
|---|---|
| `prior_value` | Effective prior used in the current calculation |
| `global_prior` | Long-term learned probability for the area (`null` if not learned yet) |
| `time_prior` | Day-of-week + time-slot specific prior |
| `min_prior_floor_applied` | One of `none`, `purpose`, `override` — which floor (if any) raised the learned prior |
| `threshold` | Configured occupancy threshold for the area |

#### `config`

The shape of how the area is configured: sensor counts (not entity IDs), weights, decay, and the Wasp in Box settings (`enabled`, `max_duration`).

#### `entities`

One row per configured sensor. The most useful fields when debugging:

| Field | Meaning |
|---|---|
| `entity_id` | The HA entity |
| `input_type` | `motion`, `media`, `door`, `temperature`, etc. |
| `weight` | Effective weight applied during calculation |
| `prob_given_true` / `prob_given_false` | Likelihoods that set the sensor's strength and information gain |
| `evidence` | Current state contribution (`true` / `false` / `null` if unavailable) |
| `previous_evidence` | What it was before the last transition |
| `last_updated` | When evidence last changed (ISO-8601 UTC) |
| `correlation_strength` | Cached learned correlation with occupancy (`null` if not learned) |
| `correlation_type` | `correlation` or `binary_likelihood` |
| `analysis_error` | Why correlation analysis was skipped (e.g. `not_analyzed`, `motion_excluded`, `too_few_samples`) |
| `decay` | Current decay state — `is_decaying`, `half_life`, `decay_factor`, `decay_start` |

#### `health`

The cached output of the [Sensor Health Monitoring](../features/sensor-health.md) checks — no re-check is triggered to capture them, so you see exactly what the user sees in **Repairs**. Both sensor-scope issues (with `entity_id` and `input_type` populated) and pipeline-scope issues (with both `null`) appear in the same `issues` array; the `issue_type` field tells them apart — e.g. `stuck_active` vs. `insufficient_priors`, `stale_intervals_cache`, `slow_analysis`, `correlation_failures`.

### `storage`

Where learning is kept (see [Where learning is kept](learning-storage.md)).

| Field | Meaning |
|---|---|
| `backend` | Always `statistics`: long-term statistics and Stores |
| `migrated_from_database` | `true` once the upgrade has seeded everything from the old database (or there was none to migrate) |
| `all_seeded` | Whether every area, sensor, zone and the transitions have been seeded |
| `zones` | For All Areas and each floor: whether its statistics are `seeded` and `ready` |

Each area's `current` block also has `prior_statistics` and `sensor_statistics`: whether its series are seeded and ready, the last hour written, and which sensors' likelihoods came from statistics.

## What questions diagnostics can answer

- **"Why is the area stuck occupied?"** → check `current.probability`, `current.decay_factor`, and the `entities` list for any sensor with `evidence: true` you didn't expect, or a high `correlation_strength` paired with a frozen `last_updated`. Also look at `prior.min_prior_floor_applied` — a floor (`purpose` or `override`) might be holding the value above the threshold.
- **"Has the integration finished learning?"** → `prior.global_prior` is `null` until enough history is collected (25 observed hours); `prior.time_prior` populates per slot. `storage.all_seeded` says whether every series has its history.
- **"Is correlation analysis working for sensor X?"** → find the entity in `entities` and read `analysis_error`. `not_analyzed` means it hasn't run yet; `too_few_samples` means there isn't enough data; `motion_excluded` is by design (motion sensors always use configured priors).
- **"Is my health repair stale?"** → `health.last_check` shows when the last check ran (hourly).

## Privacy

The export contains:

- :material-check: HA entity IDs, current sensor evidence states, learned priors and weights, configuration shape (sensor counts, thresholds, decay), area names.
- :material-close: No HA access tokens, no user account info, no raw recorder history.

Entity IDs and area names are descriptive labels for *your* installation. Review the JSON before attaching it to a public issue if you're sensitive about either.

## When to share it

When opening an issue about wrong probabilities, stuck areas, or unexpected calculation results, attach the diagnostic file. It saves a round-trip of "can you turn on debug logging and reproduce" — the snapshot already contains every field a triager would otherwise have to ask for.
