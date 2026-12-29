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
| `occupied` | On decay: whether `probability >= threshold`. On the room tracker (`room_tracker.in_use`): on at `room_tracker.on_threshold`, then held until the probability falls below `room_tracker.clear_threshold`, so it can stay true below the threshold |
| `decay_factor` | Average decay multiplier across all entities |
| `active_entity_count` | How many sensors are currently in their "active" state |
| `decaying_entity_count` | How many sensors are currently mid-decay |
| `entity_count` | Total sensors configured for the area |

`current` also carries **shadow-mode** blocks. Each is marked `shadow_mode: true`: computed and recorded, but never used by the live probability. They exist to gather evidence before any of them is allowed to change behaviour.

- **`accuracy`** (#499): how well the area's decisions matched the live ground truth. The top-level numbers cover the last 24 hours: agreement, calibration error, false-on and false-off rates, and a suggested threshold. A rate (and the suggestion) stays blank until the window has at least an hour of that truth class. That window lives in memory and restarts with Home Assistant, so each hour's results are also added to a per-day tally of seconds that survives restarts (90 days kept): `history` shows the last 14 days, and `last_30_days` pools the seconds of the last 30 into one figure, which is the one to judge the suggested threshold by. While an area fades out after its motion timeout and the ground truth is "empty", the time is neither right nor wrong (it is the configured hold): it is left out of the rates and reported as `fade_seconds`. A sensor that stays active all day doesn't stop that: environmental readings (a temperature sensor whose range covers the room's everyday values) and standing states (a door left open) don't count as something holding the area on, so the fade still counts as a fade. An active motion, media, sleep, appliance, power, Wi-Fi, button or custom sensor does, and then the time is scored as usual.
- **`away`** (#584, live): the area's away prior, the baseline it uses while the house is away. `away_prior` is the value now (1% until the area has been through some away time, then learned), `away_hours` is how long the phones or the away mode entity have said away, `engaged_hours` is how much of that the house actually read away (people moving about end it for 30 minutes), and `occupied_away_hours` is how much of that the area's motion sensors were on (bridged by its motion timeout). `engaged` is true while the house reads away. The top-level `household` block shows what the phones say (`anyone_home`), whether the away mode entity is on, whether the house reads away, and `last_override`, when people moving about last ended away (motion in two rooms within 5 minutes; then motion anywhere keeps it ended for 30 minutes).
- **`room_tracker`** (#743, live): the area's [room tracker](room-tracker.md). `in_use` is whether the area's probability comes from it now (it is `engaged` and decay is on); `reason` says why not (`collecting history (3.2 of 7 days)`, or `stuck on: held the room through 64% of its long silences`). `group` is the purpose group its defaults come from, and `channels` its motion sensors and media players with their kind (`pir`, `presence`, `media`). `history_days` is how much it has seen (up to 14; time Home Assistant was off doesn't count), `fitted_at` when it last refitted its own values (daily), and `empty_agreement` the share of the past week's long silences (every sensor quiet for 3 hours, 16 in a bedroom) it let go of, deciding as it does live (below 50% it counts as stuck on and the area goes back to decay). `learned_threshold` is reserved for learned levels (#499): an object with `on`, `clear` and `reason`; for now `on` and `clear` are `null` and `reason` is `not learning yet (#499)`. `probability` and `belief` (`active`, `still`, `empty`, `phantom`) are its view now, and `clear_threshold` the level below which an occupied area clears.
- **`whole_home`** (#1235, experimental): only once the [whole-home model](../features/whole-home-model.md) has decided since Home Assistant started. `probability` and `occupied` are what the model says now, and `deciding` is whether that's what the area's entities show; the figures directly under `current` are always the usual calculation's. The rest compares the two, in hours since `compared_since`: `both_occupied_hours`, `both_clear_hours`, `only_model_occupied_hours` and `only_usual_occupied_hours`, and how often each turned the area on (`model_turned_on`, `usual_turned_on`). Neither is the truth, but an area where they differ for hours is the place to look. The top-level `whole_home` block shows the model's `status` (`off`, `starting`, `on` or `failed`), when it last failed, when and from how many days of history it last learned, and how many people it follows.
- **`door_hold`** (#558, #705): [Wasp in Box](../features/wasp-in-box.md), the closed-door hold. `enabled` is the area's setting. With door sensors:
  - `held_since` is when the current hold began
  - `held_from` is what the maximum duration counts from: the last motion seen behind the closed door, or the arming time when a stronger signal (media, an appliance, mmWave) armed the hold without motion
  - `fade_from` is set while the hold fades after its maximum duration
  - `clear_times` is each motion sensor's learned [clear time](../features/wasp-in-box.md#a-door-that-opens-again) in seconds; a sensor not listed has none yet
  - the last motion and door state it saw are included too
- **`fusion`** (#501, live): learned per-sensor weights. `engaged` is whether the area uses them now. It never does while `room_tracker_in_use` is true. Otherwise `gate` says why: `collecting` (under a week of scores), `worse_agreement` or `worse_calibration` (the learned weights did worse over the last 14 days, so the configured ones apply), or `no_worse` (they apply). Once the area has `min_samples` ticks, `weights` lists each learnable sensor (not motion or sleep):
    - `configured_weight`: the configured weight × information gain (`0` when the sensor's learned likelihoods carry no information). It is where learning starts.
    - `learned_weight`: what the learner has arrived at.
    - `blended_weight`: what applies while `engaged` is true: the configured weight moved towards the learned one by the sensor's `samples` (halfway at a day of evidence).
    - A sensor removed from the area, or whose active states change, is forgotten.
    - `calibration`: how the two sets of weights score. Each hour, before the learner trains on the new ticks, it scores them twice against the ground truth, with everything but the weights unchanged: once with the configured weights (`configured`) and once with the blended learned ones (`learned`). Each side reports `expected_calibration_error`, `agreement`, `false_on_rate` and `false_off_rate` (as in `accuracy`, deciding at the area's threshold; a rate needs an hour of its class) over the last `days` (up to 30), plus `daily` calibration error for each. The gate pools the last 14 of these days.

The export also has a top-level **`transitions`** block: whether the learned transitions (which room people go to next) have been seeded, and how many chains they hold. They are counted live from each area's ground-truth label, for sojourn and prediction. A top-level **`house_context`** block shows the house's current context (`home`, `rooms_occupied`, each area's cell) and the state of its hourly statistics; each area's own `house_context` block (under `current`) shows its cells and the shift its current one gives its prior (see [Adjacent Areas and House Context](../features/adjacent-areas.md)).

#### `prior`

The learned prior breakdown — surfaces *which term* is driving the occupancy probability, especially useful when an area appears stuck without active evidence.

| Field | Meaning |
|---|---|
| `prior_value` | The area's learned prior. While the house reads away (`current.away.engaged` is true) the calculation uses `current.away.away_prior` instead |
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
| `migrated_from_database` | Always `true` since 2027.1.1: nothing reads the old database any more. Kept so that the fields stay the same |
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
