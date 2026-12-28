# Services

The Area Occupancy Detection integration provides services that can be called from automations or scripts.

If you call one while Area Occupancy Detection isn't loaded, for example because its setup failed, it fails with an error saying so. If you disable the integration, its services are gone after the next restart of Home Assistant.

## `area_occupancy.run_analysis`

Runs the historical analysis process for all areas in the Area Occupancy instance. This imports recent state data from the recorder, updates priors and likelihoods, and refreshes the coordinator.

**Example:**

```yaml
service: area_occupancy.run_analysis
```

**Returns:**

- `areas`: Dictionary mapping area names to their analysis data. Each area contains:
  - `area_name`: Name of the area
  - `current_prior`: Current global prior probability
  - `global_prior`: Global prior after analysis
  - `time_prior`: Time-based prior used in calculations
  - `prior_entity_ids`: List of entities included in analysis
  - `total_entities`: Total number of entities
  - `entity_states`: Current states of all entities
  - `likelihoods`: Updated likelihood data per entity. Each entity in `likelihoods` contains:
    - `analysis_error`: Error code indicating why analysis failed or was not performed (see below)
- `update_timestamp`: ISO timestamp of when the analysis completed
- `analysis_time_ms`: Total time taken for the full analysis in milliseconds (float)
- `device_sw_version`: Integration software version string

The service fails if an analysis was already running, if the integration is stopping, or if part of the analysis failed. The error names the part, and the log has the cause. The parts that worked have been updated.

### `analysis_error` Values

The `analysis_error` field in each entity's likelihood data indicates why correlation analysis failed or was not performed. Possible values:

- `null` - Analysis completed successfully with no errors
- `"not_analyzed"` - Entity has not been analyzed yet (default state for non-motion sensors before first analysis)
- `"motion_sensor_excluded"` - Motion sensors are excluded from correlation analysis by design, as they are used to determine occupancy rather than correlate with it
- `"no_occupied_intervals"` - No occupied time intervals were found in the analysis period, so correlation cannot be calculated
- `"no_occupied_time"` - The total occupied time in the analysis period is zero or negative, indicating insufficient occupancy data
- `"no_unoccupied_time"` - The total unoccupied time in the analysis period is zero or negative, indicating the area was occupied for the entire period
- `"no_sensor_data"` - No sensor interval data was found for this entity in the analysis period
- `"no_occupied_samples"` - No sensor samples were found when the area was occupied, preventing correlation calculation
- `"no_unoccupied_samples"` - No sensor samples were found when the area was unoccupied, preventing correlation calculation
- `"no_correlation"` - The correlation coefficient is below the moderate threshold, indicating no meaningful correlation between the sensor and occupancy
- `"too_few_samples"` - Insufficient samples collected for reliable correlation analysis (below minimum threshold)
- `"too_few_samples_after_filtering"` - After filtering samples, there are insufficient samples remaining for correlation analysis
- `"no_occupancy_data"` - No occupied intervals were found for analysis validation

**Notes:**

- This service always runs analysis for all configured areas.
- Services that query historical data can be resource-intensive.
- Analysis results (including `analysis_error` values) are saved and restored when entities are reloaded, so they survive Home Assistant restarts and entity reloads. See [Where learning is kept](../technical/learning-storage.md).

## `area_occupancy.get_time_priors`

Returns the learned **weekly occupancy forecast** for every area: 7 days × 24
hourly slots (168 per area). Unlike `occupancy_probability`, which estimates the
present, this can be queried for *future* slots — so a climate controller can
pre-heat a room before its habitual occupancy instead of reacting to it.

This is a response-only service (`SupportsResponse.ONLY`): it reads state and
never modifies it.

**Example:**

```yaml
action: area_occupancy.get_time_priors
data:
  area_id: studio   # optional; omit for every area
response_variable: forecast
```

**Returns:**

- `slot_minutes`: Slot resolution in minutes (60)
- `areas`: Dictionary mapping area name to:
    - `area_id`: The area's Home Assistant area id
    - `global_prior`: The area's learned area-wide prior; on aggregate zones
      the zone's own empirical prior (`null` until the first analysis)
    - `slot_minutes`: Slot resolution, echoed per area
    - `current_slot`: the `"day,slot"` key covering *now* — the anchor that
      aligns the live estimate to the weekly grid
    - `threshold`: the area's occupancy threshold (`null` on aggregate zones —
      a zone has no threshold of its own)
    - `tau_slots`: how many slots the current evidence keeps influencing the
      forecast, derived from the area's purpose (`null` on aggregate zones —
      each member keeps its own persistence)
    - `slots`: `"day,slot"` → **evidence-conditioned** forecast. `day` is
      0=Monday…6=Sunday, `slot` is the hour index
    - `slots_baseline`: `"day,slot"` → the same forecast *without* live evidence
    - `slots_raw`: `"day,slot"` → the learned time prior itself, uncombined
    - `data_points`: `"day,slot"` → weeks of observation behind the slot
    - `aggregate`, `members`, `name`: present only on aggregate zones
      (*All Areas*, per-floor devices), listing the member area ids

**Which map should I use?**

| Goal | Field |
|---|---|
| Act now — heat if the room is, or is about to be, occupied | `slots` |
| Program a thermostat schedule that must not move between polls | `slots_baseline` |
| Rank hours, audit the learned shape | `slots_raw` |
| Decide whether to trust a slot at all | `data_points` |

`slots` folds in what the area knows *right now*: at `current_slot` it equals the
area's `occupancy_probability` (up to rounding to four decimal places), and the
lift relaxes back to habit over the next few slots. That makes it a forecast **issued at the moment of the call** —
two calls a minute apart can differ, by design.

`slots_baseline` is the stable weekly matrix: it only changes when the hourly
analysis relearns, which is what an old-fashioned weekly programme needs.

`slots_raw` is the learned time prior alone. Both `slots` and `slots_baseline` are
blended with the area's global prior, which keeps 60% of the weight, so their
dynamic range is compressed; `slots_raw` is not. See
[Occupancy Forecast](../technical/occupancy-forecast.md#dynamic-range).

!!! warning "Always check `data_points`"
    A slot with `data_points: 0` was never observed. Its prior is a neutral
    placeholder, not a measurement — skip it rather than acting on it. Freshly
    installed areas, and hours the analysis window never covered, report zero.

**Example automation** — pre-heat when the next hour is habitually occupied:

```yaml
triggers:
  - trigger: time_pattern
    minutes: "0"
actions:
  - action: area_occupancy.get_time_priors
    data:
      area_id: studio
    response_variable: forecast
  - variables:
      slot: >-
        {{ (now() + timedelta(hours=1)).weekday() }},{{ (now() + timedelta(hours=1)).hour }}
      # One area was requested, so take the only entry: the response keys
      # areas by display name, which need not match the area_id.
      area: "{{ (forecast.areas.values() | list)[0] }}"
  - condition: template
    value_template: >-
      {{ area.data_points[slot] | int > 0 and area.slots[slot] | float > 0.5 }}
  - action: climate.set_temperature
    target:
      entity_id: climate.studio
    data:
      temperature: 21
```

**Notes:**

- `slots_baseline`, `slots_raw` and `data_points` are refreshed by the hourly
  analysis; calling more often than that returns the same values for them.
  `slots` changes continuously, because it tracks the live estimate.
- A companion Lovelace card visualises the matrix. It ships with the integration and loads on
  every dashboard automatically — see [Time Priors Card](time-priors-card.md).

## `area_occupancy.get_forecast`

Returns the learned probability that one or more areas are occupied, hour by
hour, for any range up to 7 days. Response only. See
[Occupancy Forecast](forecast.md) for the fields, the matching sensor and an
automation.

## `area_occupancy.get_floor_plan`

Returns the home's floor plan as data: floors, rooms, doors and windows, placed
devices and stairs. Response only, with an optional `floor_id`. The home's
location is included only when an administrator asks with `include_geo: true`,
never for an automation. See the [Floor Plan API](../technical/floor-plan-api.md)
for every field and an example.

## `area_occupancy.export_config`

Exports the complete integration configuration as YAML. This is useful for debugging, sharing your setup when reporting issues, or backing up your configuration.

**Example:**

```yaml
service: area_occupancy.export_config
```

**Returns:**

The full merged configuration (config entry data + options) as a dictionary. Each area configuration is reordered so that `area_id` appears first for readability. The response includes:

- All area configurations (sensors, weights, thresholds, decay settings, purpose, etc.)
- People configurations (person entities, sleep sensors, sleep areas)
- Global settings (sleep schedule)

!!! tip "Viewing the output"
    Call this service from **Developer Tools > Services** in Home Assistant. The response is rendered as YAML directly in the UI, making it easy to review or copy your full configuration.

## `area_occupancy.purge_area_history`

Deletes **all learned history** for a single configured area without removing the area itself. This clears the area's long-term statistics (prior and sensors), its saved learned state, learned transitions, away prior, learned sensor weights and accuracy history, then refreshes the coordinator so the UI immediately reflects the purge. The next analysis learns the area again from the recorder's history (ten days by default).

Use this when a room's learned behaviour is no longer accurate — for example after significantly changing the sensor layout, swapping hardware, or repurposing a room — and you want the integration to re-learn from scratch.

**Fields:**

| Field | Required | Description |
|-------|----------|-------------|
| `area_id` | Yes | The Home Assistant `area_id` whose learned history should be purged. Use the area selector in the UI or the raw `area_id` string in YAML. |

**Example:**

```yaml
service: area_occupancy.purge_area_history
data:
  area_id: living_room
```

**Returns:**

| Key | Description |
|-----|-------------|
| `area_id` | The area_id that was purged |
| `area_name` | The area's display name |
| `entities_deleted` | Number of sensors whose learned history was cleared |
| `shell_repersisted` | Always `true`; kept for automations that read it |
| `purged_at` | ISO timestamp of when the purge completed |

**Errors:**

- Calling the service with an unknown `area_id` raises a `ServiceValidationError` listing the currently configured area_ids.

!!! warning "This is destructive"
    All learned priors, likelihoods, transitions, sensor weights and accuracy history for the selected area are permanently deleted. The integration re-learns on the next analysis cycle (hourly by default), from the recorder's history and then live. Other areas are unaffected.

!!! tip "Resetting everything"
    To wipe learned history for *every* area, remove the integration entirely (which deletes its statistics, its Stores and, if there is one, the old database file) and reinstall. Use `purge_area_history` when you only want to reset one area.

### Resetting from the UI

The same purge is available without writing a service call. Open the integration's options (**Settings → Devices & Services → Area Occupancy Detection → Configure**), pick **Manage Areas**, choose the area, and click **Reset Learning**. A yes/no confirmation appears before anything is deleted, and you'll land back on the area's management menu when it's done. Same destructive behaviour — same trade-offs as the service call above.

## `area_occupancy.backfill_room_tracker`

A room switches from decay to its [room tracker](../technical/room-tracker.md) once it has 7 days of history, which it normally collects live. This service rebuilds that history from Home Assistant's recorder instead, then runs the room's fit straight away, so a new install or a room you just reset can use its tracker the same day.

| Field | Required | Default | Description |
|---|---|---|---|
| `area_id` | No | every area | The area to backfill. |
| `days` | No | `10` | Days of recorder history to replay, 1 to 14. The recorder keeps 10 days unless you've changed `purge_keep_days`. |

```yaml
service: area_occupancy.backfill_room_tracker
data:
  area_id: living_room
  days: 10
```

The response lists each area with `backfilled` and, when it was, the tracker's summary: `engaged`, `reason` (why not, if it isn't), `history_days` and the rest. When the live history was already as long, the room keeps its live tracker and the response shows that tracker's summary instead, with `reason` saying why there was no backfill and `engagement_reason` why the room isn't engaged, if it isn't.

A room keeps its live history if that is already as long as what the recorder holds. If the recorder holds more, the replay replaces it, and a replay can miss what live ticks caught between steps (a door opened and closed within a few seconds), so run it once on a room rather than repeatedly. A purge during a backfill wins: the backfill doesn't install. The replay reads raw recorded states, so a sensor that was stuck on in that time counts as active, where live it would have been ignored. Rooms run one after another. For 10 days, each takes about 7 seconds on a desktop (half replay, half fit) and several times that on a small server or a Raspberry Pi, so a dozen rooms can take a few minutes. The action returns when all are done. If a room fails, its entry says why and the others carry on. The action itself fails if every room does, including the only one, when you gave an `area_id`.

## `area_occupancy.export_training_data`

Writes an anonymised copy of the recorder's recent history to `area_occupancy_training_export.json` in your config folder, for you to read and then, if you choose, attach to an issue. Nothing is sent anywhere. See [Sharing your data](sharing-data.md) for what's in the file.

| Field | Required | Default | Description |
|---|---|---|---|
| `days` | No | `10` | Days of recorder history to export, 1 to 14. |

```yaml
service: area_occupancy.export_training_data
data:
  days: 10
```

The response gives the file name, the number of areas, the days and the file size.

## `area_occupancy.set_area_option`

Change one area's detection tunables from an automation or script. This is the only automatable way into an area's configuration, and it applies exactly the same validation and purpose-default handling as the configuration UI, so an automation cannot leave an area in a state the UI would reject.

| Field | Required | Description |
| --- | --- | --- |
| `area_id` | yes | The Home Assistant area of the configured area to change |
| `threshold` | no | Occupancy threshold, 1 to 100 percent |
| `decay_enabled` | no | Whether probability decays once evidence stops |
| `decay_half_life` | no | Decay half-life; 0 follows the area's purpose default, any other value must be 10 seconds to 1 hour |
| `min_prior_override` | no | Floor for the learned prior, 0 to 1; 0 disables it |
| `wasp_enabled` | no | Whether [Wasp in Box](wasp-in-box.md) is on: the area stays occupied while its doors stay closed after someone arrives |
| `closed_door_hold` | no | The same switch as `wasp_enabled`, under its configuration key |

At least one option besides `area_id` must be given. Only the options you name are written; everything else in the area is left alone.

```yaml
# Lower the bar for calling the lounge occupied late in the evening.
automation:
  - alias: "Relax lounge occupancy at night"
    triggers:
      - trigger: time
        at: "22:30:00"
    actions:
      - action: area_occupancy.set_area_option
        data:
          area_id: lounge
          threshold: 35
```

### Setting the decay half-life

A half-life of `0` means "follow this area's purpose default". If you set a value that happens to equal the area's own purpose default, the service stores `0` instead, so the area keeps following its purpose if you later change that purpose. Any other value is stored as given. This mirrors what the UI does and exists so the two paths cannot drift apart.

### What this service will not change

Structural configuration stays in the UI: which entities belong to an area, the adjacent areas, custom sensors, and the area's purpose. Adjacency has to be mirrored onto the neighbouring areas to stay consistent, and reshaping an area from an automation is not something the integration tries to support.

Per-sensor-type weights are also not settable. They are calibration rather than automation, and from 2026.12.1 learned sensor fusion adjusts them per home.

## `area_occupancy.tag_area`

Record that an area was occupied or clear over a period, and what was happening, as you can on the Occupancy page. Tags never change the area's occupancy: they are what AOD checks its accuracy against and [learns your activities from](activity-detection.md#learning-from-your-tags).

| Field | Required | Description |
| --- | --- | --- |
| `area_id` | yes | The Home Assistant area of the configured area to tag |
| `occupied` | yes | Whether someone was in the area |
| `activities` | no | What was happening, as a list such as `[cooking, eating]`; the action's form in **Developer tools** lists them all |
| `note` | no | Anything else worth remembering |
| `start` | no | When the period started; now if left out |
| `end` | no | When it ended; if left out, the tag stays open until `end_area_tag` or the area's next tag |

The response is the saved tag.

```yaml
# A button by the hob that says "cooking from now on".
automation:
  - alias: "Tag cooking"
    triggers:
      - trigger: state
        entity_id: input_button.cooking
    actions:
      - action: area_occupancy.tag_area
        data:
          area_id: kitchen
          occupied: true
          activities: [cooking]
```

## `area_occupancy.end_area_tag`

End the area's open tag.

| Field | Required | Description |
| --- | --- | --- |
| `area_id` | yes | The Home Assistant area whose open tag to end |
| `at` | no | When it ended; now if left out |

The response's `ended` is the tag, or empty if none was open.

## `area_occupancy.get_prompts`

The moments from the last day most worth checking, best first across your areas: the same ones the Occupancy page's **Was this right?** list asks about (see [Activity Detection](activity-detection.md#learning-from-your-tags)). Use it to send yourself a reminder; answering is on the page, where correcting a moment teaches AOD your activities.

| Field | Required | Description |
| --- | --- | --- |
| `area_id` | no | Only this area's moments; leave out for every area |
| `limit` | no | How many to return, 1 to 5 (default 2) |

Each moment in the response's `prompts` list has its `area_id`, `area_name`, `start`, `end`, `occupied`, `activities`, AOD's `confidence` and how much an answer is worth (`worth`, 0 to 1), plus a one-line `message` such as "Kitchen, 18:10–18:40: was it cooking? (AOD was 40% sure)". The list is empty when there is nothing to ask.

```yaml
# The day's top two moments to check, sent to a phone each evening.
automation:
  - alias: "Moments to check"
    triggers:
      - trigger: time
        at: "21:00:00"
    actions:
      - action: area_occupancy.get_prompts
        response_variable: moments
      - condition: template
        value_template: "{{ moments.prompts | count > 0 }}"
      - action: notify.mobile_app_my_phone
        data:
          title: "Was this right?"
          message: "{{ moments.prompts | map(attribute='message') | join('\n') }}"
```
