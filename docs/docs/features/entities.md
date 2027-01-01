# Entities

This integration creates several entities in Home Assistant to expose the calculated data and allow control.

## Where They Appear

Each area's device is put in the Home Assistant area it stands for, so its entities show on that area's page and in cards that list an area's entities. This happens only if the device has no area, and once: if you move it or clear its area, AOD leaves it that way (deleting the Home Assistant area and creating it again counts as a new area). All Areas and floor devices have no area.

## Entity IDs

The IDs below are the defaults in an English-language Home Assistant: the device name (the area, floor or `all_areas`) followed by the entity name, such as `binary_sensor.kitchen_occupancy_status`. Yours may differ: IDs follow Home Assistant's language, can be renamed, and an entity added after its device was put in an area (such as Sleeping or Wasp in Box) can repeat the room's name. Check the device page.

## Primary Entities

*   **`binary_sensor.<area_name>_occupancy_status` (Occupancy Status)**
    *   **State:** `on` / `off`
    *   **Description:** This is the main occupancy output. It turns `on` if the **Occupancy Probability** is greater than or equal to the **Occupancy Threshold**, and `off` otherwise. A room using its [room tracker](room-tracker.md) can switch on at a learned level and stays on until the probability falls below a lower one.
    *   **Icon:** Changes based on state (`mdi:home-account` for `on`, `mdi:home-outline` for `off`).
    *   **Device Class:** `occupancy`
    *   **Attributes:**
        *   `occupied_since`: When the area last became occupied (ISO 8601, UTC); `null` while the area is clear.
        *   `vacant_since`: When the area last became clear (ISO 8601, UTC); `null` while the area is occupied.

        Home Assistant resets `last_changed` of every entity on restart, so "occupied for 3 hours" would read "occupied for 2 minutes" afterwards. These attributes survive a restart when the state is the same before and after it, so use them instead of `last_changed` for durations. `occupied_since` is `null` while the area is clear, so guard for it, e.g. `{% set since = as_datetime(state_attr('binary_sensor.kitchen_occupancy_status', 'occupied_since'), none) %}{{ now() - since if since is not none else 'clear' }}`.

*   **`sensor.<area_name>_occupancy_probability` (Occupancy Probability)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Shows the current calculated probability that the area is occupied. This value incorporates sensor inputs, learned priors, weights, and decay (if active).
    *   **State Class:** `measurement`

*   **`sensor.<area_name>_occupancy_forecast` (Occupancy Forecast)**
    *   **State:** The learned probability for the next hour, in %; `unknown` if that hour has never been observed.
    *   **Attributes:** `forecast`, the next 24 hours. See [Occupancy Forecast](forecast.md).

*   **`number.<area_name>_occupancy_threshold` (Occupancy Threshold)**
    *   **State:** Numeric value (1 to 100)
    *   **Unit:** `%`
    *   **Description:** Allows you to adjust the probability threshold required for the **Occupancy Status** binary sensor to turn `on`. Changes made here are reflected immediately in the binary sensor's state.
    *   **Mode:** `slider` or `box` (depends on HA frontend)

*   **`sensor.<area_name>_presence_confidence` (Presence Confidence)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Shows the probability calculated from strong presence indicators only (motion, media, appliances, doors, locks, windows, covers, power, sleep, carried devices). This isolates the "hard evidence" of occupancy from environmental support.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`

*   **`sensor.<area_name>_environmental_confidence` (Environmental Confidence)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Shows the confidence from environmental sensors. **50% is neutral** (no environmental influence), values above 50% mean environmental data supports occupancy, and values below 50% mean environmental data opposes occupancy.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`

*   **`sensor.<area_name>_detected_activity` (Detected Activity)**
    *   **State:** An activity ID, such as `cooking`, `watching_tv`, `idle` or `unoccupied`. See [Activity Detection](activity-detection.md) for the list.
    *   **Description:** Reports the currently detected activity in the area. Activities are constrained by the area's purpose (e.g., "showering" only appears in bathrooms). See [Activity Detection](activity-detection.md) for details.
    *   **Device Class:** `enum`
    *   **Attributes:**
        *   `confidence`: Confidence score as a percentage (0-100%).
        *   `matching_indicators`: List of entity IDs that matched the activity definition.

*   **`sensor.<area_name>_activity_confidence` (Activity Confidence)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Shows the confidence score of the detected activity as a percentage.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`

*   **`binary_sensor.<area_name>_carried_devices` (Carried devices)**
    *   **State:** `on` while a ticked [Bermuda](../getting-started/works-well-with.md#bermuda) device has been in the area for 10 seconds, `off` otherwise. `unavailable` when none of the ticked devices has a working Area sensor. Just after a restart it can read `unknown` for a few seconds.
    *   **Description:** Only there once a device is ticked, and removed when none is. It is extra evidence for the area, never evidence that it is empty.
    *   **Device Class:** `occupancy`
    *   **Attributes:**
        *   `devices_here`: How many ticked devices are counted here.
        *   `people_here`: Entity ids of the [people](https://www.home-assistant.io/integrations/person/) probably in the area, sorted; empty unless the area is occupied. Not kept in the recorder's history. A person is listed when a ticked device that has been there for 10 seconds uses one of their trackers, even a device whose Area sensor you added to the room by hand. Nobody is listed for a device several people share, or while they are out: any state but `home`, `unknown` or `unavailable`, so a named zone such as `Work` counts as out. With devices in different rooms, a person is listed only where one arrived last (if several arrived together, where the one with the highest device id is). A device back within 5 minutes in the room it last counted in hasn't newly arrived, so a phone left behind whose signal flickers doesn't take the name back.

*   **`binary_sensor.<area_name>_sleeping` (Sleeping)**
    *   **State:** `on` / `off`, or `unknown` while a person's sleep sensors can't be read
    *   **Description:** Turns `on` when one or more people assigned to this area are detected as sleeping. Supports multiple sleep sensors per person (both numeric and binary). Only created for areas where someone with a sleep sensor sleeps, as set under **Manage People**. See [Sleep Presence](sleep-presence.md) for details.
    *   **Device Class:** `occupancy`
    *   **Icon:** `mdi:sleep`
    *   **Attributes:**
        *   `people_sleeping`: List of friendly names of people currently sleeping.
        *   `people`: Detailed list with person name, state, sleep sensor states, threshold, and sleeping status per person.

*   **`binary_sensor.<area_name>_wasp_in_box` (Wasp in Box)**
    *   **State:** `on` while the area is held behind its closed doors, `off` otherwise.
    *   **Description:** Only there for areas with [Wasp in Box](wasp-in-box.md) on.
    *   **Device Class:** `occupancy`

## Diagnostic Entities

!!! info "Disabled by default for new areas"
    To reduce database size and recorder load, all diagnostic entities are disabled by default when an area is newly registered. You can easily enable them individually via the Home Assistant UI by going to **Settings -> Devices & Services -> Area Occupancy Detection -> Devices -> Click your Area -> Click the disabled entity under Diagnostic -> Click Settings icon -> Enable**. 
    
    Entities that are already registered are not affected; their enabled diagnostic entities remain enabled after upgrading the integration. Only areas added after upgrading get their diagnostic entities disabled by default.
    
    Note: If you delete an area and later re-add it, Home Assistant restores the previous enabled/disabled state of its entities rather than treating them as new.

These entities provide insight into the internal calculations and are useful for tuning and debugging.

*   **`sensor.<area_name>_prior_probability` (Prior Probability)**
    *   **State:** Whole number (0 to 100)
    *   **Unit:** `%`
    *   **Description:** What the area has learned for this time of the week, before any current evidence. It doesn't include what the rest of the house shows right now, or the away prior: those change several times a minute, and the Occupancy page's **Area** tab shows the prior they give.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`
    *   **Attributes:**
        *   `global_prior`: Baseline prior derived from historical analysis.
        *   `combined_prior`: The state as a fraction from 0 to 1, with more decimals: the baseline and time-based priors combined.
        *   `time_prior`: Time-based modifier applied to the prior.
        *   `day_of_week`: Day-of-week index used for time prior.
        *   `time_slot`: Time slot index used for time prior.

*   **`sensor.<area_name>_evidence` (Evidence)**
    *   **State:** Number of entities currently managed
    *   **Description:** Lists entities providing evidence and those that are inactive.
    *   **Entity Category:** `diagnostic`
    *   **Attributes:**
        *   `evidence`: Comma-separated list of active entity names.
        *   `no_evidence`: Comma-separated list of inactive entity names.
        *   `total`: Total number of entities.
        *   `details`: Detailed information for each entity including probabilities and decay status. `decay_factor` is in steps of 0.1, so the list only changes when something worth showing does; the Decay sensor has the current level.

*   **`sensor.<area_name>_sensor_health` (Sensor Health)**
    *   **State:** Number of current health issues (0 = all sensors healthy)
    *   **Description:** Monitors the health of all sensors in the area. Detects stuck, unavailable, and never-triggered sensors. See [Sensor Health Monitoring](sensor-health.md) for details.
    *   **Icon:** `mdi:heart-pulse` (healthy) / `mdi:alert-circle` (issues detected)
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`
    *   **Attributes:**
        *   `issues`: List of detected issues with entity_id, type, duration, and description.
        *   `healthy_count`: Number of sensors with no health issues.
        *   `total_count`: Total number of sensors in the area.
        *   `last_check`: Timestamp of the last health check run.

*   **`sensor.<area_name>_accuracy` (Accuracy)**
    *   **State:** Agreement between the occupancy decision and motion-confirmed ground truth over the observation window (0.0 to 100.0). The window spans `window_start` to `window_end` — up to 24 hours, shorter right after a restart or when frequent evidence ticks bound the history.
    *   **Unit:** `%`
    *   **Description:** The area's self-scored report card: how well the occupancy binary and probability track what the motion sensors later confirmed. Computed hourly by the analysis pipeline; shows `unknown` until the first analysis run after a restart. Everything here is read-only observation — none of these values feed back into the probability, threshold, or decay calculations.
    *   **Icon:** `mdi:school` (report card available) / `mdi:school-outline` (not yet computed)
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`
    *   **Attributes:**
        *   `expected_calibration_error`: Mean gap between predicted probability and observed occupancy rate (lower is better-calibrated).
        *   `false_on_rate` / `false_off_rate`: Time-weighted share of truly-empty time spent reporting occupied, and vice versa. Each needs at least an hour of truly-empty (or occupied) time in the window and is blank until then; a few minutes of one class is too little to rate.
        *   `decision_transitions` / `truth_transitions`: Occupancy flips vs. ground-truth flips over the window.
        *   `suggested_threshold`: The threshold (%) the calibration data currently argues for. Blank until the window holds an hour of both occupied and empty time. Informational only — nothing applies it automatically.
        *   `calibration_bins`: Per-probability-band reliability rows (excluded from the recorder).
        *   `sample_count`, `window_start`, `window_end`: The observation window behind the numbers.

*   **`sensor.<area_name>_decay_status` (Decay Status)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Indicates the progress of the probability decay when active. `0.0` means decay is not active. A value increasing towards `100.0` suggests decay is in progress. (100% likely corresponds to reaching the minimum probability limit or the configured decay window duration).
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`
    *   **Attributes:** `decaying`: the sensors now fading, each with its `id`, `decay` and `half_life` (excluded from the recorder; the state keeps the history).

## All Areas Aggregation Device

When you configure your first area, the integration automatically creates an **"All Areas"** device that aggregates occupancy data across all configured areas. This provides a unified view of occupancy across your entire home.

!!! info "Excluding areas from aggregation"
    Areas can be excluded from the All Areas aggregation using the **Exclude from All Areas** toggle in each area's Detection Behavior settings. This is useful for outdoor or utility areas (garages, driveways, patios) that you don't want contributing to the whole-home occupancy status. See [Configuration](../getting-started/configuration.md) for details.

### Device Information

*   **Device Name:** `All Areas`
*   **Device Identifier:** `all_areas`
*   **Created Automatically:** Yes, when the first area is configured

### Aggregation Entities

The "All Areas" device creates the following entities (using `all_areas` instead of an area name):

*   **`binary_sensor.all_areas_occupancy_status` (All Areas Occupancy Status)**
    *   **State:** `on` / `off`
    *   **Description:** Aggregated occupancy status using **OR logic**: turns `on` if **any** area is occupied, `off` only when **all** areas are unoccupied.
    *   **Icon:** Changes based on state (`mdi:home-account` for `on`, `mdi:home-outline` for `off`).
    *   **Device Class:** `occupancy`
    *   **Attributes:** `occupied_since` / `vacant_since`, as for the per-area sensor: when anyone was last first detected at home, or when the whole home last became clear.
    *   **Use Case:** Perfect for whole-home automations like "turn off all lights when no one is home" or "enable away mode when all areas are clear".

*   **`sensor.all_areas_occupancy_probability` (All Areas Occupancy Probability)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** The probability that anyone is in any of the included areas: the highest individual area probability, so it never reads lower than a room that is occupied.
    *   **State Class:** `measurement`
    *   **Use Case:** Provides a single metric representing overall occupancy likelihood across your home.

*   **`sensor.all_areas_prior_probability` (All Areas Prior Probability)**
    *   **State:** Whole number (0 to 100)
    *   **Unit:** `%`
    *   **Description:** How often anyone is in any included area at this time of the week, before considering current sensor evidence. Learned from the combined occupancy history of all included areas (each hourly analysis). Until the first analysis after startup, the highest area prior stands in.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`
    *   **Attributes:** `areas`: each included area's priors. The floor sensors have it too. Excluded from the recorder; enable an area's own Prior Probability sensor to keep its history.
    *   **Use Case:** Useful for understanding overall occupancy patterns across your home.

*   **`sensor.all_areas_decay_status` (All Areas Decay Status)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Average decay status across all areas. Indicates the overall progress of probability decay when activity decreases.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`
    *   **Attributes:** `decaying`, as for the per-area sensor, with each entry's `area`. The floor sensors have it too. Excluded from the recorder.
    *   **Use Case:** Helps understand when overall occupancy is decreasing across multiple areas.

*   **`sensor.all_areas_presence_confidence` (All Areas Presence Confidence)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Average presence confidence across all configured areas.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`

*   **`sensor.all_areas_environmental_confidence` (All Areas Environmental Confidence)**
    *   **State:** Numeric value (0.0 to 100.0)
    *   **Unit:** `%`
    *   **Description:** Average environmental confidence across all configured areas.
    *   **State Class:** `measurement`
    *   **Entity Category:** `diagnostic`

!!! note
    **Detected Activity** and **Activity Confidence** are **not** aggregated across areas, as activities are specific to individual rooms.

### How Aggregation Works

The "All Areas" device uses different aggregation strategies depending on the metric:

*   **Occupancy Status (Binary Sensor):** Uses **OR logic** - if any area is occupied, the aggregated status is `on`. Only when all areas are unoccupied does it show `off`.
*   **Probability:** Uses the **highest** area probability. The question is "is anyone in any area", which can't be less likely than for the busiest single area; an average could read lower than an occupied room.
*   **Prior Probability:** Learned from the **combined history**: the fraction of time *any* included area was occupied, overall and per hour of the week. Averaging the areas' own priors understates it: rooms busy at different times of day average to a home that looks rarely occupied.
*   **Decay Status:** Uses **average** - calculates the mean decay status across all areas.
*   **Presence Confidence:** Uses **average** - calculates the mean presence confidence across all areas.
*   **Environmental Confidence:** Uses **average** - calculates the mean environmental confidence across all areas.

### Example Use Cases

1. **Whole-Home Occupancy Detection:**
   ```yaml
   automation:
     - alias: "Turn off all lights when no one is home"
       trigger:
         - platform: state
           entity_id: binary_sensor.all_areas_occupancy_status
           to: 'off'
       action:
         - service: light.turn_off
           target:
             entity_id: all
   ```

2. **Average Occupancy Monitoring:**
   ```yaml
   sensor:
     - platform: template
       sensors:
         overall_occupancy:
           value_template: "{{ states('sensor.all_areas_occupancy_probability') | float }}"
           unit_of_measurement: '%'
   ```

3. **Multi-Area Presence Detection:**
   Use the `binary_sensor.all_areas_occupancy_status` entity in presence detection automations that need to know if anyone is home, regardless of which specific area.

### Notes

*   The "All Areas" device is created automatically when you configure your first area.
*   Areas with **Exclude from All Areas** enabled are not included in the aggregation.
*   The Evidence sensor is **not** created for "All Areas" as it would be too complex to aggregate evidence details across multiple areas.
*   The Detected Activity and Activity Confidence sensors are **not** created for "All Areas" as activities are specific to individual rooms.
*   All aggregation calculations are performed in real-time based on the current state of individual areas.
*   The device appears in Home Assistant's device registry under the name "All Areas".

## Floor-Based Aggregation Devices

If your areas are assigned to [floors](https://www.home-assistant.io/docs/organizing/floors/) in Home Assistant, the integration automatically creates per-floor aggregation devices. These work identically to the All Areas device but only aggregate areas on the same floor.

### How It Works

The integration creates a device for each floor that your configured areas are on. When you add, rename or delete a floor, or move an area to another one, it reloads by itself a few seconds later to match. A floor with no configured areas left loses its device; if it gets one again, the device comes back with the same entity IDs. An area you delete in Home Assistant is removed, with everything it learned, the next time Home Assistant restarts or the integration reloads.

### Device Information

*   **Device Name:** `<Floor Name>` (e.g., "Upstairs", "Ground Floor")
*   **Created Automatically:** Yes, for each floor that has at least one configured area

### Floor Aggregation Entities

Each floor device creates the same set of entities as the All Areas device, scoped to that floor:

*   **`binary_sensor.<floor_name>_occupancy_status` (Floor Occupancy Status)**
    *   Uses **OR logic**: `on` if any area on the floor is occupied.

*   **`sensor.<floor_name>_occupancy_probability` (Floor Occupancy Probability)**
    *   The highest area probability on this floor (anyone on the floor).

*   **`sensor.<floor_name>_prior_probability` (Floor Prior Probability)**
    *   How often anyone is on this floor at this time of the week, learned from the floor's combined occupancy history.
    *   **Entity Category:** `diagnostic`

*   **`sensor.<floor_name>_decay_status` (Floor Decay Status)**
    *   Average decay status across areas on this floor.
    *   **Entity Category:** `diagnostic`

*   **`sensor.<floor_name>_presence_confidence` (Floor Presence Confidence)**
    *   Average presence confidence across areas on this floor.
    *   **Entity Category:** `diagnostic`

*   **`sensor.<floor_name>_environmental_confidence` (Floor Environmental Confidence)**
    *   Average environmental confidence across areas on this floor.
    *   **Entity Category:** `diagnostic`

!!! note
    **Exclude from All Areas** only affects All Areas: an excluded area still counts towards its own floor.

### Example Use Cases

1. **Floor-Based Lighting:**
   ```yaml
   automation:
     - alias: "Turn off upstairs lights when floor is clear"
       trigger:
         - platform: state
           entity_id: binary_sensor.upstairs_occupancy_status
           to: 'off'
           for:
             minutes: 10
       action:
         - service: light.turn_off
           target:
             area_id:
               - master_bedroom
               - guest_bedroom
               - upstairs_bathroom
   ```

2. **Floor-Level HVAC Control:**
   Use the floor occupancy probability to adjust heating/cooling zones per floor rather than per room.