# Activity Detection

Activity detection identifies *what* activity is happening in an area, not just *whether* the area is occupied. It provides context-aware information about how a room is being used.

## Overview

The system evaluates a set of predefined activities against the current sensor state and area purpose. Each activity has a definition composed of weighted indicators — specific sensor types and conditions that suggest the activity is occurring. The activity with the highest score is reported.

## Available Activities

The sensor shares one list of activities with tags (the Occupancy page's timeline and the `tag_area` action): every activity you can tag is a state the sensor can take. Today only the activities below have built-in rules, so only they are detected; the rest are listed so the sensor's states, history and automations already cover them as later releases add detection.

| Activity | Description | Allowed Room Purposes |
| --- | --- | --- |
| **Showering** | Hot water running in a bathroom | Bathroom |
| **Bathing** | Extended bathroom use with door closed | Bathroom |
| **Cooking** | Active kitchen use with appliances and environmental changes | Kitchen |
| **Watching TV** | Media playback on a TV or receiver | Living Room, Media Room, Bedroom |
| **Listening to music** | Audio playback on a speaker | Living Room, Media Room, Office |
| **Working** | Desk work with computer/appliance use | Office |
| **Eating** | Seated meal time with environmental cues | Dining Room |
| **Sleeping** | Sleep detected via sleep presence sensor | Bedroom |
| **Idle** | Area is occupied but no specific activity matches |  |
| **Unoccupied** | Area is not occupied |  |

Activities are **purpose-aware**: an activity can only be detected in rooms whose purpose matches. For example, "Showering" will only appear in areas with a Bathroom purpose, and "Cooking" only in Kitchen areas.

## How Scoring Works

Each activity definition contains a list of **indicators** — sensor types with associated weights that signal the activity. When evaluating an activity:

1. **Filter by purpose:** Only activities matching the area's purpose are considered.
2. **Check each indicator:** For each indicator in the activity definition, the system checks whether a matching sensor exists in the area and whether it meets the condition (active state, elevated/suppressed environmental reading).
3. **Score calculation:** Matched indicator weights are summed. The score is then **normalized by the total definition weight** — meaning if some sensors in the definition are not configured in the area, the maximum achievable confidence is reduced proportionally. This prevents activities from scoring artificially high when key sensors are missing.
4. **Minimum threshold:** An activity must reach a minimum matched weight (default: 0.3) to qualify as a candidate.
5. **Tiebreaking:** When multiple activities qualify, ties are broken by:
      1. Highest confidence score
      2. Purpose specificity (fewer allowed purposes = more specific)
      3. Highest matched evidence weight

### TV or music?

Media players are told apart by their Home Assistant device class: `tv` counts as watching TV, `speaker` as listening to music, and `receiver` as either. A soundbar playing from its TV input counts as TV.

When a player has no device class (an Apple TV, some TVs) or is a speaker, what it says it is playing decides: a film, show, episode or video counts as TV, and music or a podcast counts as music. This comes from the player's `media_content_type` attribute. If the player reports neither, it still counts towards occupancy but not towards either activity.

If a player is still detected wrongly, set its class in `configuration.yaml`. Media players have no **Show as** option in the UI:

```yaml
homeassistant:
  customize:
    media_player.kitchen_speaker:
      device_class: speaker
```

Restart Home Assistant afterwards; the class appears on the entity's next state update.

### Environmental Indicators

Some indicators check whether an environmental sensor reading is **elevated** or **suppressed** relative to learned Gaussian parameters, rather than using hardcoded thresholds. For example, the "Showering" activity checks for elevated humidity — what counts as "elevated" is learned from historical data specific to your home.

## Learning from your tags

The rules above are where every area starts. Once you tag what was happening on an area's timeline (or accept and correct AOD's suggested tags), the area learns your activities from your own sensors:

- For each tagged activity, AOD learns how often each of the area's sensors is active while you do it, compared with the other times you tagged the area as occupied.
- An activity is learned in an area after **3 tags, 1 hour and 2 different days** of it there, so a few tags can't swing it. Until then the rules decide.
- The learned answer is used only when AOD is at least 50% sure; otherwise the rules' answer stands. An activity your sensors can't tell apart is never named.
- Your own tags and the ones you correct count fully. Suggestions you accept unchanged teach nothing new, since they repeat what AOD already said.
- "Other" is never learned.
- Learning happens in the regular analysis run, from the last 60 days of tags.

When you drag across the timeline to tag a period, each end snaps to a nearby change AOD detected (occupied to clear, or one activity to another) or to the edge of another tag. Hold **Alt** to drag freely. The editor's times take seconds, and on a window of an hour or less a free drag is kept to the second, so a visit of a few seconds can be tagged. The tag editor lists the changes near each end, so a click moves it there, and shows a band of the area's other tags around the period. Tags in one area can't overlap, so the editor names any tag the period would overlap and asks what should happen to the time they share:

- **Replace that time:** the new tag takes it, and the other tag is trimmed, split in two or removed where they overlap.
- **Combine with it:** the shared time keeps both tags' activities (cooking with music on), and the rest of each stays as it was. This needs both tags to say occupied, or both clear, and a period rather than a moment.

A tag that is still going can't be replaced or combined: end it first.

To help you judge a period, the timeline also shows **Neighbouring rooms**: a strip for each of the area's [adjacent areas](adjacent-areas.md), yellow while that room was occupied, grey while it was clear and hatched where nothing was recorded. Select a room's name to open it. The strips are only for you to look at; they don't change any probability.

Under the Area tab's timeline, a folded **Was this right?** list (click it to open) shows up to five moments from the last day that are worth checking: activities AOD is least sure of, occupied stretches it couldn't name, and clear stretches. **Yes** records the moment as checked; **No, edit** lets you correct it, which is what teaches AOD. Moments you've already tagged aren't asked about again. The Overview says how many moments there are to check and links to the area with the most. To be reminded, the [`area_occupancy.get_prompts`](services.md#area_occupancyget_prompts) action returns the day's top moments for a notification.

Learning only changes what the **Detected Activity** sensor reports. The occupancy probability still takes its activity boost from the rules, so tagging never changes when an area is occupied.

## Created Entities

Activity detection creates two entities per area:

*   **`sensor.<area>_detected_activity` (Detected Activity)**
    *   **Type:** Enum sensor
    *   **Description:** Reports the currently detected activity as one of the values listed above. It never reads `unoccupied` while the area's occupancy sensor is on, even where a closed-door hold or the room tracker keeps it on below the threshold.
    *   **Attributes:**

| Attribute | Description |
| --- | --- |
| `confidence` | Confidence score as a percentage (0-100%) |
| `matching_indicators` | List of entity IDs that matched the activity definition |

*   **`sensor.<area>_activity_confidence` (Activity Confidence)**
    *   **Type:** Diagnostic sensor (%)
    *   **Description:** Reports the confidence score of the detected activity as a percentage.
    *   **Entity Category:** `diagnostic`

These entities are **per-area only** and are not included in the All Areas aggregation, since activities are specific to individual rooms.

## Example

Consider a **Bathroom** area with a humidity sensor, temperature sensor, motion sensor, and door sensor:

1. After someone starts a shower, humidity rises and the door closes.
2. The "Showering" definition matches: humidity elevated (weight 0.5) + temperature elevated (0.2) + motion active (0.15) + door closed (0.15) = total weight 1.0.
3. All indicators match, so the confidence is 100%.
4. The detected activity sensor reports `showering` with confidence `100.0`.
5. When the shower ends and humidity drops, the activity transitions to `idle` and eventually `unoccupied`.
