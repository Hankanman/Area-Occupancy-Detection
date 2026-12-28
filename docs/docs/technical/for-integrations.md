# For integrations and templates

What another integration, card or template can rely on from Area Occupancy Detection (AOD), and what it can't.

## Finding the entities

Don't build an entity ID from a room's name: users can rename IDs, default IDs follow Home Assistant's language, and an ID may repeat the room's name. In a template, use the ID you see in Home Assistant. In code, find the area's device and match on domain and `translation_key`: see [Finding AOD's Entities](entity-lookup.md).

AOD has one config entry. Each area has a device, and so do All Areas and each floor:

| Device | Identifier | `<device key>` |
| --- | --- | --- |
| Area | `("area_occupancy", "<area_id>")` | `<area_id>` |
| All Areas | `("area_occupancy", "all_areas")` | `all_areas` |
| Floor | `("area_occupancy", "floor_<floor_id>")` | `floor_<floor_id>` |

An entity's unique ID is `<config entry id>_<device key>_<suffix>`, and [it won't change](#unique-ids).

## The entities worth reading

| Domain | `translation_key` | Unique ID suffix | Device class | State |
| --- | --- | --- | --- | --- |
| `binary_sensor` | `occupancy_status` | `occupancy_status` | `occupancy` | `on` / `off` |
| `sensor` | `occupancy_probability` | `occupancy_probability` | none | 1 to 99 % |
| `sensor` | `detected_activity` | `detected_activity` | `enum` | An [activity](../features/activity-detection.md) ID |
| `sensor` | `occupancy_forecast` | `occupancy_forecast` | none | % for the next hour, from habit alone |
| `binary_sensor` | `sleeping` | `sleeping` | `occupancy` | `on` / `off`, `unknown` if it can't tell |
| `binary_sensor` | `wasp_in_box` | `wasp_in_box` | `occupancy` | `on` / `off` |
| `binary_sensor` | `carried_devices` | `carried_devices` | `occupancy` | `on` / `off` |
| `number` | `threshold` | `occupancy_threshold` | none | 1 to 100 % |

All Areas and floor devices have the first two. `sleeping` exists only for areas with people assigned, `wasp_in_box` only where Wasp in Box is on, and `carried_devices` only once a carried device is ticked. The other sensors are [diagnostics](../features/entities.md#diagnostic-entities), disabled by default.

To ask "is someone there?", read `occupancy_status` rather than comparing the probability with the threshold. A room using its [room tracker](../features/room-tracker.md) can switch on at a learned level, and stays on until the probability falls below a lower one.

## How often they change

- An input turning active or inactive updates AOD at once.
- While any area has decay on (the default) or a closed-door hold is running, AOD also recalculates every 10 seconds.
- Learning runs hourly, first about 5 minutes after Home Assistant has started.
- The forecast also moves on the hour.

Percentages are rounded to the **sensor state precision** setting (0 to 2 decimal places, default 2). Home Assistant shows one decimal place by default.

The recorder gets a new state when a state or attribute changes, so a fading room can add one every 10 seconds. The percentage sensors, except the forecast, also get long-term statistics. AOD writes [statistics of its own](../features/sharing-data.md#what-aod-keeps-for-this) too.

## Attributes

These are meant for automations and templates:

| Entity | Attributes |
| --- | --- |
| `occupancy_status` | `occupied_since`, `vacant_since`: ISO 8601 UTC, the one that doesn't apply is `null`. Use them rather than `last_changed`, which resets on restart |
| `occupancy_forecast` | `forecast`: [24 hours](../features/forecast.md), probabilities from 0 to 1 (not recorded) |
| `detected_activity` | `confidence` (0 to 100, not recorded), `matching_indicators` |
| `sleeping` | `people_sleeping` |
| `wasp_in_box` | `door_state`, `held_since`, `max_duration` |
| `carried_devices` | `devices_here`, `people_here`: person entity ids [probably there](../features/entities.md#primary-entities) (not recorded) |

Treat the rest as diagnostics that may change: all attributes of `occupancy_probability` and of the diagnostic sensors, and `people` on `sleeping`. Some are fractions from 0 to 1 while the states are percentages.

## Actions that return data

| Action | For |
| --- | --- |
| [`area_occupancy.get_forecast`](../features/forecast.md#the-action) | Hour-by-hour probability for up to 7 days |
| [`area_occupancy.get_time_priors`](../features/services.md#area_occupancyget_time_priors) | The weekly pattern, including All Areas and floors |
| [`area_occupancy.get_floor_plan`](floor-plan-api.md) | The floor plan |

## Unavailable and unknown

**`unavailable`** means AOD has no answer: it hasn't finished setting up (including during a Home Assistant start), setup failed and is being retried, the integration is reloading (for example after an area is added), or an update failed. Don't read it as "empty".

**`unknown`** is normal for the forecast of an hour never observed, and for the Accuracy sensor until the first analysis after each start.

An unavailable *input* doesn't make AOD unavailable: it carries on with what it has. Just after a restart, inputs that haven't reported yet can make a room read lower than it will a moment later.

A restart or reload takes AOD's entities from `unavailable` to a value. If that shouldn't run your automation, give the state trigger a `from` as well as a `to`.

## Don't close a loop

Never feed anything derived from AOD back into AOD as an input. AOD can't recognise a copy of its own answer. See [feedback loops](../getting-started/works-well-with.md#feedback-loops).

- **Magic Areas:** if AOD's occupancy sensor is a presence source there, don't add Magic Areas' own room state back to that AOD area.
- **Bermuda** (or any positioning tool): if it were to use AOD's probability to choose between rooms, its room sensors would no longer be independent evidence. Don't add them as inputs to those areas.

## Breaking changes

### Unique IDs

You can store and rely on the unique IDs of AOD's entities. An update won't change the ID of an entity that already exists: not its pattern, its device key or its suffix.

- **Renaming is safe.** Renaming an area, a floor or an entity, or changing Home Assistant's language, leaves its unique ID alone.
- **Starting again isn't.** Removing AOD and adding it again makes a new config entry, so every ID is new. An area or floor that is deleted and made again can get a new ID too.
- **Very old installs change once.** Before 2025.12.0 each area had a config entry of its own. Upgrading straight from one of those versions makes the entities again, with new IDs.
- **An entity can still go.** A later version may drop an entity, and the release notes will say so. Its unique ID won't be reused for something else.

### Everything else

| Surface | Promise |
| --- | --- |
| Unique IDs | Kept, as above |
| [Floor Plan API](floor-plan-api.md#versioning) | Versioned by `schema_version` |
| Entity IDs, `translation_key`s, attributes, units and ranges | Not promised |
| Other actions' fields and responses | Not promised |
| Update timing and recorder use | Not promised |

Version numbers are calendar based, so they don't tell you whether something broke. Read the [release notes](https://github.com/Hankanman/Area-Occupancy-Detection/releases).
