# Occupancy Forecast

Area Occupancy learns how likely each room is to be occupied in every hour of
the week. The forecast sensor and the `get_forecast` action hand those numbers
to automations, for example to warm a room before it is usually used.

The forecast is habit only. It does not look at who is in the room now; for
that, use the **Occupancy Probability** sensor.

## The sensor

Each area has an **Occupancy Forecast** sensor, such as
`sensor.office_occupancy_forecast` (check the exact id on the area's device
page).

- **State:** the learned probability for the next clock hour, in %. At 14:20 it
  is the figure for 15:00 to 16:00.
- **Attribute `forecast`:** the next 24 hours, starting with that one. Each
  entry has a `start` (local time with its offset) and a `probability` from 0
  to 1.

```yaml
forecast:
  - start: "2026-12-22T08:00:00+00:00"
    probability: 0.2104
  - start: "2026-12-22T09:00:00+00:00"
    probability: 0.6337
```

An hour that has never been observed has no number: its `probability` is
`null`, and the state is `unknown` when that is the next hour. A new install is
`unknown` until the first analysis has run.

The entries are 24 real hours. When the clocks go forward one local hour is
missing from the list, and when they go back one appears twice.

The sensor changes when the hour turns and when the analysis learns something
new. The `forecast` list is not kept in history, and the sensor has no
long-term statistics, so it adds little to your database.

## The action

`area_occupancy.get_forecast` returns the same numbers for any range up to 7
days. The forecast repeats weekly, so a longer range would add nothing.

| Field | Required | Meaning |
|---|---|---|
| `area_id` | Yes | One or more areas set up in Area Occupancy |
| `start` | No | The first hour returned is the one holding this time. Default: the next hour |
| `end` | No | Hours starting at or after this time are left out. Default: 24 hours after `start` |

A time without an offset is local time. The 7 days are counted on the local
calendar, so the week the clocks go back still fits.

```yaml
action: area_occupancy.get_forecast
data:
  area_id:
    - office
    - kitchen
  start: "2026-12-22 06:00:00"
  end: "2026-12-22 12:00:00"
response_variable: result
```

```yaml
slot_minutes: 60
areas:
  office:
    name: Office
    forecast:
      - start: "2026-12-22T06:00:00+00:00"
        probability: 0.0412
      # ...
```

It covers configured areas, not *All Areas* or floors. For those, use
[`get_time_priors`](services.md#area_occupancyget_time_priors).

## Example: warm the office before it is usually occupied

At half past each hour, the sensor's state describes the hour that starts in 30
minutes.

```yaml
alias: Warm the office ahead of use
triggers:
  - trigger: time_pattern
    minutes: 30
conditions:
  - condition: numeric_state
    entity_id: sensor.office_occupancy_forecast
    above: 40
actions:
  - action: climate.set_temperature
    target:
      entity_id: climate.office
    data:
      temperature: 20
```

Pick the number from your own week. A learned value is blended with the room's
overall prior, so a room that is rarely used may never reach 50%, even in its
busiest hour.

## Matching the card

These are the figures the [Time Priors Card](time-priors-card.md) draws with
`metric: baseline`, and the *habit* figure in its tooltips. The card's default,
`metric: live`, also counts what the room's sensors say now, so the hours just
ahead can differ.

## If you already have an occupancy sensor

If you trust your own occupancy sensor and only want the forecast, set up the
area with that sensor as its only presence input:

1. Add the area, and pick your sensor under **motion sensors**. Leave the other
   sensor lists empty.
2. Area Occupancy learns from that sensor's history: what the recorder still
   holds (10 days by default), then everything from then on.

The picker offers a sensor only if it:

- is a `binary_sensor` with the device class `occupancy`, `presence` or
  `motion`;
- is in the entity registry (a template sensor needs a `unique_id`);
- does not come from Area Occupancy itself.

Two things to know:

- A sensor that stays on for more than 8 hours is reported as stuck and stops
  counting. The limit is 24 hours for a working room, 32 for a relaxing room
  and 48 for a bedroom. If the long stretch is real, ignore the repair and the
  sensor counts again.
- Area Occupancy has to tell whether your sensor is a presence sensor, which
  stays on while someone is there, or a PIR, which only sees movement. A PIR
  gets the area's motion timeout added each time it switches off. This is
  decided by what the sensor is, not by how long it stays on: see below.

### Presence sensor or PIR

The first of these that gives an answer decides:

1. What the sensor's integration and device say about it, such as radar or PIR
   settings on the same device, or a known Zigbee model.
2. The name the integration gives it. `motion` or `pir` means PIR; words such
   as `presence`, `occupied` or `desk` mean presence.
3. The device class: `motion` is a PIR, `presence` is a presence sensor.
4. For a sensor with no device, such as a template, the same words in its
   entity id.

Anything left is treated as a PIR. That includes
`binary_sensor.office_occupancy` with the device class `occupancy`, however
long it stays on.

If your sensor holds on while the room is in use, give it the device class
`presence`: set `device_class: presence` on a template sensor, or choose
**Show as → Presence** in the entity's settings. Keep `motion` and `PIR` out of
its name. To check the result, download the integration's diagnostics and look
for `sensor_kinds`.
