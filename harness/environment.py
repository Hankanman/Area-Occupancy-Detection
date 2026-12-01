"""Environmental sensors as rooms actually behave.

The first generator gave every numeric sensor an "empty" average and an
"occupied" average and switched between them. Real rooms don't jump:

- **CO2** builds up while people breathe in a closed room and falls as air
  changes clear it -- slowly with the windows shut, fast with one open. A
  bedroom with two sleepers and the door shut can pass 2000 ppm by
  morning.
- **Temperature** follows the heating schedule and the weather far more
  than the people in the room; they add a little warmth, the oven more,
  and an open window pulls it down.
- **Humidity** jumps when someone showers or runs a bath and takes half an
  hour or so to fall back; cooking lifts the kitchen.
- **Light** is mostly daylight -- the sun's height, the day's cloud, and
  whether the blinds are open -- plus the room light, switched on by
  whoever is awake in a room that's too dark.

Each is stepped a minute at a time from the household's own timeline, and
read like a real sensor: every ten minutes, and a light sensor also when
the light is switched.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from math import exp, radians, sin
import random
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from astral import LocationInfo
from astral.sun import elevation

from . import household

if TYPE_CHECKING:
    from .history import AreaHistory

#: How often the room is stepped, and how often a sensor reports.
STEP = timedelta(minutes=1)
REPORT_EVERY = timedelta(minutes=10)

#: Outdoor CO2, ppm.
OUTDOOR_CO2 = 420.0
#: CO2 breathed out per person, cubic metres an hour: awake, asleep.
CO2_AWAKE = 0.018
CO2_ASLEEP = 0.012
#: Air changes an hour: windows shut, one open.
AIR_CHANGES_SHUT = 0.5
AIR_CHANGES_OPEN = 3.0

#: Mean outdoor temperature by month (an English year).
_MONTHLY_MEAN = (5.0, 5.0, 7.0, 9.0, 12.0, 15.0, 17.0, 17.0, 14.0, 11.0, 8.0, 6.0)
#: Months the heating runs.
_HEATING_MONTHS = frozenset({1, 2, 3, 4, 10, 11, 12})
#: Thermostat setpoints: living space, bedrooms (turned down on the valve).
SETPOINT = 20.5
SETPOINT_BEDROOM = 18.5

#: Share of outdoor light that reaches a room through its windows.
DAYLIGHT_FACTOR = 0.02
#: Share that gets past closed blinds.
BLIND_FACTOR = 0.05
#: Indoor light below which someone awake switches the light on, and what
#: the light adds.
DARK_LUX = 80.0
LIGHT_LUX = 300.0

_OBSERVER = LocationInfo(
    latitude=household.LATITUDE, longitude=household.LONGITUDE
).observer


def outdoor_temperature(moment: datetime) -> float:
    """Outdoor temperature: the month's mean and a daily swing (warmest at 3pm)."""
    local = moment.astimezone(UTC)
    mean = _MONTHLY_MEAN[local.month - 1]
    hours = local.hour + local.minute / 60
    return mean + 3.0 * sin(radians((hours - 9.0) * 15.0))


def cloud(day: date) -> float:
    """How much of the day's light gets through the cloud (an English sky)."""
    return random.Random(f"weather:{day.isoformat()}").uniform(0.15, 1.0)


def outdoor_lux(moment: datetime) -> float:
    """Outdoor light from the sun's height and the day's cloud."""
    height = elevation(_OBSERVER, moment)
    if height <= 0:
        return 1.0  # street lights
    return 100_000.0 * sin(radians(height)) * cloud(moment.date())


def heating_on(moment: datetime, tz: ZoneInfo) -> bool:
    """Whether the heating is running: mornings and evenings, longer at weekends."""
    local = moment.astimezone(tz)
    if local.month not in _HEATING_MONTHS:
        return False
    hours = local.hour + local.minute / 60
    if local.weekday() >= 5:
        return 7.5 <= hours < 22.5
    return 6.5 <= hours < 8.5 or 16.5 <= hours < 22.5


def _spans_at(spans: Sequence[tuple[datetime, datetime]]) -> Callable[[datetime], bool]:
    """A forward-only membership test over ascending spans."""
    cursor = 0

    def inside(moment: datetime) -> bool:
        nonlocal cursor
        while cursor < len(spans) and spans[cursor][1] <= moment:
            cursor += 1
        return cursor < len(spans) and spans[cursor][0] <= moment

    return inside


def _sensor_spans(
    history: AreaHistory, channel: str, states: frozenset[str] | None = None
) -> list[tuple[datetime, datetime]] | None:
    """When an already generated sensor in the area was active (or in ``states``)."""
    from .history import run_states  # noqa: PLC0415 -- history imports this
    from .profiles import CHANNELS  # noqa: PLC0415

    sensor = next((s for s in history.sensors if s.channel == channel), None)
    if sensor is None:
        return None
    if states is None:
        return [(r.start, r.end) for r in sensor.runs if r.active]
    labels = run_states(CHANNELS[channel], sensor)
    return [
        (r.start, r.end)
        for r, state in zip(sensor.runs, labels, strict=True)
        if state in states
    ]


def _labelled(
    history: AreaHistory, labels: frozenset[str]
) -> list[tuple[datetime, datetime]]:
    """When someone in the area was doing one of ``labels`` (a shower, dinner)."""
    return sorted(
        (segment.start, segment.end)
        for timeline in history.people.values()
        for segment in timeline
        if segment.place == history.area.slug and segment.label in labels
    )


def _steps(history: AreaHistory) -> list[datetime]:
    moments = []
    moment = history.start
    while moment < history.end:
        moments.append(moment)
        moment += STEP
    return moments


def _relax(value: float, target: float, minutes: float) -> float:
    """One step of first-order relaxation towards ``target``."""
    return target + (value - target) * exp(-STEP.total_seconds() / 60.0 / minutes)


def _reports(
    values: Sequence[tuple[datetime, float]],
    rng: random.Random,
    noise: float,
    decimals: int,
    extra: set[datetime] | None = None,
) -> list[tuple[datetime, float]]:
    """Readings every ``REPORT_EVERY`` (and at ``extra`` moments), with noise."""
    readings = []
    last: datetime | None = None
    for moment, value in values:
        due = last is None or moment - last >= REPORT_EVERY
        if due or (extra and moment in extra):
            readings.append((moment, round(value + rng.gauss(0, noise), decimals)))
            last = moment
    return readings


def co2(history: AreaHistory, rng: random.Random) -> list[tuple[datetime, float]]:
    """CO2 in ppm: breathed in by the room's people, cleared by air changes."""
    head_count = household_presence(history)
    window = _spans_at(_sensor_spans(history, "window") or [])
    volume = history.area.volume_m3
    level = OUTDOOR_CO2 + 80.0
    values = []
    for moment in _steps(history):
        awake, asleep = head_count(moment)
        breathed = (CO2_AWAKE * awake + CO2_ASLEEP * asleep) / volume * 1e6
        changes = AIR_CHANGES_OPEN if window(moment) else AIR_CHANGES_SHUT
        hours = STEP.total_seconds() / 3600
        level += (breathed - changes * (level - OUTDOOR_CO2)) * hours
        values.append((moment, level))
    return _reports(values, rng, noise=12.0, decimals=0)


def temperature(
    history: AreaHistory, rng: random.Random
) -> list[tuple[datetime, float]]:
    """Temperature in °C: the heating and the weather, with a little from people."""
    tz = ZoneInfo(history.time_zone)
    head_count = household_presence(history)
    window = _spans_at(_sensor_spans(history, "window") or [])
    cooking = _spans_at(_labelled(history, frozenset({"cooking", "breakfast"})))
    bedroom = history.area.purpose == "sleeping"
    setpoint = SETPOINT_BEDROOM if bedroom else SETPOINT
    value = setpoint - 1.0
    values = []
    for moment in _steps(history):
        outside = outdoor_temperature(moment)
        if window(moment):
            target, minutes = outside + 2.0, 20.0
        elif heating_on(moment, tz):
            target, minutes = setpoint, 45.0
        else:
            target, minutes = max(outside + 5.0, 13.0), 360.0
        awake, asleep = head_count(moment)
        target += 0.3 * (awake + asleep) * 40.0 / history.area.volume_m3
        if cooking(moment) and history.area.purpose == "food_prep":
            target += 2.0
        value = _relax(value, target, minutes)
        values.append((moment, value))
    return _reports(values, rng, noise=0.05, decimals=1)


def humidity(history: AreaHistory, rng: random.Random) -> list[tuple[datetime, float]]:
    """Relative humidity in %: showers and baths, cooking, people, open windows."""
    head_count = household_presence(history)
    window = _spans_at(_sensor_spans(history, "window") or [])
    showering = _spans_at(_labelled(history, frozenset({"getting ready", "bath"})))
    cooking = _spans_at(_labelled(history, frozenset({"cooking", "breakfast"})))
    baseline = 50.0
    value = baseline
    values = []
    for moment in _steps(history):
        awake, asleep = head_count(moment)
        target = baseline + 1.5 * (awake + asleep) * 40.0 / history.area.volume_m3
        if history.area.purpose == "bathroom" and showering(moment):
            target = 92.0
        elif history.area.purpose == "food_prep" and cooking(moment):
            target += 12.0
        if window(moment):
            target -= 6.0
        # Steam fills a bathroom in minutes; the extractor takes half an hour.
        minutes = 3.0 if target > value else 25.0
        value = _relax(value, target, minutes)
        values.append((moment, min(100.0, value)))
    return _reports(values, rng, noise=0.6, decimals=1)


def illuminance(
    history: AreaHistory, rng: random.Random
) -> list[tuple[datetime, float]]:
    """Light in lux: daylight through the windows (and blinds), plus the light.

    Someone awake in a room darker than ``DARK_LUX`` switches the light on;
    it goes off when nobody awake is left. A reading is taken whenever the
    light is switched, as a lux sensor reports a step change.
    """
    head_count = household_presence(history)
    blinds = _sensor_spans(history, "cover", frozenset({"closed", "closing"}))
    closed = _spans_at(blinds or [])
    values = []
    switched: set[datetime] = set()
    light = False
    for moment in _steps(history):
        daylight = outdoor_lux(moment) * DAYLIGHT_FACTOR
        if closed(moment):
            daylight *= BLIND_FACTOR
        awake, _ = head_count(moment)
        wants = awake > 0 and daylight < DARK_LUX
        if wants != light:
            light = wants
            switched.add(moment)
        values.append((moment, daylight + (LIGHT_LUX if light else 0.0)))
    readings = _reports(values, rng, noise=0.0, decimals=0, extra=switched)
    # Lux sensors read in proportion: a few per cent either way.
    return [(at, round(max(0.0, v * rng.uniform(0.95, 1.05)))) for at, v in readings]


def household_presence(history: AreaHistory) -> Callable[[datetime], tuple[int, int]]:
    """Head counts in the area over time (a forward-only lookup)."""
    from .history import _presence_at  # noqa: PLC0415 -- history imports this

    return _presence_at(history.presence)


#: Channel model -> its generator.
MODELS: dict[
    str, Callable[[AreaHistory, random.Random], list[tuple[datetime, float]]]
] = {
    "co2": co2,
    "temperature": temperature,
    "humidity": humidity,
    "light": illuminance,
}
