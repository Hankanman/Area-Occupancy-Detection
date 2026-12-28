"""Seeding from a random history, against what the old database made of it.

``recorder_seed_history.json`` holds numbers taken from the last code with
the SQLite database (4a1f5848, before #721 removed it): each history was read
into an empty database and seeded from that. They are the proof that moving
off it changed nothing learned, so only a deliberate change to a rule of the
seed may change them. ``test_recorder_seed`` has the same rules one by one.
"""

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
from statistics import median
from typing import Any, Protocol
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.learning.occupancy_statistics import utc
from custom_components.area_occupancy.learning.recorder_seed import (
    PriorSeed,
    RecorderSeed,
    SensorSeed,
)
from custom_components.area_occupancy.learning.sensor_statistics import (
    learnable_sensors,
)
from custom_components.area_occupancy.learning.transitions import Counts
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant

from .test_recorder_seed import make_house, record


@pytest.fixture
def coordinator() -> None:
    """Not needed: these tests build their own, on the recorder's ``hass``."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests use a real config entry."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: these tests use the recorder only."""


EXPECTED = Path(__file__).parent / "fixtures" / "recorder_seed_history.json"

States_ = list[tuple[datetime, str]]
AREAS = ["Lounge", "Hall", "Bedroom", "Kitchen"]
SLEEPER = "binary_sensor.bedroom_sleep"


def _house(
    hass: HomeAssistant, now: datetime, rng: random.Random
) -> AreaOccupancyCoordinator:
    house = make_house(
        hass,
        {
            "Lounge": {
                "purpose": "social",
                "motion_sensors": ["binary_sensor.lounge_pir", "binary_sensor.lounge"],
                "media_devices": ["media_player.lounge_tv", "media_player.speaker"],
                "media_active_states": ["playing"],
                "appliances": ["binary_sensor.console", "binary_sensor.never_seen"],
                "door_sensors": ["binary_sensor.patio"],
                "door_active_state": "open",
                "illuminance_sensors": ["sensor.lounge_light"],
                "temperature_sensors": ["sensor.lounge_temperature"],
                "motion_timeout": 90,
                "adjacent_areas": ["Hall"],
            },
            "Hall": {
                "purpose": "passageway",
                "motion_sensors": ["binary_sensor.hall_pir"],
                "door_sensors": ["binary_sensor.front_door"],
                "door_active_state": "closed",
                "motion_timeout": 45,
                "adjacent_areas": ["Lounge", "Bedroom", "Kitchen"],
            },
            "Bedroom": {
                "purpose": "sleeping",
                "motion_sensors": ["binary_sensor.bedroom", "binary_sensor.bed_never"],
                "window_sensors": ["binary_sensor.bedroom_window"],
                "co2_sensors": ["sensor.bedroom_co2", "sensor.never"],
                "motion_timeout": 300,
                "adjacent_areas": ["Hall"],
            },
            # No motion sensor: never watched, occupied while the radio plays.
            "Kitchen": {
                "purpose": "food_prep",
                "media_devices": ["media_player.radio"],
                "appliances": ["binary_sensor.kettle"],
                "humidity_sensors": ["sensor.kitchen_humidity"],
                "adjacent_areas": ["Hall"],
            },
        },
    )
    # As the sleep binary sensor registers itself when it is set up.
    bedroom = house.areas["Bedroom"]
    bedroom.sleep_entity_id = SLEEPER
    bedroom.entities.add_entity(
        bedroom.factory.create_from_config_spec(SLEEPER, InputType.SLEEP.value)
    )
    house.household.away_spans = [
        (now - timedelta(days=d, hours=rng.uniform(0, 5)), now - timedelta(days=d - 1))
        for d in (7, 3)
    ]
    return house


def _walk(rng: random.Random, start: datetime, now: datetime) -> dict[str, list[Any]]:
    """Visits per room of someone moving about, mostly between neighbours."""
    visits: dict[str, list[Any]] = {name: [] for name in AREAS}
    at, room = start, "Lounge"
    while at < now:
        stay = rng.choice([20, 120, 900, 5400]) * rng.uniform(0.5, 1.5)
        visits[room].append((at, min(now, at + timedelta(seconds=stay))))
        at += timedelta(seconds=stay + rng.choice([-5, 0, 10, 30, 100, 3000]))
        room = rng.choice([r for r in AREAS if r != room])
    return visits


def _spoil(rng: random.Random, states: States_, now: datetime) -> States_:
    """Outages, blinks, states recorded twice, and odd ends."""
    result: States_ = []
    for at, state in sorted(states):
        if at >= now:
            break
        if rng.random() < 0.02:
            gap = timedelta(seconds=rng.choice([1, 30, 500, 700, 20000]))
            result += [(at, rng.choice(["unavailable", "unknown"])), (at + gap, state)]
        elif rng.random() < 0.02:
            result += [(at, state), (at + timedelta(hours=rng.uniform(0, 20)), state)]
        elif rng.random() < 0.03:
            result += [
                (at, state),
                (at + timedelta(seconds=2), "off"),
                (at + timedelta(seconds=5), state),
            ]
        else:
            result.append((at, state))
    result = sorted({at: state for at, state in result if at < now}.items())
    if rng.random() < 0.3:
        # Appeared inside the window: nothing known when it opens.
        result = result[len(result) // 4 :]
    return result


def _motion(rng: random.Random, visits: list[Any], *, pulses: bool) -> States_:
    states: States_ = []
    for start, end in visits:
        at = start
        while at < end:
            on = rng.uniform(3, 40) if pulses else (end - at).total_seconds()
            states += [(at, "on"), (at + timedelta(seconds=on), "off")]
            at += timedelta(seconds=on + rng.uniform(5, 200))
            if not pulses:
                break
    return states


def _switching(
    rng: random.Random, start: datetime, now: datetime, states: Iterable[str], mean: int
) -> States_:
    """A sensor going from state to state, never 13 h in one.

    The old database cut longer stretches short, even for sensors that only
    learn, where the recorder's seed doesn't.
    """
    choices, result, at = list(states), [], start
    while at < now:
        before = result[-1][1] if result else None
        result.append((at, rng.choice([s for s in choices if s != before])))
        at += timedelta(seconds=min(rng.expovariate(1 / mean), 4 * 3600))
    return result


def _sleeping(rng: random.Random, start: datetime, now: datetime) -> States_:
    """A sleep sensor, now and then on for most of a day."""
    result, at = [], start
    while at < now:
        result.append((at, rng.choice(["on", "off"])))
        hours = 20 if rng.random() < 0.05 else 0
        at += timedelta(seconds=rng.expovariate(1 / 30000), hours=hours)
    return result


def _numbers(rng: random.Random, start: datetime, now: datetime) -> States_:
    value, at, result = 400.0, start, []
    while at < now:
        value += rng.gauss(0, 20)
        result.append((at, rng.choice([f"{value:.1f}"] * 40 + ["unavailable"])))
        at += timedelta(seconds=rng.expovariate(1 / 400))
    return result


def _history(rng: random.Random, now: datetime, days: float) -> dict[str, States_]:
    """What the recorder holds of that many days; the seed reads ten."""
    start = now - timedelta(days=days)
    visits = _walk(rng, start, now)
    onoff = ("on", "off")
    history = {
        "binary_sensor.lounge_pir": _motion(rng, visits["Lounge"], pulses=True),
        "binary_sensor.lounge": _motion(rng, visits["Lounge"], pulses=False),
        "binary_sensor.hall_pir": _motion(rng, visits["Hall"], pulses=True),
        "binary_sensor.bedroom": _motion(rng, visits["Bedroom"], pulses=False),
        SLEEPER: _sleeping(rng, start, now),
        "media_player.lounge_tv": _switching(
            rng, start, now, ("playing", "paused", "idle", "off"), 6000
        ),
        "media_player.speaker": _switching(rng, start, now, ("playing", "off"), 20000),
        "media_player.radio": _switching(
            rng, start, now, ("playing", "paused", "off"), 9000
        ),
        "binary_sensor.console": _switching(
            rng, start, now, ("on", "off", "standby"), 5000
        ),
        "binary_sensor.kettle": _switching(rng, start, now, onoff, 2000),
        "binary_sensor.patio": _switching(rng, start, now, onoff, 8000),
        "binary_sensor.front_door": _switching(rng, start, now, onoff, 3000),
        "binary_sensor.bedroom_window": _switching(rng, start, now, onoff, 25000),
        "sensor.lounge_light": _numbers(rng, start, now),
        "sensor.lounge_temperature": _numbers(rng, start, now),
        "sensor.bedroom_co2": _numbers(rng, start, now),
        "sensor.kitchen_humidity": _numbers(rng, start, now),
        # Recorded, but not one of ours.
        "binary_sensor.neighbour": _switching(rng, start, now, onoff, 3000),
    }
    return {e: _spoil(rng, states, now) for e, states in history.items()}


class Seed(Protocol):
    """What ``RecorderSeed`` offers; the old database's seed did too."""

    async def async_prior(self, area_name: str, now: datetime) -> PriorSeed: ...

    async def async_zone(
        self, area_names: Sequence[str], now: datetime
    ) -> PriorSeed: ...

    async def async_sensors(
        self,
        area_name: str,
        binary: Mapping[str, Sequence[str]],
        numeric: Sequence[str],
        now: datetime,
    ) -> SensorSeed: ...

    async def async_transitions(self) -> Counts | None: ...


def _sums(hours: Mapping[datetime, Sequence[float]], now: datetime) -> list[float]:
    """Each column's total, then its total weighted by the hour it is in.

    So time that moves to another hour shows as well as time gained or lost.
    """
    columns = list(zip(*hours.values(), strict=True))
    ages = [(now - hour).total_seconds() / 3600 for hour in hours]
    return [
        len(hours),
        *(round(sum(column), 3) for column in columns),
        *(
            round(sum(v * age for v, age in zip(column, ages, strict=True)), 1)
            for column in columns
        ),
    ]


async def measure(
    house: AreaOccupancyCoordinator, seed: Seed, now: datetime
) -> dict[str, Any]:
    """Everything a seed gives this house, summed up."""
    found: dict[str, Any] = {}
    for name in AREAS:
        hours, current = await seed.async_prior(name, now)
        found[f"prior {name}"] = _sums({**hours, now: current}, now)
        learn = learnable_sensors(house.areas[name].entities.entities)
        by_hour, in_progress = await seed.async_sensors(
            name, learn.binary, learn.numeric, now
        )
        rows = {**by_hour, now: in_progress}
        found[f"occupied {name}"] = _sums(
            {h: [r.occupied] for h, r in rows.items()}, now
        )
        for kind in ("binary", "numeric"):
            for entity_id in sorted(
                {e for r in rows.values() for e in getattr(r, kind)}
            ):
                found[entity_id] = _sums(
                    {
                        h: getattr(r, kind)[entity_id]
                        for h, r in rows.items()
                        if entity_id in getattr(r, kind)
                    },
                    now,
                )
    for members in (AREAS, AREAS[:3], ["Lounge", "Hall"]):
        hours, current = await seed.async_zone(members, now)
        found["zone " + "+".join(members)] = _sums({**hours, now: current}, now)
    for chain, by_slot in sorted((await seed.async_transitions() or {}).items()):
        counted = {
            f"{to} {slot}": n for slot, tos in by_slot.items() for to, n in tos.items()
        }
        found[f"chain {chain}"] = dict(sorted(counted.items()))
    return found


CASES = [
    (seed, *when)
    for seed, when in enumerate(
        [
            (utc(2026, 11, 29, 14, 37), "Europe/London"),
            # Ten days with the clocks going back, and going forward.
            (utc(2026, 10, 29, 3, 12), "Europe/London"),
            (utc(2026, 3, 12, 23, 59), "US/Eastern"),
            # On the hour, and an hour that isn't an hour locally.
            (utc(2026, 11, 29, 0, 0), "Asia/Kathmandu"),
        ]
        * 2
    )
]


async def random_house(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory, seed: int, now: datetime
) -> tuple[AreaOccupancyCoordinator, dict[str, bool]]:
    """A house with its history recorded, and the sensors it knows as PIRs."""
    freezer.move_to(now)
    rng = random.Random(seed)
    house = _house(hass, now, rng)
    await record(hass, _history(rng, now, [12, 4, 9.9, 13, 11][seed % 5]))
    # Half the houses have labelled one sensor live already.
    return house, {"binary_sensor.lounge": True} if seed % 2 else {}


@pytest.mark.parametrize(("seed", "now", "zone"), CASES)
async def test_the_seed_equals_the_old_databases(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    seed: int,
    now: datetime,
    zone: str,
) -> None:
    await hass.config.async_set_time_zone(zone)
    house, known = await random_house(hass, freezer, seed, now)

    # The old database told PIRs by their median stretch; the golden figures
    # test the counting, so the same sensors are named as PIRs here.
    def pirs(_area: str, recorded: Mapping[str, Sequence[float]]) -> set[str]:
        return {
            entity_id
            for entity_id, lengths in recorded.items()
            if known.get(entity_id, len(lengths) < 10 or median(lengths) < 120)
        }

    # Nor did it ask whether anyone was there for a media player (#1201).
    def always(
        _self: RecorderSeed, _area: object, states: Mapping[str, object], now: datetime
    ) -> dict[str, list[tuple[datetime, datetime]]]:
        return {entity_id: [(now - timedelta(days=30), now)] for entity_id in states}

    with (
        patch.object(house.ground_truth, "learn_activations", side_effect=pirs),
        patch.object(RecorderSeed, "_media_counts", always),
    ):
        found = await measure(house, RecorderSeed(house), now)

    expected = json.loads(EXPECTED.read_text())[str(seed)]
    assert found.keys() == expected.keys()
    for key, value in expected.items():
        assert found[key] == pytest.approx(value, rel=1e-9, abs=0.2), key
    # Not an empty comparison.
    assert found["prior Lounge"][1] > 3600
    assert any(not key.endswith("|") for key in found if key.startswith("chain "))
