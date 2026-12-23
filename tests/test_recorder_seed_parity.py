"""TEMPORARY: the recorder seed equals the old database's, sensor by sensor.

Delete this file in the PR that deletes ``db/`` (#721): it runs the old code.
``test_recorder_seed`` keeps fixed numbers for the same rules.

Both sides read one recorder history. The old side is what a new install
ran: an empty throwaway database, filled by ``db.sync_states`` and read by
:mod:`database_seed`. One read fills it for every area (see the last tests
for what that and the other differences change).
"""

from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
import random
from typing import Any
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy import database_seed
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.data.likelihood_statistics import SensorHours
from custom_components.area_occupancy.data.occupancy_statistics import utc
from custom_components.area_occupancy.data.sensor_statistics import learnable_sensors
from custom_components.area_occupancy.db.core import AreaOccupancyDB
from custom_components.area_occupancy.db.transitions import record_transitions_for_entry
from custom_components.area_occupancy.recorder_seed import RecorderSeed
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er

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
    house.away_spans = [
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

    The old sync cut longer stretches short even for sensors that only
    learn; that difference has its own test.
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


async def _old_database(
    house: AreaOccupancyCoordinator, path: Path, only: list[str] | None = None
) -> AreaOccupancyDB:
    """An empty throwaway database, filled from the recorder."""

    def build() -> AreaOccupancyDB:
        db = AreaOccupancyDB(house, db_path=path)
        db.initialize_database()
        db.save_data()
        return db

    db = await house.hass.async_add_executor_job(build)
    await db.sync_states(only=only)
    return db


def _assert_same(new: Any, old: Any) -> None:
    """The same hours, and within rounding the same totals in each."""
    (new_hours, new_current), (old_hours, old_current) = new, old
    assert new_hours.keys() == old_hours.keys()
    for hour in [*old_hours, None]:
        mine = new_current if hour is None else new_hours[hour]
        theirs = old_current if hour is None else old_hours[hour]
        if not isinstance(theirs, SensorHours):
            assert tuple(mine) == pytest.approx(tuple(theirs), abs=1e-6), hour
            continue
        assert mine.occupied == pytest.approx(theirs.occupied, abs=1e-6), hour
        for a, b in ((mine.binary, theirs.binary), (mine.numeric, theirs.numeric)):
            assert a.keys() == b.keys(), hour
            for entity_id, row in b.items():
                assert tuple(a[entity_id]) == pytest.approx(
                    tuple(row), rel=1e-9, abs=1e-6
                ), (hour, entity_id)


@pytest.mark.parametrize(
    ("now", "zone"),
    [
        (utc(2026, 11, 29, 14, 37), "Europe/London"),
        # Ten days with the clocks going back, and going forward.
        (utc(2026, 10, 29, 3, 12), "Europe/London"),
        (utc(2026, 3, 12, 23, 59), "US/Eastern"),
        # On the hour, and an hour that isn't an hour locally.
        (utc(2026, 11, 29, 0, 0), "Asia/Kathmandu"),
    ],
)
@pytest.mark.parametrize("seed", range(5))
async def test_the_recorder_seed_equals_the_old_databases(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
    now: datetime,
    zone: str,
    seed: int,
) -> None:
    await hass.config.async_set_time_zone(zone)
    freezer.move_to(now)
    rng = random.Random(seed)
    house = _house(hass, now, rng)
    await record(hass, _history(rng, now, [12, 4, 9.9, 13, 11][seed]))
    # Half the houses have labelled one sensor live already.
    known = {"binary_sensor.lounge": True} if seed % 2 else {}

    with patch.object(house, "pulse_classification", return_value=known):
        db = await _old_database(house, tmp_path / "old.db")
        new = RecorderSeed(house)
        occupied = 0.0
        for name in AREAS:
            old_prior = await database_seed.async_prior_seed(house, db, name, now)
            _assert_same(await new.async_prior(name, now), old_prior)
            occupied += sum(h.occupied for h in old_prior[0].values())

            learn = learnable_sensors(house.areas[name].entities.entities)
            old_sensors = await database_seed.async_sensor_seed(
                house, db, name, learn.binary, learn.numeric, now
            )
            _assert_same(
                await new.async_sensors(name, learn.binary, learn.numeric, now),
                old_sensors,
            )
            assert any(h.binary for h in old_sensors[0].values())

        for members in (AREAS, AREAS[:3], ["Lounge", "Hall"]):
            _assert_same(
                await new.async_zone(members, now),
                await database_seed.async_zone_seed(house, db, members, now),
            )

        await hass.async_add_executor_job(
            record_transitions_for_entry, db, house.entry_id
        )
        old_counts = await database_seed.async_transition_seed(house, db)
        assert await new.async_transitions() == old_counts

    # Not an empty comparison.
    assert occupied > 3600
    assert old_counts
    assert any("|" in chain and chain.split("|")[1] for chain in old_counts)
    await hass.async_add_executor_job(db.engine.dispose)


async def test_a_renamed_sensors_history_is_read_under_its_new_id(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> None:
    """The recorder moves the history with the id; both sides follow."""
    registry = er.async_get(hass)
    registry.async_get_or_create(
        "binary_sensor", "test", "pir", suggested_object_id="old_pir"
    )
    now = utc(2026, 11, 29, 14, 37)
    await record(
        hass,
        {
            "binary_sensor.old_pir": [
                (now - timedelta(hours=9), "off"),
                (now - timedelta(hours=8), "on"),
                (now - timedelta(hours=7), "off"),
            ]
        },
    )
    registry.async_update_entity(
        "binary_sensor.old_pir", new_entity_id="binary_sensor.new_pir"
    )
    await async_wait_recording_done(hass)
    freezer.move_to(now)
    house = make_house(hass, {"Lounge": {"motion_sensors": ["binary_sensor.new_pir"]}})
    db = await _old_database(house, tmp_path / "old.db")

    old = await database_seed.async_prior_seed(house, db, "Lounge", now)
    _assert_same(await RecorderSeed(house).async_prior("Lounge", now), old)
    assert sum(h.occupied for h in old[0].values()) == pytest.approx(3600.0)
    await hass.async_add_executor_job(db.engine.dispose)


NOW = utc(2026, 11, 29, 14, 30)
PIR = "binary_sensor.pir"
KETTLE = "binary_sensor.kettle"
LIGHT = "sensor.light"
DOOR = "binary_sensor.door"


def _ago(hours: float) -> datetime:
    return NOW - timedelta(hours=hours)


# --- The upgrade's own seed ---


@pytest.mark.parametrize("purged", [True, False])
async def test_the_upgrade_seeds_sensors_against_every_occupied_hour(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
    purged: bool,
) -> None:
    """Neither a purged area nor one last analysed hours ago misses any.

    The old analysis cached an area's occupied spans; the cache ends at its
    last run and is deleted with the area.
    """
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [PIR], "appliances": [KETTLE]}}
    )
    states = [(_ago(230), "off")]
    for day in range(9, -1, -1):
        # Three hours a day, the last three after the old database's last run.
        states += [(_ago(24 * day + 4), "on"), (_ago(24 * day + 1), "off")]
    await record(hass, {PIR: states, KETTLE: states})
    old = tmp_path / "area_occupancy.db"
    freezer.move_to(_ago(6))
    db = await _old_database(house, old)
    spans = db.get_occupied_intervals("Lounge", _ago(24 * 30))
    assert sum((b - a).total_seconds() for a, b in spans) == 27 * 3600
    db.save_occupied_intervals_cache("Lounge", spans, "motion_sensors")
    await hass.async_add_executor_job(db.engine.dispose)

    freezer.move_to(NOW)
    with patch.object(database_seed, "real_database_path", return_value=old):
        source = database_seed.SeedSource(
            house, frozenset({"Lounge"}) if purged else frozenset()
        )
        hours, current = await source.async_sensors("Lounge", {KETTLE: ["on"]}, [], NOW)
        await source.async_close()
    assert sum(h.occupied for h in hours.values()) == pytest.approx(30 * 3600)
    kettle = [h.binary[KETTLE] for h in hours.values() if KETTLE in h.binary]
    assert sum(k.active_occupied for k in kettle) == pytest.approx(30 * 3600)
    assert sum(k.active_empty for k in kettle) == 0
    assert current.occupied == 0


# --- Where the two differ, on purpose ---


async def test_a_door_open_for_days_is_no_longer_cut_short(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> None:
    """The old sync kept 13 h of any active stretch; live counting never did."""
    freezer.move_to(NOW)
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [PIR], "door_sensors": [DOOR]}}
    )
    await record(
        hass,
        {
            PIR: [(_ago(60), "off")],
            DOOR: [(_ago(50), "off"), (_ago(48), "on"), (_ago(2), "off")],
        },
    )
    db = await _old_database(house, tmp_path / "old.db")
    learn = {DOOR: ["open"]}

    def shut(seed: Any) -> float:
        rows = [h.binary[DOOR] for h in seed[0].values() if DOOR in h.binary]
        return sum(r.active_empty for r in rows) / 3600

    old = await database_seed.async_sensor_seed(house, db, "Lounge", learn, [], NOW)
    new = await RecorderSeed(house).async_sensors("Lounge", learn, [], NOW)
    # The house's door counts as active when closed ("off").
    assert (shut(old), shut(new)) == (pytest.approx(13.0), pytest.approx(46.0))
    await hass.async_add_executor_job(db.engine.dispose)


async def test_a_sensor_in_two_areas_counts_in_both(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> None:
    """The old table kept a sensor's rows under one area only: the last."""
    freezer.move_to(NOW)
    house = make_house(
        hass,
        {"Lounge": {"motion_sensors": [PIR]}, "Diner": {"motion_sensors": [PIR]}},
    )
    await record(hass, {PIR: [(_ago(6), "on"), (_ago(5), "off")]})
    db = await _old_database(house, tmp_path / "old.db")
    new = RecorderSeed(house)

    old_lounge = await database_seed.async_prior_seed(house, db, "Lounge", NOW)
    assert old_lounge[0] == {}
    diner = await new.async_prior("Diner", NOW)
    _assert_same(diner, await database_seed.async_prior_seed(house, db, "Diner", NOW))
    assert await new.async_prior("Lounge", NOW) == diner
    await hass.async_add_executor_job(db.engine.dispose)


async def test_an_area_seeded_after_another_is_read_in_one_piece(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> None:
    """The old read split a later area's history an hour before the last row.

    The state running at the split was sampled a second time there, so the
    result depended on which area came first.
    """
    freezer.move_to(NOW)
    house = make_house(
        hass,
        {
            "Hall": {"motion_sensors": ["binary_sensor.hall"]},
            "Lounge": {"motion_sensors": [PIR], "illuminance_sensors": [LIGHT]},
        },
    )
    await record(
        hass,
        {
            "binary_sensor.hall": [(_ago(6), "off")],
            PIR: [(_ago(6), "off")],
            LIGHT: [(_ago(5), "10"), (_ago(0.5), "20")],
        },
    )

    def count(seed: Any) -> float:
        rows = [*seed[0].values(), seed[1]]
        return sum(h.numeric[LIGHT].empty_count for h in rows if LIGHT in h.numeric)

    db = await _old_database(house, tmp_path / "old.db", ["binary_sensor.hall"])
    await db.sync_states(only=[PIR, LIGHT])
    old = await database_seed.async_sensor_seed(house, db, "Lounge", {}, [LIGHT], NOW)
    new = await RecorderSeed(house).async_sensors("Lounge", {}, [LIGHT], NOW)
    assert (count(old), count(new)) == (3.0, 2.0)
    await hass.async_add_executor_job(db.engine.dispose)


async def test_a_state_of_nan_no_longer_stops_the_seed(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> None:
    """SQLite stores ``nan`` as NULL, which failed the whole area's read."""
    freezer.move_to(NOW)
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [PIR], "illuminance_sensors": [LIGHT]}}
    )
    await record(
        hass,
        {
            PIR: [(_ago(6), "off")],
            LIGHT: [(_ago(5), "10"), (_ago(4), "nan"), (_ago(3), "20")],
        },
    )
    with pytest.raises(HomeAssistantError):
        await _old_database(house, tmp_path / "old.db")
    hours, _ = await RecorderSeed(house).async_sensors("Lounge", {}, [LIGHT], NOW)
    assert sum(h.numeric[LIGHT].empty_count for h in hours.values() if h.numeric) == 2
