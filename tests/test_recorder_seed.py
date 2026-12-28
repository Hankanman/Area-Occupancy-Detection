"""Seeding from the recorder's history, against numbers worked out by hand.

Each history here is small enough to count on paper.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
import threading
from typing import Any
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.components.recorder.common import async_wait_recording_done
from sqlalchemy.exc import OperationalError

from custom_components.area_occupancy.const import CONF_VERSION, DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.learning import recorder_seed
from custom_components.area_occupancy.learning.area_statistics import (
    async_apply_sensor_statistics,
    async_prepare_prior_statistics,
    statistics_seeded,
)
from custom_components.area_occupancy.learning.ground_truth import (
    LabelerState,
    LiveLabeler,
)
from custom_components.area_occupancy.learning.intervals import entity_active_states
from custom_components.area_occupancy.learning.likelihood_statistics import (
    BinaryHour,
    NumericHour,
)
from custom_components.area_occupancy.learning.occupancy_statistics import HourTotals
from custom_components.area_occupancy.learning.recorder_seed import (
    RecorderSeed,
    async_clear_times,
    numeric_samples,
    sensor_hours,
    state_rows,
)
from custom_components.area_occupancy.learning.transitions import Counts
from custom_components.area_occupancy.time_utils import to_local
from custom_components.area_occupancy.tracker.model import KIND_PIR, KIND_PRESENCE
from homeassistant.components.recorder import Recorder, get_instance
from homeassistant.components.recorder.db_schema import States, StatesMeta
from homeassistant.components.recorder.history import get_significant_states
from homeassistant.components.recorder.util import session_scope
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar, entity_registry as er

from .conftest import make_area_subentries
from .times import utc

# The recorder must be set up before ``hass``; see test_data_statistics_store.


@pytest.fixture
def coordinator() -> None:
    """Not needed: these tests build their own, on the recorder's ``hass``."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests use a real config entry."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: these tests use the recorder only."""


# A Sunday, 14:30 UTC.
NOW = utc(2026, 11, 29, 14, 30)
States_ = Sequence[tuple[datetime, str]]


def make_house(
    hass: HomeAssistant, areas: Mapping[str, dict[str, Any]]
) -> AreaOccupancyCoordinator:
    """A coordinator with these areas (by name), nothing learned."""
    registry = ar.async_get(hass)
    ids = {name: registry.async_get_or_create(name).id for name in areas}
    rows = [
        {
            "purpose": "social",
            "threshold": 50.0,
            # A sensor with few activations counts as a PIR and is extended.
            "motion_timeout": 0,
            **config,
            "area_id": ids[name],
            "adjacent_areas": [ids[n] for n in config.get("adjacent_areas", [])],
        }
        for name, config in areas.items()
    ]
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONF_VERSION,
        data={},
        options={},
        subentries_data=[
            s.as_dict() | {"data": dict(s.data)}
            for s in make_area_subentries(rows, hass).values()
        ],
    )
    entry.add_to_hass(hass)
    house = AreaOccupancyCoordinator(hass, entry)
    house._load_areas_from_config()  # noqa: SLF001
    return house


async def record(hass: HomeAssistant, history: Mapping[str, States_]) -> None:
    """Write states straight into the recorder's database."""
    instance = get_instance(hass)

    def write() -> None:
        with session_scope(hass=hass) as session:
            for entity_id, states in history.items():
                meta = StatesMeta(entity_id=entity_id)
                session.add(meta)
                session.flush()
                session.add_all(
                    States(
                        metadata_id=meta.metadata_id,
                        state=state,
                        last_updated_ts=at.timestamp(),
                    )
                    for at, state in states
                )

    await instance.async_add_executor_job(write)
    instance.states_manager._oldest_ts = min(  # noqa: SLF001
        at.timestamp() for states in history.values() for at, _ in states
    )


def ago(**kwargs: float) -> datetime:
    """That long before ``NOW``."""
    return NOW - timedelta(**kwargs)


@pytest.fixture(autouse=True)
def frozen(recorder_mock: Recorder, freezer: FrozenDateTimeFactory) -> None:
    """Time stands still at ``NOW``."""
    freezer.move_to(NOW)


MOTION = "binary_sensor.motion"
DOOR = "binary_sensor.door"
TV = "media_player.tv"
CO2 = "sensor.co2"
SLEEP = "binary_sensor.lounge_sleep"


async def test_prior_hours_from_an_afternoon(hass: HomeAssistant) -> None:
    """On 12:10-12:40 and 14:20 to now; unavailable 13:00-13:30."""
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    day = NOW.replace(hour=0, minute=0)
    await record(
        hass,
        {
            MOTION: [
                (day + timedelta(hours=12), "off"),
                (day + timedelta(hours=12, minutes=10), "on"),
                (day + timedelta(hours=12, minutes=40), "off"),
                (day + timedelta(hours=13), "unavailable"),
                (day + timedelta(hours=13, minutes=30), "off"),
                (day + timedelta(hours=14, minutes=20), "on"),
            ]
        },
    )

    hours, current = await RecorderSeed(house).async_prior("Lounge", NOW)

    assert hours == {
        day + timedelta(hours=12): HourTotals(1800.0, 3600.0, 1200.0, 1800.0),
        day + timedelta(hours=13): HourTotals(0.0, 1800.0, 0.0, 0.0),
    }
    assert current == HourTotals(600.0, 1800.0, 600.0, 1800.0)


async def test_away_time_is_left_out(hass: HomeAssistant) -> None:
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [(ago(hours=2.5), "on")]})
    house.household.away_spans = [(ago(hours=2), ago(hours=1))]

    hours, current = await RecorderSeed(house).async_prior("Lounge", NOW)

    assert hours == {
        ago(hours=2.5): HourTotals(1800.0, 1800.0, 1800.0, 1800.0),
        ago(hours=1.5): HourTotals(1800.0, 1800.0, 0.0, 0.0),
    }
    assert current == HourTotals(1800.0, 1800.0, 1800.0, 1800.0)


async def test_a_pir_is_extended_by_the_timeout_and_a_known_presence_sensor_isnt(
    hass: HomeAssistant,
) -> None:
    """Ten 10 s pulses: 10 x (10 + 60) s with the timeout, 10 x 10 s without."""
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [MOTION], "motion_timeout": 60}}
    )
    states = [(ago(hours=3), "off")]
    for minute in range(0, 50, 5):
        start = ago(hours=2.5) + timedelta(minutes=minute)
        states += [(start, "on"), (start + timedelta(seconds=10), "off")]
    await record(hass, {MOTION: states})

    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    assert sum(h.occupied for h in hours.values()) == pytest.approx(700.0)

    with patch.object(
        house.ground_truth, "sensor_kind", return_value=(KIND_PRESENCE, "test")
    ):
        hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    assert sum(h.occupied for h in hours.values()) == pytest.approx(100.0)


def _holding(long: int, short: int) -> list[tuple[datetime, str]]:
    """``long`` 40-minute stretches, then ``short`` 1-minute ones, hourly."""
    states = [(ago(hours=72), "off")]
    for n, minutes in enumerate([40] * long + [1] * short):
        start = ago(hours=70) + timedelta(hours=n)
        states += [(start, "on"), (start + timedelta(minutes=minutes), "off")]
    return states


async def test_the_seed_and_live_labelling_judge_an_unknown_sensor_alike(
    hass: HomeAssistant,
) -> None:
    """Nothing says what it is and it often holds: presence in both (#1055)."""
    config = {"Lounge": {"motion_sensors": [MOTION], "motion_timeout": 60}}
    house = make_house(hass, config)
    await record(hass, {MOTION: _holding(10, 15)})

    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)

    # Not one second of motion timeout.
    assert sum(h.occupied for h in hours.values()) == pytest.approx(10 * 2400 + 15 * 60)
    assert house.ground_truth.sensor_kind(MOTION)[0] == KIND_PRESENCE
    area = house.areas["Lounge"]
    house.ground_truth.label("Lounge", area, NOW)
    assert area.entities.entities[MOTION].decay_delay == 0

    # After a restart, from what the Store kept, before anything new happens.
    restarted = make_house(hass, config)
    saved = house.ground_truth.labelers["Lounge"].state.to_dict()
    restarted.ground_truth.labelers["Lounge"] = LiveLabeler(
        LabelerState.from_dict(saved)
    )
    assert restarted.ground_truth.sensor_kind(MOTION)[0] == KIND_PRESENCE


async def test_too_few_activations_seed_as_a_pir(hass: HomeAssistant) -> None:
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [MOTION], "motion_timeout": 60}}
    )
    await record(hass, {MOTION: _holding(19, 0)})

    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)

    assert sum(h.occupied for h in hours.values()) == pytest.approx(19 * 2460)
    assert house.ground_truth.sensor_kind(MOTION)[0] == KIND_PIR


async def test_a_stretch_still_running_is_not_an_activation(
    hass: HomeAssistant,
) -> None:
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [*_holding(19, 0), (ago(hours=1), "on")]})

    await RecorderSeed(house).async_prior("Lounge", NOW)

    assert len(house.ground_truth.labelers["Lounge"].state.durations[MOTION]) == 19


async def test_the_state_at_the_window_start_counts_from_there(
    hass: HomeAssistant,
) -> None:
    """The recorder is read ten days back; what ran then is watched from then."""
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [(ago(days=12), "off")]})
    hours, current = await RecorderSeed(house).async_prior("Lounge", NOW)
    watched = sum(h.observed for h in hours.values()) + current.observed
    assert watched == pytest.approx(10 * 86400)
    assert min(hours) == ago(days=10).replace(minute=0)


async def test_stuck_sensors_count_up_to_their_limit(hass: HomeAssistant) -> None:
    """On for four days: only as long as the health check would believe."""
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [(ago(days=5), "on"), (ago(days=1), "off")]})
    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    # The motion limit in a living room is 8 h; the row itself stops at 13 h.
    assert sum(h.occupied for h in hours.values()) == pytest.approx(8 * 3600)
    # Unwatched between the row's cap and the next state.
    assert sum(h.observed for h in hours.values()) == pytest.approx(
        13 * 3600 + 86400 - 1800
    )


@pytest.mark.parametrize(("purpose", "hours"), [("social", 8), ("relaxing", 13)])
async def test_the_stuck_limit_follows_the_purpose(
    hass: HomeAssistant, purpose: str, hours: int
) -> None:
    """A media room's 32 h limit is longer than any one stretch counts for."""
    house = make_house(
        hass, {"Lounge": {"purpose": purpose, "motion_sensors": [MOTION]}}
    )
    await record(hass, {MOTION: [(ago(days=5), "on"), (ago(days=1), "off")]})
    seeded, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    assert sum(h.occupied for h in seeded.values()) == pytest.approx(hours * 3600)


async def test_a_renamed_sensors_history_is_read_under_its_new_id(
    hass: HomeAssistant,
) -> None:
    """The recorder moves the history with the id."""
    registry = er.async_get(hass)
    registry.async_get_or_create(
        "binary_sensor", "test", "pir", suggested_object_id="old_pir"
    )
    await record(
        hass,
        {
            "binary_sensor.old_pir": [
                (ago(hours=9), "off"),
                (ago(hours=8), "on"),
                (ago(hours=7), "off"),
            ]
        },
    )
    registry.async_update_entity(
        "binary_sensor.old_pir", new_entity_id="binary_sensor.new_pir"
    )
    await async_wait_recording_done(hass)
    house = make_house(hass, {"Lounge": {"motion_sensors": ["binary_sensor.new_pir"]}})
    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    assert sum(h.occupied for h in hours.values()) == pytest.approx(3600.0)


async def test_a_sensor_in_two_areas_counts_in_both(hass: HomeAssistant) -> None:
    house = make_house(
        hass,
        {"Lounge": {"motion_sensors": [MOTION]}, "Diner": {"motion_sensors": [MOTION]}},
    )
    await record(hass, {MOTION: [(ago(hours=6), "on"), (ago(hours=5), "off")]})
    seed = RecorderSeed(house)
    lounge = await seed.async_prior("Lounge", NOW)
    assert sum(h.occupied for h in lounge[0].values()) == pytest.approx(3600.0)
    assert await seed.async_prior("Diner", NOW) == lounge


async def test_media_counts_in_its_configured_states_only(hass: HomeAssistant) -> None:
    house = make_house(
        hass,
        {
            "Lounge": {
                "motion_sensors": [MOTION],
                "media_devices": [TV],
                "media_active_states": ["playing"],
            }
        },
    )
    await record(
        hass,
        {
            MOTION: [
                (ago(hours=6), "off"),
                # Someone puts it on (see the media rule's tests below).
                (ago(hours=5, seconds=30), "on"),
                (ago(hours=5), "off"),
            ],
            TV: [
                (ago(hours=5), "playing"),
                (ago(hours=4), "paused"),
                (ago(hours=3), "idle"),
            ],
        },
    )
    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    assert sum(h.occupied for h in hours.values()) == pytest.approx(3630.0)


@pytest.mark.parametrize(
    ("motion", "occupied"),
    [
        # Nobody was there: a TV that wakes on a timer, a phone casting.
        ([(6.0, "off")], 0),
        # Someone put it on, then sat still for the rest.
        ([(6.0, "off"), (5.05, "on"), (5.0, "off")], 2 * 3600 + 180),
        # Someone came in an hour after it did.
        ([(6.0, "off"), (4.0, "on"), (3.95, "off")], 3600),
        # Someone left long before it came on.
        ([(8.0, "on"), (7.0, "off")], 3600),
        # The motion sensor was down all along: nothing else to go by.
        ([(6.0, "unavailable")], 2 * 3600),
    ],
)
async def test_media_counts_once_motion_backs_it(
    hass: HomeAssistant, motion: list[tuple[float, str]], occupied: float
) -> None:
    """A TV on by itself taught the room it was occupied (#1201)."""
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [MOTION], "media_devices": [TV]}}
    )
    await record(
        hass,
        {
            MOTION: [(ago(hours=at), state) for at, state in motion],
            TV: [(ago(hours=5), "playing"), (ago(hours=3), "off")],
        },
    )
    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    assert sum(h.occupied for h in hours.values()) == pytest.approx(occupied, abs=1)


async def test_a_stuck_motion_sensor_doesnt_back_a_tv(hass: HomeAssistant) -> None:
    """It reads off once it's called stuck, as it does live (#1201)."""
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [MOTION], "media_devices": [TV]}}
    )
    await record(
        hass,
        {
            MOTION: [(ago(days=6), "on"), (ago(days=1), "off")],
            TV: [(ago(days=2), "playing"), (ago(days=2, hours=-2), "off")],
        },
    )
    hours, _ = await RecorderSeed(house).async_sensors(
        "Lounge", {TV: ["playing"]}, [], NOW
    )
    rows = [h.binary[TV] for h in hours.values() if TV in h.binary]
    assert sum(r.active_occupied for r in rows) == 0
    assert sum(r.active_empty for r in rows) == 2 * 3600


async def test_a_tv_on_by_itself_is_learned_as_on_in_an_empty_room(
    hass: HomeAssistant,
) -> None:
    """So AOD learns that this TV says little about the room (#1201)."""
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [MOTION], "media_devices": [TV]}}
    )
    await record(
        hass,
        {
            MOTION: [(ago(hours=6), "off")],
            TV: [(ago(hours=5), "playing"), (ago(hours=3), "off")],
        },
    )
    hours, _ = await RecorderSeed(house).async_sensors(
        "Lounge", {TV: ["playing"]}, [], NOW
    )
    rows = [h.binary[TV] for h in hours.values() if TV in h.binary]
    assert sum(r.active_empty for r in rows) == 2 * 3600
    assert sum(r.active_occupied for r in rows) == 0


async def test_media_in_a_room_without_motion_always_counts(
    hass: HomeAssistant,
) -> None:
    house = make_house(hass, {"Lounge": {"media_devices": [TV]}})
    await record(hass, {TV: [(ago(hours=5), "playing"), (ago(hours=3), "off")]})
    hours, _ = await RecorderSeed(house).async_sensors(
        "Lounge", {TV: ["playing"]}, [], NOW
    )
    assert sum(h.occupied for h in hours.values()) == 2 * 3600


@pytest.mark.parametrize(("hold", "occupied"), [(True, 3600), (False, 0)])
async def test_someone_behind_a_shut_door_backs_a_later_tv(
    hass: HomeAssistant, hold: bool, occupied: float
) -> None:
    """The closed-door hold's room, as live: still, but they can't have left."""
    house = make_house(
        hass,
        {
            "Lounge": {
                "motion_sensors": [MOTION],
                "door_sensors": [DOOR],
                "media_devices": [TV],
                "wasp_enabled": hold,
            }
        },
    )
    assert house.areas["Lounge"].config.closed_door_hold is hold
    await record(
        hass,
        {
            DOOR: [(ago(hours=6), "off")],
            MOTION: [
                (ago(hours=6), "off"),
                (ago(hours=5, minutes=1), "on"),
                (ago(hours=5), "off"),
            ],
            # Half an hour after they last moved.
            TV: [(ago(hours=4, minutes=30), "playing"), (ago(hours=3.5), "off")],
        },
    )
    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    assert sum(h.occupied for h in hours.values()) == pytest.approx(60 + occupied)


async def test_a_zone_is_watched_while_every_room_is(hass: HomeAssistant) -> None:
    house = make_house(
        hass,
        {
            "Lounge": {"motion_sensors": [MOTION]},
            "Hall": {"motion_sensors": ["binary_sensor.hall"]},
        },
    )
    await record(
        hass,
        {
            MOTION: [
                (ago(hours=4.5), "off"),
                (ago(hours=3.5), "on"),
                (ago(hours=2.5), "off"),
            ],
            "binary_sensor.hall": [(ago(hours=2.5), "off")],
        },
    )
    hours, current = await RecorderSeed(house).async_zone(["Lounge", "Hall"], NOW)
    # The hour the lounge was occupied, though the hall wasn't watched yet...
    assert sum(h.occupied for h in hours.values()) == pytest.approx(3600.0)
    # ...and both rooms from two and a half hours ago.
    assert sum(h.observed for h in hours.values()) == pytest.approx(3 * 3600.0)
    assert current == HourTotals(0.0, 1800.0, 0.0, 1800.0)


async def test_away_time_is_left_out_of_a_zone(hass: HomeAssistant) -> None:
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [(ago(hours=2.5), "on")]})
    house.household.away_spans = [(ago(hours=2.5), ago(hours=0.5))]
    hours, current = await RecorderSeed(house).async_zone(["Lounge"], NOW)
    assert sum(h.occupied for h in hours.values()) == 0
    assert current == HourTotals(1800.0, 1800.0, 1800.0, 1800.0)


async def test_a_short_gap_is_still_watched(hass: HomeAssistant) -> None:
    """Nine minutes unavailable is a restart; eleven isn't."""
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(
        hass,
        {
            MOTION: [
                (ago(hours=4.5), "off"),
                (ago(hours=4), "unavailable"),
                (ago(hours=4) + timedelta(minutes=9), "off"),
                (ago(hours=3), "unavailable"),
                (ago(hours=3) + timedelta(minutes=11), "off"),
            ]
        },
    )
    hours, _ = await RecorderSeed(house).async_prior("Lounge", NOW)
    watched = sum(h.observed for h in hours.values())
    assert watched == pytest.approx(4 * 3600 - 11 * 60)


async def test_a_sleeping_person_occupies_the_room(hass: HomeAssistant) -> None:
    """The area's own sleep sensor counts, with no motion all night."""
    house = make_house(hass, {"Bedroom": {"motion_sensors": [MOTION]}})
    area = house.areas["Bedroom"]
    area.entities.add_entity(
        area.factory.create_from_config_spec(SLEEP, InputType.SLEEP.value)
    )
    await record(
        hass,
        {
            MOTION: [(ago(hours=12), "off")],
            SLEEP: [(ago(hours=11.5), "on"), (ago(hours=4.5), "off")],
        },
    )
    hours, _ = await RecorderSeed(house).async_prior("Bedroom", NOW)
    assert sum(h.occupied for h in hours.values()) == pytest.approx(7 * 3600)


async def test_sensor_hours_split_by_occupancy(hass: HomeAssistant) -> None:
    """The door shut 12:00-13:00, the room occupied 12:20-13:30."""
    house = make_house(
        hass,
        {
            "Lounge": {
                "motion_sensors": [MOTION],
                "door_sensors": [DOOR],
                "door_active_state": "closed",
                "co2_sensors": [CO2],
            }
        },
    )
    noon = NOW.replace(hour=12, minute=0)

    def at(minutes: float) -> datetime:
        return noon + timedelta(minutes=minutes)

    await record(
        hass,
        {
            MOTION: [(at(0), "off"), (at(20), "on"), (at(90), "off")],
            DOOR: [(at(0), "off"), (at(60), "on"), (at(120), "unavailable")],
            CO2: [
                (ago(days=8), "1000"),  # older than numeric history goes
                (at(10), "400"),
                (at(20), "600"),  # the instant occupancy starts: occupied
                (at(40), "unavailable"),
                (at(45), "nan"),
                (at(50), "800"),
                (at(90), "500"),  # the instant it ends: empty
            ],
        },
    )

    hours, current = await RecorderSeed(house).async_sensors(
        "Lounge", {DOOR: ["closed"]}, [CO2], NOW
    )

    assert set(hours) == {noon, at(60)}
    assert hours[noon].occupied == 2400.0
    assert hours[noon].binary == {DOOR: BinaryHour(2400.0, 1200.0, 3600.0)}
    assert hours[noon].numeric == {
        CO2: NumericHour(2.0, 1400.0, 1_000_000.0, 1.0, 400.0, 160_000.0)
    }
    assert hours[at(60)].occupied == 1800.0
    assert hours[at(60)].binary == {DOOR: BinaryHour(0.0, 0.0, 3600.0)}
    assert hours[at(60)].numeric == {
        CO2: NumericHour(0.0, 0.0, 0.0, 1.0, 500.0, 250_000.0)
    }
    assert current.occupied == 0.0
    assert not current.binary
    assert not current.numeric


async def test_a_door_open_for_days_counts_in_full(hass: HomeAssistant) -> None:
    """Only evidence of occupancy is limited, as in live counting."""
    house = make_house(
        hass,
        {
            "Lounge": {
                "motion_sensors": [MOTION],
                "door_sensors": [DOOR],
                "media_devices": [TV],
            }
        },
    )
    await record(
        hass,
        {
            MOTION: [(ago(hours=51), "on"), (ago(hours=50), "off")],
            DOOR: [(ago(hours=50), "on"), (ago(hours=4), "off")],
            TV: [(ago(hours=50), "playing"), (ago(hours=4), "off")],
        },
    )
    hours, _ = await RecorderSeed(house).async_sensors(
        "Lounge", {DOOR: ["open"], TV: ["playing"]}, [], NOW
    )
    rows = [h.binary[DOOR] for h in hours.values() if DOOR in h.binary]
    assert sum(r.active_occupied + r.active_empty for r in rows) == 46 * 3600
    # A TV both tells occupancy (up to its limit) and is learned from.
    rows = [h.binary[TV] for h in hours.values() if TV in h.binary]
    assert sum(r.active_occupied + r.active_empty for r in rows) == 46 * 3600
    assert 3600 < sum(h.occupied for h in hours.values()) <= 14 * 3600


async def test_a_repeated_state_is_read(hass: HomeAssistant) -> None:
    """A restart records the running state again: watched afresh from there."""
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [(ago(hours=25), "on"), (ago(hours=5), "on")]})
    hours, current = await RecorderSeed(house).async_prior("Lounge", NOW)
    watched = sum(h.observed for h in hours.values()) + current.observed
    assert watched == pytest.approx((13 + 5) * 3600)


async def test_sensors_stop_where_the_rooms_history_does(
    hass: HomeAssistant,
) -> None:
    """Read later in the analysis, a door isn't counted against an unread room."""
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [MOTION], "door_sensors": [DOOR]}}
    )
    await record(hass, {MOTION: [(ago(hours=2), "on")], DOOR: [(ago(hours=2), "on")]})
    source = RecorderSeed(house)
    await source.async_prior("Lounge", NOW)
    _, current = await source.async_sensors(
        "Lounge", {DOOR: ["open"]}, [], NOW + timedelta(minutes=10)
    )
    assert current.binary[DOOR] == BinaryHour(1800.0, 0.0, 1800.0)


async def test_the_motion_timeout_doesnt_reach_past_now(hass: HomeAssistant) -> None:
    house = make_house(
        hass, {"Lounge": {"motion_sensors": [MOTION], "motion_timeout": 600}}
    )
    await record(
        hass,
        {MOTION: [(ago(minutes=20), "on"), (ago(minutes=1), "off")]},
    )
    _, current = await RecorderSeed(house).async_sensors("Lounge", {}, [], NOW)
    assert current.occupied == pytest.approx(1200.0)


async def test_transitions_between_neighbours(hass: HomeAssistant) -> None:
    """Lounge -> Hall -> Bedroom within the windows; the kitchen isn't adjacent."""
    neighbours = {
        "Lounge": ["Hall"],
        "Hall": ["Lounge", "Bedroom"],
        "Bedroom": ["Hall"],
        "Kitchen": [],
    }
    house = make_house(
        hass,
        {
            name: {
                "motion_sensors": [f"binary_sensor.{name.lower()}"],
                "adjacent_areas": adjacent,
            }
            for name, adjacent in neighbours.items()
        },
    )
    start = NOW.replace(hour=9, minute=0)

    def visit(first: float, last: float) -> States_:
        return [
            (start - timedelta(hours=1), "off"),
            (start + timedelta(minutes=first), "on"),
            (start + timedelta(minutes=last), "off"),
        ]

    await record(
        hass,
        {
            "binary_sensor.lounge": visit(0, 20),
            "binary_sensor.hall": visit(20.5, 23),
            "binary_sensor.bedroom": visit(23.5, 50),
            "binary_sensor.kitchen": visit(50.5, 59),
        },
    )
    with patch.object(
        house.ground_truth,
        "sensor_kind",
        return_value=(KIND_PRESENCE, "test"),
    ):
        counts: Counts | None = await RecorderSeed(house).async_transitions()

    local = to_local(start)
    hour = local.weekday() * 24 + local.hour
    assert counts == {
        "Lounge|": {hour: {"Hall": 1.0}},
        "Hall|": {hour: {"Bedroom": 1.0}},
        "Lounge|Hall": {hour: {"Bedroom": 1.0}},
    }


# --- Rows and samples ---


def test_rows_leave_out_blinks_outages_and_the_tail_of_a_long_stretch() -> None:
    rows = state_rows(
        [
            (ago(hours=40), "off"),
            (ago(hours=39), "on"),  # 14 h: capped at 13
            (ago(hours=25), "off"),
            (ago(hours=24), "on"),  # 2 s active still counts
            (ago(hours=24) + timedelta(seconds=2), "off"),  # 3 s inactive doesn't
            (ago(hours=24) + timedelta(seconds=5), "on"),
            (ago(hours=23), "unavailable"),
            (ago(hours=1), "off"),
        ],
        NOW,
        {"on"},
        13 * 3600,
    )
    assert rows == [
        ("off", ago(hours=40), ago(hours=39)),
        ("on", ago(hours=39), ago(hours=26)),
        ("off", ago(hours=25), ago(hours=24)),
        ("on", ago(hours=24), ago(hours=24) + timedelta(seconds=2)),
        ("on", ago(hours=24) + timedelta(seconds=5), ago(hours=23)),
        ("off", ago(hours=1), NOW),
    ]


def test_a_state_recorded_again_continues_its_row() -> None:
    """A restart records the state it finds; it is one stretch."""
    rows = state_rows([(ago(hours=3), "on"), (ago(hours=2), "on")], NOW, {"on"})
    assert rows == [("on", ago(hours=3), NOW)]


def test_a_state_recorded_again_after_the_cap_is_a_fresh_stretch() -> None:
    """On for 13 of its first 20 hours; the state seen again counts anew."""
    states: States_ = [(ago(hours=25), "on"), (ago(hours=5), "on")]
    assert state_rows(states, NOW, {"on"}, 13 * 3600) == [
        ("on", ago(hours=25), ago(hours=12)),
        ("on", ago(hours=5), NOW),
    ]
    # What a sensor is learned from has no limit.
    assert state_rows(states, NOW, {"on"}) == [("on", ago(hours=25), NOW)]


def test_a_seed_leaves_out_what_is_not_a_number() -> None:
    """Added up, it would spoil its hour, and the seed never be seen written."""
    at = utc(2026, 11, 2)
    samples = [
        (at + timedelta(minutes=minute), value)
        for minute, value in enumerate((20.0, float("nan"), float("inf")))
    ]
    hours, _ = sensor_hours([], [], [(CO2, samples)], at + timedelta(hours=2))
    assert hours[at].numeric[CO2] == (0, 0, 0, 1, 20, 400)


def test_samples_are_finite_and_one_per_instant() -> None:
    states: States_ = [
        (ago(hours=3), "1"),
        (ago(hours=2), "2"),
        (ago(hours=2), "3"),
        (ago(hours=1), "inf"),
        (ago(minutes=5), "unknown"),
        (ago(minutes=1), "4.5"),
    ]
    assert list(numeric_samples(states, ago(hours=2.5))) == [
        (ago(hours=2), 2.0),
        (ago(minutes=1), 4.5),
    ]


# --- How it reads ---


async def test_only_what_a_seed_needs_is_read_once_and_off_the_event_loop(
    hass: HomeAssistant,
) -> None:
    house = make_house(
        hass,
        {
            "Lounge": {
                "motion_sensors": [MOTION],
                "media_devices": [TV],
                "door_sensors": [DOOR],
                "co2_sensors": [CO2],
            },
            "Hall": {"motion_sensors": ["binary_sensor.hall"]},
        },
    )
    await record(hass, {MOTION: [(ago(hours=6), "off")]})
    read: list[str] = []
    loop_thread = threading.get_ident()

    def spy(*args: Any, **kwargs: Any) -> Any:
        assert threading.get_ident() != loop_thread
        read.extend(args[3])
        return get_significant_states(*args, **kwargs)

    with patch("homeassistant.components.recorder.history.get_significant_states", spy):
        source = RecorderSeed(house)
        await source.async_prior("Lounge", NOW)
        assert sorted(read) == [MOTION, TV]
        read.clear()
        # A door added later: the CO2 sensor and the other room stay unread.
        await source.async_sensors("Lounge", {DOOR: ["on"], TV: ["playing"]}, [], NOW)
        assert read == [DOOR]
        read.clear()
        await source.async_zone(["Lounge", "Hall"], NOW)
        assert read == ["binary_sensor.hall"]
        read.clear()
        # The next analysis reads afresh.
        source = RecorderSeed(house)
        await source.async_prior("Lounge", NOW)
        assert sorted(read) == [MOTION, TV]


async def test_a_failed_read_is_logged_and_tried_again(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """Nothing is marked seeded, and the next analysis starts over."""
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [(ago(hours=6), "on")]})

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise OperationalError("select", {}, Exception("locked"))

    with patch(
        "homeassistant.components.recorder.history.get_significant_states", fail
    ):
        await async_prepare_prior_statistics(house)
        await async_apply_sensor_statistics(house)
    assert "Could not prepare the prior statistics for area Lounge" in caplog.text
    assert not statistics_seeded(house)
    await house.async_close_seed_source()

    await async_prepare_prior_statistics(house)
    await async_apply_sensor_statistics(house)
    await house.transitions.async_seed()
    assert statistics_seeded(house)
    series = house.prior_statistics.series("Lounge")
    assert series is not None
    assert series.seeded


async def test_clear_times_are_read_from_the_recorded_runs(
    hass: HomeAssistant,
) -> None:
    """20 runs of 10 s, then one cut off by ``unavailable``: 10 s (#868)."""
    states = [(ago(hours=2), "off")]
    for index in range(20):
        on = ago(hours=1) + timedelta(minutes=index)
        states += [(on, "on"), (on + timedelta(seconds=10), "off")]
    states += [(ago(minutes=5), "on"), (ago(minutes=4), "unavailable")]
    await record(hass, {MOTION: states})
    found = await async_clear_times(
        hass, {MOTION: ["on"], "binary_sensor.never_recorded": ["on"]}, NOW
    )
    assert found == {MOTION: 10.0}


async def test_the_live_entities_are_read_on_the_event_loop(
    hass: HomeAssistant,
) -> None:
    """The executor mustn't iterate dicts that change under it (#1208)."""
    house = make_house(hass, {"Lounge": {"motion_sensors": [MOTION]}})
    await record(hass, {MOTION: [(ago(hours=1), "on")]})
    threads: list[int] = []

    def reading(*args: Any) -> dict[str, set[str]]:
        threads.append(threading.get_ident())
        return entity_active_states(*args)

    with patch.object(recorder_seed, "entity_active_states", reading):
        await RecorderSeed(house).async_prior("Lounge", NOW)

    assert threads == [threading.get_ident()]
