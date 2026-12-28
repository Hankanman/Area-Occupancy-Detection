"""Removing and renaming areas and sensors, and what was learned (#1052)."""

from datetime import timedelta
from types import MappingProxyType
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy import async_remove_entry
from custom_components.area_occupancy.const import (
    CONF_AIR_QUALITY_SENSORS,
    CONF_APPLIANCES,
    CONF_AREA_ID,
    CONF_AWAY_MODE_ENTITY,
    CONF_BUTTON_SENSORS,
    CONF_CLOSED_DOOR_HOLD,
    CONF_CO2_SENSORS,
    CONF_CO_SENSORS,
    CONF_COVER_SENSORS,
    CONF_CUSTOM_BINARY_SENSORS,
    CONF_CUSTOM_NUMERIC_SENSORS,
    CONF_DOOR_SENSORS,
    CONF_HUMIDITY_SENSORS,
    CONF_ILLUMINANCE_SENSORS,
    CONF_LOCK_SENSORS,
    CONF_MEDIA_DEVICES,
    CONF_MOTION_SENSORS,
    CONF_PARTIAL_COVERAGE_SENSORS,
    CONF_PEOPLE,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PM10_SENSORS,
    CONF_PM25_SENSORS,
    CONF_POWER_SENSORS,
    CONF_PRESSURE_SENSORS,
    CONF_SOUND_PRESSURE_SENSORS,
    CONF_TEMPERATURE_SENSORS,
    CONF_VERSION,
    CONF_VOC_SENSORS,
    CONF_WIFI_CLIENTS_SENSORS,
    CONF_WINDOW_SENSORS,
    DOMAIN,
    FLOOR_PLAN_STORE_KEY,
    SUBENTRY_TYPE_AREA,
    TAGS_STORE_KEY,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning import removal
from custom_components.area_occupancy.learning.area_statistics import statistics_seeded
from custom_components.area_occupancy.learning.away import AwayPriorState
from custom_components.area_occupancy.learning.fusion import FusionState
from custom_components.area_occupancy.learning.ground_truth import LabelerState
from custom_components.area_occupancy.learning.metrics import AccuracyTally
from custom_components.area_occupancy.learning.sensor_statistics import series_for
from custom_components.area_occupancy.learning.statistics_store import (
    KINDS,
    Series,
    object_id,
    write_series,
)
from custom_components.area_occupancy.learning.transitions import TransitionShadowState
from custom_components.area_occupancy.tracker.door_hold import DoorHoldState
from custom_components.area_occupancy.tracker.state import TrackerState
from homeassistant.components.recorder import Recorder, get_instance
from homeassistant.components.recorder.statistics import (
    async_add_external_statistics,
    get_metadata,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar, floor_registry as fr
from homeassistant.helpers.storage import Store

from .times import utc

# ruff: noqa: SLF001

SENSOR_LISTS = (
    CONF_AIR_QUALITY_SENSORS,
    CONF_APPLIANCES,
    CONF_BUTTON_SENSORS,
    CONF_CO2_SENSORS,
    CONF_CO_SENSORS,
    CONF_COVER_SENSORS,
    CONF_CUSTOM_BINARY_SENSORS,
    CONF_CUSTOM_NUMERIC_SENSORS,
    CONF_DOOR_SENSORS,
    CONF_HUMIDITY_SENSORS,
    CONF_ILLUMINANCE_SENSORS,
    CONF_LOCK_SENSORS,
    CONF_MEDIA_DEVICES,
    CONF_PM10_SENSORS,
    CONF_PM25_SENSORS,
    CONF_POWER_SENSORS,
    CONF_PRESSURE_SENSORS,
    CONF_SOUND_PRESSURE_SENSORS,
    CONF_TEMPERATURE_SENSORS,
    CONF_VOC_SENSORS,
    CONF_WIFI_CLIENTS_SENSORS,
    CONF_WINDOW_SENSORS,
)

# The recorder must be set up before ``hass``; these conftest fixtures are
# autouse and request ``hass`` first, so they're replaced here.


@pytest.fixture
def coordinator() -> None:
    """Each test builds its own."""


@pytest.fixture
def mock_realistic_config_entry() -> None:
    """Each test builds its own entry."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Real entries only."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Real ``hass`` sets it up; this one would ask for it too early."""


def _entry(hass: HomeAssistant, areas: list[dict[str, Any]]) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONF_VERSION,
        data={},
        subentries_data=[
            {
                "data": data,
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": data[CONF_AREA_ID],
                "unique_id": data[CONF_AREA_ID],
            }
            for data in areas
        ],
    )
    entry.add_to_hass(hass)
    return entry


def _running(hass: HomeAssistant, entry: MockConfigEntry) -> AreaOccupancyCoordinator:
    """A coordinator with its areas loaded: without any, nothing is swept."""
    coordinator = AreaOccupancyCoordinator(hass, entry)
    coordinator._load_areas_from_config()
    assert coordinator.areas
    return coordinator


def _marks(
    hass_storage: dict[str, Any], entry: MockConfigEntry
) -> dict[str, list[str]]:
    """What the sweep has seen unused, and on which days."""
    return hass_storage.get(f"{DOMAIN}.removed.{entry.entry_id}", {}).get("data", {})


# --- Removing ---


def _write(hass: HomeAssistant, *ids: str) -> None:
    write_series(
        hass,
        {i: Series(i, i) for i in ids},
        {utc(2026, 11, 1, 10): dict.fromkeys(ids, 60.0)},
        {},
    )


async def _ids(hass: HomeAssistant) -> set[str]:
    await async_wait_recording_done(hass)
    found = await get_instance(hass).async_add_executor_job(get_metadata, hass)
    return set(found)


def _sensor(area: str, entity: str) -> str:
    return object_id(area, entity, "active_occupied")


@pytest.fixture
def house(hass: HomeAssistant) -> dict[str, str]:
    """Two areas and two floors; only the hall's floor has a configured area."""
    areas = ar.async_get(hass)
    floors = fr.async_get(hass)
    up = floors.async_create("Up").floor_id
    attic = floors.async_create("Attic").floor_id
    hall = areas.async_create("Hall", floor_id=up).id
    loft = areas.async_create("Loft", floor_id=attic).id
    return {"hall": hall, "loft": loft, "up": up, "attic": attic}


def _series_ids(house: dict[str, str]) -> tuple[set[str], set[str]]:
    """(still wanted, left behind) when only the hall and its door remain."""
    hall, loft = house["hall"], house["loft"]
    wanted = {
        object_id(hall, "occupied_time"),
        object_id(hall, "occupied_time_with_away"),
        _sensor(hall, "binary_sensor.door"),
        object_id("zone_all_areas", "observed_time"),
        object_id(f"zone_floor_{house['up']}", "observed_time"),
        "area_occupancy:zone_house_rooms_occupied_time",
    }
    orphans = {
        object_id(loft, "occupied_time"),
        _sensor(loft, "binary_sensor.hatch"),
        _sensor(hall, "binary_sensor.gone"),
        object_id(f"zone_floor_{house['attic']}", "observed_time"),
    }
    return wanted, orphans


def _hall_config(house: dict[str, str], *doors: str) -> dict[str, Any]:
    return {CONF_AREA_ID: house["hall"], "door_sensors": list(doors)}


async def _analyse(coordinator: AreaOccupancyCoordinator) -> None:
    """Run an analysis as far as the sweep that follows it."""
    with patch(
        "custom_components.area_occupancy.learning.analysis_schedule.run_full_analysis",
        new=AsyncMock(),
    ):
        await coordinator.analysis.run()
    coordinator._cancel_timers_and_listeners()
    coordinator._stop_requested = False


async def _days(
    coordinator: AreaOccupancyCoordinator,
    freezer: FrozenDateTimeFactory,
    count: int,
) -> None:
    """One analysis on each of the next ``count`` days."""
    for _ in range(count):
        await _analyse(coordinator)
        freezer.tick(timedelta(days=1))


async def test_removed_things_are_deleted_after_a_week(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house, "binary_sensor.door")])
    coordinator = _running(hass, entry)
    wanted, orphans = _series_ids(house)
    _write(hass, *wanted, *orphans)
    # Someone else's, with a look-alike id.
    async_add_external_statistics(
        hass,
        {**Series("area_occupancy_x:a", "x").metadata, "source": "area_occupancy_x"},
        [{"start": utc(2026, 11, 1, 10), "state": 1.0, "sum": 1.0}],
    )
    coordinator.transitions.shadow.state.counts = {
        "Hall|": {1: {f"\0{house['loft']}": 2.0, "Hall": 1.0}},
        f"\0{house['loft']}|": {1: {"Hall": 2.0}},
    }
    hass_storage[TAGS_STORE_KEY] = {
        "version": 1,
        "key": TAGS_STORE_KEY,
        "data": {
            "areas": {
                area: [
                    {
                        "id": area,
                        "start": "2026-11-01T10:00:00+00:00",
                        "end": "2026-11-01T11:00:00+00:00",
                        "occupied": True,
                        "created": "2026-11-01T11:00:00+00:00",
                    }
                ]
                for area in (house["hall"], house["loft"])
            }
        },
    }
    everything = wanted | orphans | {"area_occupancy_x:a"}

    await _days(coordinator, freezer, 7)
    assert await _ids(hass) == everything

    await _analyse(coordinator)
    assert await _ids(hass) == everything - orphans
    assert coordinator.transitions.shadow.state.counts == {"Hall|": {1: {"Hall": 1.0}}}
    # Tags are the user's own: kept, removed area or not.
    assert len(hass_storage[TAGS_STORE_KEY]["data"]["areas"]) == 2


@pytest.mark.parametrize(
    "jump",
    [
        pytest.param(timedelta(days=400), id="forwards"),
        pytest.param(timedelta(days=-400), id="backwards"),
    ],
)
async def test_a_wrong_clock_does_not_use_up_the_wait(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
    jump: timedelta,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    door = _sensor(house["hall"], "binary_sensor.door")
    _write(hass, door)

    await _analyse(coordinator)
    assert _marks(hass_storage, entry) == {door: ["2026-12-01"]}
    freezer.tick(jump)
    for _ in range(10):
        await _analyse(coordinator)
    # However often it ran, that was one day.
    assert len(_marks(hass_storage, entry)[door]) == 1
    freezer.tick(-jump)
    await _analyse(coordinator)

    assert door in await _ids(hass)


async def test_a_sensor_added_back_in_time_keeps_its_history(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    door = _sensor(house["hall"], "binary_sensor.door")
    _write(hass, door)

    def configure(*doors: str) -> None:
        subentry = next(iter(entry.subentries.values()))
        hass.config_entries.async_update_subentry(
            entry, subentry, data=_hall_config(house, *doors)
        )

    await _days(coordinator, freezer, 5)
    assert len(_marks(hass_storage, entry)[door]) == 5
    configure("binary_sensor.door")
    await _days(coordinator, freezer, 1)
    assert door not in _marks(hass_storage, entry)
    # Removed again much later: its count starts over.
    configure()
    await _days(coordinator, freezer, 7)

    assert len(_marks(hass_storage, entry)[door]) == 7
    assert door in await _ids(hass)


async def test_nothing_is_deleted_while_an_area_is_missing_from_the_registry(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    gone = _sensor(house["hall"], "binary_sensor.gone")
    _write(hass, gone)
    await _analyse(coordinator)
    marked = _marks(hass_storage, entry)
    assert list(marked) == [gone]

    # A second configured area the registry doesn't have, beside a running one.
    hass.config_entries.async_add_subentry(
        entry,
        ConfigSubentry(
            data=MappingProxyType({CONF_AREA_ID: "not_loaded_yet"}),
            subentry_type=SUBENTRY_TYPE_AREA,
            title="Not loaded yet",
            unique_id="not_loaded_yet",
        ),
    )
    freezer.tick(timedelta(days=1))
    await _days(coordinator, freezer, 10)

    assert _marks(hass_storage, entry) == marked
    assert gone in await _ids(hass)


async def test_removing_aod_deletes_its_statistics_and_keeps_hand_made_things(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
) -> None:
    entry = _entry(hass, [_hall_config(house, "binary_sensor.door")])
    wanted, orphans = _series_ids(house)
    _write(hass, *wanted, *orphans)
    async_add_external_statistics(
        hass,
        {**Series("other:a", "x").metadata, "source": "other"},
        [{"start": utc(2026, 11, 1, 10), "state": 1.0, "sum": 1.0}],
    )
    await async_wait_recording_done(hass)
    for key in (TAGS_STORE_KEY, FLOOR_PLAN_STORE_KEY):
        hass_storage[key] = {"version": 1, "key": key, "data": {}}

    await hass.config_entries.async_remove(entry.entry_id)
    await async_remove_entry(hass, entry)

    assert await _ids(hass) == {"other:a"}
    assert TAGS_STORE_KEY in hass_storage
    assert FLOOR_PLAN_STORE_KEY in hass_storage


async def test_nothing_a_fully_set_up_area_tracks_is_ever_marked(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    # Every sensor list, the hold (once Wasp in Box) and partial coverage.
    data: dict[str, Any] = {
        CONF_AREA_ID: house["hall"],
        CONF_CLOSED_DOOR_HOLD: True,
        CONF_PARTIAL_COVERAGE_SENSORS: ["binary_sensor.motion"],
        **{key: [f"binary_sensor.{key}"] for key in SENSOR_LISTS},
        CONF_MOTION_SENSORS: ["binary_sensor.motion"],
    }
    entry = _entry(hass, [data])
    # People and the away entity are integration-level settings.
    hass.config_entries.async_update_entry(
        entry,
        options={
            CONF_AWAY_MODE_ENTITY: "input_boolean.away",
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.someone",
                    CONF_PERSON_SLEEP_SENSOR: "sensor.phone_sleep",
                    CONF_PERSON_SLEEP_AREA: house["hall"],
                }
            ],
        },
    )
    coordinator = AreaOccupancyCoordinator(hass, entry)
    coordinator._load_areas_from_config()
    coordinator.zones.build_floors()
    area = coordinator.areas["Hall"]
    # What AOD's own sleep presence sensor adds when it's created.
    area.sleep_entity_id = "binary_sensor.hall_sleeping"
    area.entities.refresh_from_config()
    # And anything tracked that no config names at all.
    area.entities.entities["binary_sensor.derived"] = area.entities.entities[
        "binary_sensor.motion"
    ]
    tracked = list(area.entities.entities)
    assert len(tracked) > len(SENSOR_LISTS)
    written = {
        spec.statistic_id
        for spec in series_for(area.statistics_key, "Hall", tracked, tracked).values()
    }
    written |= {
        object_id(key, kind)
        for kind in KINDS
        for key in (
            area.statistics_key,
            coordinator.zones.statistics_key("all_areas"),
            coordinator.zones.statistics_key(f"floor_{house['up']}"),
        )
    }
    _write(hass, *written)

    await _days(coordinator, freezer, 10)

    assert await _ids(hass) == written
    assert not hass_storage.get(f"{DOMAIN}.removed.{entry.entry_id}")


async def test_removing_one_entry_keeps_what_the_others_use(
    recorder_mock: Recorder, hass: HomeAssistant, house: dict[str, str]
) -> None:
    """Two entries name the hall: each one's sensors are still in use."""
    first = _entry(hass, [_hall_config(house, "binary_sensor.door")])
    second = _entry(hass, [_hall_config(house, "binary_sensor.other")])
    leaving = _entry(hass, [{CONF_AREA_ID: house["loft"]}])
    kept = {
        _sensor(house["hall"], "binary_sensor.door"),
        _sensor(house["hall"], "binary_sensor.other"),
    }
    _write(hass, *kept, object_id(house["loft"], "occupied_time"))
    await async_wait_recording_done(hass)

    await hass.config_entries.async_remove(leaving.entry_id)
    await async_remove_entry(hass, leaving)

    assert await _ids(hass) == kept
    assert first.entry_id != second.entry_id


async def test_nothing_is_deleted_with_no_area_configured(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    door = _sensor(house["hall"], "binary_sensor.door")
    _write(hass, door)
    hass.config_entries.async_remove_subentry(entry, next(iter(entry.subentries)))

    await _days(coordinator, freezer, 10)

    assert door in await _ids(hass)


async def test_no_sweep_after_an_analysis_stopped_by_shutdown(
    hass: HomeAssistant, house: dict[str, str]
) -> None:
    entry = _entry(hass, [_hall_config(house)])
    coordinator = AreaOccupancyCoordinator(hass, entry)

    async def stopped(*_: object) -> None:
        coordinator._stop_requested = True

    with (
        patch(
            "custom_components.area_occupancy.learning.analysis_schedule.run_full_analysis",
            new=stopped,
        ),
        patch(
            "custom_components.area_occupancy.learning.analysis_schedule.async_sweep_removed"
        ) as sweep,
    ):
        await coordinator.analysis.run()

    sweep.assert_not_called()


async def test_a_sensor_added_back_while_the_sweep_waits_is_kept(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    door = _sensor(house["hall"], "binary_sensor.door")
    _write(hass, door)
    await _days(coordinator, freezer, 7)
    real = removal.async_statistic_ids

    async def added_back(hass: HomeAssistant) -> set[str]:
        found = await real(hass)
        hass.config_entries.async_update_subentry(
            entry,
            next(iter(entry.subentries.values())),
            data=_hall_config(house, "binary_sensor.door"),
        )
        return found

    with patch.object(removal, "async_statistic_ids", added_back):
        await _analyse(coordinator)

    assert door in await _ids(hass)


@pytest.mark.parametrize(
    "stored",
    [[1, 2], "nonsense", {"a": "b", "c": [1, None, "not a date"]}],
)
async def test_a_marks_file_of_the_wrong_shape_is_ignored(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
    stored: Any,
) -> None:
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    door = _sensor(house["hall"], "binary_sensor.door")
    _write(hass, door)
    key = f"{DOMAIN}.removed.{entry.entry_id}"
    hass_storage[key] = {"version": 1, "key": key, "data": stored}

    await removal.async_sweep_removed(coordinator)

    assert list(hass_storage[key]["data"]) == [door]


@pytest.mark.parametrize(("off_for", "deleted"), [(3, True), (4, False)])
async def test_a_weekend_off_does_not_restart_the_count(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
    off_for: int,
    deleted: bool,
) -> None:
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    door = _sensor(house["hall"], "binary_sensor.door")
    _write(hass, door)
    await _days(coordinator, freezer, 7)
    freezer.tick(timedelta(days=off_for - 1))

    await _analyse(coordinator)

    assert (door not in await _ids(hass)) is deleted


@pytest.mark.parametrize("why", ["stopping", "unloaded"])
async def test_a_sweep_overtaken_by_an_unload_does_nothing(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    house: dict[str, str],
    why: str,
) -> None:
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    _write(hass, _sensor(house["hall"], "binary_sensor.door"))
    if why == "stopping":
        coordinator._stop_requested = True
    else:
        coordinator.areas.clear()

    await removal.async_sweep_removed(coordinator)

    assert not _marks(hass_storage, entry)


def test_nothing_is_seeded_without_areas(hass: HomeAssistant) -> None:
    coordinator = AreaOccupancyCoordinator(hass, _entry(hass, []))
    coordinator.transitions.shadow.state.seeded = True

    assert not statistics_seeded(coordinator)


async def test_old_sightings_do_not_count(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    house: dict[str, str],
    freezer: FrozenDateTimeFactory,
) -> None:
    """Analyses failing for weeks: it may have come and gone meanwhile."""
    freezer.move_to("2026-12-01 12:00:00+00:00")
    entry = _entry(hass, [_hall_config(house)])
    coordinator = _running(hass, entry)
    door = _sensor(house["hall"], "binary_sensor.door")
    _write(hass, door)
    await _days(coordinator, freezer, 7)
    freezer.tick(timedelta(days=20))

    await _analyse(coordinator)

    assert door in await _ids(hass)


# --- Renaming ---


def _learned(marker: float) -> dict[str, Any]:
    """One area's entry in each per-area Store, recognisable by ``marker``."""
    return {
        "accuracy": {
            "scored_until": None,
            "days": {"2026-12-01": AccuracyTally(samples=int(marker)).to_dict()},
        },
        "learned_fusion": FusionState(samples=int(marker)).to_dict(),
        "away_shadow": AwayPriorState(away_seconds=marker).to_dict(),
        "ground_truth": LabelerState(durations={"binary_sensor.a": [marker]}).to_dict(),
        "door_hold": DoorHoldState(doors_open=marker > 1).to_dict(),
        "room_tracker": TrackerState(reason=f"area {marker}").to_dict(),
    }


def _read(coordinator: AreaOccupancyCoordinator, name: str) -> tuple[Any, ...]:
    return (
        coordinator.accuracy.days_for(name)["2026-12-01"].samples,
        coordinator.fusion.learner_for(name).state.samples,
        coordinator.household.away_prior_for(name).state.away_seconds,
        coordinator.ground_truth.labelers[name].state.durations["binary_sensor.a"][0],
        coordinator.door_holds.hold_for(name).state.doors_open,
        coordinator.room_trackers.tracker_for(name).state.reason,
    )


def _expected(marker: float) -> tuple[Any, ...]:
    return (marker, marker, marker, marker, marker > 1, f"area {marker}")


async def test_a_reused_name_does_not_take_the_old_areas_learning(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """A second area, never saved, now has the name the first one had."""
    registry = ar.async_get(hass)
    first, second = (registry.async_create(n).id for n in ("Office", "Den"))
    entry = _entry(hass, [{CONF_AREA_ID: first}, {CONF_AREA_ID: second}])
    registry.async_update(first, name="Study")
    registry.async_update(second, name="Office")
    for kind, data in (
        ("learned_state", {"migrated": True, "areas": {first: {"name": "Office"}}}),
        ("learned_fusion", {"Office": FusionState(samples=5).to_dict()}),
    ):
        key = f"{DOMAIN}.{kind}.{entry.entry_id}"
        hass_storage[key] = {"version": 1, "key": key, "data": data}

    coordinator = await _start(hass, entry)

    assert coordinator.fusion.learner_for("Study").state.samples == 5
    assert coordinator.fusion.learner_for("Office") is None
    await coordinator.async_shutdown()


async def _start(
    hass: HomeAssistant, entry: MockConfigEntry
) -> AreaOccupancyCoordinator:
    coordinator = AreaOccupancyCoordinator(hass, entry)
    with (
        patch.object(coordinator.source_entities, "async_track", new=AsyncMock()),
        patch.object(coordinator, "_start_decay_timer"),
        patch.object(coordinator, "_start_save_timer"),
        patch.object(coordinator.analysis, "async_start", new=AsyncMock()),
        patch.object(coordinator, "async_refresh", new=AsyncMock()),
    ):
        await coordinator.setup()
    coordinator._stop_listener_remove = coordinator._stop_listener_remove or Mock()
    return coordinator


@pytest.mark.parametrize(
    "now_called",
    [
        pytest.param(("Study", "Office"), id="old name reused"),
        pytest.param(("Den", "Office"), id="swapped"),
    ],
)
async def test_learning_follows_renames_from_name_keyed_files(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    now_called: tuple[str, str],
) -> None:
    """2026.12.x files, and both areas renamed while Home Assistant was off."""
    registry = ar.async_get(hass)
    first, second = (registry.async_create(n).id for n in ("Office", "Den"))
    entry = _entry(hass, [{CONF_AREA_ID: first}, {CONF_AREA_ID: second}])
    registry.async_update(first, name="Temporary")
    registry.async_update(second, name=now_called[1])
    registry.async_update(first, name=now_called[0])

    def put(key: str, data: dict[str, Any], version: int = 1) -> None:
        hass_storage[key] = {"version": version, "key": key, "data": data}

    old = {"Office": _learned(1), "Den": _learned(2)}
    for kind in old["Office"]:
        put(
            f"{DOMAIN}.{kind}.{entry.entry_id}",
            {name: learned[kind] for name, learned in old.items()},
            2 if kind == "accuracy" else 1,
        )
    put(
        f"{DOMAIN}.learned_state.{entry.entry_id}",
        {
            "migrated": True,
            "areas": {first: {"name": "Office"}, second: {"name": "Den"}},
        },
    )
    put(
        f"{DOMAIN}.transition_shadow.{entry.entry_id}",
        TransitionShadowState(
            counts={"Office|": {5: {"Den": 3.0}}, "Den|Office": {5: {"Den": 1.0}}},
            seeded=True,
        ).to_dict(),
    )

    coordinator = await _start(hass, entry)
    a, b = now_called
    assert _read(coordinator, a) == _expected(1)
    assert _read(coordinator, b) == _expected(2)
    assert coordinator.transitions.shadow.state.counts == {
        f"{a}|": {5: {b: 3.0}},
        f"{b}|{a}": {5: {b: 1.0}},
    }
    saved = hass_storage[f"{DOMAIN}.transition_shadow.{entry.entry_id}"]["data"]
    assert saved["counts"][f"{first}|"] == {"5": {second: 3.0}}

    # Renamed again, now that the files are keyed by id.
    await coordinator.async_shutdown()
    registry.async_update(first, name="Library")
    coordinator = await _start(hass, entry)
    assert _read(coordinator, "Library") == _expected(1)
    assert _read(coordinator, b) == _expected(2)
    assert coordinator.transitions.shadow.state.counts["Library|"] == {5: {b: 3.0}}
    await coordinator.async_shutdown()


def _put(
    hass_storage: dict[str, Any],
    entry: MockConfigEntry,
    kind: str,
    data: dict[str, Any],
    version: int = 1,
) -> None:
    key = f"{DOMAIN}.{kind}.{entry.entry_id}"
    hass_storage[key] = {"version": version, "key": key, "data": data}


async def test_a_removed_areas_id_and_an_areas_name_stay_apart(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """A removed area's id is "office", which another area is now called."""
    registry = ar.async_get(hass)
    den = registry.async_create("Den").id
    registry.async_update(den, name="office")
    entry = _entry(hass, [{CONF_AREA_ID: den}])
    counts = {f"{den}|": {"5": {"office": 3.0, den: 1.0}}, "office|": {"5": {den: 2.0}}}
    _put(
        hass_storage,
        entry,
        "transition_shadow",
        {
            **TransitionShadowState(seeded=True).to_dict(),
            "counts": counts,
            "_keyed_by": "statistics_key",
        },
    )

    coordinator = await _start(hass, entry)
    expected = {
        "office|": {5: {"\0office": 3.0, "office": 1.0}},
        "\0office|": {5: {"office": 2.0}},
    }
    assert coordinator.transitions.shadow.state.counts == expected
    await coordinator.async_shutdown()
    coordinator = await _start(hass, entry)
    assert coordinator.transitions.shadow.state.counts == expected
    coordinator.transitions.shadow.forget_area("\0office")
    assert coordinator.transitions.shadow.state.counts == {
        "office|": {5: {"office": 1.0}}
    }
    await coordinator.async_shutdown()


async def test_transitions_survive_going_back_to_2026_12(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """2026.12.x keeps the ids as if they were names, and adds its own (#1065)."""
    registry = ar.async_get(hass)
    den, hall = (registry.async_create(n).id for n in ("Den", "Hall"))
    entry = _entry(hass, [{CONF_AREA_ID: den}, {CONF_AREA_ID: hall}])
    _put(
        hass_storage,
        entry,
        "learned_state",
        {"migrated": True, "areas": {den: {"name": "Den"}, hall: {"name": "Hall"}}},
    )
    _put(
        hass_storage,
        entry,
        "transition_shadow",
        TransitionShadowState(
            counts={
                f"{den}|": {5: {hall: 3.0, "\0cellar": 1.0}},
                f"{hall}|{den}": {6: {hall: 2.0}},
                "Den|": {5: {"Hall": 0.5}},
            },
            seeded=True,
        ).to_dict(),
    )
    expected = {
        "Den|": {5: {"Hall": 3.5, "\0cellar": 1.0}},
        "Hall|Den": {6: {"Hall": 2.0}},
    }

    for _ in range(2):
        coordinator = await _start(hass, entry)
        assert coordinator.transitions.shadow.state.counts == expected
        await coordinator.async_shutdown()


async def test_a_transition_name_no_area_has_waits_for_the_sweep(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    den = ar.async_get(hass).async_create("Den").id
    entry = _entry(hass, [{CONF_AREA_ID: den}])
    _put(
        hass_storage,
        entry,
        "transition_shadow",
        TransitionShadowState(counts={"Den|": {5: {"Cellar": 3.0}}}).to_dict(),
    )

    coordinator = await _start(hass, entry)
    await coordinator.async_shutdown()
    coordinator = await _start(hass, entry)

    assert coordinator.transitions.shadow.state.counts == {
        "Den|": {5: {"\0?Cellar": 3.0}}
    }
    saved = hass_storage[f"{DOMAIN}.transition_shadow.{entry.entry_id}"]["data"]
    assert saved["counts"][f"{den}|"] == {"5": {"\0?Cellar": 3.0}}
    # A name that was never marked is not written under the keyed-by-id marker.
    coordinator.transitions.shadow.state.counts["Den|"][5]["Stray"] = 1.0
    await coordinator.transitions.async_save()
    saved = hass_storage[f"{DOMAIN}.transition_shadow.{entry.entry_id}"]["data"]
    assert saved["counts"][f"{den}|"] == {"5": {"\0?Cellar": 3.0}}
    await coordinator.async_shutdown()


@pytest.mark.parametrize("failure", ["raises", "silent"])
async def test_a_store_that_cannot_be_rewritten_keeps_its_old_names(
    hass: HomeAssistant, hass_storage: dict[str, Any], failure: str
) -> None:
    """Renamed before upgrading; Home Assistant may only log a failed write."""
    registry = ar.async_get(hass)
    office = registry.async_create("Office").id
    registry.async_update(office, name="Study")
    entry = _entry(hass, [{CONF_AREA_ID: office}])
    _put(
        hass_storage,
        entry,
        "learned_state",
        {"migrated": True, "areas": {office: {"name": "Office"}}},
    )
    for kind, data in _learned(1).items():
        _put(
            hass_storage,
            entry,
            kind,
            {"Office": data},
            2 if kind == "accuracy" else 1,
        )
    real = Store.async_save

    async def unwritable(store: Store[Any], data: Any) -> None:
        if store.key != f"{DOMAIN}.learned_fusion.{entry.entry_id}":
            await real(store, data)
        elif failure == "raises":
            raise OSError("read only")

    with patch.object(Store, "async_save", unwritable):
        coordinator = await _start(hass, entry)
        await coordinator.async_save_stores()
        await coordinator.async_shutdown()
    stored = hass_storage[f"{DOMAIN}.learned_fusion.{entry.entry_id}"]["data"]
    assert list(stored) == ["Office"]

    coordinator = await _start(hass, entry)

    assert _read(coordinator, "Study") == _expected(1)
    await coordinator.async_shutdown()
