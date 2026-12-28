"""A real setup: nothing learned is lost by a reload or restart, and AOD listens."""

from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.binary_sensor import SleepPresenceSensor
from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_CLOSED_DOOR_HOLD,
    CONF_DOOR_SENSORS,
    CONF_MOTION_SENSORS,
    CONF_PEOPLE,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSORS,
    CONF_VERSION,
    DOMAIN,
    SENSOR_HEALTH_IGNORE_STORE_KEY,
    SLEEP_PRESENCE_HALF_LIFE,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.analysis_schedule import AnalysisSchedule
from custom_components.area_occupancy.learning.away import AwayPrior, AwayPriorState
from custom_components.area_occupancy.learning.fusion import FusionLearner, FusionState
from custom_components.area_occupancy.learning.ground_truth import (
    LabelerState,
    LiveLabeler,
)
from custom_components.area_occupancy.learning.house_context import (
    ContextCounts,
    cell_key,
)
from custom_components.area_occupancy.learning.metrics import AccuracyTally
from custom_components.area_occupancy.learning.prior_statistics import AreaSeries
from custom_components.area_occupancy.learning.sensor_statistics import AreaSensors
from custom_components.area_occupancy.tracker.door_hold import DoorHold, DoorHoldState
from homeassistant.components.recorder import Recorder
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar, entity_registry as er
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

# ruff: noqa: SLF001

# The recorder must be set up before ``hass``; these conftest fixtures are
# autouse and request ``hass`` first, so they're replaced here.


@pytest.fixture
def coordinator() -> None:
    """The integration builds it."""


@pytest.fixture
def mock_realistic_config_entry() -> None:
    """Each test builds its own entry."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Real entries only."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Real ``hass`` sets it up."""


@pytest.fixture
def mock_track_point_in_time_globally() -> None:
    """Real timers: Home Assistant stops and reloads here."""


@pytest.fixture
def mock_data_update_coordinator_debouncer() -> None:
    """The real debouncer."""


#: Stores keyed by area id, so their files must never name an area.
ID_KEYED = (
    "accuracy",
    "learned_fusion",
    "away_shadow",
    "ground_truth",
    "door_hold",
    "room_tracker",
)
CELL = cell_key("home", 0, 0)


@pytest.fixture
def no_analysis() -> Any:
    """The first analysis would relearn over the planted values."""
    with patch.object(AnalysisSchedule, "run", new=AsyncMock()):
        yield


def _house(hass: HomeAssistant, *names: str) -> tuple[list[str], MockConfigEntry]:
    registry = ar.async_get(hass)
    ids = [registry.async_create(name).id for name in names]
    for area_id in ids:
        hass.states.async_set(f"binary_sensor.{area_id}_motion", "off")
        hass.states.async_set(f"binary_sensor.{area_id}_door", "off")
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONF_VERSION,
        data={},
        subentries_data=[
            {
                "data": {
                    CONF_AREA_ID: area_id,
                    CONF_MOTION_SENSORS: [f"binary_sensor.{area_id}_motion"],
                    CONF_DOOR_SENSORS: [f"binary_sensor.{area_id}_door"],
                    CONF_CLOSED_DOOR_HOLD: True,
                },
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": area_id,
                "unique_id": area_id,
            }
            for area_id in ids
        ],
    )
    entry.add_to_hass(hass)
    return ids, entry


def _by_id(entry: MockConfigEntry) -> dict[str, str]:
    return {a.config.area_id: n for n, a in entry.runtime_data.areas.items()}


async def _learn(entry: MockConfigEntry, ids: list[str]) -> None:
    """Give every learner of every area a value of its own, and save."""
    c = entry.runtime_data
    names = _by_id(entry)
    held = dt_util.utcnow() - timedelta(minutes=1)
    for marker, area_id in enumerate(ids, 1):
        name = names[area_id]
        c.areas[name].prior.set_global_prior(marker / 10)
        c.accuracy._days[name] = {"2026-12-01": AccuracyTally(samples=marker)}
        c.fusion._learners[name] = FusionLearner(FusionState(samples=marker))
        c.household._away_priors[name] = AwayPrior(
            AwayPriorState(away_seconds=float(marker))
        )
        c.ground_truth.labelers[name] = LiveLabeler(
            LabelerState(durations={"binary_sensor.a": [float(marker)]})
        )
        c.door_holds.holds[name] = DoorHold(
            DoorHoldState(held_from=held, held_since=held, doors_open=False)
        )
        c.room_trackers.trackers[name].state.stuck_days = marker
        c.household.context._counts[name] = ContextCounts(
            cells={CELL: [1000.0 * marker, 5000.0 * marker]}
        )
        c.prior_statistics._series[name] = AreaSeries(seeded=True)
        c.sensor_statistics._areas[name] = AreaSensors(seeded=True)
    c.zone_statistics._series["all_areas"] = AreaSeries(seeded=True)
    first, second = (names[i] for i in ids)
    c.transitions.shadow.state.counts = {f"{first}|": {5: {second: 3.0}}}
    c.transitions.shadow.state.seeded = True
    c.sensor_health_repairs._ignored_issue_ids = {"kept"}
    c.sensor_health_repairs._save_ignores()
    c.room_trackers.saved_at = None
    await c.async_save_stores()


def _check(
    entry: MockConfigEntry, hass_storage: dict[str, Any], ids: list[str]
) -> None:
    c = entry.runtime_data
    names = _by_id(entry)
    for marker, area_id in enumerate(ids, 1):
        name = names[area_id]
        assert c.areas[name].prior.global_prior == pytest.approx(marker / 10)
        assert c.accuracy.days_for(name)["2026-12-01"].samples == marker
        assert c.fusion.learner_for(name).state.samples == marker
        assert c.household.away_prior_for(name).state.away_seconds == marker
        assert c.ground_truth.labelers[name].state.durations["binary_sensor.a"] == [
            marker
        ]
        assert c.door_holds.hold_for(name).state.held_since is not None
        assert c.room_trackers.tracker_for(name).state.stuck_days == marker
        assert c.household.context._counts[name].cells[CELL] == pytest.approx(
            [1000.0 * marker, 5000.0 * marker], abs=60
        )
        assert c.prior_statistics.series(name).seeded
        assert c.sensor_statistics.area(name).seeded
    assert c.zone_statistics.series("all_areas").seeded
    first, second = (names[i] for i in ids)
    assert c.transitions.shadow.state.counts[f"{first}|"][5][second] == pytest.approx(
        3.0, abs=0.01
    )
    assert c.sensor_health_repairs.is_ignored("kept")
    for kind in ID_KEYED:
        data = hass_storage[f"{DOMAIN}.{kind}.{entry.entry_id}"]["data"]
        assert set(data) == {*ids, "_keyed_by"}, kind


@pytest.mark.parametrize(
    "change",
    ["reload", "restart", "live rename", "live swap"],
)
async def test_everything_learned_survives(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    enable_custom_integrations: None,
    hass_storage: dict[str, Any],
    no_analysis: None,
    change: str,
) -> None:
    ids, entry = _house(hass, "Office", "Den")
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    await _learn(entry, ids)
    registry = ar.async_get(hass)

    if change == "restart":
        hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
        await hass.async_block_till_done()
        on_disk = {k: v for k, v in hass_storage.items() if k.startswith(DOMAIN)}
        assert await hass.config_entries.async_unload(entry.entry_id)
        hass_storage.update(on_disk)
        assert await hass.config_entries.async_setup(entry.entry_id)
    else:
        if change == "live rename":
            registry.async_update(ids[0], name="Library")
        elif change == "live swap":
            registry.async_update(ids[0], name="Temporary")
            registry.async_update(ids[1], name="Office")
            registry.async_update(ids[0], name="Den")
        assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    _check(entry, hass_storage, ids)
    # And once more, from what that start saved.
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    _check(entry, hass_storage, ids)
    assert await hass.config_entries.async_unload(entry.entry_id)


def _files(hass_storage: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v["data"]
        for k, v in hass_storage.items()
        if k.startswith(f"{DOMAIN}.") or k == SENSOR_HEALTH_IGNORE_STORE_KEY
    }


@pytest.mark.parametrize(
    "fails_at",
    [
        "async_validate_areas",
        "house_context",
        "_async_restore_learned_state",
        "zone_statistics",
    ],
)
async def test_a_setup_that_fails_part_way_writes_no_store(
    hass: HomeAssistant, hass_storage: dict[str, Any], fails_at: str
) -> None:
    _, entry = _house(hass, "Office", "Den")
    for kind in (*ID_KEYED, "learned_state", "house_context", "zone_statistics"):
        key = f"{DOMAIN}.{kind}.{entry.entry_id}"
        hass_storage[key] = {"version": 1, "key": key, "data": {"keep": {}}}
    hass_storage[SENSOR_HEALTH_IGNORE_STORE_KEY] = {
        "version": 1,
        "key": SENSOR_HEALTH_IGNORE_STORE_KEY,
        "data": ["kept"],
    }
    hass_storage[f"{DOMAIN}.accuracy.{entry.entry_id}"]["version"] = 2
    before = _files(hass_storage)
    coordinator = AreaOccupancyCoordinator(hass, entry)
    target, attribute = {
        "async_validate_areas": (coordinator, "_validate_areas_configured"),
        "house_context": (coordinator.household.context, "async_load"),
        "_async_restore_learned_state": (coordinator, fails_at),
        "zone_statistics": (coordinator.zone_statistics, "async_load"),
    }[fails_at]

    with (
        patch.object(target, attribute, side_effect=RuntimeError("broken")),
        pytest.raises(Exception, match="broken"),
    ):
        await coordinator.setup()
    # What Home Assistant then does with it.
    await coordinator.async_shutdown()

    assert _files(hass_storage) == before


@pytest.mark.parametrize("saves", range(1, 8))
async def test_a_crash_while_carrying_over_loses_nothing(
    hass: HomeAssistant, hass_storage: dict[str, Any], saves: int
) -> None:
    """The learned state, which holds the old names, is saved last."""
    ids, entry = _house(hass, "Office", "Den")
    registry = ar.async_get(hass)
    for area_id, name in zip(ids, ("Temporary", "Other"), strict=True):
        registry.async_update(area_id, name=name)

    def put(kind: str, data: dict[str, Any], version: int = 1) -> None:
        key = f"{DOMAIN}.{kind}.{entry.entry_id}"
        hass_storage[key] = {"version": version, "key": key, "data": data}

    put(
        "learned_state",
        {
            "migrated": True,
            "areas": {ids[0]: {"name": "Office"}, ids[1]: {"name": "Den"}},
        },
    )
    put(
        "accuracy",
        {
            name: {"days": {"2026-12-01": AccuracyTally(samples=m).to_dict()}}
            for m, name in enumerate(("Office", "Den"), 1)
        },
        2,
    )
    put(
        "learned_fusion",
        {
            name: FusionState(samples=m).to_dict()
            for m, name in enumerate(("Office", "Den"), 1)
        },
    )
    written: list[str] = []
    real = Store.async_save

    async def crashing(store: Store[Any], data: Any) -> None:
        if store.key.startswith(f"{DOMAIN}."):
            if len(written) >= saves:
                return
            written.append(store.key)
        await real(store, data)

    async def start() -> AreaOccupancyCoordinator:
        coordinator = AreaOccupancyCoordinator(hass, entry)
        with (
            patch.object(coordinator.source_entities, "async_track", new=AsyncMock()),
            patch.object(coordinator, "_start_decay_timer"),
            patch.object(coordinator, "_start_save_timer"),
            patch.object(coordinator.analysis, "async_start", new=AsyncMock()),
        ):
            await coordinator.setup()
        return coordinator

    with patch.object(Store, "async_save", crashing):
        dead = await start()
    dead._cancel_timers_and_listeners()
    coordinator = await start()

    for marker, name in enumerate(("Temporary", "Other"), 1):
        assert coordinator.accuracy.days_for(name)["2026-12-01"].samples == marker
        assert coordinator.fusion.learner_for(name).state.samples == marker
    coordinator._cancel_timers_and_listeners()


async def test_a_room_reacts_as_soon_as_its_sleeping_sensor_changes(
    recorder_mock: Recorder,
    enable_custom_integrations: None,
    hass: HomeAssistant,
    no_analysis: None,
) -> None:
    """The sensor registers after AOD first lists what it listens to (#1081)."""
    (bedroom,), entry = _house(hass, "Bedroom")
    hass.config_entries.async_update_entry(
        entry,
        options={
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.sam",
                    CONF_PERSON_SLEEP_AREA: bedroom,
                    CONF_PERSON_SLEEP_SENSORS: ["binary_sensor.in_bed"],
                }
            ]
        },
    )
    hass.states.async_set("person.sam", "home")
    hass.states.async_set("binary_sensor.in_bed", "off")
    with patch.object(SleepPresenceSensor, "_in_sleep_window", return_value=True):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        coordinator = entry.runtime_data
        (name,) = coordinator.areas
        awake = coordinator.data[name]["probability"]

        hass.states.async_set("binary_sensor.in_bed", "on")
        await hass.async_block_till_done()

        assert hass.states.get(coordinator.areas[name].sleep_entity_id).state == "on"
        assert coordinator.data[name]["probability"] > awake
        assert await hass.config_entries.async_unload(entry.entry_id)
        await hass.async_block_till_done()


@pytest.mark.parametrize("change", ["reload", "restart", "live rename"])
async def test_a_sleeping_sensors_fading_evidence_survives(
    recorder_mock: Recorder,
    enable_custom_integrations: None,
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    no_analysis: None,
    change: str,
) -> None:
    """It is an input made by AOD's own sensor, added after the restore (#1208)."""
    (bedroom,), entry = _house(hass, "Bedroom")
    hass.config_entries.async_update_entry(
        entry,
        options={
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.sam",
                    CONF_PERSON_SLEEP_AREA: bedroom,
                    CONF_PERSON_SLEEP_SENSORS: ["binary_sensor.in_bed"],
                }
            ]
        },
    )
    hass.states.async_set("person.sam", "home")
    hass.states.async_set("binary_sensor.in_bed", "on")

    def sleeping() -> Any:
        (area,) = entry.runtime_data.areas.values()
        return area.entities.get_entity(area.sleep_entity_id)

    with patch.object(SleepPresenceSensor, "_in_sleep_window", return_value=True):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        hass.states.async_set("binary_sensor.in_bed", "off")
        await hass.async_block_till_done()
        faded_from = sleeping().decay.decay_start
        assert sleeping().decay.is_decaying

        if change == "restart":
            hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
            await hass.async_block_till_done()
            on_disk = {k: v for k, v in hass_storage.items() if k.startswith(DOMAIN)}
            assert await hass.config_entries.async_unload(entry.entry_id)
            hass_storage.update(on_disk)
            assert await hass.config_entries.async_setup(entry.entry_id)
        elif change == "reload":
            assert await hass.config_entries.async_reload(entry.entry_id)
        else:
            er.async_get(hass).async_update_entity(
                sleeping().entity_id, new_entity_id="binary_sensor.asleep"
            )
        await hass.async_block_till_done()

        assert sleeping().decay.is_decaying
        assert sleeping().decay.decay_start == faded_from
        assert sleeping().decay.half_life == SLEEP_PRESENCE_HALF_LIFE
        assert await hass.config_entries.async_unload(entry.entry_id)
        await hass.async_block_till_done()
