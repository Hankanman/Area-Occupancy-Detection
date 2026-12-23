"""The "Carried devices" sensor, through the real integration (#1075)."""

from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_CARRIED_DEVICES,
    CONF_CUSTOM_BINARY_SENSORS,
    CONF_MOTION_SENSORS,
    CONF_VERSION,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import (
    _STANDING_STATE_INPUT_TYPES,
    AreaOccupancyCoordinator,
    _ground_truth_present,
)
from custom_components.area_occupancy.data.door_hold import DOOR_HOLD_CONFIRMING_TYPES
from custom_components.area_occupancy.data.entity import entity_signature
from custom_components.area_occupancy.data.entity_type import (
    DEFAULT_TYPES,
    GROUND_TRUTH_INPUT_TYPES,
    InputType,
)
from custom_components.area_occupancy.data.fusion import FusionLearner, FusionState
from homeassistant.components.recorder import Recorder
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import area_registry as ar, entity_registry as er

from .test_data_bermuda import add_device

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
    """Real timers."""


@pytest.fixture
def mock_data_update_coordinator_debouncer() -> None:
    """The real debouncer."""


@pytest.fixture(autouse=True)
def no_analysis() -> Any:
    with patch.object(AreaOccupancyCoordinator, "run_analysis", new=AsyncMock()):
        yield


@pytest.fixture(autouse=True)
def home(
    recorder_mock: Recorder, enable_custom_integrations: None, hass: HomeAssistant
) -> None:
    """Two rooms, each with a motion sensor that reads off."""
    registry = ar.async_get(hass)
    for name in ("Office", "Den"):
        area = registry.async_create(name)
        hass.states.async_set(f"binary_sensor.{area.id}_motion", "off")


def make_entry(
    hass: HomeAssistant, ticked: list[str], office: dict[str, Any] | None = None
) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id="carried_entry",
        version=CONF_VERSION,
        data={},
        options={CONF_CARRIED_DEVICES: ticked} if ticked else {},
        subentries_data=[
            {
                "data": {
                    CONF_AREA_ID: area_id,
                    CONF_MOTION_SENSORS: [f"binary_sensor.{area_id}_motion"],
                    **((office or {}) if area_id == "office" else {}),
                },
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": area_id,
                "unique_id": area_id,
            }
            for area_id in ("office", "den")
        ],
    )
    entry.add_to_hass(hass)
    return entry


async def setup(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


async def unload(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def wait(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory, seconds: float
) -> None:
    freezer.tick(timedelta(seconds=seconds))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()


async def move(hass: HomeAssistant, sensor: str, area: str | None) -> None:
    hass.states.async_set(
        sensor, area.title() if area else "unknown", {"area_id": area}
    )
    await hass.async_block_till_done()


def carried(hass: HomeAssistant, area: str) -> str:
    """The entity id of an area's Carried devices sensor."""
    entity_id = er.async_get(hass).async_get_entity_id(
        "binary_sensor", DOMAIN, f"carried_entry_{area}_carried_devices"
    )
    assert entity_id
    return entity_id


def read(hass: HomeAssistant, area: str) -> tuple[str, int | None]:
    state = hass.states.get(carried(hass, area))
    assert state is not None
    return state.state, state.attributes.get("devices_here")


def area_of(entry: MockConfigEntry, area_id: str) -> Any:
    return next(
        a for a in entry.runtime_data.areas.values() if a.config.area_id == area_id
    )


def unique_ids(hass: HomeAssistant) -> set[str]:
    return {
        e.unique_id
        for e in er.async_get(hass).entities.values()
        if e.platform == DOMAIN
    }


async def test_nothing_ticked_changes_nothing(hass: HomeAssistant) -> None:
    def snapshot(entry: MockConfigEntry) -> Any:
        return unique_ids(hass), {
            a.config.area_id: (
                sorted(a.entities.entity_ids),
                a.probability(),
                a.presence_probability(),
                a.environmental_confidence(),
            )
            for a in entry.runtime_data.areas.values()
        }

    entry = make_entry(hass, [])
    await setup(hass, entry)
    before = snapshot(entry)

    add_device(hass, "aa", "Phone", area="office")
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    assert snapshot(entry) == before
    assert not any(u.endswith("_carried_devices") for u in before[0])
    assert before[1]["office"][0] == ["binary_sensor.office_motion"]
    await unload(hass, entry)


async def test_follows_a_device_between_rooms(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, sensor, _ = add_device(hass, "aa", "Phone", area=None)
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    assert read(hass, "office") == ("off", 0)
    office = area_of(entry, "office")
    empty = office.probability()

    await move(hass, sensor, "office")
    await wait(hass, freezer, 9)
    assert read(hass, "office") == ("off", 0)
    await wait(hass, freezer, 2)
    assert read(hass, "office") == ("on", 1)
    assert read(hass, "den") == ("off", 0)
    assert office.probability() > empty

    # Evidence, but never ground truth.
    entity = office.entities.get_entity(carried(hass, "office"))
    assert entity.type.input_type is InputType.CARRIED_DEVICES
    assert entity.evidence is True
    assert not _ground_truth_present(office)

    # Leaving is at once, and the evidence only fades to nothing.
    await move(hass, sensor, "den")
    assert read(hass, "office") == ("off", 0)
    assert entity.decay.is_decaying
    await wait(hass, freezer, 11)
    assert read(hass, "den") == ("on", 1)
    await wait(hass, freezer, 6 * 3600)
    assert office.probability() == pytest.approx(empty)
    await unload(hass, entry)


async def test_flipping_faster_than_ten_seconds_counts_nowhere(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, sensor, _ = add_device(hass, "aa", "Phone", area=None)
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)

    for area in ("office", "den") * 4:
        await move(hass, sensor, area)
        await wait(hass, freezer, 6)
        assert read(hass, "office") == ("off", 0)
        assert read(hass, "den") == ("off", 0)

    # A break in the same room starts the ten seconds again.
    await move(hass, sensor, "office")
    await wait(hass, freezer, 6)
    hass.states.async_set(sensor, "unavailable")
    await hass.async_block_till_done()
    assert read(hass, "office")[0] == "unavailable"
    await move(hass, sensor, "office")
    await wait(hass, freezer, 6)
    assert read(hass, "office") == ("unknown", 0)
    # Other attributes changing don't.
    hass.states.async_set(sensor, "Office", {"area_id": "office", "distance": 2})
    await wait(hass, freezer, 5)
    assert read(hass, "office") == ("on", 1)
    await unload(hass, entry)


async def test_two_devices_are_one_sensor(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, sensor, _ = add_device(hass, "aa", "Phone", area=None)
    watch, other, _ = add_device(hass, "bb", "Watch", area=None)
    entry = make_entry(hass, [phone.id, watch.id])
    await setup(hass, entry)
    await move(hass, sensor, "office")
    await move(hass, other, "office")
    await wait(hass, freezer, 11)
    assert read(hass, "office") == ("on", 2)
    await move(hass, sensor, None)
    assert read(hass, "office") == ("on", 1)
    await unload(hass, entry)


async def test_unavailable_and_back(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, sensor, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    await wait(hass, freezer, 11)
    assert read(hass, "office") == ("on", 1)
    office = area_of(entry, "office")
    (bermuda,) = hass.config_entries.async_entries("bermuda")

    bermuda._async_set_state(hass, ConfigEntryState.NOT_LOADED, None)  # noqa: SLF001
    await hass.async_block_till_done()
    assert read(hass, "office")[0] == "unavailable"
    assert read(hass, "den")[0] == "unavailable"
    await wait(hass, freezer, 6 * 3600)
    assert office.entities.get_entity(carried(hass, "office")).evidence is None

    # Bermuda back, the device just placed: neither "on" nor "off" yet.
    await move(hass, sensor, "den")
    await move(hass, sensor, "office")
    bermuda._async_set_state(hass, ConfigEntryState.LOADED, None)  # noqa: SLF001
    await hass.async_block_till_done()
    assert read(hass, "office") == ("unknown", 0)
    assert read(hass, "den") == ("off", 0)
    await wait(hass, freezer, 11)
    assert read(hass, "office") == ("on", 1)

    # Turning the Area sensor off is read from the registry.
    er.async_get(hass).async_update_entity(
        sensor, disabled_by=er.RegistryEntryDisabler.USER
    )
    await hass.async_block_till_done()
    assert read(hass, "office")[0] == "unavailable"
    await unload(hass, entry)


async def test_no_flash_after_a_restart(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    hass.set_state(CoreState.starting)
    await setup(hass, entry)
    assert read(hass, "office")[0] == "unavailable"

    # There since before Home Assistant finished starting: on straight away.
    freezer.tick(timedelta(seconds=30))
    hass.set_state(CoreState.running)
    hass.bus.async_fire("homeassistant_started")
    await hass.async_block_till_done()
    assert read(hass, "office") == ("on", 1)
    await unload(hass, entry)


async def test_a_clock_set_back_does_not_lengthen_the_wait(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    freezer.tick(timedelta(hours=-1))
    await setup(hass, entry)
    await wait(hass, freezer, 11)
    assert read(hass, "office") == ("on", 1)
    await unload(hass, entry)


async def test_left_out_where_a_phone_left_behind_would_mislead(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    office = area_of(entry, "office")
    without = office.presence_probability(without_sleep=True)
    empty = office.presence_probability()
    await wait(hass, freezer, 11)

    # It counts, but not to confirm that its owner is asleep there.
    assert office.presence_probability() > empty
    assert office.presence_probability(without_sleep=True) == without
    # A phone on a desk doesn't explain why the room is still occupied.
    assert InputType.CARRIED_DEVICES in _STANDING_STATE_INPUT_TYPES
    await unload(hass, entry)


async def test_unavailable_for_days_is_not_a_fault_to_repair(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    (bermuda,) = hass.config_entries.async_entries("bermuda")
    bermuda._async_set_state(hass, ConfigEntryState.NOT_LOADED, None)  # noqa: SLF001
    await hass.async_block_till_done()
    entity_id = carried(hass, "office")
    assert read(hass, "office")[0] == "unavailable"
    office = area_of(entry, "office")

    for _ in range(2):
        issues = office.health_monitor.check_health(office.entities.entities)
        assert entity_id not in {issue.entity_id for issue in issues}
        freezer.tick(timedelta(days=30))
    await unload(hass, entry)


async def test_a_sensor_the_user_turned_off_is_not_an_input(
    hass: HomeAssistant,
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    entity_id = carried(hass, "office")
    await unload(hass, entry)
    er.async_get(hass).async_update_entity(
        entity_id, disabled_by=er.RegistryEntryDisabler.USER
    )
    await setup(hass, entry)
    assert entity_id not in area_of(entry, "office").entities.entity_ids
    await unload(hass, entry)


async def test_what_it_learned_survives_a_reload(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    await wait(hass, freezer, 11)
    entity_id = carried(hass, "office")
    office = area_of(entry, "office")
    entity = office.entities.get_entity(entity_id)
    entity.prob_given_true, entity.prob_given_false = 0.71, 0.13
    learner = entry.runtime_data._fusion_learners.setdefault(  # noqa: SLF001
        office.area_name, FusionLearner(FusionState())
    )
    learner.sync_entities({entity_id: entity_signature(entity)})
    learner.state.weights[entity_id] = 0.9

    for _ in range(2):
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()

    again = area_of(entry, "office").entities.get_entity(entity_id)
    assert again is not entity
    assert (again.prob_given_true, again.prob_given_false) == (0.71, 0.13)
    kept = entry.runtime_data._fusion_learners[office.area_name]  # noqa: SLF001
    assert kept.state.weights.get(entity_id) == 0.9
    await unload(hass, entry)


async def test_a_sensor_added_by_hand_is_not_counted_twice(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, sensor, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id], {CONF_CUSTOM_BINARY_SENSORS: [sensor]})
    await setup(hass, entry)
    await wait(hass, freezer, 11)
    assert read(hass, "office") == ("off", 0)
    await move(hass, sensor, "den")
    await wait(hass, freezer, 11)
    assert read(hass, "den") == ("on", 1)

    # Taken out by hand again, without a reload: counted from then on.
    await move(hass, sensor, "office")
    await wait(hass, freezer, 11)
    subentry = next(s for s in entry.subentries.values() if s.title == "office")
    data = {k: v for k, v in subentry.data.items() if k != CONF_CUSTOM_BINARY_SENSORS}
    hass.config_entries.async_update_subentry(entry, subentry, data=data)
    await hass.async_block_till_done()
    await wait(hass, freezer, 11)
    assert read(hass, "office") == ("on", 1)
    await unload(hass, entry)


async def test_unticking_removes_the_sensors(hass: HomeAssistant) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone")
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    office_sensor = carried(hass, "office")

    hass.config_entries.async_update_entry(entry, options={})
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    assert not any(u.endswith("_carried_devices") for u in unique_ids(hass))
    assert hass.states.get(office_sensor) is None
    office = area_of(entry, "office")
    assert office.entities.entity_ids == ["binary_sensor.office_motion"]
    await unload(hass, entry)


async def test_a_renamed_sensor_stays_an_input(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", area="office")
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    office = area_of(entry, "office")
    old = carried(hass, "office")
    learned = office.entities.get_entity(old)
    learned.prob_given_true, learned.prob_given_false = 0.71, 0.13
    er.async_get(hass).async_update_entity(old, new_entity_id="binary_sensor.pockets")
    await hass.async_block_till_done()
    await wait(hass, freezer, 11)

    assert office.carried_entity_id == "binary_sensor.pockets"
    assert old not in office.entities.entity_ids
    entity = office.entities.get_entity("binary_sensor.pockets")
    assert entity.evidence is True
    assert (entity.prob_given_true, entity.prob_given_false) == (0.71, 0.13)
    await unload(hass, entry)


async def test_unloading_cancels_the_waits(
    hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    phone, sensor, _ = add_device(hass, "aa", "Phone", area=None)
    entry = make_entry(hass, [phone.id])
    await setup(hass, entry)
    cancelled: list[bool] = []

    def call_later(*args: Any) -> Any:
        return lambda: cancelled.append(True)

    with patch(
        "custom_components.area_occupancy.carried_sensor.async_call_later", call_later
    ):
        await move(hass, sensor, "office")
    await unload(hass, entry)
    assert cancelled == [True]
    # Nothing left listening.
    await move(hass, sensor, "den")


def test_what_kind_of_input_it_is() -> None:
    ours = DEFAULT_TYPES[InputType.CARRIED_DEVICES]
    assert ours == DEFAULT_TYPES[InputType.CUSTOM_BINARY]
    assert InputType.CARRIED_DEVICES not in GROUND_TRUTH_INPUT_TYPES
    assert InputType.CARRIED_DEVICES not in DOOR_HOLD_CONFIRMING_TYPES
