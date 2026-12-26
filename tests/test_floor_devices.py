"""A device for each floor, that follows Home Assistant's floors (#1177)."""

from collections.abc import Iterator
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed

from custom_components.area_occupancy import async_remove_config_entry_device
from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_VERSION,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from homeassistant.components.recorder import Recorder
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
    floor_registry as fr,
)
from homeassistant.util import dt as dt_util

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
def quiet(recorder_mock: Recorder, enable_custom_integrations: None) -> Iterator[None]:
    """The first analysis runs only when a test asks for it."""
    with patch.object(AreaOccupancyCoordinator, "run_analysis", new=AsyncMock()):
        yield


@pytest.fixture
async def entry(hass: HomeAssistant, quiet: None) -> MockConfigEntry:
    """An office on the ground floor and a den on the first, set up.

    The den's area is called "floor_den": like a floor's device, but it isn't.
    """
    floors, areas = fr.async_get(hass), ar.async_get(hass)
    ids = []
    for floor, area in (("Ground", "Office"), ("First", "Floor Den")):
        made = areas.async_create(area, floor_id=floors.async_create(floor).floor_id)
        hass.states.async_set(f"binary_sensor.{made.id}_motion", "off")
        ids.append(made.id)
    assert ids == ["office", "floor_den"]
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONF_VERSION,
        subentries_data=[
            {
                "data": {
                    CONF_AREA_ID: area_id,
                    CONF_MOTION_SENSORS: [f"binary_sensor.{area_id}_motion"],
                },
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": area_id,
                "unique_id": area_id,
            }
            for area_id in ids
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


def _devices(hass: HomeAssistant, entry: MockConfigEntry) -> dict[str, str | None]:
    """Each of the entry's devices: its key to its name."""
    found = dr.async_entries_for_config_entry(dr.async_get(hass), entry.entry_id)
    return {next(iter(d.identifiers))[1]: d.name for d in found}


async def _settle(hass: HomeAssistant, seconds: int = 6) -> None:
    await hass.async_block_till_done()
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=seconds))
    await hass.async_block_till_done()


def _floor_entities(hass: HomeAssistant, entry: MockConfigEntry, key: str) -> set[str]:
    """The entity ids of one floor."""
    registry = er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
    return {e.entity_id for e in registry if key in e.unique_id}


async def test_each_floor_has_a_device(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    assert _devices(hass, entry) == {
        "office": "Office",
        "floor_den": "Floor Den",
        "all_areas": "All Areas",
        "floor_ground": "Ground",
        "floor_first": "First",
    }


async def test_a_deleted_floor_takes_its_device_and_can_come_back(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    before = _floor_entities(hass, entry, "floor_first")
    assert before
    first = entry.runtime_data

    fr.async_get(hass).async_delete("first")
    await _settle(hass)

    assert entry.runtime_data is not first
    assert set(_devices(hass, entry)) == {
        "office",
        "floor_den",
        "all_areas",
        "floor_ground",
    }
    assert not _floor_entities(hass, entry, "floor_first")

    # Drawn again: a new device, and the entities are the ones they were.
    floor = fr.async_get(hass).async_create("First")
    ar.async_get(hass).async_update("floor_den", floor_id=floor.floor_id)
    await _settle(hass)
    assert "floor_first" in _devices(hass, entry)
    assert _floor_entities(hass, entry, "floor_first") == before


async def test_a_new_or_renamed_floor_shows_without_a_restart(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    floor = fr.async_get(hass).async_create("Loft")
    ar.async_get(hass).async_update("floor_den", floor_id=floor.floor_id)
    fr.async_get(hass).async_update("ground", name="Downstairs")
    await _settle(hass)
    devices = _devices(hass, entry)
    assert devices["floor_loft"] == "Loft"
    assert devices["floor_ground"] == "Downstairs"
    assert "floor_first" not in devices


async def test_it_reloads_once_and_only_for_its_own_floors(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    floors, areas = fr.async_get(hass), ar.async_get(hass)
    with patch.object(hass.config_entries, "async_schedule_reload") as reload:
        # Not a floor of any configured area, and a change that was undone.
        areas.async_create("Attic", floor_id=floors.async_create("Loft").floor_id)
        areas.async_update("office", name="Study")
        areas.async_update("floor_den", floor_id="ground")
        await hass.async_block_till_done()
        areas.async_update("floor_den", floor_id="first")
        await _settle(hass)
        reload.assert_not_called()

        areas.async_update("floor_den", floor_id="ground")
        floors.async_update("ground", name="Downstairs")
        await _settle(hass)
        reload.assert_called_once_with(entry.entry_id)


async def test_a_floor_changed_during_set_up_is_seen(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    """The coordinator reads the floors well before the watch starts."""
    assert await hass.config_entries.async_unload(entry.entry_id)
    forward = hass.config_entries.async_forward_entry_setups

    async def rename_meanwhile(*args: Any) -> None:
        await forward(*args)
        fr.async_get(hass).async_update("ground", name="Downstairs")

    with patch.object(
        hass.config_entries, "async_forward_entry_setups", rename_meanwhile
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    assert _devices(hass, entry)["floor_ground"] == "Ground"
    await _settle(hass)
    assert _devices(hass, entry)["floor_ground"] == "Downstairs"


async def test_a_deleted_area_keeps_what_it_learned_until_a_restart(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    """Its floor is gone from the list too, but a reload would forget it."""
    with patch.object(hass.config_entries, "async_schedule_reload") as reload:
        ar.async_get(hass).async_delete("floor_den")
        await _settle(hass)
    reload.assert_not_called()
    assert "floor_den" in _devices(hass, entry)


@pytest.mark.parametrize("how", ["unload", "stop"])
async def test_nothing_reloads_after_the_end(
    hass: HomeAssistant, entry: MockConfigEntry, how: str
) -> None:
    ar.async_get(hass).async_update("floor_den", floor_id="ground")
    await hass.async_block_till_done()
    if how == "unload":
        assert await hass.config_entries.async_unload(entry.entry_id)
    else:
        hass.bus.async_fire(EVENT_HOMEASSISTANT_STOP)
    with patch.object(hass.config_entries, "async_schedule_reload") as reload:
        await _settle(hass)
    reload.assert_not_called()


async def test_only_a_device_nothing_needs_can_be_deleted(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    """An area deleted in Home Assistant leaves its device until a restart."""
    devices = dr.async_get(hass)
    old = devices.async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={(DOMAIN, "attic")}
    )

    async def deletable() -> set[str]:
        return {
            next(iter(device.identifiers))[1]
            for device in dr.async_entries_for_config_entry(devices, entry.entry_id)
            if await async_remove_config_entry_device(hass, entry, device)
        }

    assert await deletable() == {"attic"}
    with patch.object(hass.config_entries, "async_schedule_reload"):
        ar.async_get(hass).async_delete("floor_den")
        await _settle(hass)
        # Its floor has no area left either.
        assert {"attic", "floor_den"} <= await deletable()
    assert not {"office", "all_areas", "floor_ground"} & await deletable()

    assert await hass.config_entries.async_unload(entry.entry_id)
    assert not await async_remove_config_entry_device(hass, entry, old)


async def test_its_devices_are_services(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    devices = dr.async_entries_for_config_entry(dr.async_get(hass), entry.entry_id)
    assert {device.entry_type for device in devices} == {dr.DeviceEntryType.SERVICE}
