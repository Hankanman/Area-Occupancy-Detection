"""Unloading, reloading and a failed setup keep every Store (#1051)."""

from datetime import timedelta
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import CONF_VERSION, DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.house_context import HouseContext
from custom_components.area_occupancy.data.occupancy_statistics import utc
from homeassistant.components.recorder import Recorder
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.setup import async_setup_component

from .conftest import make_area_subentries


@pytest.fixture
def coordinator() -> None:
    """Not needed: Home Assistant makes the coordinator here."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests use a real config entry."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: nothing here is mocked."""


@pytest.fixture
def mock_data_update_coordinator_debouncer() -> None:
    """Not needed: nothing here is mocked."""


@pytest.fixture
def mock_track_point_in_time_globally() -> None:
    """Not needed: unloading cancels the timers."""


@pytest.fixture
def auto_cancel_timers() -> None:
    """Not needed: unloading cancels the timers."""


@pytest.fixture(autouse=True)
def _own_config_dir(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    tmp_path: Path,
    enable_custom_integrations: None,
) -> None:
    (tmp_path / ".storage").mkdir()
    (tmp_path / "custom_components").symlink_to(
        Path(__file__).parents[1] / "custom_components"
    )
    object.__setattr__(hass.config, "config_dir", str(tmp_path))


NOW = utc(2026, 11, 29, 10, 0)
MOTION = "binary_sensor.{}_motion"
DOOR = "binary_sensor.{}_door"
ROOMS = ("lounge", "hall")


async def _set_up(hass: HomeAssistant) -> MockConfigEntry:
    ids = {r: ar.async_get(hass).async_get_or_create(r).id for r in ROOMS}
    rows = [
        {
            "area_id": ids[room],
            "purpose": "social",
            "threshold": 50.0,
            "motion_timeout": 60,
            "closed_door_hold": True,
            "motion_sensors": [MOTION.format(room)],
            "door_sensors": [DOOR.format(room)],
            "adjacent_areas": [ids[r] for r in ROOMS if r != room],
        }
        for room in ROOMS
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
    for room in ROOMS:
        hass.states.async_set(MOTION.format(room), "off")
        hass.states.async_set(DOOR.format(room), "off")
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    return entry


async def _live(hass: HomeAssistant, freezer: FrozenDateTimeFactory) -> None:
    """Three hours of someone walking between two rooms, and an analysis."""
    house: AreaOccupancyCoordinator = hass.data[DOMAIN]
    for minute in range(180):
        room = ROOMS[minute // 10 % 2]
        for name in ROOMS:
            here = name == room
            hass.states.async_set(MOTION.format(name), "on" if here else "off")
            hass.states.async_set(
                DOOR.format(name), "on" if here and minute % 10 < 2 else "off"
            )
        freezer.tick(timedelta(minutes=1))
        await house.async_refresh()
    await house.run_analysis()
    await hass.async_block_till_done()


def _stores(storage: dict[str, Any], entry: MockConfigEntry) -> dict[str, Any]:
    return {
        key: json.loads(json.dumps(value["data"]))
        for key, value in storage.items()
        if key.startswith(DOMAIN) and entry.entry_id in key
    }


def _keys(data: dict[str, Any]) -> set[str]:
    """What a Store has entries for, one level into its areas too."""
    nested = data.get("areas")
    return {*data, *(nested if isinstance(nested, dict) else ())}


# The analysis run by hand leaves its first timer behind.
@pytest.mark.parametrize("expected_lingering_timers", [True])
async def test_a_reload_keeps_every_store(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """Home Assistant shuts an unloaded coordinator down a second time."""
    freezer.move_to(NOW)
    entry = await _set_up(hass)
    await _live(hass, freezer)
    house: AreaOccupancyCoordinator = hass.data[DOMAIN]
    house._room_tracker_saved = None  # saved at most hourly  # noqa: SLF001
    await house.async_save_stores()
    before = _stores(hass_storage, entry)
    assert len(before) == 12
    assert all(before.values())

    counted = {
        room: counts.totals()
        for room in ROOMS
        if (counts := house.house_context.counts_for(room)) is not None
    }
    assert all(seconds > 3600 for seconds, _ in counted.values())

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert _stores(hass_storage, entry) == before

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    again: AreaOccupancyCoordinator = hass.data[DOMAIN]
    assert again is not house
    for room in ROOMS:
        counts = again.house_context.counts_for(room)
        assert counts is not None
        assert counts.totals() == counted[room]
    again._room_tracker_saved = None  # noqa: SLF001
    await again.async_save_stores()
    after = _stores(hass_storage, entry)
    assert {k: _keys(v) for k, v in after.items()} == {
        k: _keys(v) for k, v in before.items()
    }


@pytest.mark.parametrize("expected_lingering_timers", [True])
async def test_a_failed_setup_leaves_every_store_alone(
    hass: HomeAssistant, hass_storage: dict[str, Any], freezer: FrozenDateTimeFactory
) -> None:
    """It fails with some Stores read and others not."""
    freezer.move_to(NOW)
    entry = await _set_up(hass)
    await _live(hass, freezer)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    before = _stores(hass_storage, entry)

    with patch.object(
        HouseContext, "async_load", AsyncMock(side_effect=HomeAssistantError("disk"))
    ):
        assert not await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert _stores(hass_storage, entry) == before
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_an_entry_without_areas_saves_nothing(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    entry = MockConfigEntry(domain=DOMAIN, version=CONF_VERSION, data={}, options={})
    entry.add_to_hass(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert _stores(hass_storage, entry) == {}
    assert await hass.config_entries.async_unload(entry.entry_id)
