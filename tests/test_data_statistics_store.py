"""Tests for reading and writing the hourly statistics in the recorder (#500)."""

from datetime import timedelta

import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.data.occupancy_statistics import utc
from custom_components.area_occupancy.data.statistics_store import (
    OBSERVED,
    OCCUPIED,
    async_last_written,
    async_read_hours,
    clear,
    statistic_id,
    write_hours,
)
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant

# The recorder must be set up before ``hass``; these conftest fixtures are
# autouse and request ``hass`` (or a coordinator) first, so they're
# replaced here by fixtures that need nothing.


@pytest.fixture
def coordinator() -> None:
    """Not needed: these tests use the recorder only."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests create no config entries."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: these tests use the recorder only."""


@pytest.mark.parametrize(
    ("area_id", "expected"),
    [
        ("living_room", "area_occupancy:living_room_occupied_time"),
        ("Living Room", "area_occupancy:living_room_occupied_time"),
        ("__odd--id__", "area_occupancy:odd_id_occupied_time"),
    ],
)
def test_statistic_ids_are_valid(area_id: str, expected: str) -> None:
    assert statistic_id(area_id, OCCUPIED) == expected


async def test_hours_round_trip_with_running_sums(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    start = utc(2026, 11, 1, 10)
    first = {start: (900.0, 3600.0), start + timedelta(hours=1): (0.0, 1800.0)}
    sums = write_hours(hass, "lounge", "Lounge", first, {})
    assert sums == {OCCUPIED: 900.0, OBSERVED: 5400.0}
    second = {start + timedelta(hours=2): (3600.0, 3600.0)}
    sums = write_hours(hass, "lounge", "Lounge", second, sums)
    await async_wait_recording_done(hass)

    hours = await async_read_hours(hass, "lounge", start)
    assert hours == {
        start: (900.0, 3600.0),
        start + timedelta(hours=1): (0.0, 1800.0),
        start + timedelta(hours=2): (3600.0, 3600.0),
    }
    last_hour, last_sums = await async_last_written(hass, "lounge")
    assert last_hour == start + timedelta(hours=2)
    assert last_sums == {OCCUPIED: 4500.0, OBSERVED: 9000.0}

    # A window starting later still gives each hour its own value.
    later = await async_read_hours(hass, "lounge", start + timedelta(hours=2))
    assert later == {start + timedelta(hours=2): (3600.0, 3600.0)}


async def test_clear_removes_an_areas_statistics(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    start = utc(2026, 11, 1, 10)
    write_hours(hass, "lounge", "Lounge", {start: (900.0, 3600.0)}, {})
    write_hours(hass, "hall", "Hall", {start: (60.0, 3600.0)}, {})
    await async_wait_recording_done(hass)

    clear(hass, "lounge")
    await async_wait_recording_done(hass)

    assert await async_read_hours(hass, "lounge", start) == {}
    assert await async_read_hours(hass, "hall", start) == {start: (60.0, 3600.0)}
