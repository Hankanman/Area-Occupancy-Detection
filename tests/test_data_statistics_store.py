"""Tests for reading and writing the hourly statistics in the recorder (#500)."""

from datetime import timedelta

import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.learning.occupancy_statistics import (
    HourlyTotals,
    HourTotals,
)
from custom_components.area_occupancy.learning.statistics_store import (
    FIRST_OBSERVED,
    FIRST_OCCUPIED,
    OBSERVED,
    OCCUPIED,
    async_read_hours,
    clear_series,
    object_id,
    prior_series,
    prior_statistic_ids,
    prior_values,
    write_series,
)
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant

from .statistics_rows import async_last_series
from .times import utc


def write_hours(
    hass: HomeAssistant,
    area_id: str,
    area_name: str,
    hours: HourlyTotals,
    last_sums: dict[str, float],
) -> dict[str, float]:
    """Queue an area's prior hours."""
    values = {hour: prior_values(totals) for hour, totals in hours.items()}
    return write_series(hass, prior_series(area_id, area_name), values, last_sums)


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
    assert object_id(area_id, OCCUPIED) == expected


async def test_hours_round_trip_with_running_sums(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    start = utc(2026, 11, 1, 10)
    first = {
        start: HourTotals(900.0, 3600.0, 900.0, 1800.0),
        start + timedelta(hours=1): HourTotals(0.0, 1800.0, 0.0, 0.0),
    }
    sums = write_hours(hass, "lounge", "Lounge", first, {})
    assert sums == {
        OCCUPIED: 900.0,
        OBSERVED: 5400.0,
        FIRST_OCCUPIED: 900.0,
        FIRST_OBSERVED: 1800.0,
    }
    second = {start + timedelta(hours=2): HourTotals(3600.0, 3600.0, 1800.0, 1800.0)}
    sums = write_hours(hass, "lounge", "Lounge", second, sums)
    await async_wait_recording_done(hass)

    hours = await async_read_hours(hass, "lounge", start)
    assert hours == {**first, **second}
    last_hour, last_sums = await async_last_series(
        hass, prior_series("lounge", "Lounge")
    )
    assert last_hour == start + timedelta(hours=2)
    assert last_sums == {
        OCCUPIED: 4500.0,
        OBSERVED: 9000.0,
        FIRST_OCCUPIED: 2700.0,
        FIRST_OBSERVED: 3600.0,
    }

    # A window starting later still gives each hour its own value.
    later = await async_read_hours(hass, "lounge", start + timedelta(hours=2))
    assert later == second


async def test_clear_removes_an_areas_statistics(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    start = utc(2026, 11, 1, 10)
    lounge = {start: HourTotals(900.0, 3600.0, 0.0, 1800.0)}
    hall = {start: HourTotals(60.0, 3600.0, 60.0, 1800.0)}
    write_hours(hass, "lounge", "Lounge", lounge, {})
    write_hours(hass, "hall", "Hall", hall, {})
    await async_wait_recording_done(hass)

    clear_series(hass, prior_statistic_ids("lounge"))
    await async_wait_recording_done(hass)

    assert await async_read_hours(hass, "lounge", start) == {}
    assert await async_read_hours(hass, "hall", start) == hall
