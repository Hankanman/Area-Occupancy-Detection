"""The house-wide context's hourly series in the recorder (#690)."""

from datetime import timedelta

import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.data.house_context import (
    ANYONE_HOME,
    COUNTED,
    PRESENCE_KNOWN,
    ROOMS_OCCUPIED,
    HouseContext,
    house_series,
)
from custom_components.area_occupancy.data.occupancy_statistics import utc
from custom_components.area_occupancy.data.statistics_store import async_read_series
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant

# The recorder must be set up before ``hass``; see test_data_statistics_store.

KEY = "zone_house"


@pytest.fixture
def coordinator() -> None:
    """Not needed: these tests use the recorder only."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests create no config entries."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: these tests use the recorder only."""


async def test_hours_wait_until_ready_then_flush(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """70 minutes of ticks before the sums are read: held, then written.

    09:30 to 10:40, two of three rooms occupied throughout; someone home
    until 09:45, then unknown. The 09:00 hour holds 30 minutes counted,
    60 room-minutes, and 15 minutes home of 15 known.
    """
    context = HouseContext(hass, "entry")
    start = utc(2026, 12, 1, 9, 30)
    for step in range(70 * 6 + 1):
        context.observe(
            start + timedelta(seconds=10 * step),
            labels={"Hall": True, "Lounge": True, "Bed": False},
            observed={},
            adjacency={},
            home="home" if step < 90 else "unknown",
            stat_key=KEY,
        )
    assert not context.statistics_ready
    assert context.snapshot()["pending_hours"] == 1

    await context.async_prepare(KEY)
    await async_wait_recording_done(hass)
    assert context.statistics_ready
    assert context.snapshot()["pending_hours"] == 0

    values = await async_read_series(hass, house_series(KEY), utc(2026, 12, 1, 9))
    assert values[utc(2026, 12, 1, 9)] == pytest.approx(
        {
            COUNTED: 1800.0,
            ROOMS_OCCUPIED: 3600.0,
            ANYONE_HOME: 900.0,
            PRESENCE_KNOWN: 900.0,
        }
    )

    # A restart reads the running sums back, and carries on after them.
    restarted = HouseContext(hass, "entry")
    await restarted.async_prepare(KEY)
    assert restarted.statistics_ready
    assert restarted.snapshot()["last_hour_written"] == utc(2026, 12, 1, 9).isoformat()


async def test_held_hours_are_written_before_a_newer_one(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The recorder recovers, then a new hour completes before the analysis.

    The held 09:00 hour must still reach the recorder: written after the
    10:00 hour, the watermark would already be past it.
    """
    context = HouseContext(hass, "entry")
    context._sums = {}  # the sums are known: the recorder is ready  # noqa: SLF001
    context._pending[utc(2026, 12, 1, 9)] = {  # noqa: SLF001
        COUNTED: 3600.0,
        ROOMS_OCCUPIED: 3600.0,
        ANYONE_HOME: 3600.0,
        PRESENCE_KNOWN: 3600.0,
    }
    start = utc(2026, 12, 1, 10, 59)
    for step in range(13):  # 10:59 to 11:01: completes the 10:00 hour
        context.observe(
            start + timedelta(seconds=10 * step),
            labels={"Hall": True},
            observed={},
            adjacency={},
            home="home",
            stat_key=KEY,
        )
    await async_wait_recording_done(hass)

    assert context.snapshot()["pending_hours"] == 0
    values = await async_read_series(hass, house_series(KEY), utc(2026, 12, 1, 9))
    assert values[utc(2026, 12, 1, 9)][COUNTED] == pytest.approx(3600.0)
    assert values[utc(2026, 12, 1, 10)][COUNTED] == pytest.approx(60.0)


async def test_nothing_is_read_without_the_recorder(hass: HomeAssistant) -> None:
    context = HouseContext(hass, "entry")
    await context.async_prepare(KEY)
    assert not context.statistics_ready
