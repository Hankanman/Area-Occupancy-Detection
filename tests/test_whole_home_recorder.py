"""Tests for how the whole-home model reads the recorder."""

from __future__ import annotations

from datetime import datetime, timedelta

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.whole_home.home import (
    HomeLayout,
    LayoutPerson,
    LayoutRoom,
    LayoutSensor,
)
from custom_components.area_occupancy.whole_home.recorder import async_read_states
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

# The recorder must be set up before ``hass``; see test_data_statistics_store.

NOW = datetime(2027, 1, 4, 12, tzinfo=dt_util.UTC)
ANA = "person.ana"


@pytest.fixture
def coordinator() -> None:
    """Not needed: these tests use the recorder only."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests create no config entries."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: these tests use the recorder only."""


async def test_reading_the_recorder(
    recorder_mock: Recorder, hass: HomeAssistant, freezer: FrozenDateTimeFactory
) -> None:
    """Every state in order over several days, numbers once a step."""
    study = LayoutRoom(
        "Study",
        "working",
        (LayoutSensor("sensor.power", "power"), LayoutSensor("event.knob", "button")),
    )
    layout = HomeLayout((study,), (LayoutPerson(whereabouts=ANA),))
    said: list[tuple[float, str, str]] = [
        (-15 * 24, ANA, "not_home"),
        (-50, "sensor.power", "5"),
        (-26, "event.knob", "a"),
        (-26 + 2 / 3600, "event.knob", "b"),
        (-26 + 3 / 3600, "sensor.power", "7"),
        (-26 + 4 / 3600, "sensor.power", "8"),
        (-26 + 5 / 3600, "sensor.power", "9"),
        (-26 + 6 / 3600, "sensor.power", "unavailable"),
        (-1, ANA, "home"),
    ]
    for hours, entity_id, state in said:
        freezer.move_to(NOW + timedelta(hours=hours))
        hass.states.async_set(entity_id, state)
        await hass.async_block_till_done()
    freezer.move_to(NOW)
    await async_wait_recording_done(hass)

    states = await async_read_states(hass, layout, NOW)
    assert [state for _, state in states[ANA]] == ["not_home", "home"]
    assert [state for _, state in states["event.knob"]] == ["a", "b"]
    assert [state for _, state in states["sensor.power"]] == ["5", "9"]
    assert states[ANA][1][0] == NOW - timedelta(hours=1)
    assert await async_read_states(hass, HomeLayout((), ()), NOW) == {}
