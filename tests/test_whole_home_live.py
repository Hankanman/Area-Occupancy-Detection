"""Tests for the whole-home model deciding the rooms of a running home."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.const import (
    CONF_AWAY_MODE_ENTITY,
    CONF_WHOLE_HOME_MODEL,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.diagnostics import (
    async_get_config_entry_diagnostics,
)
from custom_components.area_occupancy.tracker.door_hold import DoorHold, DoorHoldState
from custom_components.area_occupancy.whole_home import live
from custom_components.area_occupancy.whole_home.home import HomeFollower
from custom_components.area_occupancy.whole_home.learned import STORE_KEY_PREFIX
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .flow_setup import (  # noqa: F401
    area,
    coordinator,
    ensure_config_entries_have_state,
    home,
    mock_data_update_coordinator_debouncer,
    mock_frame_helper,
    mock_realistic_config_entry,
    mock_track_point_in_time_globally,
    set_up,
)

ON = {CONF_WHOLE_HOME_MODEL: True}
ROOM, MOTION = "Kitchen", "binary_sensor.kitchen_motion"


async def _settle(hass: HomeAssistant) -> None:
    """Let the model's build and what it asks for finish."""
    await async_wait_recording_done(hass)
    await hass.async_block_till_done(wait_background_tasks=True)


async def _home(
    hass: HomeAssistant, options: dict[str, Any], **values: Any
) -> tuple[MockConfigEntry, AreaOccupancyCoordinator]:
    """A home of two rooms with these settings, and its coordinator."""
    entry = await set_up(
        hass, area("kitchen", **values), area("lounge"), options=options
    )
    await _settle(hass)
    return entry, entry.runtime_data


async def test_off_nothing_runs(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Without the switch the figures are today's, and nothing is read or kept."""
    with patch.object(live, "async_read_states") as read:
        _, aod = await _home(home, {})
        aod.whole_home.keep_up(dt_util.utcnow())
        await _settle(home)
    assert not read.called
    assert not aod.whole_home.deciding
    assert set(aod.data[ROOM]) == {"probability", "occupied"}


async def test_on_the_model_decides_and_today_goes_on(
    home: HomeAssistant,  # noqa: F811
    hass_storage: dict[str, Any],
) -> None:
    """Motion shows at once; today's maths keeps its own figures and answers."""
    entry, aod = await _home(home, ON)
    assert aod.whole_home.status == "on"
    assert aod.data[ROOM]["whole_home"] is True
    assert not aod.data[ROOM]["occupied"]
    assert f"{STORE_KEY_PREFIX}.{entry.entry_id}" in hass_storage

    home.states.async_set(MOTION, "on")
    await _settle(home)
    kitchen = aod.areas[ROOM]
    assert kitchen.tick_occupied()
    assert kitchen.tick_probability() >= 0.5
    assert not aod.data["Lounge"]["occupied"]
    with patch.object(aod.whole_home, "decide", side_effect=lambda t, _: t):
        await aod.async_refresh()
        today = aod.data[ROOM]
    assert today["probability"] == pytest.approx(kitchen.probability(), abs=0.01)


async def test_motion_shows_even_when_aod_refreshed_first(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The model asks for its own refresh when a dark room lights up."""
    _, aod = await _home(home, ON)
    aod.source_entities.stop()
    home.states.async_set(MOTION, "on")
    await _settle(home)
    assert aod.data[ROOM]["occupied"]


async def test_a_quiet_home_still_steps(
    home: HomeAssistant,  # noqa: F811
    freezer: FrozenDateTimeFactory,
) -> None:
    """With decay off nothing else would refresh, and no room would clear."""
    _, aod = await _home(home, ON)
    for each in aod.areas.values():
        each.config.decay.enabled = False
    home.states.async_set(MOTION, "on")
    await _settle(home)
    home.states.async_set(MOTION, "off")
    for _ in range(12 * 60):
        freezer.tick(10)
        await aod._handle_decay_timer(dt_util.utcnow())  # noqa: SLF001
    assert not aod.data[ROOM]["occupied"]


async def test_the_switch_takes_effect_at_once(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """On and off without a reload."""
    entry, aod = await _home(home, {})
    home.config_entries.async_update_entry(entry, options=ON)
    await _settle(home)
    assert entry.runtime_data is aod
    assert "whole_home" in aod.data[ROOM]
    home.config_entries.async_update_entry(entry, options={})
    await _settle(home)
    assert not aod.whole_home.deciding
    assert "whole_home" not in aod.data[ROOM]


@pytest.mark.parametrize("method", ["advance", "saw"])
async def test_a_failure_hands_back_to_today(
    home: HomeAssistant,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
    freezer: FrozenDateTimeFactory,
    method: str,
) -> None:
    """Said once, and tried again the next day."""
    _, aod = await _home(home, ON)
    with patch.object(HomeFollower, method, side_effect=RuntimeError("broken")):
        home.states.async_set(MOTION, "on")
        await _settle(home)
        await aod.async_refresh()
    assert not aod.whole_home.deciding
    assert aod.whole_home.status == "failed"
    assert "whole_home" not in aod.data[ROOM]
    assert aod.data[ROOM]["occupied"]
    assert caplog.text.count("The whole-home model failed") == 1

    aod.whole_home.keep_up(dt_util.utcnow())
    await _settle(home)
    assert not aod.whole_home.deciding
    aod.whole_home.keep_up(dt_util.utcnow() + timedelta(days=1))
    await _settle(home)
    assert aod.whole_home.deciding


async def test_failing_to_learn_keeps_the_model_that_runs(
    home: HomeAssistant,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The one that started from the recorder carries on."""
    with patch.object(live, "learn", side_effect=RuntimeError("broken")):
        _, aod = await _home(home, ON)
    assert "couldn't be brought up to date" in caplog.text
    assert aod.whole_home.deciding


async def test_it_learns_once_a_day(
    home: HomeAssistant,  # noqa: F811
    freezer: FrozenDateTimeFactory,
) -> None:
    """Not at every check, nor again after a restart the same day."""
    with patch.object(live, "learn", side_effect=live.learn) as learn:
        entry, aod = await _home(home, ON)
        assert learn.call_count == 1
        assert await home.config_entries.async_reload(entry.entry_id)
        await _settle(home)
        aod = entry.runtime_data
        assert aod.whole_home.deciding
        for hours, times in ((23, 1), (2, 2)):
            freezer.tick(timedelta(hours=hours))
            aod.whole_home.keep_up(dt_util.utcnow())
            await _settle(home)
            assert learn.call_count == times


async def test_changes_during_a_build_are_caught_up(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Motion while the recorder is being read isn't lost."""
    read = live.async_read_states

    async def slow(*args: Any) -> Any:
        states = await read(*args)
        home.states.async_set(MOTION, "on")
        await home.async_block_till_done()
        return states

    with patch.object(live, "async_read_states", side_effect=slow):
        _, aod = await _home(home, ON)
    assert aod.data[ROOM]["whole_home"]
    assert aod.data[ROOM]["occupied"]


async def test_the_closed_door_hold_still_applies(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """A confirmed hold keeps the room on; one by the door alone doesn't."""
    _, aod = await _home(home, ON)
    aod.areas[ROOM].config.closed_door_hold = True
    now = dt_util.utcnow()
    hold = DoorHold(DoorHoldState(held_from=now, held_since=now, confirmed=True))
    with patch.object(aod.door_holds, "hold_for", return_value=hold):
        figures = aod.whole_home.decide(aod.data, now)[ROOM]
        assert figures["occupied"]
        assert figures["probability"] > 0.5
        hold.state.confirmed = False
        assert not aod.whole_home.decide(aod.data, now)[ROOM]["occupied"]


async def test_away_mode_says_everyone_is_out(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """While its entity is on nobody is taken to be home."""
    home.states.async_set("input_boolean.away", "off")
    _, aod = await _home(home, {**ON, CONF_AWAY_MODE_ENTITY: "input_boolean.away"})
    follower = aod.whole_home._follower  # noqa: SLF001
    assert follower is not None
    seen = []
    with patch.object(
        follower._model,  # noqa: SLF001
        "step",
        side_effect=lambda _, people, __: seen.append(people) or [0.0, 0.0],
    ):
        now = dt_util.utcnow()
        for state in ("off", "on"):
            follower.saw("input_boolean.away", state, now)
            now += timedelta(seconds=30)
            follower.advance(now)
    assert [person.home for person in seen[0]] != [False] * len(seen[0])
    assert {person.home for person in seen[-1]} == {False}


async def test_a_change_taken_back_while_building(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The model ends on the home as it is, not as it briefly was."""
    entry, aod = await _home(home, ON)
    away = {**ON, CONF_AWAY_MODE_ENTITY: "input_boolean.away"}
    for options in (away, ON):
        home.config_entries.async_update_entry(entry, options=options)
        for _ in range(3):
            await asyncio.sleep(0)
    await _settle(home)
    follower = aod.whole_home._follower  # noqa: SLF001
    assert follower is not None
    assert follower.layout.away is None


async def test_a_changed_home_that_cannot_be_read(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The old model doesn't go on without the sensors it isn't told of."""
    entry, aod = await _home(home, ON)
    options = {**ON, CONF_AWAY_MODE_ENTITY: "input_boolean.away"}
    with patch.object(live, "async_read_states", side_effect=RuntimeError("broken")):
        home.config_entries.async_update_entry(entry, options=options)
        await _settle(home)
    assert aod.whole_home._failed_at is not None  # noqa: SLF001
    assert not aod.whole_home.deciding
    assert "whole_home" not in aod.data[ROOM]


async def test_a_change_taken_back_that_then_cannot_be_read(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The model missed what it wasn't listening to, so it doesn't go on."""
    entry, aod = await _home(home, ON)
    away = {**ON, CONF_AWAY_MODE_ENTITY: "input_boolean.away"}
    with patch.object(live, "async_read_states", side_effect=RuntimeError("broken")):
        aod.whole_home._layout = None  # noqa: SLF001  (as after a build for `away`)
        home.config_entries.async_update_entry(entry, options=away)
        home.config_entries.async_update_entry(entry, options=ON)
        await _settle(home)
    assert not aod.whole_home.deciding


async def test_diagnostics_compare_it_with_today(
    home: HomeAssistant,  # noqa: F811
    freezer: FrozenDateTimeFactory,
) -> None:
    """Where the two differ is told per room, also after the switch goes off."""
    entry, aod = await _home(home, {})
    told = await async_get_config_entry_diagnostics(home, entry)
    assert told["whole_home"]["status"] == "off"
    assert "whole_home" not in told["areas"][0]["current"]

    home.config_entries.async_update_entry(entry, options=ON)
    await _settle(home)
    answer = {"probability": 0.9, "occupied": True, "whole_home": True}
    with patch.object(aod.whole_home, "_figures", return_value=answer):
        for _ in range(13):
            await aod.async_refresh()
            freezer.tick(180)
        told = await async_get_config_entry_diagnostics(home, entry)
    assert told["whole_home"]["status"] == "on"
    assert told["whole_home"]["learned_at"]
    room = told["areas"][0]["current"]["whole_home"]
    assert room["deciding"]
    assert room["occupied"]
    assert room["only_model_occupied_hours"] == 0.6
    assert told["areas"][0]["current"]["occupied"] is False

    home.config_entries.async_update_entry(entry, options={})
    await _settle(home)
    told = await async_get_config_entry_diagnostics(home, entry)
    room = told["areas"][0]["current"]["whole_home"]
    assert not room["deciding"]
    assert room["probability"] is None
    assert room["only_model_occupied_hours"] >= 0.6


async def test_unloading_stops_it(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Nothing listens or builds after an unload."""
    entry, aod = await _home(home, ON)
    assert await home.config_entries.async_unload(entry.entry_id)
    assert not aod.whole_home.deciding
    home.states.async_set(MOTION, "on")
    await _settle(home)
    assert not aod.whole_home.deciding
