"""Every error of the sensor pages is shown, then recovered from (#1157)."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_PURPOSE,
)
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import area_registry as ar

from .flow_setup import (  # noqa: F401
    EVERY_GROUP,
    add_entity,
    area,
    area_pick,
    area_submit,
    coordinator,
    ensure_config_entries_have_state,
    home,
    mock_data_update_coordinator_debouncer,
    mock_frame_helper,
    mock_realistic_config_entry,
    mock_track_point_in_time_globally,
    open_area,
    pick,
    set_up,
    start_area_flow,
    stored,
    submit,
)

PULSE = {"hours": 0, "minutes": 0, "seconds": 0}
MOTION = ["binary_sensor.kitchen_motion"]


@pytest.mark.parametrize(
    ("bad", "errors", "good"),
    [
        (
            {CONF_MOTION_SENSORS: []},
            {"base": "motion_required"},
            {CONF_MOTION_SENSORS: MOTION},
        ),
        (
            {"partial_coverage_sensors": MOTION, "whole_room_sensors": MOTION},
            {"base": "coverage_in_both"},
            {"partial_coverage_sensors": MOTION},
        ),
        (
            {"partial_coverage_sensors": ["binary_sensor.office_motion"]},
            {"partial_coverage_sensors": "coverage_not_motion"},
            {"partial_coverage_sensors": MOTION},
        ),
    ],
)
async def test_the_motion_page_says_what_is_wrong_and_then_saves(
    home: HomeAssistant,  # noqa: F811
    bad: dict[str, Any],
    errors: dict[str, str],
    good: dict[str, Any],
) -> None:
    """The corrected page carries on to the end."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry)
    result = await area_submit(home, result, {CONF_AREA_ID: "kitchen"})
    result = await area_submit(home, result, {CONF_MOTION_SENSORS: MOTION, **bad})
    assert result["step_id"] == "area_motion"
    assert result["errors"] == errors

    result = await area_submit(home, result, {CONF_MOTION_SENSORS: MOTION, **good})
    result = await area_submit(home, result, EVERY_GROUP)
    result = await area_submit(home, result, {"wasp_in_box": {}})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    for key, value in good.items():
        assert stored(entry)["kitchen"][key] == value


@pytest.mark.parametrize(
    ("group", "bad", "errors", "good"),
    [
        (
            "media",
            {"media_devices": ["media_player.tv"], "media_active_states": []},
            {"media_devices": "media_states_required"},
            {"media_active_states": ["playing"]},
        ),
        (
            "appliances",
            {"appliances": ["switch.oven"], "appliance_active_states": []},
            {"appliances": "appliance_states_required"},
            {"appliance_active_states": ["on"]},
        ),
        (
            "windows_and_doors",
            {"cover_sensors": ["cover.blind"], "cover_active_states": []},
            {"cover_sensors": "cover_states_required"},
            {"cover_active_states": ["opening"]},
        ),
        (
            "custom",
            {
                "custom_binary_sensors": ["binary_sensor.office_motion"],
                "custom_binary_active_states": [],
            },
            {"custom_binary_sensors": "custom_binary_states_required"},
            {"custom_binary_active_states": ["on"]},
        ),
        (
            "custom",
            {
                "custom_numeric_sensors": ["sensor.noise"],
                "custom_numeric_active_min": 60,
                "custom_numeric_active_max": 40,
            },
            {"custom_numeric_sensors": "custom_numeric_range_invalid"},
            {"custom_numeric_active_max": 80},
        ),
        (
            "appliances",
            {"button_sensors": ["button.bell"], "button_pulse_duration": PULSE},
            {"button_pulse_duration": "invalid_button_pulse_duration"},
            {"button_pulse_duration": {**PULSE, "minutes": 2}},
        ),
    ],
)
async def test_the_sensors_page_says_what_is_wrong_and_then_saves(
    home: HomeAssistant,  # noqa: F811
    group: str,
    bad: dict[str, Any],
    errors: dict[str, str],
    good: dict[str, Any],
) -> None:
    """The corrected page carries on to the end."""
    for entity_id, state in (
        ("media_player.tv", "off"),
        ("switch.oven", "off"),
        ("cover.blind", "closed"),
        ("sensor.noise", "35"),
        ("button.bell", "unknown"),
    ):
        add_entity(home, entity_id, state)
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry)
    result = await area_submit(home, result, {CONF_AREA_ID: "kitchen"})
    result = await area_submit(home, result, {CONF_MOTION_SENSORS: MOTION})
    result = await area_submit(home, result, {**EVERY_GROUP, group: bad})
    assert result["step_id"] == "area_sensors"
    assert result["errors"] == errors

    result = await area_submit(home, result, {**EVERY_GROUP, group: {**bad, **good}})
    result = await area_submit(home, result, {"wasp_in_box": {}})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    saved = stored(entry)["kitchen"]
    for key, value in good.items():
        assert saved[key] == (120 if key == "button_pulse_duration" else value)


async def test_a_deleted_rooms_pages_say_so_at_the_top(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """No page has an area field to show it on while editing (#1185)."""
    entry = await set_up(home, area("office"), area("kitchen"))
    ar.async_get(home).async_delete("kitchen")
    await home.async_block_till_done()

    result = await pick(home, await open_area(home, entry, "kitchen"), "edit_basics")
    result = await submit(home, result, {CONF_PURPOSE: "working"})
    assert result["errors"] == {"base": "area_not_found"}
    result = await pick(home, await open_area(home, entry, "kitchen"), "edit_behavior")
    result = await submit(home, result, {"threshold": 60, "wasp_in_box": {}})
    assert result["errors"] == {"base": "area_not_found"}

    result = await start_area_flow(home, entry, "kitchen")
    result = await area_pick(home, result, "edit_motion")
    result = await area_submit(home, result, {CONF_MOTION_SENSORS: MOTION})
    assert result["errors"] == {"base": "area_not_found"}

    # Added again in Home Assistant, it has its old ID back and can be saved.
    ar.async_get(home).async_create("Kitchen")
    more = [*MOTION, "binary_sensor.office_motion"]
    result = await area_submit(home, result, {CONF_MOTION_SENSORS: more})
    assert result["type"] is FlowResultType.MENU
    assert stored(entry)["kitchen"][CONF_MOTION_SENSORS] == more
