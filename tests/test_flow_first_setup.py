"""The first set-up, driven through Home Assistant's flow manager (#1157)."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import probatio as vol
import pytest

from custom_components.area_occupancy.config_flow import AreaOccupancyConfigFlow
from custom_components.area_occupancy.const import (
    CONF_ADJACENT_AREAS,
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_OPTION_PREFIX_AREA,
    CONF_PURPOSE,
    DOMAIN,
)
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar

from .flow_setup import (  # noqa: F401
    EVERY_GROUP,
    coordinator,
    ensure_config_entries_have_state,
    home,
    mock_data_update_coordinator_debouncer,
    mock_frame_helper,
    mock_realistic_config_entry,
    mock_track_point_in_time_globally,
)


async def _configure(hass: HomeAssistant, result: Any, data: dict[str, Any]) -> Any:
    return await hass.config_entries.flow.async_configure(result["flow_id"], data)


async def _walk_wizard(
    hass: HomeAssistant, result: Any, room: str, **basics: Any
) -> Any:
    """Fill in the four pages for a room and return to the menu."""
    assert result["step_id"] == "area_basics"
    result = await _configure(hass, result, {CONF_AREA_ID: room, **basics})
    assert result["step_id"] == "area_motion"
    result = await _configure(
        hass, result, {CONF_MOTION_SENSORS: [f"binary_sensor.{room}_motion"]}
    )
    assert result["step_id"] == "area_sensors"
    result = await _configure(
        hass,
        result,
        EVERY_GROUP,
    )
    assert result["step_id"] == "area_behavior"
    result = await _configure(hass, result, {"wasp_in_box": {}})
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "user"
    return result


async def _start_with_office(hass: HomeAssistant) -> Any:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": "user"}
    )
    return await _walk_wizard(hass, result, "office")


async def _add_kitchen(hass: HomeAssistant, result: Any) -> Any:
    result = await _configure(hass, result, {"next_step_id": "add_area"})
    return await _walk_wizard(hass, result, "kitchen", adjacent_areas=["office"])


async def _finish(hass: HomeAssistant, result: Any) -> Any:
    result = await _configure(hass, result, {"next_step_id": "finish_setup"})
    await hass.async_block_till_done()
    return result


async def _remove_menu(hass: HomeAssistant, result: Any, room: str) -> Any:
    result = await _configure(hass, result, {"next_step_id": "manage_areas"})
    result = await _configure(
        hass, result, {"selected_option": f"{CONF_OPTION_PREFIX_AREA}{room}"}
    )
    assert result["step_id"] == "area_action"
    result = await _configure(hass, result, {"next_step_id": "remove_area_confirm"})
    assert result["step_id"] == "remove_area"
    return result


async def test_two_areas_become_two_subentries(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """A second area is added from the menu, next to the first."""
    result = await _add_kitchen(home, await _start_with_office(home))
    result = await _finish(home, result)

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Area Occupancy Detection"
    assert result["data"] == {}
    entry = result["result"]
    assert entry.unique_id == DOMAIN
    subentries = {item.unique_id: item for item in entry.subentries.values()}
    assert {key: item.title for key, item in subentries.items()} == {
        "office": "Office",
        "kitchen": "Kitchen",
    }
    for room, neighbour in (("office", "kitchen"), ("kitchen", "office")):
        data = subentries[room].data
        assert data[CONF_AREA_ID] == room
        assert data[CONF_PURPOSE] == "social"
        assert data[CONF_MOTION_SENSORS] == [f"binary_sensor.{room}_motion"]
        assert data[CONF_ADJACENT_AREAS] == [neighbour]


async def test_an_area_removed_before_finishing_is_not_stored(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Confirming the removal leaves only the other area."""
    result = await _add_kitchen(home, await _start_with_office(home))
    result = await _remove_menu(home, result, "kitchen")
    result = await _configure(home, result, {"next_step_id": "confirm_remove_area"})
    assert result["step_id"] == "user"

    result = await _finish(home, result)
    (subentry,) = result["result"].subentries.values()
    assert subentry.unique_id == "office"
    assert subentry.data[CONF_ADJACENT_AREAS] == []


async def test_the_only_area_cannot_be_removed(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Removing it ends the set-up with a reason."""
    result = await _remove_menu(home, await _start_with_office(home), "office")
    result = await _configure(home, result, {"next_step_id": "confirm_remove_area"})
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_remove_last_area"
    assert not home.config_entries.async_entries(DOMAIN)


@pytest.mark.parametrize(
    "error",
    [HomeAssistantError("boom"), vol.Invalid("boom"), RuntimeError("boom")],
    ids=["home_assistant", "invalid", "unexpected"],
)
async def test_a_failure_while_finishing_can_be_retried(
    home: HomeAssistant,  # noqa: F811
    error: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Something fails once: it says so, and finishing then works."""
    result = await _start_with_office(home)
    with patch.object(AreaOccupancyConfigFlow, "_validate_config", side_effect=error):
        result = await _finish(home, result)
    assert result["step_id"] == "manage_areas"
    assert result["errors"] == {"base": "unknown"}
    assert not home.config_entries.async_entries(DOMAIN)
    assert "boom" in caplog.text

    result = await _configure(
        home, result, {"selected_option": f"{CONF_OPTION_PREFIX_AREA}office"}
    )
    result = await _configure(home, result, {"next_step_id": "cancel_area_action"})
    result = await _finish(home, result)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["result"].unique_id == DOMAIN
    assert [item.unique_id for item in result["result"].subentries.values()] == [
        "office"
    ]


async def test_confirming_a_removal_with_nothing_chosen_returns_to_the_start(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """No menu leads here without an area, so the step is called directly."""
    flow = AreaOccupancyConfigFlow()
    flow.hass = home
    flow.context = {"source": "user"}
    result = await flow.async_step_confirm_remove_area()
    assert result.get("step_id") == "area_basics"


async def test_a_room_deleted_before_finishing_can_be_taken_out(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Finish says what's wrong, and the list still has the room (#1185)."""
    result = await _add_kitchen(home, await _start_with_office(home))
    ar.async_get(home).async_delete("kitchen")

    result = await _finish(home, result)
    assert result["step_id"] == "manage_areas"
    assert result["errors"] == {"base": "area_not_found"}

    result = await _configure(
        home, result, {"selected_option": f"{CONF_OPTION_PREFIX_AREA}kitchen"}
    )
    result = await _configure(home, result, {"next_step_id": "remove_area_confirm"})
    result = await _configure(home, result, {"next_step_id": "confirm_remove_area"})
    result = await _finish(home, result)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert [item.unique_id for item in result["result"].subentries.values()] == [
        "office"
    ]
