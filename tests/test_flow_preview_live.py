"""The live estimate beside the area forms, over the real websocket (#1157)."""

from __future__ import annotations

from typing import Any

from pytest_homeassistant.typing import WebSocketGenerator

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    DOMAIN,
)
from homeassistant.core import HomeAssistant

from .flow_setup import (  # noqa: F401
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
)

MOTION = "binary_sensor.office_motion"


async def _subscribe(
    client: Any, flow_id: str, flow_type: str, user_input: dict[str, Any]
) -> dict[str, Any]:
    await client.send_json_auto_id(
        {
            "type": f"{DOMAIN}/start_preview",
            "flow_id": flow_id,
            "flow_type": flow_type,
            "user_input": user_input,
        }
    )
    return await client.receive_json()


async def test_the_estimate_follows_the_sensor_until_the_dialog_closes(
    home: HomeAssistant,  # noqa: F811
    hass_ws_client: WebSocketGenerator,
) -> None:
    """The form's threshold is used, and a change of state sends a new one."""
    entry = await set_up(home, area("office"))
    result = await pick(home, await open_area(home, entry, "office"), "edit_motion")
    assert result["preview"] == DOMAIN
    client = await hass_ws_client(home)

    reply = await _subscribe(
        client, result["flow_id"], "options_flow", {"threshold": 90}
    )
    assert reply["success"]
    before = (await client.receive_json())["event"]
    assert before["attributes"]["threshold"] == 90
    assert before["attributes"]["active_sensors"] == []

    home.states.async_set(MOTION, "on")
    await home.async_block_till_done()
    after = (await client.receive_json())["event"]
    assert after["attributes"]["active_sensors"] == [MOTION]
    assert float(after["state"]) > float(before["state"])

    home.config_entries.options.async_abort(result["flow_id"])
    await client.send_json_auto_id(
        {
            "type": f"{DOMAIN}/start_preview",
            "flow_id": result["flow_id"],
            "flow_type": "options_flow",
            "user_input": {},
        }
    )
    # The open subscription may still report before the refusal arrives.
    reply = await client.receive_json()
    while reply["type"] != "result":
        reply = await client.receive_json()
    assert reply["error"]["code"] == "not_found"


async def test_a_value_the_estimate_cannot_use_is_reported_not_raised(
    home: HomeAssistant,  # noqa: F811
    hass_ws_client: WebSocketGenerator,
) -> None:
    """A weight that isn't a number leaves the form working."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry, "office")
    result = await area_pick(home, result, "edit_motion")
    client = await hass_ws_client(home)

    reply = await _subscribe(
        client, result["flow_id"], "config_subentries_flow", {"weight_motion": "x"}
    )
    assert reply["success"]
    event = (await client.receive_json())["event"]
    assert event["state"] == "unavailable"
    assert "could not convert" in event["attributes"]["error"]


async def test_values_that_cannot_be_read_are_refused(
    home: HomeAssistant,  # noqa: F811
    hass_ws_client: WebSocketGenerator,
) -> None:
    """A duration that is text can't be turned into seconds."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry, "office")
    result = await area_pick(home, result, "edit_behavior")
    client = await hass_ws_client(home)

    reply = await _subscribe(
        client,
        result["flow_id"],
        "config_subentries_flow",
        {"decay_half_life": "soon"},
    )
    assert reply["error"]["code"] == "invalid_input"


async def test_a_new_area_has_no_estimate_until_it_is_saved(
    home: HomeAssistant,  # noqa: F811
    hass_ws_client: WebSocketGenerator,
) -> None:
    """The room isn't one the integration is running yet."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry)
    result = await area_submit(home, result, {CONF_AREA_ID: "kitchen"})
    assert result["step_id"] == "area_motion"
    client = await hass_ws_client(home)

    reply = await _subscribe(
        client,
        result["flow_id"],
        "config_subentries_flow",
        {CONF_MOTION_SENSORS: ["binary_sensor.kitchen_motion"]},
    )
    assert reply["success"]
    event = (await client.receive_json())["event"]
    assert event["state"] == "unavailable"
    assert "once the area has been saved" in event["attributes"]["reason"]
