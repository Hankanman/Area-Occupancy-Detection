"""The OpenStreetMap commands, end to end (#948).

The home here is in open sea.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.neonplan import NeonPlanRead
from custom_components.area_occupancy.panel import async_register_panel
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

LAT, LON = -42.123456, -123.654321
SAVE = f"{DOMAIN}/floor_plan/osm_save"
REMOVE = f"{DOMAIN}/floor_plan/osm_remove"
HOUSE: dict[str, Any] = {
    "latitude": LAT,
    "longitude": LON,
    "corners": [[0, 0], [8, 0], [8, 6], [0, 6]],
}


@pytest.fixture
async def send(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> Any:
    """Send one websocket command to the registered page and get its reply."""
    assert await async_setup_component(hass, "websocket_api", {})
    hass.data[DOMAIN] = coordinator
    hass.config.latitude, hass.config.longitude = LAT, LON
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    last = [0]

    async def _send(type_: str, **more: Any) -> dict[str, Any]:
        last[0] += 1
        await client.send_json({"id": last[0], "type": type_, **more})
        return await client.receive_json()

    return _send


async def test_save_and_remove(send: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, "custom_components.area_occupancy")
    reply = await send(SAVE, **HOUSE)
    assert reply["result"]["outline"]["attribution"] == "© OpenStreetMap contributors"
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    points = building["osm_outline"]["points"]
    assert sorted(points) == [[0, 0], [0, 6], [8, 0], [8, 6]]
    assert building["osm_outline"]["attribution_url"]
    assert "geo" not in building
    # Drawing a room keeps the outline.
    area_id = (await send(f"{DOMAIN}/floor_plan"))["result"]["areas"][0]["area_id"]
    await send(f"{DOMAIN}/floor_plan/save", rooms={area_id: [100, 100, 300, 300]})
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert building["osm_outline"]["points"] == points

    # The anchor is stored, and given only to an admin who asks (#939).
    document = (await send(f"{DOMAIN}/floor_plan/get"))["result"]
    assert document["geo"] is None
    assert "osm_outline" not in json.dumps(document)
    document = (await send(f"{DOMAIN}/floor_plan/get", include_geo=True))["result"]
    assert document["geo"]["lat"] == pytest.approx(LAT, abs=0.001)

    assert (await send(REMOVE))["success"]
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert "osm_outline" not in building
    assert building["floors"]
    assert (await send(REMOVE))["error"]["code"] == "not_found"
    assert "42.12" not in caplog.text
    assert "123.65" not in caplog.text


async def test_only_an_admin_may(send: Any, hass_admin_user: Any) -> None:
    hass_admin_user.groups = []
    for type_, more in ((SAVE, HOUSE), (REMOVE, {})):
        assert (await send(type_, **more))["error"]["code"] == "unauthorized"


@pytest.mark.parametrize(
    "more",
    [
        {},
        {**HOUSE, "latitude": f"{LAT}"},
        {**HOUSE, "corners": [[0, 0], [1, 0], [1, 1]]},
        {**HOUSE, "corners": f"{LAT}"},
        {**HOUSE, "holes_dropped": f"{LAT}"},
    ],
)
async def test_a_shape_that_cannot_be_used_is_refused_and_not_repeated(
    send: Any, caplog: pytest.LogCaptureFixture, more: dict[str, Any]
) -> None:
    reply = await send(SAVE, **more)
    assert reply["error"]["code"] == "invalid_outline"
    assert "42" not in reply["error"]["message"]
    assert "42.12" not in caplog.text
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert "osm_outline" not in (building or {})


@pytest.mark.parametrize(("command", "more"), [(SAVE, HOUSE), (REMOVE, {})])
async def test_an_unknown_key_is_named_but_its_value_never_logged(
    send: Any,
    caplog: pytest.LogCaptureFixture,
    command: str,
    more: dict[str, Any],
) -> None:
    reply = await send(command, **more, lat=LAT)
    assert reply["error"] == {"code": "invalid_format", "message": "Unknown key: lat"}
    assert "42.12" not in caplog.text


def _neonplan() -> Any:
    return patch(
        "custom_components.area_occupancy.panel_floor_plan._neonplan",
        AsyncMock(return_value=NeonPlanRead({"floors": []})),
    )


async def test_a_neonplan_plan_takes_no_outline_but_gives_one_up(send: Any) -> None:
    assert (await send(SAVE, **HOUSE))["success"]
    with _neonplan():
        assert (await send(SAVE, **HOUSE))["error"]["code"] == "read_only"
        assert (await send(REMOVE))["success"]
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert "osm_outline" not in (building or {})


@pytest.mark.parametrize("admin", [True, False])
async def test_under_neonplan_an_admin_is_told_a_position_is_held(
    send: Any, hass_admin_user: Any, admin: bool
) -> None:
    with _neonplan():
        assert "location_held" not in (await send(f"{DOMAIN}/floor_plan"))["result"]
    assert (await send(SAVE, **HOUSE))["success"]
    if not admin:
        hass_admin_user.groups = []
    with _neonplan():
        result = (await send(f"{DOMAIN}/floor_plan"))["result"]
    assert result.get("location_held", False) is admin
    # A flag, never the place.
    assert "-42." not in json.dumps(result)
