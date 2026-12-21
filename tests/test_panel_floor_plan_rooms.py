"""Tests for the commands that put any area on the floor plan (#932)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.neonplan import NEONPLAN_STORE_KEY
from custom_components.area_occupancy.panel import async_register_panel, overview
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar, floor_registry as fr
from homeassistant.setup import async_setup_component

SQUARE = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
APART = [[x + 10, z] for x, z in SQUARE]


async def test_any_area_can_be_put_on_the_plan_and_taken_off(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_read_only_access_token: str,
    tmp_path: Path,
) -> None:
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    hass.data[DOMAIN] = coordinator
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    reader = await hass_ws_client(hass, hass_read_only_access_token)
    ground = fr.async_get(hass).async_create("Downstairs", level=0)
    area_reg = ar.async_get(hass)
    hall = area_reg.async_create("Hallway", floor_id=ground.floor_id).id
    attic = area_reg.async_create("Attic").id
    tracked = [a.config.area_id for a in coordinator.areas.values()]
    names = coordinator.get_area_names()
    config = dict(coordinator.config_entry.data)
    options = dict(coordinator.config_entry.options)

    async def call(command: str, using: Any = client, **more: Any) -> dict[str, Any]:
        await using.send_json_auto_id({"type": f"{DOMAIN}/floor_plan{command}", **more})
        return await using.receive_json()

    def offered(reply: dict[str, Any]) -> list[str]:
        return [a["area_id"] for a in reply["result"]["other_areas"]]

    reply = await call("")
    assert {hall, attic} <= set(offered(reply))
    assert not set(tracked) & set(offered(reply))
    mine = next(a for a in reply["result"]["other_areas"] if a["area_id"] == hall)
    assert mine == {
        "area_id": hall,
        "area_name": "Hallway",
        "floor_id": ground.floor_id,
        "floor_name": "Downstairs",
        "icon": None,
    }

    # An area AOD doesn't track, then a cupboard that isn't an area.
    reply = await call("/save_outline", area_id=hall, points=SQUARE)
    assert reply["result"] == {"room_id": hall, "area_id": hall, "points": SQUARE}
    reply = await call(
        "/save_outline",
        name="  Cupboard ",
        floor_id=ground.floor_id,
        points=APART,
        outdoor=True,
    )
    assert reply["result"] == {"room_id": "room", "area_id": None, "points": APART}

    # One room by its id.
    moved = [[x, z + 1] for x, z in APART]
    reply = await call("/save_outline", room_id="room", points=moved, outdoor=False)
    assert reply["result"] == {"room_id": "room", "area_id": None, "points": moved}

    reply = await call("")
    rooms = reply["result"]["building"]["floors"][0]["rooms"]
    assert [(r["name"], r["area_id"], r.get("outdoor")) for r in rooms] == [
        ("Hallway", hall, None),
        ("Cupboard", None, None),
    ]
    assert hall not in offered(reply)
    assert attic in offered(reply)

    # The plan is all that changed: no AOD area, config or live state.
    assert [a["area_id"] for a in reply["result"]["areas"]] == tracked
    assert reply["result"]["rooms"] == {}
    assert coordinator.get_area_names() == names
    assert dict(coordinator.config_entry.data) == config
    assert dict(coordinator.config_entry.options) == options
    assert hall not in json.dumps(overview(hass, coordinator))

    for more, code in (
        ({"area_id": "no_such_area", "points": SQUARE}, "not_found"),
        ({"points": SQUARE}, "invalid_format"),
        ({"name": "   ", "floor_id": ground.floor_id, "points": SQUARE}, None),
    ):
        reply = await call("/save_outline", **more)
        assert reply["success"] is False
        assert code is None or reply["error"]["code"] == code

    # A room whose HA area has gone can still be changed by its id.
    area_reg.async_delete(hall)
    reply = await call("/save_outline", room_id=hall, area_id=hall, points=SQUARE)
    assert reply["success"]

    # Only admins change it, or see the areas not on it.
    assert "other_areas" not in (await call("", reader))["result"]
    for command, more in (
        ("/save_outline", {"room_id": "room", "points": SQUARE}),
        ("/delete_room", {"room_id": "room"}),
    ):
        reply = await call(command, reader, **more)
        assert reply["error"]["code"] == "unauthorized"

    door = {"room_id": "room", "edge": 0, "offset": 2, "width": 1, "type": "door"}
    opening = (await call("/save_opening", opening=door))["result"]["opening"]

    # While NeonPlan's plan is the source, AOD's isn't changed.
    from tests.test_data_neonplan import neonplan_store  # noqa: PLC0415

    storage = tmp_path / ".storage"
    storage.mkdir(exist_ok=True)
    neon_file = storage / NEONPLAN_STORE_KEY
    _ = neon_file.write_text(json.dumps(neonplan_store()))
    reply = await call("/delete_room", room_id="room")
    assert reply["error"]["code"] == "read_only"
    assert "other_areas" not in (await call(""))["result"]
    neon_file.unlink()

    reply = await call("/delete_room", room_id="room")
    assert reply["result"] == {
        "room_id": "room",
        "area_id": None,
        "name": "Cupboard",
        "openings": [opening],
    }
    reply = await call("/delete_room", room_id="room")
    assert reply["error"]["code"] == "not_found"
    floor = (await call(""))["result"]["building"]["floors"][0]
    assert [r["id"] for r in floor["rooms"]] == [hall]
    assert floor["openings"] == []


async def test_saving_an_areas_room_by_area_gives_its_room_id(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    hass.data[DOMAIN] = coordinator
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id

    for points in (SQUARE, APART):
        await client.send_json_auto_id(
            {
                "type": f"{DOMAIN}/floor_plan/save_outline",
                "area_id": area_id,
                "points": points,
            }
        )
        reply = await client.receive_json()
        assert reply["result"] == {
            "room_id": area_id,
            "area_id": area_id,
            "points": points,
        }
