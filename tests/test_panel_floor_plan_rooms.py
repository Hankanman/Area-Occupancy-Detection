"""Tests for the commands that put any area on the floor plan (#932)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import probatio as vol
import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.floor_plan import store as plan_store
from custom_components.area_occupancy.integrations.external_plan import NEONPLAN
from custom_components.area_occupancy.panel import floor_plan as panel_floor_plan
from custom_components.area_occupancy.panel.page import async_register_panel, overview
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar, floor_registry as fr
from homeassistant.setup import async_setup_component

from .loaded import load

SQUARE = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
APART = [[x + 10, z] for x, z in SQUARE]
# A re-sketch of rooms with nothing on them to lose.
NOTHING: dict[str, list[str]] = {"openings": [], "measured": []}


async def test_any_area_can_be_put_on_the_plan_and_taken_off(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_read_only_access_token: str,
    tmp_path: Path,
) -> None:
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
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
        (
            "/resketch_floor",
            {"floor_id": "f", "rooms": {"room": SQUARE}, **NOTHING},
        ),
    ):
        reply = await call(command, reader, **more)
        assert reply["error"]["code"] == "unauthorized"

    door = {"room_id": "room", "edge": 0, "offset": 2, "width": 1, "type": "door"}
    opening = (await call("/save_opening", opening=door))["result"]["opening"]

    # While NeonPlan's plan is the source, AOD's isn't changed.
    from tests.test_data_external_plan import neonplan_store, set_up  # noqa: PLC0415

    set_up(hass)

    storage = tmp_path / ".storage"
    storage.mkdir(exist_ok=True)
    neon_file = storage / NEONPLAN.store_key
    _ = neon_file.write_text(json.dumps(neonplan_store()))
    reply = await call("/delete_room", room_id="room")
    assert reply["error"]["code"] == "read_only"
    reply = await call(
        "/resketch_floor", floor_id="f", rooms={"room": SQUARE}, **NOTHING
    )
    assert reply["error"]["code"] == "read_only"
    assert "other_areas" not in (await call(""))["result"]
    neon_file.unlink()

    # Sketched afresh in one save (#930), or refused and nothing changed: only
    # a tracked area's room, here one put on the same floor for it.
    floor_id = (await call(""))["result"]["building"]["floors"][0]["id"]
    mine = tracked[0]
    beside = [[x + 20, z] for x, z in SQUARE]
    reply = await call(
        "/save_outline", area_id=mine, floor_id=floor_id, points=beside, measured=True
    )
    assert reply["success"], reply
    window = {"room_id": mine, "edge": 0, "offset": 2, "width": 1, "type": "window"}
    pane = (await call("/save_opening", opening=window))["result"]["opening"]["id"]
    told = {"openings": [pane], "measured": [mine]}
    before = (await call(""))["result"]["building"]
    far = [[x + 2000, z] for x, z in SQUARE]
    for rooms in ({mine: SQUARE}, {mine: far}, {}, {"nope": beside}, {"room": APART}):
        reply = await call("/resketch_floor", floor_id=floor_id, rooms=rooms, **told)
        assert reply["error"]["code"] == "invalid_format"
    # More to lose than the page was told: nothing changes.
    further = [[x + 30, z] for x, z in SQUARE]
    for less in ({"openings": []}, {"measured": []}):
        reply = await call(
            "/resketch_floor", floor_id=floor_id, rooms={mine: further}, **told | less
        )
        assert reply["error"]["code"] == "more_to_lose"
    assert (await call(""))["result"]["building"] == before
    reply = await call(
        "/resketch_floor", floor_id=floor_id, rooms={mine: further}, **told
    )
    assert reply["result"] == {"floor_id": floor_id}
    floor = (await call(""))["result"]["building"]["floors"][0]
    reset = next(r for r in floor["rooms"] if r["id"] == mine)
    assert (reset["points"], reset.get("measured")) == (further, None)
    assert [o["id"] for o in floor["openings"]] == [opening["id"]]
    assert (await call("/delete_room", room_id=mine))["success"]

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
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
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


async def test_the_reply_says_what_the_page_needs_and_names_rooms_as_ha_does(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_read_only_access_token: str,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    reader = await hass_ws_client(hass, hass_read_only_access_token)
    area_reg = ar.async_get(hass)
    hall = area_reg.async_create("Hallway").id
    mine = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    square = [[0, 0], [3, 0], [3, 3], [0, 3]]
    far = [[9, 0], [12, 0], [12, 3], [9, 3]]

    async def call(command: str, using: Any = client, **more: Any) -> dict[str, Any]:
        await using.send_json_auto_id({"type": f"{DOMAIN}/floor_plan{command}", **more})
        return await using.receive_json()

    async def plan(using: Any = client) -> dict[str, Any]:
        return (await call("", using))["result"]

    def names(reply: dict[str, Any]) -> list[str]:
        return [r["name"] for f in reply["building"]["floors"] for r in f["rooms"]]

    assert (await call("/save_outline", area_id=mine, points=square, add=True))[
        "success"
    ]
    again = await call("/save_outline", area_id=mine, points=far, add=True)
    assert "already has a room" in again["error"]["message"]
    assert (await call("/save_outline", area_id=hall, points=far))["success"]

    # HA's name now, in the reply; the stored plan keeps its own.
    area_reg.async_update(hall, name="Landing")
    assert "Landing" in names(await plan())
    stored = await plan_store.load_building(hass)
    assert "Hallway" in [r["name"] for f in stored["floors"] for r in f["rooms"]]

    # delete_room waits for the lock, and answers about the room asked for.
    async with plan_store.floor_plan_lock(hass):
        await client.send_json_auto_id(
            {"type": f"{DOMAIN}/floor_plan/delete_room", "room_id": hall}
        )
        pending = asyncio.ensure_future(client.receive_json())
        done, _ = await asyncio.wait({pending}, timeout=0.2)
        assert not done
    reply = await pending
    assert reply["result"]["room_id"] == hall
    assert reply["result"]["name"] == "Hallway"
    # An untracked area's removal isn't news to the page.
    assert "areas_removed" not in await plan()

    assert (await call("/delete_room", room_id=mine))["success"]
    for using in (client, reader):
        reply = await plan(using)
        assert reply["areas_removed"] is True
        assert "removed_areas" not in reply["building"]

    # Back to the sketch, without adding the area again.
    assert (await call("/save", rooms={}, forget_removed=True))["success"]
    assert "areas_removed" not in await plan()

    # With rooms to keep: only the list is forgotten.
    assert (await call("/save_outline", area_id=mine, points=square, add=True))[
        "success"
    ]
    assert (await call("/save_outline", area_id=hall, points=far))["success"]
    assert (await call("/delete_room", room_id=mine))["success"]
    # Any rectangle at all: an empty save forgets the list by itself.
    rects = {hall: [900, 0, 300, 300]}
    assert (await call("/save", rooms=rects))["success"]
    assert (await plan())["areas_removed"] is True
    assert (await call("/save", rooms=rects, forget_removed=True))["success"]
    assert "areas_removed" not in await plan()

    # A new room of no area is the one answered about, not an older one.
    floor_id = (await plan())["building"]["floors"][0]["id"]
    ids = []
    for x in (20, 30):
        points = [[x, 0], [x + 3, 0], [x + 3, 3], [x, 3]]
        reply = await call(
            "/save_outline", name="Shed", floor_id=floor_id, points=points, add=True
        )
        ids.append(reply["result"]["room_id"])
    assert ids[0] != ids[1]


async def test_an_area_moved_to_another_floor_can_take_its_room_along(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_read_only_access_token: str,
    tmp_path: Path,
) -> None:
    """The room is offered its area's new floor, and moves when asked (#1194)."""
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    reader = await hass_ws_client(hass, hass_read_only_access_token)
    floors = fr.async_get(hass)
    ground = floors.async_create("Downstairs", level=0).floor_id
    upper = floors.async_create("Upstairs", level=1).floor_id
    areas = ar.async_get(hass)
    tracked = next(a.config.area_id for a in coordinator.areas.values())
    assert tracked is not None
    _ = areas.async_update(tracked, floor_id=ground)
    hall = areas.async_create("Hallway", floor_id=ground).id

    async def call(command: str, using: Any = client, **more: Any) -> dict[str, Any]:
        await using.send_json_auto_id({"type": f"{DOMAIN}/floor_plan{command}", **more})
        return await using.receive_json()

    async def offers(using: Any = client) -> list[dict[str, Any]]:
        found = (await call("", using))["result"]["neighbour_suggestions"]
        return [s for s in found if s["kind"] == "floor"]

    async def floor_of(area_id: str) -> str:
        building = (await call(""))["result"]["building"]
        return next(
            f["ha_floor"]
            for f in building["floors"]
            if any(r["area_id"] == area_id for r in f["rooms"])
        )

    assert (await call("/save_outline", area_id=hall, points=APART))["success"]
    assert await offers() == []
    _ = areas.async_update(hall, floor_id=upper)
    [offer] = await offers()
    assert (offer["areas"], offer["from"], offer["to"]) == (
        [hall],
        "Downstairs",
        "Upstairs",
    )
    # Only offered: the room stays until someone who may says so.
    assert await floor_of(hall) == ground
    assert await offers(reader) == []
    refused = await call("/move_area", reader, area_id=hall)
    assert refused["error"]["code"] == "unauthorized"
    reply = await call("/move_area", area_id=hall)
    assert reply["result"] == {"area_id": hall, "aside": False}
    assert await floor_of(hall) == upper
    assert await offers() == []
    again = await call("/move_area", area_id=hall)
    assert again["error"]["code"] == "not_found"

    # The sketch shows Home Assistant's floors, so its save follows them.
    rooms = {tracked: [0, 0, 300, 300]}
    assert (await call("/save", rooms=rooms))["success"]
    assert await floor_of(tracked) == ground
    _ = areas.async_update(tracked, floor_id=upper)
    assert (await call("/save", rooms=rooms))["success"]
    assert await floor_of(tracked) == upper
    saved = (await call(""))["result"]
    assert saved["rooms"][tracked] == [0, 0, 300, 300]
    # But not where someone chose to leave the room as drawn.
    _ = areas.async_update(tracked, floor_id=ground)
    [offer] = await offers()
    assert (await call("/dismiss_suggestion", key=offer["key"]))["success"]
    assert (await call("/save", rooms=rooms))["success"]
    assert await floor_of(tracked) == upper


@pytest.mark.parametrize(
    ("command", "fields"),
    [
        ("save_outline", {"points": [[True, 0], *SQUARE[1:]]}),
        ("save_opening", {"opening": {"offset": True}}),
        ("save_opening", {"opening": {"width": True}}),
    ],
)
def test_a_length_is_never_a_yes_or_no(command: str, fields: dict[str, Any]) -> None:
    schema = getattr(panel_floor_plan, f"ws_floor_plan_{command}")._ws_schema  # noqa: SLF001
    message = {"id": 1, "type": f"{DOMAIN}/floor_plan/{command}"}

    with pytest.raises(vol.Invalid):
        schema(message | fields)
