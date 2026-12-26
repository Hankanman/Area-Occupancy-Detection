"""Which plan is drawn: another tool's only while it is set up (#1033, #1019).

Every plan here is made up.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.floor_plan.api import async_floor_plan
from custom_components.area_occupancy.integrations.external_plan import (
    NEONPLAN,
    NEXTFLOOR,
    Tool,
    parse_plan,
)
from custom_components.area_occupancy.panel.page import async_register_panel
from homeassistant.config_entries import (
    SOURCE_IGNORE,
    ConfigEntryDisabler,
    ConfigEntryState,
)
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.setup import async_setup_component
from tests.test_data_external_plan import neonplan_store, set_up

from .loaded import load

SQUARE = [[0, 0], [4, 0], [4, 4], [0, 4]]


def nextfloor_store() -> dict[str, Any]:
    """A made-up NextFloor file, with what it has that NeonPlan's hasn't."""
    room = {"id": "n1", "name": "Snug", "area_id": "snug", "points": SQUARE}
    door = {
        "id": "o1",
        "room_id": "n1",
        "edge": 0,
        "offset": 1,
        "width": 1,
        "type": "door",
        "sill": 0,
        "height": 2,
        "contact": "binary_sensor.door",
        "contact_invert": True,
    }
    stair = {
        "id": "s1",
        "type": "stairs",
        "x": 1,
        "z": 1,
        "w": 1,
        "d": 2,
        "h": 2.6,
        "rotation": 0,
        "stair": {"shape": "spiral"},
    }
    ground = {
        "id": "eg",
        "name": "Ground",
        "elevation": 0,
        "height": 2.6,
        # A split wall: one thickness per part.
        "rooms": [{**room, "wall_thickness": [[0.1, 0.3], None, 0.2, None]}],
        "openings": [door],
        "furniture": [stair],
        "placements": [
            {"entity_id": "light.lamp", "x": 1, "z": 1, "y": None, "rotation": 0},
            {
                "entity_id": "sensor.weather",
                "x": 2,
                "z": 2,
                "y": 3,
                "outside": True,
            },
        ],
        "outdoor": [
            {
                "id": "lawn",
                "type": "lawn",
                "area_id": "garden",
                "points": [[5, 0], [9, 0], [9, 4]],
            },
            {"id": "fence", "type": "fence", "points": [[0, 9], [9, 9]]},
        ],
    }
    trees = {"id": "trees", "name": "Trees", "layer": True, "rooms": []}
    return {
        "version": 1,
        "minor_version": 2,
        "key": NEXTFLOOR.store_key,
        "data": {
            "revision": 9,
            "building": {
                "version": 1,
                "floors": [ground, trees],
                "settings": {
                    "wall_exterior": 0.24,
                    "wall_interior": 0.12,
                    "grid": 0.05,
                    "units": "imperial",
                    "map": {"on": True, "lat": 12.5, "lon": 34.5},
                },
            },
        },
    }


@pytest.fixture
def storage(hass: HomeAssistant, tmp_path: Path) -> Path:
    hass.config.config_dir = str(tmp_path)
    (tmp_path / ".storage").mkdir(exist_ok=True)
    return tmp_path / ".storage"


@pytest.fixture
async def send(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    storage: Path,
) -> Any:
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
    last = [0]

    async def _send(command: str = "", **more: Any) -> dict[str, Any]:
        last[0] += 1
        type_ = f"{DOMAIN}/floor_plan{command}"
        await client.send_json({"id": last[0], "type": type_, **more})
        return await client.receive_json()

    return _send


def _write(storage: Path, tool: Tool, store: object) -> None:
    path = storage / tool.store_key
    before = path.stat().st_mtime if path.exists() else 0
    path.write_text(store if isinstance(store, str) else json.dumps(store))
    if before:
        os.utime(path, (before + 5, before + 5))


async def _source(send: Any) -> str:
    return (await send())["result"]["source"]


async def _outline(send: Any, coordinator: AreaOccupancyCoordinator) -> Any:
    """Try to draw a room on AOD's own plan."""
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    return await send("/save_outline", area_id=area_id, points=SQUARE)


@pytest.mark.parametrize("tool", [NEONPLAN, NEXTFLOOR])
async def test_a_file_left_behind_is_not_the_plan(
    hass: HomeAssistant,
    send: Any,
    coordinator: AreaOccupancyCoordinator,
    storage: Path,
    tool: Tool,
) -> None:
    """No config entry, or an ignored or disabled one: AOD's own plan, and it can be drawn."""
    _write(storage, tool, neonplan_store())
    assert await _source(send) == "aod"
    assert (await _outline(send, coordinator))["success"]
    set_up(hass, tool, source=SOURCE_IGNORE)
    assert await _source(send) == "aod"
    set_up(hass, tool, disabled_by=ConfigEntryDisabler.USER)
    result = (await send())["result"]
    assert result["source"] == "aod"
    assert f"{tool.source}_reason" not in result


@pytest.mark.parametrize(
    "state",
    [ConfigEntryState.NOT_LOADED, ConfigEntryState.SETUP_RETRY],
)
async def test_an_entry_that_is_not_loaded_still_counts(
    hass: HomeAssistant, send: Any, storage: Path, state: ConfigEntryState
) -> None:
    """A hiccup, or Home Assistant starting, doesn't take the plan away."""
    set_up(hass, NEXTFLOOR, state=state)
    hass.set_state(CoreState.starting)
    _write(storage, NEXTFLOOR, nextfloor_store())
    assert await _source(send) == "nextfloor"


async def test_switching_leaves_aods_own_plan_alone(
    hass: HomeAssistant,
    send: Any,
    coordinator: AreaOccupancyCoordinator,
    storage: Path,
    hass_storage: dict[str, Any],
) -> None:
    assert (await _outline(send, coordinator))["success"]
    own = json.dumps((await send())["result"]["building"])
    _write(storage, NEONPLAN, neonplan_store())
    _write(storage, NEXTFLOOR, nextfloor_store())
    neonplan = set_up(hass, NEONPLAN)
    assert await _source(send) == "neonplan"
    refused = (await _outline(send, coordinator))["error"]
    assert refused == {
        "code": "read_only",
        "message": "The floor plan comes from NeonPlan 3D",
    }
    # Both: NextFloor's.
    nextfloor = set_up(hass, NEXTFLOOR)
    assert await _source(send) == "nextfloor"
    assert "NextFloor" in (await _outline(send, coordinator))["error"]["message"]
    # Its file empty, unreadable or gone: the other's, and why.
    for broken, reason in (
        (neonplan_store(floors=[]), "empty"),
        ("{", "malformed"),
        (None, None),
    ):
        if broken is None:
            (storage / NEXTFLOOR.store_key).unlink()
        else:
            _write(storage, NEXTFLOOR, broken)
        result = (await send())["result"]
        assert result["source"] == "neonplan"
        assert result.get("nextfloor_reason") == reason
    # Both gone: AOD's own, as it was, and editable.
    for entry in (neonplan, nextfloor):
        assert await hass.config_entries.async_remove(entry.entry_id)
    assert await _source(send) == "aod"
    assert json.dumps((await send())["result"]["building"]) == own
    assert (await send("/delete_room", area_id=None, room_id="nothing"))["error"][
        "code"
    ] != "read_only"
    # And back.
    set_up(hass, NEONPLAN)
    assert await _source(send) == "neonplan"
    # Neither tool's file was written.
    assert json.loads((storage / NEONPLAN.store_key).read_text()) == neonplan_store()


async def test_a_nextfloor_plan_and_its_differences(
    hass: HomeAssistant, send: Any, storage: Path
) -> None:
    set_up(hass, NEXTFLOOR)
    _write(storage, NEXTFLOOR, nextfloor_store())
    result = (await send())["result"]
    assert (result["source"], result["revision"]) == ("nextfloor", 9)
    # The layer with no room isn't a floor; the lawn is its area's room.
    (floor,) = result["building"]["floors"]
    assert [r["area_id"] for r in floor["rooms"]] == ["garden", "snug"]
    assert result["building"]["settings"]["units"] == "imperial"
    assert "34.5" not in json.dumps(result)
    lamp, weather = result["placements"]
    assert (lamp["id"], lamp["rotation"], lamp["area_id"]) == (
        "nextfloor:eg:light.lamp",
        None,
        "snug",
    )
    assert (weather["room_id"], weather["area_id"]) == (None, None)

    document = await async_floor_plan(hass)
    assert (document["source"], document["revision"]) == ("nextfloor", 9)
    (opening,) = document["openings"]
    assert opening["contact_entity_id"] == "binary_sensor.door"
    assert opening["contact_inverted"] is False
    assert [s["shape"] for s in document["stairs"]] == ["spiral"]
    assert document["placements"][0]["id"] == "nextfloor:eg:light.lamp"
    assert (document["neonplan_problem"], document["nextfloor_problem"]) == (None, None)


@pytest.mark.parametrize(
    ("layer", "height"),
    [
        # It names the ground floor's Home Assistant floor, a metre up.
        ({"ha_floor": "ground", "elevation": 1}, 3),
        # It names none, and lies at the ground floor's height.
        ({"elevation": 0}, 2),
        # No clear floor: left out, never guessed.
        ({"elevation": 5.7}, None),
        ({"ha_floor": "attic", "elevation": 0}, None),
        ({}, None),
    ],
)
def test_a_layers_devices_go_to_the_floor_it_sits_on(
    layer: dict[str, Any], height: float | None
) -> None:
    store = nextfloor_store()
    ground, trees = store["data"]["building"]["floors"]
    ground["ha_floor"] = "ground"
    del trees["name"]
    trees.update(layer)
    trees["placements"] = [{"entity_id": "light.porch", "x": 1, "z": 1, "y": 2}]
    read = parse_plan(store, NEXTFLOOR)
    assert read.building
    (floor,) = read.building["floors"]
    porch = [p for p in floor["placements"] if p["entity_id"] == "light.porch"]
    assert [p["y"] for p in porch] == ([] if height is None else [height])


@pytest.mark.parametrize(
    ("layer", "height"),
    [
        ({"elevation": 0}, 10**400),
        ({"elevation": 0}, True),
        ({"elevation": 0}, None),
        # The layer's own height is unknown, so its devices' are too.
        ({}, 2),
    ],
)
def test_a_layers_device_of_unknown_height_stays_so(
    layer: dict[str, Any], height: object
) -> None:
    store = nextfloor_store()
    ground, trees = store["data"]["building"]["floors"]
    ground["ha_floor"] = "ground"
    trees.update({"ha_floor": "ground", **layer})
    trees["placements"] = [{"entity_id": "light.porch", "x": 1, "z": 1, "y": height}]
    read = parse_plan(store, NEXTFLOOR)
    assert read.building
    (floor,) = read.building["floors"]
    (porch,) = [p for p in floor["placements"] if p["entity_id"] == "light.porch"]
    assert porch["y"] is None


def test_a_layers_devices_go_to_a_floor_with_no_rooms_yet() -> None:
    store = nextfloor_store()
    floors = store["data"]["building"]["floors"]
    floors.append({"id": "loft", "ha_floor": "loft", "elevation": 5, "rooms": []})
    floors[1].update({"ha_floor": "loft", "elevation": 5})
    floors[1]["placements"] = [{"entity_id": "light.loft", "x": 1, "z": 1, "y": 2}]
    read = parse_plan(store, NEXTFLOOR)
    assert read.building
    loft = next(f for f in read.building["floors"] if f["id"] == "loft")
    assert [p["entity_id"] for p in loft["placements"]] == ["light.loft"]


def test_neonplan_keeps_what_only_it_has() -> None:
    store = nextfloor_store()
    read = parse_plan(store, NEONPLAN)
    assert read.building
    ground = next(f for f in read.building["floors"] if f["id"] == "eg")
    assert ground["openings"][0]["contact_invert"] is True


@pytest.mark.parametrize(
    ("stored", "reason"),
    [
        ("{not json", "malformed"),
        ("null", "malformed"),
        ({"version": 1, "data": {"building": []}}, "malformed"),
        ({"version": 2, "data": {"building": {"version": 1}}}, "unknown_version"),
        ({"version": 1, "data": {"building": {"version": 1}}}, "empty"),
    ],
)
async def test_a_nextfloor_file_that_can_not_be_used(
    hass: HomeAssistant, send: Any, storage: Path, stored: object, reason: str
) -> None:
    set_up(hass, NEXTFLOOR)
    _write(storage, NEXTFLOOR, stored)
    result = (await send())["result"]
    assert (result["source"], result["nextfloor_reason"]) == ("aod", reason)
    document = await async_floor_plan(hass)
    assert document["nextfloor_problem"] == reason
    assert document["neonplan_problem"] is None


def test_odd_values_in_a_nextfloor_plan_are_no_reason_to_fail() -> None:
    store = nextfloor_store()
    ground = store["data"]["building"]["floors"][0]
    ground["openings"] = ["?", None]
    ground["outdoor"] = "?"
    read = parse_plan(store, NEXTFLOOR)
    assert read.building
    assert read.building["floors"][0]["openings"] == ["?", None]


async def test_open_ground_keeps_the_name_the_plan_gives_it(
    hass: HomeAssistant,
    send: Any,
    storage: Path,
    area_registry: ar.AreaRegistry,
) -> None:
    """A patio in the Garden area is the patio; rooms go by their area (#1068)."""
    garden = area_registry.async_get_or_create("Garden").id
    snug = area_registry.async_get_or_create("The snug").id
    store = nextfloor_store()
    floor = store["data"]["building"]["floors"][0]
    floor["rooms"][0]["area_id"] = snug
    # A room of the house takes no name of its own, whatever its file says.
    floor["rooms"][0] |= {"outdoor": True, "ground": ["odd"]}
    square = [[5, 0], [9, 0], [9, 4]]
    floor["outdoor"] = [
        {"id": "a", "type": "terrace", "name": "Patio", "area_id": garden},
        {"id": "b", "type": "lawn", "area_id": garden},
        {"id": "c", "type": "odd", "name": "Odd", "area_id": garden},
    ]
    for item in floor["outdoor"]:
        item["points"] = square
    set_up(hass, NEXTFLOOR)
    _write(storage, NEXTFLOOR, store)
    building = (await send())["result"]["building"]
    names = {r["id"]: r["name"] for r in building["floors"][0]["rooms"]}
    assert names == {"a": "Patio", "b": "Garden", "c": "Garden", "n1": "The snug"}
