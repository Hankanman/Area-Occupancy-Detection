"""Tests for the public floor plan: the action and the command (#939).

The made-up home here has every kind of thing the document can hold. The
first test pins the whole document: if it fails, a consumer can tell the
difference, so read the versioning rules in
docs/docs/technical/floor-plan-api.md before changing it.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry
import yaml

from custom_components.area_occupancy.const import DOMAIN, FLOOR_PLAN_STORE_KEY
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.floor_plan.document import DOCUMENT_VERSION
from custom_components.area_occupancy.integrations.external_plan import NEONPLAN
from custom_components.area_occupancy.panel.page import async_register_panel
from custom_components.area_occupancy.service import (
    async_setup_services,
    async_unload_services,
)
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.setup import async_setup_component
from tests.test_data_external_plan import set_up

from .loaded import load, unload

MAC = "AA:BB:CC:11:22:33"
SERIAL = "SN99887766"
GEO = {"lat": 51.5, "lon": -0.12}
DOCS = Path(__file__).parents[1] / "docs/docs/technical/floor-plan-api.md"


def _device(hass: HomeAssistant, domain: str, key: str, **more: Any) -> str:
    entry = MockConfigEntry(domain=domain)
    entry.add_to_hass(hass)
    more.setdefault("identifiers", {(domain, key)})
    more.setdefault("name", key)
    return (
        dr.async_get(hass)
        .async_get_or_create(config_entry_id=entry.entry_id, **more)
        .id
    )


@pytest.fixture
def home(hass: HomeAssistant) -> dict[str, str]:
    """A scanner and a motion sensor, as the registries know them."""
    proxy = _device(
        hass,
        "bluetooth",
        SERIAL,
        identifiers=set(),
        name=f"Hall proxy ({MAC})",
        serial_number=SERIAL,
        connections={(dr.CONNECTION_BLUETOOTH, MAC)},
    )
    sensor = _device(hass, "hue", "landing", name="Landing sensor")
    motion = er.async_get(hass).async_get_or_create(
        "binary_sensor",
        "hue",
        "landing-motion",
        device_id=sensor,
        suggested_object_id="landing_motion",
        original_name="Landing motion",
        original_device_class="motion",
    )
    return {"proxy": proxy, "sensor": sensor, "motion": motion.entity_id}


def _square(x: float, z: float, width: float, depth: float) -> list[list[float]]:
    return [[x, z], [x + width, z], [x + width, z + depth], [x, z + depth]]


def _plan(home: dict[str, str]) -> dict[str, Any]:
    """AOD's plan of a two-floor home, as its Store holds it."""
    ground = {
        "id": "ground",
        "name": "Ground floor",
        "ha_floor": "ground_floor",
        "elevation": 0,
        "height": 2.5,
        "rooms": [
            {
                "id": "hall",
                "name": "Hall",
                "area_id": "hall",
                "points": _square(0, 0, 2, 4),
                "measured": True,
            },
            {
                "id": "garden",
                "name": "Garden",
                "area_id": None,
                "points": _square(2.2, 0, 3, 4),
                "outdoor": True,
                "floor_material": "grass",
            },
        ],
        "openings": [
            {
                "id": "opening-1",
                "room_id": "hall",
                "edge": 1,
                "offset": 2.0,
                "width": 0.9,
                "type": "door",
                "style": "front",
                "sill": 0.0,
                "height": 2.0,
                "contact": "binary_sensor.front_door",
            }
        ],
        "placements": [
            {
                "id": "placement-1",
                "device_id": home["proxy"],
                "x": 0.1,
                "z": 0.5,
                "y": 1.2,
            }
        ],
    }
    upstairs = {
        "id": "first",
        "name": "First floor",
        "ha_floor": "first_floor",
        "elevation": 2.8,
        "height": 2.4,
        "rooms": [
            {
                "id": "landing",
                "name": "Landing",
                "area_id": "landing",
                "points": _square(0, 0, 2, 2),
            }
        ],
        "openings": [],
        "placements": [
            {
                "id": "placement-2",
                "entity_id": home["motion"],
                "device_id": home["sensor"],
                "x": 1.0,
                "z": 1.0,
                "rotation": 90,
                "kind": "presence",
            }
        ],
    }
    return {
        "version": 1,
        "settings": {"north": 30},
        "floors": [ground, upstairs],
        "geo": {**GEO, "label": "private"},
    }


def _store(hass_storage: dict[str, Any], plan: dict[str, Any]) -> None:
    hass_storage[FLOOR_PLAN_STORE_KEY] = {
        "version": 2,
        "minor_version": 1,
        "key": FLOOR_PLAN_STORE_KEY,
        "data": plan,
    }


@pytest.fixture
def neon_file(hass: HomeAssistant, tmp_path: Path) -> Path:
    """Where NeonPlan would keep its plan on this home; not yet there."""
    hass.config.config_dir = str(tmp_path)
    (tmp_path / ".storage").mkdir(exist_ok=True)
    set_up(hass)
    return tmp_path / ".storage" / NEONPLAN.store_key


@pytest.fixture
async def services(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, neon_file: Path
):
    """Register the actions against the test coordinator."""
    load(hass, coordinator)
    await async_setup_services(hass)
    yield
    async_unload_services(hass)


async def _get(
    hass: HomeAssistant, user_id: str | None = None, **data: Any
) -> dict[str, Any]:
    reply = await hass.services.async_call(
        DOMAIN,
        "get_floor_plan",
        data,
        blocking=True,
        return_response=True,
        context=Context(user_id=user_id),
    )
    # What an automation, a trace or the websocket can carry.
    return json.loads(json.dumps(reply))


def _expected(home: dict[str, str]) -> dict[str, Any]:
    placement = {
        "ha_area_id": None,
        "fov": None,
        "fov_assumed": False,
        "reach": None,
        "reach_assumed": False,
        "rotation": None,
        "position_assumed": False,
        "orphaned": False,
        "disabled": False,
    }
    return {
        "schema_version": 2,
        "source": "aod",
        "revision": None,
        "neonplan_problem": None,
        "nextfloor_problem": None,
        "units": {"length": "m", "area": "m2", "angle": "degrees"},
        "axes": {
            "x": "right on the plan",
            "z": "down the plan",
            "y": "up, from the floor's own level",
            "rotation": "clockwise on the plan, 0 facing down it (+z)",
            "north": "clockwise from the top of the plan",
        },
        "north": 30.0,
        "north_assumed": False,
        "geo": None,
        "geo_status": "not_requested",
        "floors": [
            {
                "id": "ground",
                "name": "Ground floor",
                "ha_floor_id": "ground_floor",
                "elevation": 0.0,
                "elevation_assumed": True,
                "height": 2.5,
                "height_assumed": True,
            },
            {
                "id": "first",
                "name": "First floor",
                "ha_floor_id": "first_floor",
                "elevation": 2.8,
                "elevation_assumed": True,
                "height": 2.4,
                "height_assumed": False,
            },
        ],
        "rooms": [
            {
                "id": "hall",
                "floor_id": "ground",
                "name": "Hall",
                "area_id": "hall",
                "outline": [[0, 0], [2, 0], [2, 4], [0, 4]],
                "area_m2": 8.0,
                "measured": True,
            },
            {
                "id": "garden",
                "floor_id": "ground",
                "name": "Garden",
                "area_id": None,
                "outline": [[2.2, 0], [5.2, 0], [5.2, 4], [2.2, 4]],
                "area_m2": 12.0,
                "measured": False,
                "outdoor": True,
            },
            {
                "id": "landing",
                "floor_id": "first",
                "name": "Landing",
                "area_id": "landing",
                "outline": [[0, 0], [2, 0], [2, 2], [0, 2]],
                "area_m2": 4.0,
                "measured": False,
            },
        ],
        "openings": [
            {
                "id": "opening-1",
                "floor_id": "ground",
                "type": "door",
                "style": "front",
                "x": 2.0,
                "z": 2.0,
                "ends": [[2.0, 1.55], [2.0, 2.45]],
                "width": 0.9,
                "sill": 0.0,
                "height": 2.0,
                "vertical_assumed": True,
                "assumed": False,
                "sides": [
                    {"room_id": "hall", "area_id": "hall"},
                    {"room_id": "garden", "area_id": None},
                ],
                "contact_entity_id": "binary_sensor.front_door",
                "contact_inverted": False,
                "second_contact_entity_id": None,
                "cover_entity_id": None,
            }
        ],
        "placements": [
            {
                **placement,
                "id": "placement-1",
                "floor_id": "ground",
                "room_id": "hall",
                "area_id": "hall",
                "device_id": home["proxy"],
                "entity_id": None,
                "name": "Hall proxy",
                "kind": "bluetooth_proxy",
                "kind_assumed": True,
                "radios": ["bluetooth_proxy"],
                "x": 0.1,
                "z": 0.5,
                "y": 1.2,
            },
            {
                **placement,
                "id": "placement-2",
                "floor_id": "first",
                "room_id": "landing",
                "area_id": "landing",
                "device_id": home["sensor"],
                "entity_id": home["motion"],
                "name": "Landing sensor Landing motion",
                # What the user says it is, its radios kept apart.
                "kind": "presence",
                "kind_assumed": False,
                "radios": [],
                "x": 1.0,
                "z": 1.0,
                "y": None,
                "rotation": 90.0,
                "fov": 120,
                "fov_assumed": True,
                "reach": 6,
                "reach_assumed": True,
            },
        ],
        "stairs": None,
    }


@pytest.mark.usefixtures("services")
async def test_the_documents_whole_shape(
    hass: HomeAssistant, home: dict[str, str], hass_storage: dict[str, Any]
) -> None:
    _store(hass_storage, _plan(home))
    reply = await _get(hass)
    assert reply == _expected(home)
    assert DOCUMENT_VERSION == 2
    # Nothing a device is known by, and no more of the plan than is named.
    sent = json.dumps(reply)
    for private in (MAC, SERIAL, "51.5", "private", "grass"):
        assert private not in sent


@pytest.mark.usefixtures("services")
async def test_one_floor(
    hass: HomeAssistant, home: dict[str, str], hass_storage: dict[str, Any]
) -> None:
    _store(hass_storage, _plan(home))
    # The plan's id and Home Assistant's both name it.
    for floor_id in ("first", "first_floor"):
        reply = await _get(hass, floor_id=floor_id)
        assert [f["id"] for f in reply["floors"]] == ["first"]
        assert [r["id"] for r in reply["rooms"]] == ["landing"]
        assert reply["openings"] == []
        assert [p["id"] for p in reply["placements"]] == ["placement-2"]
    with pytest.raises(ServiceValidationError, match="ground, first"):
        await _get(hass, floor_id="attic")


@pytest.mark.usefixtures("services")
async def test_no_plan_is_an_answer(hass: HomeAssistant) -> None:
    for data in ({}, {"floor_id": "attic"}):
        reply = await _get(hass, **data)
        assert reply["source"] == "none"
        assert reply["neonplan_problem"] is None
        assert (reply["north"], reply["north_assumed"]) == (None, False)
        for key in ("floors", "rooms", "openings", "placements"):
            assert reply[key] == []
        assert reply["stairs"] is None
        assert reply["schema_version"] == 2


@pytest.mark.usefixtures("services")
async def test_only_an_administrator_who_asks_gets_the_location(
    hass: HomeAssistant,
    home: dict[str, str],
    hass_storage: dict[str, Any],
    hass_admin_user: Any,
    hass_read_only_user: Any,
) -> None:
    _store(hass_storage, _plan(home))
    admin = hass_admin_user.id
    cases = [
        (admin, False, None, "not_requested"),
        (admin, True, GEO, "included"),
        # An automation, and a script it runs, have no user.
        (None, True, None, "no_user"),
        (hass_read_only_user.id, True, None, "not_admin"),
        ("a user since deleted", True, None, "no_user"),
    ]
    for user_id, asked, geo, status in cases:
        reply = await _get(hass, user_id, include_geo=asked)
        assert (reply["geo"], reply["geo_status"]) == (geo, status)
        assert ("51.5" in json.dumps(reply)) is (geo is not None)
    # A deactivated account is no administrator, owner or not.
    hass_admin_user.is_owner = True
    hass_admin_user.is_active = False
    assert (await _get(hass, admin, include_geo=True))["geo_status"] == "not_admin"


@pytest.mark.usefixtures("services")
async def test_a_plan_without_an_anchor_says_so(
    hass: HomeAssistant,
    home: dict[str, str],
    hass_storage: dict[str, Any],
    hass_admin_user: Any,
) -> None:
    plan = _plan(home)
    del plan["geo"]
    _store(hass_storage, plan)
    reply = await _get(hass, hass_admin_user.id, include_geo=True)
    assert (reply["geo"], reply["geo_status"]) == (None, "not_set")


def _neon(home: dict[str, str]) -> dict[str, Any]:
    """The same home drawn in NeonPlan, with what only NeonPlan keeps."""
    plan = copy.deepcopy(_plan(home))
    ground, upstairs = plan["floors"]
    ground["furniture"] = [
        {"id": "f_sofa", "type": "sofa", "x": 1, "z": 1, "name": "secret sofa"},
        {
            "id": "f_stairs",
            "type": "stairs",
            "x": 1.0,
            "z": 2.0,
            "rotation": 90,
            "w": 1.0,
            "d": 3.0,
            "h": 2.75,
        },
    ]
    ground["walls"] = [{"id": "w_1", "a": [0, 3], "b": [2, 3]}]
    ground["openings"].append(
        {
            "id": "o_partition",
            "room_id": "hall",
            "wall": "w_1",
            "edge": 0,
            "offset": 1.0,
            "width": 0.8,
            "type": "door",
        }
    )
    upstairs["furniture"] = [
        {"id": "f_u", "type": "stairs_u", "x": 1, "z": 1, "mount_y": -0.5}
    ]
    upstairs["placements"] = [
        {"entity_id": home["motion"], "x": 1, "z": 1, "y": None, "rotation": 0}
    ]
    plan["surroundings"] = dict(GEO)
    return {
        "version": 1,
        "minor_version": 2,
        "key": NEONPLAN.store_key,
        "data": {"revision": 7, "building": plan},
    }


@pytest.mark.usefixtures("services")
async def test_neonplans_plan_gives_the_same_document(
    hass: HomeAssistant,
    home: dict[str, str],
    neon_file: Path,
    hass_admin_user: Any,
) -> None:
    _ = await hass.async_add_executor_job(neon_file.write_text, json.dumps(_neon(home)))
    reply = await _get(hass, hass_admin_user.id, include_geo=True)
    assert set(reply) == set(_expected(home))
    assert (reply["source"], reply["revision"]) == ("neonplan", 7)
    # Its heights were drawn, not worked out.
    assert [f["elevation_assumed"] for f in reply["floors"]] == [False, False]
    assert reply["openings"][0]["vertical_assumed"] is False
    partition = reply["openings"][1]
    assert (partition["x"], partition["z"]) == (1.0, 3.0)
    assert partition["ends"] == [[0.6, 3.0], [1.4, 3.0]]
    assert partition["sides"][0] == partition["sides"][1]
    assert (partition["sill"], partition["vertical_assumed"]) == (None, False)
    straight, u_shaped = reply["stairs"]
    assert straight == {
        "id": "f_stairs",
        "floor_id": "ground",
        "shape": "straight",
        "x": 1.0,
        "z": 2.0,
        "y": 0.0,
        "rotation": 90.0,
        "width": 1.0,
        "depth": 3.0,
        "height": 2.75,
        # Turned a quarter: its 3 m run lies across the plan.
        "outline": [[2.5, 1.5], [2.5, 2.5], [-0.5, 2.5], [-0.5, 1.5]],
    }
    assert (u_shaped["shape"], u_shaped["y"], u_shaped["outline"]) == ("u", -0.5, None)
    (placed,) = [p for p in reply["placements"] if p["floor_id"] == "first"]
    assert placed["id"] == f"neonplan:first:{home['motion']}"
    # NeonPlan writes 0 for a device nobody turned.
    assert placed["rotation"] is None
    # Nothing else of NeonPlan's file, and never its location.
    assert (reply["geo"], reply["geo_status"]) == (None, "not_set")
    sent = json.dumps(reply)
    for private in ("51.5", "secret sofa", "floor_material", MAC, SERIAL):
        assert private not in sent


@pytest.mark.usefixtures("services")
@pytest.mark.parametrize("elevation", [None, 1e308, "2.8"])
async def test_an_elevation_neonplan_does_not_say_is_assumed(
    hass: HomeAssistant, home: dict[str, str], neon_file: Path, elevation: object
) -> None:
    stored = _neon(home)
    stored["data"]["building"]["floors"][1]["elevation"] = elevation
    _ = await hass.async_add_executor_job(neon_file.write_text, json.dumps(stored))
    floors = {f["id"]: f for f in (await _get(hass))["floors"]}
    assert floors["ground"]["elevation_assumed"] is False
    assert floors["first"]["elevation"] == 0.0
    assert floors["first"]["elevation_assumed"] is True


@pytest.mark.usefixtures("services")
@pytest.mark.parametrize(
    ("height", "given"), [(2.1, 2.1), (0, None), (-1, None), (1e308, None)]
)
async def test_an_openings_height_is_a_size(
    hass: HomeAssistant, hass_storage: dict[str, Any], height: float, given: object
) -> None:
    reply = await _floor_doc(
        hass,
        hass_storage,
        [_room("a", _square(0, 0, 4, 4))],
        _door(sill=0, height=height),
    )
    (opening,) = reply["openings"]
    assert (opening["sill"], opening["height"]) == (0, given)


@pytest.mark.usefixtures("services")
async def test_an_unusable_neonplan_file_is_named(
    hass: HomeAssistant,
    home: dict[str, str],
    hass_storage: dict[str, Any],
    neon_file: Path,
) -> None:
    _store(hass_storage, _plan(home))
    _ = await hass.async_add_executor_job(neon_file.write_text, "{not json")
    reply = await _get(hass)
    assert (reply["source"], reply["neonplan_problem"]) == ("aod", "malformed")


@pytest.mark.usefixtures("services")
async def test_what_the_plan_does_not_say_is_null(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    room = {"id": "r", "points": _square(0, 0, 2, 2)}
    openings = [
        {},
        {"id": "gone", "room_id": "no such room", "edge": 0, "offset": 1},
        {"id": "no_width", "room_id": "r", "edge": 0, "offset": 1},
        {"id": "no_wall", "room_id": "r", "wall": "w", "offset": 1, "width": 1},
        {"id": "bad_wall", "room_id": "r", "wall": "bad", "offset": 1, "width": 1},
    ]
    floor = {
        "id": "f",
        "rooms": [room],
        "openings": openings,
        "walls": [{"id": "bad", "a": [0, "x"], "b": [1, 1]}],
    }
    _store(hass_storage, {"floors": [floor]})
    reply = await _get(hass)
    assert (reply["north"], reply["north_assumed"]) == (0.0, True)
    for opening in reply["openings"]:
        assert (opening["x"], opening["ends"], opening["width"]) == (None, None, None)
        assert opening["vertical_assumed"] is False
    assert reply["openings"][1]["sides"][0] == {"room_id": None, "area_id": None}


@pytest.mark.usefixtures("services")
async def test_an_opening_past_its_walls_end_is_read_on_the_wall(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    door = {"id": "d", "room_id": "r", "edge": 0, "offset": 5, "width": 1}
    room = {"id": "r", "points": _square(0, 0, 2, 2)}
    _store(hass_storage, {"floors": [{"id": "f", "rooms": [room], "openings": [door]}]})
    (opening,) = (await _get(hass))["openings"]
    assert (opening["x"], opening["ends"]) == (1.5, [[1.0, 0.0], [2.0, 0.0]])


async def _client(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, hass_ws_client: Any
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
    return await hass_ws_client(hass)


async def test_the_command_gives_the_same_document(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    home: dict[str, str],
    hass_storage: dict[str, Any],
    neon_file: Path,
    hass_ws_client: Any,
    hass_admin_user: Any,
) -> None:
    _store(hass_storage, _plan(home))
    client = await _client(hass, coordinator, hass_ws_client)
    command = {"type": f"{DOMAIN}/floor_plan/get"}

    await client.send_json_auto_id(command)
    assert (await client.receive_json())["result"] == _expected(home)
    await client.send_json_auto_id({**command, "include_geo": True})
    assert (await client.receive_json())["result"]["geo"] == GEO
    await client.send_json_auto_id({**command, "floor_id": "attic"})
    assert (await client.receive_json())["error"]["code"] == "not_found"

    # Anyone signed in may read the plan; only an admin where the home is.
    hass_admin_user.groups = []
    await client.send_json_auto_id({**command, "include_geo": True})
    result = (await client.receive_json())["result"]
    assert (result["geo"], result["geo_status"]) == (None, "not_admin")
    assert result["rooms"] == _expected(home)["rooms"]

    unload(hass)
    await client.send_json_auto_id(command)
    assert (await client.receive_json())["error"]["code"] == "not_loaded"


@pytest.mark.usefixtures("services")
async def test_the_documented_script_lists_the_proxies(
    hass: HomeAssistant, home: dict[str, str], hass_storage: dict[str, Any]
) -> None:
    """The worked example in the docs, run as it is written there."""
    _store(hass_storage, _plan(home))
    (block,) = re.findall(
        r"```yaml\n(alias: List Bluetooth.*?)```",
        DOCS.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    config = {"script": {"list_bluetooth_proxies": yaml.safe_load(block)}}
    assert await async_setup_component(hass, "script", config)
    reply = await hass.services.async_call(
        "script", "list_bluetooth_proxies", blocking=True, return_response=True
    )
    assert reply == {
        "proxies": [
            {
                "name": "Hall proxy",
                "floor": "Ground floor",
                "area_id": "hall",
                "x": 0.1,
                "z": 0.5,
                "height_above_floor": 1.2,
                "height_above_ground": 1.2,
                "elevation_assumed": True,
            }
        ]
    }


async def _floor_doc(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    rooms: list[dict[str, Any]],
    *openings: dict[str, Any],
    settings: dict[str, Any] | None = None,
    **floor: Any,
) -> dict[str, Any]:
    """The document of a one-floor plan."""
    floor = {"id": "f", "rooms": rooms, "openings": list(openings), **floor}
    _store(hass_storage, {"floors": [floor], "settings": settings or {}})
    return await _get(hass)


def _room(room_id: str, points: list[Any], **more: Any) -> dict[str, Any]:
    return {"id": room_id, "area_id": room_id, "points": points, **more}


def _door(edge: int = 1, offset: float = 1, **more: Any) -> dict[str, Any]:
    return {
        "id": "d",
        "room_id": "a",
        "edge": edge,
        "offset": offset,
        "width": 0.8,
        "type": "door",
        **more,
    }


@pytest.mark.usefixtures("services")
async def test_what_an_openings_sensors_mean(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """NeonPlan's "none" is no entity, and its second leaf and cover are apart."""
    openings = [
        _door(id="none", contact="none", contact2="none", cover="none", leaves=2),
        _door(id="odd", contact="", contact2=7, cover=["cover.x"], leaves=2),
        _door(
            id="two",
            leaves=2,
            contact="binary_sensor.left",
            contact2="binary_sensor.right",
            contact_invert=True,
            cover="cover.blind",
        ),
        # A second contact left behind on a single leaf is no leaf's.
        _door(id="one", leaves=1, contact2="binary_sensor.right", contact_invert="yes"),
    ]
    reply = await _floor_doc(
        hass, hass_storage, [_room("a", _square(0, 0, 4, 4))], *openings
    )
    keys = (
        "contact_entity_id",
        "contact_inverted",
        "second_contact_entity_id",
        "cover_entity_id",
    )
    assert {o["id"]: tuple(o[k] for k in keys) for o in reply["openings"]} == {
        "none": (None, False, None, None),
        "odd": (None, False, None, None),
        "two": ("binary_sensor.left", True, "binary_sensor.right", "cover.blind"),
        "one": (None, False, None, None),
    }


@pytest.mark.usefixtures("services")
async def test_stairs_is_a_list_or_null_for_the_whole_plan(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    square = _square(0, 0, 2, 2)
    floors = [
        {"id": "drawn", "rooms": [_room("a", square)], "furniture": []},
        {"id": "bare", "rooms": [_room("b", square)]},
    ]
    _store(hass_storage, {"floors": floors})
    assert (await _get(hass, floor_id="bare"))["stairs"] == []


@pytest.mark.usefixtures("services")
async def test_stair_values_that_make_no_sense(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    stairs = {"type": "stairs", "x": 1, "z": 1, "rotation": -90}
    furniture = [
        {**stairs, "id": "negative", "w": -1, "d": 0, "h": -3},
        {**stairs, "id": "turned", "rotation": 450, "w": 1, "d": 3, "h": "tall"},
        {**stairs, "id": "far", "x": 1e308, "w": 1e308, "d": 1, "h": 1},
        {"type": "stairs", "id": "nowhere", "w": 1, "d": 3},
    ]
    reply = await _floor_doc(
        hass, hass_storage, [_room("a", _square(0, 0, 2, 2))], furniture=furniture
    )
    negative, turned = reply["stairs"]
    assert [negative[k] for k in ("width", "depth", "height", "outline")] == [None] * 4
    assert (negative["rotation"], turned["rotation"]) == (270.0, 90.0)
    assert turned["height"] is None
    assert turned["outline"] is not None


@pytest.mark.usefixtures("services")
async def test_a_neonplan_rotation_is_within_one_turn(
    hass: HomeAssistant, home: dict[str, str], neon_file: Path
) -> None:
    store = _neon(home)
    base = {"entity_id": home["motion"], "x": 1, "z": 1, "y": None}
    store["data"]["building"]["floors"][1]["placements"] = [
        {**base, "rotation": turn} for turn in (-90, 450, 360, -720)
    ]
    _ = await hass.async_add_executor_job(neon_file.write_text, json.dumps(store))
    reply = await _get(hass, floor_id="first")
    # A whole turn is the 0 NeonPlan writes for a device nobody turned.
    assert [p["rotation"] for p in reply["placements"]] == [270.0, 90.0, None, None]


@pytest.mark.usefixtures("services")
@pytest.mark.parametrize(
    "bad",
    [
        {"offset": 10**400},
        {"width": 10**400},
        {"wall": "w"},
    ],
)
async def test_a_number_too_big_for_a_float_is_unplaced(
    hass: HomeAssistant, hass_storage: dict[str, Any], bad: dict[str, Any]
) -> None:
    walls = [{"id": "w", "a": [10**400, 0], "b": [1, 1]}]
    reply = await _floor_doc(
        hass,
        hass_storage,
        [_room("a", _square(0, 0, 4, 4))],
        _door(**bad),
        walls=walls,
    )
    (door,) = reply["openings"]
    assert (door["x"], door["ends"], door["width"]) == (None, None, None)


@pytest.mark.usefixtures("services")
async def test_a_neonplan_file_nested_too_deep_is_malformed(
    hass: HomeAssistant, neon_file: Path
) -> None:
    _ = await hass.async_add_executor_job(neon_file.write_text, "[" * 100_000)
    assert (await _get(hass))["neonplan_problem"] == "malformed"


@pytest.mark.usefixtures("services")
async def test_a_placed_entity_is_named_with_its_device(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    device = _device(hass, "hue", "hall", name="Hall sensor")
    entity = er.async_get(hass).async_get_or_create(
        "binary_sensor",
        "hue",
        "hall-motion",
        device_id=device,
        has_entity_name=True,
        original_name="Motion",
    )
    plan = {"id": "p", "entity_id": entity.entity_id, "x": 1, "z": 1}
    room = _room("a", _square(0, 0, 4, 4))
    reply = await _floor_doc(hass, hass_storage, [room], placements=[plan])
    # Without a state yet, from the registries.
    assert reply["placements"][0]["name"] == "Hall sensor Motion"
    # With one, whatever Home Assistant shows.
    hass.states.async_set(entity.entity_id, "off", {"friendly_name": f"Shown {MAC}"})
    reply = await _get(hass)
    assert reply["placements"][0]["name"] == "Shown"


@pytest.mark.usefixtures("services")
async def test_disabled_is_not_orphaned_and_an_orphan_has_no_assumed_kind(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    device = _device(hass, "hue", "lamp", disabled_by=dr.DeviceEntryDisabler.USER)
    placements = [
        {"id": "off", "device_id": device, "x": 1, "z": 1},
        {"id": "gone", "device_id": "no such device", "x": 1, "z": 1},
    ]
    room = _room("a", _square(0, 0, 4, 4))
    reply = await _floor_doc(hass, hass_storage, [room], placements=placements)
    off, gone = reply["placements"]
    assert (off["disabled"], off["orphaned"]) == (True, False)
    assert (gone["disabled"], gone["orphaned"]) == (False, True)
    assert (gone["kind"], gone["kind_assumed"]) == (None, False)


@pytest.mark.usefixtures("services")
@pytest.mark.parametrize("turn", [1, -1])
async def test_a_room_drawn_either_way_round(
    hass: HomeAssistant, hass_storage: dict[str, Any], turn: int
) -> None:
    # A U whose slot is narrower than a wall is thick.
    slot = [[0, 0], [4, 0], [4, 4], [2.1, 4], [2.1, 2], [2, 2], [2, 4], [0, 4]]
    points = slot[::turn]
    edge = next(
        i
        for i, point in enumerate(points)
        if {point[0], points[(i + 1) % len(points)][0]} == {2}
    )
    reply = await _floor_doc(
        hass, hass_storage, [_room("a", points)], _door(edge, width=0.8)
    )
    assert reply["rooms"][0]["area_m2"] == 15.8
    # Its own other arm is not a room beyond the door.
    assert reply["openings"][0]["sides"][1] == {"room_id": None, "area_id": None}


@pytest.mark.usefixtures("services")
@pytest.mark.parametrize(
    ("thickness", "gap", "found"),
    [(0.12, 0.3, False), (0.4, 0.3, True), (0.12, 0.1, True)],
)
async def test_the_room_beyond_is_within_the_outside_walls_thickness(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    thickness: float,
    gap: float,
    found: bool,
) -> None:
    rooms = [_room("a", _square(0, 0, 2, 2)), _room("b", _square(2 + gap, 0, 2, 2))]
    reply = await _floor_doc(
        hass, hass_storage, rooms, _door(), settings={"wall_exterior": thickness}
    )
    assert (reply["openings"][0]["sides"][1]["room_id"] == "b") is found


@pytest.mark.usefixtures("services")
async def test_an_indoor_room_beyond_comes_before_a_garden(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    rooms = [
        _room("garden", _square(-5, -5, 20, 20), outdoor=True),
        _room("a", _square(0, 0, 2, 2)),
        _room("b", _square(2, 0, 2, 2)),
    ]
    reply = await _floor_doc(hass, hass_storage, rooms, _door(), _door(3, id="out"))
    assert [o["sides"][1]["room_id"] for o in reply["openings"]] == ["b", "garden"]


@pytest.mark.usefixtures("services")
async def test_openings_at_the_limits(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    # A wall on the slant: 0,0 to 4,3 is 5 m long.
    room = _room("a", [[0, 0], [4, 3], [0, 3]])
    reply = await _floor_doc(
        hass,
        hass_storage,
        [room],
        _door(0, 1.234, id="slant"),
        _door(0, id="wide", width=10),
        _door(0, id="nothing", width=0),
        _door(0, id="inside_out", width=-1),
        _door(0, id="odd", style=7, height=2),
    )
    slant, wide, nothing, inside_out, odd = reply["openings"]
    assert (slant["x"], slant["z"]) == (0.987, 0.74)
    assert slant["ends"] == [[0.667, 0.5], [1.307, 0.98]]
    assert (wide["width"], wide["ends"]) == (5.0, [[0.0, 0.0], [4.0, 3.0]])
    for bad in (nothing, inside_out):
        assert (bad["x"], bad["width"]) == (None, None)
    assert odd["style"] is None
    # A height without a sill is still one AOD filled in.
    assert (odd["sill"], odd["height"], odd["vertical_assumed"]) == (None, 2.0, True)


async def test_unloading_takes_the_action_away(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
    await async_setup_services(hass)
    assert hass.services.has_service(DOMAIN, "get_floor_plan")
    async_unload_services(hass)
    assert not hass.services.has_service(DOMAIN, "get_floor_plan")
