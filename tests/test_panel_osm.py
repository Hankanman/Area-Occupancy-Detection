"""The OpenStreetMap commands, end to end (#948).

The home here is in open sea.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import random
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.floor_plan.building import clean_building
from custom_components.area_occupancy.floor_plan.osm_geometry import Frame, turn
from custom_components.area_occupancy.floor_plan.osm_outline import (
    move_outline_in,
    outline_from_corners,
    remove_outline_from,
    set_outline_from,
)
from custom_components.area_occupancy.integrations.external_plan import (
    NEONPLAN,
    ExternalPlan,
)
from custom_components.area_occupancy.panel.page import async_register_panel
from homeassistant.components.met.const import (
    DEFAULT_HOME_LATITUDE,
    DEFAULT_HOME_LONGITUDE,
)
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

from .loaded import load, unload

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
    load(hass, coordinator)
    hass.config.latitude, hass.config.longitude = LAT, LON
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
    commands: list[tuple[str, dict[str, Any]]] = [
        (SAVE, HOUSE),
        (REMOVE, {}),
        (f"{DOMAIN}/floor_plan/osm_move", {"points": [], "dx": 1, "dz": 1}),
    ]
    for type_, more in commands:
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
        "custom_components.area_occupancy.panel.floor_plan.external_plan",
        AsyncMock(return_value=ExternalPlan(NEONPLAN, {"floors": []})),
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


MOVE = f"{DOMAIN}/floor_plan/osm_move"


def _earth(plan: dict[str, Any], point: list[float]) -> tuple[float, float]:
    """Where a corner of the plan is, as (latitude, longitude)."""
    ((east, north),) = turn([(point[0], point[1])], plan["osm_outline"]["north"])
    return Frame(plan["geo"]["lat"], plan["geo"]["lon"]).to_degrees(east, north)


@pytest.mark.parametrize(
    "home", [(LAT, LON), (0.0, 179.99999), (71.5, -40.0), (-55.0, -179.99999)]
)
def test_a_moved_and_turned_corner_stays_where_it_is_on_earth(
    home: tuple[float, float],
) -> None:
    rng = random.Random(948)
    found = outline_from_corners(
        *home, [[0, 0], [9, 0], [9, 4], [5, 4], [5, 7.001], [0, 7.001]], False
    )
    assert found is not None
    plan = set_outline_from(clean_building({}), found)
    was = [_earth(plan, p) for p in plan["osm_outline"]["points"]]
    north, turns_made = plan["settings"]["north"], 0
    for _ in range(60):
        k = rng.randrange(4)
        turns_made += k
        plan = move_outline_in(
            plan,
            plan["osm_outline"]["points"],
            rng.uniform(-30, 30),
            rng.uniform(-30, 30),
            k,
        )
        frame = Frame(*home)
        for point, place in zip(plan["osm_outline"]["points"], was, strict=True):
            now = frame.to_metres(*_earth(plan, point))
            assert math.dist(now, frame.to_metres(*place)) < 0.05
        assert plan["settings"]["north"] == plan["osm_outline"]["north"]
        expected = (north + 90 * turns_made) % 360
        assert (plan["settings"]["north"] - expected + 180) % 360 - 180 == (
            pytest.approx(0, abs=1e-6)
        )


@pytest.mark.parametrize(("w", "d"), [(8, 5.001), (8.001, 5), (8.001, 5.001), (8, 5)])
def test_a_quarter_turn_is_about_the_middle_and_turns_never_creep(
    w: float, d: float
) -> None:
    found = outline_from_corners(LAT, LON, [[0, 0], [w, 0], [w, d], [0, d]], False)
    assert found is not None
    plan = set_outline_from(clean_building({}), found)
    was = plan["osm_outline"]["points"]
    once = move_outline_in(plan, was, 0, 0, 1)["osm_outline"]["points"]
    xs, zs = [p[0] for p in once], [p[1] for p in once]
    assert max(xs) - min(xs) == pytest.approx(d)
    assert max(zs) - min(zs) == pytest.approx(w)
    assert (max(xs) + min(xs)) / 2 == pytest.approx(
        (max(p[0] for p in was) + min(p[0] for p in was)) / 2, abs=0.0011
    )
    # Clockwise on the page: the top left corner goes to the top right.
    at = was.index(min(was))
    assert once[at] == [max(xs), min(zs)]
    for _ in range(40):
        plan = move_outline_in(plan, plan["osm_outline"]["points"], 0, 0, 1)
    assert plan["osm_outline"]["points"] == was
    # Two at once is the same as one and one.
    twice = move_outline_in(plan, was, 0, 0, 2)["osm_outline"]["points"]
    for _ in range(2):
        plan = move_outline_in(plan, plan["osm_outline"]["points"], 0, 0, 1)
    assert plan["osm_outline"]["points"] == twice


def test_remove_after_a_turn_restores_the_north_before() -> None:
    found = outline_from_corners(LAT, LON, HOUSE["corners"], False)
    assert found is not None
    plan = set_outline_from(clean_building({"settings": {"north": 33}}), found)
    plan = move_outline_in(plan, plan["osm_outline"]["points"], 1, 1, 3)
    assert plan["settings"]["north"] == (found.north + 270) % 360
    removed = remove_outline_from(plan)
    assert removed is not None
    assert removed["settings"]["north"] == 33
    # A north set by hand since is left alone, by a turn and by Remove.
    plan["settings"]["north"] = 12.0
    turned = move_outline_in(plan, plan["osm_outline"]["points"], 0, 0, 1)
    assert turned["settings"]["north"] == 12
    removed = remove_outline_from(turned)
    assert removed is not None
    assert removed["settings"]["north"] == 12


async def test_move(send: Any) -> None:
    assert (await send(MOVE, points=[], dx=1, dz=1))["error"]["code"] == "not_found"
    await send(SAVE, **HOUSE)
    start = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    points = start["osm_outline"]["points"]
    reply = await send(MOVE, points=points, dx=1.25, dz=-0.5)
    moved = [[x + 1.25, z - 0.5] for x, z in points]
    assert reply["result"]["outline"]["points"] == moved
    assert reply["result"]["outline"]["attribution"]
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert building["osm_outline"]["points"] == moved
    assert [f["rooms"] for f in building["floors"]] == [
        f["rooms"] for f in start["floors"]
    ]
    # Another admin's copy is out of date.
    assert (await send(MOVE, points=points, dx=1, dz=0))["error"]["code"] == "conflict"
    for bad in (
        {"dx": "1", "dz": 0},
        {"dx": 1},
        {"dx": 1e12, "dz": 0},
        {"dx": True, "dz": 0},
        {"dx": 0, "dz": 0, "turns": 4},
        {"dx": 0, "dz": 0, "turns": -1},
        {"dx": 0, "dz": 0, "turns": 1.0},
        {"dx": 0, "dz": 0, "turns": True},
        {"dx": 0, "dz": 0, "secret": LAT},
    ):
        reply = await send(MOVE, points=moved, **bad)
        assert reply["error"]["code"] == "invalid_format", bad
        assert str(LAT) not in reply["error"]["message"]
    reply = await send(MOVE, points=moved, dx=1500, dz=0)
    assert reply["error"]["code"] == "invalid_outline"
    for junk in (None, "x", [[1]], [["a", 0]], [[0, 0]] * 1000):
        assert (await send(MOVE, points=junk, dx=1, dz=0))["error"][
            "code"
        ] == "conflict"
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert building["osm_outline"]["points"] == moved
    with _neonplan():
        reply = await send(MOVE, points=moved, dx=1, dz=0)
    assert reply["error"]["code"] == "read_only"


def test_the_page_knows_a_home_nobody_set() -> None:
    page = (
        Path(__file__)
        .parents[1]
        .joinpath("custom_components/area_occupancy/frontend/panel/floor-plan-osm.js")
    )
    factory = f"[{DEFAULT_HOME_LATITUDE}, {DEFAULT_HOME_LONGITUDE}]"
    assert f"FACTORY_HOME = {factory};" in page.read_text()


async def test_nothing_changes_while_the_integration_isnt_loaded(
    hass: HomeAssistant, send: Any
) -> None:
    unload(hass)
    for type_, more in ((SAVE, HOUSE), (REMOVE, {})):
        assert (await send(type_, **more))["error"]["code"] == "not_loaded"
