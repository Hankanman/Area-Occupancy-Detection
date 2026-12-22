"""The sketch's doors kept on the drawn plan as guesses (#1013)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.floor_plan import (
    PlanContext,
    apply_rects,
    empty_building,
    for_page,
    set_outline,
)
from custom_components.area_occupancy.data.plan_document import plan_document
from custom_components.area_occupancy.data.plan_links import neighbour_suggestions
from custom_components.area_occupancy.data.plan_openings import (
    assume_doors,
    decided_doors,
    remove_opening,
    set_opening,
)
from custom_components.area_occupancy.panel import async_register_panel
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.setup import async_setup_component

# Not anyone's home: a hall beside a lounge, a kitchen below the lounge, and
# a bedroom upstairs.
CONTEXT = PlanContext(
    {
        "hall": ("Hall", "down"),
        "lounge": ("Lounge", "down"),
        "kitchen": ("Kitchen", "down"),
        "bedroom": ("Bedroom", "up"),
    },
    {"down": ("Downstairs", 0), "up": ("Upstairs", 1)},
    "Home",
)
RECTS = {
    "lounge": [0, 0, 400, 300],
    "hall": [400, 0, 200, 300],
    "kitchen": [0, 300, 400, 300],
    "bedroom": [0, 0, 400, 300],
}


def door(a: str, b: str, x: float, z: float, width: float = 0.8) -> dict[str, Any]:
    return {"areas": [a, b], "x": x, "z": z, "width": width}


HALL_LOUNGE = door("hall", "lounge", 4.0, 1.5)
KITCHEN_LOUNGE = door("kitchen", "lounge", 2.0, 3.0)


def sketched() -> dict[str, Any]:
    return apply_rects(empty_building(), RECTS, [], CONTEXT)


def openings(building: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for f in building["floors"] for o in f["openings"]]


def assumed(*doors: dict[str, Any]) -> dict[str, Any]:
    return assume_doors(sketched(), list(doors))


def test_the_sketchs_doors_arrive_where_it_showed_them() -> None:
    building = assumed(HALL_LOUNGE, KITCHEN_LOUNGE)
    hall, kitchen = openings(building)
    # The hall's west wall runs from z 3 down to 0, the kitchen's north wall
    # from x 0: the middle stays where the sketch drew it.
    assert (hall["room_id"], hall["edge"], hall["offset"]) == ("hall", 3, 1.5)
    assert (kitchen["room_id"], kitchen["edge"], kitchen["offset"]) == (
        "kitchen",
        0,
        2.0,
    )
    for item, between in ((hall, ["hall", "lounge"]), (kitchen, ["kitchen", "lounge"])):
        assert item["assumed"] is True
        assert item["between"] == between
        assert (item["type"], item["width"], item.get("contact")) == ("door", 0.8, None)


@pytest.mark.parametrize(
    "bad",
    [
        door("hall", "lounge", 4.0, 1.5, 3.5),  # wider than its wall
        door("hall", "lounge", 5.0, 1.5),  # in no wall
        door("hall", "lounge", 6.0, 1.5),  # leads outside, not to the lounge
        door("hall", "kitchen", 4.0, 1.5),  # leads to another room
        door("hall", "bedroom", 4.0, 1.5),  # another floor
        door("hall", "cellar", 4.0, 1.5),  # no such room
        door("hall", "hall", 4.0, 1.5),
    ],
)
def test_a_door_that_does_not_fit_is_left_out(bad: dict[str, Any]) -> None:
    building = assume_doors(sketched(), [bad, KITCHEN_LOUNGE])
    assert [o["room_id"] for o in openings(building)] == ["kitchen"]


def test_two_doors_may_not_overlap() -> None:
    assert len(openings(assumed(HALL_LOUNGE, HALL_LOUNGE))) == 1


@pytest.mark.parametrize(
    ("room", "edge", "kind"), [("hall", 3, "door"), ("lounge", 1, "window")]
)
def test_none_is_assumed_where_the_plan_has_its_own(
    room: str, edge: int, kind: str
) -> None:
    given = {"room_id": room, "edge": edge, "offset": 0.4, "width": 0.6, "type": kind}
    building, _, problem = set_opening(sketched(), given)
    assert problem is None
    building = assume_doors(building, [HALL_LOUNGE])
    assert [o.get("assumed") for o in openings(building)] == [None]


@pytest.mark.parametrize("change", [{}, {"offset": 1.0}, {"contact": "cover.hatch"}])
def test_a_persons_change_makes_it_theirs(change: dict[str, Any]) -> None:
    building = assumed(HALL_LOUNGE)
    oid = openings(building)[0]["id"]
    building, opening, problem = set_opening(building, {"id": oid, **change})
    assert problem is None
    assert opening is not None
    assert "assumed" not in opening
    assert "between" not in opening
    assert decided_doors(building) == [["hall", "lounge"]]


def test_a_refused_change_leaves_it_a_guess() -> None:
    building = assumed(HALL_LOUNGE)
    oid = openings(building)[0]["id"]
    same, _, problem = set_opening(building, {"id": oid, "width": 9.0})
    assert problem
    assert openings(same)[0]["assumed"] is True
    assert decided_doors(same) == []


@pytest.mark.parametrize("keep_first", [False, True])
def test_a_deleted_one_never_comes_back(keep_first: bool) -> None:
    building = assumed(HALL_LOUNGE, KITCHEN_LOUNGE)
    oid = openings(building)[0]["id"]
    if keep_first:
        building, _, _ = set_opening(building, {"id": oid})
    building = remove_opening(building, oid)
    assert building is not None
    building = assume_doors(
        apply_rects(building, RECTS, [], CONTEXT), [HALL_LOUNGE, KITCHEN_LOUNGE]
    )
    assert [o["room_id"] for o in openings(building)] == ["kitchen"]


def test_deleting_a_door_nobody_assumed_is_as_before() -> None:
    building, opening, _ = set_opening(
        sketched(),
        {"room_id": "hall", "edge": 3, "offset": 1.5, "width": 0.8, "type": "door"},
    )
    assert opening is not None
    after = remove_opening(building, opening["id"])
    assert after is not None
    assert "decided_doors" not in after


def test_a_save_from_the_sketch_drops_the_guesses_only() -> None:
    building, _, _ = set_opening(
        assumed(HALL_LOUNGE),
        {"room_id": "kitchen", "edge": 0, "offset": 2, "width": 0.8, "type": "door"},
    )
    saved = apply_rects(building, RECTS, [], CONTEXT)
    assert [o["room_id"] for o in openings(saved)] == ["kitchen"]


def test_reshaping_a_room_keeps_it_a_guess() -> None:
    building, problem = set_outline(
        assumed(HALL_LOUNGE),
        "hall",
        [[4.0, 0.0], [7.0, 0.0], [7.0, 3.0], [4.0, 3.0]],
        False,
        CONTEXT,
    )
    assert problem is None
    assert openings(building)[0]["assumed"] is True


def test_guesses_say_nothing_about_neighbours() -> None:
    neighbours = {"hall": [], "lounge": ["kitchen"], "kitchen": []}
    # A guess between two that aren't neighbours suggests nothing, and doesn't
    # make the floor one whose missing doors are asked about.
    building = assumed(HALL_LOUNGE)
    assert neighbour_suggestions(building, neighbours) == []
    oid = openings(building)[0]["id"]
    real, _, _ = set_opening(building, {"id": oid})
    assert [s["kind"] for s in neighbour_suggestions(real, neighbours)] == ["add"]

    # Nor does a guess count as a room's inside door: the plan is unfinished.
    neighbours = {"hall": ["lounge"], "lounge": ["kitchen"], "kitchen": []}
    building, _, _ = set_opening(
        assumed(KITCHEN_LOUNGE),
        {"room_id": "hall", "edge": 3, "offset": 1.5, "width": 0.8, "type": "door"},
    )
    assert neighbour_suggestions(building, neighbours) == []
    oid = openings(building)[0]["id"]
    real, _, _ = set_opening(building, {"id": oid})
    assert neighbour_suggestions(real, neighbours) == []
    # With the kitchen's door left out, only a real door counts for it.
    neighbours["kitchen"] = ["hall"]
    assert neighbour_suggestions(building, neighbours) == []
    assert [s["kind"] for s in neighbour_suggestions(real, neighbours)] == ["no_door"]


def test_the_page_and_the_public_document_are_told() -> None:
    building = assumed(HALL_LOUNGE)
    page = for_page(building)["floors"][0]["openings"][0]
    assert page["assumed"] is True
    assert "between" not in page

    def said(plan: dict[str, Any]) -> bool:
        document = plan_document(plan, plan["floors"], [], source="aod")
        return document["openings"][0]["assumed"]

    assert said(building) is True
    real, _, _ = set_opening(building, {"id": page["id"]})
    assert said(real) is False


async def test_the_commands_carry_them_there_and_back(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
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
    mine = next(iter(coordinator.areas.values())).config.area_id
    assert mine

    async def call(command: str, **more: Any) -> dict[str, Any]:
        await client.send_json_auto_id(
            {"type": f"{DOMAIN}/floor_plan{command}", **more}
        )
        reply = await client.receive_json()
        assert reply["success"], reply
        return reply["result"]

    # A second room of an area AOD doesn't track, which the sketch leaves be.
    other = ar.async_get(hass).async_create("Boot room").id
    await call("/save_outline", area_id=other, points=[[4, 0], [6, 0], [6, 3], [4, 3]])
    rooms = {mine: [0, 0, 400, 300]}
    await call("/save", rooms=rooms, doors=[door(other, mine, 4.0, 1.5)])
    plan = await call("")
    [guess] = [o for f in plan["building"]["floors"] for o in f["openings"]]
    assert guess["assumed"] is True
    assert "decided_doors" not in plan

    await call("/delete_opening", opening_id=guess["id"])
    await call("/save", rooms=rooms, doors=[door(other, mine, 4.0, 1.5)])
    plan = await call("")
    assert plan["decided_doors"] == [sorted([mine, other])]
    assert [o for f in plan["building"]["floors"] for o in f["openings"]] == []
