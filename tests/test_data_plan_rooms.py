"""Tests for rooms of any area, of no area and outdoors on the plan (#932)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from custom_components.area_occupancy.data.floor_plan import (
    HOME_FLOOR_ID,
    PlanContext,
    apply_rects,
    clean_building,
    for_page,
    rects_of,
    remove_room,
    set_outline,
)
from custom_components.area_occupancy.data.neonplan import parse_neonplan
from custom_components.area_occupancy.data.plan_links import (
    door_links,
    neighbour_suggestions,
)

CONTEXT = PlanContext(
    areas={
        "lounge": ("Lounge", "ground"),
        "hall": ("Hallway", "ground"),
        "kitchen": ("Kitchen", "ground"),
        "garden": ("Garden", None),
    },
    floors={"ground": ("Ground Floor", 0), "cellar": ("Cellar", -1)},
    home_name="Our House",
)


def _square(x: float, z: float = 0, size: float = 3) -> list[list[float]]:
    return [[x, z], [x + size, z], [x + size, z + size], [x, z + size]]


def _door(oid: str, room_id: str, edge: int) -> dict[str, Any]:
    return {
        "id": oid,
        "room_id": room_id,
        "edge": edge,
        "offset": 1.5,
        "width": 0.8,
        "type": "door",
    }


def _rooms(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for f in plan["floors"] for r in f["rooms"]}


def _add(
    plan: dict[str, Any], area_id: str | None, x: float, **more: Any
) -> dict[str, Any]:
    out, problem = set_outline(plan, area_id, _square(x), False, CONTEXT, **more)
    assert problem is None
    return out


def test_a_room_of_no_area_goes_on_the_floor_named() -> None:
    plan = _add({}, None, 0, name="Cupboard", floor_id="ground")
    plan = _add(plan, None, 3, name="Cupboard", floor_id="cellar")
    plan = _add(plan, None, 6, name="Shed", floor_id=HOME_FLOOR_ID)

    assert [(f["id"], [r["id"] for r in f["rooms"]]) for f in plan["floors"]] == [
        ("cellar", ["room-2"]),
        ("ground", ["room"]),
        (HOME_FLOOR_ID, ["room-3"]),
    ]
    assert _rooms(plan)["room"] == {
        "id": "room",
        "name": "Cupboard",
        "area_id": None,
        "points": _square(0),
    }


@pytest.mark.parametrize(
    ("area_id", "more", "problem"),
    [
        (None, {"name": "Shed"}, "needs a name and floor"),
        (None, {"floor_id": "ground"}, "needs a name and floor"),
        (None, {"name": "Shed", "floor_id": "attic"}, "No such floor"),
        (None, {"room_id": "gone"}, "isn't on the plan"),
        ("hall", {"room_id": "lounge"}, "isn't that area's"),
        (None, {"room_id": "lounge", "floor_id": "cellar"}, "another floor"),
        (None, {"name": "Shed", "floor_id": "ground"}, "overlaps Lounge"),
    ],
)
def test_what_is_refused_changes_nothing(
    area_id: str | None, more: dict[str, Any], problem: str
) -> None:
    plan = _add({}, "lounge", 0)
    before = copy.deepcopy(plan)

    after, said = set_outline(plan, area_id, _square(1), False, CONTEXT, **more)

    assert said is not None
    assert problem in said
    assert after == plan == before


def test_one_room_of_an_areas_two_is_changed_by_its_id() -> None:
    plan = clean_building(
        {
            "floors": [
                {
                    "id": "ground",
                    "rooms": [
                        {"id": "a", "area_id": "hall", "points": _square(0)},
                        {"id": "b", "area_id": "hall", "points": _square(3)},
                    ],
                }
            ]
        }
    )
    before = copy.deepcopy(plan)

    by_room, problem = set_outline(
        plan, None, _square(8), False, CONTEXT, room_id="b", name="Landing"
    )
    assert problem is None
    by_area = _add(plan, "hall", 12)

    assert plan == before
    assert _rooms(by_room)["a"]["points"] == _square(0)
    assert _rooms(by_room)["b"] == {
        "id": "b",
        "name": "Landing",
        "area_id": "hall",
        "points": _square(8),
    }
    assert _rooms(by_area)["a"]["points"] == _square(12)
    assert _rooms(by_area)["b"]["points"] == _square(3)


def test_outdoor_is_kept_until_cleared_and_reaches_the_page() -> None:
    plan = _add({}, "garden", 0, floor_id="ground", outdoor=True)
    assert _rooms(plan)["garden"]["outdoor"] is True

    # Not said: as it was, through a reshape, the old editor and another room.
    plan = _add(plan, "garden", 1)
    plan = apply_rects(plan, {}, [], CONTEXT)
    plan = _add(plan, "lounge", 9)
    assert _rooms(plan)["garden"]["outdoor"] is True
    assert for_page(plan)["floors"][0]["rooms"][0]["outdoor"] is True

    plan = _add(plan, "garden", 1, outdoor=False)
    assert "outdoor" not in _rooms(plan)["garden"]
    junk = clean_building(
        {
            "floors": [
                {
                    "id": "g",
                    "rooms": [{"id": "r", "points": _square(0), "outdoor": "no"}],
                }
            ]
        }
    )
    assert "outdoor" not in _rooms(junk)["r"]


def test_the_old_editor_never_drops_or_moves_the_new_kinds_of_room() -> None:
    plan = _add({}, "lounge", 0)
    plan = _add(plan, "hall", 3)
    plan = _add(plan, "garden", 6, floor_id="ground", outdoor=True)
    plan = _add(plan, None, 9, name="Cupboard", floor_id="ground")
    before = copy.deepcopy(plan)
    # AOD tracks the lounge and the garden.
    aod = {"lounge", "garden"}

    reset = apply_rects(plan, {}, [], CONTEXT, aod)
    saved = apply_rects(
        plan,
        {"lounge": [0, 500, 300, 300], "garden": [0, 0, 100, 100], "hall": [0] * 4},
        [],
        CONTEXT,
        aod,
    )

    assert plan == before
    kept = {k: v for k, v in _rooms(before).items() if k != "lounge"}
    assert _rooms(reset) == kept
    assert {k: v for k, v in _rooms(saved).items() if k != "lounge"} == kept
    assert rects_of(plan)[0].keys() == {"lounge", "hall"}


def test_a_removed_room_takes_its_openings_and_leaves_devices() -> None:
    plan = _add({}, "lounge", 0)
    plan = _add(plan, "hall", 3)
    floor = plan["floors"][0]
    floor["openings"] = [_door("d1", "hall", 0), _door("d2", "lounge", 1)]
    floor["placements"] = [{"entity_id": "sensor.x", "x": 4, "z": 1}]
    before = copy.deepcopy(plan)

    removed = remove_room(plan, "hall")
    assert removed is not None
    after, room, gone = removed

    assert plan == before
    assert room["id"] == "hall"
    assert gone == [_door("d1", "hall", 0)]
    assert list(_rooms(after)) == ["lounge"]
    assert after["floors"][0]["openings"] == [_door("d2", "lounge", 1)]
    assert after["floors"][0]["placements"] == floor["placements"]
    assert remove_room(after, "hall") is None

    # The floor stays for its devices; without any, an empty floor goes.
    last = remove_room(after, "lounge")
    assert last is not None
    assert [len(f["placements"]) for f in last[0]["floors"]] == [1]
    bare = remove_room(_add({}, "lounge", 0), "lounge")
    assert bare is not None
    assert bare[0]["floors"] == []


def test_an_outbuilding_is_rooms_apart_on_the_same_floor() -> None:
    plan = _add({}, "lounge", 0)
    plan = _add(plan, None, 500, name="Garage", floor_id="ground")
    plan = _add(plan, None, 503, name="Garage store", floor_id="ground")

    (floor,) = plan["floors"]
    assert [r["name"] for r in floor["rooms"]] == ["Lounge", "Garage", "Garage store"]


def test_a_door_through_an_untracked_room_joins_no_aod_areas() -> None:
    plan = _add({}, "lounge", 0)
    plan = _add(plan, "hall", 3)
    plan = _add(plan, "kitchen", 6)
    # Lounge to hallway, hallway on to the kitchen.
    plan["floors"][0]["openings"] = [_door("d1", "lounge", 1), _door("d2", "hall", 1)]
    aod: dict[str, list[str]] = {"lounge": [], "kitchen": []}

    assert [link.areas for link in door_links(plan)] == [
        ("hall", "kitchen"),
        ("hall", "lounge"),
    ]
    assert neighbour_suggestions(plan, aod) == []
    # As neighbours they aren't questioned either: the floor has no door
    # between two AOD areas.
    assert neighbour_suggestions(plan, {"lounge": ["kitchen"], "kitchen": []}) == []


def _zone(zone_id: str, kind: str, area_id: str | None, **more: Any) -> dict[str, Any]:
    return {
        "id": zone_id,
        "type": kind,
        "area_id": area_id,
        "points": [[-5, -5], [20, -5], [20, 20], [-5, 20]],
        **more,
    }


def test_neonplans_outdoor_areas_are_outdoor_rooms() -> None:
    floor = {
        "id": "ground",
        "rooms": [
            {"id": "lounge", "area_id": "lounge", "points": _square(0)},
            {"id": "hall", "area_id": "hall", "points": _square(3.2)},
        ],
        "openings": [_door("d1", "lounge", 1)],
        "outdoor": [
            _zone("lawn", "lawn", "garden", name="Back garden"),
            _zone("path", "path", "drive", name=None),
            _zone("hedge", "hedge", "garden"),
            _zone("bed", "bed", None),
            # An id a room already has would hide the room.
            _zone("hall", "lawn", "garden"),
        ],
    }
    raw = {"version": 1, "data": {"building": {"version": 1, "floors": [floor]}}}
    before = copy.deepcopy(raw)

    building = parse_neonplan(raw).building

    assert raw == before
    assert building is not None
    rooms = building["floors"][0]["rooms"]
    # Under the house, so drawn first.
    assert [(r["id"], r["name"], r.get("outdoor")) for r in rooms] == [
        ("lawn", "Back garden", True),
        ("path", "Path", True),
        ("lounge", "lounge", None),
        ("hall", "hall", None),
    ]
    # The garden under the house isn't what an inside door leads to.
    assert [link.areas for link in door_links(building)] == [("hall", "lounge")]
    # A door out of the house does lead to it.
    floor["openings"] = [_door("d2", "lounge", 0)]
    building = parse_neonplan(raw).building
    assert building is not None
    assert [link.areas for link in door_links(building)] == [("garden", "lounge")]

    # A plan of nothing but garden doesn't hide AOD's own.
    floor["rooms"] = []
    assert parse_neonplan(raw).reason == "empty"
