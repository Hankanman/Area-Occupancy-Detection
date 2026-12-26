"""Doors and windows on the floor plan's walls (#933)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from custom_components.area_occupancy.floor_plan.building import (
    PlanContext,
    apply_rects,
    clean_building,
    set_outline,
)
from custom_components.area_occupancy.floor_plan.links import door_links
from custom_components.area_occupancy.floor_plan.openings import (
    remove_opening,
    set_opening,
)

CONTEXT = PlanContext(
    areas={"lounge": ("Lounge", "ground"), "hall": ("Hall", "ground")},
    floors={"ground": ("Ground Floor", 0)},
    home_name="Home",
)
DOOR = {"room_id": "lounge", "edge": 1, "offset": 1.5, "width": 0.8, "type": "door"}


def home() -> dict[str, Any]:
    """A 4 x 3 m lounge, and a 2 x 3 m hall sharing its right-hand wall."""
    return apply_rects(
        clean_building({}),
        {"lounge": [0, 0, 400, 300], "hall": [400, 0, 200, 300]},
        [],
        CONTEXT,
    )


def placed(building: dict[str, Any], **fields: Any) -> dict[str, Any]:
    plan, opening, problem = set_opening(building, {**DOOR, **fields})
    assert (problem, opening is not None) == (None, True)
    return plan


def openings(building: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for f in building["floors"] for o in f["openings"]]


def test_a_door_is_placed_changed_and_removed() -> None:
    before = home()
    untouched = copy.deepcopy(before)
    plan, door, problem = set_opening(before, {**DOOR, "contact": "binary_sensor.d"})
    assert problem is None
    assert before == untouched
    # NeonPlan's format needs its height too.
    assert door == {
        **DOOR,
        "id": "opening-1",
        "contact": "binary_sensor.d",
        "sill": 0.0,
        "height": 2.0,
    }
    # It joins the two areas, like a door drawn in NeonPlan.
    assert [link.areas for link in door_links(plan)] == [("hall", "lounge")]
    # Moved past the end of its wall: kept wholly on it, its sensor too.
    plan = placed(plan, id="opening-1", offset=9.0)
    (door,) = openings(plan)
    assert (door["offset"], door["contact"]) == (2.6, "binary_sensor.d")
    # Now a window: at a window's height, and joining nothing.
    plan = placed(plan, id="opening-1", type="window")
    assert (openings(plan)[0]["sill"], door_links(plan)) == (0.9, [])
    assert remove_opening(plan, "no_such") is None
    gone = remove_opening(plan, "opening-1")
    assert gone is not None
    assert openings(gone) == []


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"room_id": "attic"}, "That room isn't on the plan"),
        ({"edge": 4}, "That wall isn't on the plan any more"),
        ({"id": "gone"}, "That door or window isn't on the plan any more"),
        ({"width": 0.2}, "It must be at least 30 cm wide"),
        ({"width": 3.2}, "Its wall is only 3.00 m long"),
        ({"offset": 2.0}, "It overlaps a door on the same wall"),
        # The hall's side of the same wall runs the other way: 3 - 1.5.
        (
            {"room_id": "hall", "edge": 3, "offset": 1.5, "type": "window"},
            "It overlaps a door on the same wall",
        ),
    ],
)
def test_an_opening_that_does_not_fit_is_refused(
    fields: dict[str, Any], problem: str
) -> None:
    plan = placed(home())
    assert set_opening(plan, {**DOOR, **fields}) == (plan, None, problem)


def test_openings_may_touch_or_be_on_other_walls() -> None:
    plan = placed(home())
    plan = placed(plan, offset=2.3)  # edge to edge with the first
    plan = placed(plan, room_id="hall", edge=3, offset=2.6)  # the shared wall's top
    plan = placed(plan, edge=3)  # the lounge's far wall
    plan = placed(plan, room_id="hall", edge=1)  # the hall's far wall
    assert [o["id"] for o in openings(plan)] == [f"opening-{n}" for n in range(1, 6)]


def test_moving_an_opening_to_another_floor_leaves_one() -> None:
    building = home()
    upstairs = {
        "id": "up",
        "ha_floor": None,
        "elevation": 2.5,
        "rooms": [{"id": "loft", "points": [[0, 0], [3, 0], [3, 3], [0, 3]]}],
    }
    building = clean_building({**building, "floors": [*building["floors"], upstairs]})
    plan = placed(placed(building), id="opening-1", room_id="loft")
    assert [len(f["openings"]) for f in plan["floors"]] == [0, 1]


def reshaped(plan: dict[str, Any], points: list[list[float]]) -> dict[str, Any]:
    # Clear of the hall, which isn't what's being tested.
    plan = copy.deepcopy(plan)
    for floor in plan["floors"]:
        floor["rooms"] = [r for r in floor["rooms"] if r["id"] == "lounge"]
    plan, problem = set_outline(plan, "lounge", points, False, CONTEXT)
    assert problem is None
    return plan


@pytest.mark.parametrize(
    ("points", "edge", "offset"),
    [
        # The wall moved out: same wall, same place along it.
        ([[0, 0], [5, 0], [5, 3], [0, 3]], 1, 1.5),
        # Its start corner moved up a metre: the door stays where it was.
        ([[0, -1], [4, -1], [4, 3], [0, 3]], 1, 2.5),
        # A corner added on an earlier wall: the door's wall is now the third.
        ([[0, 0], [2, 0], [4, 0], [4, 3], [0, 3]], 2, 1.5),
        # A corner added on its own wall: the part the door is in.
        ([[0, 0], [4, 0], [4, 1], [4, 3], [0, 3]], 2, 0.5),
        # The middle of its wall pulled out 2 m: it goes with the wall, not
        # to the nearer stubs left either side.
        (
            [[0, 0], [4, 0], [4, 1], [6, 1], [6, 2], [4, 2], [4, 3], [0, 3]],
            3,
            0.5,
        ),
        # Drawn the other way round: still the right-hand wall.
        ([[0, 3], [4, 3], [4, 0], [0, 0]], 1, 1.5),
        # Moved whole.
        ([[7, 7], [11, 7], [11, 10], [7, 10]], 1, 1.5),
        # A wall now too short for the door: kept, in its middle.
        ([[0, 0], [4, 0], [4, 0.5], [0, 0.5]], 1, 0.25),
    ],
)
def test_a_reshaped_room_keeps_its_door(
    points: list[list[float]], edge: int, offset: float
) -> None:
    plan = reshaped(placed(home(), contact="cover.d"), points)
    (door,) = openings(plan)
    assert (door["edge"], door["offset"]) == (edge, offset)
    assert (door["width"], door["contact"]) == (0.8, "cover.d")


def test_an_outline_listed_from_another_corner_keeps_its_doors() -> None:
    ell: list[list[float]] = [[0, 0], [4, 0], [4, 2], [2, 2], [2, 4], [0, 4]]
    plan = placed(reshaped(home(), ell), offset=1.0)
    (door,) = openings(reshaped(plan, [*ell[2:], *ell[:2]]))
    assert (door["edge"], door["offset"]) == (5, 1.0)


def test_a_corner_swapped_for_one_on_its_wall_leaves_the_door_there() -> None:
    drawn: list[list[float]] = [[0, 0], [4, 0], [4, 3], [3, 3], [0, 3]]
    plan = placed(reshaped(home(), drawn))
    # As many corners as before, but its wall's old number is now a stub.
    points: list[list[float]] = [[0, 0], [4, 0], [4, 0.75], [4, 3], [0, 3]]
    (door,) = openings(reshaped(plan, points))
    assert (door["edge"], door["offset"]) == (2, 0.75)


def test_a_room_moved_along_its_doors_wall_takes_the_door() -> None:
    # The sketch editor lists the corners in its own order, too.
    drawn: list[list[float]] = [[4, 0], [4, 3], [0, 3], [0, 0]]
    plan = placed(reshaped(home(), drawn), edge=3, offset=1.0)
    plan = apply_rects(plan, {"lounge": [50, 0, 400, 300]}, [], CONTEXT)
    (door,) = openings(plan)
    # The top wall, a metre from its left end as before.
    assert (door["edge"], door["offset"]) == (0, 1.0)


def test_a_door_left_where_it_does_not_fit_can_still_be_given_a_sensor() -> None:
    narrow = reshaped(placed(home()), [[0, 0], [4, 0], [4, 0.5], [0, 0.5]])
    plan = placed(placed(home(), edge=0, offset=0.5), edge=0, offset=3.5)
    crowded = reshaped(plan, [[0, 0], [1, 0], [1, 3], [0, 3]])
    for building, at in ((narrow, 0.25), (crowded, 0.5)):
        change = {"id": "opening-1", "contact": "cover.d"}
        _, door, problem = set_opening(building, change)
        assert (problem, door and door["contact"]) == (None, "cover.d")
        # Moving it is still checked.
        assert set_opening(building, {**change, "offset": at + 0.01})[2] is not None


def test_doors_of_an_area_taken_off_the_plan_come_back_with_it() -> None:
    # A room is named after its area, so this is the same room again.
    plan = apply_rects(placed(home()), {"hall": [400, 0, 200, 300]}, [], CONTEXT)
    assert len(openings(plan)) == 1
    plan = apply_rects(plan, {"lounge": [0, 0, 400, 300]}, [], CONTEXT)
    assert [(o["room_id"], o["edge"]) for o in openings(plan)] == [("lounge", 1)]


@pytest.mark.parametrize(
    ("gap", "edge", "offset", "clashes"),
    [
        (0, 3, 2.6, True),
        # A wall's thickness between the rooms is still one wall.
        (20, 3, 2.6, True),
        # Further apart, they are two walls.
        (100, 3, 2.6, False),
        # Round the corner from it, however near.
        (0, 0, 0.15, False),
        # The far side of the hall, level with it and no further than a wall.
        (0, 1, 0.4, False),
    ],
)
def test_only_doors_in_the_same_wall_clash(
    gap: int, edge: int, offset: float, clashes: bool
) -> None:
    building = apply_rects(
        clean_building({"settings": {"wall_exterior": 0.3}}),
        {"lounge": [0, 0, 400, 300], "hall": [400 + gap, 0, 30, 300]},
        [],
        CONTEXT,
    )
    hall = {"room_id": "hall", "edge": edge, "offset": offset, "width": 0.3}
    lounge = {**DOOR, "offset": 0.4}
    # Whichever is placed first.
    for first, second in ((hall, lounge), (lounge, {**DOOR, **hall})):
        problem = set_opening(placed(building, **first), second)[2]
        assert (problem is not None) is clashes


def test_a_wall_shrunk_and_grown_back_has_its_whole_door_on_it() -> None:
    plan = reshaped(placed(home()), [[0, 0], [4, 0], [4, 0.5], [0, 0.5]])
    (door,) = openings(reshaped(plan, [[0, 0], [4, 0], [4, 3], [0, 3]]))
    assert (door["offset"], door["width"]) == (0.4, 0.8)


def test_a_change_may_give_only_what_changes_but_a_new_one_needs_it_all() -> None:
    plan = placed(home())
    _, door, problem = set_opening(plan, {"id": "opening-1", "contact": "cover.d"})
    assert problem is None
    assert door == {**openings(plan)[0], "contact": "cover.d"}
    for field in DOOR:
        given = {k: v for k, v in DOOR.items() if k != field}
        assert set_opening(home(), given)[2] is not None


def test_the_sketch_editor_carries_doors_and_leaves_other_rooms_be() -> None:
    plan = placed(home())
    plan = placed(plan, room_id="hall", edge=1, offset=1.0)
    # The rectangle editor widens the lounge and moves the hall along.
    plan = apply_rects(
        plan,
        {"lounge": [0, 0, 500, 400], "hall": [500, 0, 200, 300]},
        [],
        CONTEXT,
    )
    assert [(o["room_id"], o["edge"], o["offset"]) for o in openings(plan)] == [
        ("lounge", 1, 1.5),
        ("hall", 1, 1.0),
    ]


def test_openings_it_cannot_place_are_left_as_they_are() -> None:
    building = home()
    odd: list[Any] = [
        "not an opening",
        {"id": "free", "room_id": "lounge", "wall": "w1", "edge": 0, "offset": 1},
        {"id": "lost", "room_id": "lounge", "edge": 9, "offset": 1, "width": 1},
    ]
    building["floors"][0]["openings"] = list(odd)
    plan = reshaped(building, [[0, 0], [5, 0], [5, 3], [0, 3]])
    assert plan["floors"][0]["openings"] == odd
    # Nor are they in a new door's way.
    assert len(openings(placed(building))) == 4
