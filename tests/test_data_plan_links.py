"""Neighbours from the floor plan's doors (floor_plan/links.py, #934)."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.area_occupancy.floor_plan.building import clean_building
from custom_components.area_occupancy.floor_plan.links import (
    DISMISSED_KEY,
    SUGGESTION_KEY,
    DismissedFull,
    Link,
    dismissed,
    door_links,
    neighbour_suggestions,
    suggestion_key,
    with_dismissed,
)


def rect(x1: float, z1: float, x2: float, z2: float) -> list[list[float]]:
    return [[x1, z1], [x2, z1], [x2, z2], [x1, z2]]


def door(oid: str, room: str, edge: int, offset: float, **extra: Any) -> dict[str, Any]:
    return {
        "id": oid,
        "room_id": room,
        "edge": edge,
        "offset": offset,
        "width": 0.8,
        "type": "door",
        **extra,
    }


def plan(**floors: tuple[list[dict[str, Any]], list[dict[str, Any]]]) -> dict[str, Any]:
    """A plan of floors, each ``(rooms, openings)``; walls 0.1 m inside, 0.3 m out.

    Not anyone's home.
    """
    return clean_building(
        {
            "version": 1,
            "settings": {"wall_exterior": 0.3},
            "floors": [
                {
                    "id": fid,
                    "name": fid,
                    "elevation": i * 2.6,
                    "rooms": rooms,
                    "openings": openings,
                }
                for i, (fid, (rooms, openings)) in enumerate(floors.items())
            ],
        }
    )


# Ground floor, left to right: kitchen | hall | lounge, 0.1 m walls between,
# and a pantry (no area) under the kitchen.
GROUND_ROOMS = [
    {
        "id": "r_kitchen",
        "name": "Kitchen",
        "area_id": "kitchen",
        "points": rect(0, 0, 4, 3),
    },
    {"id": "r_hall", "name": "Hall", "area_id": "hall", "points": rect(4.1, 0, 6, 3)},
    {
        "id": "r_lounge",
        "name": "Lounge",
        "area_id": "lounge",
        "points": rect(6.1, 0, 10, 3),
    },
    {"id": "r_pantry", "name": "Pantry", "area_id": None, "points": rect(0, 3.1, 4, 5)},
]

# A den (no area) under the lounge, and the door to it.
DEN = {"id": "r_den", "name": "Den", "area_id": None, "points": rect(6.1, 3.1, 10, 5)}
DEN_DOOR = door("d_den", "r_lounge", 2, 1.5)


def test_a_door_joins_the_rooms_either_side_of_its_wall() -> None:
    building = plan(
        ground=(
            GROUND_ROOMS,
            [
                # Kitchen's right edge (1) into the hall.
                door("d1", "r_kitchen", 1, 1.5),
                # Hall's right edge into the lounge, as two doors.
                door("d2", "r_hall", 1, 0.8),
                door("d3", "r_lounge", 3, 2.0),
            ],
        )
    )
    assert door_links(building) == [
        Link(("hall", "kitchen"), "ground", ("d1",)),
        Link(("hall", "lounge"), "ground", ("d2", "d3")),
    ]


def test_windows_outside_doors_and_rooms_of_no_area_join_nothing() -> None:
    building = plan(
        ground=(
            GROUND_ROOMS,
            [
                # A window between kitchen and hall: people don't walk through it.
                door("w1", "r_kitchen", 1, 1.0, type="window"),
                # The front door, in the lounge's outside wall.
                door("d_front", "r_lounge", 1, 1.5),
                # Kitchen into the pantry, which is no area.
                door("d_pantry", "r_kitchen", 2, 2.0),
                # A door in a free-standing wall, and one on a missing edge.
                door("d_free", "r_kitchen", 1, 1.0, wall="w_partition"),
                door("d_edge", "r_kitchen", 9, 1.0),
                door("d_room", "r_gone", 0, 1.0),
            ],
        )
    )
    assert door_links(building) == []


def test_the_far_room_must_be_within_a_wall() -> None:
    # Two rooms 1 m apart: a door in one doesn't open into the other.
    building = plan(
        ground=(
            [
                {"id": "a", "name": "A", "area_id": "a", "points": rect(0, 0, 3, 3)},
                {"id": "b", "name": "B", "area_id": "b", "points": rect(4, 0, 7, 3)},
            ],
            [door("d", "a", 1, 1.5)],
        )
    )
    assert door_links(building) == []


def test_suggestions_where_the_doors_and_the_neighbours_disagree() -> None:
    building = plan(
        ground=(
            [*GROUND_ROOMS, DEN],
            [door("d1", "r_kitchen", 1, 1.5), DEN_DOOR],
        ),
        first=(
            [
                {
                    "id": "r_landing",
                    "name": "Landing",
                    "area_id": "landing",
                    "points": rect(4.1, 0, 6, 3),
                }
            ],
            [],
        ),
    )
    neighbours = {
        "kitchen": [],
        "hall": ["lounge", "landing"],
        "lounge": ["hall"],
        "landing": ["hall"],
    }
    suggestions = neighbour_suggestions(building, neighbours)
    assert [(s["kind"], s["areas"], s["openings"]) for s in suggestions] == [
        # A door, but not neighbours.
        ("add", ["hall", "kitchen"], ["d1"]),
        # Neighbours on one floor with doors, but no door between them.
        ("no_door", ["hall", "lounge"], []),
        # hall and landing are on different floors: the stairs aren't drawn
        # as a door, so they're never questioned.
    ]
    # Either side listing the other makes them neighbours.
    assert (
        neighbour_suggestions(building, {**neighbours, "kitchen": ["hall"]})[0]["kind"]
        == "no_door"
    )
    # Dismissed suggestions aren't offered again.
    keys = {s["key"] for s in suggestions}
    assert neighbour_suggestions(building, neighbours, keys) == []


def test_no_question_without_doors_on_the_floor() -> None:
    # A plan with no doors drawn says nothing about which rooms connect.
    building = plan(ground=(GROUND_ROOMS, []))
    assert (
        neighbour_suggestions(building, {"hall": ["lounge"], "lounge": ["hall"]}) == []
    )


def test_no_question_while_the_doors_are_still_being_drawn() -> None:
    # One press on "Not neighbours" changes the areas' settings, so the first
    # door drawn mustn't put every other pair on the floor in doubt.
    neighbours = {"kitchen": ["hall"], "hall": ["kitchen", "lounge"], "lounge": []}
    first = door("d1", "r_kitchen", 1, 1.5)

    def asked(*openings: dict[str, Any], **floors: Any) -> list[str]:
        building = plan(ground=([*GROUND_ROOMS, DEN], [*openings]), **floors)
        return [s["key"] for s in neighbour_suggestions(building, neighbours)]

    assert asked(first) == []
    # Nor do a window, a front door or a garage door finish a room: each is
    # often drawn before the doors inside.
    for kind in ("window", "door", "garage"):
        assert asked(first, door("out", "r_lounge", 1, 1.5, type=kind)) == []
    # A door in the lounge's room upstairs says nothing about this floor.
    upstairs = [
        {**GROUND_ROOMS[2], "id": "u_lounge"},
        {**DEN, "id": "u_den"},
    ]
    assert asked(first, first=(upstairs, [{**DEN_DOOR, "room_id": "u_lounge"}])) == []
    # Every room has a door inside now, so the missing one is worth asking about.
    assert asked(first, DEN_DOOR) == ["no_door:hall|lounge"]


def test_a_garden_without_a_door_keeps_no_question_back() -> None:
    garden = {
        "id": "r_garden",
        "name": "Garden",
        "area_id": "garden",
        "outdoor": True,
        "points": rect(0, 6, 10, 9),
    }
    building = plan(
        ground=(
            [*GROUND_ROOMS, DEN, garden],
            [door("d1", "r_kitchen", 1, 1.5), DEN_DOOR],
        )
    )
    neighbours = {"kitchen": ["garden"], "hall": ["lounge"], "lounge": [], "garden": []}
    assert "no_door:hall|lounge" in [
        s["key"] for s in neighbour_suggestions(building, neighbours)
    ]


def test_rooms_joined_through_an_untracked_landing_are_not_questioned() -> None:
    # The hall isn't an AOD area: kitchen and lounge meet there, and people
    # walk between them, so they're rightly neighbours.
    rooms = [
        *GROUND_ROOMS,
        {"id": "r_bath", "area_id": "bath", "points": rect(10.1, 0, 12, 3)},
    ]
    doors = [
        door("d1", "r_kitchen", 1, 1.5),
        door("d2", "r_lounge", 3, 1.5),
        door("d3", "r_lounge", 1, 1.5),
    ]
    neighbours = {"kitchen": ["lounge", "bath"], "lounge": ["bath"], "bath": []}
    suggestions = neighbour_suggestions(plan(ground=(rooms, doors)), neighbours)
    assert [s["key"] for s in suggestions] == ["no_door:bath|kitchen"]


def _asked(
    rooms: list[dict[str, Any]],
    openings: list[dict[str, Any]],
    neighbours: dict[str, list[str]],
) -> list[str]:
    building = plan(ground=(rooms, openings))
    return [
        s["key"]
        for s in neighbour_suggestions(building, neighbours)
        if s["kind"] == "no_door"
    ]


KITCHEN_HALL = door("d1", "r_kitchen", 1, 1.5)
TRIO = {"kitchen": ["hall", "lounge"], "hall": ["lounge"], "lounge": []}
# A garden under the whole house, as NeonPlan draws one.
LAWN = {"id": "r_lawn", "outdoor": True, "points": rect(-5, -5, 15, 10)}


def test_a_drawn_garden_makes_no_outside_door_an_inside_one() -> None:
    outside = [door("o1", "r_lounge", 1, 1.5), door("o2", "r_kitchen", 3, 1.5)]
    for area in (None, "garden"):
        rooms = [*GROUND_ROOMS, DEN, {**LAWN, "area_id": area}]
        assert _asked(rooms, [KITCHEN_HALL, *outside], TRIO) == []
        # Nor do two rooms meet in the garden: their own door is still missing.
        assert _asked(rooms, [KITCHEN_HALL, DEN_DOOR, *outside], TRIO) == [
            "no_door:hall|lounge",
            "no_door:kitchen|lounge",
        ]


def test_an_areas_terrace_does_not_finish_its_room() -> None:
    terrace = {
        "id": "r_terrace",
        "area_id": "lounge",
        "outdoor": True,
        "points": rect(6, 6, 10, 9),
    }
    rooms = [*GROUND_ROOMS, terrace]
    assert _asked(rooms, [KITCHEN_HALL], TRIO) == []
    assert _asked([terrace, *GROUND_ROOMS], [KITCHEN_HALL], TRIO) == []


def test_an_area_with_a_room_upstairs_too_is_waited_for_downstairs() -> None:
    # The study's first room is upstairs; downstairs it has no door yet.
    up = {"id": "u_study", "area_id": "study", "points": rect(0, 0, 4, 3)}
    down = {"id": "r_study", "area_id": "study", "points": rect(0, 5.1, 4, 8)}
    neighbours = {**TRIO, "study": ["kitchen"]}

    def asked(study: dict[str, Any], *more: dict[str, Any]) -> list[str]:
        building = plan(
            first=([up], []),
            ground=([*GROUND_ROOMS, DEN, study], [KITCHEN_HALL, DEN_DOOR, *more]),
        )
        return [s["key"] for s in neighbour_suggestions(building, neighbours)]

    assert asked(down) == []
    # With its door to the pantry it's done, and the missing ones are asked.
    assert "no_door:hall|lounge" in asked(down, door("d9", "r_study", 0, 2))


def test_a_door_within_one_area_does_not_finish_it() -> None:
    rooms = [*GROUND_ROOMS, {**DEN, "area_id": "lounge"}]
    assert _asked(rooms, [KITCHEN_HALL, DEN_DOOR], TRIO) == []


@pytest.mark.parametrize("joined_by", ["area", "door", "nothing"])
def test_a_hallway_drawn_in_pieces_is_one_space(joined_by: str) -> None:
    # Kitchen | back hall | front hall | lounge, and a study off the kitchen.
    hall = "hall" if joined_by == "area" else None
    rooms = [
        {"id": "r_kitchen", "area_id": "kitchen", "points": rect(0, 0, 4, 3)},
        {"id": "r_back", "area_id": hall, "points": rect(4.1, 0, 6, 3)},
        {"id": "r_front", "area_id": hall, "points": rect(6.1, 0, 8, 3)},
        {"id": "r_lounge", "area_id": "lounge", "points": rect(8.1, 0, 12, 3)},
        {"id": "r_study", "area_id": "study", "points": rect(0, 3.1, 4, 6)},
    ]
    doors = [
        door("d1", "r_kitchen", 1, 1.5),
        door("d2", "r_lounge", 3, 1.5),
        door("d3", "r_kitchen", 2, 2),
    ]
    if joined_by == "door":
        doors.append(door("d4", "r_back", 1, 1.5, style="passage"))
    neighbours = {"kitchen": ["lounge", "study"], "lounge": [], "study": []}
    expected = ["no_door:kitchen|lounge"] if joined_by == "nothing" else []
    assert _asked(rooms, doors, neighbours) == expected


@pytest.mark.parametrize("key", ["type", "room_id"])
@pytest.mark.parametrize("value", [["door"], {"a": 1}, None, 3])
def test_a_damaged_opening_is_passed_over(key: str, value: object) -> None:
    damaged = {**door("bad", "r_lounge", 3, 1.5), key: value}
    links = door_links(plan(ground=(GROUND_ROOMS, [damaged, KITCHEN_HALL])))
    assert [link.openings for link in links] == [("d1",)]


def test_only_aod_areas_are_suggested() -> None:
    # A door into a room whose area isn't an AOD area.
    building = plan(ground=(GROUND_ROOMS, [door("d1", "r_kitchen", 1, 1.5)]))
    assert neighbour_suggestions(building, {"kitchen": []}) == []


def test_a_door_in_a_corner_links_whichever_way_the_outline_runs() -> None:
    clockwise = rect(0, 0, 4, 3)
    for points in (clockwise, clockwise[::-1]):
        # The edge on x = 4, the wall shared with the hall.
        edge = next(
            i
            for i, (x, _) in enumerate(points)
            if x == 4 and points[(i + 1) % 4][0] == 4
        )
        rooms = [{**GROUND_ROOMS[0], "points": points}, *GROUND_ROOMS[1:]]
        for offset in (0, 3, 99, float("inf")):
            building = plan(ground=(rooms, [door("d", "r_kitchen", edge, offset)]))
            links = door_links(building)
            if offset == float("inf"):
                assert links == []  # not a place on the wall
            else:
                assert [link.areas for link in links] == [("hall", "kitchen")], (
                    points,
                    offset,
                )


def test_dismissed_suggestions_are_kept_tidily() -> None:
    key = suggestion_key("add", "kitchen", "hall")
    assert key == "add:hall|kitchen" == suggestion_key("add", "hall", "kitchen")
    assert SUGGESTION_KEY.match(key)
    building = with_dismissed({"floors": [], "other": 1}, key)
    assert building[DISMISSED_KEY] == [key]
    assert building["other"] == 1
    # Stored junk is ignored, and a repeat doesn't duplicate.
    building[DISMISSED_KEY] += ["nonsense", 7, "remove:a|b", "add:a|b\n"]
    assert dismissed(with_dismissed(building, key)) == {key}
    # In the order dismissed; one naming an area AOD no longer has is let go.
    stale = suggestion_key("add", "gone", "hall")
    later = suggestion_key("no_door", "hall", "lounge")
    kept = with_dismissed(
        with_dismissed(building, stale), later, {"hall", "kitchen", "lounge"}
    )
    assert kept[DISMISSED_KEY] == [key, later]
    # Full: refused, never quietly forgotten.
    full = {DISMISSED_KEY: [suggestion_key("add", "a", f"b{i:03}") for i in range(500)]}
    with pytest.raises(DismissedFull):
        _ = with_dismissed(full, key)
    assert with_dismissed(full, full[DISMISSED_KEY][0]) == full


def test_a_key_is_a_suggestion_and_nothing_more() -> None:
    assert SUGGESTION_KEY.match("no_door:hall|lounge")
    for bad in ("add:a|b\n", "add:a|b|c", "drop:a|b", "add:a b|c", "add:|b"):
        assert not SUGGESTION_KEY.match(bad), bad


def test_moving_rooms_keeps_the_dismissed_suggestions() -> None:
    from custom_components.area_occupancy.floor_plan.building import (  # noqa: PLC0415
        PlanContext,
        apply_rects,
    )

    key = suggestion_key("add", "hall", "kitchen")
    building = with_dismissed(plan(ground=(GROUND_ROOMS, [])), key)
    context = PlanContext({"kitchen": ("Kitchen", None)}, {}, "Home")
    moved = apply_rects(building, {"kitchen": [0, 0, 500, 400]}, [], context)
    assert dismissed(moved) == {key}
