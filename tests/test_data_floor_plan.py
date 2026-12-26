"""The floor plan's stored format: NeonPlan 3D's building format (#929)."""

from __future__ import annotations

import copy
import json
from typing import Any

from custom_components.area_occupancy.floor_plan.building import (
    DEFAULT_SETTINGS,
    HOME_FLOOR_ID,
    PlanContext,
    apply_rects,
    clean_building,
    empty_building,
    for_page,
    migrate_v1,
    rect_of,
    rect_points,
    rects_of,
    set_outline,
)

# Two HA floors (ground at level 0, upstairs at level 1) and an area on none.
CONTEXT = PlanContext(
    areas={
        "lounge": ("Lounge", "ground"),
        "kitchen": ("Kitchen", "ground"),
        "bedroom": ("Bedroom", "upstairs"),
        "garage": ("Garage", None),
    },
    floors={"ground": ("Ground Floor", 0), "upstairs": ("First Floor", 1)},
    home_name="Our House",
)

# A v1 plan as 2026.12.x saved it: rectangles [x, y, width, depth] in cm.
V1 = {
    "rooms": {
        "lounge": [0, 0, 420, 380],
        "kitchen": [420, 0, 305, 380],
        "bedroom": [0, 0, 390, 350],
        "garage": [800, 50, 600, 300],
    },
    "measured": ["lounge", "bedroom", "gone"],
}


def test_a_v1_plan_becomes_a_building_with_exact_numbers() -> None:
    plan = migrate_v1(V1, CONTEXT)

    assert plan["version"] == 1
    assert plan["settings"] == DEFAULT_SETTINGS
    # Floors by elevation: the area on no floor shares the home's floor at 0
    # with the ground floor; upstairs stands 2.5 m up.
    assert [
        (f["id"], f["name"], f["elevation"], f["height"], f["ha_floor"])
        for f in plan["floors"]
    ] == [
        ("ground", "Ground Floor", 0.0, 2.5, "ground"),
        (HOME_FLOOR_ID, "Our House", 0.0, 2.5, None),
        ("upstairs", "First Floor", 2.5, 2.5, "upstairs"),
    ]
    ground, home, upstairs = plan["floors"]
    assert ground["rooms"] == [
        {
            "id": "kitchen",
            "name": "Kitchen",
            "area_id": "kitchen",
            "points": [[4.2, 0.0], [7.25, 0.0], [7.25, 3.8], [4.2, 3.8]],
        },
        {
            "id": "lounge",
            "name": "Lounge",
            "area_id": "lounge",
            # v1's y ran down the plan already: it is z with no flip.
            "points": [[0.0, 0.0], [4.2, 0.0], [4.2, 3.8], [0.0, 3.8]],
            "measured": True,
        },
    ]
    assert home["rooms"][0]["points"] == [
        [8.0, 0.5],
        [14.0, 0.5],
        [14.0, 3.5],
        [8.0, 3.5],
    ]
    assert upstairs["rooms"][0]["measured"] is True
    assert ground["openings"] == ground["placements"] == []


def test_the_editor_reads_back_exactly_what_v1_held() -> None:
    rects, measured = rects_of(migrate_v1(V1, CONTEXT))
    assert rects == V1["rooms"]
    # A measured room with no rectangle was never one.
    assert measured == ["bedroom", "lounge"]


def test_an_empty_or_broken_v1_plan_migrates_to_an_empty_building() -> None:
    assert migrate_v1(None, CONTEXT) == empty_building()
    assert migrate_v1({"rooms": "x"}, CONTEXT) == empty_building()
    # The tile cells of an earlier version, and malformed rectangles.
    assert (
        migrate_v1(
            {
                "positions": {"lounge": [1, 2, 2, 1]},
                "rooms": {"lounge": [0, 0, 0, 100], "kitchen": [True, 0, 1, 1]},
            },
            CONTEXT,
        )
        == empty_building()
    )


def test_save_load_save_is_identical_and_keeps_unknown_fields() -> None:
    plan = migrate_v1(V1, CONTEXT)
    # As NeonPlan would carry them: fields AOD doesn't use stay.
    plan["floors"][0]["cut_height"] = 1.2
    plan["floors"][0]["furniture"] = [
        {"id": "sofa1", "kind": "sofa", "x": 1.0, "z": 2.0}
    ]
    plan["floors"][0]["rooms"][0]["floor_material"] = "oak"
    plan["energy"] = {"grid": "sensor.grid"}
    plan["settings"]["units"] = "metric"
    once = clean_building(json.loads(json.dumps(plan)))
    twice = clean_building(json.loads(json.dumps(once)))
    assert once == twice == plan


def test_cleaning_rounds_to_the_millimetre_and_drops_what_is_malformed() -> None:
    raw: dict[str, Any] = {
        "version": 7,
        "settings": {"north": -90, "grid": 0.05000001, "wall_exterior": "thick"},
        "geo": {"lat": 91, "lon": 0},
        "floors": [
            {
                "id": "g",
                "elevation": "low",
                "height": 40,
                "ha_floor": "",
                "rooms": [
                    {
                        "id": "a",
                        "points": [[0.00049, -0.0004], [1.23456, 0], [1, 2]],
                    },
                    {"id": "a", "points": [[0, 0], [1, 0], [1, 1]]},
                    {"id": "two", "points": [[0, 0], [1, 0]]},
                    {"id": "far", "points": [[0, 0], [1001, 0], [1, 1]]},
                    {"id": "bool", "points": [[True, 0], [1, 0], [1, 1]]},
                    {"id": "", "points": [[0, 0], [1, 0], [1, 1]]},
                    {
                        "id": "m",
                        "measured": "yes",
                        "points": [[0, 0], [1, 0], [1, 1]],
                    },
                ],
                "openings": "none",
            },
            {"id": "g", "rooms": []},
            {"name": "no id"},
            "not a floor",
        ],
    }
    plan = clean_building(raw)
    assert plan["version"] == 1
    assert plan["settings"] == {**DEFAULT_SETTINGS, "north": 270.0, "grid": 0.05}
    # An anchor off the globe is no anchor.
    assert "geo" not in plan
    (floor,) = plan["floors"]
    assert (floor["elevation"], floor["height"], floor["ha_floor"]) == (0.0, 2.5, None)
    assert floor["openings"] == floor["placements"] == []
    a, m = floor["rooms"]
    # Rounded to the mm, and no negative zero.
    assert a["points"] == [[0.0, 0.0], [1.235, 0.0], [1.0, 2.0]]
    assert str(a["points"][0][1]) == "0.0"
    assert (a["name"], a["area_id"]) == ("a", None)
    assert "measured" not in m


def test_the_home_location_never_leaves_with_the_plan() -> None:
    plan = clean_building(
        {**empty_building(), "geo": {"lat": 51.5, "lon": -0.12, "alt": 30}}
    )
    # Its other keys are kept, as everywhere in the plan.
    assert plan["geo"] == {"lat": 51.5, "lon": -0.12, "alt": 30}
    assert "geo" not in for_page(plan)


def test_rectangles_and_corners_convert_both_ways() -> None:
    assert rect_points([120, 35, 420, 380]) == [
        [1.2, 0.35],
        [5.4, 0.35],
        [5.4, 4.15],
        [1.2, 4.15],
    ]
    assert rect_of(rect_points([120, 35, 420, 380])) == [120, 35, 420, 380]
    # A room that isn't a rectangle shows the editor its bounding box.
    assert rect_of([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [2.0, 3.0], [0.0, 3.0]]) == [
        0,
        0,
        400,
        300,
    ]


def test_the_editor_replaces_area_rooms_and_leaves_imported_ones() -> None:
    plan = migrate_v1(V1, CONTEXT)
    # A room tied to no area, as a NeonPlan import brings (a hallway AOD
    # doesn't track), and a floor holding only furniture.
    plan["floors"][0]["rooms"].append(
        {
            "id": "hall",
            "name": "Hall",
            "area_id": None,
            "points": [[0, 4], [2, 4], [2, 6]],
        }
    )
    plan["floors"].append(
        {
            "id": "loft",
            "name": "Loft",
            "elevation": 5.0,
            "height": 2.2,
            "ha_floor": None,
            "rooms": [],
            "openings": [],
            "placements": [],
            "furniture": [{"id": "box"}],
        }
    )
    before = copy.deepcopy(plan)

    after = apply_rects(
        plan,
        {"lounge": [0, 0, 500, 380], "kitchen": [500, 0, 305, 380]},
        ["kitchen"],
        CONTEXT,
    )

    assert plan == before  # the input is not changed
    ground = after["floors"][0]
    assert [r["id"] for r in ground["rooms"]] == ["kitchen", "lounge", "hall"]
    lounge = ground["rooms"][1]
    assert lounge["points"] == [[0.0, 0.0], [5.0, 0.0], [5.0, 3.8], [0.0, 3.8]]
    # measured follows what the editor sent, both ways.
    assert "measured" not in lounge
    assert ground["rooms"][0]["measured"] is True
    # Bedroom and garage weren't sent: removed, with their now-empty floors;
    # the loft keeps its furniture and stays.
    assert [f["id"] for f in after["floors"]] == ["ground", "loft"]


def test_a_new_area_goes_on_its_floor_and_resetting_clears_the_areas() -> None:
    after = apply_rects(empty_building(), {"bedroom": [0, 0, 300, 300]}, [], CONTEXT)
    assert [(f["id"], [r["id"] for r in f["rooms"]]) for f in after["floors"]] == [
        ("upstairs", ["bedroom"])
    ]
    # An area the registry no longer knows goes on the home's floor.
    after = apply_rects(
        after, {"bedroom": [0, 0, 300, 300], "gone": [0, 0, 100, 100]}, [], CONTEXT
    )
    assert [f["id"] for f in after["floors"]] == [HOME_FLOOR_ID, "upstairs"]
    assert apply_rects(after, {}, [], CONTEXT)["floors"] == []


def _room(
    room_id: str, area_id: str | None, points: list[list[float]]
) -> dict[str, Any]:
    return {"id": room_id, "name": room_id, "area_id": area_id, "points": points}


def _floor(floor_id: str, rooms: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "id": floor_id,
        "name": floor_id,
        "elevation": 0.0,
        "height": 2.5,
        "ha_floor": floor_id,
        "rooms": rooms,
        "openings": [],
        "placements": [],
        **extra,
    }


def test_a_number_past_float_range_drops_its_room_not_the_plan() -> None:
    plan = clean_building(
        {
            "floors": [
                _floor(
                    "ground",
                    [
                        _room("big", None, [[10**309, 0], [1, 0], [1, 1]]),
                        _room("ok", None, [[0, 0], [1, 0], [1, 1]]),
                    ],
                )
            ]
        }
    )
    assert [r["id"] for r in plan["floors"][0]["rooms"]] == ["ok"]


def test_an_ha_floor_called_home_is_not_merged_with_the_home_floor() -> None:
    # HA would give a floor named "Home" the id "home".
    context = PlanContext(
        areas={"study": ("Study", "home"), "shed": ("Shed", None)},
        floors={"home": ("Home", 1)},
        home_name="Our House",
    )
    rects = {"study": [0, 0, 300, 300], "shed": [0, 0, 200, 200]}
    after = apply_rects(empty_building(), rects, [], context)
    assert [
        (f["id"], f["ha_floor"], f["elevation"], [r["id"] for r in f["rooms"]])
        for f in after["floors"]
    ] == [(HOME_FLOOR_ID, None, 0.0, ["shed"]), ("home", "home", 2.5, ["study"])]
    # Saved again, each room stays on its own floor.
    again = apply_rects(after, rects, [], context)
    assert again["floors"] == after["floors"]


def test_a_floor_with_another_tools_data_survives_losing_its_rooms() -> None:
    plan = clean_building(
        {
            "floors": [
                _floor("ground", [_room("lounge", "lounge", [[0, 0], [4, 0], [4, 3]])]),
                _floor(
                    "attic",
                    [_room("bedroom", "bedroom", [[0, 0], [3, 0], [3, 3], [0, 3]])],
                    background={"image": "/media/attic.png"},
                ),
            ]
        }
    )
    after = apply_rects(plan, {"lounge": [0, 0, 400, 300]}, [], CONTEXT)
    attic = next(f for f in after["floors"] if f["id"] == "attic")
    assert attic["rooms"] == []
    assert attic["background"] == {"image": "/media/attic.png"}


def test_rooms_the_editor_cannot_hold_survive_its_saves() -> None:
    off_plan = _room(
        "lounge", "lounge", [[-1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [-1.0, 1.0]]
    )
    first = _room(
        "kitchen", "kitchen", [[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]
    )
    second = _room(
        "pantry", "kitchen", [[3.0, 0.0], [4.0, 0.0], [4.0, 1.0], [3.0, 1.0]]
    )
    plan = clean_building({"floors": [_floor("ground", [off_plan, first, second])]})

    rects, _ = rects_of(plan)
    # Off the plan's top left: not given to the editor; the area's second
    # room isn't either.
    assert rects == {"kitchen": [0, 0, 300, 300]}

    # The editor lays the lounge out afresh and moves the kitchen.
    after = apply_rects(
        plan, {"lounge": [0, 0, 200, 200], "kitchen": [0, 0, 350, 300]}, [], CONTEXT
    )
    rooms = after["floors"][0]["rooms"]
    assert [r["id"] for r in rooms] == ["lounge", "kitchen", "pantry"]
    assert rooms[0]["points"] == off_plan["points"]  # no second lounge either
    assert rooms[1]["points"][1] == [3.5, 0.0]
    assert rooms[2]["points"] == second["points"]

    # Deleting the kitchen in the editor removes only the room it held.
    after = apply_rects(after, {}, [], CONTEXT)
    assert [r["id"] for r in after["floors"][0]["rooms"]] == ["lounge", "pantry"]


def test_a_new_area_room_never_takes_an_imported_rooms_id() -> None:
    imported = _room("kitchen", None, [[5.0, 0.0], [6.0, 0.0], [6.0, 1.0]])
    plan = clean_building({"floors": [_floor("ground", [imported])]})
    after = apply_rects(plan, {"kitchen": [0, 0, 300, 300]}, [], CONTEXT)
    # Through a load, both rooms are still there.
    rooms = clean_building(json.loads(json.dumps(after)))["floors"][0]["rooms"]
    assert [(r["id"], r["area_id"]) for r in rooms] == [
        ("kitchen", None),
        ("kitchen-2", "kitchen"),
    ]


def test_a_room_the_editor_did_not_move_keeps_its_outline() -> None:
    # Millimetres the editor's centimetres can't hold.
    outline = [[0.0, 0.0], [4.004, 0.0], [4.004, 3.0], [0.0, 3.0]]
    plan = clean_building(
        {"floors": [_floor("ground", [_room("lounge", "lounge", outline)])]}
    )
    rects, _ = rects_of(plan)
    after = apply_rects(plan, rects, ["lounge"], CONTEXT)
    (lounge,) = after["floors"][0]["rooms"]
    assert lounge["points"] == outline
    assert lounge["measured"] is True


def test_floors_keep_one_order_so_reads_and_saves_pick_the_same_room() -> None:
    upper = _floor(
        "upstairs", [_room("lounge-up", "lounge", [[0, 0], [2, 0], [2, 2], [0, 2]])]
    )
    upper["elevation"] = 2.5
    ground = _floor(
        "ground", [_room("lounge", "lounge", [[0, 0], [4, 0], [4, 3], [0, 3]])]
    )
    # Stored upper floor first, as another tool might write it.
    plan = clean_building({"floors": [upper, ground]})
    assert [f["id"] for f in plan["floors"]] == ["ground", "upstairs"]
    rects, _ = rects_of(plan)
    assert rects == {"lounge": [0, 0, 400, 300]}
    # The same payload twice: both outlines untouched.
    once = apply_rects(plan, rects, [], CONTEXT)
    twice = apply_rects(once, rects, [], CONTEXT)
    assert twice["floors"] == plan["floors"]


def test_an_unbound_home_floor_is_shared_and_a_bound_one_is_not_used() -> None:
    # An imported floor that took the home floor's id but stands for an
    # HA floor.
    taken = _floor(HOME_FLOOR_ID, [])
    taken["ha_floor"] = "ground"
    taken["furniture"] = [{"id": "sofa"}]
    plan = clean_building({"floors": [taken]})
    context = PlanContext(
        areas={"shed": ("Shed", None), "garage": ("Garage", None)},
        floors={},
        home_name="Our House",
    )
    after = apply_rects(plan, {"shed": [0, 0, 100, 100]}, [], context)
    after = apply_rects(
        after, {"shed": [0, 0, 100, 100], "garage": [0, 0, 200, 200]}, [], context
    )
    home = [f for f in after["floors"] if f["ha_floor"] is None]
    assert [(f["id"], [r["id"] for r in f["rooms"]]) for f in home] == [
        (f"{HOME_FLOOR_ID}-2", ["shed", "garage"])
    ]
    assert next(f for f in after["floors"] if f["id"] == HOME_FLOOR_ID)["rooms"] == []


def test_rooms_of_areas_the_editor_does_not_show_are_left_alone() -> None:
    hall = _room("hall", "hall", [[0, 0], [1, 0], [1, 1], [0, 1]])
    lounge = _room("lounge", "lounge", [[1, 0], [4, 0], [4, 3], [1, 3]])
    plan = clean_building({"floors": [_floor("ground", [hall, lounge])]})
    # The editor shows only AOD's areas and sends the lounge alone; a hall
    # rectangle it never held must neither delete nor add a room.
    after = apply_rects(
        plan,
        {"lounge": [100, 0, 300, 300], "stray": [0, 0, 100, 100]},
        [],
        CONTEXT,
        {"lounge"},
    )
    assert after["floors"][0]["rooms"] == plan["floors"][0]["rooms"]


def test_a_room_that_is_not_a_rectangle_survives_a_reset() -> None:
    l_shape = _room(
        "lounge", "lounge", [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [2.0, 3.0], [0.0, 3.0]]
    )
    kitchen = _room("kitchen", "kitchen", [[4, 0], [7, 0], [7, 3], [4, 3]])
    plan = clean_building({"floors": [_floor("ground", [l_shape, kitchen])]})
    # The editor isn't given the L-shaped room, so it can't flatten it ...
    assert rects_of(plan)[0] == {"kitchen": [400, 0, 300, 300]}
    # ... and its reset clears only the rectangle it held.
    after = apply_rects(plan, {}, [], CONTEXT, {"lounge", "kitchen"})
    assert after["floors"][0]["rooms"] == [l_shape]


def test_a_v1_room_of_an_area_since_deleted_is_not_carried_over() -> None:
    old = {"rooms": {"lounge": [0, 0, 400, 300], "deleted": [0, 0, 100, 100]}}
    plan = migrate_v1(old, CONTEXT)
    assert [r["area_id"] for f in plan["floors"] for r in f["rooms"]] == ["lounge"]


ELL = [[0.0, 0.0], [6.0, 0.0], [6.0, 3.0], [3.0, 3.0], [3.0, 5.0], [0.0, 5.0]]


def test_an_area_gets_an_l_shaped_room_and_the_sketch_lets_it_go() -> None:
    """#931: any outline, checked, kept; the rectangle editor then leaves it be."""
    building = apply_rects(
        empty_building(), {"kitchen": [600, 0, 300, 300]}, [], CONTEXT
    )
    plan, problem = set_outline(building, "lounge", ELL, True, CONTEXT)
    assert problem is None
    (ground,) = plan["floors"]
    lounge = next(r for r in ground["rooms"] if r["area_id"] == "lounge")
    assert (lounge["points"], lounge["measured"]) == (ELL, True)
    # Not a rectangle: the old editor neither shows nor removes it.
    assert "lounge" not in rects_of(plan)[0]
    kept = apply_rects(plan, {"kitchen": [600, 0, 300, 300]}, [], CONTEXT)
    assert [r["area_id"] for r in kept["floors"][0]["rooms"]] == ["kitchen", "lounge"]
    # Reshaped again: the same room, now unmeasured.
    square = [[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]
    again, problem = set_outline(plan, "lounge", square, False, CONTEXT)
    assert problem is None
    lounge = next(r for r in again["floors"][0]["rooms"] if r["area_id"] == "lounge")
    assert (lounge["id"], lounge["points"], "measured" in lounge) == (
        "lounge",
        square,
        False,
    )


def test_an_outline_that_overlaps_or_crosses_is_refused_unchanged() -> None:
    building = apply_rects(
        empty_building(), {"kitchen": [400, 200, 300, 300]}, [], CONTEXT
    )
    before = copy.deepcopy(building)
    plan, problem = set_outline(building, "lounge", ELL, False, CONTEXT)
    assert problem == "It overlaps Kitchen"
    assert plan == clean_building(before)
    bow_tie = [[0.0, 0.0], [4.0, 3.0], [4.0, 0.0], [0.0, 3.0]]
    assert (
        set_outline(building, "lounge", bow_tie, False, CONTEXT)[1]
        == "The walls cross each other"
    )
    # Rooms on another floor are no obstacle.
    assert set_outline(building, "bedroom", ELL, False, CONTEXT)[1] is None


def test_a_room_on_a_floor_not_yet_drawn_keeps_the_floors_in_order() -> None:
    upstairs_only = apply_rects(
        empty_building(), {"bedroom": [0, 0, 300, 300]}, [], CONTEXT
    )
    plan, problem = set_outline(upstairs_only, "lounge", ELL, False, CONTEXT)
    assert problem is None
    assert [f["ha_floor"] for f in plan["floors"]] == ["ground", "upstairs"]
    assert plan == clean_building(plan)
