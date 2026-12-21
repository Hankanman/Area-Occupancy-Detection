"""The floor plan's stored format: NeonPlan 3D's building format (#929)."""

from __future__ import annotations

import copy
import json
from typing import Any

from custom_components.area_occupancy.data.floor_plan import (
    DEFAULT_SETTINGS,
    HOME_FLOOR_ID,
    PlanContext,
    apply_rects,
    clean_building,
    empty_building,
    migrate_v1,
    rect_of,
    rect_points,
    rects_of,
    without_geo,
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
    assert plan["geo"] == {"lat": 51.5, "lon": -0.12}
    assert "geo" not in without_geo(plan)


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
