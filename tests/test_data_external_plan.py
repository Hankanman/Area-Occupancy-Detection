"""Another tool's stored plan as the floor plan's source (#965, #1019)."""

from __future__ import annotations

import copy
from typing import Any

from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.floor_plan.building import (
    MAX_PAGE_WALLS,
    for_page,
)
from custom_components.area_occupancy.integrations.external_plan import (
    NEONPLAN,
    Tool,
    parse_plan,
)
from homeassistant.core import HomeAssistant


def set_up(hass: HomeAssistant, tool: Tool = NEONPLAN, **entry: Any) -> Any:
    """Give the tool a config entry, so its plan counts (#1033)."""
    added = MockConfigEntry(domain=tool.domain, **entry)
    added.add_to_hass(hass)
    return added


def neonplan_store(**building: Any) -> dict[str, Any]:
    """A synthetic NeonPlan Store file, shaped like a real one.

    Not anyone's home: two floors with rooms at slightly negative
    coordinates (outlines along the inside faces), rooms on no area, an
    L-shaped room, and the extra keys NeonPlan keeps on everything.
    """
    plan: dict[str, Any] = {
        "version": 1,
        "floors": [
            {
                "id": "ground",
                "name": "Ground",
                "elevation": 0.0,
                "height": 2.5,
                "ha_floor": "ground",
                "cut_height": 1.2,
                "outdoor": [],
                "background": None,
                "start_view": None,
                "rooms": [
                    {
                        "id": "r_0a1b2c3d",
                        "name": "Living room",
                        "area_id": "living_room",
                        # An L: six corners.
                        "points": [
                            [-0.01, -0.04],
                            [4.0, -0.04],
                            [4.0, 2.5],
                            [2.5, 2.5],
                            [2.5, 4.0],
                            [-0.01, 4.0],
                        ],
                        "floor_material": "oak",
                        "wall_thickness": [None, None, 0.1, None, None, None],
                        "climate": None,
                    },
                    {
                        "id": "room_stairs1",
                        "name": "Stairs",
                        "area_id": None,
                        "points": [[4.07, 0.0], [5.0, 0.0], [5.0, 2.5], [4.07, 2.5]],
                    },
                ],
                "openings": [
                    {
                        "id": "o_11111111",
                        "room_id": "r_0a1b2c3d",
                        "edge": 1,
                        "offset": 1.0,
                        "width": 0.8,
                        "type": "door",
                        "contact": None,
                    }
                ],
                "placements": [],
                "furniture": [{"id": "f_1", "type": "sofa"}],
                "walls": [],
            },
            {
                "id": "first",
                "name": "First",
                "elevation": 2.62,
                "height": 2.5,
                "ha_floor": "first_floor",
                "rooms": [
                    {
                        "id": "r_4e5f6a7b",
                        "name": "Bedroom",
                        "area_id": "bedroom",
                        "points": [
                            [-0.01, -0.04],
                            [3.5, -0.04],
                            [3.5, 3.0],
                            [-0.01, 3.0],
                        ],
                        "hidden": False,
                    }
                ],
                "openings": [],
                "placements": [],
            },
        ],
        "settings": {
            "north": 125.0,
            "units": None,
            "wall_exterior": 0.35,
            "wall_interior": 0.075,
            "grid": 0.05,
            "roof": {"type": "none"},
        },
        "energy": {"meter": None},
        "presence": [],
        "card_templates": [],
    }
    plan.update(building)
    return {
        "version": 1,
        "minor_version": 2,
        "key": NEONPLAN.store_key,
        "data": {"revision": 42, "building": plan},
    }


def test_a_neonplan_plan_is_read_as_it_is() -> None:
    store = neonplan_store()
    before = copy.deepcopy(store)
    read = parse_plan(store, NEONPLAN)

    assert store == before  # nothing read is changed
    assert read.reason is None
    assert read.revision == 42
    building = read.building
    assert building is not None
    assert [(f["id"], f["ha_floor"], f["elevation"]) for f in building["floors"]] == [
        ("ground", "ground", 0.0),
        ("first", "first_floor", 2.62),
    ]
    living, stairs = building["floors"][0]["rooms"]
    # The L keeps its corners, negative coordinates included.
    assert living["points"][0] == [-0.01, -0.04]
    assert len(living["points"]) == 6
    assert living["floor_material"] == "oak"
    assert (stairs["id"], stairs["area_id"]) == ("room_stairs1", None)
    # NeonPlan's own keys ride along untouched.
    assert building["floors"][0]["furniture"] == [{"id": "f_1", "type": "sofa"}]
    assert building["floors"][0]["openings"][0]["type"] == "door"
    assert building["settings"]["north"] == 125.0
    assert building["settings"]["units"] is None
    assert building["settings"]["roof"] == {"type": "none"}


def test_a_newer_minor_version_is_read() -> None:
    store = neonplan_store()
    store["minor_version"] = 9
    assert parse_plan(store, NEONPLAN).building is not None


def test_what_can_not_be_used_says_why() -> None:
    assert parse_plan(None, NEONPLAN).reason == "missing"
    assert parse_plan([], NEONPLAN).reason == "malformed"
    assert parse_plan({"version": 1, "data": {}}, NEONPLAN).reason == "malformed"
    assert (
        parse_plan({"version": 1, "data": {"building": []}}, NEONPLAN).reason
        == "malformed"
    )

    store = neonplan_store()
    store["version"] = 2
    assert parse_plan(store, NEONPLAN).reason == "unknown_version"
    # true is 1 to Python, but not a version.
    store["version"] = True
    assert parse_plan(store, NEONPLAN).reason == "unknown_version"
    assert (
        parse_plan(neonplan_store(version=True), NEONPLAN).reason == "unknown_version"
    )
    assert parse_plan(neonplan_store(version=2), NEONPLAN).reason == "unknown_version"

    # NeonPlan installed but nothing drawn: AOD's own plan stays.
    empty = parse_plan(neonplan_store(floors=[]), NEONPLAN)
    assert (empty.building, empty.reason) == (None, "empty")


def test_a_damaged_room_is_dropped_not_the_plan() -> None:
    store = neonplan_store()
    store["data"]["building"]["floors"][1]["rooms"].append(
        {"id": "r_bad", "name": "Bad", "area_id": "x", "points": [[0, 0]]}
    )
    store["data"]["revision"] = True  # not a revision
    read = parse_plan(store, NEONPLAN)
    assert read.building is not None
    assert [r["id"] for r in read.building["floors"][1]["rooms"]] == ["r_4e5f6a7b"]
    assert read.revision is None


def test_the_page_gets_only_what_drawing_needs() -> None:
    store = neonplan_store(
        surroundings={"lat": 51.5, "lon": -0.12},
        presence=[{"person": "person.someone", "sensor": "sensor.ble"}],
    )
    read = parse_plan(store, NEONPLAN)
    assert read.building is not None
    page = for_page(read.building)

    assert set(page) == {"version", "floors", "settings"}
    assert page["settings"] == {
        "north": 125.0,
        "wall_exterior": 0.35,
        "wall_interior": 0.075,
        "grid": 0.05,
        "units": None,
    }
    ground = page["floors"][0]
    assert set(ground) == {
        "id",
        "name",
        "elevation",
        "height",
        "ha_floor",
        "rooms",
        "openings",
    }
    assert set(ground["rooms"][0]) == {"id", "name", "area_id", "points"}
    assert ground["openings"][0] == {
        "id": "o_11111111",
        "room_id": "r_0a1b2c3d",
        "edge": 1,
        "offset": 1.0,
        "width": 0.8,
        "type": "door",
        "contact": None,
    }
    assert "51.5" not in repr(page)


def test_the_page_gets_free_standing_walls_for_sensor_coverage() -> None:
    """Their ids and ends, which cut a cone short (#938), and nothing else."""
    store = neonplan_store()
    floor = store["data"]["building"]["floors"][0]
    floor["walls"] = [
        {
            "id": "w_1",
            "a": [0, 1.0004],
            "b": [2, 1],
            "height": 1.1,
            "material": "brick",
        },
        {"id": "w_2", "a": [0, "x"], "b": [1, 1]},
        {"id": "w_3", "a": [10**400, 0], "b": [1, 1]},
        {"id": "w_4", "a": [0, 0]},
        {"id": 7, "a": [3, 3], "b": [4, 3]},
        {"id": {"secret": 1}, "a": [3, 4], "b": [4, 4]},
        {"id": "w" * 65, "a": [3, 5], "b": [4, 5]},
        {"id": "w_5", "a": [0, 0], "b": [5000, 0]},
        "not a wall",
    ]
    floor["wall_heights"] = {"r_0a1b2c3d": [1.0]}
    read = parse_plan(store, NEONPLAN)
    assert read.building is not None
    before = copy.deepcopy(read.building)

    ground = for_page(read.building)["floors"][0]

    assert ground["walls"] == [
        {"id": "w_1", "a": [0.0, 1.0], "b": [2.0, 1.0]},
        {"a": [3.0, 3.0], "b": [4.0, 3.0]},
        {"a": [3.0, 4.0], "b": [4.0, 4.0]},
        {"a": [3.0, 5.0], "b": [4.0, 5.0]},
    ]
    assert "wall_heights" not in ground
    assert read.building == before


def test_the_page_is_sent_no_more_walls_than_a_drawing_can_use() -> None:
    store = neonplan_store()
    floor = store["data"]["building"]["floors"][0]
    floor["walls"] = [
        {"id": f"w_{i}", "a": [0, i / 100], "b": [1, i / 100]}
        for i in range(MAX_PAGE_WALLS + 5)
    ]
    read = parse_plan(store, NEONPLAN)
    assert read.building is not None

    walls = for_page(read.building)["floors"][0]["walls"]

    assert len(walls) == MAX_PAGE_WALLS


def test_open_ground_says_what_it_is() -> None:
    """Its kind reaches the page, for its colour; an unknown one doesn't (#1068)."""
    square = [[10.0, 0.0], [12.0, 0.0], [12.0, 2.0], [10.0, 2.0]]
    store = neonplan_store()
    store["data"]["building"]["floors"][0]["outdoor"] = [
        {"id": "o1", "type": "driveway", "area_id": "drive", "points": square},
        {"id": "o2", "type": "lava", "area_id": "garden", "points": square},
        {"id": "o3", "type": "fence", "area_id": "garden", "points": square},
    ]
    building = parse_plan(store, NEONPLAN).building
    assert building is not None
    rooms = {r["id"]: r for r in for_page(building)["floors"][0]["rooms"]}
    assert rooms["o1"]["ground"] == "driveway"
    assert rooms["o1"]["outdoor"] is True
    assert "ground" not in rooms["o2"]
    assert "o3" not in rooms
    assert "ground" not in rooms["r_0a1b2c3d"]


def test_open_ground_of_a_null_type_is_not_named_none() -> None:
    square = [[10.0, 0.0], [12.0, 0.0], [12.0, 2.0], [10.0, 2.0]]
    store = neonplan_store()
    store["data"]["building"]["floors"][0]["outdoor"] = [
        {"id": "o1", "type": None, "area_id": "garden", "points": square},
    ]
    building = parse_plan(store, NEONPLAN).building
    assert building is not None
    rooms = {r["id"]: r for r in for_page(building)["floors"][0]["rooms"]}
    assert rooms["o1"]["name"] == ""
