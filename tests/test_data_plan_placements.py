"""Tests for devices placed on the floor plan: saving and keeping them (#935)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from custom_components.area_occupancy.floor_plan.building import (
    PlanContext,
    apply_rects,
    clean_building,
    for_page,
    set_outline,
)
from custom_components.area_occupancy.floor_plan.placements import (
    carry_placements,
    refit_placements,
    remove_placement,
    room_at,
    set_placement,
)

CONTEXT = PlanContext(
    {"lounge": ("Lounge", None), "kitchen": ("Kitchen", None)}, {}, "Home"
)
SQUARE = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]


def _plan(*placements: dict[str, Any]) -> dict[str, Any]:
    return clean_building(
        {
            "floors": [
                {
                    "id": "ground",
                    "rooms": [
                        {"id": "lounge", "area_id": "lounge", "points": SQUARE},
                        {
                            "id": "kitchen",
                            "area_id": "kitchen",
                            "points": [[4, 0], [6, 0], [6, 4], [4, 4]],
                        },
                    ],
                    "placements": list(placements),
                },
                {"id": "loft", "elevation": 2.5},
            ]
        }
    )


def _at(x: float, z: float, **more: Any) -> dict[str, Any]:
    return {"id": "p1", "device_id": "d1", "x": x, "y": None, "z": z, **more}


def _placed(plan: dict[str, Any]) -> list[tuple[float, float]]:
    return [(p["x"], p["z"]) for f in plan["floors"] for p in f["placements"]]


def test_a_device_is_placed_changed_and_removed() -> None:
    plan = _plan()
    before = copy.deepcopy(plan)
    given = {"device_id": "d1", "floor_id": "ground", "x": 1.00049, "z": 2}

    placed, placement, problem = set_placement(plan, given)

    assert problem is None
    assert plan == before
    assert given == {"device_id": "d1", "floor_id": "ground", "x": 1.00049, "z": 2}
    assert placement is not None
    # Nothing the user didn't say: no heading, field of view, range or kind.
    assert placement == {
        "id": placement["id"],
        "floor_id": "ground",
        "device_id": "d1",
        "x": 1.0,
        "y": None,
        "z": 2.0,
    }

    changed, placement, problem = set_placement(
        placed,
        {"id": placement["id"], "rotation": -90, "fov": 60, "kind": "doorbell_v9"},
    )
    assert problem is None
    assert placement is not None
    assert (placement["x"], placement["rotation"], placement["fov"]) == (1.0, 270, 60)
    assert placement["kind"] == "doorbell_v9"

    # Moved upstairs, the field of view forgotten, the rest as it was.
    moved, placement, problem = set_placement(
        changed, {"id": placement["id"], "floor_id": "loft", "fov": None, "y": 1.2}
    )
    assert problem is None
    assert placement is not None
    assert "fov" not in placement
    assert (placement["floor_id"], placement["y"], placement["rotation"]) == (
        "loft",
        1.2,
        270,
    )
    assert [len(f["placements"]) for f in moved["floors"]] == [0, 1]

    removed = remove_placement(moved, placement["id"])
    assert removed is not None
    assert _placed(removed) == []
    assert len(_placed(moved)) == 1
    assert remove_placement(removed, placement["id"]) is None


@pytest.mark.parametrize(
    ("given", "problem"),
    [
        ({"x": float("nan")}, "position"),
        ({"z": float("inf")}, "position"),
        ({"x": 1001}, "position"),
        ({"x": True}, "position"),
        ({"x": None}, "position"),
        ({"z": 10**400}, "position"),
        ({"y": -0.1}, "height"),
        ({"rotation": float("nan")}, "heading"),
        ({"fov": 5}, "field of view"),
        ({"reach": 51}, "range"),
        ({"kind": "Bad Kind"}, "kind"),
        ({"floor_id": "cellar"}, "floor"),
        ({"device_id": None}, "device or an entity"),
    ],
)
def test_what_cannot_be_saved(given: dict[str, Any], problem: str) -> None:
    plan = _plan()
    after, placement, said = set_placement(
        plan, {"device_id": "d1", "floor_id": "ground", "x": 1, "z": 1, **given}
    )
    assert placement is None
    assert after is plan
    assert said is not None
    assert problem in said


def test_a_new_one_needs_a_place_and_a_change_needs_its_placement() -> None:
    assert set_placement(_plan(), {"device_id": "d1"})[2] is not None
    assert set_placement(_plan(), {"id": "gone", "x": 1})[2] is not None


def test_a_device_or_entity_has_one_placement() -> None:
    plan = _plan(_at(1, 1))
    new = {"floor_id": "loft", "x": 0, "z": 0}
    assert set_placement(plan, {**new, "device_id": "d1"})[2] == (
        "That device is already on the plan"
    )
    # One of its entities elsewhere is a second thing, but only once.
    probe = {**new, "device_id": "d1", "entity_id": "sensor.probe"}
    plan, _, problem = set_placement(plan, probe)
    assert problem is None
    assert set_placement(plan, probe)[2] == "That entity is already on the plan"
    # Changing a placement doesn't clash with itself.
    assert set_placement(plan, {"id": "p1", "x": 3})[2] is None


def test_outside_every_room_and_between_two_is_no_room() -> None:
    outlines = {"a": SQUARE, "b": [[4.0, 0.0], [6.0, 0.0], [6.0, 4.0], [4.0, 4.0]]}
    assert room_at(outlines, 1, 1) == "a"
    assert room_at(outlines, 0, 2) == "a"  # on its own wall
    assert room_at(outlines, 4, 2) is None  # on the shared one
    assert room_at(outlines, -3, 2) is None


def test_the_editor_moving_a_room_takes_its_devices_along() -> None:
    plan = _plan(
        _at(1, 1),
        _at(5, 1, id="p2", device_id="d2"),
        _at(9, 9, id="p3", device_id="d3"),
    )
    before = copy.deepcopy(plan)

    # The two rooms swap places at once: each device goes with its own.
    moved = apply_rects(
        plan,
        {"lounge": [200, 0, 400, 400], "kitchen": [0, 0, 200, 400]},
        [],
        CONTEXT,
    )

    assert plan == before
    assert _placed(moved) == [(3.0, 1.0), (1.0, 1.0), (9, 9)]


@pytest.mark.parametrize(
    "rects",
    [
        # Reshaped, not moved.
        {"lounge": [0, 0, 300, 400], "kitchen": [400, 0, 200, 400]},
        # Both removed, and the reset that removes every room.
        {},
    ],
)
def test_the_editor_never_loses_or_shifts_a_device_otherwise(
    rects: dict[str, list[int]],
) -> None:
    moved = apply_rects(_plan(_at(3.5, 1)), rects, [], CONTEXT)
    assert _placed(moved) == [(3.5, 1)]


def test_an_outline_moved_whole_takes_its_devices_and_a_reshape_does_not() -> None:
    plan = _plan(_at(1, 1))
    before = copy.deepcopy(plan)
    shifted = [[x, z + 10] for x, z in SQUARE]

    moved, problem = set_outline(plan, "lounge", shifted, False, CONTEXT)
    assert problem is None
    assert plan == before
    assert _placed(moved) == [(1.0, 11.0)]

    reshaped, problem = set_outline(
        plan, "lounge", [[0, 0], [2, 0], [2, 2]], False, CONTEXT
    )
    assert problem is None
    assert _placed(reshaped) == [(1, 1)]


def test_stored_things_aod_cannot_read_are_kept() -> None:
    odd = [{"entity_id": "light.a"}, "junk", _at(1, 1, kind="from_the_future")]
    plan = apply_rects(_plan(*odd), {"lounge": [900, 0, 400, 400]}, [], CONTEXT)
    kept = plan["floors"][0]["placements"]
    assert kept[:2] == odd[:2]
    assert kept[2]["kind"] == "from_the_future"


def test_the_page_gets_no_raw_placements() -> None:
    page = for_page(_plan(_at(1, 1, kind="motion", note="private")))
    assert "placements" not in page["floors"][0]


def test_an_odd_stored_entity_id_is_no_entity() -> None:
    plan = _plan(_at(1, 1, entity_id=5))
    new = {"floor_id": "loft", "x": 0, "z": 0, "device_id": "d1"}
    assert set_placement(plan, new)[2] == "That device is already on the plan"


def test_a_renamed_entity_is_the_same_entity() -> None:
    plan = _plan(_at(1, 1, entity_id="sensor.old", entity_uid="u1"))
    new = {"floor_id": "loft", "x": 0, "z": 0, "device_id": "d1"}
    renamed = {**new, "entity_id": "sensor.new", "entity_uid": "u1"}
    assert set_placement(plan, renamed)[2] == "That entity is already on the plan"
    # Another entity that has since taken the old name is not it.
    other = {**new, "entity_id": "sensor.old", "entity_uid": "u2"}
    assert set_placement(plan, other)[2] is None


@pytest.mark.parametrize(("x", "z"), [(4, 2), (4, 0), (4, 4)])
def test_a_device_on_a_shared_wall_goes_when_both_rooms_do(x: int, z: int) -> None:
    rects = {"lounge": [100, 100, 400, 400], "kitchen": [500, 100, 200, 400]}
    moved = apply_rects(_plan(_at(x, z)), rects, [], CONTEXT)
    assert _placed(moved) == [(x + 1, z + 1)]


def test_a_device_on_a_shared_wall_stays_when_only_one_room_moves() -> None:
    rects = {"lounge": [0, 0, 400, 400], "kitchen": [900, 0, 200, 400]}
    assert _placed(apply_rects(_plan(_at(4, 2)), rects, [], CONTEXT)) == [(4, 2)]


def test_a_room_the_editor_rounds_to_centimetres_still_takes_its_devices() -> None:
    plan = _plan(_at(1.5, 1), _at(1.004, 2, id="p2", device_id="d2"))
    lounge = plan["floors"][0]["rooms"][0]
    lounge["points"] = [[1.004, 0.0], [5.008, 0.0], [5.008, 4.0], [1.004, 4.0]]
    del plan["floors"][0]["rooms"][1]

    # Dragged 2 m right: the editor sends [300, 0, 400, 400] for 3.004-7.008.
    moved = apply_rects(plan, {"lounge": [300, 0, 400, 400]}, [], CONTEXT)

    (x1, z1), (x2, z2) = _placed(moved)
    # Each stays where it was in the room, to within the editor's centimetre.
    assert (x1, z1) == (pytest.approx(3.5, abs=0.01), 1)
    assert (x2, z2) == (pytest.approx(3.0, abs=0.01), 2)


def test_corners_in_another_order_are_a_reshape_not_a_move() -> None:
    # Every corner has one 10 m further down, but the notch is on another side.
    was = [(0, 0), (4, 0), (2, 2), (4, 4), (0, 4)]
    now = [(0, 10), (2, 12), (4, 10), (4, 14), (0, 14)]
    device = _at(1, 3)
    assert carry_placements([device], {"a": was}, {"a": now}) == [device]
    # The same outline from another corner, and the other way round, did move.
    moved = [(x, z + 10) for x, z in was]
    for same in (moved[2:] + moved[:2], moved[::-1]):
        carried = carry_placements([device], {"a": was}, {"a": same})
        assert (carried[0]["x"], carried[0]["z"]) == (1, 13)


def test_one_stored_without_a_place_needs_one_before_anything_else() -> None:
    plan = _plan({"id": "p", "device_id": "d1", "x": "left", "z": 1})
    problem = set_placement(plan, {"id": "p", "rotation": 90})[2]
    assert problem == "It needs a floor and a place on it"
    placed = set_placement(plan, {"id": "p", "x": 2, "rotation": 90})[1]
    assert placed is not None
    assert (placed["x"], placed["z"]) == (2, 1)


def test_sketching_afresh_keeps_each_device_in_its_room() -> None:
    """A reshaped room's devices keep their share of it (#930)."""

    def box(x: float, z: float, w: float, d: float) -> list[list[float]]:
        return [[x, z], [x + w, z], [x + w, z + d], [x, z + d]]

    old = {"a": box(0, 0, 4, 2), "b": box(4, 0, 4, 2), "c": box(20, 0, 2, 2)}
    new = {"a": box(10, 0, 2, 6), "b": box(12, 0, 4, 2), "c": box(20, 0, 2, 2)}
    spots = {
        "inside": (1, 1.5),
        "on the outer wall": (4 - 4, 2),
        "between a and b": (4, 1),
        "outside": (30, 30),
        "in a room that stayed": (21, 1),
        "moved room": (7, 0.5),
    }
    placements = [{"id": k, "x": x, "z": z, "y": 1.0} for k, (x, z) in spots.items()]
    got = {p["id"]: (p["x"], p["z"]) for p in refit_placements(placements, old, new)}
    assert got == {
        "inside": (10.5, 4.5),
        "on the outer wall": (10.0, 6.0),
        "between a and b": (4, 1),
        "outside": (30, 30),
        "in a room that stayed": (21, 1),
        "moved room": (15.0, 0.5),
    }
