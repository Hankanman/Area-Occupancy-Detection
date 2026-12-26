"""Tests for putting a floor's rooms back to the sketch (#930)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from custom_components.area_occupancy.floor_plan.building import (
    clean_building,
    more_to_lose,
    resketch_floor,
)

TRACKED = {"hall", "study", "bed"}


def _square(x: float, z: float, size: float = 4.0) -> list[list[float]]:
    return [[x, z], [x + size, z], [x + size, z + size], [x, z + size]]


def _door(door_id: str, room_id: str) -> dict[str, Any]:
    return {
        "id": door_id,
        "room_id": room_id,
        "edge": 0,
        "offset": 2.0,
        "width": 0.9,
        "type": "door",
    }


def _plan() -> dict[str, Any]:
    hall = {"id": "hall", "area_id": "hall", "name": "Hall", "measured": True}
    shed = {"id": "shed", "area_id": None, "name": "Shed", "measured": True}
    study = {"id": "study", "area_id": "study", "name": "Study"}
    return clean_building(
        {
            "floors": [
                {
                    "id": "ground",
                    "ha_floor": "ground",
                    "rooms": [
                        {**hall, "points": _square(0, 0)},
                        {**shed, "points": _square(10, 0)},
                        {**study, "points": _square(0, 10)},
                        # The hall's second room, and an area AOD doesn't track.
                        {**hall, "id": "hall-2", "points": _square(30, 0)},
                        {
                            **shed,
                            "id": "loo",
                            "area_id": "loo",
                            "points": _square(40, 0),
                        },
                    ],
                    "openings": [_door("d1", "hall"), _door("d2", "shed")],
                    "placements": [
                        {"id": "p", "device_id": "x", "x": 9, "z": 9},
                        {"id": "in", "device_id": "y", "x": 1, "z": 3},
                        {"id": "shed", "device_id": "z", "x": 11, "z": 1},
                    ],
                },
                {
                    "id": "first",
                    "ha_floor": "first",
                    "rooms": [
                        {
                            "id": "bed",
                            "area_id": "bed",
                            "name": "Bed",
                            "points": _square(0, 0),
                        }
                    ],
                    "openings": [_door("d3", "bed")],
                },
            ]
        }
    )


def test_only_the_rooms_given_are_reset() -> None:
    before = _plan()
    kept = copy.deepcopy(before)
    after, problem = resketch_floor(
        before, "ground", {"hall": _square(4, 5, 2)}, TRACKED
    )
    assert problem is None
    assert before == kept
    ground = next(f for f in after["floors"] if f["id"] == "ground")
    hall, shed = ground["rooms"][:2]
    assert hall["points"] == _square(4, 5, 2)
    assert "measured" not in hall
    assert hall["area_id"] == "hall"
    # The untracked room, its door and the other floor stay.
    was = next(f for f in kept["floors"] if f["id"] == "ground")
    assert shed == was["rooms"][1]
    assert [o["id"] for o in ground["openings"]] == ["d2"]
    # A device in the hall keeps its place within it; the others stay.
    far, inside, shed_one = ground["placements"]
    assert (inside["x"], inside["z"]) == (4.5, 6.5)
    assert [far, shed_one] == [was["placements"][0], was["placements"][2]]
    assert [f for f in after["floors"] if f["id"] == "first"] == [
        f for f in kept["floors"] if f["id"] == "first"
    ]


@pytest.mark.parametrize(
    ("floor_id", "outlines", "says"),
    [
        ("attic", {"hall": _square(0, 0)}, "No such floor"),
        ("ground", {}, "aren't all on that floor"),
        ("ground", {"bed": _square(0, 0)}, "aren't all on that floor"),
        ("ground", {"shed": _square(20, 0)}, "Only a tracked area's room"),
        ("ground", {"hall-2": _square(20, 0)}, "Only a tracked area's room"),
        ("ground", {"loo": _square(20, 0)}, "Only a tracked area's room"),
        ("ground", {"hall": _square(8, 0)}, "Hall: It overlaps Shed"),
        ("ground", {"hall": [[0, 0], [1, 0], [2, 0]]}, "Hall: "),
    ],
)
def test_all_or_nothing(
    floor_id: str, outlines: dict[str, list[list[float]]], says: str
) -> None:
    after, problem = resketch_floor(_plan(), floor_id, outlines, TRACKED)
    assert problem is not None
    assert says in problem
    assert after == _plan()


def test_rooms_are_checked_against_each_others_new_places() -> None:
    """Two rooms may swap places, but not both take one."""
    swap = {"hall": _square(0, 10), "study": _square(0, 0)}
    after, problem = resketch_floor(_plan(), "ground", swap, TRACKED)
    assert problem is None
    ground = next(f for f in after["floors"] if f["id"] == "ground")
    assert {r["id"]: r["points"] for r in ground["rooms"] if r["id"] in swap} == swap
    both = {"hall": _square(20, 0), "study": _square(21, 0)}
    assert resketch_floor(_plan(), "ground", both, TRACKED)[1] is not None


@pytest.mark.parametrize(
    ("rooms", "openings", "measured", "more"),
    [
        ({"hall"}, {"d1"}, {"hall"}, False),
        ({"hall"}, {"d1", "gone"}, {"hall", "gone"}, False),
        ({"hall"}, set(), {"hall"}, True),
        ({"hall"}, {"d1"}, set(), True),
        ({"study"}, set(), set(), False),
    ],
)
def test_more_to_lose_than_was_asked_about(
    rooms: set[str], openings: set[str], measured: set[str], more: bool
) -> None:
    assert more_to_lose(_plan(), "ground", rooms, openings, measured) is more
