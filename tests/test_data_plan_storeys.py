"""Tests for rooms drawn on another floor than their area is on (#1194)."""

from __future__ import annotations

import copy
from typing import Any

from custom_components.area_occupancy.floor_plan.building import (
    HOME_FLOOR_ID,
    PlanContext,
)
from custom_components.area_occupancy.floor_plan.links import (
    dismissed,
    suggestion_key,
    with_dismissed,
)
from custom_components.area_occupancy.floor_plan.storeys import (
    floor_suggestions,
    move_to_own_floor,
)

FLOORS: dict[str, tuple[str, int | None]] = {
    "ground": ("Ground Floor", 0),
    "first": ("First Floor", 1),
}


def _context(**floors: str | None) -> PlanContext:
    areas = {a: (a.title(), floor) for a, floor in floors.items()}
    return PlanContext(areas, FLOORS, "Our House")


def _square(x: float, size: float = 3) -> list[list[float]]:
    return [[x, 0.0], [x + size, 0.0], [x + size, size], [x, size]]


def _room(room_id: str, area_id: str | None, x: float) -> dict[str, Any]:
    return {"id": room_id, "name": room_id, "area_id": area_id, "points": _square(x)}


def _floor(
    floor_id: str, ha_floor: str | None, *rooms: dict[str, Any], **more: Any
) -> dict[str, Any]:
    return {
        "id": floor_id,
        "name": f"Drawn {floor_id}",
        "elevation": 2.5 if floor_id == "first" else 0.0,
        "height": 2.5,
        "ha_floor": ha_floor,
        "rooms": list(rooms),
        "openings": [],
        "placements": [],
        **more,
    }


def _plan(*floors: dict[str, Any]) -> dict[str, Any]:
    return {"version": 2, "floors": list(floors)}


def _on(plan: dict[str, Any], floor_id: str, key: str = "rooms") -> list[str]:
    return [i["id"] for f in plan["floors"] if f["id"] == floor_id for i in f[key]]


def test_only_a_room_on_the_wrong_floor_is_offered() -> None:
    plan = _plan(
        _floor(
            "ground",
            "ground",
            _room("den", "den", 0),
            _room("hall", "hall", 3),
            _room("stairs", "stairs", 6),
            _room("shed", None, 9),
            _room("nowhere", "nowhere", 12),
        ),
        _floor("first", "first", _room("stairs-2", "stairs", 6)),
        _floor("loft", None, _room("loft", "loft", 0)),
    )
    context = _context(
        den="first", hall="ground", stairs="first", nowhere=None, loft="first"
    )
    [offer] = floor_suggestions(plan, context, set())
    assert offer == {
        "kind": "floor",
        "areas": ["den"],
        "area_name": "Den",
        "from": "Ground Floor",
        "to": "First Floor",
        "key": "floor:den|first",
    }
    for area_id in ("hall", "stairs", "nowhere", "loft", "gone"):
        assert move_to_own_floor(plan, area_id, context) is None


def test_a_floor_added_later_or_made_again_is_offered() -> None:
    home = _plan(_floor(HOME_FLOOR_ID, None, _room("den", "den", 0)))
    old = _plan(_floor("old", "old", _room("den", "den", 0)))
    for plan, name in ((home, f"Drawn {HOME_FLOOR_ID}"), (old, "Drawn old")):
        [offer] = floor_suggestions(plan, _context(den="first"), set())
        assert offer["from"] == name
        moved = move_to_own_floor(plan, "den", _context(den="first"))
        assert moved is not None
        # The floor with nothing left on it goes; the new one is made.
        assert [f["id"] for f in moved[0]["floors"]] == ["first"]
        assert moved[1] is False


def test_a_moved_room_takes_its_doors_windows_and_devices() -> None:
    def opening(oid: str, room_id: str, **more: Any) -> dict[str, Any]:
        place = {"edge": 0, "offset": 1.5, "width": 0.8, "type": "door"}
        return {"id": oid, "room_id": room_id, **place, **more}

    plan = _plan(
        _floor(
            "ground",
            "ground",
            _room("den", "den", 0),
            _room("hall", "hall", 3),
            openings=[
                opening("mine", "den"),
                opening("theirs", "hall"),
                opening("odd", "den") | {"room_id": ["den"]},
                opening("guess", "den", edge=1, assumed=True, between=["den", "hall"]),
            ],
            placements=[
                {"id": "in", "entity_id": "light.a", "x": 1.0, "z": 1.0},
                {"id": "between", "entity_id": "light.b", "x": 3.0, "z": 1.0},
                {"id": "away", "entity_id": "light.c", "x": 4.0, "z": 1.0},
                {"id": "outside", "entity_id": "light.d", "x": 40.0, "z": 1.0},
            ],
        )
    )
    before = copy.deepcopy(plan)
    moved = move_to_own_floor(plan, "den", _context(den="first", hall="ground"))
    assert plan == before  # the caller's plan is left alone
    assert moved is not None
    building, aside = moved
    assert aside is False
    assert (_on(building, "ground"), _on(building, "first")) == (["hall"], ["den"])
    assert _on(building, "first", "openings") == ["mine"]
    assert _on(building, "ground", "openings") == ["theirs", "odd"]
    assert _on(building, "first", "placements") == ["in"]
    assert _on(building, "ground", "placements") == ["between", "away", "outside"]
    [room] = building["floors"][1]["rooms"]
    assert room["points"] == _square(0)


def test_a_room_whose_place_is_taken_goes_beside_the_others() -> None:
    plan = _plan(
        _floor(
            "ground",
            "ground",
            _room("den", "den", 0),
            placements=[{"id": "p", "entity_id": "light.a", "x": 1.0, "z": 1.0}],
        ),
        _floor("first", "first", _room("bed", "bed", 1), _room("bath", "bath", 4)),
    )
    context = _context(den="first", bed="first", bath="first")
    moved = move_to_own_floor(plan, "den", context)
    assert moved is not None
    building, aside = moved
    assert aside is True
    [floor] = building["floors"]
    assert floor["rooms"][-1]["points"] == _square(7.5)
    assert [p["x"] for p in floor["placements"]] == [8.5]
    # Touching walls is not overlapping: such a room keeps its place.
    plan["floors"][1]["rooms"] = [_room("bed", "bed", 3)]
    moved = move_to_own_floor(plan, "den", context)
    assert moved is not None
    assert moved[1] is False


def test_an_offer_dismissed_stays_so_until_the_area_moves_again() -> None:
    plan = _plan(_floor("ground", "ground", _room("den", "den", 0)))
    [offer] = floor_suggestions(plan, _context(den="first"), set())
    plan = with_dismissed(plan, offer["key"], set())
    # Kept though AOD doesn't track the area, when another is dismissed.
    plan = with_dismissed(plan, suggestion_key("add", "a", "b"), {"a", "b"})
    assert floor_suggestions(plan, _context(den="first"), dismissed(plan)) == []
    other = PlanContext(
        {"den": ("Den", "loft")}, {**FLOORS, "loft": ("Loft", 2)}, "Our House"
    )
    assert len(floor_suggestions(plan, other, dismissed(plan))) == 1
