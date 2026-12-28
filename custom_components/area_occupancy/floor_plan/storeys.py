"""Rooms drawn on another floor than their area is on (#1194).

A plan keeps each room on the floor it was drawn on. When its area moves to
another floor in Home Assistant the two disagree, and only a person knows
which is right: a drawing may differ on purpose. So it is offered, on the
card that offers neighbours, and can be dismissed there.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from ..geometry import finite
from .building import (
    PlanContext,
    clean_building,
    drop_if_empty,
    floor_order,
    floor_to_use,
    is_home_floor,
)
from .links import dicts, floor_key
from .openings import drop_stray_guesses
from .placements import rooms_holding
from .shapes import overlaps

# Room left beside the other rooms, and the grid it is put on, as the page
# does for a new room.
_CLEAR = 0.5
_GRID = 0.1


def _misplaced(
    building: dict[str, Any], context: PlanContext
) -> dict[str, tuple[str, str]]:
    """Areas drawn only on other floors than their own: (drawn on, belongs on).

    The first is the plan's floor by name, the second Home Assistant's by id.
    An area with any room on its own floor is where it should be: a stairwell
    is drawn on two. Nothing is said of an area on no floor, of one drawn on
    two others, or of a floor that never was one of Home Assistant's (an
    imported loft). The home floor counts: it held areas on no floor.
    """
    drawn: dict[str, dict[str, dict[str, Any]]] = {}
    for floor in dicts(building.get("floors")):
        for room in dicts(floor.get("rooms")):
            area_id = room.get("area_id")
            if isinstance(area_id, str) and area_id in context.areas:
                drawn.setdefault(area_id, {})[floor["id"]] = floor
    found: dict[str, tuple[str, str]] = {}
    for area_id, floors in drawn.items():
        wanted = context.areas[area_id][1]
        if wanted is None or wanted not in context.floors or len(floors) > 1:
            continue
        (floor,) = floors.values()
        bound = floor["ha_floor"]
        if bound == wanted or (bound is None and not is_home_floor(floor)):
            continue
        name = context.floors[bound][0] if bound in context.floors else floor["name"]
        found[area_id] = (name, wanted)
    return found


def floor_suggestions(
    building: dict[str, Any], context: PlanContext, skip: set[str]
) -> list[dict[str, Any]]:
    """The areas to offer to move to their own floor, less those dismissed.

    ``area_name``, ``from`` and ``to`` are Home Assistant's names, as the
    area may be one AOD doesn't track.
    """
    return [
        {
            "kind": "floor",
            "areas": [area_id],
            "area_name": context.areas[area_id][0],
            "from": drawn,
            "to": context.floors[wanted][0],
            "key": key,
        }
        for area_id, (drawn, wanted) in sorted(_misplaced(building, context).items())
        if (key := floor_key(area_id, wanted)) not in skip
    ]


def _aside(
    moving: Sequence[Sequence[Sequence[float]]],
    there: Sequence[Sequence[Sequence[float]]],
) -> float:
    """How far right the rooms must go to be clear of those already there."""
    if not any(overlaps(room, other) for room in moving for other in there):
        return 0.0
    right = max(p[0] for room in there for p in room)
    left = min(p[0] for room in moving for p in room)
    return round(math.ceil((right + _CLEAR - left) / _GRID) * _GRID, 3)


def move_to_own_floor(
    building: dict[str, Any], area_id: str, context: PlanContext
) -> tuple[dict[str, Any], bool] | None:
    """The plan with an area's rooms on its own floor, or None if they are.

    The rooms keep their outlines and their place, as floors share one set of
    axes, unless other rooms are there: then they go to the right of them all,
    and the second value is True. Their doors, windows and the devices in them
    go too. A device between one of them and a room that stays, stays.
    """
    plan = clean_building(building)
    if area_id not in _misplaced(plan, context):
        return None
    source = next(
        f for f in plan["floors"] if any(r["area_id"] == area_id for r in f["rooms"])
    )
    target = floor_to_use(plan, context.floor_for(area_id))
    moving = [r for r in source["rooms"] if r["area_id"] == area_id]
    ids = {r["id"] for r in moving}
    outlines = {r["id"]: r["points"] for r in source["rooms"]}
    dx = _aside([r["points"] for r in moving], [r["points"] for r in target["rooms"]])

    def goes(kind: str, item: object) -> bool:
        for held in dicts([item]):
            if kind == "rooms":
                return held["id"] in ids
            if kind == "openings":
                # One in a free-standing wall is on no room's.
                room_id = held.get("room_id")
                on_room = isinstance(room_id, str) and not held.get("wall")
                return on_room and room_id in ids
            x, z = finite(held.get("x")), finite(held.get("z"))
            if x is not None and z is not None:
                rooms = set(rooms_holding(outlines, x, z))
                return bool(rooms) and rooms <= ids
        return False

    for kind in ("rooms", "openings", "placements"):
        items: list[Any] = source[kind]
        taken = [i for i in items if goes(kind, i)]
        source[kind] = [i for i in items if not goes(kind, i)]
        if kind == "placements":
            taken = [{**p, "x": round(p["x"] + dx, 3) + 0.0} for p in taken]
        target[kind] = [*target[kind], *taken]
    for room in moving:
        room["points"] = [[round(x + dx, 3) + 0.0, z] for x, z in room["points"]]
    drop_if_empty(plan, source)
    plan["floors"] = sorted(plan["floors"], key=floor_order)
    return drop_stray_guesses(plan), dx != 0.0
