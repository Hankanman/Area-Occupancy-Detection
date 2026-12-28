"""The floor plan as other integrations read it (#939).

A versioned, read-only contract, documented in
docs/docs/technical/floor-plan-api.md. It is built field by field, never by
copying the stored plan, so nothing reaches a consumer unless it is named
here: a plan drawn in NeonPlan 3D carries much more than its geometry.

Unknown is ``None`` and an assumed value is flagged ``*_assumed``. Within a
schema version keys are only added, never removed, renamed or given another
meaning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, Final, cast

from homeassistant.core import valid_entity_id

from ..geometry import signed_area
from .building import DEFAULT_FLOOR_HEIGHT, MAX_COORD
from .links import dicts, room_beyond, wall_reach
from .openings import opening_line
from .placements import number, text

# This document's own version, not the Store's: it starts at 2, as #939 asks.
# Adding a key keeps it; anything a consumer could break on raises it.
DOCUMENT_VERSION: Final = 2

_UNITS: Final = {"length": "m", "area": "m2", "angle": "degrees"}
_AXES: Final = {
    "x": "right on the plan",
    "z": "down the plan",
    "y": "up, from the floor's own level",
    "rotation": "clockwise on the plan, 0 facing down it (+z)",
    "north": "clockwise from the top of the plan",
}
# NeonPlan's two built-in staircases, by the shape this document calls them.
_STAIRS: Final = {"stairs": "straight", "stairs_u": "u"}
# NextFloor keeps the shape of its one staircase in ``stair``.
_STAIR_SHAPES: Final = frozenset(
    {"straight", "quarter", "l", "half", "u", "spiral", "three_quarter"}
)
# A placement's fields, and what the page's view of it calls each.
_PLACEMENT: Final = {
    "id": "id",
    "floor_id": "floor_id",
    "room_id": "room_id",
    "area_id": "area_id",
    "ha_area_id": "ha_area_id",
    "device_id": "device_id",
    "entity_id": "entity_id",
    "name": "name",
    "kind": "kind",
    "kind_assumed": "kind_default",
    "radios": "radios",
    "x": "x",
    "z": "z",
    "position_assumed": "estimated",
    "y": "y",
    "rotation": "rotation",
    "fov": "fov",
    "fov_assumed": "fov_default",
    "reach": "reach",
    "reach_assumed": "reach_default",
    "orphaned": "orphaned",
    "disabled": "disabled",
}


def select_floors(floors: list[dict[str, Any]], floor_id: str) -> list[dict[str, Any]]:
    """The floors with this plan id, else those standing for this HA floor."""
    return [f for f in floors if f["id"] == floor_id] or [
        f for f in floors if f["ha_floor"] == floor_id
    ]


def _entity(value: object) -> str | None:
    """An entity id; NeonPlan also writes "none", for no entity."""
    return value if isinstance(value, str) and valid_entity_id(value) else None


def _within(value: object) -> float | None:
    """A number no further from nothing than a home is big."""
    found = number(value)
    return found if found is not None and abs(found) <= MAX_COORD else None


def _size(value: object) -> float | None:
    found = _within(value)
    return found if found is not None and found > 0 else None


def _turn(value: object) -> float | None:
    """An angle within one turn."""
    found = number(value)
    return None if found is None else round(found % 360.0, 3) % 360.0


def _floor(floor: Mapping[str, Any], own_plan: bool) -> dict[str, Any]:
    return {
        "id": floor["id"],
        "name": floor["name"],
        "ha_floor_id": floor["ha_floor"],
        "elevation": floor["elevation"],
        # AOD has nowhere to draw it: it is the HA floor's level in storeys.
        "elevation_assumed": own_plan or floor.get("elevation_assumed") is True,
        "height": floor["height"],
        "height_assumed": floor["height"] == DEFAULT_FLOOR_HEIGHT,
    }


def _room(floor_id: str, room: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "id": room["id"],
        "floor_id": floor_id,
        "name": room["name"],
        "area_id": room["area_id"],
        "outline": [list(point) for point in room["points"]],
        "area_m2": round(abs(signed_area(room["points"])), 2),
        "measured": room.get("measured") is True,
    }
    if room.get("outdoor") is True:
        out["outdoor"] = True
    return out


def _side(room: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        "room_id": room["id"] if room else None,
        "area_id": room.get("area_id") if room else None,
    }


def _openings(
    floor: Mapping[str, Any], reach: float, own_plan: bool
) -> list[dict[str, Any]]:
    rooms = {r["id"]: r for r in floor["rooms"]}
    outlines = {room_id: r["points"] for room_id, r in rooms.items()}
    # Free-standing walls (NeonPlan's), by their two ends.
    walls = {
        w["id"]: (w.get("a"), w.get("b"))
        for w in dicts(floor.get("walls"))
        if isinstance(w.get("id"), str)
    }
    out: list[dict[str, Any]] = []
    for item in dicts(floor.get("openings")):
        room_id = item.get("room_id")
        room = rooms.get(room_id) if isinstance(room_id, str) else None
        if item.get("wall"):
            # A partition stands inside one room: it is on both sides.
            far = room
        else:
            others = [r for r in rooms.values() if r is not room]
            far = room_beyond(item, room, others, reach) if room else None
        line = opening_line(item, outlines, walls)
        sill, height = number(item.get("sill")), _size(item.get("height"))
        contact = _entity(item.get("contact"))
        second = _entity(item.get("contact2")) if item.get("leaves") == 2 else None
        out.append(
            {
                "id": text(item.get("id")),
                "floor_id": floor["id"],
                "type": text(item.get("type")),
                "style": text(item.get("style")),
                "x": line[0][0] if line else None,
                "z": line[0][1] if line else None,
                "ends": [list(end) for end in line[1]] if line else None,
                "width": line[2] if line else None,
                "sill": sill,
                "height": height,
                # AOD's editor never asks: it fills in usual sizes.
                "vertical_assumed": own_plan and (sill, height) != (None, None),
                # The whole door: guessed from the neighbour settings.
                "assumed": item.get("assumed") is True,
                "sides": [_side(room), _side(far)],
                "contact_entity_id": contact,
                # One setting for both leaves' sensors.
                "contact_inverted": (contact or second) is not None
                and item.get("contact_invert") is True,
                "second_contact_entity_id": second,
                # The blind over it, or a garage door's own motor: not a contact.
                "cover_entity_id": _entity(item.get("cover")),
            }
        )
    return out


def _stair(floor_id: str, item: Mapping[str, Any]) -> dict[str, Any] | None:
    shape = _STAIRS.get(str(item.get("type")))
    x, z = _within(item.get("x")), _within(item.get("z"))
    if shape is None or x is None or z is None:
        return None
    stair = item.get("stair")
    if item.get("type") == "stairs" and isinstance(stair, Mapping):
        own = cast("Mapping[str, object]", stair).get("shape")
        shape = own if isinstance(own, str) and own in _STAIR_SHAPES else shape
    width, depth = _size(item.get("w")), _size(item.get("d"))
    rotation = _turn(item.get("rotation"))
    outline = None
    if width is not None and depth is not None and rotation is not None:
        # Its footprint as NeonPlan turns it: about its middle, clockwise.
        cos, sin = math.cos(math.radians(rotation)), math.sin(math.radians(rotation))
        outline = [
            [
                round(x + dx * cos - dz * sin, 3) + 0.0,
                round(z + dx * sin + dz * cos, 3) + 0.0,
            ]
            for dx, dz in (
                (-width / 2, -depth / 2),
                (width / 2, -depth / 2),
                (width / 2, depth / 2),
                (-width / 2, depth / 2),
            )
        ]
    mount = _within(item.get("mount_y"))
    return {
        "id": text(item.get("id")),
        "floor_id": floor_id,
        "shape": shape,
        "x": x,
        "z": z,
        "y": 0.0 if mount is None else mount,
        "rotation": rotation,
        "width": width,
        "depth": depth,
        "height": _size(item.get("h")),
        "outline": outline,
    }


def _stairs(
    building: Mapping[str, Any], floors: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]] | None:
    """These floors' staircases, or None when the plan can't hold any.

    The whole plan says which, so asking for one floor doesn't change it.
    """
    if not any(isinstance(f.get("furniture"), list) for f in building["floors"]):
        return None
    return [
        stair
        for floor in floors
        for item in dicts(floor.get("furniture"))
        if (stair := _stair(floor["id"], item)) is not None
    ]


def plan_document(
    building: Mapping[str, Any],
    floors: Sequence[Mapping[str, Any]],
    placements: Sequence[Mapping[str, Any]],
    *,
    source: str,
) -> dict[str, Any]:
    """The plan's part of the document.

    ``building`` is a cleaned plan (clean_building), ``floors`` those of its
    floors to give, ``placements`` what ``placements_view`` says of theirs,
    and ``source`` "aod", "neonplan", "nextfloor" or "none".
    """
    own_plan = source == "aod"
    reach = wall_reach(building)
    north = None if source == "none" else number(building["settings"].get("north"))
    listed: list[dict[str, Any]] = []
    for view in placements:
        item = {key: view[name] for key, name in _PLACEMENT.items()}
        item["kind_assumed"] = item["kind"] is not None and item["kind_assumed"]
        listed.append(item)
    return {
        "schema_version": DOCUMENT_VERSION,
        "source": source,
        "units": dict(_UNITS),
        "axes": dict(_AXES),
        "north": north,
        # 0 is what a plan holds when nobody set it.
        "north_assumed": north == 0,
        "floors": [_floor(f, own_plan) for f in floors],
        "rooms": [_room(f["id"], r) for f in floors for r in f["rooms"]],
        "openings": [o for f in floors for o in _openings(f, reach, own_plan)],
        "placements": listed,
        "stairs": _stairs(building, floors),
    }
