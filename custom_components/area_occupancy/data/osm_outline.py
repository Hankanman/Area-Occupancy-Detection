"""A building's corners from the map, as an outline for the floor plan (#948). Pure.

The page reads them from OpenStreetMap's map tiles and sends them here, where
everything else about them is worked out again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, cast

from .floor_plan import (
    MAX_ROOM_POINTS,
    OSM_OUTLINE_KEY,
    OSM_SOURCE,
    clean_building,
    to_mm,
)
from .osm_geometry import (
    Frame,
    Ring,
    area,
    origin_at_corner,
    simplify,
    square_north,
    turn,
)
from .plan_shapes import MIN_EDGE, outline_problem

# A corner this close to the straight wall without it says nothing. No less
# than the shortest wall a plan holds, or a small step drops the whole house.
SIMPLIFY_TOLERANCE: Final = MIN_EDGE
_MIN_AREA: Final = 10.0
_MAX_AREA: Final = 5000.0
# No corner of a house is further than this from the place it's measured from.
_MAX_REACH: Final = 1000.0
# Before simplifying: bounds the work a message can ask for.
MAX_SENT_CORNERS: Final = 500


@dataclass(frozen=True)
class Outline:
    """A building ready to go on the plan."""

    # Square to the page, from the top left of its box.
    points: list[list[float]]
    north: float
    squared: bool
    holes_dropped: bool
    # Where the plan's origin is, as (latitude, longitude).
    anchor: tuple[float, float]


def _number(value: object, limit: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    # Comparing is safe for any int, and false for NaN.
    return float(value) if -limit <= value <= limit else None


def _world(corners: object) -> Ring | None:
    """``[x east, z south]`` corners as (east, north)."""
    if not isinstance(corners, list):
        return None
    items = cast("list[object]", corners)
    if len(items) > MAX_SENT_CORNERS:
        return None
    ring: Ring = []
    for item in items:
        pair = cast("list[object]", item) if isinstance(item, list) else []
        if len(pair) != 2:
            return None
        x, z = _number(pair[0], _MAX_REACH), _number(pair[1], _MAX_REACH)
        if x is None or z is None:
            return None
        ring.append((x, -z))
    return ring if len(ring) >= 3 else None


def outline_from_corners(
    latitude: object, longitude: object, corners: object, holes_dropped: object
) -> Outline | None:
    """The corners around a place as a plan outline, or None if they can't be one."""
    lat, lon = _number(latitude, 90), _number(longitude, 180)
    world = _world(corners)
    if lat is None or lon is None or world is None:
        return None
    if not isinstance(holes_dropped, bool):
        return None
    ring = simplify(world, SIMPLIFY_TOLERANCE)
    if not _MIN_AREA <= area(ring) <= _MAX_AREA or len(ring) > MAX_ROOM_POINTS:
        return None
    squared = square_north(ring)
    north = 0.0 if squared is None else squared
    placed = turn(ring, north)
    left, top = origin_at_corner(placed)
    points = [[to_mm(x - left), to_mm(z - top)] for x, z in placed]
    # Self-crossing, or walls too short for the plan to hold.
    if outline_problem(points) is not None:
        return None
    # The corner (left, top) back in the world: turning is its own inverse
    # here, as ``turn`` is a reflection.
    ((east, north_of),) = turn([(left, top)], north)
    anchor = Frame(lat, lon).to_degrees(east, north_of)
    return Outline(
        points=points,
        north=north,
        squared=squared is not None,
        holes_dropped=holes_dropped,
        anchor=(round(anchor[0], 7), round(anchor[1], 7)),
    )


def _middle(points: list[list[float]]) -> tuple[float, float]:
    """The middle of the box round these corners."""
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    return (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2


def _placed(
    plan: dict[str, Any], outline: Outline
) -> tuple[list[list[float]], tuple[float, float]]:
    """The outline's corners and the origin's place, over the rooms if any.

    Centred on the lowest floor that has rooms indoors; without one, the
    outline's top left is the plan's origin.
    """
    for floor in plan["floors"]:
        corners = [
            point
            for room in floor["rooms"]
            if not room.get("outdoor")
            for point in room["points"]
        ]
        if corners:
            break
    else:
        return outline.points, outline.anchor
    (rx, rz), (ox, oz) = _middle(corners), _middle(outline.points)
    dx, dz = to_mm(rx - ox), to_mm(rz - oz)
    points = [[to_mm(x + dx), to_mm(z + dz)] for x, z in outline.points]
    # The new origin, seen from the old one, back in the world.
    ((east, north),) = turn([(-dx, -dz)], outline.north)
    lat, lon = Frame(*outline.anchor).to_degrees(east, north)
    return points, (round(lat, 7), round(lon, 7))


def set_outline_from(building: dict[str, Any], found: Outline) -> dict[str, Any]:
    """The plan with this building's outline, north and anchor. No room moves."""
    plan = clean_building(building)
    before = plan["settings"]["north"]
    # Replacing an outline: keep what was there before the first one.
    if (old := plan.get(OSM_OUTLINE_KEY)) is not None and old.get("north") == before:
        before = old.get("north_before", 0.0)
    points, anchor = _placed(plan, found)
    plan[OSM_OUTLINE_KEY] = {
        "points": points,
        "source": OSM_SOURCE,
        "starting_point": True,
        # ``settings.north`` is 0 when nobody set it; here it is really known.
        "north": found.north,
        "north_before": before,
        "squared": found.squared,
        "holes_dropped": found.holes_dropped,
    }
    plan["settings"]["north"] = found.north
    plan["geo"] = {"lat": anchor[0], "lon": anchor[1]}
    return plan


def remove_outline_from(building: dict[str, Any]) -> dict[str, Any] | None:
    """The plan without the outline and what came with it, or None without one."""
    plan = clean_building(building)
    outline = plan.pop(OSM_OUTLINE_KEY, None)
    if outline is None:
        return None
    # A north changed since is someone's own and stays.
    if plan["settings"]["north"] == outline.get("north"):
        plan["settings"]["north"] = outline.get("north_before", 0.0)
    plan.pop("geo", None)
    return clean_building(plan)
