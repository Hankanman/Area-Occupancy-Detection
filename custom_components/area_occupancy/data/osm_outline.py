"""The building in a Nominatim reply, as an outline for the floor plan (#948). Pure.

The reply is a stranger's data: anything malformed is left out, never raised.
See docs/docs/technical/floor-plan-format.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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
    contains_origin,
    distance_from_origin,
    origin_at_corner,
    simplify,
    square_north,
    turn,
)
from .plan_shapes import MIN_EDGE, outline_problem

# Further than this from the point asked about, it isn't the house.
SEARCH_RADIUS: Final = 50
# The server is sent the place rounded, to about 1 m: any coarser and a
# terrace answers with next door.
SENT_DECIMALS: Final = 5
# A corner this close to the straight wall without it says nothing. No less
# than the shortest wall a plan holds, or a small step drops the whole house.
SIMPLIFY_TOLERANCE: Final = MIN_EDGE
_MIN_AREA: Final = 10.0
_MAX_AREA: Final = 5000.0
# No corner of a building near the point is further off than this.
_MAX_REACH: Final = 1000.0
# Bounds on the work a reply can ask for.
_MAX_PARTS: Final = 100
_MAX_NODES: Final = 400
_MAX_LABEL: Final = 64

type _Path = list[tuple[float, float]]
"""Places as (latitude, longitude)."""


@dataclass(frozen=True)
class Footprint:
    """One part of the building: its outer walls."""

    ring: _Path
    holes_dropped: bool


@dataclass(frozen=True)
class Found:
    """What a reply holds that could be the house."""

    # Empty when what was found isn't a building with an outline.
    parts: list[Footprint]
    house_number: str | None
    name: str | None


@dataclass(frozen=True)
class Candidate:
    """The building the user is asked about."""

    # On its own plan: square to the page, from the top left of its box.
    points: list[list[float]]
    # The same corners as [latitude, longitude], to draw on a map.
    outline: list[list[float]]
    north: float
    squared: bool
    area_m2: float
    house_number: str | None
    name: str | None
    holes_dropped: bool
    # Where the plan's origin is, as (latitude, longitude). Never sent.
    anchor: tuple[float, float]


def request_params(lat: float, lon: float) -> dict[str, str]:
    """What Nominatim's ``reverse`` is asked: the building at a point."""
    return {
        "lat": f"{lat:.{SENT_DECIMALS}f}",
        "lon": f"{lon:.{SENT_DECIMALS}f}",
        "format": "jsonv2",
        "zoom": "18",
        "layer": "address",
        "polygon_geojson": "1",
        "extratags": "1",
        "addressdetails": "1",
    }


def _mapping(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _list(value: object, limit: int) -> list[Any]:
    """A list no longer than ``limit``, else nothing: half a shape is wrong."""
    if not isinstance(value, list):
        return []
    items = cast("list[Any]", value)
    return items if len(items) <= limit else []


def _degrees(value: object, limit: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    # Comparing is safe for any int, and false for NaN.
    return float(value) if -limit <= value <= limit else None


def _ring(positions: object) -> _Path | None:
    """A closed GeoJSON ring's places, or None if it can't be read."""
    path: _Path = []
    for raw in _list(positions, _MAX_NODES):
        # GeoJSON says longitude first.
        position = _list(raw, 3)
        if len(position) < 2:
            return None
        lon, lat = _degrees(position[0], 180), _degrees(position[1], 90)
        if lat is None or lon is None:
            return None
        path.append((lat, lon))
    return path if len(path) >= 4 and path[0] == path[-1] else None


def _footprints(geometry: dict[str, Any]) -> list[Footprint]:
    """The outer walls in a Polygon or MultiPolygon; nothing from the rest."""
    kind = geometry.get("type")
    coordinates: object = geometry.get("coordinates")
    if kind == "Polygon":
        polygons: list[Any] = [coordinates]
    elif kind == "MultiPolygon":
        polygons = _list(coordinates, _MAX_PARTS)
    else:
        return []
    found: list[Footprint] = []
    for polygon in polygons:
        rings = _list(polygon, _MAX_PARTS)
        if rings and (ring := _ring(rings[0])) is not None:
            found.append(Footprint(ring, len(rings) > 1))
    return found


def _label(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    # Nothing unprintable, a lone surrogate included.
    return "".join(c for c in value if c.isprintable()).strip()[:_MAX_LABEL] or None


def parse_reply(reply: object) -> Found | None:
    """What a ``reverse`` reply holds, or None if it isn't one.

    Only the outline, the house number and the name are taken: the rest of
    the address is never kept.
    """
    result = _mapping(reply)
    # Its answer for open sea, or anywhere else with nothing mapped.
    if result.get("error") == "Unable to geocode":
        return Found([], None, None)
    geometry: object = result.get("geojson")
    if not isinstance(geometry, dict):
        return None
    tagged: object = _mapping(result.get("extratags")).get("building")
    # A football pitch is a polygon too.
    building = result.get("category") == "building" or tagged not in (None, "no")
    address = _mapping(result.get("address"))
    return Found(
        _footprints(cast("dict[str, Any]", geometry)) if building else [],
        _label(address.get("house_number")),
        _label(result.get("name")) or _label(address.get("house_name")),
    )


def _candidate(
    footprint: Footprint, found: Found, frame: Frame, world: Ring
) -> Candidate | None:
    """The footprint as a plan outline, or None if it can't be one."""
    ring = simplify(world, SIMPLIFY_TOLERANCE)
    size = area(ring)
    if not _MIN_AREA <= size <= _MAX_AREA or len(ring) > MAX_ROOM_POINTS:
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
    lat, lon = frame.to_degrees(east, north_of)
    return Candidate(
        points=points,
        outline=[[round(d, 7) for d in frame.to_degrees(*p)] for p in ring],
        north=north,
        squared=squared is not None,
        area_m2=round(size, 1),
        house_number=found.house_number,
        name=found.name,
        holes_dropped=footprint.holes_dropped,
        anchor=(round(lat, 7), round(lon, 7)),
    )


def pick_building(found: Found, lat: float, lon: float) -> Candidate | None:
    """The part holding the point, else the nearest within reach; or None."""
    frame = Frame(lat, lon)
    near: list[tuple[bool, float, int, Footprint, Ring]] = []
    for index, footprint in enumerate(found.parts):
        # The far side of the Earth projects near too, so check through it first.
        if any(frame.chord(*p) > _MAX_REACH for p in footprint.ring):
            continue
        world: Ring = []
        for place in footprint.ring:
            point = frame.to_metres(*place)
            # A repeated node is a wall of no length.
            if not world or math.dist(point, world[-1]) > 0.001:
                world.append(point)
        if len(world) > 1 and math.dist(world[0], world[-1]) <= 0.001:
            _ = world.pop()
        if len(world) < 3:
            continue
        distance = distance_from_origin(world)
        inside = contains_origin(world)
        if inside or distance <= SEARCH_RADIUS:
            near.append((not inside, distance, index, footprint, world))
    for *_, footprint, world in sorted(near, key=lambda item: item[:3]):
        if (candidate := _candidate(footprint, found, frame, world)) is not None:
            return candidate
    return None


def _middle(points: list[list[float]]) -> tuple[float, float]:
    """The middle of the box round these corners."""
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    return (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2


def _placed(
    plan: dict[str, Any], candidate: Candidate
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
        return candidate.points, candidate.anchor
    (rx, rz), (ox, oz) = _middle(corners), _middle(candidate.points)
    dx, dz = to_mm(rx - ox), to_mm(rz - oz)
    points = [[to_mm(x + dx), to_mm(z + dz)] for x, z in candidate.points]
    # The new origin, seen from the old one, back in the world.
    ((east, north),) = turn([(-dx, -dz)], candidate.north)
    lat, lon = Frame(*candidate.anchor).to_degrees(east, north)
    return points, (round(lat, 7), round(lon, 7))


def set_outline_from(building: dict[str, Any], candidate: Candidate) -> dict[str, Any]:
    """The plan with this building's outline, north and anchor. No room moves."""
    plan = clean_building(building)
    before = plan["settings"]["north"]
    # Replacing an outline: keep what was there before the first one.
    if (old := plan.get(OSM_OUTLINE_KEY)) is not None and old.get("north") == before:
        before = old.get("north_before", 0.0)
    points, anchor = _placed(plan, candidate)
    plan[OSM_OUTLINE_KEY] = {
        "points": points,
        "source": OSM_SOURCE,
        "starting_point": True,
        # ``settings.north`` is 0 when nobody set it; here it is really known.
        "north": candidate.north,
        "north_before": before,
        "squared": candidate.squared,
        "holes_dropped": candidate.holes_dropped,
    }
    plan["settings"]["north"] = candidate.north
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
