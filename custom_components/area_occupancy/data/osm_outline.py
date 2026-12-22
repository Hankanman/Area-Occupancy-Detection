"""Buildings from an Overpass reply, as outlines for the floor plan (#948). Pure.

The reply is a stranger's data: anything malformed is left out, never raised.
See docs/docs/technical/floor-plan-format.md.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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

SEARCH_RADIUS: Final = 50
# The server is sent the place rounded (about 11 m), and asked for a circle
# wide enough that nothing within SEARCH_RADIUS of the exact place is missed:
# rounding moves it 7.9 m at the most.
SENT_DECIMALS: Final = 4
_ASKED_RADIUS: Final = 60
# A corner this close to the straight wall without it says nothing. No less
# than the shortest wall a plan holds, or a small step drops the whole house.
SIMPLIFY_TOLERANCE: Final = MIN_EDGE
MAX_CANDIDATES: Final = 20
_MIN_AREA: Final = 10.0
_MAX_AREA: Final = 5000.0
# No corner of a building near the point is further off than this.
_MAX_REACH: Final = 1000.0
# Bounds on the work a reply can ask for.
_MAX_ELEMENTS: Final = 500
_MAX_MEMBERS: Final = 100
_MAX_NODES: Final = 400
_MAX_LABEL: Final = 64

type _Path = list[tuple[float, float]]
"""Places as (latitude, longitude)."""


@dataclass(frozen=True)
class Footprint:
    """One outer ring of one building, as OpenStreetMap has it."""

    ring: _Path
    house_number: str | None
    name: str | None
    holes_dropped: bool


@dataclass(frozen=True)
class Candidate:
    """A building the user can pick."""

    # On its own plan: square to the page, from the top left of its box.
    points: list[list[float]]
    # North up, around the searched point: to show the candidates together.
    map_points: list[list[float]]
    north: float
    squared: bool
    area_m2: float
    distance_m: float
    contains_point: bool
    house_number: str | None
    name: str | None
    holes_dropped: bool
    # Where the plan's origin is, as (latitude, longitude). Never sent.
    anchor: tuple[float, float]


def build_query(lat: float, lon: float) -> str:
    """The Overpass QL for the buildings around a point, with their geometry."""
    place = f"{lat:.{SENT_DECIMALS}f},{lon:.{SENT_DECIMALS}f}"
    around = f"(around:{_ASKED_RADIUS},{place})"
    return (
        "[out:json][timeout:20][maxsize:16777216];"
        f'(way["building"]{around};relation["building"]{around};);'
        "out geom;"
    )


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


def _path(geometry: object) -> _Path | None:
    """A way's places, or None if any of them can't be read."""
    path: _Path = []
    for node in _list(geometry, _MAX_NODES):
        lat = _degrees(_mapping(node).get("lat"), 90)
        lon = _degrees(_mapping(node).get("lon"), 180)
        if lat is None or lon is None:
            return None
        path.append((lat, lon))
    return path if len(path) >= 2 else None


def _loops(chain: _Path) -> list[_Path]:
    """A closed chain's simple rings: rings that touch at a node come apart."""
    loops: list[_Path] = []
    walked: _Path = []
    for place in chain:
        if place not in walked:
            walked.append(place)
            continue
        at = walked.index(place)
        if len(walked) - at >= 3:
            loops.append(walked[at:])
        del walked[at + 1 :]
    return loops


def _rings(parts: list[_Path]) -> list[_Path]:
    """The closed rings the parts make, in whatever order and direction."""
    rings: list[_Path] = []
    left = list(parts)
    while left:
        chain = list(left.pop(0))
        while chain[0] != chain[-1] and len(chain) <= _MAX_NODES:
            for i, part in enumerate(left):
                if chain[-1] in (part[0], part[-1]):
                    chain += (part if part[0] == chain[-1] else part[::-1])[1:]
                    del left[i]
                    break
            else:
                break
        if chain[0] == chain[-1] and len(chain) <= _MAX_NODES:
            rings.extend(_loops(chain))
    return rings


def _label(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    # Nothing unprintable, a lone surrogate included.
    return "".join(c for c in value if c.isprintable()).strip()[:_MAX_LABEL] or None


def parse_reply(reply: object) -> list[Footprint] | None:
    """The reply's building footprints, or None if it isn't an Overpass reply."""
    elements = _mapping(reply).get("elements")
    if not isinstance(elements, list):
        return None
    found: list[Footprint] = []
    for raw in cast("list[object]", elements)[:_MAX_ELEMENTS]:
        element = _mapping(raw)
        tags = _mapping(element.get("tags"))
        if tags.get("building") in (None, "no"):
            continue
        parts: list[_Path] = []
        holes = False
        if element.get("type") == "way":
            path = _path(element.get("geometry"))
            # It has to close by itself: ``_rings`` drops one that doesn't.
            if path is not None:
                parts.append(path)
        elif element.get("type") == "relation":
            for item in _list(element.get("members"), _MAX_MEMBERS):
                member = _mapping(item)
                if member.get("type") != "way":
                    continue
                if member.get("role") == "inner":
                    holes = True
                elif member.get("role") in ("outer", ""):
                    path = _path(member.get("geometry"))
                    if path is not None:
                        parts.append(path)
        found.extend(
            Footprint(
                ring,
                _label(tags.get("addr:housenumber")),
                _label(tags.get("name")) or _label(tags.get("addr:housename")),
                holes,
            )
            for ring in _rings(parts)
        )
    return found


def _candidate(footprint: Footprint, frame: Frame, world: Ring) -> Candidate | None:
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
        map_points=[[to_mm(x), to_mm(z)] for x, z in turn(ring, 0.0)],
        north=north,
        squared=squared is not None,
        area_m2=round(size, 1),
        distance_m=round(distance_from_origin(ring), 1),
        contains_point=contains_origin(ring),
        house_number=footprint.house_number,
        name=footprint.name,
        holes_dropped=footprint.holes_dropped,
        anchor=(round(lat, 7), round(lon, 7)),
    )


def candidates(footprints: list[Footprint], lat: float, lon: float) -> list[Candidate]:
    """The buildings around a point: any it is inside first, then nearest."""
    frame = Frame(lat, lon)
    near: list[tuple[bool, float, int, Footprint, Ring]] = []
    for index, footprint in enumerate(footprints):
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
    # By outline: one building is often both a way and a relation.
    found: dict[frozenset[tuple[float, ...]], Candidate] = {}
    for *_, footprint, world in sorted(near, key=lambda item: item[:3]):
        if (candidate := _candidate(footprint, frame, world)) is None:
            continue
        outline = frozenset(tuple(point) for point in candidate.map_points)
        if (same := found.get(outline)) is not None:
            found[outline] = replace(
                same,
                house_number=same.house_number or candidate.house_number,
                name=same.name or candidate.name,
                holes_dropped=same.holes_dropped or candidate.holes_dropped,
            )
        elif len(found) < MAX_CANDIDATES:
            found[outline] = candidate
    return list(found.values())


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
