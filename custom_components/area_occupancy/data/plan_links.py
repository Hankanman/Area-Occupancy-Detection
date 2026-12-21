"""Which areas the floor plan's doors join, and neighbours to suggest (#934).

People walk between rooms through doors, not walls. A door or doorless
opening on a room's edge joins that room to the room just beyond the wall;
when both rooms are AOD areas, the two areas are neighbours on the plan.
Windows join nothing (a window to the garden is not a way out for the room
tracker), and nor does a wall with no opening, however long the two rooms
share it.

The plan's links are compared with each area's configured neighbours and
the differences offered as suggestions. Nothing here changes config: the
page applies a suggestion through the area settings' own save, which keeps
neighbours mutual, and a dismissed suggestion is remembered in AOD's plan
Store so it isn't offered again.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import re
from typing import Any, Final, Literal, cast

# How far past a door's wall to look for the next room: NeonPlan's outside
# wall thickness, within the bounds the page draws walls with.
_REACH_DEFAULT: Final = 0.24
_REACH_MIN: Final = 0.05
_REACH_MAX: Final = 0.6
_STEP: Final = 0.01
# Openings people walk through.
_WALKABLE: Final = frozenset({"door", "garage"})
# A dismissed suggestion, as the page sends it and the Store keeps it.
SUGGESTION_KEY: Final = re.compile(r"^(add|no_door):[^|\s]{1,255}\|[^|\s]{1,255}$")
DISMISSED_KEY: Final = "dismissed_neighbours"
_DISMISSED_LIMIT: Final = 500

type SuggestionKind = Literal["add", "no_door"]


@dataclass(frozen=True)
class Link:
    """Two areas a floor's doors join, and the doors that do."""

    areas: tuple[str, str]
    floor: str
    openings: tuple[str, ...]


def _contains(points: list[list[float]], x: float, z: float) -> bool:
    """Whether the point is inside the outline (even-odd)."""
    inside = False
    j = len(points) - 1
    for i, (xi, zi) in enumerate(points):
        xj, zj = points[j]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            inside = not inside
        j = i
    return inside


def _dicts(value: object) -> list[dict[str, Any]]:
    """The dicts in a list, or none."""
    if not isinstance(value, list):
        return []
    return [
        cast("dict[str, Any]", v)
        for v in cast("list[object]", value)
        if isinstance(v, dict)
    ]


def _reach(building: Mapping[str, Any]) -> float:
    settings: object = building.get("settings")
    wall: object = (
        cast("dict[str, object]", settings).get("wall_exterior")
        if isinstance(settings, dict)
        else None
    )
    if isinstance(wall, bool) or not isinstance(wall, int | float) or not wall > 0:
        return _REACH_DEFAULT
    return min(_REACH_MAX, max(_REACH_MIN, float(wall)))


def _beyond(
    opening: Mapping[str, Any],
    room: Mapping[str, Any],
    others: list[Mapping[str, Any]],
    reach: float,
) -> Mapping[str, Any] | None:
    """The room on the far side of the opening's wall, if one is within reach."""
    points: list[list[float]] = room["points"]
    edge = opening.get("edge")
    if isinstance(edge, bool) or not isinstance(edge, int):
        return None
    if not 0 <= edge < len(points):
        return None
    (ax, az), (bx, bz) = points[edge], points[(edge + 1) % len(points)]
    length = math.hypot(bx - ax, bz - az)
    offset = opening.get("offset")
    if length <= 0 or isinstance(offset, bool) or not isinstance(offset, int | float):
        return None
    ux, uz = (bx - ax) / length, (bz - az) / length
    along = min(length, max(0.0, float(offset)))
    cx, cz = ax + ux * along, az + uz * along
    # Into the room is the side the room is on; the far room is the other.
    nx, nz = -uz, ux
    if not _contains(points, cx + nx * 0.05, cz + nz * 0.05):
        nx, nz = uz, -ux
    steps = round(reach / _STEP)
    for step in range(1, steps + 1):
        x, z = cx - nx * step * _STEP, cz - nz * step * _STEP
        for other in others:
            if _contains(other["points"], x, z):
                return other
    return None


def door_links(building: Mapping[str, Any]) -> list[Link]:
    """Every pair of AOD-relevant areas a floor's doors join.

    ``building`` is a cleaned plan (clean_building). Rooms of no area, and
    doors between two rooms of one area, join nothing here.
    """
    reach = _reach(building)
    found: dict[tuple[str, str, str], list[str]] = {}
    for floor in _dicts(building.get("floors")):
        rooms: list[Mapping[str, Any]] = [
            r for r in _dicts(floor.get("rooms")) if len(r.get("points") or []) >= 3
        ]
        by_id = {r["id"]: r for r in rooms}
        for opening in _dicts(floor.get("openings")):
            # A door in a free-standing wall belongs to no room edge.
            if opening.get("type") not in _WALKABLE or opening.get("wall"):
                continue
            room = by_id.get(opening.get("room_id"))
            if room is None:
                continue
            others = [r for r in rooms if r is not room]
            other = _beyond(opening, room, others, reach)
            a, b = room.get("area_id"), other.get("area_id") if other else None
            if not a or not b or a == b:
                continue
            first, second = sorted((a, b))
            oid = opening.get("id")
            found.setdefault((first, second, floor["id"]), []).append(
                oid if isinstance(oid, str) else ""
            )
    return [
        Link((a, b), floor, tuple(sorted(o for o in ids if o)))
        for (a, b, floor), ids in sorted(found.items())
    ]


def suggestion_key(kind: SuggestionKind, a: str, b: str) -> str:
    """One pair's suggestion, the same whichever way round it is named."""
    first, second = sorted((a, b))
    return f"{kind}:{first}|{second}"


def dismissed(building: Mapping[str, Any]) -> set[str]:
    """The suggestions the user dismissed, from AOD's plan Store."""
    raw: object = building.get(DISMISSED_KEY)
    if not isinstance(raw, list):
        return set()
    return {
        k
        for k in cast("list[object]", raw)
        if isinstance(k, str) and SUGGESTION_KEY.match(k)
    }


def with_dismissed(building: dict[str, Any], key: str) -> dict[str, Any]:
    """The plan with one more dismissed suggestion (bounded, oldest kept)."""
    keys = sorted(dismissed(building) | {key})[:_DISMISSED_LIMIT]
    return {**building, DISMISSED_KEY: keys}


def neighbour_suggestions(
    building: Mapping[str, Any],
    neighbours: Mapping[str, Iterable[str]],
    skip: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Where the plan's doors and the configured neighbours disagree.

    ``neighbours`` is each AOD area's configured adjacent areas; a pair
    counts as neighbours when either lists the other. Two kinds:

    - ``add``: a door joins two areas that aren't neighbours.
    - ``no_door``: two neighbours both on one floor of the plan, where that
      floor has doors joining areas, and no door joins them: a door missing
      from the plan, or a neighbour that isn't one. Neighbours on different
      floors (by the stairs) are never questioned.

    ``skip`` holds dismissed suggestions' keys.
    """
    skip = skip or set()
    known = set(neighbours)
    configured = {
        tuple(sorted((a, b)))
        for a, others in neighbours.items()
        for b in others
        if b in known and b != a
    }
    links = [link for link in door_links(building) if set(link.areas) <= known]
    linked = {link.areas for link in links}
    out: list[dict[str, Any]] = []
    for link in links:
        if link.areas in configured:
            continue
        key = suggestion_key("add", *link.areas)
        if key not in skip:
            out.append(
                {
                    "kind": "add",
                    "areas": list(link.areas),
                    "floor": link.floor,
                    "openings": list(link.openings),
                    "key": key,
                }
            )
    floor_of: dict[str, str] = {}
    for floor in _dicts(building.get("floors")):
        for room in _dicts(floor.get("rooms")):
            area: object = room.get("area_id")
            if isinstance(area, str) and area in known:
                _ = floor_of.setdefault(area, str(floor["id"]))
    with_doors = {link.floor for link in links}
    for a, b in sorted(configured):
        if (a, b) in linked:
            continue
        floor = floor_of.get(a)
        if floor is None or floor != floor_of.get(b) or floor not in with_doors:
            continue
        key = suggestion_key("no_door", a, b)
        if key not in skip:
            out.append(
                {
                    "kind": "no_door",
                    "areas": [a, b],
                    "floor": floor,
                    "openings": [],
                    "key": key,
                }
            )
    return out
