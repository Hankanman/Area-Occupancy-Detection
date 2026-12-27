"""Which areas the floor plan's doors join, and neighbours to suggest (#934).

People walk between rooms through doors, not walls. A door (NeonPlan's
doorless passage is a door in its own style) or a garage door on a room's
edge joins that room to the room just beyond the wall;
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

from collections.abc import Iterable, Iterator, Mapping, Sequence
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
SUGGESTION_KEY: Final = re.compile(
    r"\A(add|no_door|floor):[^|\s]{1,255}\|[^|\s]{1,255}\Z"
)
DISMISSED_KEY: Final = "dismissed_neighbours"
_DISMISSED_LIMIT: Final = 500

type SuggestionKind = Literal["add", "no_door"]


@dataclass(frozen=True)
class Link:
    """Two areas a floor's doors join, and the doors that do."""

    areas: tuple[str, str]
    floor: str
    openings: tuple[str, ...]


def contains(points: list[list[float]], x: float, z: float) -> bool:
    """Whether the point is inside the outline (even-odd)."""
    inside = False
    j = len(points) - 1
    for i, (xi, zi) in enumerate(points):
        xj, zj = points[j]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            inside = not inside
        j = i
    return inside


def finite(value: object) -> float | None:
    """A finite number, or None: never a bool, nor an int past float's range."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def signed_area(points: Sequence[Sequence[float]]) -> float:
    """Positive when the outline runs clockwise on the plan (z down)."""
    return (
        sum(
            x1 * z2 - x2 * z1
            for (x1, z1), (x2, z2) in zip(
                points, (*points[1:], *points[:1]), strict=True
            )
        )
        / 2
    )


def dicts(value: object) -> list[dict[str, Any]]:
    """The dicts in a list, or none."""
    if not isinstance(value, list):
        return []
    return [
        cast("dict[str, Any]", v)
        for v in cast("list[object]", value)
        if isinstance(v, dict)
    ]


def wall_reach(building: Mapping[str, Any]) -> float:
    """How thick a wall between two rooms can be: the outside walls' size."""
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
    offset = finite(opening.get("offset"))
    if length <= 0 or offset is None:
        return None
    width = finite(opening.get("width"))
    half = min(width, length) / 2 if width is not None and width > 0 else 0.0
    ux, uz = (bx - ax) / length, (bz - az) / length
    # ``offset`` is the opening's middle; kept far enough from the corners
    # that the whole opening is on its own wall.
    along = min(length - half, max(half, offset))
    cx, cz = ax + ux * along, az + uz * along
    # Into the room, from the outline's winding: a probe beside the wall
    # can land on the next wall when the door sits in a corner.
    nx, nz = (-uz, ux) if signed_area(points) > 0 else (uz, -ux)
    steps = round(reach / _STEP)
    for step in range(1, steps + 1):
        x, z = cx - nx * step * _STEP, cz - nz * step * _STEP
        for other in others:
            if contains(other["points"], x, z):
                return other
    return None


def room_beyond(
    opening: Mapping[str, Any],
    room: Mapping[str, Any],
    others: list[Mapping[str, Any]],
    reach: float,
) -> Mapping[str, Any] | None:
    """The room on the far side of an opening in ``room``'s wall, or None.

    Indoor rooms first: a garden can lie under the whole house.
    """
    indoor = [r for r in others if not r.get("outdoor")]
    outdoor = [r for r in others if r.get("outdoor")]
    return _beyond(opening, room, indoor, reach) or _beyond(
        opening, room, outdoor, reach
    )


def _doors(
    building: Mapping[str, Any],
) -> Iterator[tuple[str, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]]:
    """Each door between two rooms: its floor, itself, and the rooms."""
    reach = wall_reach(building)
    for floor in dicts(building.get("floors")):
        rooms: list[Mapping[str, Any]] = [
            r for r in dicts(floor.get("rooms")) if len(r.get("points") or []) >= 3
        ]
        by_id = {r["id"]: r for r in rooms}
        for opening in dicts(floor.get("openings")):
            # A door in a free-standing wall belongs to no room edge.
            # A damaged file can hold a list where a word belongs.
            kind, room_id = opening.get("type"), opening.get("room_id")
            if not isinstance(kind, str) or not isinstance(room_id, str):
                continue
            if kind not in _WALKABLE or opening.get("wall"):
                continue
            # A door the sketch guessed from the neighbour settings says
            # nothing about them.
            if opening.get("assumed") is True:
                continue
            room = by_id.get(room_id)
            if room is None:
                continue
            # Indoor rooms first: a NeonPlan garden can lie under the whole
            # house, and would otherwise be what every door leads to.
            other = room_beyond(
                opening, room, [r for r in rooms if r is not room], reach
            )
            if other is not None:
                yield floor["id"], opening, room, other


def door_links(building: Mapping[str, Any]) -> list[Link]:
    """Every pair of AOD-relevant areas a floor's doors join.

    ``building`` is a cleaned plan (clean_building). Rooms of no area, and
    doors between two rooms of one area, join nothing here.
    """
    found: dict[tuple[str, str, str], list[str]] = {}
    for floor, opening, room, other in _doors(building):
        a, b = room.get("area_id"), other.get("area_id")
        if not a or not b or a == b:
            continue
        first, second = sorted((a, b))
        oid = opening.get("id")
        found.setdefault((first, second, floor), []).append(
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


def floor_key(area_id: str, floor_id: str) -> str:
    """The offer to move an area's room to that floor (see storeys.py)."""
    return f"floor:{area_id}|{floor_id}"


def _dismissed_list(building: Mapping[str, Any]) -> list[str]:
    raw: object = building.get(DISMISSED_KEY)
    if not isinstance(raw, list):
        return []
    keys: list[str] = []
    for k in cast("list[object]", raw):
        if isinstance(k, str) and SUGGESTION_KEY.match(k) and k not in keys:
            keys.append(k)
    return keys


def dismissed(building: Mapping[str, Any]) -> set[str]:
    """The suggestions the user dismissed, from AOD's plan Store."""
    return set(_dismissed_list(building))


def _neighbours_of(key: str) -> set[str]:
    """The AOD areas a suggestion is about.

    None for one about a floor, whose area may be any on the plan.
    """
    kind, about = key.split(":", 1)
    return set() if kind == "floor" else set(about.split("|"))


class DismissedFull(Exception):
    """No room to remember another dismissed suggestion."""


def with_dismissed(
    building: dict[str, Any], key: str, known: set[str] | None = None
) -> dict[str, Any]:
    """The plan with one more dismissed suggestion, in the order dismissed.

    Keys naming an area that isn't in ``known`` (AOD's areas, when given)
    are dropped first: that suggestion can't come back. Raises
    DismissedFull rather than forget one the user dismissed.
    """
    keys = [
        k
        for k in _dismissed_list(building)
        if known is None or _neighbours_of(k) <= known
    ]
    if key not in keys:
        if len(keys) >= _DISMISSED_LIMIT:
            raise DismissedFull
        keys.append(key)
    return {**building, DISMISSED_KEY: keys}


def _meeting(
    building: Mapping[str, Any], known: set[str]
) -> tuple[set[tuple[str, str]], list[set[str]]]:
    """Which areas have an inside door, and which meet in untracked space.

    The first is (area, floor) for every AOD area with a door into another
    indoor room that isn't its own. The second is the sets of areas around
    each space no AOD area covers: a landing, or a hallway drawn as several
    rooms, joined by doors or by being one Home Assistant area. Doors to the
    outside count for neither: they are often drawn first, and two rooms
    that both open onto a garden still need a door of their own.
    """
    doors = [
        (floor, one, two)
        for floor, _, one, two in _doors(building)
        if not one.get("outdoor") and not two.get("outdoor")
    ]
    # Each untracked room's space, as the rooms are joined up.
    space: dict[tuple[str, str], tuple[str, str]] = {}

    def root(key: tuple[str, str]) -> tuple[str, str]:
        while (up := space.get(key, key)) != key:
            key = up
        return key

    def join(one: tuple[str, str], two: tuple[str, str]) -> None:
        space[root(one)] = root(two)

    for floor in dicts(building.get("floors")):
        first: dict[str, tuple[str, str]] = {}
        for room in dicts(floor.get("rooms")):
            area = room.get("area_id")
            if isinstance(area, str) and area not in known and not room.get("outdoor"):
                key = (str(floor["id"]), str(room["id"]))
                join(key, first.setdefault(area, key))
    for floor_id, one, two in doors:
        if one.get("area_id") not in known and two.get("area_id") not in known:
            join((floor_id, one["id"]), (floor_id, two["id"]))

    inside: set[tuple[str, str]] = set()
    around: dict[tuple[str, str], set[str]] = {}
    for floor_id, one, two in doors:
        for here, there in ((one, two), (two, one)):
            inner: object = here.get("area_id")
            beyond: object = there.get("area_id")
            if not isinstance(inner, str) or inner not in known or beyond == inner:
                continue
            inside.add((inner, floor_id))
            if beyond not in known:
                around.setdefault(root((floor_id, there["id"])), set()).add(inner)
    return inside, list(around.values())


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
      from the plan, or a neighbour that isn't one. Asked only once every
      area indoors there with a neighbour on that floor has a door into
      another indoor area or room: until then the doors are still being
      drawn, and their absence says nothing. Never asked of two areas that
      meet in a space that isn't an AOD area (_meeting), nor of neighbours
      on different floors (by the stairs).

    ``skip`` holds dismissed suggestions' keys. An area with rooms on two
    floors is placed on the first (in the plan's floor order), which can
    only hold back a ``no_door`` suggestion, never make one up.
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
    floors_of: dict[str, set[str]] = {}
    indoor: set[tuple[str, str]] = set()
    for floor in dicts(building.get("floors")):
        for room in dicts(floor.get("rooms")):
            area: object = room.get("area_id")
            if isinstance(area, str) and area in known:
                _ = floor_of.setdefault(area, str(floor["id"]))
                floors_of.setdefault(area, set()).add(str(floor["id"]))
                if not room.get("outdoor"):
                    indoor.add((area, str(floor["id"])))
    joined = {link.floor for link in links}
    inside, spaces = _meeting(building, known)
    together = [
        (a, b)
        for a, b in sorted(configured)
        if a in floor_of and floor_of[a] == floor_of.get(b)
    ]
    # On every floor an area has a room, not only its first.
    unfinished = {
        floor
        for a, b in configured
        for floor in floors_of.get(a, set()) & floors_of.get(b, set())
        if {(a, floor), (b, floor)} & (indoor - inside)
    }
    for a, b in together:
        floor_id = floor_of[a]
        if (a, b) in linked or floor_id not in joined or floor_id in unfinished:
            continue
        if any({a, b} <= areas for areas in spaces):
            continue
        key = suggestion_key("no_door", a, b)
        if key not in skip:
            out.append(
                {
                    "kind": "no_door",
                    "areas": [a, b],
                    "floor": floor_id,
                    "openings": [],
                    "key": key,
                }
            )
    return out
