"""Doors and windows on the floor plan's walls (#933): placing and keeping them.

An opening sits on one room's wall, in NeonPlan's fields: ``room_id``, the
``edge`` (from ``points[edge]`` to the next corner) and ``offset``, its
middle's distance along that wall in metres. A wall two rooms share is an
edge of each, and the opening belongs to just one of them.

A saved opening must fit its wall and clear every other opening there,
those of the room on the far side included. When a room is reshaped its
openings go with it (``carry_openings``); none is ever dropped, even if
its new wall is too short for it, so a drag can't lose a door and its
sensor.

The sketch's doors come onto the plan as openings marked ``assumed``
(``assume_doors``), with the two areas they were made ``between``: guesses,
until a person changes, keeps or deletes one. That pair is then remembered,
and not assumed again until the plan is sketched afresh. A guess that no
longer leads where it was made for, or has a real opening beside it, is
dropped (``drop_stray_guesses``).

``building`` is a cleaned plan (clean_building) throughout, and is left
alone: each change returns a new one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Final, cast

from .links import dicts, finite, room_beyond, signed_area, wall_reach

type Points = Sequence[Sequence[float]]

OPENING_TYPES: Final = ("door", "window", "garage")
# NeonPlan's looks for a door or window; "passage" is a gap with no door.
OPENING_STYLES: Final = (
    "interior",
    "front",
    "front_glass",
    "sidelight",
    "sidelights",
    "glass",
    "sliding",
    "passage",
    "standard",
    "bars",
    "glass_wall",
    "slide",
)
MIN_OPENING: Final = 0.3
MAX_OPENING: Final = 20.0
# Further than this from the origin is no wall of a home.
_FAR: Final = 1000.0

# The pairs of areas whose assumed door a person has settled.
DECIDED_KEY: Final = "decided_doors"
# The page's sketch is in whole centimetres: a door's middle this close to a
# wall is on it.
_ON_WALL: Final = 0.02

# Height of the bottom above the floor, and of the opening itself (m).
# AOD's plan is flat, but NeonPlan's format needs both.
_UPRIGHT: Final[dict[str, tuple[float, float]]] = {
    "door": (0.0, 2.0),
    "window": (0.9, 1.2),
    "garage": (0.0, 2.1),
}
# Half the millimetre the plan is kept to: less is rounding, not overlap.
_SLACK: Final = 0.0005
# A corner put on a sloping wall is rounded off it by up to about this.
_ON_LINE: Final = 0.002
# Two walls face the same way within about 45 degrees.
_SAME_WAY: Final = 0.7


@dataclass(frozen=True)
class _Wall:
    """One wall of a room: its start, length, direction and inward normal."""

    start: tuple[float, float]
    length: float
    along: tuple[float, float]
    inward: tuple[float, float]

    def project(self, x: float, z: float) -> float:
        """How far along the wall's line the point is, from its start."""
        dx, dz = x - self.start[0], z - self.start[1]
        return dx * self.along[0] + dz * self.along[1]

    def depth(self, x: float, z: float) -> float:
        """How far the point is from the wall's line, into the room."""
        dx, dz = x - self.start[0], z - self.start[1]
        return dx * self.inward[0] + dz * self.inward[1]

    def at(self, offset: float) -> tuple[float, float]:
        return (
            self.start[0] + self.along[0] * offset,
            self.start[1] + self.along[1] * offset,
        )

    def fit(self, offset: float, width: float) -> float:
        """The offset nearest this one that keeps the whole width on the wall."""
        half = min(width, self.length) / 2
        return round(min(self.length - half, max(half, offset)), 3) + 0.0


def _wall(points: Points, edge: object) -> _Wall | None:
    if isinstance(edge, bool) or not isinstance(edge, int):
        return None
    if not 0 <= edge < len(points):
        return None
    (ax, az), (bx, bz) = points[edge], points[(edge + 1) % len(points)]
    length = math.hypot(bx - ax, bz - az)
    if length <= 0:
        return None
    ux, uz = (bx - ax) / length, (bz - az) / length
    # Clockwise on the plan (z down), the room is to the wall's right.
    inward = (-uz, ux) if signed_area(points) > 0 else (uz, -ux)
    return _Wall((ax, az), length, (ux, uz), inward)


def _dot(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _edge_after(old: Points, new: Points, edge: int, middle: float) -> int | None:
    """Which of the new outline's walls the old one's wall ``edge`` became."""
    was = _wall(old, edge)
    if was is None:
        return None
    walls = [(i, w) for i in range(len(new)) if (w := _wall(new, i)) is not None]
    facing = [(i, w) for i, w in walls if _dot(was.inward, w.inward) > _SAME_WAY]
    # A wall that hasn't moved is itself, wherever the list now starts.
    ends = {tuple(old[edge]), tuple(old[(edge + 1) % len(old)])}
    for i, _ in facing:
        if {tuple(new[i]), tuple(new[(i + 1) % len(new)])} == ends:
            return i
    x, z = was.at(middle)
    # The wall it is still in, if any: its own number first.
    still = [
        i
        for i, w in facing
        if abs(w.depth(x, z)) <= _ON_LINE and 0 <= w.project(x, z) <= w.length
    ]
    if still:
        return edge if edge in still else still[0]
    # No corner added or removed: the same wall, unless it was turned round.
    if len(old) == len(new) and any(i == edge for i, _ in facing):
        return edge

    def badness(item: tuple[int, _Wall]) -> tuple[bool, float]:
        _, wall = item
        t = wall.project(x, z)
        px, pz = wall.at(min(wall.length, max(0.0, t)))
        # A wall the opening is squarely in front of comes before one it is
        # only near the end of: that is where a wall pulled out has gone.
        return not 0 <= t <= wall.length, math.hypot(x - px, z - pz)

    best = min(facing or walls, key=badness, default=None)
    return best[0] if best is not None else None


def _moved_whole(old: Points, new: Points) -> Points | None:
    """The old outline where the new one is, if the room only moved.

    The new one may start from another corner or run the other way round,
    as the sketch editor always lists a rectangle's corners in one order.
    """
    dx = min(p[0] for p in new) - min(p[0] for p in old)
    dz = min(p[1] for p in new) - min(p[1] for p in old)
    moved = [[round(x + dx, 3), round(z + dz, 3)] for x, z in old]
    there = sorted([round(x, 3), round(z, 3)] for x, z in new)
    return moved if sorted(moved) == there else None


def carry_openings(
    openings: list[Any], room_id: str, old: Points, new: Points
) -> list[Any]:
    """A floor's openings after one of its rooms changed outline.

    The room's openings stay on their walls: in the same place on the plan
    where the wall still passes it, else as far from the wall's start as
    they were (the room was moved, not resized).
    """
    if [list(p) for p in old] == [list(p) for p in new]:
        return openings
    old = _moved_whole(old, new) or old
    carried: list[Any] = []
    for item in openings:
        found = _placed(item, {room_id: old})
        if found is None:
            carried.append(item)
            continue
        opening, was, offset, _ = found
        edge = _edge_after(old, new, opening["edge"], offset)
        wall = _wall(new, edge)
        if wall is None:
            carried.append(item)
            continue
        t = wall.project(*was.at(offset))
        stays = 0 <= t <= wall.length
        carried.append(
            {
                **opening,
                "edge": edge,
                # By its own width, not what an old short wall showed of it.
                "offset": wall.fit(t if stays else offset, float(opening["width"])),
            }
        )
    return carried


def _placed(
    item: object, outlines: Mapping[str, Points]
) -> tuple[dict[str, Any], _Wall, float, float] | None:
    """An opening on one of these rooms' walls: it, the wall, offset, width.

    None for one in a free-standing wall, on another room, or malformed.
    """
    for opening in dicts([item]):
        room_id = opening.get("room_id")
        if opening.get("wall") or not isinstance(room_id, str):
            return None
        wall = _wall(outlines.get(room_id, ()), opening.get("edge"))
        offset, width = finite(opening.get("offset")), finite(opening.get("width"))
        if wall is None or offset is None or width is None or width <= 0:
            return None
        width = min(width, wall.length)
        return opening, wall, wall.fit(offset, width), width
    return None


def opening_line(
    opening: Mapping[str, Any],
    outlines: Mapping[str, Points],
    walls: Mapping[str, tuple[object, object]],
) -> tuple[tuple[float, float], tuple[tuple[float, float], ...], float] | None:
    """Where an opening is in the plan: its middle, its ends and its width.

    ``walls`` are the free-standing walls by id, each its two ends. None when
    the plan doesn't say enough to place it.
    """
    free = opening.get("wall")
    if free:
        ends = walls.get(free, ()) if isinstance(free, str) else ()
        points: list[list[float]] = []
        for end in ends:
            if not isinstance(end, list) or len(pair := cast("list[object]", end)) != 2:
                return None
            x, z = finite(pair[0]), finite(pair[1])
            if x is None or z is None or max(abs(x), abs(z)) > _FAR:
                return None
            points.append([x, z])
        wall = _wall(points, 0)
    else:
        room_id = opening.get("room_id")
        outline = outlines.get(room_id, ()) if isinstance(room_id, str) else ()
        wall = _wall(outline, opening.get("edge"))
    offset, width = finite(opening.get("offset")), finite(opening.get("width"))
    if wall is None or offset is None or width is None or width <= 0:
        return None
    width = min(width, wall.length)
    offset = wall.fit(offset, width)

    def at(distance: float) -> tuple[float, float]:
        x, z = wall.at(distance)
        return round(x, 3) + 0.0, round(z, 3) + 0.0

    return (
        at(offset),
        (at(offset - width / 2), at(offset + width / 2)),
        round(width, 3),
    )


def _clash(
    mine: tuple[dict[str, Any], _Wall, float, float],
    other: tuple[dict[str, Any], _Wall, float, float],
    reach: float,
) -> bool:
    """Whether two openings take up the same stretch of the same wall."""
    opening, wall, offset, width = mine
    theirs, their_wall, their_offset, their_width = other
    x, z = their_wall.at(their_offset)
    if opening["room_id"] == theirs["room_id"]:
        if opening["edge"] != theirs["edge"]:
            return False
    elif (
        # The same wall from the other side: the rooms back onto each other.
        _dot(wall.inward, their_wall.inward) > -0.99
        or not -reach - _SLACK <= wall.depth(x, z) <= _SLACK
    ):
        return False
    return abs(wall.project(x, z) - offset) < (width + their_width) / 2 - _SLACK


_NAMES: Final = {"door": "a door", "window": "a window", "garage": "a garage door"}


def set_opening(
    building: dict[str, Any], given: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """The plan with a door or window placed, or moved and changed by ``id``.

    ``given`` holds the opening's fields; those it leaves out stay as they
    were. One already placed that isn't being moved or resized is saved even
    if a reshape has left it too wide for its wall or against another, so
    its sensor can still be set. Returns the plan, the opening as kept (its middle moved along the
    wall if it reached past an end) and None; or the plan unchanged, None
    and what's wrong, for people.
    """
    floors = dicts(building.get("floors"))
    everything = [o for f in floors for o in dicts(f.get("openings"))]
    opening_id = given.get("id")
    before: dict[str, Any] | None = None
    if opening_id is not None:
        before = next((o for o in everything if o.get("id") == opening_id), None)
        if before is None:
            return building, None, "That door or window isn't on the plan any more"
    else:
        taken, n = {o.get("id") for o in everything}, 1
        while (opening_id := f"opening-{n}") in taken:
            n += 1

    opening = {**(before or {}), **given, "id": opening_id}
    its_id: str = opening["id"]
    if before is not None:
        # Any change a person makes, and keeping it, makes a guess theirs.
        # ``between`` stays: a re-sketch that takes it frees that pair.
        _ = opening.pop("assumed", None)
    if any(finite(opening.get(k)) is None for k in ("offset", "width")) or not (
        opening.get("type") in OPENING_TYPES and "room_id" in opening
    ):
        return building, None, "It needs a room, a wall, a place, a width and a type"
    floor = next(
        (f for f in floors if any(r["id"] == opening["room_id"] for r in f["rooms"])),
        None,
    )
    if floor is None:
        return building, None, "That room isn't on the plan"
    # On a room's wall now, wherever it was.
    _ = opening.pop("wall", None)
    if before is None or before.get("type") != opening["type"]:
        opening["sill"], opening["height"] = _UPRIGHT[opening["type"]]
    outlines: dict[str, Points] = {r["id"]: r["points"] for r in floor["rooms"]}
    wall = _wall(outlines[opening["room_id"]], opening.get("edge"))
    if wall is None:
        return building, None, "That wall isn't on the plan any more"
    if before is not None and all(
        opening.get(k) == before.get(k)
        for k in ("room_id", "wall", "edge", "offset", "width")
    ):
        changed = drop_stray_guesses(_with(building, its_id, floor["id"], opening))
        return _decide(changed, before), opening, None
    width = opening["width"] = round(float(opening["width"]), 3)
    if width < MIN_OPENING:
        return building, None, f"It must be at least {MIN_OPENING * 100:.0f} cm wide"
    if width > wall.length + _SLACK:
        return building, None, f"Its wall is only {wall.length:.2f} m long"
    offset = opening["offset"] = wall.fit(float(opening["offset"]), width)

    mine = (opening, wall, offset, width)
    reach = wall_reach(building)
    # A person's opening takes the place of a guess between the same two rooms,
    # so that guess mustn't be in its way.
    mine_joins = None if opening.get("assumed") else _joins(floor, opening, reach)
    for item in dicts(floor.get("openings")):
        if item.get("assumed") and mine_joins == _joins(floor, item, reach):
            continue
        other = _placed(item, outlines)
        if other is None or item.get("id") == opening_id:
            continue
        if _clash(mine, other, reach):
            name = _NAMES.get(str(item.get("type")), "another opening")
            return building, None, f"It overlaps {name} on the same wall"

    changed = _with(building, its_id, floor["id"], opening)
    if not opening.get("assumed"):
        changed = drop_stray_guesses(changed)
    return _decide(changed, before or {}), opening, None


def remove_opening(building: dict[str, Any], opening_id: str) -> dict[str, Any] | None:
    """The plan without this door or window, or None if it isn't there."""
    found = next(
        (
            o
            for f in dicts(building.get("floors"))
            for o in dicts(f.get("openings"))
            if o.get("id") == opening_id
        ),
        None,
    )
    if found is None:
        return None
    return _decide(_with(building, opening_id), found)


def _joins(
    floor: Mapping[str, Any], opening: Mapping[str, Any], reach: float
) -> frozenset[str] | None:
    """The ids of the two rooms an opening on a room's wall leads between."""
    rooms: dict[str, dict[str, Any]] = {r["id"]: r for r in floor["rooms"]}
    room_id = opening.get("room_id")
    room = rooms.get(room_id) if isinstance(room_id, str) else None
    if room is None:
        return None
    others: list[Mapping[str, Any]] = [r for r in rooms.values() if r is not room]
    beyond = room_beyond(opening, room, others, reach)
    return frozenset((room["id"], beyond["id"])) if beyond else None


def drop_stray_guesses(building: dict[str, Any]) -> dict[str, Any]:
    """The plan without the assumed doors that no longer say anything.

    One that doesn't lead between the two areas it was made for (a room
    moved, reshaped or removed), or whose two rooms have an opening of their
    own. No other opening is touched.
    """
    reach = wall_reach(building)
    floors: list[dict[str, Any]] = []
    for floor in building["floors"]:
        areas = {r["id"]: r["area_id"] for r in floor["rooms"]}
        own = {
            _joins(floor, o, reach)
            for o in dicts(floor["openings"])
            if not o.get("assumed")
        }
        kept: list[Any] = []
        for item in floor["openings"]:
            if isinstance(item, dict):
                opening = cast("dict[str, Any]", item)
                if opening.get("assumed") is True:
                    joins = _joins(floor, opening, reach)
                    if joins is None or joins in own:
                        continue
                    if sorted(str(areas[r]) for r in joins) != opening.get("between"):
                        continue
            kept.append(item)
        floors.append({**floor, "openings": kept})
    return {**building, "floors": floors}


def decided_doors(building: Mapping[str, Any]) -> list[list[str]]:
    """The pairs of areas no door is to be assumed between again."""
    raw: object = building.get(DECIDED_KEY)
    if not isinstance(raw, list):
        return []
    pairs: list[list[str]] = []
    for item in cast("list[object]", raw):
        pair = cast("list[object]", item) if isinstance(item, list) else []
        if len(pair) == 2 and all(isinstance(a, str) for a in pair):
            pairs.append(cast("list[str]", pair))
    return pairs


def _decide(building: dict[str, Any], was: Mapping[str, Any]) -> dict[str, Any]:
    """The plan remembering that a person has settled an assumed door."""
    pair: object = was.get("between")
    decided = decided_doors(building)
    if was.get("assumed") is not True or not pair or pair in decided:
        return building
    return {**building, DECIDED_KEY: [*decided, pair]}


def assume_doors(
    building: dict[str, Any], doors: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The plan with the sketch's doors on it, as openings marked assumed.

    Each door is two ``areas``, the first the one whose wall it is in, its
    middle ``x`` and ``z`` on the plan and its ``width``, in metres. One is
    left out, and nothing said, if a person has settled that pair, the plan
    already has an opening of its own between the two rooms, or it can't be
    placed as any other opening would be.
    """
    decided = decided_doors(building)
    for door in doors:
        areas: list[str] = door["areas"]
        pair = sorted(areas)
        if pair[0] == pair[1] or pair in decided:
            continue
        building = _assume(building, areas, door["x"], door["z"], door["width"])
    return building


def _assume(
    building: dict[str, Any], areas: list[str], x: float, z: float, width: float
) -> dict[str, Any]:
    # Each area's first room, as the sketch holds it.
    first: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for floor in building["floors"]:
        for room in floor["rooms"]:
            if room["area_id"] in areas:
                _ = first.setdefault(room["area_id"], (floor, room))
    if len(first) != 2:
        return building
    # A door to another floor's room is left out below: it leads elsewhere.
    (floor, room), (_, other) = first[areas[0]], first[areas[1]]
    reach = wall_reach(building)

    def leads(item: Mapping[str, Any], frm: dict[str, Any]) -> object:
        beyond = room_beyond(
            item, frm, [r for r in floor["rooms"] if r is not frm], reach
        )
        return beyond["id"] if beyond else None

    for item in dicts(floor["openings"]):
        for one, two in ((room, other), (other, room)):
            if item.get("room_id") == one["id"] and leads(item, one) == two["id"]:
                return building
    walls = [
        (i, w) for i in range(len(room["points"])) if (w := _wall(room["points"], i))
    ]
    on = [
        (abs(w.depth(x, z)), i, w.project(x, z))
        for i, w in walls
        if abs(w.depth(x, z)) <= _ON_WALL and 0 <= w.project(x, z) <= w.length
    ]
    if not on:
        return building
    _, edge, offset = min(on)
    changed, opening, _ = set_opening(
        building,
        {
            "room_id": room["id"],
            "edge": edge,
            "offset": round(offset, 3),
            "width": width,
            "type": "door",
            "hinge": "left",
            "swing": "in",
            "leaves": 1,
            "assumed": True,
            "between": sorted(areas),
        },
    )
    if opening is None or leads(opening, room) != other["id"]:
        return building
    return changed


def _with(
    building: dict[str, Any],
    opening_id: str,
    floor_id: str | None = None,
    opening: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The plan with the opening replaced where it was, moved, or taken out."""
    floors: list[dict[str, Any]] = []
    for floor in building["floors"]:
        kept: list[Any] = []
        placed = opening is None or floor["id"] != floor_id
        for item in floor["openings"]:
            if not any(o.get("id") == opening_id for o in dicts([item])):
                kept.append(item)
            elif not placed:
                kept.append(opening)
                placed = True
        if not placed:
            kept.append(opening)
        floors.append({**floor, "openings": kept})
    return {**building, "floors": floors}
