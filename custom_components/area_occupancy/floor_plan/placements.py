"""Devices placed on the floor plan (#935): saving them and keeping them.

A placement is kept on a floor's ``placements`` list, in NeonPlan's fields:
``x`` and ``z`` on the plan, ``y`` above the floor (``None`` when unknown),
and only when the user set them, ``rotation`` (the heading), ``fov`` and
``reach`` (the range). AOD's own fields are ``id``, ``device_id``,
``entity_uid`` (the entity registry's id, so a renamed entity is still
found), ``kind`` and ``estimated``. One with an ``entity_id`` places that
entity; one without places the whole device. ``estimated`` is there only
while a position is the page's guess (auto-place), never the user's word:
moving it, or saying it's right, drops the key.

A position is where the device really is, so it need not be in any room. A
placement belongs to its floor, not to a room: removing or reshaping a room
leaves it where it is. Only a room moved whole takes what is in it along, as
that corrects where the room was drawn, not where the device is within it.
Sketching a floor afresh (#930) redraws its rooms, so what was in each keeps
its place within it.

``building`` is a cleaned plan (clean_building) throughout, and is left
alone: each change returns a new one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import re
from typing import Any, Final, cast
from uuid import uuid4

from ..geometry import finite
from .links import dicts

type Points = Sequence[Sequence[float]]
type Outlines = Mapping[str, Points]

# A wall-mounted device sits on its room's outline, give or take rounding.
_ON_WALL: Final = 0.01
# The sketch editor works in centimetres, so a room it moves can have each
# corner up to 5 mm from where the move alone would have put it: the corners'
# own moves, and two rooms' moves, then differ by up to this.
_ROUNDING: Final = 0.010
_MAX_COORD: Final = 1000.0
_MAX_HEIGHT: Final = 20.0
_KIND: Final = re.compile(r"\A[a-z0-9_]{1,64}\Z")
# A field sent as null is forgotten; ``y`` stays, as NeonPlan keeps it.
_CLEARABLE: Final = (
    "device_id",
    "entity_id",
    "entity_uid",
    "kind",
    "rotation",
    "fov",
    "reach",
    "tap",
    "tap_uid",
)
# Field: lowest, highest, what to call it.
_RANGES: Final[dict[str, tuple[float, float, str]]] = {
    "x": (-_MAX_COORD, _MAX_COORD, "position"),
    "z": (-_MAX_COORD, _MAX_COORD, "position"),
    "y": (0.0, _MAX_HEIGHT, "height"),
    "rotation": (-math.inf, math.inf, "heading"),
    "fov": (10.0, 360.0, "field of view"),
    "reach": (0.5, 50.0, "range"),
}


# Imported from here by those that read placements.
number = finite


def text(value: object) -> str | None:
    """A stored id as a string; anything else is as good as absent."""
    return value if isinstance(value, str) and value else None


def _near(points: Points, x: float, z: float) -> bool:
    """Whether the point is inside the outline, or on it."""
    inside = False
    for i, (ax, az) in enumerate(points):
        bx, bz = points[i - 1]
        dx, dz = bx - ax, bz - az
        length = dx * dx + dz * dz
        t = ((x - ax) * dx + (z - az) * dz) / length if length else 0.0
        t = min(1.0, max(0.0, t))
        if math.hypot(x - ax - t * dx, z - az - t * dz) <= _ON_WALL:
            return True
        if (az > z) != (bz > z) and x < (bx - ax) * (z - az) / (bz - az) + ax:
            inside = not inside
    return inside


def rooms_holding(outlines: Outlines, x: float, z: float) -> list[str]:
    """The rooms the point is in, or on a wall of."""
    return [room_id for room_id, points in outlines.items() if _near(points, x, z)]


def room_at(outlines: Outlines, x: float, z: float) -> str | None:
    """The one room holding the point, or None outside all or between two."""
    found = rooms_holding(outlines, x, z)
    return found[0] if len(found) == 1 else None


def _spread_shift(shifts: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """The one move these are, give or take rounding, or None."""
    middle: list[float] = []
    for axis in zip(*shifts, strict=True):
        low, high = min(axis), max(axis)
        if high - low > _ROUNDING + 1e-9:
            return None
        middle.append((low + high) / 2)
    return middle[0], middle[1]


def _shift(old: Points, new: Points) -> tuple[float, float] | None:
    """How far a room moved, if it only moved.

    The new outline may start from another corner or run the other way
    round, but its corners must follow each other in the same order.
    """
    if len(old) != len(new):
        return None
    for corners in (list(new), list(reversed(new))):
        for start in range(len(corners)):
            turned = corners[start:] + corners[:start]
            moves = [
                (now[0] - was[0], now[1] - was[1])
                for was, now in zip(old, turned, strict=True)
            ]
            if (shift := _spread_shift(moves)) is not None:
                return shift
    return None


def carry_placements(placements: list[Any], old: Outlines, new: Outlines) -> list[Any]:
    """A floor's placements after its rooms changed, all at once.

    What was in a room that moved whole goes with it, and what was on a wall
    between rooms goes when they all moved the same way. Everything else,
    including what was in a room reshaped or removed, stays put.
    """
    shifts: dict[str, tuple[float, float]] = {}
    for room_id, was in old.items():
        now = new.get(room_id)
        if now is not None and (moved := _shift(was, now)) is not None:
            shifts[room_id] = moved
    carried: list[Any] = []
    for item in placements:
        for placement in dicts([item]):
            x, z = number(placement.get("x")), number(placement.get("z"))
            if x is None or z is None:
                continue
            rooms = rooms_holding(old, x, z)
            if not rooms or any(room_id not in shifts for room_id in rooms):
                continue
            shift = _spread_shift([shifts[room_id] for room_id in rooms])
            if shift and shift != (0.0, 0.0):
                item = {
                    **placement,
                    "x": round(x + shift[0], 3) + 0.0,
                    "z": round(z + shift[1], 3) + 0.0,
                }
        carried.append(item)
    return carried


def refit_placements(placements: list[Any], old: Outlines, new: Outlines) -> list[Any]:
    """A floor's placements after its rooms were sketched afresh (#930).

    What was in a room keeps its place within it: the same share of the way
    across and down. The rest is carried as ``carry_placements`` does.
    """
    refitted: list[Any] = []
    for placement in dicts(placements):
        x, z = number(placement.get("x")), number(placement.get("z"))
        if x is None or z is None:
            continue
        room_id = room_at(old, x, z)
        if room_id is None or old[room_id] == new[room_id]:
            refitted.extend(carry_placements([placement], old, new))
            continue
        moved: dict[str, float] = {}
        for axis, (key, value) in enumerate((("x", x), ("z", z))):
            was = [p[axis] for p in old[room_id]]
            now = [p[axis] for p in new[room_id]]
            share = (value - min(was)) / ((max(was) - min(was)) or 1.0)
            share = min(1.0, max(0.0, share))
            moved[key] = round(min(now) + share * (max(now) - min(now)), 3) + 0.0
        refitted.append({**placement, **moved})
    return refitted


def _same_entity(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two placements are of one entity, renamed or not."""
    uid, other_uid = text(one.get("entity_uid")), text(other.get("entity_uid"))
    if uid and other_uid:
        return uid == other_uid
    return one.get("entity_id") == other.get("entity_id")


def find_placement(
    building: Mapping[str, Any], placement_id: str
) -> tuple[str, dict[str, Any]] | None:
    """The floor id and placement with this id."""
    for floor in dicts(building.get("floors")):
        for placement in dicts(floor.get("placements")):
            if placement.get("id") == placement_id:
                return floor["id"], placement
    return None


def set_placement(
    building: dict[str, Any], given: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """The plan with a device placed, or one moved or changed by ``id``.

    Fields left out stay as they were; null forgets one. Returns the plan,
    the placement as kept (with its ``floor_id``) and None; or the plan
    unchanged, None and what's wrong, for people.
    """
    fields = dict(given)
    placement_id = fields.pop("id", None)
    floor_id = fields.pop("floor_id", None)
    before: dict[str, Any] = {}
    if placement_id is not None:
        found = find_placement(building, placement_id)
        if found is None:
            return building, None, "That device isn't on the plan any more"
        floor_id = floor_id or found[0]
        before = found[1]
    elif floor_id is None or "x" not in fields or "z" not in fields:
        return building, None, "It needs a floor and a place on it"
    else:
        placement_id = f"placement-{uuid4().hex[:12]}"
        _ = fields.setdefault("y", None)

    for key, (low, high, name) in _RANGES.items():
        if key not in fields or (fields[key] is None and key not in ("x", "z")):
            continue
        value = number(fields[key])
        if value is None or not low <= value <= high:
            return building, None, f"That {name} isn't possible"
        fields[key] = round(value % 360.0 if key == "rotation" else value, 3) + 0.0
    kind = fields.get("kind")
    if kind is not None and not (isinstance(kind, str) and _KIND.match(kind)):
        return building, None, "A kind is lower-case letters, numbers and _"

    placement = {**before, **fields, "id": placement_id}
    # A new position is no longer the guess it may have been, unless it says so.
    moved = "x" in fields or "z" in fields
    if placement.get("estimated") is not True or (moved and "estimated" not in fields):
        _ = placement.pop("estimated", None)
    if number(placement.get("x")) is None or number(placement.get("z")) is None:
        # One stored without a place it can be drawn at needs one first.
        return building, None, "It needs a floor and a place on it"
    for key in _CLEARABLE:
        if placement.get(key, "") is None:
            del placement[key]
    entity_id = text(placement.get("entity_id"))
    device_id = text(placement.get("device_id"))
    if not entity_id and not device_id:
        return building, None, "It needs a device or an entity"
    if not any(f["id"] == floor_id for f in dicts(building.get("floors"))):
        return building, None, "That floor isn't on the plan"
    for floor in building["floors"]:
        for other in dicts(floor.get("placements")):
            if other.get("id") == placement_id:
                continue
            other_entity = text(other.get("entity_id"))
            if entity_id and other_entity and _same_entity(placement, other):
                return building, None, "That entity is already on the plan"
            if not entity_id and not other_entity:
                if other.get("device_id") == device_id:
                    return building, None, "That device is already on the plan"
    plan = _with(building, placement_id, floor_id, placement)
    return plan, {**placement, "floor_id": floor_id}, None


def remove_placement(
    building: dict[str, Any], placement_id: str
) -> dict[str, Any] | None:
    """The plan without this placement, or None if it isn't there."""
    if find_placement(building, placement_id) is None:
        return None
    return _with(building, placement_id)


# What only a user says about a placement.
_USER_SET: Final = ("y", "kind", "rotation", "fov", "reach", "tap")


def remove_guesses(building: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The plan without auto-place's guesses that nobody has touched since.

    A guess somebody has given a height, kind, heading, field of view,
    range or tap is theirs now and stays. Returns the plan and the ids removed.
    """
    removed: list[str] = []
    floors: list[dict[str, Any]] = []
    for floor in building["floors"]:
        kept: list[Any] = []
        for item in cast("list[Any]", floor["placements"]):
            placement = cast("dict[str, Any]", item if isinstance(item, dict) else {})
            if placement.get("estimated") is True and all(
                placement.get(key) is None for key in _USER_SET
            ):
                removed.append(str(placement.get("id")))
            else:
                kept.append(item)
        floors.append({**floor, "placements": kept})
    return {**building, "floors": floors}, removed


def _with(
    building: dict[str, Any],
    placement_id: str,
    floor_id: str | None = None,
    placement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The plan with the placement taken out, and put on ``floor_id``."""
    floors: list[dict[str, Any]] = []
    for floor in building["floors"]:
        kept = [
            item
            for item in floor["placements"]
            if not any(p.get("id") == placement_id for p in dicts([item]))
        ]
        if placement is not None and floor["id"] == floor_id:
            kept.append(placement)
        floors.append({**floor, "placements": kept})
    return {**building, "floors": floors}
