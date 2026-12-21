"""The floor plan's stored format: NeonPlan 3D's building format (#929).

AOD keeps the home's plan in NeonPlan 3D's layout, a subset of it with
the same names and conventions, so a NeonPlan plan imports almost as it is
(#965) and AOD's plan exports just as easily. The format is data; no
NeonPlan code is used.

Conventions (see docs/docs/technical/floor-plan-format.md):

- Lengths in metres, rounded to the millimetre on every clean, so saves
  never drift.
- One frame for the home: x to the right, z down the plan (from the top of
  the drawing to the bottom), y up. Floors stack on it by ``elevation``.
- Angles in degrees clockwise on the plan. A ``rotation`` of 0 faces down
  the plan (+z); ``settings.north`` is where north points, clockwise from
  up.
- A room's ``points`` are its outline's corners in order, along the middle
  of its walls; a rectangle is four of them.

Extra keys on the building, a floor or a room are kept, so a plan
imported from NeonPlan keeps what AOD doesn't use through AOD's saves.
AOD's own additions ride along the same way: a room's ``measured`` and the
building's optional ``geo`` anchor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Final, cast

PLAN_VERSION: Final = 1

# The default storey height (m), as NeonPlan's.
DEFAULT_FLOOR_HEIGHT: Final = 2.5
# Lengths beyond a kilometre from the origin are no home's.
MAX_COORD: Final = 1000.0
MAX_ROOM_POINTS: Final = 200
# The floor of the areas on no Home Assistant floor.
HOME_FLOOR_ID: Final = "home"

DEFAULT_SETTINGS: Final[dict[str, float]] = {
    "north": 0.0,
    "wall_exterior": 0.24,
    "wall_interior": 0.12,
    "grid": 0.05,
}


def empty_building() -> dict[str, Any]:
    """A plan without floors."""
    return {"version": PLAN_VERSION, "floors": [], "settings": dict(DEFAULT_SETTINGS)}


def to_mm(value: float) -> float:
    """A length rounded to the millimetre, without a negative zero."""
    return round(value, 3) + 0.0


def _number(value: object) -> float | None:
    # bool is an int to Python, never a length.
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _coord(value: object) -> float | None:
    number = _number(value)
    if number is None or abs(number) > MAX_COORD:
        return None
    return to_mm(number)


def _points(raw: object) -> list[list[float]] | None:
    if not isinstance(raw, list):
        return None
    corners = cast("list[object]", raw)
    if not 3 <= len(corners) <= MAX_ROOM_POINTS:
        return None
    points: list[list[float]] = []
    for corner in corners:
        if not isinstance(corner, list | tuple):
            return None
        pair = list(cast("list[object] | tuple[object, ...]", corner))
        if len(pair) != 2:
            return None
        x, z = _coord(pair[0]), _coord(pair[1])
        if x is None or z is None:
            return None
        points.append([x, z])
    return points


def _room(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    room = dict(cast("dict[str, Any]", raw))
    points = _points(room.get("points"))
    if points is None or not isinstance(room.get("id"), str) or not room["id"]:
        return None
    area_id = room.get("area_id")
    room["area_id"] = area_id if isinstance(area_id, str) and area_id else None
    room["name"] = room["name"] if isinstance(room.get("name"), str) else room["id"]
    room["points"] = points
    if "measured" in room:
        if room["measured"] is True:
            room["measured"] = True
        else:
            del room["measured"]
    return room


def _floor(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    floor = dict(cast("dict[str, Any]", raw))
    if not isinstance(floor.get("id"), str) or not floor["id"]:
        return None
    floor["name"] = floor["name"] if isinstance(floor.get("name"), str) else floor["id"]
    elevation = _coord(floor.get("elevation"))
    floor["elevation"] = elevation if elevation is not None else 0.0
    height = _number(floor.get("height"))
    floor["height"] = (
        to_mm(height)
        if height is not None and 1 <= height <= 20
        else DEFAULT_FLOOR_HEIGHT
    )
    ha_floor = floor.get("ha_floor")
    floor["ha_floor"] = ha_floor if isinstance(ha_floor, str) and ha_floor else None
    rooms: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_rooms = floor.get("rooms")
    for item in cast("list[object]", raw_rooms) if isinstance(raw_rooms, list) else []:
        room = _room(item)
        # A room id names one room; a second is a broken plan's echo.
        if room is not None and room["id"] not in seen:
            seen.add(room["id"])
            rooms.append(room)
    floor["rooms"] = rooms
    # Openings (#933) and placements (#935) are kept as they come until
    # their steps check them.
    for key in ("openings", "placements"):
        floor[key] = floor[key] if isinstance(floor.get(key), list) else []
    return floor


def clean_building(raw: object) -> dict[str, Any]:
    """The plan as AOD keeps it: well-formed, in mm-rounded metres.

    Malformed floors and rooms are dropped, not fatal: a damaged Store
    shows a smaller plan, never none. Extra keys are kept.
    """
    if not isinstance(raw, dict):
        return empty_building()
    building = dict(cast("dict[str, Any]", raw))
    building["version"] = PLAN_VERSION
    settings: dict[str, object] = dict(DEFAULT_SETTINGS)
    raw_settings: object = building.get("settings")
    if isinstance(raw_settings, dict):
        for key, value in cast("dict[str, object]", raw_settings).items():
            number = _number(value)
            if key not in DEFAULT_SETTINGS:
                settings[key] = value
            elif number is not None:
                settings[key] = (
                    (number % 360.0) + 0.0 if key == "north" else to_mm(number)
                )
    building["settings"] = settings
    floors: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_floors = building.get("floors")
    for item in (
        cast("list[object]", raw_floors) if isinstance(raw_floors, list) else []
    ):
        floor = _floor(item)
        if floor is not None and floor["id"] not in seen:
            seen.add(floor["id"])
            floors.append(floor)
    building["floors"] = floors
    geo: object = building.get("geo")
    if geo is not None:
        anchor = cast("dict[str, object]", geo) if isinstance(geo, dict) else {}
        lat, lon = _number(anchor.get("lat")), _number(anchor.get("lon"))
        if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180:
            del building["geo"]
        else:
            building["geo"] = {"lat": lat, "lon": lon}
    return building


def without_geo(building: dict[str, Any]) -> dict[str, Any]:
    """The plan without the home's location, for anything leaving HA."""
    return {k: v for k, v in building.items() if k != "geo"}


# --- Version 1: rectangles in centimetres, one per area (#772) ---


def rect_points(rect: list[int]) -> list[list[float]]:
    """A v1 rectangle ``[x, y, width, depth]`` (cm) as four corners (m).

    v1's y already ran down the plan, so it is z as it is.
    """
    x, z, width, depth = (v / 100 for v in rect)
    return [
        [to_mm(x), to_mm(z)],
        [to_mm(x + width), to_mm(z)],
        [to_mm(x + width), to_mm(z + depth)],
        [to_mm(x), to_mm(z + depth)],
    ]


def rect_of(points: list[list[float]]) -> list[int]:
    """A room's bounding box as a v1 rectangle (cm), for the old editor."""
    xs = [p[0] for p in points]
    zs = [p[1] for p in points]
    left, top = round(min(xs) * 100), round(min(zs) * 100)
    return [left, top, round(max(xs) * 100) - left, round(max(zs) * 100) - top]


@dataclass(frozen=True)
class PlanContext:
    """What a plan needs from Home Assistant to place an area's room.

    ``areas`` maps an area id to its name and HA floor (or None);
    ``floors`` maps an HA floor id to its name and level.
    """

    areas: dict[str, tuple[str, str | None]]
    floors: dict[str, tuple[str, int | None]]
    home_name: str

    def floor_for(self, area_id: str) -> dict[str, Any]:
        """A new, empty floor for the area's HA floor."""
        ha_floor = self.areas.get(area_id, (area_id, None))[1]
        if ha_floor is None or ha_floor not in self.floors:
            return {
                "id": HOME_FLOOR_ID,
                "name": self.home_name,
                "elevation": 0.0,
                "height": DEFAULT_FLOOR_HEIGHT,
                "ha_floor": None,
                "rooms": [],
                "openings": [],
                "placements": [],
            }
        name, level = self.floors[ha_floor]
        return {
            "id": ha_floor,
            "name": name,
            "elevation": to_mm((level or 0) * DEFAULT_FLOOR_HEIGHT),
            "height": DEFAULT_FLOOR_HEIGHT,
            "ha_floor": ha_floor,
            "rooms": [],
            "openings": [],
            "placements": [],
        }


def _has_content(floor: dict[str, Any]) -> bool:
    return any(
        isinstance(value, list) and len(cast("list[object]", value)) > 0
        for value in floor.values()
    )


def apply_rects(
    building: dict[str, Any],
    rects: dict[str, list[int]],
    measured: list[str],
    context: PlanContext,
) -> dict[str, Any]:
    """The plan with the old editor's rectangles written into it.

    The editor sends every area's rectangle, replacing the stored ones, so
    an area's room that isn't sent is removed; rooms tied to no area (from
    an import) are never the editor's and stay. A floor left with nothing
    on it is dropped.
    """
    plan = clean_building(building)
    placed: set[str] = set()
    for floor in plan["floors"]:
        rooms: list[dict[str, Any]] = []
        for room in floor["rooms"]:
            area_id = room["area_id"]
            if area_id is None:
                rooms.append(room)
            elif area_id in rects and area_id not in placed:
                placed.add(area_id)
                rooms.append(_room_from_rect(room, area_id, rects, measured))
        floor["rooms"] = rooms
    for area_id in sorted(set(rects) - placed):
        floor = context.floor_for(area_id)
        existing = next((f for f in plan["floors"] if f["id"] == floor["id"]), None)
        if existing is None:
            plan["floors"].append(floor)
            existing = floor
        name = context.areas.get(area_id, (area_id, None))[0]
        existing["rooms"].append(
            _room_from_rect({"id": area_id, "name": name}, area_id, rects, measured)
        )
    plan["floors"] = sorted(
        (f for f in plan["floors"] if _has_content(f)),
        key=lambda f: (f["elevation"], f["id"]),
    )
    return plan


def _room_from_rect(
    room: dict[str, Any],
    area_id: str,
    rects: dict[str, list[int]],
    measured: list[str],
) -> dict[str, Any]:
    room = {**room, "area_id": area_id, "points": rect_points(rects[area_id])}
    room.pop("measured", None)
    if area_id in measured:
        room["measured"] = True
    return room


def rects_of(building: dict[str, Any]) -> tuple[dict[str, list[int]], list[str]]:
    """The plan as the old editor reads it: area rectangles, measured ones."""
    rects: dict[str, list[int]] = {}
    measured: list[str] = []
    for floor in building.get("floors", []):
        for room in floor.get("rooms", []):
            area_id = room.get("area_id")
            if not area_id or area_id in rects:
                continue
            rects[area_id] = rect_of(room["points"])
            if room.get("measured") is True:
                measured.append(area_id)
    return rects, sorted(measured)


def migrate_v1(old: object, context: PlanContext) -> dict[str, Any]:
    """A v1 plan (``rooms`` rectangles and ``measured``) as a v2 building."""
    rects: dict[str, list[int]] = {}
    data = cast("dict[str, object]", old) if isinstance(old, dict) else {}
    raw_rooms = data.get("rooms")
    if isinstance(raw_rooms, dict):
        for area_id, rect in cast("dict[object, object]", raw_rooms).items():
            if not isinstance(area_id, str) or not isinstance(rect, list):
                continue
            values = cast("list[object]", rect)
            ints = [
                v
                for v in values
                if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 20000
            ]
            if len(values) == len(ints) == 4 and ints[2] >= 1 and ints[3] >= 1:
                rects[area_id] = ints
    raw_measured = data.get("measured")
    measured = (
        [v for v in cast("list[object]", raw_measured) if isinstance(v, str)]
        if isinstance(raw_measured, list)
        else []
    )
    return apply_rects(empty_building(), rects, measured, context)
