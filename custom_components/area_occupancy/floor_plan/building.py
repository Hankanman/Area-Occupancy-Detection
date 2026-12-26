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
- A room's ``points`` are its outline's corners in order, as drawn: along
  the wall middles or, from NeonPlan's editor, often the inside faces.
  A rectangle is four of them.

Extra keys on the building, a floor or a room are kept, so a plan
imported from NeonPlan keeps what AOD doesn't use through AOD's saves.
AOD's own additions ride along the same way: a room's ``measured`` and
``outdoor``, and the building's optional ``geo`` anchor and ``osm_outline``
(#948).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Final, cast

from .image import IMAGE_KEY, clean_image
from .links import dicts
from .openings import DECIDED_KEY, carry_openings, decided_doors, drop_stray_guesses
from .placements import carry_placements, refit_placements
from .shapes import outline_problem

PLAN_VERSION: Final = 1

# The default storey height (m), as NeonPlan's.
DEFAULT_FLOOR_HEIGHT: Final = 2.5
# Lengths beyond a kilometre from the origin are no home's.
MAX_COORD: Final = 1000.0
MAX_ROOM_POINTS: Final = 200
# Free-standing walls sent to the page: far more than a home has.
MAX_PAGE_WALLS: Final = 1000
# NeonPlan's ids are a few characters; a longer one isn't sent.
MAX_WALL_ID: Final = 64
# The floor of the areas on no Home Assistant floor. HA slugifies floor
# ids with underscores, so a hyphen keeps this one from meeting a floor
# the user named "Home".
HOME_FLOOR_ID: Final = "aod-home"
# A floor's own keys; anything else on it is another tool's and keeps it.
_FLOOR_KEYS: Final = frozenset(
    {"id", "name", "elevation", "height", "ha_floor", "rooms", "openings", "placements"}
)
# The old editor's rectangles: whole cm, 0–200 m from the plan's top left.
RECT_LIMIT_CM: Final = 20000

# The house's outline as OpenStreetMap has it (#948), a starting point.
OSM_OUTLINE_KEY: Final = "osm_outline"
OSM_SOURCE: Final = "OpenStreetMap"
# Its licence (ODbL) asks for these wherever it is shown.
OSM_ATTRIBUTION: Final = "© OpenStreetMap contributors"
OSM_ATTRIBUTION_URL: Final = "https://www.openstreetmap.org/copyright"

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
    try:
        number = float(value)
    except OverflowError:  # an int past float's range
        return None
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
    # Flags are true or absent.
    for flag in ("measured", "outdoor"):
        if flag in room and room[flag] is not True:
            del room[flag]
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
    # Said by nobody: true or absent, for the public document (#939). Kept
    # once set, as a plan is cleaned again after the 0 was filled in.
    assumed = elevation is None or floor.get("elevation_assumed") is True
    floor.pop("elevation_assumed", None)
    if assumed:
        floor["elevation_assumed"] = True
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
    # Kept as they come: openings (#933) and placements (#935) are checked
    # when saved, and reading skips one it can't place.
    for key in ("openings", "placements"):
        floor[key] = floor[key] if isinstance(floor.get(key), list) else []
    # The picture under the floor (#941). Left out of _FLOOR_KEYS, so a
    # floor with one is kept when its last room goes.
    if IMAGE_KEY in floor:
        image = clean_image(floor.pop(IMAGE_KEY))
        if image is not None:
            floor[IMAGE_KEY] = image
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
    # One order everywhere, so every read and save picks the same room.
    building["floors"] = sorted(floors, key=_floor_order)
    geo: object = building.get("geo")
    if geo is not None:
        anchor = cast("dict[str, object]", geo) if isinstance(geo, dict) else {}
        lat, lon = _number(anchor.get("lat")), _number(anchor.get("lon"))
        if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180:
            del building["geo"]
        else:
            building["geo"] = {**anchor, "lat": lat, "lon": lon}
    if OSM_OUTLINE_KEY in building:
        raw_outline: object = building[OSM_OUTLINE_KEY]
        outline = (
            dict(cast("dict[str, Any]", raw_outline))
            if isinstance(raw_outline, dict)
            else {}
        )
        if (points := _points(outline.get("points"))) is None:
            del building[OSM_OUTLINE_KEY]
        else:
            building[OSM_OUTLINE_KEY] = {**outline, "points": points}
    return building


# What the page is sent of a plan: only what drawing it needs. A plan from
# NeonPlan (#965) carries much more (its surroundings' lat/lon, presence
# and energy entities, card templates), and none of that is the page's.
_PAGE_SETTINGS: Final = ("north", "wall_exterior", "wall_interior", "grid", "units")
_PAGE_FLOOR: Final = ("id", "name", "elevation", "height", "ha_floor")
_PAGE_ROOM: Final = (
    "id",
    "name",
    "area_id",
    "points",
    "measured",
    "outdoor",
    "ground",
)
_PAGE_OUTLINE: Final = (
    "points",
    "source",
    "starting_point",
    "north",
    "squared",
    "holes_dropped",
)
_PAGE_OPENING: Final = (
    "id",
    "room_id",
    "edge",
    "offset",
    "width",
    "type",
    "wall",
    "hinge",
    "swing",
    "leaves",
    "style",
    "contact",
    "sensor",
    "assumed",
)


def _pick(item: object, keys: tuple[str, ...]) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    source = cast("dict[str, Any]", item)
    return {k: source[k] for k in keys if k in source}


def _picked(items: list[Any], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    return [p for p in (_pick(i, keys) for i in items) if p is not None]


def _page_walls(raw: object) -> list[dict[str, Any]]:
    """NeonPlan's free-standing walls, which block what a sensor sees (#938).

    Their ids (openings name them) and ends only: ends that are points on the
    plan, and no more walls than a drawing can use.
    """
    out: list[dict[str, Any]] = []
    for item in cast("list[object]", raw) if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        source = cast("dict[str, object]", item)
        ends = [_wall_end(source.get(end)) for end in ("a", "b")]
        if ends[0] is None or ends[1] is None:
            continue
        # One without a usable id still blocks: no opening can name it.
        ident = source.get("id")
        named = (
            {"id": ident}
            if isinstance(ident, str) and 0 < len(ident) <= MAX_WALL_ID
            else {}
        )
        out.append({**named, "a": ends[0], "b": ends[1]})
        if len(out) == MAX_PAGE_WALLS:
            break
    return out


def _wall_end(raw: object) -> list[float] | None:
    if not isinstance(raw, list) or len(cast("list[object]", raw)) != 2:
        return None
    x, z = (_coord(v) for v in cast("list[object]", raw))
    return None if x is None or z is None else [x, z]


def for_page(building: dict[str, Any]) -> dict[str, Any]:
    """A cleaned plan as the page gets it: an allowlist, never the home's location.

    Without the placements: the reply lists those once, on their own (#935).
    """
    settings = _pick(building.get("settings"), _PAGE_SETTINGS) or {}
    floors: list[dict[str, Any]] = []
    for floor in building.get("floors", []):
        page = _pick(floor, _PAGE_FLOOR) or {}
        page["rooms"] = _picked(floor.get("rooms", []), _PAGE_ROOM)
        page["openings"] = _picked(floor.get("openings", []), _PAGE_OPENING)
        if walls := _page_walls(floor.get("walls")):
            page["walls"] = walls
        floors.append(page)
    page = {
        "version": building.get("version"),
        "floors": floors,
        "settings": settings,
    }
    if isinstance(outline := building.get(OSM_OUTLINE_KEY), dict):
        page[OSM_OUTLINE_KEY] = outline_for_page(cast("dict[str, Any]", outline))
    return page


def outline_for_page(outline: dict[str, Any]) -> dict[str, Any]:
    """An OpenStreetMap outline as it is sent: never without its attribution."""
    return {
        **(_pick(outline, _PAGE_OUTLINE) or {}),
        "attribution": OSM_ATTRIBUTION,
        "attribution_url": OSM_ATTRIBUTION_URL,
    }


def _removed_areas(building: dict[str, Any]) -> list[str]:
    """The areas whose room was taken off the plan (#932)."""
    raw: object = building.get("removed_areas")
    if not isinstance(raw, list):
        return []
    return sorted({a for a in cast("list[object]", raw) if isinstance(a, str) and a})


def _placed_areas(building: dict[str, Any]) -> set[str]:
    return {
        r["area_id"] for f in building["floors"] for r in f["rooms"] if r["area_id"]
    }


def _note_removed(plan: dict[str, Any], areas: list[str]) -> None:
    """Keep as removed those of ``areas`` that have no room on the plan."""
    if rest := sorted(set(areas) - _placed_areas(plan)):
        plan["removed_areas"] = rest
    else:
        _ = plan.pop("removed_areas", None)


def areas_taken_off(building: dict[str, Any], tracked: set[str]) -> bool:
    """Whether an AOD area was taken off the plan and has no room on it."""
    return bool((set(_removed_areas(building)) & tracked) - _placed_areas(building))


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


def _is_rectangle(points: list[list[float]]) -> bool:
    """Four corners on two xs and two zs: a rectangle square to the plan."""
    xs = {p[0] for p in points}
    zs = {p[1] for p in points}
    return (
        len(points) == 4
        and len(xs) == len(zs) == 2
        and {(p[0], p[1]) for p in points} == {(x, z) for x in xs for z in zs}
    )


def _editor_rect(room: dict[str, Any]) -> list[int] | None:
    """The room as the old editor holds it, or None when it can't.

    Only a rectangle square to the plan and on it: the editor would
    flatten any other outline, and its reset would delete it. Nor an
    outdoor room, which the editor's sketch can't show.
    """
    points = room["points"]
    if room.get("outdoor") or not _is_rectangle(points):
        return None
    rect = rect_of(points)
    return rect if rect_is_valid(rect) else None


def rect_is_valid(rect: object) -> bool:
    """Whether the old editor can hold this rectangle."""
    if not isinstance(rect, list):
        return False
    values = cast("list[object]", rect)
    return (
        len(values) == 4
        # bool is an int to Python, never a measurement.
        and all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= RECT_LIMIT_CM
            for v in values
        )
        and cast("int", values[2]) >= 1
        and cast("int", values[3]) >= 1
    )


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
        return self.new_floor(self.areas.get(area_id, (area_id, None))[1])

    def new_floor(self, ha_floor: str | None) -> dict[str, Any]:
        """A new, empty floor for an HA floor, or the home floor."""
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


def _keep_floor(floor: dict[str, Any]) -> bool:
    """A floor stays while it holds anything: content, or another tool's keys."""
    return any(
        (isinstance(value, list) and len(cast("list[object]", value)) > 0)
        or key not in _FLOOR_KEYS
        for key, value in floor.items()
    )


def drop_if_empty(building: dict[str, Any], floor: dict[str, Any]) -> None:
    """Take a floor off the plan once it holds nothing."""
    if not _keep_floor(floor):
        building["floors"].remove(floor)


def _is_home_floor(floor: dict[str, Any]) -> bool:
    """AOD's floor for areas on no HA floor (suffixed if its id was taken)."""
    return floor["ha_floor"] is None and bool(
        re.fullmatch(rf"{re.escape(HOME_FLOOR_ID)}(-\d+)?", floor["id"])
    )


def _floor_order(floor: dict[str, Any]) -> tuple[float, bool, str]:
    """Lowest first; at one height the home floor last, then by id."""
    return (floor["elevation"], _is_home_floor(floor), floor["id"])


def _first_rooms(building: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each area's first room in plan order: the one the old editor shows."""
    first: dict[str, dict[str, Any]] = {}
    for floor in building.get("floors", []):
        for room in floor.get("rooms", []):
            area_id = room.get("area_id")
            if area_id and area_id not in first:
                first[area_id] = room
    return first


def _floor_to_use(plan: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """The plan's floor for a new room, adding ``new`` if there is none.

    A floor is found by its HA floor, or for areas on none, as the home
    floor (unbound, by id); a different floor already holding that id
    gets ``new`` a fresh one, so two floors are never merged.
    """
    floors: list[dict[str, Any]] = plan["floors"]
    for floor in floors:
        if new["ha_floor"] is not None and floor["ha_floor"] == new["ha_floor"]:
            return floor
        if new["ha_floor"] is None and _is_home_floor(floor):
            return floor
    taken = {f["id"] for f in plan["floors"]}
    base, n = new["id"], 2
    while new["id"] in taken:
        new["id"] = f"{base}-{n}"
        n += 1
    plan["floors"].append(new)
    return new


def _free_room_id(plan: dict[str, Any], wanted: str) -> str:
    taken = {r["id"] for f in plan["floors"] for r in f["rooms"]}
    room_id, n = wanted, 2
    while room_id in taken:
        room_id = f"{wanted}-{n}"
        n += 1
    return room_id


def _outlines(floor: dict[str, Any]) -> dict[str, list[list[float]]]:
    return {r["id"]: r["points"] for r in floor["rooms"]}


def apply_rects(
    building: dict[str, Any],
    rects: dict[str, list[int]],
    measured: list[str],
    context: PlanContext,
    areas: set[str] | None = None,
    *,
    new_guesses: bool = False,
) -> dict[str, Any]:
    """The plan with the old editor's rectangles written into it.

    ``new_guesses`` says the sketch's doors are being sent afresh, so the
    assumed ones go; else those that still fit stay. An empty save starts
    over, and forgets which doors a person settled.

    The editor holds one rectangle per area: each area's first room, when
    its outline is a rectangle square to the plan and on it. It sends every one it holds, so
    such a room that isn't sent is removed, and one whose rectangle is
    unchanged keeps its own outline. Every other room (tied to no area, an
    area's second, or one the editor can't show) is not the editor's and
    stays; an area with such a room gets no new one from the editor.
    ``areas``, when given, are the areas the editor shows (AOD's); rooms
    of any other area are left alone. A floor is dropped only when nothing at all is left on it.
    """
    plan = clean_building(building)
    first = _first_rooms(plan)
    editable = {
        area_id: id(room)
        for area_id, room in first.items()
        if (areas is None or area_id in areas) and _editor_rect(room) is not None
    }
    for floor in plan["floors"]:
        if new_guesses:
            floor["openings"] = [
                o
                for o in floor["openings"]
                if not (
                    isinstance(o, dict) and cast("dict[str, Any]", o).get("assumed")
                )
            ]
        was = _outlines(floor)
        rooms: list[dict[str, Any]] = []
        for room in floor["rooms"]:
            area_id = room["area_id"]
            if area_id is None or editable.get(area_id) != id(room):
                rooms.append(room)
            elif area_id in rects:
                changed = _room_from_rect(room, area_id, rects, measured)
                floor["openings"] = carry_openings(
                    floor["openings"], room["id"], room["points"], changed["points"]
                )
                rooms.append(changed)
        floor["rooms"] = rooms
        floor["placements"] = carry_placements(
            floor["placements"], was, _outlines(floor)
        )
    shown = set(rects) if areas is None else set(rects) & areas
    for area_id in sorted(shown - set(first)):
        floor = _floor_to_use(plan, context.floor_for(area_id))
        name = context.areas.get(area_id, (area_id, None))[0]
        room = {"id": _free_room_id(plan, area_id), "name": name}
        floor["rooms"].append(_room_from_rect(room, area_id, rects, measured))
    plan["floors"] = sorted(
        (f for f in plan["floors"] if _keep_floor(f)),
        key=_floor_order,
    )
    # An empty save is Auto arrange: the sketch starts again, with every area.
    _note_removed(plan, _removed_areas(plan) if rects else [])
    if not rects:
        _ = plan.pop(DECIDED_KEY, None)
    return drop_stray_guesses(plan)


def _room_from_rect(
    room: dict[str, Any],
    area_id: str,
    rects: dict[str, list[int]],
    measured: list[str],
) -> dict[str, Any]:
    rect = rects[area_id]
    old = room.get("points")
    # The editor sends every room at once: one it didn't move keeps its
    # own outline and millimetres.
    points = old if old and rect_of(old) == rect else rect_points(rect)
    room = {**room, "area_id": area_id, "points": points}
    room.pop("measured", None)
    if area_id in measured:
        room["measured"] = True
    return room


def clean_outline(raw: object) -> list[list[float]] | None:
    """An outline as the plan keeps it (mm-rounded metres), or None."""
    return _points(raw)


def find_room(
    building: dict[str, Any], room_id: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The room with this id and its floor, or None."""
    return next(
        (
            (floor, room)
            for floor in building.get("floors", [])
            for room in floor["rooms"]
            if room["id"] == room_id
        ),
        None,
    )


def named_floor(
    plan: dict[str, Any], floor_id: str, context: PlanContext
) -> dict[str, Any] | None:
    """The floor of this id, the plan's or HA's, added to the plan if need be."""
    floors: list[dict[str, Any]] = plan["floors"]
    for key in ("id", "ha_floor"):
        for floor in floors:
            if floor[key] == floor_id:
                return floor
    if floor_id == HOME_FLOOR_ID:
        return _floor_to_use(plan, context.new_floor(None))
    if floor_id in context.floors:
        return _floor_to_use(plan, context.new_floor(floor_id))
    return None


def set_outline(
    building: dict[str, Any],
    area_id: str | None,
    points: list[list[float]],
    measured: bool,
    context: PlanContext,
    *,
    room_id: str | None = None,
    name: str | None = None,
    floor_id: str | None = None,
    outdoor: bool | None = None,
    add: bool = False,
) -> tuple[dict[str, Any], str | None]:
    """The plan with a room given this outline (#931, #932).

    The room is the one with ``room_id``, else ``area_id``'s first (the one
    the editor shows). An area with none gets one, on ``floor_id`` or else
    its HA floor. With neither id it is a new room of no area, which needs a
    ``name`` and a ``floor_id``. ``name`` and ``outdoor`` are left as they
    are when None. ``add`` says a new room is meant, and is refused for an
    area that already has one: a page out of date mustn't move it.

    Returns the plan and None, or the plan unchanged and what's wrong, for
    people: the outline must be a simple polygon with no wall under
    ``MIN_EDGE`` that overlaps no other room on its floor.
    """
    plan = clean_building(building)
    found: dict[str, Any] | None
    if room_id is not None:
        held = find_room(plan, room_id)
        if held is None:
            return clean_building(building), "That room isn't on the plan"
        found = held[1]
        if area_id is not None and found["area_id"] != area_id:
            return clean_building(building), "That room isn't that area's"
    else:
        found = _first_rooms(plan).get(area_id) if area_id else None
    if add and found is not None:
        held_by = context.areas.get(found["area_id"], (found["name"], None))[0]
        return clean_building(building), f"{held_by} already has a room on the plan"
    if found is None:
        if area_id is None and (name is None or floor_id is None):
            return clean_building(building), "A room of no area needs a name and floor"
        floor = (
            _floor_to_use(plan, context.floor_for(area_id or ""))
            if floor_id is None
            else named_floor(plan, floor_id, context)
        )
        if floor is None:
            return clean_building(building), "No such floor"
        room: dict[str, Any] = {
            "id": _free_room_id(plan, area_id or "room"),
            "name": context.areas.get(area_id or "", (area_id, None))[0],
            "area_id": area_id,
        }
        new = True
    else:
        room = found
        floor = next(f for f in plan["floors"] if any(r is room for r in f["rooms"]))
        new = False
        if floor_id is not None and floor_id not in (floor["id"], floor["ha_floor"]):
            return clean_building(building), "That room is on another floor"
    if name is not None:
        room["name"] = name
    others = [(r["name"], r["points"]) for r in floor["rooms"] if r is not room]
    if (problem := outline_problem(points, others)) is not None:
        return clean_building(building), problem
    was = _outlines(floor)
    if not new:
        floor["openings"] = carry_openings(
            floor["openings"], room["id"], room["points"], points
        )
    room["points"] = points
    floor["placements"] = carry_placements(
        floor["placements"], was, {**was, room["id"]: points}
    )
    _ = room.pop("measured", None)
    if measured:
        room["measured"] = True
    if outdoor is True:
        room["outdoor"] = True
    elif outdoor is False:
        _ = room.pop("outdoor", None)
    if new:
        floor["rooms"].append(room)
        # A floor added for it goes in its place, as everywhere else.
        plan["floors"] = sorted(plan["floors"], key=_floor_order)
    _note_removed(plan, _removed_areas(plan))
    return drop_stray_guesses(plan), None


def remove_room(
    building: dict[str, Any], room_id: str, tracked: set[str]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | None:
    """The plan without a room (#932), or None if it isn't there.

    Returns the plan, the room taken off and the doors and windows that were
    on its walls, which go with it. Placed devices sit on the floor, not in
    a room, so they stay, and keep their floor even when its last room goes.
    An area of ``tracked`` (AOD's) left with no room is noted in
    ``removed_areas``: the page then keeps drawing the plan, rather than a
    sketch that would show the area again.
    """
    plan = clean_building(building)
    held = find_room(plan, room_id)
    if held is None:
        return None
    floor, room = held
    floor["rooms"] = [r for r in floor["rooms"] if r is not room]
    gone: list[dict[str, Any]] = []
    kept: list[Any] = []
    for item in floor["openings"]:
        opening = cast("dict[str, Any]", item) if isinstance(item, dict) else None
        if opening is not None and opening.get("room_id") == room_id:
            gone.append(opening)
        else:
            kept.append(item)
    floor["openings"] = kept
    if room["area_id"] in tracked:
        _note_removed(plan, [*_removed_areas(plan), room["area_id"]])
    plan = drop_stray_guesses(plan)
    plan["floors"] = [f for f in plan["floors"] if _keep_floor(f)]
    return plan, room, gone


def more_to_lose(
    building: dict[str, Any],
    floor_id: str,
    room_ids: set[str],
    openings: set[str],
    measured: set[str],
) -> bool:
    """Whether re-sketching these rooms would lose more than was asked about."""
    floors = [f for f in building["floors"] if f["id"] == floor_id]
    return any(
        r["id"] in room_ids - measured and r.get("measured")
        for f in floors
        for r in f["rooms"]
    ) or any(
        o.get("room_id") in room_ids
        and isinstance(o.get("id"), str)
        and o["id"] not in openings
        for f in floors
        for o in dicts(f["openings"])
    )


def resketch_floor(
    building: dict[str, Any],
    floor_id: str,
    outlines: dict[str, list[list[float]]],
    tracked: set[str],
) -> tuple[dict[str, Any], str | None]:
    """The plan with some of a floor's rooms sketched afresh (#930).

    Each room in ``outlines``, the first room of an area in ``tracked``
    (AOD's), gets that outline and loses its measurements and the doors and
    windows on its walls: they were on walls that no longer exist. Devices
    in it keep their place within it; the floor's other rooms stay as they
    are. All or nothing: the plan unchanged and what's wrong if any can't be.
    """
    plan = clean_building(building)
    floor = next((f for f in plan["floors"] if f["id"] == floor_id), None)
    if floor is None:
        return clean_building(building), "No such floor"
    if not outlines or not set(outlines) <= {r["id"] for r in floor["rooms"]}:
        return clean_building(building), "Those rooms aren't all on that floor"
    first = _first_rooms(plan)
    if not set(outlines) <= {
        r["id"]
        for r in floor["rooms"]
        if r["area_id"] in tracked and first[r["area_id"]] is r
    }:
        return clean_building(building), "Only a tracked area's room can be sketched"
    was = _outlines(floor)
    for room in floor["rooms"]:
        if room["id"] in outlines:
            room["points"] = outlines[room["id"]]
            _ = room.pop("measured", None)
    for room in floor["rooms"]:
        if room["id"] in outlines:
            others = [(r["name"], r["points"]) for r in floor["rooms"] if r is not room]
            if (problem := outline_problem(room["points"], others)) is not None:
                return clean_building(building), f"{room['name']}: {problem}"
    kept: list[Any] = []
    freed: list[object] = []
    for item in floor["openings"]:
        opening = cast("dict[str, Any]", item) if isinstance(item, dict) else {}
        if opening.get("room_id") not in outlines:
            kept.append(item)
        elif opening.get("assumed") is not True and "between" in opening:
            # A kept door thrown away: its pair may be guessed again. A
            # deleted one has no opening here, and stays decided.
            freed.append(opening["between"])
    floor["openings"] = kept
    if freed:
        plan[DECIDED_KEY] = [p for p in decided_doors(plan) if p not in freed]
    floor["placements"] = refit_placements(floor["placements"], was, _outlines(floor))
    return drop_stray_guesses(plan), None


def rects_of(building: dict[str, Any]) -> tuple[dict[str, list[int]], list[str]]:
    """The plan as the old editor reads it: area rectangles, measured ones.

    Only rooms the editor can hold are given (see ``apply_rects``).
    """
    rects: dict[str, list[int]] = {}
    measured: list[str] = []
    for area_id, room in _first_rooms(building).items():
        rect = _editor_rect(room)
        if rect is None:
            continue
        rects[area_id] = rect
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
            if isinstance(area_id, str) and rect_is_valid(rect):
                rects[area_id] = cast("list[int]", rect)
    raw_measured = data.get("measured")
    measured = (
        [v for v in cast("list[object]", raw_measured) if isinstance(v, str)]
        if isinstance(raw_measured, list)
        else []
    )
    # v1 hid rooms of areas since deleted; they aren't carried over.
    rects = {a: r for a, r in rects.items() if a in context.areas}
    return apply_rects(empty_building(), rects, measured, context)
