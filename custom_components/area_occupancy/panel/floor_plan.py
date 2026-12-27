"""The floor plan's websocket commands (#927): reading, drawing, doors, devices.

AOD knows which areas are next to each other, not their shapes, so until
someone draws the plan the page lays it out itself (a schematic, one per HA
floor). The plan is the page's own, kept in a Store, never area config. The
Store holds NeonPlan 3D's building format (#929); the sketch editor still
reads and writes rectangles, turned to and from the building here.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast, override

import probatio as vol

from homeassistant.components import websocket_api

# Typed upstream with probatio's ``All`` left generic (see panel/page.py).
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    config_validation as cv,
    device_registry as dr,
    floor_registry as fr,
)
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.storage import STORAGE_DIR, Store
from homeassistant.helpers.typing import VolDictType

from ..const import (
    ALL_AREAS_IDENTIFIER,
    CONF_CARRIED_DEVICES,
    DOMAIN,
    FLOOR_PLAN_STORE_KEY,
    FLOOR_PLAN_STORE_VERSION,
    SIGNAL_PLAN_SAVED,
)
from ..floor_plan.building import (
    MAX_ROOM_POINTS,
    OSM_OUTLINE_KEY,
    PlanContext,
    apply_rects,
    areas_taken_off,
    clean_building,
    clean_outline,
    find_room,
    for_page,
    migrate_v1,
    more_to_lose,
    named_floor,
    rects_of,
    remove_room,
    resketch_floor,
    set_outline,
)
from ..floor_plan.image import pictures_by_floor, with_pictures
from ..floor_plan.links import (
    DISMISSED_KEY,
    SUGGESTION_KEY,
    DismissedFull,
    dismissed,
    neighbour_suggestions,
    with_dismissed,
)
from ..floor_plan.openings import (
    MAX_OPENING,
    OPENING_STYLES,
    OPENING_TYPES,
    assume_doors,
    decided_doors,
    remove_opening,
    set_opening,
)
from ..floor_plan.placements import (
    find_placement,
    remove_guesses,
    remove_placement,
    set_placement,
)
from ..floor_plan.storeys import floor_suggestions, move_to_own_floor
from ..integrations.bermuda.devices import (
    bermuda_receivers,
    carried_device_candidates,
    distance_sensors,
    placed_receivers,
    wanted_receivers,
)
from ..integrations.external_plan import (
    TOOLS,
    ExternalPlan,
    PlanRead,
    PlanReason,
    Tool,
    has_own_name,
    parse_plan,
)
from ..utils import loaded_coordinator
from .devices import (
    Registry,
    placements_view,
    refreshed,
    resolve_tap,
    resolve_target,
    unplaced_devices,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from ..coordinator import AreaOccupancyCoordinator

_FLOOR_PLAN_DATA: Final = f"{DOMAIN}_floor_plan_store"
_FLOOR_PLAN_REVISION: Final = f"{DOMAIN}_floor_plan_revision"
# The page's rectangles are in centimetres, as they would be measured: up to
# 200 m, generous, but a bound on what a client can store.
_PLAN_LIMIT_CM: Final = 20000


def _plan_context(hass: HomeAssistant) -> PlanContext:
    """The registries' areas and floors, to place a room on its floor."""
    areas = {
        area.id: (area.name, area.floor_id)
        for area in ar.async_get(hass).areas.values()
    }
    floors = {
        floor.floor_id: (floor.name, floor.level)
        for floor in fr.async_get(hass).async_list_floors()
    }
    return PlanContext(areas, floors, hass.config.location_name or "Home")


class _FloorPlanStore(Store[dict[str, Any]]):
    """The plan's Store, which moves a version 1 plan to the building format."""

    @override
    async def _async_migrate_func(
        self, old_major_version: int, old_minor_version: int, old_data: Any
    ) -> dict[str, Any]:
        if old_major_version == 1:
            return migrate_v1(old_data, _plan_context(self.hass))
        return clean_building(old_data)

    @override
    async def async_save(self, data: dict[str, Any]) -> None:
        await super().async_save(data)
        self.hass.data[_FLOOR_PLAN_REVISION] = plan_revision(self.hass) + 1
        async_dispatcher_send(self.hass, SIGNAL_PLAN_SAVED)


def plan_revision(hass: HomeAssistant) -> int:
    """How often the plan has been saved since Home Assistant started."""
    revision: int = hass.data.get(_FLOOR_PLAN_REVISION, 0)
    return revision


def _floor_plan_store(hass: HomeAssistant) -> Store[dict[str, Any]]:
    store: Store[dict[str, Any]] | None = hass.data.get(_FLOOR_PLAN_DATA)
    if store is None:
        store = _FloorPlanStore(hass, FLOOR_PLAN_STORE_VERSION, FLOOR_PLAN_STORE_KEY)
        hass.data[_FLOOR_PLAN_DATA] = store
    return store


async def _load_building(hass: HomeAssistant) -> dict[str, Any]:
    return clean_building(await _floor_plan_store(hass).async_load())


_FLOOR_PLAN_LOCK: Final = f"{DOMAIN}_floor_plan_lock"


def _floor_plan_lock(hass: HomeAssistant) -> asyncio.Lock:
    """One change to AOD's plan Store at a time.

    Each loads the whole plan, changes its part and saves the whole, so two
    at once would lose one.
    """
    lock: asyncio.Lock | None = hass.data.get(_FLOOR_PLAN_LOCK)
    if lock is None:
        lock = asyncio.Lock()
        hass.data[_FLOOR_PLAN_LOCK] = lock
    return lock


@asynccontextmanager
async def plan_change(hass: HomeAssistant) -> AsyncGenerator[dict[str, Any]]:
    """AOD's plan, held from other changes until the block ends."""
    async with _floor_plan_lock(hass):
        yield await _load_building(hass)


async def save_plan(hass: HomeAssistant, building: dict[str, Any]) -> None:
    """Keep AOD's plan (inside ``plan_change``)."""
    await _floor_plan_store(hass).async_save(building)


async def save_pictures(hass: HomeAssistant, building: dict[str, Any]) -> bool:
    """Keep AOD's plan (inside ``plan_change``); False if disk didn't get it.

    HA's Store logs a write that fails and returns as if it hadn't, so the
    pictures are read back before any file is let go.
    """
    # Asked before saving: a stopping HA holds a save for its last write, and
    # a change refused here mustn't be written then. No await in between.
    if hass.state is CoreState.stopping:
        return False
    store = _floor_plan_store(hass)
    await store.async_save(building)
    return pictures_by_floor(await store.async_load() or {}) == pictures_by_floor(
        building
    )


def picture_floor(
    hass: HomeAssistant, building: dict[str, Any], floor_id: str
) -> dict[str, Any] | None:
    """The floor a picture goes under: one with no room yet is added."""
    return named_floor(building, floor_id, _plan_context(hass))


# Another tool's plan (NeonPlan 3D's #965, NextFloor's #1019), while it is
# set up and has one, is the plan's source: read straight from its Store
# file, never through HA's Store (which would try to migrate it) and never
# written. Cached on the file's modification time, so an edit there shows on
# the page's next fetch.
_EXTERNAL_CACHE: Final = f"{DOMAIN}_external_plan_cache"
_MALFORMED: Final = object()


def _mtime(path: Path) -> float | None:
    """The file's modification time, or None without one (executor)."""
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _read_plan_file(path: Path) -> tuple[float | None, object]:
    """The file's modification time and its parsed JSON (executor).

    No file is ``(None, None)``; a file that isn't JSON, or is JSON ``null``,
    is ``_MALFORMED``.
    """
    try:
        mtime = path.stat().st_mtime
        raw: object = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None, None
    except OSError, ValueError, RecursionError:
        return None, _MALFORMED
    return mtime, _MALFORMED if raw is None else raw


async def _tool_plan(hass: HomeAssistant, tool: Tool) -> PlanRead:
    path = Path(hass.config.path(STORAGE_DIR, tool.store_key))
    cache: dict[str, tuple[float, PlanRead]] = hass.data.setdefault(_EXTERNAL_CACHE, {})
    cached = cache.get(tool.source)
    mtime = await hass.async_add_executor_job(_mtime, path)
    if cached is not None and mtime is not None and cached[0] == mtime:
        return cached[1]
    mtime, raw = await hass.async_add_executor_job(_read_plan_file, path)
    read = (
        PlanRead(None, reason="malformed")
        if raw is _MALFORMED
        else parse_plan(raw, tool)
    )
    if mtime is not None:
        cache[tool.source] = (mtime, read)
    else:
        _ = cache.pop(tool.source, None)
    return read


async def external_plan(hass: HomeAssistant) -> ExternalPlan:
    """The plan of the first set-up tool that has one.

    A removed tool leaves its file behind (#1033), so it only counts with a
    config entry the user hasn't disabled. One failing or retrying counts,
    and entries are known before anything is set up, so a plan doesn't
    vanish over a hiccup or flicker while Home Assistant starts.
    """
    problems: dict[str, PlanReason] = {}
    for tool in TOOLS:
        if not hass.config_entries.async_entries(
            tool.domain, include_ignore=False, include_disabled=False
        ):
            continue
        read = await _tool_plan(hass, tool)
        if read.building is not None:
            return ExternalPlan(tool, read.building, read.revision, problems)
        if read.reason not in (None, "missing"):
            problems[tool.source] = read.reason
    return ExternalPlan(problems=problems)


async def async_load_plans(
    hass: HomeAssistant,
) -> tuple[dict[str, Any], ExternalPlan]:
    """AOD's own plan and another tool's, for the public document (#939)."""
    return await _load_building(hass), await external_plan(hass)


async def external_refusal(hass: HomeAssistant) -> str | None:
    """Why AOD's plan can't be edited, when another tool's is drawn."""
    tool = (await external_plan(hass)).tool
    return None if tool is None else f"The floor plan comes from {tool.name}"


def _saved_rooms(data: Any) -> dict[str, list[int]]:
    """The stored room rectangles, keeping only well-formed ones.

    Each is ``[x, y, width, depth]`` in centimetres, from the plan's top
    left (width and depth at least 1). Anything else, including the tile
    cells an earlier version kept under ``positions``, is dropped, so that
    plan is laid out afresh.
    """
    raw: object = (
        cast("dict[str, object]", data).get("rooms") if isinstance(data, dict) else None
    )
    if not isinstance(raw, dict):
        return {}
    rooms: dict[str, list[int]] = {}
    for area_id, rect in cast("dict[object, object]", raw).items():
        if not isinstance(area_id, str) or not isinstance(rect, list):
            continue
        values = cast("list[object]", rect)
        # bool is an int to Python, never a measurement.
        ints = [
            v
            for v in values
            if isinstance(v, int)
            and not isinstance(v, bool)
            and 0 <= v <= _PLAN_LIMIT_CM
        ]
        if len(values) == len(ints) == 4 and ints[2] >= 1 and ints[3] >= 1:
            rooms[area_id] = ints
    return rooms


def _saved_measured(data: Any, rooms: dict[str, list[int]]) -> list[str]:
    """The rooms whose size was measured (typed in), not estimated.

    Only rooms with a stored rectangle: a measurement is of one.
    """
    raw: object = (
        cast("dict[str, object]", data).get("measured")
        if isinstance(data, dict)
        else None
    )
    if not isinstance(raw, list):
        return []
    return sorted(
        {v for v in cast("list[object]", raw) if isinstance(v, str) and v in rooms}
    )


def floor_plan(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    rooms: dict[str, list[int]],
    measured: list[str] | None = None,
) -> dict[str, Any]:
    """The areas, their floors and neighbours, and where the user put them.

    Neighbours are kept only when both ends are AOD areas, so every edge
    joins two rooms the plan draws. Areas on no floor share one plan.
    """
    area_reg = ar.async_get(hass)
    floor_reg = fr.async_get(hass)
    areas: list[dict[str, Any]] = []
    for name, area in coordinator.areas.items():
        area_id = area.config.area_id
        if not area_id or area_id == ALL_AREAS_IDENTIFIER:
            continue
        entry = area_reg.async_get_area(area_id)
        areas.append(
            {
                "area_id": area_id,
                "area_name": name,
                "floor_id": entry.floor_id if entry else None,
                "icon": entry.icon if entry else None,
                # Garden and driveway are outdoors on the plan.
                "purpose": str(area.config.purpose),
                "neighbours": list(area.config.adjacent_areas),
            }
        )
    known = {a["area_id"] for a in areas}
    for a in areas:
        a["neighbours"] = sorted({n for n in a["neighbours"] if n in known})
    floor_ids = {a["floor_id"] for a in areas if a["floor_id"]}
    # Highest level first, as a building reads top-down.
    listed = sorted(
        (f for f in floor_reg.async_list_floors() if f.floor_id in floor_ids),
        key=lambda f: (-(f.level or 0), f.name),
    )
    floors = [
        {
            "floor_id": floor.floor_id,
            "name": floor.name,
            "level": floor.level,
            "icon": floor.icon,
        }
        for floor in listed
    ]
    return {
        "floors": floors,
        "areas": areas,
        "rooms": {k: v for k, v in rooms.items() if k in known},
        "measured": [k for k in measured or [] if k in known],
    }


def _carried(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> list[dict[str, Any]]:
    """The ticked carried devices, for the page to follow by their states (#1076).

    Only what any user of the page can read already: each device's name, its
    "Area" sensor and whose tracker it uses. Where it is now stays in that
    sensor's state. Empty without a tick or without Bermuda.
    """
    ticked: list[str] = coordinator.config_entry.options.get(CONF_CARRIED_DEVICES, [])
    if not ticked or not (candidates := carried_device_candidates(hass)):
        return []
    found = {device.device_id: device for device in candidates}
    registry = dr.async_get(hass)
    rows: list[dict[str, Any]] = []
    for device_id in ticked:
        if device := found.get(device_id):
            name, sensor, people = device.name, device.area_sensor, list(device.people)
        else:
            # Bermuda no longer has it: listed as not found.
            entry = registry.async_get(device_id)
            name = (entry and (entry.name_by_user or entry.name)) or ""
            sensor, people = None, []
        rows.append(
            {
                "device_id": device_id,
                "name": name,
                "area_sensor": sensor,
                "people": people,
            }
        )
    return sorted(rows, key=lambda row: (row["name"].casefold(), row["device_id"]))


def receiver_problem(
    areas: ar.AreaRegistry, drawn_id: str | None, given_id: str | None
) -> str | None:
    """What is wrong with where a placed receiver is, for people.

    ``drawn_id`` is the area of the room it is in, ``given_id`` its own.
    """
    drawn = areas.async_get_area(drawn_id or "")
    given = areas.async_get_area(given_id or "")
    if given is None:
        return "It has no area, so Bermuda can't use it to tell the room."
    if drawn is not None and drawn.id != given.id:
        return (
            f"Drawn in the {drawn.name}, but its area is {given.name}. "
            "Bermuda goes by the area."
        )
    return None


def _add_receivers(hass: HomeAssistant, result: dict[str, Any]) -> None:
    """Add Bermuda's receivers, and what's wrong with a placed one (#1076).

    Without any, the reply is left as it is.
    """
    registry = Registry(hass)
    receivers = {
        r.device_id: r
        for r in bermuda_receivers(hass, registry.proxies, registry.shadows)
    }
    if not receivers:
        return
    rows: list[dict[str, Any]] = []
    for device_id, receiver in receivers.items():
        device = registry.devices.async_get(device_id)
        name = registry.describe(device)[2] if device else None
        rows.append(
            {
                "device_id": device_id,
                "name": name or "Bluetooth proxy",
                "area_id": receiver.area_id,
            }
        )
    result["receivers"] = sorted(
        rows, key=lambda row: (row["name"].casefold(), row["device_id"])
    )
    areas = ar.async_get(hass)
    for placement, receiver_id in placed_receivers(
        result["placements"], receivers, registry.shadows, result["source"]
    ):
        receiver = receivers[receiver_id]
        placement["receiver"] = receiver_id
        if problem := receiver_problem(areas, placement["area_id"], receiver.area_id):
            placement["bermuda_problem"] = problem


def _add_positions(hass: HomeAssistant, result: dict[str, Any], admin: bool) -> None:
    """Say that rough positions can be drawn, and what an admin must turn on (#1077).

    Only with a carried device and enough receivers placed on one floor;
    otherwise the reply is left as it is. Turning a sensor on is the user's to
    do: nothing here changes an entity.
    """
    if not (carried := result.get("carried")):
        return
    registry = Registry(hass)
    receivers = {
        r.device_id for r in bermuda_receivers(hass, registry.proxies, registry.shadows)
    }
    wanted = wanted_receivers(
        result["placements"], receivers, registry.shadows, result["source"]
    )
    if not wanted:
        return
    result["positions"] = True
    if not admin:
        return
    rows: list[dict[str, Any]] = []
    for device in carried:
        sensors = distance_sensors(
            hass, device["device_id"], registry.proxies, registry.shadows
        )
        # Named as its device page names it.
        off = sorted(
            entry.name or entry.original_name or entry.entity_id
            for receiver, entry in sensors.items()
            if receiver in wanted and entry.disabled
        )
        if off:
            row = {key: device[key] for key in ("device_id", "name")}
            rows.append(row | {"sensors": off})
    if rows:
        result["distance_sensors"] = rows


def _other_areas(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    building: dict[str, Any],
) -> list[dict[str, Any]]:
    """HA's areas that are neither AOD's nor on the plan, to offer (#932)."""
    taken: set[str | None] = {
        room["area_id"] for floor in building["floors"] for room in floor["rooms"]
    }
    taken.update(a.config.area_id for a in coordinator.areas.values())
    floor_reg = fr.async_get(hass)
    found: list[dict[str, Any]] = []
    for area in ar.async_get(hass).areas.values():
        if area.id in taken:
            continue
        floor = floor_reg.async_get_floor(area.floor_id) if area.floor_id else None
        found.append(
            {
                "area_id": area.id,
                "area_name": area.name,
                "floor_id": area.floor_id,
                "floor_name": floor.name if floor else None,
                "icon": area.icon,
            }
        )
    return sorted(found, key=lambda a: a["area_name"].casefold())


_FLOOR_PLAN_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/floor_plan"}


def _named_by_ha(hass: HomeAssistant, plan: dict[str, Any]) -> dict[str, Any]:
    """The page's copy of a plan, its areas' rooms under HA's current names.

    Open ground keeps the name another tool's plan gives it (#1068).
    """
    area_reg = ar.async_get(hass)
    for floor in plan["floors"]:
        for room in floor["rooms"]:
            if has_own_name(room):
                continue
            if room["area_id"] and (area := area_reg.async_get_area(room["area_id"])):
                room["name"] = area.name
    return plan


@websocket_command(_FLOOR_PLAN_SCHEMA)
@websocket_api.async_response
async def ws_floor_plan(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """The floor plan's rooms, floors, neighbours and saved rectangles.

    ``building`` is the plan itself, without the home's location: another
    tool's while it is the source (``source`` "neonplan" or "nextfloor",
    read-only, with its ``revision``), else AOD's own (``source`` "aod").
    ``rooms`` and ``measured`` are AOD's plan as rectangles for the page's
    editor, empty while another tool's is drawn. ``neonplan_reason`` and
    ``nextfloor_reason`` say why a set-up tool's file couldn't be used.
    ``neighbour_suggestions`` are where the plan's doors and the areas'
    configured neighbours disagree (#934), less those dismissed. For admins,
    AOD's own plan adds the areas drawn on another floor than their own
    (``kind`` "floor", #1194).
    ``placements`` are the plan's devices with what the registries say of
    them (#935).
    Rooms of an area HA still has carry its current name. ``areas_removed``
    is true while an AOD area taken off the plan has no room on it.
    ``other_areas``, for admins while AOD's plan is the source, are the HA
    areas that could be added to it (#932).
    """
    coordinator = loaded_coordinator(hass)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    external = await external_plan(hass)
    building = await _load_building(hass)
    # Dismissed suggestions are AOD's, kept in its own plan Store even
    # while another tool's plan is the one drawn.
    skip = dismissed(building)
    neighbours = {
        area.config.area_id: area.config.adjacent_areas
        for area in coordinator.areas.values()
        if area.config.area_id and area.config.area_id != ALL_AREAS_IDENTIFIER
    }
    reasons = {f"{source}_reason": why for source, why in external.problems.items()}
    if external.tool is not None and external.building is not None:
        source = external.tool.source
        result = floor_plan(hass, coordinator, {}, []) | reasons
        if carried := _carried(hass, coordinator):
            result["carried"] = carried
        result["building"] = _named_by_ha(hass, for_page(external.building))
        result["placements"] = placements_view(hass, external.building, source=source)
        result["source"] = source
        # AOD's own plan may still hold the home's position, from an outline:
        # an admin is told so, never where, to be able to remove it.
        if connection.user.is_admin and OSM_OUTLINE_KEY in building:
            result["location_held"] = True
        result["revision"] = external.revision
        if connection.user.is_admin:
            _add_receivers(hass, result)
        _add_positions(hass, result, connection.user.is_admin)
        result["neighbour_suggestions"] = neighbour_suggestions(
            external.building, neighbours, skip
        )
        connection.send_result(msg["id"], result)
        return
    rects, marked = rects_of(building)
    # Only rectangles the editor can hold: an imported room far from the
    # origin waits for the polygon editor (#931).
    rooms = _saved_rooms({"rooms": rects})
    measured = _saved_measured({"measured": marked}, rooms)
    result = floor_plan(hass, coordinator, rooms, measured)
    result["building"] = _named_by_ha(hass, for_page(building))
    if areas_taken_off(building, {a["area_id"] for a in result["areas"]}):
        # The page draws the plan: its sketch would show those areas again.
        result["areas_removed"] = True
    result["placements"] = placements_view(hass, building)
    result["source"] = "aod"
    if carried := _carried(hass, coordinator):
        result["carried"] = carried
    # Where the sketch must draw no door: a person has settled it (#1013).
    if decided := decided_doors(building):
        result["decided_doors"] = decided
    result["neighbour_suggestions"] = neighbour_suggestions(building, neighbours, skip)
    if connection.user.is_admin:
        result["other_areas"] = _other_areas(hass, coordinator, building)
        result["neighbour_suggestions"] += floor_suggestions(
            building, _plan_context(hass), skip
        )
        with_pictures(result["building"], building)
        # With no room there's only the sketch, which holds no devices.
        if any(floor["rooms"] for floor in building["floors"]):
            _add_receivers(hass, result)
    _add_positions(hass, result, connection.user.is_admin)
    result |= reasons
    connection.send_result(msg["id"], result)


def finite(value: float) -> float:
    """Refuse NaN and infinity, which pass a range check."""
    if not math.isfinite(value):
        raise vol.Invalid("must be a finite number")
    return value


def _not_bool(value: object) -> object:
    # float(True) is 1.0: a length is never a yes or no.
    if isinstance(value, bool):
        raise vol.Invalid("must be a number")
    return value


NUMBER = vol.All(_not_bool, vol.Coerce(float), finite)

# A door the sketch shows: whose wall it's in and where it leads, its middle
# and width in metres.
_SKETCH_DOOR: Final = vol.Schema(
    {
        vol.Required("areas"): vol.All([str], vol.Length(min=2, max=2)),
        vol.Required("x"): NUMBER,
        vol.Required("z"): NUMBER,
        vol.Required("width"): vol.All(NUMBER, vol.Range(min=0, max=MAX_OPENING)),
    }
)
_SKETCH_DOORS: Final = vol.All([_SKETCH_DOOR], vol.Length(max=1000))

_RECT_CM = vol.All(
    [vol.All(int, vol.Range(min=0, max=_PLAN_LIMIT_CM))], vol.Length(min=4, max=4)
)
_FLOOR_PLAN_SAVE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save",
    # Every room's rectangle, replacing the stored ones; {} resets to the
    # automatic layout.
    vol.Required("rooms"): vol.All({str: _RECT_CM}, vol.Length(max=500)),
    # The rooms among them whose size was measured, not estimated.
    vol.Optional("measured", default=list): vol.All([str], vol.Length(max=500)),
    # Let the sketch show areas taken off the plan again (#932).
    vol.Optional("forget_removed", default=False): bool,
    # The doors the sketch shows, sent as the page leaves it for the drawn
    # plan: they become openings marked assumed (#1013).
    # Not sent is not the same as none: a save from the sketch leaves guesses
    # that still fit.
    vol.Optional("doors"): _SKETCH_DOORS,
}


@websocket_command(_FLOOR_PLAN_SAVE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Keep where the user put the rooms (admins: it is everyone's plan)."""
    coordinator = loaded_coordinator(hass)
    if coordinator is None:
        # Mid-reload: without the areas, a save can't tell its rooms from
        # an import's, so it fails rather than reporting a save it skipped.
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    if refusal := await external_refusal(hass):
        # Another tool's plan is the source: it is edited there, never here.
        connection.send_error(msg["id"], "read_only", refusal)
        return
    rooms = _saved_rooms({"rooms": msg["rooms"]})
    if len(rooms) != len(msg["rooms"]):
        # A rectangle the plan can't keep (zero size, say) fails the whole
        # save rather than quietly dropping that room's place.
        bad = sorted(set(msg["rooms"]) - set(rooms))
        connection.send_error(
            msg["id"], "invalid_format", f"Not a room rectangle: {', '.join(bad)}"
        )
        return
    measured = _saved_measured({"measured": msg["measured"]}, rooms)
    # The editor shows AOD's areas only: rooms of other areas (from an
    # import) are not its to remove.
    shown = {a.config.area_id for a in coordinator.areas.values() if a.config.area_id}
    async with _floor_plan_lock(hass):
        building = await _load_building(hass)
        context = _plan_context(hass)
        # The sketch goes by Home Assistant's floors, so the plan does too,
        # except for a room someone chose to leave where it is.
        for offer in floor_suggestions(building, context, dismissed(building)):
            [area_id] = offer["areas"]
            if area_id in rooms and (
                moved := move_to_own_floor(building, area_id, context)
            ):
                building = moved[0]
        building = apply_rects(
            building,
            rooms,
            measured,
            context,
            shown,
            new_guesses="doors" in msg,
        )
        if msg["forget_removed"]:
            _ = building.pop("removed_areas", None)
        building = assume_doors(building, msg.get("doors", []))
        await _floor_plan_store(hass).async_save(building)
    connection.send_result(msg["id"], {"rooms": rooms, "measured": measured})


async def _own_plan(
    hass: HomeAssistant, connection: websocket_api.ActiveConnection, msg: dict[str, Any]
) -> AreaOccupancyCoordinator | None:
    """The coordinator when AOD's own plan is the one drawn, so can be edited.

    None after sending the error: AOD isn't loaded, or another tool draws the plan.
    """
    coordinator = loaded_coordinator(hass)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return None
    if refusal := await external_refusal(hass):
        connection.send_error(msg["id"], "read_only", refusal)
        return None
    return coordinator


# Corners in metres (x right, z down), in order round the room.
_OUTLINE: Final = vol.All(
    [vol.All([vol.Coerce(float)], vol.Length(min=2, max=2))],
    vol.Length(min=3, max=MAX_ROOM_POINTS),
)

_FLOOR_PLAN_OUTLINE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save_outline",
    # Which room: ``room_id``, else ``area_id``'s. Neither makes a new room
    # of no area, which needs ``name`` and ``floor_id`` (#932).
    vol.Optional("area_id"): vol.Any(None, str),
    vol.Optional("room_id"): str,
    vol.Optional("name"): vol.All(str, str.strip, vol.Length(min=1, max=100)),
    # A floor of the plan or of HA, for a new room.
    vol.Optional("floor_id"): str,
    # A new room is meant: refused if the area already has one.
    vol.Optional("add", default=False): bool,
    # Left as it was when not given.
    vol.Optional("outdoor"): bool,
    vol.Required("points"): _OUTLINE,
    # Whether its walls' lengths were measured, not estimated.
    vol.Optional("measured", default=False): bool,
}


@websocket_command(_FLOOR_PLAN_OUTLINE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save_outline(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Give one room any outline (#931, #932), checked first.

    Any HA area can have a room, AOD's or not; adding one to the plan never
    adds it to AOD's config. The outline must be a simple polygon,
    overlapping no other room on its floor; otherwise nothing is saved and
    the reply says what's wrong.
    """
    coordinator = await _own_plan(hass, connection, msg)
    if coordinator is None:
        return
    area_id: str | None = msg.get("area_id")
    room_id: str | None = msg.get("room_id")
    # A room already on the plan can be changed after its HA area is gone.
    if (
        room_id is None
        and area_id is not None
        and ar.async_get(hass).async_get_area(area_id) is None
        and area_id not in {a.config.area_id for a in coordinator.areas.values()}
    ):
        connection.send_error(msg["id"], "not_found", "No such area")
        return
    points = clean_outline(msg["points"])
    if points is None:
        connection.send_error(
            msg["id"], "invalid_format", "The corners must lie within 1 km"
        )
        return
    async with _floor_plan_lock(hass):
        before = await _load_building(hass)
        building, problem = set_outline(
            before,
            area_id,
            points,
            msg["measured"],
            _plan_context(hass),
            room_id=room_id,
            name=msg.get("name"),
            floor_id=msg.get("floor_id"),
            outdoor=msg.get("outdoor"),
            add=msg["add"],
        )
        if problem is None:
            await _floor_plan_store(hass).async_save(building)
    if problem is not None:
        connection.send_error(msg["id"], "invalid_format", problem)
        return
    # The room asked for, else the one just added, else the area's first.
    rooms = [r for f in building["floors"] for r in f["rooms"]]
    room = next(
        (r for r in rooms if r["id"] == room_id),
        None,
    ) or next(
        (r for r in rooms if find_room(before, r["id"]) is None),
        None,
    )
    room = room or next(r for r in rooms if r["area_id"] == area_id)
    connection.send_result(
        msg["id"],
        {"room_id": room["id"], "area_id": room["area_id"], "points": points},
    )


_FLOOR_PLAN_DELETE_ROOM_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/delete_room",
    vol.Required("room_id"): str,
}


@websocket_command(_FLOOR_PLAN_DELETE_ROOM_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_delete_room(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Take a room off AOD's own plan (#932), with its doors and windows.

    The area itself, and AOD's config for it, are untouched. The reply holds
    what went with the room, so no door is lost unsaid.
    """
    coordinator = await _own_plan(hass, connection, msg)
    if coordinator is None:
        return
    tracked = {a.config.area_id for a in coordinator.areas.values() if a.config.area_id}
    async with _floor_plan_lock(hass):
        removed = remove_room(await _load_building(hass), msg["room_id"], tracked)
        if removed is not None:
            await _floor_plan_store(hass).async_save(removed[0])
    if removed is None:
        connection.send_error(msg["id"], "not_found", "No such room")
        return
    _, room, openings = removed
    connection.send_result(
        msg["id"],
        {
            "room_id": room["id"],
            "area_id": room["area_id"],
            "name": room["name"],
            "openings": openings,
        },
    )


_FLOOR_PLAN_MOVE_AREA_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/move_area",
    vol.Required("area_id"): str,
}


@websocket_command(_FLOOR_PLAN_MOVE_AREA_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_move_area(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Move an area's room to the floor its area is on now (#1194).

    ``aside`` in the reply says its place was taken there, so it was put
    beside the other rooms.
    """
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        moved = move_to_own_floor(
            await _load_building(hass), msg["area_id"], _plan_context(hass)
        )
        if moved is not None:
            await _floor_plan_store(hass).async_save(moved[0])
    if moved is None:
        connection.send_error(
            msg["id"], "not_found", "That area has no room to move to another floor"
        )
        return
    connection.send_result(msg["id"], {"area_id": msg["area_id"], "aside": moved[1]})


_FLOOR_PLAN_RESKETCH_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/resketch_floor",
    vol.Required("floor_id"): str,
    # Each room to reset, by id, with its new corners in metres.
    vol.Required("rooms"): vol.All({str: _OUTLINE}, vol.Length(min=1, max=500)),
    # What the user was told would go: openings, and measured rooms, by id.
    vol.Required("openings"): [str],
    vol.Required("measured"): [str],
    # The sketch's doors between those rooms, added as assumed ones (#1013).
    vol.Optional("doors", default=list): _SKETCH_DOORS,
}


@websocket_command(_FLOOR_PLAN_RESKETCH_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_resketch_floor(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Put a floor's rooms back to the page's sketch (#930), in one save.

    Their doors, windows and measurements go, and the sketch's doors come as
    assumed ones; everything else stays. Refused
    if more would go than the page asked about.
    """
    if (coordinator := await _own_plan(hass, connection, msg)) is None:
        return
    outlines: dict[str, list[list[float]]] = {}
    for room_id, corners in msg["rooms"].items():
        points = clean_outline(corners)
        if points is None:
            connection.send_error(
                msg["id"], "invalid_format", "The corners must lie within 1 km"
            )
            return
        outlines[room_id] = points
    tracked = {a.config.area_id for a in coordinator.areas.values() if a.config.area_id}
    code = "invalid_format"
    async with _floor_plan_lock(hass):
        before = await _load_building(hass)
        building, problem = resketch_floor(before, msg["floor_id"], outlines, tracked)
        if problem is None and more_to_lose(
            before,
            msg["floor_id"],
            set(outlines),
            set(msg["openings"]),
            set(msg["measured"]),
        ):
            code = "more_to_lose"
            problem = "More would be lost by now: check the list again."
        if problem is None:
            building = assume_doors(building, msg["doors"])
            await _floor_plan_store(hass).async_save(building)
    if problem is not None:
        connection.send_error(msg["id"], code, problem)
        return
    connection.send_result(msg["id"], {"floor_id": msg["floor_id"]})


_FLOOR_PLAN_OPENING_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save_opening",
    # NeonPlan's fields. Without an id it is a new one, and needs its room,
    # edge, offset, width and type (set_opening checks); with one, fields
    # left out stay as they were.
    vol.Required("opening"): {
        vol.Optional("id"): vol.All(str, vol.Length(min=1, max=255)),
        vol.Optional("room_id"): str,
        # The wall, from the outline's corner of this number to the next.
        vol.Optional("edge"): vol.All(int, vol.Range(min=0, max=MAX_ROOM_POINTS)),
        # Its middle, in metres along the wall.
        vol.Optional("offset"): vol.All(vol.Coerce(float), finite),
        vol.Optional("width"): vol.All(
            vol.Coerce(float), finite, vol.Range(max=MAX_OPENING)
        ),
        vol.Optional("type"): vol.In(OPENING_TYPES),
        vol.Optional("hinge"): vol.In(("left", "right")),
        vol.Optional("swing"): vol.In(("in", "out")),
        vol.Optional("leaves"): vol.In((1, 2)),
        vol.Optional("style"): vol.Any(None, vol.In(OPENING_STYLES)),
        # The sensor that says whether it's open; null for none.
        vol.Optional("contact"): vol.Any(
            None, cv.entity_domain(["binary_sensor", "cover"])
        ),
    },
}


@websocket_command(_FLOOR_PLAN_OPENING_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save_opening(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Place a door or window on a room's wall, or change one (#933).

    It must fit its wall and overlap no other there; otherwise nothing is
    saved and the reply says what's wrong.
    """
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        building, opening, problem = set_opening(
            await _load_building(hass), msg["opening"]
        )
        if problem is None:
            await _floor_plan_store(hass).async_save(building)
    if problem is not None:
        connection.send_error(msg["id"], "invalid_format", problem)
        return
    connection.send_result(msg["id"], {"opening": opening})


_FLOOR_PLAN_DELETE_OPENING_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/delete_opening",
    vol.Required("opening_id"): str,
}


@websocket_command(_FLOOR_PLAN_DELETE_OPENING_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_delete_opening(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Take a door or window off AOD's own plan (#933)."""
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        building = remove_opening(await _load_building(hass), msg["opening_id"])
        if building is not None:
            await _floor_plan_store(hass).async_save(building)
    if building is None:
        connection.send_error(msg["id"], "not_found", "No such door or window")
        return
    connection.send_result(msg["id"], {"opening_id": msg["opening_id"]})


_ID = vol.All(str, vol.Length(min=1, max=255))


# Set, or forgotten with null.
_OPTIONAL_NUMBER = vol.Any(None, NUMBER)

_FLOOR_PLAN_PLACEMENT_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save_placement",
    # Without an id it is a new one, and needs a device or entity, floor_id,
    # x and z; with one, fields left out stay as they were.
    vol.Required("placement"): {
        vol.Optional("id"): _ID,
        vol.Optional("device_id"): vol.Any(None, _ID),
        # Places this one entity instead of its whole device.
        vol.Optional("entity_id"): vol.Any(None, cv.entity_id),
        vol.Optional("floor_id"): _ID,
        # Metres: x right, z down the plan, y above the floor.
        vol.Optional("x"): NUMBER,
        vol.Optional("z"): NUMBER,
        vol.Optional("y"): _OPTIONAL_NUMBER,
        # Heading (degrees clockwise, 0 down the plan), field of view, range.
        vol.Optional("rotation"): _OPTIONAL_NUMBER,
        vol.Optional("fov"): _OPTIONAL_NUMBER,
        vol.Optional("reach"): _OPTIONAL_NUMBER,
        vol.Optional("kind"): vol.Any(None, vol.All(str, vol.Length(max=64))),
        # The position is a guess; false says it's right.
        vol.Optional("estimated"): bool,
        # What a tap does: null automatic, "info", or one entity of the device.
        vol.Optional("tap"): vol.Any(None, "info", cv.entity_id),
    },
}


@websocket_command(_FLOOR_PLAN_PLACEMENT_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save_placement(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Put a device or entity on the plan, or move or change one (#935)."""
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        building = refreshed(hass, await _load_building(hass))
        given: dict[str, Any] = msg["placement"]
        found = find_placement(building, given.get("id", ""))
        before = found[1] if found else {}
        fields, problem = resolve_target(hass, given, before)
        if problem is None:
            fields, problem = resolve_tap(hass, fields, before)
        placement = None
        if problem is None:
            building, placement, problem = set_placement(building, fields)
        if problem is None:
            await _floor_plan_store(hass).async_save(building)
    if placement is None:
        connection.send_error(msg["id"], "invalid_format", problem or "Not saved")
        return
    view = placements_view(hass, building)
    saved = next(p for p in view if p["id"] == placement["id"])
    connection.send_result(msg["id"], {"placement": saved})


_FLOOR_PLAN_DELETE_PLACEMENT_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/delete_placement",
    vol.Required("placement_id"): str,
}


@websocket_command(_FLOOR_PLAN_DELETE_PLACEMENT_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_delete_placement(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Take a device off AOD's own plan (#935)."""
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        building = remove_placement(await _load_building(hass), msg["placement_id"])
        if building is not None:
            await _floor_plan_store(hass).async_save(building)
    if building is None:
        connection.send_error(msg["id"], "not_found", "No such device on the plan")
        return
    connection.send_result(msg["id"], {"placement_id": msg["placement_id"]})


# The most devices one auto-place may name.
_MAX_BATCH: Final = 1000

_FLOOR_PLAN_PLACEMENTS_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save_placements",
    # New placements only, each as save_placement takes one.
    vol.Required("placements"): vol.All(
        [
            vol.Schema(
                {
                    vol.Required("device_id"): _ID,
                    vol.Required("floor_id"): _ID,
                    vol.Required("x"): NUMBER,
                    vol.Required("z"): NUMBER,
                    vol.Optional("estimated"): bool,
                }
            )
        ],
        vol.Length(min=1, max=_MAX_BATCH),
    ),
}


@websocket_command(_FLOOR_PLAN_PLACEMENTS_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save_placements(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Put many devices on the plan in one save, for auto-place (#936).

    One that can't go is left out and listed in ``refused``; the rest are
    kept. ``ids`` are the new placements'.
    """
    if await _own_plan(hass, connection, msg) is None:
        return
    ids: list[str] = []
    refused: list[dict[str, str]] = []
    async with _floor_plan_lock(hass):
        building = refreshed(hass, await _load_building(hass))
        for given in cast("list[dict[str, Any]]", msg["placements"]):
            fields, problem = resolve_target(hass, given, {})
            placement = None
            if problem is None:
                building, placement, problem = set_placement(building, fields)
            if placement is None:
                refused.append(
                    {"device_id": given["device_id"], "reason": problem or "Not saved"}
                )
            else:
                ids.append(placement["id"])
        if ids:
            await _floor_plan_store(hass).async_save(building)
    connection.send_result(msg["id"], {"ids": ids, "refused": refused})


_FLOOR_PLAN_REMOVE_GUESSES_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/remove_guesses",
}


@websocket_command(_FLOOR_PLAN_REMOVE_GUESSES_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_remove_guesses(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Take auto-place's untouched guesses off the plan, in one save (#936).

    It names none, so it removes only what is still a guess when it runs,
    whatever the page that asked last saw.
    """
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        building, removed = remove_guesses(await _load_building(hass))
        if removed:
            await _floor_plan_store(hass).async_save(building)
    connection.send_result(msg["id"], {"placement_ids": removed})


_FLOOR_PLAN_UNPLACED_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/list_unplaced",
}


@websocket_command(_FLOOR_PLAN_UNPLACED_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_list_unplaced(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """The devices that could go on AOD's own plan and aren't on it (#935)."""
    if await _own_plan(hass, connection, msg) is None:
        return
    building = await _load_building(hass)
    connection.send_result(msg["id"], {"devices": unplaced_devices(hass, building)})


_FLOOR_PLAN_DISMISS_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/dismiss_suggestion",
    # A suggestion's ``key``, as the floor_plan reply gives it.
    vol.Required("key"): vol.All(str, vol.Match(SUGGESTION_KEY)),
}


@websocket_command(_FLOOR_PLAN_DISMISS_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_dismiss(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Stop offering one neighbour suggestion (admins: it is about config).

    Kept in AOD's own plan Store, so it holds while another tool's plan is the
    one drawn; that tool's file is never written.
    """
    coordinator = loaded_coordinator(hass)
    # Dismissals of areas AOD no longer has are let go; mid-reload, with no
    # areas to tell, none is.
    known = (
        {a.config.area_id for a in coordinator.areas.values() if a.config.area_id}
        if coordinator is not None
        else None
    )
    async with _floor_plan_lock(hass):
        try:
            building = with_dismissed(await _load_building(hass), msg["key"], known)
        except DismissedFull:
            connection.send_error(
                msg["id"], "full", "Too many dismissed suggestions to keep another"
            )
            return
        await _floor_plan_store(hass).async_save(building)
    connection.send_result(msg["id"], {"dismissed": building[DISMISSED_KEY]})


# Registered by panel/page.py with the rest of the page's commands.
FLOOR_PLAN_COMMANDS: Final = (
    ws_floor_plan,
    ws_floor_plan_save,
    ws_floor_plan_save_outline,
    ws_floor_plan_delete_room,
    ws_floor_plan_move_area,
    ws_floor_plan_resketch_floor,
    ws_floor_plan_save_opening,
    ws_floor_plan_delete_opening,
    ws_floor_plan_save_placement,
    ws_floor_plan_delete_placement,
    ws_floor_plan_save_placements,
    ws_floor_plan_remove_guesses,
    ws_floor_plan_list_unplaced,
    ws_floor_plan_dismiss,
)
