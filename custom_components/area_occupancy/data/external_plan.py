"""Another tool's stored plan, used as the floor plan's source (#965, #1019).

When NeonPlan 3D, or its fork NextFloor, is set up on the same Home
Assistant and holds a plan, AOD draws that plan, live and read-only, rather
than keeping a copy that would drift from the user's edits. Since #929, AOD
keeps its own plan in the same building format, so the plan read here goes
through the same ``clean_building`` as AOD's own and one drawing path serves
them all.

This reads the tool's stored JSON as data; none of its code is used, and
AOD never writes to the file. The layout read is the tool's Store
(``.storage/neonplan3d.building``, ``.storage/nextfloor.building``)::

    {"version": 1, "minor_version": 2, "key": "neonplan3d.building",
     "data": {"revision": 529, "building": {"version": 1, "floors": [...], ...}}}

A newer minor version only adds fields, so it is read; a major version,
or a building version, AOD doesn't know is not, so AOD never draws half a
plan it misunderstood.

Both tools keep outdoor surfaces (lawns, terraces, drives) apart from
rooms, in a floor's ``outdoor``. As they do themselves, those with a Home
Assistant area are read as that area's room, here flagged ``outdoor``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

from .floor_plan import clean_building
from .plan_links import dicts, finite

# The versions this reader knows: the Store's major version and the
# building's own.
STORE_VERSION: Final = 1
BUILDING_VERSION: Final = 1
# Outdoor kinds that stand on the ground, with no surface to be a room.
_STANDING: Final = frozenset({"hedge", "fence", "pergola"})
# What the ground is, for its colour on the page (#1068).
_GROUNDS: Final = frozenset(
    {"lawn", "wild", "terrace", "path", "driveway", "pool", "bed", "balcony"}
)


@dataclass(frozen=True)
class Tool:
    """Another integration whose plan AOD can draw."""

    source: str  # what the page and the document call it
    domain: str
    name: str
    # Whether an opening can say its contact reports the other way round.
    inverts_contacts: bool

    @property
    def store_key(self) -> str:
        """Its plan's file in ``.storage``."""
        return f"{self.domain}.building"


NEONPLAN: Final = Tool("neonplan", "neonplan3d", "NeonPlan 3D", True)
NEXTFLOOR: Final = Tool("nextfloor", "nextfloor", "NextFloor", False)
# Best first: with a plan in each, the first one's is drawn.
TOOLS: Final = (NEONPLAN, NEXTFLOOR)

# Why a tool's file isn't the source, when it isn't.
type PlanReason = Literal["missing", "malformed", "unknown_version", "empty"]


@dataclass(frozen=True)
class PlanRead:
    """One tool's plan, cleaned, or why it can't be used."""

    building: dict[str, Any] | None
    revision: int | None = None
    reason: PlanReason | None = None


@dataclass(frozen=True)
class ExternalPlan:
    """The plan drawn by another tool, if one is the source."""

    tool: Tool | None = None
    building: dict[str, Any] | None = None
    revision: int | None = None
    # By ``Tool.source``: why a set-up tool's file couldn't be used.
    problems: dict[str, PlanReason] = field(default_factory=dict)


def _is_version(value: object, known: int) -> bool:
    # true == 1 to Python; a version is an int, never a bool.
    return isinstance(value, int) and not isinstance(value, bool) and value == known


def has_own_name(room: dict[str, Any]) -> bool:
    """Whether open ground goes by its name in the plan, not its area's.

    A patio and a flowerbed often share one area, the garden. A name that's
    only its kind was given for want of one, so the area's says more.
    """
    ground = room.get("ground")
    return bool(
        room.get("outdoor") is True
        and isinstance(ground, str)
        and ground in _GROUNDS
        and room["name"].casefold() != ground
    )


def _with_outdoor_rooms(floor: dict[str, Any]) -> dict[str, Any]:
    """The floor with its outdoor areas among its rooms.

    First, so the house is drawn over a garden that surrounds it.
    """
    taken = {room["id"] for room in floor["rooms"]}
    outdoor = [
        {
            "id": item.get("id"),
            "name": item.get("name") or str(item.get("type", "")).capitalize(),
            "area_id": item["area_id"],
            "points": item.get("points"),
            "outdoor": True,
            **({"ground": item["type"]} if item.get("type") in _GROUNDS else {}),
        }
        for item in dicts(floor.get("outdoor"))
        if isinstance(item.get("area_id"), str)
        and item["area_id"]
        # Text or nothing: another tool's odd value is no reason to fail.
        and isinstance(item.get("id"), str)
        and isinstance(item.get("type"), str | None)
        and item.get("type") not in _STANDING
        and item["id"] not in taken
    ]
    return {**floor, "rooms": [*outdoor, *floor["rooms"]]}


def _without_inverts(floor: dict[str, Any]) -> dict[str, Any]:
    """The floor without ``contact_invert``, which its tool doesn't have.

    One left in a plan brought over from NeonPlan changes nothing there.
    """
    openings = [
        {k: v for k, v in cast("dict[str, Any]", item).items() if k != "contact_invert"}
        if isinstance(item, dict)
        else item
        for item in cast("list[object]", floor["openings"])
    ]
    return {**floor, "openings": openings}


def _floor_under(
    layer: dict[str, Any], floors: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The one floor a layer sits on, or None where that isn't clear.

    The one of the same Home Assistant floor; for a layer that names none,
    the one at the same elevation.
    """
    if layer["ha_floor"]:
        same = [f for f in floors if f["ha_floor"] == layer["ha_floor"]]
    elif layer.get("elevation_assumed"):
        same = []
    else:
        same = [
            f
            for f in floors
            if f["elevation"] == layer["elevation"] and not f.get("elevation_assumed")
        ]
    return same[0] if len(same) == 1 else None


def _raised(item: object, rise: float | None) -> object:
    """A placement moved to a floor ``rise`` metres below the one it was on.

    Its height is unknown there when it was before, or when ``rise`` is.
    """
    if not isinstance(item, dict):
        return item
    placed = cast("dict[str, object]", item)
    y = finite(placed.get("y"))
    moved = None if y is None or rise is None else round(y + rise, 3)
    return {**placed, "y": moved}


def _without_layers(floors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The floors, less NextFloor's layers that have no room.

    A layer (the trees, the decoration) isn't a storey, so it would be an
    empty floor on the page. Its devices go to the floor it sits on; where
    that isn't clear they are left out rather than guessed.
    """
    kept = [f for f in floors if f["rooms"] or f.get("layer") is not True]
    storeys = [f for f in floors if f.get("layer") is not True]
    for layer in floors:
        if layer["rooms"] or layer.get("layer") is not True:
            continue
        if (under := _floor_under(layer, storeys)) is not None:
            known = not (
                layer.get("elevation_assumed") or under.get("elevation_assumed")
            )
            rise = layer["elevation"] - under["elevation"] if known else None
            under["placements"] = [
                *under["placements"],
                *(_raised(item, rise) for item in layer["placements"]),
            ]
    return kept


def parse_plan(raw: object, tool: Tool) -> PlanRead:
    """A tool's Store file, already parsed from JSON, as a plan.

    ``raw`` is None when there is no file. The plan is only used when it
    holds at least one room: an empty tool doesn't hide AOD's own plan.
    """
    if raw is None:
        return PlanRead(None, reason="missing")
    if not isinstance(raw, dict):
        return PlanRead(None, reason="malformed")
    store = cast("dict[str, object]", raw)
    data = store.get("data")
    building = (
        cast("dict[str, object]", data).get("building")
        if isinstance(data, dict)
        else None
    )
    if not isinstance(building, dict):
        return PlanRead(None, reason="malformed")
    plan = cast("dict[str, object]", building)
    if not (
        _is_version(store.get("version"), STORE_VERSION)
        and _is_version(plan.get("version"), BUILDING_VERSION)
    ):
        return PlanRead(None, reason="unknown_version")
    revision = cast("dict[str, object]", data).get("revision")
    cleaned = clean_building(plan)
    if not any(floor["rooms"] for floor in cleaned["floors"]):
        return PlanRead(None, reason="empty")
    floors = [_with_outdoor_rooms(floor) for floor in cleaned["floors"]]
    floors = _without_layers(floors)
    if not tool.inverts_contacts:
        floors = [_without_inverts(floor) for floor in floors]
    return PlanRead(
        clean_building({**cleaned, "floors": floors}),
        revision=revision
        if isinstance(revision, int) and not isinstance(revision, bool)
        else None,
    )
