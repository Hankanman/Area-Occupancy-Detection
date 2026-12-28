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

Either tool can also link a model (a lamp, a bed, a sensor from a pack),
kept in a floor's ``furniture``, to entities (#1110): ``entity``,
``state_entity`` and ``state_entity2`` ("State from") and ``temp_entity``
(its thermometer). Each link set by hand is read as a placement of that
entity, with ``from_model`` numbering its model; which of them the page shows
is for the registries to say (``floor_plan/registry.py``).

Both tools keep outdoor surfaces (lawns, terraces, drives) apart from
rooms, in a floor's ``outdoor``. As they do themselves, those with a Home
Assistant area are read as that area's room, here flagged ``outdoor``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

from homeassistant.core import valid_entity_id

from ..floor_plan.building import clean_building
from ..floor_plan.links import dicts
from ..geometry import finite

# The versions this reader knows: the Store's major version and the
# building's own.
STORE_VERSION: Final = 1
BUILDING_VERSION: Final = 1
# Outdoor kinds that stand on the ground, with no surface to be a room.
_STANDING: Final = frozenset({"hedge", "fence", "pergola"})
# A model wider or deeper than this (m) is furniture, not a sensor: the way a
# bed or a sofa is turned says nothing about where its sensor looks, and a
# fridge's or a printer's thermometer reads its inside, not the room.
_SENSOR_SIZE: Final = 0.3
_MAX_HEIGHT: Final = 20.0
# The pack AOD offers NextFloor (#1111): its models are devices, whatever they
# are linked to.
_OWN_PACK: Final = "pack:aod.sensors:"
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
# With a plan in each, the first one's is drawn: NextFloor, the one AOD
# recommends, as all of it is free, sensor models included (#1110).
TOOLS: Final = (NEXTFLOOR, NEONPLAN)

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
            "name": item.get("name") or str(item.get("type") or "").capitalize(),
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


def _is_small(model: dict[str, Any]) -> bool:
    """Whether a model is the size of a sensor."""
    for key in ("w", "d"):
        size = finite(model.get(key))
        if size is None or not 0 < size <= _SENSOR_SIZE:
            return False
    return True


def _heading(model: dict[str, Any]) -> float | None:
    """The way a model faces, where its turn can be read as a sensor's.

    Only a small model is a sensor, and one hanging from the ceiling is
    round: neither a bed's turn nor a ceiling disc's aims anything.
    """
    kind = model.get("type")
    if not isinstance(kind, str) or "ceiling" in kind.rsplit(":", 1)[-1]:
        return None
    return finite(model.get("rotation")) if _is_small(model) else None


def _links(model: dict[str, Any]) -> list[str]:
    """The entities a model was linked to by hand.

    No link (null) leaves the tool to guess one, and "none" is no entity:
    neither is the user's word, so neither is read. ``temp_entity2`` is only
    ever a freezer's, so it is never read, and ``temp_entity`` only on a
    model small enough to be a thermometer itself.
    """
    keys = ["entity", "state_entity", "state_entity2"]
    if _is_small(model):
        keys.append("temp_entity")
    found = (model.get(key) for key in keys)
    return list(
        dict.fromkeys(e for e in found if isinstance(e, str) and valid_entity_id(e))
    )


def _model_placements(model: dict[str, Any], number: int) -> list[dict[str, Any]]:
    """A linked model as a placement of each of its entities."""
    x, z = finite(model.get("x")), finite(model.get("z"))
    if x is None or z is None:
        return []
    # Its own height above the floor, when the user set one.
    y = finite(model.get("mount_y"))
    kind = model.get("type")
    place = {
        "x": x,
        "z": z,
        "y": y if y is not None and 0 <= y <= _MAX_HEIGHT else None,
        "rotation": _heading(model),
        "from_model": number,
        "own_pack": isinstance(kind, str) and kind.startswith(_OWN_PACK),
    }
    return [{"entity_id": entity_id, **place} for entity_id in _links(model)]


def _with_models(floors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The floors with their linked models among their placements.

    A placement of an entity, on any floor, wins over a model's link to it.
    """
    pinned = {
        item.get("entity_id")
        for floor in floors
        for item in dicts(floor.get("placements"))
        if isinstance(item.get("entity_id"), str)
    }
    result: list[dict[str, Any]] = []
    number = 0
    for floor in floors:
        placements = list(floor["placements"])
        for model in dicts(floor.get("furniture")):
            number += 1
            placements += [
                placed
                for placed in _model_placements(model, number)
                if placed["entity_id"] not in pinned
            ]
        result.append({**floor, "placements": placements})
    return result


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
    floors = _without_layers(_with_models(floors))
    if not tool.inverts_contacts:
        floors = [_without_inverts(floor) for floor in floors]
    return PlanRead(
        clean_building({**cleaned, "floors": floors}),
        revision=revision
        if isinstance(revision, int) and not isinstance(revision, bool)
        else None,
    )
