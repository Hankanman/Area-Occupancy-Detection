"""NeonPlan 3D's stored plan, used as the floor plan's source (#965).

When NeonPlan 3D holds a plan on the same Home Assistant, AOD draws that
plan, live and read-only, rather than keeping a copy that would drift from
the user's edits. Since #929, AOD keeps its own plan in the same building
format, so the plan read here goes through the same ``clean_building`` as
AOD's own and one drawing path serves both.

This reads NeonPlan's stored JSON as data; no NeonPlan code is used, and
AOD never writes to the file. The layout read is NeonPlan's Store
(``.storage/neonplan3d.building``)::

    {"version": 1, "minor_version": 2, "key": "neonplan3d.building",
     "data": {"revision": 529, "building": {"version": 1, "floors": [...], ...}}}

A newer minor version only adds fields, so it is read; a major version,
or a building version, AOD doesn't know is not, so AOD never draws half a
plan it misunderstood.

NeonPlan keeps its outdoor surfaces (lawns, terraces, drives) apart from its
rooms, in a floor's ``outdoor``. As NeonPlan itself does, those with a Home
Assistant area are read as that area's room, here flagged ``outdoor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from .floor_plan import clean_building
from .plan_links import dicts

NEONPLAN_STORE_KEY: Final = "neonplan3d.building"
# The versions this reader knows: the Store's major version and the
# building's own.
NEONPLAN_STORE_VERSION: Final = 1
NEONPLAN_BUILDING_VERSION: Final = 1
# Outdoor kinds that stand on the ground, with no surface to be a room.
_STANDING: Final = frozenset({"hedge", "fence", "pergola"})

# Why NeonPlan's plan isn't the source, when it isn't.
type NeonPlanReason = Literal["missing", "malformed", "unknown_version", "empty"]


@dataclass(frozen=True)
class NeonPlanRead:
    """NeonPlan's plan, cleaned, or why it can't be used."""

    building: dict[str, Any] | None
    revision: int | None = None
    reason: NeonPlanReason | None = None


def _is_version(value: object, known: int) -> bool:
    # true == 1 to Python; a version is an int, never a bool.
    return isinstance(value, int) and not isinstance(value, bool) and value == known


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


def parse_neonplan(raw: object) -> NeonPlanRead:
    """NeonPlan's Store file, already parsed from JSON, as a plan.

    ``raw`` is None when there is no file. The plan is only used when it
    holds at least one room: an empty NeonPlan doesn't hide AOD's own plan.
    """
    if raw is None:
        return NeonPlanRead(None, reason="missing")
    if not isinstance(raw, dict):
        return NeonPlanRead(None, reason="malformed")
    store = cast("dict[str, object]", raw)
    data = store.get("data")
    building = (
        cast("dict[str, object]", data).get("building")
        if isinstance(data, dict)
        else None
    )
    if not isinstance(building, dict):
        return NeonPlanRead(None, reason="malformed")
    plan = cast("dict[str, object]", building)
    if not (
        _is_version(store.get("version"), NEONPLAN_STORE_VERSION)
        and _is_version(plan.get("version"), NEONPLAN_BUILDING_VERSION)
    ):
        return NeonPlanRead(None, reason="unknown_version")
    revision = cast("dict[str, object]", data).get("revision")
    cleaned = clean_building(plan)
    if not any(floor["rooms"] for floor in cleaned["floors"]):
        return NeonPlanRead(None, reason="empty")
    floors = [_with_outdoor_rooms(floor) for floor in cleaned["floors"]]
    return NeonPlanRead(
        clean_building({**cleaned, "floors": floors}),
        revision=revision
        if isinstance(revision, int) and not isinstance(revision, bool)
        else None,
    )
