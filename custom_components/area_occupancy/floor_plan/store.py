"""Where the floor plan is kept, and whose plan is drawn (#927).

AOD's own plan is in a Store; another tool's, while it is set up and has one,
is read from that tool's file and never written.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, override

from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import area_registry as ar, floor_registry as fr
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.storage import STORAGE_DIR, Store

from ..const import (
    DOMAIN,
    FLOOR_PLAN_STORE_KEY,
    FLOOR_PLAN_STORE_VERSION,
    SIGNAL_PLAN_SAVED,
)
from ..integrations.external_plan import (
    TOOLS,
    ExternalPlan,
    PlanRead,
    PlanReason,
    Tool,
    parse_plan,
)
from .building import PlanContext, clean_building, migrate_v1, named_floor
from .image import pictures_by_floor

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

_FLOOR_PLAN_DATA: Final = f"{DOMAIN}_floor_plan_store"
_FLOOR_PLAN_REVISION: Final = f"{DOMAIN}_floor_plan_revision"


def plan_context(hass: HomeAssistant) -> PlanContext:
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
            return migrate_v1(old_data, plan_context(self.hass))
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


def floor_plan_store(hass: HomeAssistant) -> Store[dict[str, Any]]:
    """AOD's plan Store, one per Home Assistant."""
    store: Store[dict[str, Any]] | None = hass.data.get(_FLOOR_PLAN_DATA)
    if store is None:
        store = _FloorPlanStore(hass, FLOOR_PLAN_STORE_VERSION, FLOOR_PLAN_STORE_KEY)
        hass.data[_FLOOR_PLAN_DATA] = store
    return store


async def load_building(hass: HomeAssistant) -> dict[str, Any]:
    """AOD's own plan, cleaned, as kept."""
    return clean_building(await floor_plan_store(hass).async_load())


_FLOOR_PLAN_LOCK: Final = f"{DOMAIN}_floor_plan_lock"


def floor_plan_lock(hass: HomeAssistant) -> asyncio.Lock:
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
    async with floor_plan_lock(hass):
        yield await load_building(hass)


async def save_plan(hass: HomeAssistant, building: dict[str, Any]) -> None:
    """Keep AOD's plan (inside ``plan_change``)."""
    await floor_plan_store(hass).async_save(building)


async def save_pictures(hass: HomeAssistant, building: dict[str, Any]) -> bool:
    """Keep AOD's plan (inside ``plan_change``); False if disk didn't get it.

    HA's Store logs a write that fails and returns as if it hadn't, so the
    pictures are read back before any file is let go.
    """
    # Asked before saving: a stopping HA holds a save for its last write, and
    # a change refused here mustn't be written then. No await in between.
    if hass.state is CoreState.stopping:
        return False
    store = floor_plan_store(hass)
    await store.async_save(building)
    return pictures_by_floor(await store.async_load() or {}) == pictures_by_floor(
        building
    )


def picture_floor(
    hass: HomeAssistant, building: dict[str, Any], floor_id: str
) -> dict[str, Any] | None:
    """The floor a picture goes under: one with no room yet is added."""
    return named_floor(building, floor_id, plan_context(hass))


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
    return await load_building(hass), await external_plan(hass)


def drawn_plan(
    own: dict[str, Any], external: ExternalPlan
) -> tuple[dict[str, Any], str]:
    """The plan that is drawn and its source: another tool's, else AOD's own."""
    if external.tool is not None and external.building is not None:
        return external.building, external.tool.source
    return own, "aod"


async def external_refusal(hass: HomeAssistant) -> str | None:
    """Why AOD's plan can't be edited, when another tool's is drawn."""
    tool = (await external_plan(hass)).tool
    return None if tool is None else f"The floor plan comes from {tool.name}"
