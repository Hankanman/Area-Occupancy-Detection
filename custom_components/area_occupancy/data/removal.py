"""Delete what was learned about things that are no longer configured (#1052).

What is wanted comes from the saved config of every entry, never from live
state: an unavailable sensor, a disabled entry or a failed setup deletes
nothing. What exists comes from the recorder itself (every statistic whose
source is AOD), so series left behind by earlier releases are found too.

Removing an area or a sensor doesn't delete at once. Each thing no longer
wanted is marked, and deleted only once it has stayed unwanted for
``REMOVED_GRACE``, so one added back by then carries on with its history.
Removing the integration deletes everything straight away.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import timedelta
from functools import partial
import logging
from typing import TYPE_CHECKING, Any, Final, cast

from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import get_metadata
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..config_helpers import iter_area_subentries
from ..const import (
    CONF_AREA_ID,
    DOMAIN,
    FLOOR_PLAN_STORE_KEY,
    FLOOR_PLAN_STORE_VERSION,
    TAGS_STORE_KEY,
    TAGS_STORE_VERSION,
)
from ..panel_floor_plan import forget_floor_plan_store
from .house_context import HOUSE_STATISTICS_KEY, house_statistic_ids
from .prior_statistics import recorder_ready, zone_statistics_keys
from .sensor_statistics import statistic_ids as sensor_statistic_ids
from .statistics_store import KINDS, async_recorder_settled, clear_series, statistic_id
from .tags import forget_tag_store, tag_store

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.removed"
REMOVED_GRACE: Final = timedelta(days=7)


def _entity_ids(area_data: Mapping[str, Any]) -> list[str]:
    """Every entity id an area's stored config names, at any depth."""
    found: list[str] = []

    def walk(value: object) -> None:
        if isinstance(value, str):
            if "." in value and " " not in value:
                found.append(value)
        elif isinstance(value, Mapping):
            for item in cast(Mapping[object, object], value).values():
                walk(item)
        elif isinstance(value, list | tuple):
            for item in cast(list[object], value):
                walk(item)

    walk(area_data)
    return sorted(set(found))


def _areas(entries: Iterable[ConfigEntry]) -> dict[str, dict[str, Any]]:
    """Every configured area's saved config, by area id."""
    return {
        str(data[CONF_AREA_ID]): data
        for entry in entries
        for _, data in iter_area_subentries(entry)
        if data.get(CONF_AREA_ID)
    }


def wanted_statistic_ids(
    hass: HomeAssistant, entries: Iterable[ConfigEntry]
) -> set[str] | None:
    """Every statistic id the entries' saved config can have.

    ``None`` when a configured area isn't in the area registry: its floor, so
    which floor's series are still in use, can't be known.
    """
    areas = _areas(entries)
    if not areas:
        return set()
    registry = ar.async_get(hass)
    zones = {"all_areas"}
    for area_id in areas:
        if (area := registry.async_get_area(area_id)) is None:
            return None
        if area.floor_id:
            zones.add(f"floor_{area.floor_id}")
    wanted = set(house_statistic_ids(HOUSE_STATISTICS_KEY))
    for area_id, data in areas.items():
        wanted.update(statistic_id(area_id, kind) for kind in KINDS)
        wanted.update(sensor_statistic_ids(area_id, _entity_ids(data)))
    for key in zone_statistics_keys(zones, set(areas)).values():
        wanted.update(statistic_id(key, kind) for kind in KINDS)
    return wanted


async def async_statistic_ids(hass: HomeAssistant) -> set[str]:
    """Every statistic AOD has in the recorder."""
    await async_recorder_settled(hass)
    found = await get_instance(hass).async_add_executor_job(
        partial(get_metadata, hass, statistic_source=DOMAIN)
    )
    return {stat_id for stat_id in found if stat_id.startswith(f"{DOMAIN}:")}


async def async_delete_entry_statistics(
    hass: HomeAssistant, entry: ConfigEntry
) -> None:
    """Delete a removed entry's statistics, leftovers included."""
    if not recorder_ready(hass):
        return
    ids = await async_statistic_ids(hass)
    others = [
        e
        for e in hass.config_entries.async_entries(DOMAIN)
        if e.entry_id != entry.entry_id
    ]
    if others:
        wanted = wanted_statistic_ids(hass, others)
        ids = set[str]() if wanted is None else ids - wanted
    clear_series(hass, sorted(ids))


async def async_delete_shared_stores(hass: HomeAssistant) -> None:
    """Delete the tags and the floor plan (the last entry was removed).

    Their cached copies go too, so adding AOD again starts clean. Pictures
    uploaded under the plan are the user's files in their media folder, and
    stay.
    """
    for version, key in (
        (TAGS_STORE_VERSION, TAGS_STORE_KEY),
        (FLOOR_PLAN_STORE_VERSION, FLOOR_PLAN_STORE_KEY),
    ):
        await Store(hass, version, key).async_remove()
    forget_tag_store(hass)
    forget_floor_plan_store(hass)


async def async_sweep_removed(coordinator: AreaOccupancyCoordinator) -> None:
    """Delete what has been unconfigured for longer than the grace period.

    Statistics, and the tags and area transitions of removed areas (the other
    Stores only ever save configured areas).
    """
    hass = coordinator.hass
    if not recorder_ready(hass):
        return
    entries = hass.config_entries.async_entries(DOMAIN)
    wanted = wanted_statistic_ids(hass, entries)
    configured = set(_areas(entries))
    if wanted is None or not configured:
        return
    tags = tag_store(hass)
    shadow = coordinator.transition_shadow
    orphans = await async_statistic_ids(hass) - wanted
    orphans |= {f"tags:{key}" for key in await tags.async_area_ids() - configured}
    orphans |= {
        f"transitions:{key}"
        for key in shadow.areas() - configured - set(coordinator.areas)
    }

    store: Store[dict[str, str]] = Store(
        hass, STORE_VERSION, f"{STORE_KEY_PREFIX}.{coordinator.entry_id}"
    )
    marks = await store.async_load() or {}
    now = dt_util.utcnow()
    waiting: dict[str, str] = {}
    due: list[str] = []
    for key in orphans:
        since = dt_util.parse_datetime(marks.get(key, "")) or now
        if now - since >= REMOVED_GRACE:
            due.append(key)
        else:
            waiting[key] = since.isoformat()

    statistics: list[str] = []
    for key in sorted(due):
        kind, _, name = key.partition(":")
        if kind == "tags":
            await tags.async_forget_area(name)
        elif kind == "transitions":
            shadow.forget_area(name)
        else:
            statistics.append(key)
    clear_series(hass, statistics)
    if due:
        _LOGGER.info(
            "Deleted what was left of removed areas and sensors: %s",
            ", ".join(sorted(due)),
        )
    if waiting != marks:
        await store.async_save(waiting)
