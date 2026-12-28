"""Delete what was learned about things that are no longer configured (#1052).

What is wanted comes from the saved config of every entry, never from live
state: an unavailable sensor, a disabled entry or a failed setup deletes
nothing. What exists comes from the recorder itself (every statistic whose
source is AOD), so series left behind by earlier releases are found too.

Removing an area or a sensor doesn't delete at once. Each thing no longer
wanted is marked with the days it was seen unwanted, and deleted only after
more than ``REMOVED_GRACE_DAYS`` of them, so one added back by then carries
on with its history, and a clock that jumps can't use the wait up.
Removing the integration deletes its statistics straight away. What people
made by hand (tags, the floor plan) is never deleted here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from functools import partial
import logging
from typing import TYPE_CHECKING, Any, Final, cast

from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import get_metadata
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..config_helpers import iter_area_subentries
from ..const import ALL_AREAS_IDENTIFIER, CONF_AREA_ID, DOMAIN, RETIRED_STORES
from ..floor_devices import floor_key
from .house_context import HOUSE_STATISTICS_KEY, house_statistic_ids
from .prior_statistics import recorder_ready, zone_statistics_keys
from .sensor_statistics import statistic_ids as sensor_statistic_ids
from .statistics_store import async_recorder_settled, clear_series, prior_statistic_ids
from .transitions import UNCONFIGURED

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.removed"
REMOVED_GRACE_DAYS: Final = 7
# A count starts over after a longer gap between sightings than this.
REMOVED_MAX_GAP_DAYS: Final = 3  # a home or office off over a weekend


def _entity_ids(area_data: object) -> list[str]:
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


def _areas(
    entries: Iterable[AreaOccupancyConfigEntry],
) -> dict[str, list[dict[str, Any]]]:
    """Every configured area's saved config, by area id (from every entry)."""
    areas: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        for _, data in iter_area_subentries(entry):
            if data.get(CONF_AREA_ID):
                areas.setdefault(str(data[CONF_AREA_ID]), []).append(data)
    return areas


def wanted_statistic_ids(
    hass: HomeAssistant, entries: Iterable[AreaOccupancyConfigEntry]
) -> set[str] | None:
    """Every statistic id the entries' saved config can have.

    ``None`` when a configured area isn't in the area registry: its floor, so
    which floor's series are still in use, can't be known.
    """
    areas = _areas(entries)
    if not areas:
        return set()
    registry = ar.async_get(hass)
    zones = {ALL_AREAS_IDENTIFIER}
    for area_id in areas:
        if (area := registry.async_get_area(area_id)) is None:
            return None
        if area.floor_id:
            zones.add(floor_key(area.floor_id))
    wanted = set(house_statistic_ids(HOUSE_STATISTICS_KEY))
    for area_id, data in areas.items():
        wanted.update(prior_statistic_ids(area_id))
        wanted.update(sensor_statistic_ids(area_id, _entity_ids(data)))
    for key in zone_statistics_keys(zones, set(areas)).values():
        wanted.update(prior_statistic_ids(key))
    return wanted


def tracked_statistic_ids(coordinator: AreaOccupancyCoordinator) -> set[str]:
    """Every statistic id the running areas and zones write to.

    Counted as wanted beside the saved config, so anything the areas track
    that the config doesn't name is never taken for removed.
    """
    tracked: set[str] = set()
    for area in coordinator.areas.values():
        key = area.statistics_key
        tracked.update(prior_statistic_ids(key))
        tracked.update(sensor_statistic_ids(key, list(area.entities.entities)))
    for zone in coordinator.zones.members():
        key = coordinator.zones.statistics_key(zone)
        tracked.update(prior_statistic_ids(key))
    return tracked


async def async_remove_retired_stores(hass: HomeAssistant, entry_id: str) -> None:
    """Delete the Stores of learning removed in 2026.12.1 (#745).

    A missing file is fine; a failure is
    logged and tried again at the next start.
    """
    for version, prefix in RETIRED_STORES:
        try:
            await Store(hass, version, f"{prefix}.{entry_id}").async_remove()
        except (HomeAssistantError, OSError) as err:
            _LOGGER.debug("Could not remove the retired Store %s: %s", prefix, err)


async def async_statistic_ids(hass: HomeAssistant, *, settle: bool = True) -> set[str]:
    """Every statistic AOD has in the recorder.

    Args:
        hass: Home Assistant.
        settle: Wait first for what is queued, which can take half a minute.
    """
    if settle:
        _ = await async_recorder_settled(hass)
    found = await get_instance(hass).async_add_executor_job(
        partial(get_metadata, hass, statistic_source=DOMAIN)
    )
    return {stat_id for stat_id in found if stat_id.startswith(f"{DOMAIN}:")}


async def async_delete_entry_statistics(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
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


def _marks(stored: object) -> dict[str, list[date]]:
    """The saved sightings; anything of the wrong shape is left out."""
    if not isinstance(stored, Mapping):
        return {}
    marks: dict[str, list[date]] = {}
    for key, days in cast("Mapping[object, object]", stored).items():
        if not isinstance(key, str) or not isinstance(days, list):
            continue
        marks[key] = [
            day
            for text in cast("list[object]", days)
            if isinstance(text, str) and (day := dt_util.parse_date(text)) is not None
        ]
    return marks


async def async_sweep_removed(coordinator: AreaOccupancyCoordinator) -> None:
    """Delete what has been unused for longer than the grace period.

    Unused means both the saved config and the running areas do without it:
    statistics, and the area transitions of removed areas (the other learned
    Stores only ever save configured areas).
    """
    hass = coordinator.hass
    if not recorder_ready(hass):
        return
    store: Store[Any] = Store(
        hass, STORE_VERSION, f"{STORE_KEY_PREFIX}.{coordinator.entry_id}"
    )
    stored: object = await store.async_load()
    existing = await async_statistic_ids(hass)
    # What is wanted is worked out after the waits, so something added back
    # meanwhile is kept. An unload may have emptied the areas by now.
    if coordinator.stop_requested or not coordinator.areas:
        return
    entries = hass.config_entries.async_entries(DOMAIN)
    wanted = wanted_statistic_ids(hass, entries)
    configured = set(_areas(entries))
    if wanted is None or not configured:
        return
    wanted |= tracked_statistic_ids(coordinator)
    shadow = coordinator.transitions.shadow
    orphans = existing - wanted
    orphans |= {
        f"transitions:{key}"
        for key in shadow.areas()
        if key.startswith(UNCONFIGURED)
        and key.removeprefix(UNCONFIGURED) not in configured
    }

    marks = _marks(stored)
    today = dt_util.now().date()
    waiting: dict[str, list[str]] = {}
    due: list[str] = []
    for key in orphans:
        days = set(marks.get(key, []))
        # Analyses that failed, or a wrong clock: no recent sighting means
        # it may have been added back and removed again since.
        if days and abs((today - max(days)).days) > REMOVED_MAX_GAP_DAYS:
            days = set[date]()
        days.add(today)
        if len(days) > REMOVED_GRACE_DAYS:
            due.append(key)
        else:
            waiting[key] = [day.isoformat() for day in sorted(days)]

    statistics: list[str] = []
    for key in sorted(due):
        kind, _, name = key.partition(":")
        if kind == "transitions":
            shadow.forget_area(name)
        else:
            statistics.append(key)
    clear_series(hass, statistics)
    if due:
        _LOGGER.info(
            "Deleted what was left of removed areas and sensors: %s",
            ", ".join(sorted(due)).replace(UNCONFIGURED, ""),
        )
    if waiting != stored and (waiting or stored is not None):
        await store.async_save(waiting)
