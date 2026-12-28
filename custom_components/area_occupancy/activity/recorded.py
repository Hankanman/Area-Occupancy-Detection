"""Tags suggested and checked against what the recorder holds (#773, #788).

Shared by the page's commands and the ``get_prompts`` action.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Final

from homeassistant.components.recorder import get_instance, history
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

from ..const import ACCURACY_SUMMARY_DAYS, ALL_AREAS_IDENTIFIER
from ..utils import loaded_coordinator
from .prompts import MAX_PROMPTS, pick_prompts
from .suggestions import MAX_SUGGEST_WINDOW, suggest_tags
from .tags import Tag, score_tags_by_source, tag_store

if TYPE_CHECKING:
    from ..area import Area

_PROMPTS_WINDOW: Final = timedelta(hours=24)


async def checked_by_you(hass: HomeAssistant, area: Area) -> dict[str, Any] | None:
    """The area's last month scored against its tags (#773), or None.

    AOD's own occupied state, read back from the recorder, against what the
    household tagged. Beside the sensor-scored figures, which can't see what
    the sensors miss.
    """
    area_id = area.config.area_id
    entity_id = area.occupancy_entity_id
    if not area_id or area_id == ALL_AREAS_IDENTIFIER or entity_id is None:
        return None
    now = dt_util.utcnow()
    tags = await tag_store(hass).async_list(
        area_id, start=now - timedelta(days=ACCURACY_SUMMARY_DAYS)
    )
    if not tags:
        return None
    start = min(t.start for t in tags)
    changes = await get_instance(hass).async_add_executor_job(
        partial(
            history.state_changes_during_period,
            hass,
            start,
            now,
            entity_id,
            include_start_time_state=True,
        )
    )
    states = [
        (
            dt_util.as_utc(s.last_changed),
            True if s.state == "on" else False if s.state == "off" else None,
        )
        for s in changes.get(entity_id, [])
    ]
    return score_tags_by_source(tags, states, now)


async def async_suggestions(
    hass: HomeAssistant, area: Area, start: datetime, end: datetime, tags: list[Tag]
) -> list[dict[str, Any]]:
    """Suggested tags (#788) from the area's recorded state and activity."""
    occ_id = area.occupancy_entity_id
    if occ_id is None:
        return []
    registry = er.async_get(hass)
    occ_entry = registry.async_get(occ_id)
    by_key: dict[str, str] = {}
    if occ_entry is not None and occ_entry.device_id:
        by_key = {
            e.translation_key: e.entity_id
            for e in er.async_entries_for_device(registry, occ_entry.device_id)
            if e.translation_key in ("detected_activity", "activity_confidence")
        }
    ids = [occ_id, *by_key.values()]
    start, end = dt_util.as_utc(start), min(dt_util.as_utc(end), dt_util.utcnow())
    # The timeline shows at most a day: a wider ask is cut to the latest part.
    start = max(start, end - MAX_SUGGEST_WINDOW)
    if end <= start:
        return []
    history_by_id = await get_instance(hass).async_add_executor_job(
        partial(
            history.get_significant_states,
            hass,
            start,
            end,
            ids,
            include_start_time_state=True,
            significant_changes_only=False,
            minimal_response=True,
            no_attributes=True,
        )
    )

    def series(entity_id: str | None, parse: Callable[[str], Any]) -> list[Any]:
        if entity_id is None:
            return []
        return [
            (dt_util.as_utc(s.last_changed), parse(s.state))
            for s in history_by_id.get(entity_id, [])
            if isinstance(s, State)
        ] + [
            (dt_util.parse_datetime(s["last_changed"]), parse(s["state"]))
            for s in history_by_id.get(entity_id, [])
            if isinstance(s, dict)
        ]

    def as_float(value: str) -> float | None:
        try:
            return float(value)
        except ValueError:
            return None

    occupied = sorted(
        series(occ_id, lambda v: True if v == "on" else False if v == "off" else None),
        key=lambda p: p[0],
    )
    activity = sorted(
        series(by_key.get("detected_activity"), lambda v: v), key=lambda p: p[0]
    )
    confidence = sorted(
        series(by_key.get("activity_confidence"), as_float), key=lambda p: p[0]
    )
    built = await hass.async_add_executor_job(
        partial(
            suggest_tags,
            occupied,
            activity,
            start,
            end,
            tags=tags,
            confidence=confidence or None,
        )
    )
    return [s.as_dict() for s in built]


async def async_area_prompts(
    hass: HomeAssistant, area: Area, limit: int | None = MAX_PROMPTS
) -> list[dict[str, Any]]:
    """The moments in the area's last day most worth asking about, best first.

    Tagged stretches are already cut out. Shared by the Area tab's list, the
    overview's count and the ``get_prompts`` action (#788).
    """
    area_id = area.config.area_id
    if not area_id:
        return []
    end = dt_util.utcnow()
    start = end - _PROMPTS_WINDOW
    tags = await tag_store(hass).async_list(area_id, start, end)
    return pick_prompts(await async_suggestions(hass, area, start, end, tags), limit)


def tagged_areas(hass: HomeAssistant) -> list[Area]:
    """Every configured area that can be tagged (not the All Areas aggregate)."""
    coordinator = loaded_coordinator(hass)
    if coordinator is None:
        return []
    return [
        a
        for a in coordinator.areas.values()
        if a.config.area_id and a.config.area_id != ALL_AREAS_IDENTIFIER
    ]
