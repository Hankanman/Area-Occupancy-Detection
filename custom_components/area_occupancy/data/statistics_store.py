"""Read and write AOD's hourly statistics in Home Assistant's recorder (#500).

Each series is an external long-term statistic with a running sum, one row
per completed UTC hour (``area_occupancy:<area>_occupied_time``). The
recorder keeps them indefinitely; a window of any length is one query, and
``change`` gives each hour's own value back. Beside each hour's totals, the
``..._first_half`` series keep its first half-hour, for half-hour slots.

This is the only module that talks to the recorder's statistics API, so a
change there is fixed in one place.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import re
from typing import Final

from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.models import (
    StatisticData,
    StatisticMeanType,
    StatisticMetaData,
)
from homeassistant.components.recorder.statistics import (
    async_add_external_statistics,
    get_last_statistics,
    statistics_during_period,
)
from homeassistant.const import UnitOfTime
from homeassistant.core import HomeAssistant

from ..const import DOMAIN
from .occupancy_statistics import HourlyTotals, HourTotals

OCCUPIED: Final = "occupied_time"
OBSERVED: Final = "observed_time"
FIRST_OCCUPIED: Final = "occupied_time_first_half"
FIRST_OBSERVED: Final = "observed_time_first_half"
# In ``HourTotals`` field order.
KINDS: Final = (OCCUPIED, OBSERVED, FIRST_OCCUPIED, FIRST_OBSERVED)
_NAMES: Final = {
    OCCUPIED: "occupied time",
    OBSERVED: "observed time",
    FIRST_OCCUPIED: "occupied time, first half-hour",
    FIRST_OBSERVED: "observed time, first half-hour",
}


def _slug(text: str) -> str:
    """A statistic-id-safe slug: lowercase, ``[a-z0-9_]``, no ``__``."""
    slug = re.sub(r"[^a-z0-9_]+", "_", text.lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "area"


def statistic_id(area_id: str, kind: str) -> str:
    """The statistic id for one of an area's series."""
    return f"{DOMAIN}:{_slug(area_id)}_{kind}"


def metadata(area_id: str, area_name: str, kind: str) -> StatisticMetaData:
    """The metadata for one of an area's series (seconds, summed)."""
    return StatisticMetaData(
        mean_type=StatisticMeanType.NONE,
        has_sum=True,
        name=f"{area_name} {_NAMES[kind]}",
        source=DOMAIN,
        statistic_id=statistic_id(area_id, kind),
        unit_class="duration",
        unit_of_measurement=UnitOfTime.SECONDS,
    )


def write_hours(
    hass: HomeAssistant,
    area_id: str,
    area_name: str,
    hours: Mapping[datetime, HourTotals],
    last_sums: Mapping[str, float],
) -> dict[str, float]:
    """Queue completed hours for the recorder, as running sums.

    Args:
        hass: Home Assistant.
        area_id: The area's id (used in the statistic ids).
        area_name: The area's name (used in the statistic names).
        hours: Completed hours to add, each later than anything already
            written.
        last_sums: Each series' running sum before these hours.

    Returns:
        The running sums after these hours.
    """
    sums = {kind: float(last_sums.get(kind, 0.0)) for kind in KINDS}
    if not hours:
        return sums
    rows: dict[str, list[StatisticData]] = {kind: [] for kind in KINDS}
    for start in sorted(hours):
        for kind, value in zip(KINDS, hours[start], strict=True):
            sums[kind] += value
            rows[kind].append(StatisticData(start=start, state=value, sum=sums[kind]))
    for kind in KINDS:
        async_add_external_statistics(
            hass, metadata(area_id, area_name, kind), rows[kind]
        )
    return sums


async def async_read_hours(
    hass: HomeAssistant, area_id: str, start: datetime
) -> HourlyTotals:
    """Each completed hour's totals since ``start``."""
    ids = {statistic_id(area_id, kind): kind for kind in KINDS}
    result = await get_instance(hass).async_add_executor_job(
        statistics_during_period,
        hass,
        start,
        None,
        set(ids),
        "hour",
        None,
        {"change"},
    )
    values: dict[datetime, dict[str, float]] = {}
    for stat_id, rows in result.items():
        kind = ids[stat_id]
        for row in rows:
            change = row.get("change")
            started = row.get("start")
            if change is None or started is None:
                continue
            bucket = datetime.fromtimestamp(started, tz=UTC)
            values.setdefault(bucket, {})[kind] = float(change)
    return {
        bucket: HourTotals(*(kinds.get(kind, 0.0) for kind in KINDS))
        for bucket, kinds in values.items()
    }


async def async_last_written(
    hass: HomeAssistant, area_id: str
) -> tuple[datetime | None, dict[str, float]]:
    """The last hour written for an area, and each series' running sum there."""
    last_hour: datetime | None = None
    sums: dict[str, float] = {}
    for kind in KINDS:
        stat_id = statistic_id(area_id, kind)
        result = await get_instance(hass).async_add_executor_job(
            get_last_statistics, hass, 1, stat_id, False, {"sum"}
        )
        rows = result.get(stat_id) or []
        if not rows:
            continue
        started = rows[0].get("start")
        if started is None:
            continue
        sums[kind] = float(rows[0].get("sum") or 0.0)
        hour = datetime.fromtimestamp(started, tz=UTC)
        last_hour = hour if last_hour is None else max(last_hour, hour)
    return last_hour, sums


def clear(hass: HomeAssistant, area_id: str) -> None:
    """Queue deleting an area's statistics (the area or integration was removed)."""
    get_instance(hass).async_clear_statistics(
        [statistic_id(area_id, kind) for kind in KINDS]
    )
