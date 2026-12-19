"""Read and write AOD's hourly statistics in Home Assistant's recorder (#500).

Each series is an external long-term statistic with a running sum, one row
per completed UTC hour (``area_occupancy:<area>_occupied_time``). The
recorder keeps them indefinitely; a window of any length is one query, and
``change`` gives each hour's own value back. Beside each hour's totals, the
``..._first_half`` series keep its first half-hour, for half-hour slots.

This is the only module that talks to the recorder's statistics API, so a
change there is fixed in one place. The generic part (:class:`Series`,
``write_series`` and friends) serves every kind of statistic; the prior's
and the sensors' series are defined on top of it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
import logging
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

_LOGGER = logging.getLogger(__name__)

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


RECORDER_WAIT_SECONDS: Final = 30.0


async def async_recorder_settled(hass: HomeAssistant) -> None:
    """Wait for the recorder to commit what's queued, for a bounded time.

    The wait only ends when the recorder thread handles it, so a stopped or
    dead recorder would hang the caller for good: skip it while stopping or
    when the thread isn't running, and give up after
    ``RECORDER_WAIT_SECONDS`` (#893).
    """
    timeout = RECORDER_WAIT_SECONDS
    if hass.is_stopping:
        return
    instance = get_instance(hass)
    if not instance.is_alive():
        return
    try:
        async with asyncio.timeout(timeout):
            await instance.async_block_till_done()
    except TimeoutError:
        _LOGGER.warning(
            "The recorder didn't settle within %.0f s; reading without the latest hour",
            timeout,
        )


def _slug(text: str) -> str:
    """A statistic-id-safe slug: lowercase, ``[a-z0-9_]``, no ``__``."""
    slug = re.sub(r"[^a-z0-9_]+", "_", text.lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "area"


def object_id(*parts: str) -> str:
    """A statistic id under this integration from slugged parts."""
    return f"{DOMAIN}:{'_'.join(_slug(part) for part in parts)}"


@dataclass(frozen=True)
class Series:
    """One summed long-term statistic."""

    statistic_id: str
    name: str
    unit: str | None = UnitOfTime.SECONDS
    unit_class: str | None = "duration"

    @property
    def metadata(self) -> StatisticMetaData:
        """The recorder's metadata for this series."""
        return StatisticMetaData(
            mean_type=StatisticMeanType.NONE,
            has_sum=True,
            name=self.name,
            source=DOMAIN,
            statistic_id=self.statistic_id,
            unit_class=self.unit_class,
            unit_of_measurement=self.unit,
        )


def write_series[K](
    hass: HomeAssistant,
    series: Mapping[K, Series],
    hours: Mapping[datetime, Mapping[K, float]],
    last_sums: Mapping[K, float],
    *,
    skip_zero: bool = False,
) -> dict[K, float]:
    """Queue completed hours for the recorder, as running sums.

    Args:
        hass: Home Assistant.
        series: The series, by key.
        hours: Completed hours to add, each later than anything already
            written; a key missing from an hour counts as zero.
        last_sums: Each series' running sum before these hours.
        skip_zero: Leave out rows whose value is zero. Reads count a
            missing hour as zero, so sparse series stay small.

    Returns:
        The running sums after these hours.
    """
    sums = {key: float(last_sums.get(key, 0.0)) for key in series}
    rows: dict[K, list[StatisticData]] = {key: [] for key in series}
    for start in sorted(hours):
        values = hours[start]
        for key in series:
            value = float(values.get(key, 0.0))
            if skip_zero and value == 0:
                continue
            sums[key] += value
            rows[key].append(StatisticData(start=start, state=value, sum=sums[key]))
    for key, spec in series.items():
        if rows[key]:
            async_add_external_statistics(hass, spec.metadata, rows[key])
    return sums


async def async_read_series[K](
    hass: HomeAssistant, series: Mapping[K, Series], start: datetime
) -> dict[datetime, dict[K, float]]:
    """Each hour's value of every series since ``start``, by key."""
    if not series:
        return {}
    keys = {spec.statistic_id: key for key, spec in series.items()}
    result = await get_instance(hass).async_add_executor_job(
        statistics_during_period,
        hass,
        start,
        None,
        set(keys),
        "hour",
        None,
        {"change"},
    )
    values: dict[datetime, dict[K, float]] = {}
    for stat_id, rows in result.items():
        key = keys[stat_id]
        for row in rows:
            change = row.get("change")
            started = row.get("start")
            if change is None or started is None:
                continue
            bucket = datetime.fromtimestamp(started, tz=UTC)
            values.setdefault(bucket, {})[key] = float(change)
    return values


async def async_last_series[K](
    hass: HomeAssistant, series: Mapping[K, Series]
) -> tuple[datetime | None, dict[K, float]]:
    """The last hour written to any of the series, and each one's running sum."""

    def read() -> tuple[datetime | None, dict[K, float]]:
        last_hour: datetime | None = None
        sums: dict[K, float] = {}
        for key, spec in series.items():
            result = get_last_statistics(hass, 1, spec.statistic_id, False, {"sum"})
            rows = result.get(spec.statistic_id) or []
            if not rows or (started := rows[0].get("start")) is None:
                continue
            sums[key] = float(rows[0].get("sum") or 0.0)
            hour = datetime.fromtimestamp(started, tz=UTC)
            last_hour = hour if last_hour is None else max(last_hour, hour)
        return last_hour, sums

    return await get_instance(hass).async_add_executor_job(read)


def clear_series(hass: HomeAssistant, statistic_ids: Iterable[str]) -> None:
    """Queue deleting statistics (an area, sensor or integration was removed)."""
    ids = list(statistic_ids)
    if ids:
        get_instance(hass).async_clear_statistics(ids)


async def async_move_series(
    hass: HomeAssistant, moves: Mapping[str, Series]
) -> set[str]:
    """Move series to new statistic ids, rows and running sums unchanged.

    For a sensor whose entity id changed. The recorder's own rename
    (``async_update_statistics_metadata``) only renames statistics recorded
    from entities, not external ones like these, so each series is read
    back whole and imported under its new id. The old series are cleared
    only once every new one is seen to hold its last row: a failed import
    is queued again behind anything queued after it, so queue order alone
    can't protect the old rows. If any hasn't landed, every old series is
    kept, so the caller can clear the new ones without losing a row.

    Two entity ids can give the same statistic id (the slug folds them
    together); such a move is skipped, as clearing it would delete the
    series just imported into.

    Args:
        hass: Home Assistant.
        moves: Old statistic id to the series it becomes.

    Returns:
        The old ids whose rows weren't seen under the new id, so were kept.
    """
    moves = {old: new for old, new in moves.items() if new.statistic_id != old}
    if not moves:
        return set()
    result = await get_instance(hass).async_add_executor_job(
        statistics_during_period,
        hass,
        datetime.fromtimestamp(0, tz=UTC),
        None,
        set(moves),
        "hour",
        None,
        {"state", "sum"},
    )
    # Old id -> the last row's start, which the new series must reach.
    imported: dict[str, float] = {}
    for old_id, rows in result.items():
        data = [
            StatisticData(
                start=datetime.fromtimestamp(started, tz=UTC),
                state=state,
                sum=total,
            )
            for row in rows
            if (started := row.get("start")) is not None
            and (state := row.get("state")) is not None
            and (total := row.get("sum")) is not None
        ]
        if data:
            async_add_external_statistics(hass, moves[old_id].metadata, data)
            imported[old_id] = data[-1]["start"].timestamp()
    if imported:
        await get_instance(hass).async_block_till_done()

    def landed() -> set[str]:
        done: set[str] = set()
        for old_id, last_start in imported.items():
            new_id = moves[old_id].statistic_id
            rows = get_last_statistics(hass, 1, new_id, False, {"sum"}).get(new_id)
            started = rows[0].get("start") if rows else None
            if started is not None and started >= last_start:
                done.add(old_id)
        return done

    confirmed: set[str] = (
        await get_instance(hass).async_add_executor_job(landed) if imported else set()
    )
    if missing := set(imported) - confirmed:
        _LOGGER.warning(
            "Statistics not yet under their new ids, so kept under the old: %s",
            ", ".join(sorted(missing)),
        )
    if not missing:
        clear_series(hass, list(moves))
    return missing


# --- The prior's series (#500) ---


def statistic_id(area_id: str, kind: str) -> str:
    """The statistic id for one of an area's prior series."""
    return object_id(area_id, kind)


def prior_series(area_id: str, area_name: str) -> dict[str, Series]:
    """An area's prior series, by kind."""
    return {
        kind: Series(statistic_id(area_id, kind), f"{area_name} {_NAMES[kind]}")
        for kind in KINDS
    }


def write_hours(
    hass: HomeAssistant,
    area_id: str,
    area_name: str,
    hours: Mapping[datetime, HourTotals],
    last_sums: Mapping[str, float],
) -> dict[str, float]:
    """Queue an area's completed prior hours; returns the new running sums."""
    return write_series(
        hass,
        prior_series(area_id, area_name),
        {
            start: dict(zip(KINDS, totals, strict=True))
            for start, totals in hours.items()
        },
        last_sums,
    )


async def async_read_hours(
    hass: HomeAssistant, area_id: str, start: datetime
) -> HourlyTotals:
    """Each completed hour's prior totals since ``start``."""
    values = await async_read_series(hass, prior_series(area_id, area_id), start)
    return {
        bucket: HourTotals(*(kinds.get(kind, 0.0) for kind in KINDS))
        for bucket, kinds in values.items()
    }


async def async_last_written(
    hass: HomeAssistant, area_id: str
) -> tuple[datetime | None, dict[str, float]]:
    """The last prior hour written for an area, and each series' running sum."""
    return await async_last_series(hass, prior_series(area_id, area_id))


def clear(hass: HomeAssistant, area_id: str) -> None:
    """Queue deleting an area's prior statistics."""
    clear_series(hass, (statistic_id(area_id, kind) for kind in KINDS))
