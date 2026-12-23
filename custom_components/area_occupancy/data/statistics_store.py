"""Read and write AOD's hourly statistics in Home Assistant's recorder (#500).

Each series is an external long-term statistic with a running sum, one row
per completed UTC hour (``area_occupancy:<area>_occupied_time``). The
recorder keeps them indefinitely; a window of any length is one query, and
each row's ``state`` is its hour's own value. Beside each hour's totals, the
``..._first_half`` series keep its first half-hour, for half-hour slots.

This is the only module that talks to the recorder's statistics API, so a
change there is fixed in one place. The generic part (:class:`Series`,
:class:`HourBook` and friends) serves every kind of statistic; the prior's,
the sensors' and the house's series are defined on top of it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
import logging
import math
import re
from typing import Final, cast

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
from homeassistant.components.recorder.tasks import SynchronizeTask
from homeassistant.const import UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.util.hass_dict import HassKey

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
# A slow machine's pace, for the time allowed to a large write.
RECORDER_ROWS_PER_SECOND: Final = 500.0
# A wait that was given up on, until the recorder gets round to it.
_UNANSWERED: HassKey[asyncio.Future[None]] = HassKey(f"{DOMAIN}_recorder_wait")


async def async_recorder_settled(hass: HomeAssistant, rows: int = 0) -> bool:
    """Wait for the recorder to commit what's queued, for a bounded time.

    The wait only ends when the recorder thread handles it, so a stopped or
    dead recorder would hang the caller for good: skip it while stopping or
    when the thread isn't running, and give up after
    ``RECORDER_WAIT_SECONDS`` (#893). Until the recorder answers a wait that
    was given up on, later ones don't wait at all, so an analysis pays once.

    The recorder's own ``async_block_till_done`` won't do: it returns at once
    while the last task in the queue is still running.

    Args:
        hass: Home Assistant.
        rows: Rows just queued. A large seed or move takes a slow machine
            minutes, so it gets longer.

    Returns:
        Whether it did.
    """
    timeout = RECORDER_WAIT_SECONDS + rows / RECORDER_ROWS_PER_SECOND
    if hass.is_stopping:
        return False
    instance = get_instance(hass)
    if not instance.is_alive():
        return False
    earlier = hass.data.get(_UNANSWERED)
    if earlier is not None and not earlier.done():
        return False
    done: asyncio.Future[None] = hass.loop.create_future()
    instance.queue_task(SynchronizeTask(done))
    try:
        async with asyncio.timeout(timeout):
            await asyncio.shield(done)
    except TimeoutError:
        hass.data[_UNANSWERED] = done
        _LOGGER.warning(
            "The recorder didn't settle within %.0f s; reading without the latest hour",
            timeout,
        )
        return False
    return True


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


def _queue_rows(hass: HomeAssistant, spec: Series, rows: list[StatisticData]) -> None:
    """Queue rows for the recorder; a row already there is replaced."""
    if rows:
        async_add_external_statistics(hass, spec.metadata, rows)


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
            written; a key missing from an hour gets no row for it.
        last_sums: Each series' running sum before these hours.
        skip_zero: Leave out rows whose value is zero. Reads count a
            missing hour as zero, so sparse series stay small.

    Returns:
        The running sums after these hours.
    """
    sums = {key: float(last_sums.get(key, 0.0)) for key in series}
    rows: dict[K, list[StatisticData]] = {key: [] for key in series}
    for start in sorted(hours):
        for key, value in hours[start].items():
            if key not in series or (skip_zero and value == 0):
                continue
            sums[key] += value
            rows[key].append(
                StatisticData(start=start, state=float(value), sum=sums[key])
            )
    for key, spec in series.items():
        _queue_rows(hass, spec, rows[key])
    return sums


async def async_read_series[K](
    hass: HomeAssistant, series: Mapping[K, Series], start: datetime
) -> dict[datetime, dict[K, float]]:
    """Each hour's value of every series since ``start``, by key.

    The value is the row's ``state``, not the ``change`` in its running sum:
    the two agree until rows are lost (cleared in Developer tools, say), and
    then ``change`` puts the whole old sum in the first hour after them.
    """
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
        {"state"},
    )
    values: dict[datetime, dict[K, float]] = {}
    for stat_id, rows in result.items():
        key = keys[stat_id]
        for row in rows:
            state = row.get("state")
            started = row.get("start")
            if state is None or started is None:
                continue
            bucket = datetime.fromtimestamp(started, tz=UTC)
            values.setdefault(bucket, {})[key] = float(state)
    return values


# --- Hours on their way to the recorder ---

# Completed hours kept until the recorder holds them. The analysis checks
# hourly, so this is only reached when the recorder keeps failing.
MAX_PENDING_HOURS: Final = 48

# A series' newest rows, oldest first: hour -> (its value, the running sum).
Rows = dict[datetime, tuple[float, float]]
# Rows read back per series: enough for an hourly check, and enough when
# rows from a wrong clock, or hours without an analysis, are in the way.
_FEW_ROWS: Final = 3
_MANY_ROWS: Final = 1000


def _newest_rows(hass: HomeAssistant, statistic_id: str, reach: datetime) -> Rows:
    """The newest rows, back to one before ``reach`` (recorder's executor)."""
    rows: Rows = {}
    for count in (_FEW_ROWS, _MANY_ROWS):
        found = get_last_statistics(hass, count, statistic_id, False, {"state", "sum"})
        rows = {
            datetime.fromtimestamp(started, tz=UTC): (
                float(row.get("state") or 0.0),
                float(row.get("sum") or 0.0),
            )
            for row in reversed(found.get(statistic_id) or [])
            if (started := row.get("start")) is not None
        }
        if len(rows) < count or min(rows) < reach:
            break
    return rows


def fuller[K](
    held: Mapping[K, float], counted: Mapping[K, float], measure: Callable[[K], K]
) -> dict[K, float]:
    """One hour's values, from the recorder or as counted: whichever has more.

    The recorder has less when a clock that was ahead had an hour written
    part way through it. ``measure`` names the value that tells which has
    more: samples for a numeric sensor, whose sum can go down as it goes on.
    All that share a measure come from the same record.
    """
    return {
        key: held.get(key, 0.0)
        if held.get(measure(key), 0.0) > counted.get(measure(key), 0.0)
        else value
        for key, value in counted.items()
    }


def _rows_due[K](
    found: Mapping[K, Rows],
    hours: Mapping[datetime, Mapping[K, float]],
    measure: Callable[[K], K],
    *,
    skip_zero: bool,
) -> dict[K, Rows]:
    """The rows the recorder lacks, or holds wrongly, for these hours.

    A row is wrong when less was counted into it (:func:`fuller`), or when
    its sum doesn't follow from the row before it (rows were cleared, or a
    wrong clock wrote it early).
    """
    held = {key: dict(rows) for key, rows in found.items()}
    due: dict[K, Rows] = {}
    for hour in sorted(hours):
        there = {key: rows[hour][0] for key, rows in held.items() if hour in rows}
        for key, value in fuller(there, hours[hour], measure).items():
            rows = held.setdefault(key, {})
            before = max((h for h in rows if h < hour), default=None)
            base = rows[before][1] if before is not None else 0.0
            if (row := rows.get(hour)) is not None:
                if math.isclose(row[0], value, rel_tol=1e-9) and math.isclose(
                    row[1], base + value, rel_tol=1e-9, abs_tol=0.01
                ):
                    continue
            elif skip_zero and value == 0:
                continue
            rows[hour] = due.setdefault(key, {})[hour] = (value, base + value)
    return due


@dataclass
class HourBook[K, T]:
    """One set of series' completed hours, kept until the recorder has them.

    An hour is sent as soon as it completes (:meth:`send`), and stays in
    ``pending`` until the hourly analysis has seen its rows in the recorder
    (:meth:`async_flush`), so a failed write is made again and an hour still
    waiting at a restart isn't lost. The rows themselves are checked every
    time: nothing here is trusted over what the recorder holds.
    """

    # Running sums and last hour written; ``None`` until read back.
    sums: dict[K, float] | None = None
    last_written: datetime | None = None
    pending: dict[datetime, T] = field(default_factory=dict)
    # Statistic id -> the newest row seen (a timestamp), to tell a series
    # that lost its rows from one that never had any. ``None`` from a Store
    # saved before this was kept.
    known: dict[str, float] | None = None
    # Whether the history before AOD's own counting has been written.
    seeded: bool = False
    # While a seed is on its way (not saved): each series' last row in it,
    # as its hour and the running sum.
    awaited: dict[K, tuple[datetime, float]] | None = None

    @property
    def ready(self) -> bool:
        """Whether completed hours can go straight to the recorder."""
        return self.seeded and self.sums is not None

    @property
    def waiting(self) -> int:
        """How many completed hours haven't been sent."""
        last = self.last_written
        return sum(last is None or hour > last for hour in self.pending)

    def measure(self, key: K) -> K:
        """The series that tells how much was counted into another's hour."""
        return key

    def hold(self, done: Mapping[datetime, T], merge: Callable[[T, T], T]) -> None:
        """Keep completed hours; one counted in two parts is put together."""
        for hour, totals in done.items():
            earlier = self.pending.get(hour)
            self.pending[hour] = totals if earlier is None else merge(earlier, totals)
        for hour in sorted(self.pending)[:-MAX_PENDING_HOURS]:
            del self.pending[hour]

    def _completed(
        self, values: Callable[[T], dict[K, float]], in_progress: datetime | None
    ) -> dict[datetime, dict[K, float]]:
        """The pending hours' values, less any the clock went back to."""
        return {
            hour: values(totals)
            for hour, totals in self.pending.items()
            if in_progress is None or hour < in_progress
        }

    def send(
        self,
        hass: HomeAssistant,
        series: Mapping[K, Series],
        values: Callable[[T], dict[K, float]],
        in_progress: datetime | None,
        *,
        skip_zero: bool = False,
    ) -> None:
        """Queue the hours later than the last one written."""
        last = self.last_written
        new = {
            hour: row
            for hour, row in self._completed(values, in_progress).items()
            if last is None or hour > last
        }
        if new:
            sums = self.sums or {}
            self.sums = {
                **sums,
                **write_series(hass, series, new, sums, skip_zero=skip_zero),
            }
            self.last_written = max(new)

    async def async_read_back(
        self, hass: HomeAssistant, series: Mapping[K, Series], written: int = 0
    ) -> dict[K, Rows] | None:
        """The newest rows of each series that has any.

        ``None`` if the recorder can't say (stopping, dead or far behind):
        what is queued, a clear above all, may not have been done yet.
        """
        if not await async_recorder_settled(hass, written):
            return None
        oldest = min(self.pending, default=datetime.max.replace(tzinfo=UTC))
        known = self.known or {}

        def read() -> dict[K, Rows]:
            found: dict[K, Rows] = {}
            for key, spec in series.items():
                reach = oldest
                if (seen := known.get(spec.statistic_id)) is not None:
                    reach = min(reach, datetime.fromtimestamp(seen + 1, tz=UTC))
                if rows := _newest_rows(hass, spec.statistic_id, reach):
                    found[key] = rows
            return found

        return await get_instance(hass).async_add_executor_job(read)

    def lost(self, series: Mapping[K, Series], found: Mapping[K, Rows]) -> set[K]:
        """The series whose rows were there at the last check, and aren't now."""
        return {
            key
            for key, spec in series.items()
            if (seen := (self.known or {}).get(spec.statistic_id)) is not None
            and (
                not (rows := found.get(key))
                or (len(rows) < _MANY_ROWS and min(rows).timestamp() > seen)
            )
        }

    def never_seeded(self, found: Mapping[K, Rows]) -> bool:
        """Whether there are no rows, and that isn't known to be right.

        An area that was seeded and had no history has none either; that
        was seen at the time (``known`` is empty), so it isn't seeded again.
        """
        return not found and (not self.seeded or self.known != {})

    async def async_flush(
        self,
        hass: HomeAssistant,
        series: Mapping[K, Series],
        found: Mapping[K, Rows],
        values: Callable[[T], dict[K, float]],
        in_progress: datetime | None,
        *,
        skip_zero: bool = False,
    ) -> None:
        """Write what the recorder lacks, and let go of what it holds.

        Args:
            hass: Home Assistant.
            series: The series, by key.
            found: What :meth:`async_read_back` found in them.
            values: An hour's totals as each series' value.
            in_progress: The hour being counted; later ones aren't complete.
            skip_zero: As for :func:`write_series`.
        """

        def due() -> dict[K, Rows]:
            hours = self._completed(values, in_progress)
            return _rows_due(found, hours, self.measure, skip_zero=skip_zero)

        if missing := due():
            for key, rows in missing.items():
                if key in series:
                    _queue_rows(
                        hass,
                        series[key],
                        [
                            StatisticData(start=hour, state=state, sum=total)
                            for hour, (state, total) in rows.items()
                        ],
                    )
            again = await self.async_read_back(hass, series)
            if again is None:
                return
            found = again
            missing = due()
        late = {hour for rows in missing.values() for hour in rows}
        self.pending = {
            hour: totals
            for hour, totals in self.pending.items()
            if hour in late or not (in_progress is None or hour < in_progress)
        }
        self._adopt(series, found)

    def _adopt(self, series: Mapping[K, Series], found: Mapping[K, Rows]) -> None:
        """Carry on from the rows found, or from nothing where there are none."""
        self.sums = {
            **{k: total for k, total in (self.sums or {}).items() if k not in series},
            **{key: rows[max(rows)][1] for key, rows in found.items()},
        }
        # Later than the hour in progress when a clock was ahead: hours then
        # wait for the analysis, which writes them among the rows there.
        self.last_written = max((max(rows) for rows in found.values()), default=None)
        self.known = {
            **(self.known or {}),
            **{
                series[key].statistic_id: max(rows).timestamp()
                for key, rows in found.items()
            },
        }

    async def async_replace(
        self,
        hass: HomeAssistant,
        series: Mapping[K, Series],
        hours: Mapping[datetime, Mapping[K, float]],
        *,
        skip_zero: bool = False,
    ) -> bool:
        """Write a seed in place of whatever the series hold.

        Returns:
            Whether it was then seen to be there. If the recorder is only
            slow, :meth:`landed` finds it at a later analysis.
        """
        ids = {spec.statistic_id for spec in series.values()}
        clear_series(hass, ids)
        self.known = {k: v for k, v in (self.known or {}).items() if k not in ids}
        self.sums = {k: v for k, v in (self.sums or {}).items() if k not in series}
        sums = write_series(hass, series, hours, {}, skip_zero=skip_zero)
        self.awaited = {
            key: (hour, sums[key])
            for hour in sorted(hours)
            for key, value in hours[hour].items()
            if key in series and not (skip_zero and value == 0)
        }
        written = sum(len(values) for values in hours.values())
        found = await self.async_read_back(hass, series, written)
        return found is not None and self.landed(series, found)

    async def async_fill_in(
        self,
        hass: HomeAssistant,
        key: K,
        spec: Series,
        hours: Mapping[datetime, float],
    ) -> None:
        """Add hours from before a series' first row, keeping its own rows.

        The rows are written again whole, in one go, so their sums still add
        up; nothing is cleared, so nothing can be lost.
        """
        rows = await get_instance(hass).async_add_executor_job(
            _newest_rows, hass, spec.statistic_id, datetime.fromtimestamp(0, tz=UTC)
        )
        first = min(rows, default=None)
        held = {hour: value for hour, (value, _sum) in rows.items()}
        earlier = {
            hour: value
            for hour, value in hours.items()
            if (first is None or hour <= first) and value > held.get(hour, 0.0)
        }
        # That many rows go back further than any seed.
        if earlier and len(rows) < _MANY_ROWS:
            every = {hour: {key: value} for hour, value in (held | earlier).items()}
            self.sums = {
                **(self.sums or {}),
                **write_series(hass, {key: spec}, every, {}),
            }

    def landed(self, series: Mapping[K, Series], found: Mapping[K, Rows]) -> bool:
        """Whether the seed last written is there, up to its last rows."""
        if self.awaited is None:
            return False
        for key, (hour, total) in self.awaited.items():
            rows = found.get(key, {})
            if key in series and not (
                hour == max(rows, default=None)
                and math.isclose(rows[hour][1], total, abs_tol=0.01)
            ):
                return False
        last = self.last_written
        self._adopt(
            {k: s for k, s in series.items() if k in self.awaited},
            {k: r for k, r in found.items() if k in self.awaited},
        )
        self.last_written = max(
            (h for h in (last, self.last_written) if h), default=None
        )
        self.awaited = None
        return True

    def saved(self, encode: Callable[[T], object]) -> dict[str, object]:
        """The hours waiting and the rows seen, for a JSON Store."""
        return {
            "pending": {h.isoformat(): encode(t) for h, t in self.pending.items()},
            **({"known": self.known} if self.known is not None else {}),
        }

    def restore(
        self,
        data: Mapping[str, object],
        decode: Callable[[Mapping[str, object]], T],
    ) -> None:
        """Take back what :meth:`saved` gave, leaving out anything malformed."""
        pending, known = data.get("pending"), data.get("known")
        if isinstance(pending, dict):
            for raw, totals in cast(dict[object, object], pending).items():
                try:
                    hour = datetime.fromisoformat(str(raw)).astimezone(UTC)
                except ValueError, OverflowError:
                    continue
                if isinstance(totals, dict):
                    self.pending[hour] = decode(cast(dict[str, object], totals))
        if isinstance(known, dict):
            self.known = {
                str(k): float(v)
                for k, v in cast(dict[object, object], known).items()
                if isinstance(v, int | float) and math.isfinite(v)
            }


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
    written = 0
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
            written += len(data)
    if imported:
        _ = await async_recorder_settled(hass, written)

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


def prior_values(totals: HourTotals) -> dict[str, float]:
    """An hour's prior totals, by kind."""
    return dict(zip(KINDS, totals, strict=True))


async def async_read_hours(
    hass: HomeAssistant, area_id: str, start: datetime
) -> HourlyTotals:
    """Each completed hour's prior totals since ``start``."""
    values = await async_read_series(hass, prior_series(area_id, area_id), start)
    return {
        bucket: HourTotals(*(kinds.get(kind, 0.0) for kind in KINDS))
        for bucket, kinds in values.items()
    }


def clear(hass: HomeAssistant, area_id: str) -> None:
    """Queue deleting an area's prior statistics."""
    clear_series(hass, (statistic_id(area_id, kind) for kind in KINDS))
