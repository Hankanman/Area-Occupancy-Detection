"""The prior's statistics, live: accumulate, write, seed and read (#500).

Each area keeps an :class:`HourAccumulator` for the hour in progress, fed
every tick. Completed hours go to Home Assistant's long-term statistics
(:mod:`.statistics_store`), and the hourly analysis reads the learning
window back to compute the prior (:func:`priors_from_hours`).

Statistics start from the database: the first analysis after the upgrade
replays the database's occupied and observed time over the learning window
into them, so the prior read from statistics equals the database's at that
moment, and live accumulation carries on from there.

Until an area's statistics are ready (the running sums read back from the
recorder, and the area seeded), completed hours wait in memory; the seed
replaces them, since the database holds the same hours.

Only the hour in progress is kept in a JSON Store; everything else lives in
the recorder, which is also where the running sums are read back from, so a
Store saved a little behind the recorder can't make a sum go backwards.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
from typing import Any, Final, cast

from homeassistant.components.recorder import get_instance
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from ..const import DEFAULT_LOOKBACK_DAYS, DOMAIN
from . import statistics_store
from .analysis import observed_coverage
from .occupancy_statistics import (
    HourAccumulator,
    HourlyTotals,
    PriorsFromHours,
    hour_start,
    hourly_totals,
    priors_from_hours,
)

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.prior_statistics"
# Completed hours kept while an area's statistics aren't ready. The first
# analysis runs within minutes of startup, so this is only reached when
# the recorder keeps failing; the seed (or the next restart) fills the gap
# from the database.
MAX_PENDING_HOURS: Final = 48

Span = tuple[datetime, datetime]


def recorder_ready(hass: HomeAssistant) -> bool:
    """Whether the recorder is loaded, so statistics can be read and written."""
    return "recorder" in hass.config.components


@dataclass
class AreaSeries:
    """One area's statistics state."""

    accumulator: HourAccumulator = field(default_factory=HourAccumulator)
    # Set once the database history has been replayed into statistics.
    seeded: bool = False
    # Running sums and last hour written, read back from the recorder;
    # ``None`` until then.
    sums: dict[str, float] | None = None
    last_written: datetime | None = None
    pending: HourlyTotals = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        """Whether completed hours can go straight to the recorder."""
        return self.seeded and self.sums is not None


@dataclass(frozen=True)
class SeedSpans:
    """What the database knows about an area, for the one-off replay."""

    occupied: Sequence[Span]
    observed: Sequence[Span]
    away: Sequence[Span]


SpanLoader = Callable[[datetime], Awaitable[SeedSpans]]


class PriorStatistics:
    """Every area's prior statistics, for one config entry."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Set up the Store; nothing is read until :meth:`async_load`."""
        self.hass: HomeAssistant = hass
        self._store: Store[dict[str, dict[str, Any]]] = Store(
            hass, STORE_VERSION, f"{STORE_KEY_PREFIX}.{entry_id}"
        )
        self._series: dict[str, AreaSeries] = {}

    def series(self, area_name: str) -> AreaSeries | None:
        """An area's state, if it has any."""
        return self._series.get(area_name)

    async def async_load(self, area_names: Sequence[str]) -> None:
        """Restore the hours in progress and seeded flags for known areas."""
        stored = await self._store.async_load() or {}
        for name in area_names:
            data = stored.get(name)
            if not isinstance(data, dict):
                continue
            accumulator = data.get("accumulator")
            self._series[name] = AreaSeries(
                accumulator=HourAccumulator.from_dict(cast(dict[str, Any], accumulator))
                if isinstance(accumulator, dict)
                else HourAccumulator(),
                seeded=data.get("seeded") is True,
            )

    async def async_save(self) -> None:
        """Save the hours in progress and seeded flags."""
        await self._store.async_save(
            {
                name: {
                    "accumulator": series.accumulator.to_dict(),
                    "seeded": series.seeded,
                }
                for name, series in self._series.items()
            }
        )

    def observe(
        self,
        area_name: str,
        stat_key: str,
        now: datetime,
        *,
        occupied: bool,
        observed: bool,
        max_gap_seconds: float,
    ) -> None:
        """Record one tick, writing (or holding) any hour it completed."""
        series = self._series.setdefault(area_name, AreaSeries())
        done = series.accumulator.observe(
            now, occupied=occupied, observed=observed, max_gap_seconds=max_gap_seconds
        )
        if not done:
            return
        if series.ready and recorder_ready(self.hass):
            self._write(series, stat_key, area_name, done)
            return
        series.pending.update(done)
        for hour in sorted(series.pending)[:-MAX_PENDING_HOURS]:
            del series.pending[hour]

    def _write(
        self, series: AreaSeries, stat_key: str, area_name: str, hours: HourlyTotals
    ) -> None:
        """Queue hours later than the last one written."""
        last = series.last_written
        new = {h: v for h, v in hours.items() if last is None or h > last}
        if not new:
            return
        series.sums = statistics_store.write_hours(
            self.hass, stat_key, area_name, new, series.sums or {}
        )
        series.last_written = max(new)

    async def async_prepare(
        self,
        area_name: str,
        stat_key: str,
        now: datetime,
        load_spans: SpanLoader,
    ) -> None:
        """Make an area's statistics ready: read the sums, seed once, flush.

        Args:
            area_name: The area.
            stat_key: The area's statistics key (its area id).
            now: The time of the analysis.
            load_spans: An awaitable factory returning :class:`SeedSpans`
                for a window start, only called when the area needs seeding.
        """
        if not recorder_ready(self.hass):
            return
        series = self._series.setdefault(area_name, AreaSeries())
        if series.sums is None:
            (
                series.last_written,
                series.sums,
            ) = await statistics_store.async_last_written(self.hass, stat_key)
            if series.last_written is not None:
                # Statistics exist, so the area was seeded, even if the
                # Store that said so was lost.
                series.seeded = True
        if not series.seeded:
            await self._async_seed(series, area_name, stat_key, now, load_spans)
            return
        if series.pending:
            self._write(series, stat_key, area_name, series.pending)
            series.pending = {}

    async def _async_seed(
        self,
        series: AreaSeries,
        area_name: str,
        stat_key: str,
        now: datetime,
        load_spans: SpanLoader,
    ) -> None:
        """Replay the database's history into statistics, once."""

        current_hour = hour_start(now)
        start = hour_start(now - timedelta(days=DEFAULT_LOOKBACK_DAYS))
        spans: SeedSpans = await load_spans(start)
        if self._series.get(area_name) is not series:
            # The area was removed or purged while the spans loaded.
            return
        coverage, occupied = observed_coverage(
            list(spans.observed), list(spans.occupied), start, now, spans.away
        )
        hours = hourly_totals(occupied, coverage)
        current = hours.pop(current_hour, (0.0, 0.0))
        completed = {h: v for h, v in hours.items() if h < current_hour}
        series.sums = statistics_store.write_hours(
            self.hass, stat_key, area_name, completed, series.sums or {}
        )
        if completed:
            series.last_written = max(completed)
        # The hour in progress continues from the database's view of it.
        accumulator = series.accumulator
        accumulator.hour = current_hour
        accumulator.occupied, accumulator.observed = current
        series.pending = {}
        series.seeded = True
        await get_instance(self.hass).async_block_till_done()
        _LOGGER.info(
            "Prior statistics for area %s seeded from the database: %d hours",
            area_name,
            len(completed),
        )

    async def async_priors(
        self, area_name: str, stat_key: str, now: datetime, days: int
    ) -> PriorsFromHours | None:
        """The area's priors from statistics, or ``None`` if not ready."""
        series = self._series.get(area_name)
        if series is None or not series.ready or not recorder_ready(self.hass):
            return None
        window_start = now - timedelta(days=days)
        # Before the await: an hour rolling over meanwhile would otherwise
        # hand over totals from after ``now``.
        current = series.accumulator.current
        hours = await statistics_store.async_read_hours(
            self.hass, stat_key, hour_start(window_start)
        )
        return priors_from_hours(hours, window_start, now, current)

    def remove(self, area_name: str, stat_key: str) -> None:
        """Forget an area and delete its statistics (the area was removed)."""
        _ = self._series.pop(area_name, None)
        if recorder_ready(self.hass):
            statistics_store.clear(self.hass, stat_key)
