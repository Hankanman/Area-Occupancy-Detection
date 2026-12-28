"""Every area's accuracy (#499): its recent ticks, latest score and daily tallies.

The scoring itself is in ``metrics``. This keeps the rolling ticks the hourly
analysis scores, the snapshot it makes of them and the daily tallies, and owns
the Store the tallies are saved in.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, cast, override

from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import (
    ACCURACY_HISTORY_DAYS,
    ACCURACY_STORE_KEY_PREFIX,
    ACCURACY_STORE_VERSION,
    ACCURACY_SUMMARY_DAYS,
    ACCURACY_TICK_BUFFER_MAXLEN,
    MAX_TICK_GAP_SECONDS,
)
from ..time_utils import to_utc
from .metrics import AccuracyMetrics, AccuracyTally, TickSample, pool_days
from .occupancy_statistics import clock_went_back

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator


class AccuracyStore(Store[dict[str, dict[str, Any]]]):
    """Store for the daily accuracy tallies.

    v1 kept one rates snapshot a day. Rates can't be pooled into a longer
    figure, so the upgrade drops them and starts the tallies afresh; the
    hook must exist, or ``Store.async_load`` raises on the version change.
    """

    @override
    async def _async_migrate_func(
        self,
        old_major_version: int,
        old_minor_version: int,
        old_data: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        return {}


class AreaAccuracy:
    """The accuracy of every area of one config entry."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with no history; ``async_restore`` reads the Store."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        # Rolling ticks, scored hourly against motion-confirmed ground truth.
        # maxlen bounds memory to ~24h at the 10s decay cadence. Nothing here
        # feeds back into probability or thresholds.
        self._ticks: dict[str, deque[TickSample]] = {}
        self._metrics: dict[str, AccuracyMetrics] = {}
        # The seconds behind the score, one tally per local day, persisted
        # so a month's accuracy survives restarts (the tick window is
        # memory-only), and how far each area's ticks have been tallied.
        self._days: dict[str, dict[str, AccuracyTally]] = {}
        self._scored_until: dict[str, datetime] = {}
        self._store: Store[dict[str, dict[str, Any]]] = AccuracyStore(
            coordinator.hass,
            ACCURACY_STORE_VERSION,
            f"{ACCURACY_STORE_KEY_PREFIX}.{coordinator.entry_id}",
        )

    async def async_restore(self, names_then: Mapping[str, str]) -> None:
        """Restore the known areas' daily tallies."""
        stored_accuracy = self._coordinator.by_area_name(
            await self._store.async_load(), names_then
        )
        for area_name in self._coordinator.areas:
            stored = cast("object", stored_accuracy.get(area_name))
            if not isinstance(stored, dict):
                continue
            stored = cast("dict[str, Any]", stored)
            days = stored.get("days")
            if isinstance(days, dict):
                self._days[area_name] = {
                    day: AccuracyTally.from_dict(cast("dict[str, Any]", tally))
                    for day, tally in cast("dict[str, Any]", days).items()
                    if isinstance(tally, dict)
                }
            scored_until = dt_util.parse_datetime(str(stored.get("scored_until") or ""))
            if scored_until is not None:
                # Never later than now: a clock that was ahead (#1208).
                self._scored_until[area_name] = min(
                    to_utc(scored_until), dt_util.utcnow()
                )

    async def async_save(self) -> None:
        """Persist the daily accuracy tallies via the HA storage helper."""
        if not self._coordinator.can_save:
            return
        await self._store.async_save(
            self._coordinator.by_area_id(
                {
                    area_name: {
                        "scored_until": (
                            scored.isoformat()
                            if (scored := self._scored_until.get(area_name))
                            else None
                        ),
                        "days": {day: tally.to_dict() for day, tally in days.items()},
                    }
                    for area_name, days in self._days.items()
                }
            )
        )

    def forget(self, area_name: str) -> None:
        """Drop the area's ticks, score and history (a learning reset, #1208)."""
        _ = self._ticks.pop(area_name, None)
        _ = self._metrics.pop(area_name, None)
        _ = self._days.pop(area_name, None)
        _ = self._scored_until.pop(area_name, None)

    def record(self, area_name: str, sample: TickSample) -> None:
        """Keep one tick for the hourly analysis to score."""
        ticks = self._ticks.setdefault(
            area_name, deque(maxlen=ACCURACY_TICK_BUFFER_MAXLEN)
        )
        now = sample.timestamp
        # After the clock is set back (#1208), drop the ticks stamped with
        # times still to come and tally from the new time.
        if ticks and clock_went_back(
            now, ticks[-1].timestamp, None, MAX_TICK_GAP_SECONDS
        ):
            ticks.clear()
        scored_until = self._scored_until.get(area_name)
        if clock_went_back(now, scored_until, None, MAX_TICK_GAP_SECONDS):
            self._scored_until[area_name] = now
        ticks.append(sample)

    def samples_for(self, area_name: str) -> list[TickSample]:
        """Return the rolling tick observations for an area, oldest first."""
        return list(self._ticks.get(area_name, ()))

    def metrics_for(self, area_name: str) -> AccuracyMetrics | None:
        """Return the most recent shadow accuracy snapshot for an area.

        ``None`` until the hourly analysis pipeline has scored the area
        at least once (or when the area has no tick history yet).
        """
        return self._metrics.get(area_name)

    def set_metrics(self, area_name: str, metrics: AccuracyMetrics) -> None:
        """Cache an area's shadow accuracy snapshot (analysis pipeline)."""
        self._metrics[area_name] = metrics

    def scored_until(self, area_name: str) -> datetime | None:
        """The last tick an area's daily tallies already cover, if any."""
        return self._scored_until.get(area_name)

    def add_tallies(
        self,
        area_name: str,
        tallies: dict[str, AccuracyTally],
        scored_until: datetime,
    ) -> None:
        """Fold newly scored ticks into an area's daily tallies.

        Args:
            area_name: The area.
            tallies: The new ticks' tallies, keyed by local date.
            scored_until: The tick they run up to, where the next batch
                starts.
        """
        days = self._days.setdefault(area_name, {})
        for day, tally in tallies.items():
            days.setdefault(day, AccuracyTally()).add(tally)
        for day in sorted(days)[:-ACCURACY_HISTORY_DAYS]:
            del days[day]
        self._scored_until[area_name] = scored_until

    def days_for(self, area_name: str) -> dict[str, AccuracyTally]:
        """Return an area's daily accuracy tallies, keyed by local date."""
        return dict(sorted(self._days.get(area_name, {}).items()))

    def recent(self, area_name: str) -> tuple[list[str], AccuracyTally]:
        """The last month's days with a tally, and their seconds pooled."""
        first = dt_util.now().date() - timedelta(days=ACCURACY_SUMMARY_DAYS - 1)
        return pool_days(self.days_for(area_name), first.isoformat())
