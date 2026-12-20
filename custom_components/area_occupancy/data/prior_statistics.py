"""The prior's statistics, live: accumulate, write, seed and read (#500).

Each area keeps an :class:`HourAccumulator` for the hour in progress, fed
every tick. Completed hours go to Home Assistant's long-term statistics
(:mod:`.statistics_store`), and the hourly analysis reads the learning
window back to compute the prior (:func:`priors_from_hours`).

Statistics start from a seed: the first analysis asks the caller's seed for
the history so far (computed in a throwaway database by
:mod:`..database_seed`, from a copy of the old database on the upgrade or
from the recorder otherwise), so the prior read from statistics equals the
database's at that moment, and live accumulation carries on from there.
This module never reads a database itself.

Until an area's statistics are ready (the running sums read back from the
recorder, and the area seeded), completed hours wait in memory; the seed
replaces them, since it holds the same hours.

The zones ("All Areas" and each floor, #557) use the same class, keyed by
zone, with their own Store.

Only the hour in progress is kept in a JSON Store; everything else lives in
the recorder, which is also where the running sums are read back from, so a
Store saved a little behind the recorder can't make a sum go backwards.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
from typing import Any, Final, cast

from homeassistant.components.recorder import get_instance
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from ..const import DOMAIN
from . import statistics_store
from .occupancy_statistics import (
    HourAccumulator,
    HourlyTotals,
    HourTotals,
    PriorsFromHours,
    hour_start,
    priors_from_hours,
)

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.prior_statistics"
ZONE_STORE_KEY_PREFIX: Final = f"{DOMAIN}.zone_statistics"
# Completed hours kept while an area's statistics aren't ready. The first
# analysis runs within minutes of startup, so this is only reached when
# the recorder keeps failing; the seed (or the next restart) fills the gap
# from the database.
MAX_PENDING_HOURS: Final = 48

# Given now: the completed hours so far, and the hour in progress.
PriorSeed = Callable[[datetime], Awaitable[tuple[HourlyTotals, HourTotals]]]


def zone_statistics_keys(
    zone_keys: Collection[str], area_keys: Collection[str]
) -> dict[str, str]:
    """The statistics key of each zone's series (All Areas, the floors).

    Statistic ids allow only ``[a-z0-9_]``, so no prefix keeps a zone apart
    from every possible area id: a room named "Zone All Areas" has the id
    ``zone_all_areas``. A zone whose key an area already uses steps aside
    (``_zone`` is added until it is free), so the two never write one
    series.

    The zones are keyed together, so a zone stepping aside can't land on
    another zone's key either (#917): floors ``upper`` and ``upper_zone``
    beside an area ``zone_floor_upper``. A zone whose own key is free keeps
    it; the ones stepping aside go after, in order.

    Args:
        zone_keys: The zones (``all_areas``, ``floor_<id>``).
        area_keys: Every configured area's statistics key.
    """
    natural = {zone: f"zone_{zone}" for zone in zone_keys}
    keys = {zone: key for zone, key in natural.items() if key not in area_keys}
    taken = set(area_keys) | set(keys.values())
    for zone in sorted(set(natural) - set(keys)):
        key = natural[zone]
        while key in taken:
            key = f"{key}_zone"
        keys[zone] = key
        taken.add(key)
    return keys


def zone_statistics_key(
    zone_key: str, area_keys: Collection[str], zone_keys: Collection[str] = ()
) -> str:
    """One zone's statistics key, among ``zone_keys`` (see :func:`zone_statistics_keys`)."""
    return zone_statistics_keys({*zone_keys, zone_key}, area_keys)[zone_key]


#: Saved with a statistics Store keyed by each area's statistics key. Area ids
#: never start with "_", so it can't be an area's.
KEYED_MARKER: Final = "_keyed_by"
KEYED_BY_STATISTICS_KEY: Final = "statistics_key"


def keyed_store_data(entries: Mapping[str, Any]) -> dict[str, Any]:
    """A statistics Store's data, marked as keyed by statistics key (#917)."""
    return {**entries, KEYED_MARKER: KEYED_BY_STATISTICS_KEY}


def stored_by_area(
    stored: Mapping[str, Any], area_keys: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """Each known area's saved entry from a statistics Store, by area name.

    Since #892 the Stores are keyed by each area's statistics key (its area
    id); before, by its name. Each Store holds one or the other, never both,
    so reading it one way throughout keeps an area from taking another's
    entry where one's name is the other's key (#917): ``{"den": "office",
    "Study": "den"}`` with a Store saved by name. Marked Stores (saved since
    then) are keyed. An unmarked one is by name when every entry is an area's
    name and some isn't any area's key; otherwise it is keyed.

    Args:
        stored: The Store's data.
        area_keys: Each area's name to its statistics key.
    """
    entries: dict[str, dict[str, Any]] = {
        k: cast(dict[str, Any], v) for k, v in stored.items() if isinstance(v, dict)
    }
    by_name = (
        stored.get(KEYED_MARKER) != KEYED_BY_STATISTICS_KEY
        and bool(entries)
        and set(entries) <= set(area_keys)
        and not set(entries) <= set(area_keys.values())
    )
    return {
        name: entries[lookup]
        for name, key in area_keys.items()
        if (lookup := name if by_name else key) in entries
    }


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


class PriorStatistics:
    """Every area's prior statistics, for one config entry."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry_id: str,
        store_key_prefix: str = STORE_KEY_PREFIX,
    ) -> None:
        """Set up the Store; nothing is read until :meth:`async_load`.

        Args:
            hass: Home Assistant.
            entry_id: The config entry.
            store_key_prefix: The Store's key; the zones (All Areas and
                floors) keep theirs apart from the rooms'.
        """
        self.hass: HomeAssistant = hass
        self._store: Store[dict[str, dict[str, Any]]] = Store(
            hass, STORE_VERSION, f"{store_key_prefix}.{entry_id}"
        )
        self._series: dict[str, AreaSeries] = {}
        # Each area's statistics key (its area id), which the Store is keyed
        # by so a rename keeps the hour in progress (#892).
        self._keys: dict[str, str] = {}

    def series(self, area_name: str) -> AreaSeries | None:
        """An area's state, if it has any."""
        return self._series.get(area_name)

    async def async_load(self, area_keys: Mapping[str, str]) -> None:
        """Restore the hours in progress and seeded flags for known areas.

        Args:
            area_keys: Each area's name to its statistics key, which the
                Store is keyed by (#892). An entry saved under the area's
                name, before that, is read once and saved under the key.
        """
        stored = await self._store.async_load() or {}
        self._keys.update(area_keys)
        for name, data in stored_by_area(stored, area_keys).items():
            accumulator = data.get("accumulator")
            restored = (
                HourAccumulator.from_dict(cast(dict[str, Any], accumulator))
                if isinstance(accumulator, dict)
                else HourAccumulator()
            )
            # Downtime isn't observed time: the first tick after a restart
            # sets the state and credits nothing (#891).
            restored.last_tick = None
            self._series[name] = AreaSeries(
                accumulator=restored, seeded=data.get("seeded") is True
            )

    async def async_save(self) -> None:
        """Save the hours in progress and seeded flags."""
        await self._store.async_save(
            keyed_store_data(
                {
                    self._keys.get(name, name): {
                        "accumulator": series.accumulator.to_dict(),
                        "seeded": series.seeded,
                    }
                    for name, series in self._series.items()
                }
            )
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
        self._keys[area_name] = stat_key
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
        seed: PriorSeed,
    ) -> None:
        """Make an area's statistics ready: read the sums, seed once, flush.

        Args:
            area_name: The area.
            stat_key: The area's statistics key (its area id).
            now: The time of the analysis.
            seed: Returns the history so far; only called when the area
                hasn't been seeded.
        """
        self._keys[area_name] = stat_key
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
            await self._async_seed(series, area_name, stat_key, now, seed)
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
        seed: PriorSeed,
    ) -> None:
        """Write the seed's history into statistics, once."""
        current_hour = hour_start(now)
        # The live totals at the seed's cut-off: ticks counted while it
        # loads are kept on top of it, not lost.
        before = series.accumulator.snapshot()
        hours, current = await seed(now)
        if self._series.get(area_name) is not series:
            # The area was removed or purged while the history loaded.
            return
        completed = {h: v for h, v in hours.items() if h < current_hour}
        # Hours held while not seeded: those up to the cut-off are the
        # seed's; any completed since are live, after it.
        rolled = {h: v for h, v in series.pending.items() if h >= current_hour}
        completed.update(
            series.accumulator.hand_over(current_hour, current, before, rolled)
        )
        series.sums = statistics_store.write_hours(
            self.hass, stat_key, area_name, completed, series.sums or {}
        )
        if completed:
            series.last_written = max(completed)
        series.pending = {}
        series.seeded = True
        await get_instance(self.hass).async_block_till_done()
        _LOGGER.info(
            "Prior statistics for area %s seeded: %d hours",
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
        # An hour that just completed is queued, not yet committed: wait for
        # the recorder so the read includes it (#893).
        await statistics_store.async_recorder_settled(self.hass)
        hours = await statistics_store.async_read_hours(
            self.hass, stat_key, hour_start(window_start)
        )
        return priors_from_hours(hours, window_start, now, current)

    def remove(self, area_name: str, stat_key: str) -> None:
        """Forget an area and delete its statistics (the area was removed)."""
        _ = self._series.pop(area_name, None)
        _ = self._keys.pop(area_name, None)
        if recorder_ready(self.hass):
            statistics_store.clear(self.hass, stat_key)
