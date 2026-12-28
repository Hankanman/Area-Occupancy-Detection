"""The prior's statistics, live: accumulate, write, seed and read (#500).

Each area keeps an :class:`HourAccumulator` for the hour in progress, fed
every tick. Completed hours go to Home Assistant's long-term statistics
(:mod:`.statistics_store`), and the hourly analysis reads the learning
window back to compute the prior (:func:`priors_from_hours`).

Statistics start from a seed: the first analysis asks the caller's seed for
the history so far (from the recorder, :mod:`.recorder_seed`), and live
accumulation carries on from there.

Until an area's statistics are ready (the running sums read back from the
recorder, and the area seeded), completed hours wait; the seed replaces
them, since it holds the same hours. A seed is marked as unfinished before
it is written and as done once it is seen in the recorder, so one cut short
is written again, whole. An area whose rows are gone is seeded again too.

The zones ("All Areas" and each floor, #557) use the same class, keyed by
zone, with their own Store.

Only the hour in progress and the hours the recorder hasn't been seen to
hold are kept in a JSON Store; everything else lives in the recorder, which
is also where the running sums are read back from
(:class:`.statistics_store.HourBook`), so a Store saved a little behind the
recorder can't make a sum go backwards.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import hashlib
import logging
from typing import Any, Final, cast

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
    merge_hours,
    priors_from_hours,
    seed_cutoff,
)
from .statistics_store import (
    HourBook,
    clear_series,
    prior_series,
    prior_statistic_ids,
    prior_values,
)

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.prior_statistics"
ZONE_STORE_KEY_PREFIX: Final = f"{DOMAIN}.zone_statistics"

# Given now: the completed hours so far, and the hour in progress.
PriorSeed = Callable[[datetime], Awaitable[tuple[HourlyTotals, HourTotals]]]


def zone_statistics_keys(
    zone_keys: Collection[str], area_keys: Collection[str]
) -> dict[str, str]:
    """Each zone's statistics key (see :func:`zone_statistics_key`)."""
    return {zone: zone_statistics_key(zone, area_keys) for zone in zone_keys}


def zone_statistics_key(zone_key: str, area_keys: Collection[str]) -> str:
    """The statistics key of a zone's series (All Areas, a floor).

    Statistic ids allow only ``[a-z0-9_]``, so no prefix keeps a zone apart
    from every possible area id: a room named "Zone All Areas" has the id
    ``zone_all_areas``. A zone whose key an area already uses steps aside to
    ``…_z<hash>``, a fixed hash of its own zone key.

    No suffix of plain words can do it (#917, #961): floors ``upper`` and
    ``upper_zone`` beside an area ``zone_floor_upper`` once shared
    ``zone_floor_upper_zone``, and the recorder's ids collapse ``__``, so
    ``…__zone`` was the same series. The hash depends on no other zone, so a
    floor gaining or losing members never moves another's series.

    Args:
        zone_key: The zone (``all_areas``, ``floor_<id>``).
        area_keys: Every configured area's statistics key.
    """
    key = f"zone_{zone_key}"
    salt = 0
    while key in area_keys:
        digest = hashlib.sha256(f"{zone_key}:{salt}".encode()).hexdigest()[:8]
        key = f"zone_{zone_key}_z{digest}"
        salt += 1
    return key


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
    then) are keyed. An unmarked one is by name when some entry is an area's
    name and no area's key (so a removed area's leftover entry doesn't stop
    the others restoring); otherwise it is keyed.

    Args:
        stored: The Store's data.
        area_keys: Each area's name to its statistics key.
    """
    entries: dict[str, dict[str, Any]] = {
        k: cast(dict[str, Any], v) for k, v in stored.items() if isinstance(v, dict)
    }
    by_name = stored.get(KEYED_MARKER) != KEYED_BY_STATISTICS_KEY and bool(
        (set(entries) & set(area_keys)) - set(area_keys.values())
    )
    return {
        name: entries[lookup]
        for name, key in area_keys.items()
        if (lookup := name if by_name else key) in entries
    }


def recorder_ready(hass: HomeAssistant) -> bool:
    """Whether the recorder is loaded, so statistics can be read and written."""
    return "recorder" in hass.config.components


def warn_lost(area_name: str, what: str) -> None:
    """Say that statistics vanished; once, as the area is then seeded again."""
    _LOGGER.warning(
        "Statistics of %s in area %s are missing from the recorder (cleared in "
        "Developer tools, say, or its database was replaced); learning again "
        "from the recorder's history",
        what,
        area_name,
    )


@dataclass
class AreaSeries(HourBook[str, HourTotals]):
    """One area's statistics state."""

    accumulator: HourAccumulator = field(default_factory=HourAccumulator)
    # A seed was started and not seen to finish (or the area was purged):
    # whatever rows there are get replaced.
    unfinished: bool = False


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
        # Areas removed or purged: their old rows may still be there.
        self._removed: set[str] = set()

    def _area(self, area_name: str, stat_key: str) -> AreaSeries:
        """An area's state, new if it has none."""
        self._keys[area_name] = stat_key
        return self._series.setdefault(
            area_name, AreaSeries(unfinished=stat_key in self._removed)
        )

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
            series = AreaSeries(
                accumulator=restored,
                seeded=data.get("seeded") is True,
                unfinished=data.get("unfinished") is True,
            )
            series.restore(data, lambda raw: HourAccumulator.from_dict(raw).current)
            self._series[name] = series

    async def async_save(self) -> None:
        """Save the hours in progress and seeded flags."""
        await self._store.async_save(
            keyed_store_data(
                {
                    self._keys.get(name, name): {
                        "accumulator": series.accumulator.to_dict(),
                        "seeded": series.seeded,
                        "unfinished": series.unfinished,
                        **series.saved(HourTotals._asdict),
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
        series = self._area(area_name, stat_key)
        done = series.accumulator.observe(
            now, occupied=occupied, observed=observed, max_gap_seconds=max_gap_seconds
        )
        if not done:
            return
        series.hold(done, merge_hours)
        if series.ready and recorder_ready(self.hass):
            series.send(
                self.hass,
                prior_series(stat_key, area_name),
                prior_values,
                series.accumulator.hour,
            )

    async def async_prepare(
        self,
        area_name: str,
        stat_key: str,
        now: datetime,
        seed: PriorSeed,
    ) -> None:
        """Make an area's statistics ready: read the rows, seed if need be, flush.

        Args:
            area_name: The area.
            stat_key: The area's statistics key (its area id).
            now: The time of the analysis.
            seed: Returns the history so far; only called when the area
                hasn't been seeded, or has lost rows since.
        """
        if not recorder_ready(self.hass):
            return
        series = self._area(area_name, stat_key)
        spec = prior_series(stat_key, area_name)
        found = await series.async_read_back(self.hass, spec)
        if found is None or self._series.get(area_name) is not series:
            return
        if series.unfinished and series.landed(spec, found):
            await self._async_seeded(series, area_name, stat_key)
            if self._series.get(area_name) is not series:
                return
        # Every hour has a row in all of an area's series, so one without
        # any beside the others was lost, or never written.
        partial = bool(found) and len(found) < len(spec)
        lost = partial or series.never_seeded(found) or bool(series.lost(spec, found))
        if lost and series.seeded:
            warn_lost(area_name, "the prior")
        if series.unfinished or lost:
            await self._async_seed(series, area_name, stat_key, now, seed)
            return
        # Statistics exist, so the area was seeded, even if the Store that
        # said so was lost.
        series.seeded = True
        await series.async_flush(
            self.hass, spec, found, prior_values, series.accumulator.hour
        )

    async def _async_seed(
        self,
        series: AreaSeries,
        area_name: str,
        stat_key: str,
        now: datetime,
        seed: PriorSeed,
    ) -> None:
        """Write the seed's history into statistics, in place of any there."""
        series.seeded, series.unfinished = False, True
        now = seed_cutoff(series.accumulator.last_tick, now)
        current_hour = hour_start(now)
        # The live totals at the seed's cut-off: ticks counted while it
        # loads are kept on top of it, not lost.
        before = series.accumulator.snapshot()
        hours, current = await seed(now)
        if self._series.get(area_name) is not series:
            # The area was removed or purged while the history loaded.
            return
        # Saved before anything is written, so if that is cut short the next
        # start knows the rows there are only part of it.
        await self.async_save()
        if self._series.get(area_name) is not series:
            return
        completed = {h: v for h, v in hours.items() if h < current_hour}
        # Hours held while not seeded: those up to the cut-off are the
        # seed's; any completed since are live, after it.
        rolled = {h: v for h, v in series.pending.items() if h >= current_hour}
        completed.update(
            series.accumulator.hand_over(current_hour, current, before, rolled)
        )
        series.pending = {}
        if not await series.async_replace(
            self.hass,
            prior_series(stat_key, area_name),
            {hour: prior_values(totals) for hour, totals in completed.items()},
        ):
            _LOGGER.warning(
                "The seed for area %s hasn't reached the recorder yet; checking "
                "again at the next analysis",
                area_name,
            )
            return
        await self._async_seeded(series, area_name, stat_key)

    async def _async_seeded(
        self, series: AreaSeries, area_name: str, stat_key: str
    ) -> None:
        """Note that an area's seed is complete, once it's in the recorder."""
        if self._series.get(area_name) is not series:
            return
        series.seeded, series.unfinished = True, False
        self._removed.discard(stat_key)
        await self.async_save()
        _LOGGER.info("Prior statistics for area %s seeded", area_name)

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
        _ = await statistics_store.async_recorder_settled(self.hass)
        hours = await statistics_store.async_read_hours(
            self.hass, stat_key, hour_start(window_start)
        )
        if self._series.get(area_name) is not series:
            return None  # Removed or purged meanwhile.
        # Anything it still hasn't got, or holds only partly, is counted from
        # here: whichever has more, as ``sensor_statistics`` does (#1227).
        for hour, totals in series.pending.items():
            held = hours.get(hour)
            if held is None:
                hours[hour] = totals
                continue
            merged = statistics_store.fuller(
                prior_values(held), prior_values(totals), series.measure
            )
            hours[hour] = HourTotals(*(merged[kind] for kind in statistics_store.KINDS))
        return priors_from_hours(hours, window_start, now, current)

    def remove(self, area_name: str, stat_key: str) -> None:
        """Forget an area and delete its statistics (the area was removed)."""
        _ = self._series.pop(area_name, None)
        _ = self._keys.pop(area_name, None)
        self._removed.add(stat_key)
        if recorder_ready(self.hass):
            clear_series(self.hass, prior_statistic_ids(stat_key))
