"""The likelihoods' statistics, live: accumulate, write, seed and read (#500).

The sensor counterpart of :mod:`.prior_statistics`. Each area keeps a
:class:`SensorHourAccumulator` for the hour in progress, fed every tick
with the live label (away time included) and its learnable sensors.
Completed hours go to long-term statistics, and the hourly analysis reads
the 30-day window back to compute each sensor's likelihoods
(:mod:`.likelihood_statistics`).

Series per area, ``area_occupancy:<area>_...``:

* ``occupied_time_with_away``: the label's occupied seconds;
* per binary sensor ``<entity>_active_occupied`` / ``_active_empty`` /
  ``_reported`` (seconds);
* per numeric sensor ``<entity>_occupied_count`` / ``_sum`` /
  ``_squares`` and the same for ``empty``.

Rows are written only where a value is non-zero, so a quiet sensor costs
little. As with the prior, the first analysis seeds the history from the
caller's seed (the database, via :mod:`..database_seed`); running sums are
read back from the recorder; only the hour in progress is kept in a Store.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
from typing import Any, Final, cast

from homeassistant.components.recorder import get_instance
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from ..const import DOMAIN
from ..time_utils import ensure_utc_datetime
from .entity_type import BINARY_INPUT_TYPES, NUMERIC_INPUT_TYPES
from .likelihood_statistics import (
    LIKELIHOOD_WINDOW_DAYS,
    BinaryHour,
    NumericHour,
    SensorHourAccumulator,
    SensorHours,
    binary_likelihood,
    numeric_likelihood,
    window_seconds,
    window_totals,
)
from .occupancy_statistics import hour_start
from .prior_statistics import (
    MAX_PENDING_HOURS,
    keyed_store_data,
    recorder_ready,
    stored_by_area,
)
from .statistics_store import (
    Series,
    async_last_series,
    async_move_series,
    async_read_series,
    async_recorder_settled,
    clear_series,
    object_id,
    write_series,
)

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.sensor_statistics"

AREA_OCCUPIED: Final = "occupied_time_with_away"
BINARY_KINDS: Final = ("active_occupied", "active_empty", "reported")
NUMERIC_KINDS: Final = (
    "occupied_count",
    "occupied_sum",
    "occupied_squares",
    "empty_count",
    "empty_sum",
    "empty_squares",
)

# (entity id, kind); the area's own series has an empty entity id.
Key = tuple[str, str]
_AREA_KEY: Final[Key] = ("", AREA_OCCUPIED)


# Given now and the sensors to seed: the completed hours so far, and the
# hour in progress.
SensorSeed = Callable[
    [datetime, "LearnableSensors"],
    Awaitable[tuple[dict[datetime, SensorHours], SensorHours]],
]


@dataclass(frozen=True)
class LearnableSensors:
    """An area's sensors whose likelihoods are learned."""

    # entity id -> active states
    binary: Mapping[str, Sequence[str]]
    numeric: Sequence[str]


def learnable_sensors(entities: Mapping[str, Any]) -> LearnableSensors:
    """The sensors the likelihood analysis learns, from an area's entities.

    The same set as ``db.correlation.get_correlatable_entities_by_area``:
    binary inputs with active states (motion and sleep are ground truth,
    not correlates, so they aren't binary inputs) and numeric inputs.
    """
    binary: dict[str, Sequence[str]] = {}
    numeric: list[str] = []
    for entity_id, entity in entities.items():
        entity_type = getattr(entity, "type", None)
        input_type = getattr(entity_type, "input_type", None)
        if input_type in BINARY_INPUT_TYPES:
            states = getattr(entity_type, "active_states", None)
            if states:
                binary[entity_id] = list(states)
        elif input_type in NUMERIC_INPUT_TYPES:
            numeric.append(entity_id)
    return LearnableSensors(binary, numeric)


def series_for(
    stat_key: str, area_name: str, binary: Sequence[str], numeric: Sequence[str]
) -> dict[Key, Series]:
    """The series of an area and the given sensors."""
    series: dict[Key, Series] = {
        _AREA_KEY: Series(
            object_id(stat_key, AREA_OCCUPIED),
            f"{area_name} occupied time (away included)",
        )
    }
    for entity_id in binary:
        for kind in BINARY_KINDS:
            series[(entity_id, kind)] = Series(
                object_id(stat_key, entity_id, kind),
                f"{area_name} {entity_id} {kind.replace('_', ' ')}",
            )
    for entity_id in numeric:
        for kind in NUMERIC_KINDS:
            series[(entity_id, kind)] = Series(
                object_id(stat_key, entity_id, kind),
                f"{area_name} {entity_id} {kind.replace('_', ' ')}",
                unit=None,
                unit_class=None,
            )
    return series


def _from_values(values: Mapping[Key, float], sensors: LearnableSensors) -> SensorHours:
    return SensorHours(
        occupied=values.get(_AREA_KEY, 0.0),
        binary={
            e: BinaryHour(*(values.get((e, k), 0.0) for k in BINARY_KINDS))
            for e in sensors.binary
            if any((e, k) in values for k in BINARY_KINDS)
        },
        numeric={
            e: NumericHour(*(values.get((e, k), 0.0) for k in NUMERIC_KINDS))
            for e in sensors.numeric
            if any((e, k) in values for k in NUMERIC_KINDS)
        },
    )


def likelihoods_from_hours(
    hours: Mapping[datetime, SensorHours],
    current: SensorHours,
    sensors: LearnableSensors,
    now: datetime,
) -> dict[str, dict[str, Any]]:
    """Each sensor's likelihood results over the 30-day window to ``now``.

    Args:
        hours: Completed hours.
        current: The hour in progress.
        sensors: The sensors to report.
        now: End of the window.
    """
    window_start = now - timedelta(days=LIKELIHOOD_WINDOW_DAYS)
    area_occupied = {h: (v.occupied,) for h, v in hours.items()}
    results: dict[str, dict[str, Any]] = {}
    for entity_id in sensors.binary:
        sensor_hours = {
            h: v.binary[entity_id] for h, v in hours.items() if entity_id in v.binary
        }
        # The window starts where the sensor's history does: a home (or a
        # sensor) younger than the window has had less empty time than the
        # window's clock time, and dividing by the window made
        # p(active | empty) several times too small.
        first = min(
            (ensure_utc_datetime(h) for h in sensor_hours), default=hour_start(now)
        )
        start = max(ensure_utc_datetime(window_start), first)
        sums = window_totals(sensor_hours, start, now, current.binary.get(entity_id))
        occupied = window_totals(area_occupied, start, now, (current.occupied,))
        result = binary_likelihood(
            BinaryHour(*sums) if sums else None,
            occupied[0] if occupied else 0.0,
            window_seconds(start, now),
        )
        results[entity_id] = {
            "prob_given_true": result.prob_given_true,
            "prob_given_false": result.prob_given_false,
            "analysis_error": result.analysis_error,
        }
    for entity_id in sensors.numeric:
        sums = window_totals(
            {
                h: v.numeric[entity_id]
                for h, v in hours.items()
                if entity_id in v.numeric
            },
            window_start,
            now,
            current.numeric.get(entity_id),
        )
        results[entity_id] = numeric_likelihood(NumericHour(*sums) if sums else None)
    return results


def _values(hours: SensorHours) -> dict[Key, float]:
    values: dict[Key, float] = {_AREA_KEY: hours.occupied}
    for entity_id, row in hours.binary.items():
        values.update(
            {(entity_id, k): v for k, v in zip(BINARY_KINDS, row, strict=True)}
        )
    for entity_id, row in hours.numeric.items():
        values.update(
            {(entity_id, k): v for k, v in zip(NUMERIC_KINDS, row, strict=True)}
        )
    return values


def _only(hours: SensorHours, entity_ids: set[str] | None) -> SensorHours:
    """An hour's totals with only the given sensors (all when ``None``)."""
    if entity_ids is None:
        return hours
    return SensorHours(
        occupied=hours.occupied,
        binary={e: v for e, v in hours.binary.items() if e in entity_ids},
        numeric={e: v for e, v in hours.numeric.items() if e in entity_ids},
    )


@dataclass
class AreaSensors:
    """One area's sensor statistics state."""

    accumulator: SensorHourAccumulator = field(default_factory=SensorHourAccumulator)
    seeded: bool = False
    sums: dict[Key, float] | None = None
    last_written: datetime | None = None
    pending: dict[datetime, SensorHours] = field(default_factory=dict)
    # The sensors whose history has been seeded; ``None`` from a Store saved
    # before this was kept (every sensor counts as seeded then). A sensor
    # new to a seeded area isn't written until it is seeded on its own.
    sensors: set[str] | None = None
    # While new sensors are seeded (not saved): the sensors in flight, less
    # any renamed meanwhile, and the hours the live totals completed, whose
    # new sensors' share the seed then writes.
    seeding: set[str] = field(default_factory=set)
    rolled: dict[datetime, SensorHours] | None = None

    @property
    def ready(self) -> bool:
        """Whether completed hours can go straight to the recorder."""
        return self.seeded and self.sums is not None


class SensorStatistics:
    """Every area's sensor statistics, for one config entry."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Set up the Store; nothing is read until :meth:`async_load`."""
        self.hass: HomeAssistant = hass
        self._store: Store[dict[str, dict[str, Any]]] = Store(
            hass, STORE_VERSION, f"{STORE_KEY_PREFIX}.{entry_id}"
        )
        self._areas: dict[str, AreaSensors] = {}
        # Each area's statistics key: the Store's key, so a rename keeps the
        # hour in progress and the seeded sensors (#892).
        self._keys: dict[str, str] = {}

    def area(self, area_name: str) -> AreaSensors | None:
        """An area's state, if it has any."""
        return self._areas.get(area_name)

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
            sensors = data.get("sensors")
            restored = (
                SensorHourAccumulator.from_dict(cast(dict[str, object], accumulator))
                if isinstance(accumulator, dict)
                else SensorHourAccumulator()
            )
            # Downtime isn't observed time (#891).
            restored.last_tick = None
            self._areas[name] = AreaSensors(
                accumulator=restored,
                seeded=data.get("seeded") is True,
                sensors={s for s in cast(list[object], sensors) if isinstance(s, str)}
                if isinstance(sensors, list)
                else None,
            )

    async def async_save(self) -> None:
        """Save the hours in progress, seeded flags and seeded sensors."""
        await self._store.async_save(
            keyed_store_data(
                {
                    self._keys.get(name, name): {
                        "accumulator": a.accumulator.to_dict(),
                        "seeded": a.seeded,
                        **(
                            {"sensors": sorted(a.sensors)}
                            if a.sensors is not None
                            else {}
                        ),
                    }
                    for name, a in self._areas.items()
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
        binary: Mapping[str, tuple[bool, bool]],
        numeric: Mapping[str, float],
        max_gap_seconds: float,
    ) -> None:
        """Record one tick, writing (or holding) any hour it completed."""
        self._keys[area_name] = stat_key
        state = self._areas.setdefault(area_name, AreaSensors())
        done = state.accumulator.observe(
            now,
            occupied=occupied,
            binary=binary,
            numeric=numeric,
            max_gap_seconds=max_gap_seconds,
        )
        if not done:
            return
        if state.rolled is not None:
            state.rolled.update(done)
        if state.ready and recorder_ready(self.hass):
            self._write(state, stat_key, area_name, done)
            return
        state.pending.update(done)
        for hour in sorted(state.pending)[:-MAX_PENDING_HOURS]:
            del state.pending[hour]

    def _write(
        self,
        state: AreaSensors,
        stat_key: str,
        area_name: str,
        hours: Mapping[datetime, SensorHours],
    ) -> None:
        last = state.last_written
        new = {
            h: _only(v, state.sensors)
            for h, v in hours.items()
            if last is None or h > last
        }
        if not new:
            return
        binary = sorted({e for h in new.values() for e in h.binary})
        numeric = sorted({e for h in new.values() for e in h.numeric})
        state.sums = {
            **(state.sums or {}),
            **write_series(
                self.hass,
                series_for(stat_key, area_name, binary, numeric),
                {h: _values(v) for h, v in new.items()},
                state.sums or {},
                skip_zero=True,
            ),
        }
        state.last_written = max(new)

    async def async_prepare(
        self,
        area_name: str,
        stat_key: str,
        sensors: LearnableSensors,
        now: datetime,
        seed: SensorSeed,
    ) -> None:
        """Make an area's statistics ready: read the sums, seed once, flush.

        A learnable sensor the area didn't have when it was seeded (added
        since) is seeded on its own, so it learns from its history, as the
        old database backfilled a sensor it hadn't seen before.
        """
        self._keys[area_name] = stat_key
        if not recorder_ready(self.hass):
            return
        state = self._areas.setdefault(area_name, AreaSensors())
        learnable = {*sensors.binary, *sensors.numeric}
        if state.sums is None:
            state.last_written, state.sums = await async_last_series(
                self.hass,
                series_for(stat_key, area_name, list(sensors.binary), sensors.numeric),
            )
            if state.last_written is not None:
                state.seeded = True
        if not state.seeded:
            await self._async_seed(state, area_name, stat_key, now, sensors, seed)
            return
        if state.sensors is None:
            # Saved before seeded sensors were kept: they all were.
            state.sensors = set(learnable)
        if state.pending:
            self._write(state, stat_key, area_name, state.pending)
            state.pending = {}
        # Forget sensors that left, so one coming back is checked again.
        state.sensors &= learnable
        if new := learnable - state.sensors:
            await self._async_seed_sensors(
                state, area_name, stat_key, now, sensors, new, seed
            )

    async def _async_seed_sensors(
        self,
        state: AreaSensors,
        area_name: str,
        stat_key: str,
        now: datetime,
        sensors: LearnableSensors,
        new: set[str],
        seed: SensorSeed,
    ) -> None:
        """Seed sensors new to a seeded area, each into its own series."""

        def subset_of(ids: set[str]) -> LearnableSensors:
            return LearnableSensors(
                binary={e: s for e, s in sensors.binary.items() if e in ids},
                numeric=[e for e in sensors.numeric if e in ids],
            )

        def sensor_series(ids: set[str]) -> dict[Key, Series]:
            subset = subset_of(ids)
            return {
                key: spec
                for key, spec in series_for(
                    stat_key, area_name, list(subset.binary), subset.numeric
                ).items()
                if key != _AREA_KEY
            }

        # A sensor that was here before (removed, then added back) already
        # has its history: carry on from it rather than write it again.
        # Checked sensor by sensor (any one of its series with rows counts,
        # as zero hours aren't written), so a sensor with history doesn't
        # stop another added alongside it from being seeded.
        _, sums = await async_last_series(self.hass, sensor_series(new))
        if sums:
            state.sums = {**(state.sums or {}), **sums}
            existing = {entity for entity, _kind in sums}
            state.sensors = (state.sensors or set()) | existing
            new = new - existing
            if not new:
                return
        current_hour = hour_start(now)
        # The live totals at the seed's cut-off, and the hours they complete
        # while it loads: the area writes those without the new sensors.
        before = state.accumulator.snapshot()
        state.seeding = set(new)
        state.rolled = {}
        try:
            hours, current = await seed(now, subset_of(new))
            area = series_for(stat_key, area_name, [], [])
            start = hour_start(now - timedelta(days=LIKELIHOOD_WINDOW_DAYS))
            counted = await async_read_series(self.hass, area, start)
            first = min(counted, default=current_hour)
            if any(row.occupied > 0 and hour < first for hour, row in hours.items()):
                # 2026.12.1 to 2026.12.3 only counted the area as occupied from
                # part way through the hour it was added in (#1049). A sensor's
                # time before that has nothing to be measured against.
                hours = {hour: row for hour, row in hours.items() if hour > first}
                if first == current_hour:
                    current = SensorHours(0.0, {}, {})
        finally:
            seeding, state.seeding = state.seeding, set()
            rolled, state.rolled = state.rolled or {}, None
        if self._areas.get(area_name) is not state:
            return
        # A sensor renamed while its history loaded is left out: its new id
        # is seeded on its own at the next analysis.
        new &= seeding
        if not new:
            return
        series = sensor_series(new)
        merged = {h: v for h, v in hours.items() if h < current_hour}
        merged.update(
            state.accumulator.hand_over(current_hour, current, before, rolled, new)
        )
        values = {
            hour: {k: v for k, v in _values(_only(row, new)).items() if k != _AREA_KEY}
            for hour, row in merged.items()
        }
        written = write_series(self.hass, series, values, {}, skip_zero=True)
        state.sums = {**(state.sums or {}), **written}
        state.sensors = (state.sensors or set()) | new
        await get_instance(self.hass).async_block_till_done()
        _LOGGER.info(
            "Sensor statistics for area %s seeded for new sensors %s: %d hours",
            area_name,
            ", ".join(sorted(new)),
            len(values),
        )

    async def _async_seed(
        self,
        state: AreaSensors,
        area_name: str,
        stat_key: str,
        now: datetime,
        sensors: LearnableSensors,
        seed: SensorSeed,
    ) -> None:
        current_hour = hour_start(now)
        # The live totals at the seed's cut-off: ticks counted while it
        # loads are kept on top of it, not lost.
        before = state.accumulator.snapshot()
        hours, current = await seed(now, sensors)
        if self._areas.get(area_name) is not state:
            return
        completed = {h: v for h, v in hours.items() if h < current_hour}
        # Hours held while not seeded: those up to the cut-off are the
        # seed's; any completed since are live, after it.
        rolled = {h: v for h, v in state.pending.items() if h >= current_hour}
        completed.update(
            state.accumulator.hand_over(current_hour, current, before, rolled)
        )
        state.sums = state.sums or {}
        state.sensors = {*sensors.binary, *sensors.numeric}
        self._write(state, stat_key, area_name, completed)
        state.pending = {}
        state.seeded = True
        await get_instance(self.hass).async_block_till_done()
        _LOGGER.info(
            "Sensor statistics for area %s seeded: %d hours", area_name, len(completed)
        )

    async def async_likelihoods(
        self,
        area_name: str,
        stat_key: str,
        sensors: LearnableSensors,
        now: datetime,
    ) -> dict[str, dict[str, Any]] | None:
        """Each learnable sensor's likelihood results, or ``None`` if not ready.

        Binary sensors get ``prob_given_true``, ``prob_given_false`` and
        ``analysis_error``; numeric sensors the database's correlation
        result fields. Both are what ``Entity.update_binary_likelihoods``
        and ``Entity.update_correlation`` take.
        """
        state = self._areas.get(area_name)
        if state is None or not state.ready or not recorder_ready(self.hass):
            return None
        if state.sensors is not None:
            # A sensor not seeded yet keeps what it has until it is.
            sensors = LearnableSensors(
                binary={e: s for e, s in sensors.binary.items() if e in state.sensors},
                numeric=[e for e in sensors.numeric if e in state.sensors],
            )
        window_start = now - timedelta(days=LIKELIHOOD_WINDOW_DAYS)
        # Before the await: an hour rolling over meanwhile would otherwise
        # hand over totals from after ``now``.
        current = state.accumulator.current
        # A just-completed hour is queued, not committed: wait for it (#893).
        await async_recorder_settled(self.hass)
        series = series_for(stat_key, area_name, list(sensors.binary), sensors.numeric)
        values = await async_read_series(self.hass, series, hour_start(window_start))
        hours = {hour: _from_values(row, sensors) for hour, row in values.items()}
        return likelihoods_from_hours(hours, current, sensors, now)

    async def async_rename_entity(
        self, area_name: str, stat_key: str, old: str, new: str
    ) -> None:
        """Move a sensor's statistics and hour in progress to its new entity id.

        The series are moved first. If the recorder isn't ready or the move
        fails, nothing here follows the rename: the old id then leaves the
        area at the next analysis and the new one is seeded from the
        recorder's history (which the recorder renamed itself), rather than
        being taken as seeded with no history behind it.
        """
        if (pending := self._areas.get(area_name)) is not None:
            # A seed in flight for the old id writes nothing for it.
            pending.seeding.discard(old)
        if not recorder_ready(self.hass):
            return
        old_series = series_for(stat_key, area_name, [old], [old])
        new_series = series_for(stat_key, area_name, [new], [new])
        moves = {
            spec.statistic_id: new_series[(new, kind)]
            for (entity, kind), spec in old_series.items()
            if entity == old
        }
        if await async_move_series(self.hass, moves):
            # Not all of it moved, so all of it is still under the old id.
            # What did land under the new one is cleared, so the new id is
            # seeded whole from the recorder rather than taken as having
            # its history.
            clear_series(self.hass, [spec.statistic_id for spec in moves.values()])
            await get_instance(self.hass).async_block_till_done()
            _LOGGER.warning(
                "Statistics of %s not all moved to %s in area %s; "
                "it will be seeded again",
                old,
                new,
                area_name,
            )
            return
        state = self._areas.get(area_name)
        if state is not None:
            state.accumulator.rename(old, new)
            if state.sums is not None:
                state.sums = {
                    ((new if entity == old else entity), kind): value
                    for (entity, kind), value in state.sums.items()
                }
            if state.sensors is not None and old in state.sensors:
                state.sensors = (state.sensors - {old}) | {new}
            for hour, row in list(state.pending.items()):
                binary = dict(row.binary)
                numeric = dict(row.numeric)
                if old in binary:
                    binary[new] = binary.pop(old)
                if old in numeric:
                    numeric[new] = numeric.pop(old)
                state.pending[hour] = SensorHours(row.occupied, binary, numeric)

    def remove(self, area_name: str, stat_key: str, entity_ids: Sequence[str]) -> None:
        """Forget an area and delete its sensor statistics."""
        _ = self._areas.pop(area_name, None)
        _ = self._keys.pop(area_name, None)
        if recorder_ready(self.hass):
            clear_series(self.hass, statistic_ids(stat_key, entity_ids))


def statistic_ids(stat_key: str, entity_ids: Sequence[str]) -> list[str]:
    """Every sensor statistic id an area with these entities could have."""
    series = series_for(stat_key, "", entity_ids, entity_ids)
    return [spec.statistic_id for spec in series.values()]
