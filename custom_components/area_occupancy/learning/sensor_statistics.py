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
caller's seed (:mod:`.recorder_seed`); running sums are read back from the recorder; only the hour in
progress and hours the recorder doesn't hold yet are kept in a Store. A
sensor whose rows are gone is seeded again on its own.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
import logging
from typing import TYPE_CHECKING, Any, Final, cast, override

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from ..const import DOMAIN
from ..data.entity_type import BINARY_INPUT_TYPES, NUMERIC_INPUT_TYPES, InputType
from ..time_utils import ensure_utc_datetime
from .likelihood_statistics import (
    LIKELIHOOD_WINDOW_DAYS,
    BinaryHour,
    NumericHour,
    SensorHourAccumulator,
    SensorHours,
    binary_likelihood,
    merge_sensor_hours,
    numeric_likelihood,
    watched_seconds,
    window_totals,
)
from .occupancy_statistics import hour_start, seed_cutoff
from .prior_statistics import (
    keyed_store_data,
    recorder_ready,
    stored_by_area,
    warn_lost,
)
from .statistics_store import (
    HourBook,
    Series,
    async_move_series,
    async_read_series,
    async_recorder_settled,
    clear_series,
    fuller,
    object_id,
)

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator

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
WHOLE_AREA: Final = ""
_AREA_KEY: Final[Key] = (WHOLE_AREA, AREA_OCCUPIED)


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
    # Those of ``binary`` that may be unavailable because they're off.
    unavailable_when_off: frozenset[str] = frozenset()


# Often unavailable just because they're off or nobody is there: a TV or an
# appliance off the network, a PC "in use", phones that are all out.
_UNAVAILABLE_WHEN_OFF: Final = frozenset(
    {
        InputType.MEDIA,
        InputType.APPLIANCE,
        InputType.CARRIED_DEVICES,
        InputType.CUSTOM_BINARY,
    }
)


def learnable_sensors(entities: Mapping[str, Any]) -> LearnableSensors:
    """The sensors the likelihood analysis learns, from an area's entities.

    The same set as ``get_correlatable_entities_by_area``:
    binary inputs with active states (motion and sleep are ground truth,
    not correlates, so they aren't binary inputs) and numeric inputs.
    """
    binary: dict[str, Sequence[str]] = {}
    numeric: list[str] = []
    unavailable_when_off: set[str] = set()
    for entity_id, entity in entities.items():
        entity_type = getattr(entity, "type", None)
        input_type = getattr(entity_type, "input_type", None)
        if input_type in BINARY_INPUT_TYPES:
            states = getattr(entity_type, "active_states", None)
            if states:
                binary[entity_id] = list(states)
                if input_type in _UNAVAILABLE_WHEN_OFF:
                    unavailable_when_off.add(entity_id)
        elif input_type in NUMERIC_INPUT_TYPES:
            numeric.append(entity_id)
    return LearnableSensors(binary, numeric, frozenset(unavailable_when_off))


def get_correlatable_entities_by_area(
    coordinator: AreaOccupancyCoordinator,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return mapping of area_name to correlatable entities with metadata.

    Args:
        coordinator: The coordinator instance containing areas

    Returns:
        Dict mapping area_name to dict of entity_id -> {
            'is_binary': bool,
            'active_states': list[str] | None
        }
    """
    # Binary sensors that should be analyzed. MOTION is deliberately absent
    # from BINARY_INPUT_TYPES (it is ground truth, not a correlate), so this
    # is exactly the analysable binary set -- shared rather than duplicated
    # so a new binary channel is picked up here automatically.
    binary_inputs = BINARY_INPUT_TYPES

    # Numeric sensors
    numeric_inputs = NUMERIC_INPUT_TYPES

    correlatable_entities: dict[str, dict[str, dict[str, Any]]] = {}

    for area_name, area in coordinator.areas.items():
        entities_container = getattr(area.entities, "entities", {})
        area_entities: dict[str, dict[str, Any]] = {}

        for entity_id, entity in entities_container.items():
            entity_type = getattr(entity, "type", None)
            input_type = getattr(entity_type, "input_type", None)

            if input_type in binary_inputs:
                # Binary sensor - get active_states
                active_states = getattr(entity_type, "active_states", None)
                if active_states:
                    area_entities[entity_id] = {
                        "is_binary": True,
                        "active_states": active_states,
                        "input_type": input_type,
                    }
            elif input_type in numeric_inputs:
                # Numeric sensor
                area_entities[entity_id] = {
                    "is_binary": False,
                    "active_states": None,
                    "input_type": input_type,
                }

        if area_entities:
            correlatable_entities[area_name] = area_entities

    return correlatable_entities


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
    results: dict[str, dict[str, Any]] = {}

    def watched(row: SensorHours, entity_id: str) -> tuple[float, ...] | None:
        sensor = row.binary.get(entity_id)
        if sensor is None:
            return None
        return (*sensor, *watched_seconds(sensor, row.occupied))

    area_occupied = {h: (v.occupied,) for h, v in hours.items()}
    for entity_id in sensors.binary:
        # Only the time the sensor was watched counts: an hour it has no row
        # for (before its history starts, or while Home Assistant was off)
        # says nothing about it, and counting it as empty and off made
        # p(active | empty) too small (#1053).
        rows = {h: w for h, v in hours.items() if (w := watched(v, entity_id))}
        sums = window_totals(rows, window_start, now, watched(current, entity_id))
        *row, occupied, empty = sums or (0.0,) * 5
        total = occupied + empty
        if entity_id in sensors.unavailable_when_off:
            # Unavailable is off here, and rows can't tell it from Home
            # Assistant being off. So all of the clock time since the
            # sensor's first row counts: without that, a TV only seen while
            # it's on would look on all the time, in an empty room too.
            first = min(map(ensure_utc_datetime, rows), default=hour_start(now))
            start = max(ensure_utc_datetime(window_start), first)
            whole = window_totals(area_occupied, start, now, (current.occupied,))
            occupied = whole[0] if whole else 0.0
            total = (ensure_utc_datetime(now) - start).total_seconds()
        result = binary_likelihood(BinaryHour(*row) if sums else None, occupied, total)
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
    for entity_id, sums in hours.numeric.items():
        values.update(
            {(entity_id, k): v for k, v in zip(NUMERIC_KINDS, sums, strict=True)}
        )
    return values


def _ids(raw: object) -> set[str] | None:
    """A saved list of entity ids, or ``None`` if there isn't one."""
    if not isinstance(raw, list):
        return None
    return {s for s in cast(list[object], raw) if isinstance(s, str)}


def _warn_not_landed(area_name: str) -> None:
    _LOGGER.warning(
        "The sensor seed for area %s hasn't reached the recorder yet; checking "
        "again at the next analysis",
        area_name,
    )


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
class AreaSensors(HourBook[Key, SensorHours]):
    """One area's sensor statistics state."""

    accumulator: SensorHourAccumulator = field(default_factory=SensorHourAccumulator)
    # The sensors whose history has been seeded; ``None`` from a Store saved
    # before this was kept (those with rows count as seeded then). A sensor
    # new to a seeded area isn't written until it is seeded on its own.
    sensors: set[str] | None = None
    # Sensors whose seed was started and not seen to finish, under their
    # current ids (WHOLE_AREA: all of the area's): whatever rows they have
    # get replaced.
    unfinished: set[str] = field(default_factory=set)
    # What the last seed covers (not saved): what is noted as seeded once it
    # lands. A sensor renamed meanwhile isn't: its rows moved half-way.
    covered: set[str] = field(default_factory=set)
    # Goes up as a rename starts and as it ends (not saved), so an analysis
    # can tell that its list of sensors is out of date.
    renames: int = 0
    # While new sensors are seeded (not saved): the hours the live totals
    # completed, whose new sensors' share the seed then writes.
    rolled: dict[datetime, SensorHours] | None = None

    def start_seed(self, ids: set[str]) -> None:
        """Mark what a seed is about to cover, beside any others marked.

        Those are sensors renamed since the analysis began, or out of the
        area for now.
        """
        self.covered = ids
        if WHOLE_AREA in ids:
            self.unfinished = (self.unfinished - ids) | {WHOLE_AREA}
        else:
            self.unfinished = self.unfinished | ids
        self.awaited: dict[Key, tuple[datetime, float]] | None = None

    @override
    def measure(self, key: Key) -> Key:
        """A numeric sensor's sums go by its samples; seconds by themselves."""
        entity, kind = key
        if kind in NUMERIC_KINDS:
            return entity, f"{kind.split('_')[0]}_count"
        return key

    def values(self, hours: SensorHours) -> dict[Key, float]:
        """An hour's value of each series, for the sensors seeded so far."""
        return _values(_only(hours, self.sensors))


def _series_of(
    state: AreaSensors,
    stat_key: str,
    area_name: str,
    sensors: LearnableSensors | None = None,
) -> dict[Key, Series]:
    """The series of the hours waiting, and of ``sensors``.

    A sensor that changed between on/off and numeric has hours of both kinds.
    """
    waiting = state.pending.values()
    binary = {e for hours in waiting for e in hours.binary}
    numeric = {e for hours in waiting for e in hours.numeric}
    if sensors is not None:
        binary |= set(sensors.binary)
        numeric |= set(sensors.numeric)
    return series_for(stat_key, area_name, sorted(binary), sorted(numeric))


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
        # Areas removed or purged: their old rows may still be there.
        self._removed: set[str] = set()

    def _area(self, area_name: str, stat_key: str) -> AreaSensors:
        """An area's state, new if it has none."""
        self._keys[area_name] = stat_key
        unfinished = {WHOLE_AREA} if stat_key in self._removed else set[str]()
        return self._areas.setdefault(area_name, AreaSensors(unfinished=unfinished))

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
            restored = (
                SensorHourAccumulator.from_dict(cast(dict[str, object], accumulator))
                if isinstance(accumulator, dict)
                else SensorHourAccumulator()
            )
            # Downtime isn't observed time (#891).
            restored.last_tick = None
            state = AreaSensors(
                accumulator=restored,
                seeded=data.get("seeded") is True,
                sensors=_ids(data.get("sensors")),
                unfinished=_ids(data.get("unfinished")) or set(),
            )
            state.restore(
                data, lambda raw: SensorHourAccumulator.from_dict(raw).current
            )
            self._areas[name] = state

    async def async_save(self) -> None:
        """Save the hours in progress, seeded flags and seeded sensors."""
        await self._store.async_save(
            keyed_store_data(
                {
                    self._keys.get(name, name): {
                        "accumulator": a.accumulator.to_dict(),
                        "seeded": a.seeded,
                        "unfinished": sorted(a.unfinished),
                        **a.saved(SensorHours.to_dict),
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
        state = self._area(area_name, stat_key)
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
        state.hold(done, merge_sensor_hours)
        if state.ready and recorder_ready(self.hass):
            state.send(
                self.hass,
                _series_of(state, stat_key, area_name),
                state.values,
                state.accumulator.hour,
                skip_zero=True,
            )

    async def async_prepare(
        self,
        area_name: str,
        stat_key: str,
        sensors: LearnableSensors,
        now: datetime,
        seed: SensorSeed,
    ) -> None:
        """Make an area's statistics ready: read the rows, seed if need be, flush.

        A learnable sensor the area didn't have when it was seeded (added
        since) is seeded on its own, so it learns from its history. So is one
        whose rows were there and are gone.
        """
        if not recorder_ready(self.hass):
            return
        state = self._area(area_name, stat_key)
        learnable = {*sensors.binary, *sensors.numeric}
        series = _series_of(state, stat_key, area_name, sensors)
        renames = state.renames

        def outdated() -> bool:
            # Removed, purged, or a sensor renamed: ``sensors`` has its old
            # id, so the next analysis carries on.
            return self._areas.get(area_name) is not state or state.renames != renames

        found = await state.async_read_back(self.hass, series)
        if found is None or outdated():
            return
        if state.unfinished and state.landed(series, found):
            # Only what was looked for was seen to land. A sensor out of the
            # area is still to be seeded if it comes back.
            away = state.covered - learnable - {WHOLE_AREA}
            state.covered = state.covered - away
            state.unfinished = state.unfinished | away
            await self._async_seeded(state, area_name, stat_key)
            if outdated():
                return
        lost = {e for e, _kind in state.lost(series, found)}
        replace = state.unfinished | lost
        whole = WHOLE_AREA in lost or state.never_seeded(found)
        if whole:
            if state.seeded:
                warn_lost(area_name, "every sensor")
        elif gone := lost & (state.sensors or set()):
            warn_lost(area_name, ", ".join(sorted(gone)))
        if whole or WHOLE_AREA in replace:
            await self._async_seed(state, area_name, stat_key, now, sensors, seed)
            return
        state.seeded = True
        # A sensor with rows (any one of its series: zero hours aren't
        # written) has its history, even if it left the area and came back,
        # so it carries on from them. Sensors that left are forgotten, so
        # one coming back is checked again.
        with_rows = {entity for entity, _kind in found}
        state.sensors = (((state.sensors or set()) | with_rows) & learnable) - replace
        await state.async_flush(
            self.hass,
            series,
            found,
            state.values,
            state.accumulator.hour,
            skip_zero=True,
        )
        if outdated():
            return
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
            return replace(
                sensors,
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

        now = seed_cutoff(state.accumulator.last_tick, now)
        current_hour = hour_start(now)
        # The live totals at the seed's cut-off, and the hours they complete
        # while it loads: the area writes those without the new sensors.
        before = state.accumulator.snapshot()
        state.start_seed(set(new))
        state.rolled = {}
        try:
            hours, current = await seed(now, subset_of(new))
            # Saved before anything is written, as for the prior's seed.
            await self.async_save()
            area = {_AREA_KEY: series_for(stat_key, area_name, [], [])[_AREA_KEY]}
            counted = await async_read_series(
                self.hass, area, datetime.fromtimestamp(0, tz=UTC)
            )
        finally:
            # After the last wait: an hour can end during any of them.
            rolled, state.rolled = state.rolled or {}, None
        if self._areas.get(area_name) is not state:
            return
        first = min(counted, default=current_hour)
        if any(row.occupied > 0 and hour < first for hour, row in hours.items()):
            # 2026.12.1 to 2026.12.3 only began to count the area's occupied
            # time when it was added (#1049), and took every sensor's earlier
            # activity for an empty room's. The area then has these hours,
            # so this can't happen twice.
            _LOGGER.info(
                "Area %s was occupied before its statistics say; seeding all "
                "of its sensors again",
                area_name,
            )
            await self._async_seed(state, area_name, stat_key, now, sensors, seed)
            return
        # A sensor renamed while its history loaded is left out: its new id
        # is seeded on its own at the next analysis.
        new &= state.covered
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
        if not await state.async_replace(self.hass, series, values, skip_zero=True):
            _warn_not_landed(area_name)
            return
        await self._async_seeded(state, area_name, stat_key)

    async def _async_seeded(
        self, state: AreaSensors, area_name: str, stat_key: str
    ) -> None:
        """Note that a seed is complete, once it's in the recorder."""
        if self._areas.get(area_name) is not state:
            return
        # Any renamed meanwhile is still to be seeded, under its new id.
        seeded = state.covered
        if WHOLE_AREA in seeded:
            state.seeded = True
            self._removed.discard(stat_key)
        state.sensors = (state.sensors or set()) | (seeded - {WHOLE_AREA})
        state.unfinished = state.unfinished - seeded
        await self.async_save()
        _LOGGER.info(
            "Sensor statistics for area %s seeded: %s",
            area_name,
            ", ".join(sorted(state.sensors)),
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
        """Seed the whole area, in place of any rows there."""
        state.seeded = False
        learnable = {*sensors.binary, *sensors.numeric}
        # Sensors out of the area for now: this doesn't replace their rows,
        # which may be a part of an interrupted seed.
        away = (state.sensors or set()) - learnable
        state.start_seed({WHOLE_AREA, *learnable})
        state.unfinished = state.unfinished | away
        now = seed_cutoff(state.accumulator.last_tick, now)
        current_hour = hour_start(now)
        # The live totals at the seed's cut-off: ticks counted while it
        # loads are kept on top of it, not lost.
        before = state.accumulator.snapshot()
        hours, current = await seed(now, sensors)
        if self._areas.get(area_name) is not state:
            return
        # Saved before anything is written, as for the prior's seed.
        await self.async_save()
        if self._areas.get(area_name) is not state:
            return
        completed = {h: v for h, v in hours.items() if h < current_hour}
        # Hours held while not seeded: those up to the cut-off are the
        # seed's; any completed since are live, after it.
        rolled = {h: v for h, v in state.pending.items() if h >= current_hour}
        completed.update(
            state.accumulator.hand_over(current_hour, current, before, rolled)
        )
        state.sensors = state.covered - {WHOLE_AREA}
        state.pending = {}
        if not await state.async_replace(
            self.hass,
            series_for(stat_key, area_name, list(sensors.binary), sensors.numeric),
            {hour: state.values(row) for hour, row in completed.items()},
            skip_zero=True,
        ):
            _warn_not_landed(area_name)
            return
        await self._async_seeded(state, area_name, stat_key)

    async def async_likelihoods(
        self,
        area_name: str,
        stat_key: str,
        sensors: LearnableSensors,
        now: datetime,
    ) -> dict[str, dict[str, Any]] | None:
        """Each learnable sensor's likelihood results, or ``None`` if not ready.

        Binary sensors get ``prob_given_true``, ``prob_given_false`` and
        ``analysis_error``; numeric sensors the correlation
        result fields. Both are what ``Entity.update_binary_likelihoods``
        and ``Entity.update_correlation`` take.
        """
        state = self._areas.get(area_name)
        if state is None or not state.ready or not recorder_ready(self.hass):
            return None
        if state.sensors is not None:
            # A sensor not seeded yet keeps what it has until it is.
            sensors = replace(
                sensors,
                binary={e: s for e, s in sensors.binary.items() if e in state.sensors},
                numeric=[e for e in sensors.numeric if e in state.sensors],
            )
        window_start = now - timedelta(days=LIKELIHOOD_WINDOW_DAYS)
        # Before the await: an hour rolling over meanwhile would otherwise
        # hand over totals from after ``now``.
        current = state.accumulator.current
        # A just-completed hour is queued, not committed: wait for it (#893).
        _ = await async_recorder_settled(self.hass)
        series = series_for(stat_key, area_name, list(sensors.binary), sensors.numeric)
        values = await async_read_series(self.hass, series, hour_start(window_start))
        if self._areas.get(area_name) is not state:
            return None  # Removed or purged meanwhile.
        # Anything it still hasn't got is counted from here.
        for hour, totals in state.pending.items():
            held = values.get(hour, {})
            counted = fuller(held, state.values(totals), state.measure)
            waiting = {k: v for k, v in counted.items() if v and k in series}
            if waiting:
                values[hour] = held | waiting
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
            pending.renames += 1
            if pending.unfinished:
                # The rows moved may be part of a seed, so they're not taken
                # for all of it at the next analysis (#721).
                pending.awaited = None
            # A seed in flight covers neither id any more.
            pending.covered = pending.covered - {old, new}
            if {old, WHOLE_AREA} & pending.unfinished:
                pending.unfinished = (pending.unfinished - {old}) | {new}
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
            _ = await async_recorder_settled(self.hass)
            _LOGGER.warning(
                "Statistics of %s not all moved to %s in area %s; "
                "it will be seeded again",
                old,
                new,
                area_name,
            )
            return
        state = self._areas.get(area_name)
        if state is not pending:
            # Removed or purged while they moved.
            clear_series(self.hass, [spec.statistic_id for spec in moves.values()])
        elif state is not None:
            state.renames += 1
            state.accumulator.rename(old, new)
            if state.sums is not None:
                state.sums = {
                    ((new if entity == old else entity), kind): value
                    for (entity, kind), value in state.sums.items()
                }
            if state.known is not None:
                state.known = {
                    (moves[k].statistic_id if k in moves else k): v
                    for k, v in state.known.items()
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
            if new in state.unfinished:
                # The rows are under the new id now, and so must the mark be.
                await self.async_save()

    def remove(self, area_name: str, stat_key: str, entity_ids: Sequence[str]) -> None:
        """Forget an area and delete its sensor statistics."""
        _ = self._areas.pop(area_name, None)
        _ = self._keys.pop(area_name, None)
        self._removed.add(stat_key)
        if recorder_ready(self.hass):
            clear_series(self.hass, statistic_ids(stat_key, entity_ids))


def statistic_ids(stat_key: str, entity_ids: Sequence[str]) -> list[str]:
    """Every sensor statistic id an area with these entities could have."""
    series = series_for(stat_key, "", entity_ids, entity_ids)
    return [spec.statistic_id for spec in series.values()]
