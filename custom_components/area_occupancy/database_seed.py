"""Seeding statistics and Stores from a throwaway database (#500, #721).

AOD runs on Home Assistant's long-term statistics and its own Stores. Each
series starts from a seed: the history so far, computed exactly as the old
database computed it, so the values from statistics equal the database's
at the moment they take over and learning carries on live.

The seed is computed in a **throwaway** database, never the real one:

* On the upgrade, ``area_occupancy.db`` (and its write-ahead log) is copied
  file by file and the copy is caught up from the recorder, as the old
  hourly sync did. The real file is never opened, let alone written; it
  stays on disk untouched until a later release removes it.
* Afterwards (a new install, an area or sensor added later), the throwaway
  database starts empty and the same sync fills it from the recorder's
  history, as the old database backfilled a sensor it hadn't seen.

Everything that reads SQLite for this lives here and only here. The
statistics modules take a seed callable and know nothing about SQLite, so
the release that removes the database can replace this module with direct
recorder reads. The arithmetic is kept apart from the reads, as pure
functions, so it can be tested without a database.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import math
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any

from .const import (
    DB_NAME,
    DEFAULT_LOOKBACK_DAYS,
    RETENTION_RAW_NUMERIC_SAMPLES_DAYS,
    SEED_DB_NAME,
)
from .data.analysis import observed_coverage
from .data.entity_type import CorrelationType
from .data.likelihood_statistics import (
    LIKELIHOOD_WINDOW_DAYS,
    BinaryHour,
    NumericHour,
    SensorHours,
)
from .data.occupancy_statistics import (
    HourlyTotals,
    HourTotals,
    hour_start,
    hourly_totals,
    seconds_per_hour,
)
from .db.correlation import convert_hourly_aggregates_to_samples
from .db.transitions import load_adjacency_snapshot, record_transitions_for_entry
from .db.utils import (
    intersect_intervals,
    is_timestamp_in_prepared_intervals,
    merge_overlapping_intervals,
    merge_with_tolerance,
    prepare_occupied_intervals,
    subtract_intervals,
)
from .time_utils import ensure_utc_datetime, from_db_utc, to_db_utc
from .utils import map_binary_state_to_semantic

if TYPE_CHECKING:
    from .coordinator import AreaOccupancyCoordinator
    from .db.core import AreaOccupancyDB

_LOGGER = logging.getLogger(__name__)

Span = tuple[datetime, datetime]


def _sidecars(path: Path) -> list[Path]:
    """A database file and everything SQLite or AOD keeps beside it."""
    return [
        path,
        path.with_name(f"{path.name}-wal"),
        path.with_name(f"{path.name}-shm"),
        path.with_name(f"{path.name}-journal"),
        path.with_name(f"{path.name}.backup"),
    ]


def remove_seed_files(path: Path) -> None:
    """Delete the throwaway database and its sidecars (blocking)."""
    for file in _sidecars(path):
        file.unlink(missing_ok=True)


def copy_database(source: Path, target: Path) -> bool:
    """Copy the real database to ``target`` without opening it (blocking).

    The file and its write-ahead log are copied as files, so SQLite replays
    any committed pages still in the log into the copy when it is opened.
    Nothing ever opens ``source``, so it can't be changed.

    Returns:
        Whether there was a database to copy.
    """
    remove_seed_files(target)
    if not source.is_file():
        return False
    _ = shutil.copyfile(source, target)
    wal = source.with_name(f"{source.name}-wal")
    if wal.is_file():
        _ = shutil.copyfile(wal, target.with_name(f"{target.name}-wal"))
    return True


def forget_in_copy(db: AreaOccupancyDB, keys: frozenset[str]) -> None:
    """Delete forgotten areas from a copy of the old database (blocking).

    Its rows go by name: the names it has for those areas, and the ones they
    have now, as an area renamed since is looked up by its new name.

    Raises:
        RuntimeError: They couldn't be deleted, so the copy can't be used.
    """
    names = {
        name
        for name, area in db.coordinator.areas.items()
        if area.statistics_key in keys
    }
    with db.get_session() as session:
        names |= {
            name
            for (name,) in session.query(db.Areas.area_name).filter(
                db.Areas.area_id.in_(keys)
            )
        }
    for name in sorted(names):
        _ = db.delete_area_data(name)
    chains = db.AreaTransitions
    with db.get_session() as session:
        for area in (chains.from_area, chains.mid_area, chains.to_area):
            session.query(chains).filter(area.in_(names)).delete(
                synchronize_session=False
            )
        session.commit()
        if session.query(db.Areas).filter(db.Areas.area_name.in_(names)).count():
            raise RuntimeError("could not delete a purged area from the copy")


def real_database_path(coordinator: AreaOccupancyCoordinator) -> Path:
    """Where the old database lives (it may not exist)."""
    return Path(coordinator.hass.config.config_dir) / ".storage" / DB_NAME


@dataclass
class SeedSource:
    """The throwaway database seeds are read from, opened on first use.

    Args:
        coordinator: The coordinator.
        from_file: Start from a copy of the real database (the upgrade);
            otherwise start empty and fill from the recorder.
        forget_areas: Areas forgotten since the upgrade began, by statistics
            key: their rows are deleted from the copy before it is read.
    """

    coordinator: AreaOccupancyCoordinator
    from_file: bool
    forget_areas: frozenset[str] = frozenset()
    _db: AreaOccupancyDB | None = field(default=None, init=False)
    _caught_up: bool = field(default=False, init=False)
    # Started empty: the sensors whose history has been read so far.
    _synced: set[str] = field(default_factory=set, init=False)
    copied: bool = field(default=False, init=False)
    # Opening and closing take turns: a purge closing the source while it is
    # being copied would otherwise delete the copy under the open.
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    @property
    def path(self) -> Path:
        """The throwaway database's path."""
        return real_database_path(self.coordinator).with_name(SEED_DB_NAME)

    @property
    def opened(self) -> bool:
        """Whether the throwaway database exists yet."""
        return self._db is not None

    async def async_open(self) -> AreaOccupancyDB:
        """Create the throwaway database (a copy, or empty), not yet caught up."""
        async with self._lock:
            if self._db is not None:
                return self._db
            # Imported here: only seeding needs the database code.
            from .db.core import AreaOccupancyDB  # noqa: PLC0415

            coordinator = self.coordinator
            source = real_database_path(coordinator)
            path = self.path
            from_file = self.from_file
            forget = self.forget_areas

            def build() -> tuple[AreaOccupancyDB, bool]:
                # All of it blocks (copying, mkdir, opening SQLite).
                copied = False
                if from_file:
                    copied = copy_database(source, path)
                else:
                    remove_seed_files(path)
                db = AreaOccupancyDB(coordinator, db_path=path)
                db.initialize_database()
                if copied and forget:
                    forget_in_copy(db, forget)
                return db, copied

            db, self.copied = await coordinator.hass.async_add_executor_job(build)
            self._db = db
            _LOGGER.debug(
                "Seed database opened (%s)",
                "a copy of the old database" if self.copied else "empty",
            )
            return db

    async def async_database(
        self, entity_ids: Sequence[str] | None = None
    ) -> AreaOccupancyDB:
        """The throwaway database, caught up from the recorder to now.

        Catching up is what the old database's hourly analysis did before
        it computed anything: record the areas and sensors, read the
        recorder's history since its last sync (ten days for a sensor it
        has never seen), and learn the area transitions since.

        Args:
            entity_ids: The sensors the seed needs. Started empty, only
                their history is read (a sensor added to one area doesn't
                read the whole house's); ``None`` reads every sensor and
                learns the transitions. A copy of the old database is
                always caught up in full, as the old hourly sync was.
        """
        db = await self.async_open()
        if self._caught_up:
            return db
        try:
            return await self._async_catch_up(db, entity_ids)
        except BaseException:
            # A catch-up that failed part way can leave the copy with a gap
            # a retry wouldn't fill (intervals committed, numeric samples
            # not, and the next sync starts after them). Start the next seed
            # from a fresh copy instead.
            await self.async_close()
            raise

    async def _async_catch_up(
        self, db: AreaOccupancyDB, entity_ids: Sequence[str] | None
    ) -> AreaOccupancyDB:
        hass = self.coordinator.hass
        if not self._synced:
            await hass.async_add_executor_job(db.save_data)
        if self.copied or entity_ids is None:
            await db.sync_states()
            _ = await hass.async_add_executor_job(
                record_transitions_for_entry, db, self.coordinator.entry_id
            )
            self._caught_up = True
            return db
        needed = set(entity_ids) - self._synced
        if needed:
            await db.sync_states(only=needed)
            self._synced |= needed
        return db

    async def async_close(self) -> None:
        """Close and delete the throwaway database."""
        async with self._lock:
            db, self._db = self._db, None
            self._caught_up = False
            self._synced = set()
            self.copied = False
            path = self.path

            def close() -> None:
                if db is not None:
                    engine = getattr(db, "engine", None)
                    if engine is not None:
                        engine.dispose(close=True)
                remove_seed_files(path)

            await self.coordinator.hass.async_add_executor_job(close)


# --- Saved state (the upgrade only) ---


def read_saved_state(db: AreaOccupancyDB) -> dict[str, dict[str, Any]]:
    """What the old database restored at startup, per area name (blocking).

    The same reads its ``load_data`` made: each area's creation time, its
    last global prior and weekly slots, and each sensor's saved row and
    newest correlation (a binary likelihood preferred).
    """
    # Imported here: only the upgrade reads saved state.
    from .db.operations import convert_correlation_to_dict  # noqa: PLC0415
    from .db.queries import (  # noqa: PLC0415
        get_area_created_at,
        get_global_prior,
        get_stored_time_priors,
    )

    entry_id = db.coordinator.entry_id
    result: dict[str, dict[str, Any]] = {}
    for area_name in db.coordinator.get_area_names():
        entities: dict[str, dict[str, Any]] = {}
        correlations: dict[str, dict[str, Any]] = {}
        with db.get_session() as session:
            for row in (
                session.query(db.Entities)
                .filter_by(area_name=area_name)
                .order_by(db.Entities.entity_id)
                .all()
            ):
                entities[row.entity_id] = {
                    "prob_given_true": row.prob_given_true,
                    "prob_given_false": row.prob_given_false,
                    "last_updated": from_db_utc(row.last_updated)
                    if row.last_updated is not None
                    else None,
                    "is_decaying": bool(row.is_decaying),
                    "decay_start": from_db_utc(row.decay_start)
                    if row.decay_start is not None
                    else None,
                    "evidence": row.evidence,
                }
            for corr in (
                session.query(db.Correlations)
                .filter_by(area_name=area_name)
                .order_by(db.Correlations.calculation_date.desc())
                .all()
            ):
                kept = correlations.get(corr.entity_id)
                if kept is None or (
                    corr.correlation_type == CorrelationType.BINARY_LIKELIHOOD
                    and kept.get("correlation_type")
                    != CorrelationType.BINARY_LIKELIHOOD
                ):
                    correlations[corr.entity_id] = convert_correlation_to_dict(corr)
        result[area_name] = {
            "created_at": get_area_created_at(db, area_name),
            "global_prior": get_global_prior(db, area_name),
            "time_priors": get_stored_time_priors(db, entry_id, area_name),
            "entities": entities,
            "correlations": correlations,
        }
    return result


# --- The prior ---


def prior_hours(
    occupied: Sequence[Span],
    observed: Sequence[Span],
    away: Sequence[Span],
    start: datetime,
    now: datetime,
) -> tuple[HourlyTotals, HourTotals]:
    """The prior's hours from the database's spans, as its prior counts them.

    Returns:
        The completed hours, and the hour in progress.
    """
    coverage, occupied_in_coverage = observed_coverage(
        list(observed), list(occupied), start, now, away
    )
    hours = hourly_totals(occupied_in_coverage, coverage)
    current_hour = hour_start(now)
    current = hours.pop(current_hour, HourTotals(0.0, 0.0))
    return {h: v for h, v in hours.items() if h < current_hour}, current


async def async_prior_seed(
    coordinator: AreaOccupancyCoordinator,
    db: AreaOccupancyDB,
    area_name: str,
    now: datetime,
) -> tuple[HourlyTotals, HourTotals]:
    """Read an area's prior history from the database and turn it into hours."""
    start = hour_start(now - timedelta(days=DEFAULT_LOOKBACK_DAYS))
    hass = coordinator.hass
    occupied = await hass.async_add_executor_job(
        db.get_occupied_intervals, area_name, start
    )
    observed = await hass.async_add_executor_job(
        db.get_observed_intervals, area_name, start
    )
    return prior_hours(occupied, observed, coordinator.away_spans, start, now)


# --- Zones (All Areas, floors) ---


def zone_hours(
    member_occupied: Sequence[Sequence[Span]],
    member_observed: Sequence[Sequence[Span]],
    away: Sequence[Span],
    start: datetime,
    now: datetime,
) -> tuple[HourlyTotals, HourTotals]:
    """A zone's prior hours, as the old zone prior counted them (#557).

    The zone is occupied whenever any member room is (the union of their
    occupied spans), and watched only while every member is (the
    intersection of their observed spans), plus any occupied time; away
    time is left out of both. This is ``compute_zone_priors``' arithmetic,
    turned into hours.

    Returns:
        The completed hours, and the hour in progress.
    """
    begin = ensure_utc_datetime(start)
    end = ensure_utc_datetime(now)
    union = merge_overlapping_intervals(
        [
            (max(ensure_utc_datetime(a), begin), min(ensure_utc_datetime(b), end))
            for spans in member_occupied
            for a, b in spans
            if ensure_utc_datetime(b) > begin and ensure_utc_datetime(a) < end
        ]
    )
    shared: list[Span] = [(begin, end)]
    for spans in member_observed:
        shared = intersect_intervals(shared, merge_overlapping_intervals(list(spans)))
    coverage, occupied = observed_coverage(shared, union, begin, end, away)
    hours = hourly_totals(occupied, coverage)
    current_hour = hour_start(now)
    current = hours.pop(current_hour, HourTotals(0.0, 0.0))
    return {h: v for h, v in hours.items() if h < current_hour}, current


async def async_zone_seed(
    coordinator: AreaOccupancyCoordinator,
    db: AreaOccupancyDB,
    area_names: Sequence[str],
    now: datetime,
) -> tuple[HourlyTotals, HourTotals]:
    """Read a zone's members' history from the database and turn it into hours."""
    start = hour_start(now - timedelta(days=DEFAULT_LOOKBACK_DAYS))
    hass = coordinator.hass
    occupied = [
        await hass.async_add_executor_job(db.get_occupied_intervals, name, start)
        for name in area_names
    ]
    observed = [
        await hass.async_add_executor_job(db.get_observed_intervals, name, start)
        for name in area_names
    ]
    return zone_hours(occupied, observed, coordinator.away_spans, start, now)


# --- The likelihoods ---


@dataclass(frozen=True)
class SensorHistory:
    """What the database holds for the likelihoods of one area."""

    occupied: Sequence[Span]
    # entity id -> (active spans, spans with any recorded state)
    binary: Mapping[str, tuple[Sequence[Span], Sequence[Span]]]
    # entity id -> samples, as the database's analysis sees them
    numeric: Mapping[str, Sequence[tuple[datetime, float]]]


def sensor_hours(
    history: SensorHistory, now: datetime
) -> tuple[dict[datetime, SensorHours], SensorHours]:
    """Sensor hours from the database's history, as its analysis counts it.

    Binary sensors are split by overlap with the occupied spans; a numeric
    sample goes to the class of the instant it was taken (end exclusive),
    exactly as ``db.correlation`` does.

    Returns:
        The completed hours, and the hour in progress.
    """
    occupied = merge_with_tolerance(list(history.occupied), timedelta(0))
    occupied_hours = seconds_per_hour(occupied)
    binary: dict[datetime, dict[str, BinaryHour]] = {}
    for entity_id, (active, reported) in history.binary.items():
        active = merge_with_tolerance(list(active), timedelta(0))
        reported = merge_with_tolerance(list(reported), timedelta(0))
        busy = seconds_per_hour(
            subtract_intervals(active, subtract_intervals(active, occupied))
        )
        idle = seconds_per_hour(subtract_intervals(active, occupied))
        seen = seconds_per_hour(reported)
        for hour in set(busy) | set(idle) | set(seen):
            binary.setdefault(hour, {})[entity_id] = BinaryHour(
                busy.get(hour, 0.0), idle.get(hour, 0.0), seen.get(hour, 0.0)
            )
    starts, ends = prepare_occupied_intervals(list(history.occupied))
    numeric: dict[datetime, dict[str, list[float]]] = {}
    for entity_id, samples in history.numeric.items():
        for at, value in samples:
            if not math.isfinite(value):
                continue
            row = numeric.setdefault(hour_start(at), {}).setdefault(
                entity_id, [0.0] * 6
            )
            offset = 0 if is_timestamp_in_prepared_intervals(at, starts, ends) else 3
            row[offset] += 1
            row[offset + 1] += value
            row[offset + 2] += value * value
    hours = {
        hour: SensorHours(
            occupied=occupied_hours.get(hour, 0.0),
            binary=binary.get(hour, {}),
            numeric={k: NumericHour(*v) for k, v in numeric.get(hour, {}).items()},
        )
        for hour in set(occupied_hours) | set(binary) | set(numeric)
    }
    current_hour = hour_start(now)
    current = hours.pop(current_hour, SensorHours(0.0, {}, {}))
    return {h: v for h, v in hours.items() if h < current_hour}, current


def read_sensor_history(
    db: AreaOccupancyDB,
    area_name: str,
    binary: Mapping[str, Sequence[str]],
    numeric: Sequence[str],
    now: datetime,
) -> SensorHistory:
    """Read what the likelihood analysis would read (blocking, executor).

    Args:
        db: The (throwaway) database.
        area_name: The area.
        binary: Binary sensors and their active states.
        numeric: Numeric sensors.
        now: End of the window.
    """
    entry_id = db.coordinator.entry_id
    start = now - timedelta(days=LIKELIHOOD_WINDOW_DAYS)
    # From the sensors' own rows: the old analysis kept these spans in a cache,
    # but that is only as fresh as its last run and gone for a purged area.
    occupied = [
        (max(begin, start), min(end, now))
        for begin, end in db.get_occupied_intervals(area_name, start)
        if begin < now and end > start
    ]
    binary_history: dict[str, tuple[list[Span], list[Span]]] = {}
    numeric_history: dict[str, list[tuple[datetime, float]]] = {}
    raw_cutoff = max(start, now - timedelta(days=RETENTION_RAW_NUMERIC_SAMPLES_DAYS))
    with db.get_session() as session:
        for entity_id, active_states in binary.items():
            rows = (
                session.query(db.Intervals)
                .filter(
                    db.Intervals.entry_id == entry_id,
                    db.Intervals.area_name == area_name,
                    db.Intervals.entity_id == entity_id,
                    db.Intervals.start_time < to_db_utc(now),
                    db.Intervals.end_time > to_db_utc(start),
                )
                .all()
            )
            active: list[Span] = []
            reported: list[Span] = []
            for row in rows:
                span = (
                    max(from_db_utc(row.start_time), ensure_utc_datetime(start)),
                    min(from_db_utc(row.end_time), ensure_utc_datetime(now)),
                )
                if span[0] >= span[1]:
                    continue
                reported.append(span)
                if map_binary_state_to_semantic(row.state, list(active_states)) in (
                    active_states
                ):
                    active.append(span)
            binary_history[entity_id] = (active, reported)
        for entity_id in numeric:
            rows = (
                session.query(db.NumericSamples)
                .filter(
                    db.NumericSamples.entry_id == entry_id,
                    db.NumericSamples.area_name == area_name,
                    db.NumericSamples.entity_id == entity_id,
                    db.NumericSamples.timestamp >= to_db_utc(raw_cutoff),
                    db.NumericSamples.timestamp <= to_db_utc(now),
                )
                .all()
            )
            samples = [(from_db_utc(r.timestamp), float(r.value)) for r in rows]
            if start < raw_cutoff:
                samples.extend(
                    (s.timestamp, float(s.value))
                    for s in convert_hourly_aggregates_to_samples(
                        db, area_name, entity_id, start, raw_cutoff, session
                    )
                )
            numeric_history[entity_id] = samples
    return SensorHistory(occupied, binary_history, numeric_history)


# --- Transitions ---


async def async_transition_seed(
    coordinator: AreaOccupancyCoordinator, db: AreaOccupancyDB
) -> dict[str, dict[int, dict[str, float]]] | None:
    """The database's transition counts, keyed like the live learner's.

    Read after the catch-up has run the database's own transition step,
    which decays and updates them, so they are current to now. ``None`` on
    a database error.
    """
    snapshot = await coordinator.hass.async_add_executor_job(
        load_adjacency_snapshot, db, coordinator.entry_id
    )
    if snapshot is None:
        return None
    return {
        f"{from_area}|{mid_area}": {h: dict(t) for h, t in by_hour.items()}
        for (from_area, mid_area), by_hour in snapshot.counts.items()
    }


async def async_sensor_seed(
    coordinator: AreaOccupancyCoordinator,
    db: AreaOccupancyDB,
    area_name: str,
    binary: Mapping[str, Sequence[str]],
    numeric: Sequence[str],
    now: datetime,
) -> tuple[dict[datetime, SensorHours], SensorHours]:
    """Read an area's sensor history from the database and turn it into hours."""
    history = await coordinator.hass.async_add_executor_job(
        read_sensor_history, db, area_name, binary, numeric, now
    )
    return sensor_hours(history, now)
