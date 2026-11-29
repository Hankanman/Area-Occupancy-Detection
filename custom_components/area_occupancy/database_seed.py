"""One-off copy of ``area_occupancy.db``'s history into statistics (#500).

When the statistics take over from the database, each area's history is
replayed from the database once, so the values computed from statistics
equal the database's at that moment and learning carries on live.

Everything that reads the database for that copy lives here and only here.
The statistics modules take a seed callable and know nothing about SQLite,
and the coordinator is the only module that imports this one, so 2027.1.1
can delete it together with the database. The arithmetic is kept apart
from the reads, as pure functions, so it can be tested without a database.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from .const import DEFAULT_LOOKBACK_DAYS, RETENTION_RAW_NUMERIC_SAMPLES_DAYS
from .data.analysis import observed_coverage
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
from .db.transitions import load_adjacency_snapshot
from .db.utils import (
    get_occupied_intervals_for_analysis,
    is_timestamp_in_prepared_intervals,
    merge_with_tolerance,
    prepare_occupied_intervals,
    subtract_intervals,
)
from .time_utils import ensure_utc_datetime, from_db_utc, to_db_utc
from .utils import map_binary_state_to_semantic

if TYPE_CHECKING:
    from .coordinator import AreaOccupancyCoordinator

Span = tuple[datetime, datetime]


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
    coordinator: AreaOccupancyCoordinator, area_name: str, now: datetime
) -> tuple[HourlyTotals, HourTotals]:
    """Read an area's prior history from the database and turn it into hours."""
    start = hour_start(now - timedelta(days=DEFAULT_LOOKBACK_DAYS))
    hass = coordinator.hass
    occupied = await hass.async_add_executor_job(
        coordinator.db.get_occupied_intervals, area_name, start
    )
    observed = await hass.async_add_executor_job(
        coordinator.db.get_observed_intervals, area_name, start
    )
    return prior_hours(occupied, observed, coordinator.away_spans, start, now)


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
    coordinator: AreaOccupancyCoordinator,
    area_name: str,
    binary: Mapping[str, Sequence[str]],
    numeric: Sequence[str],
    now: datetime,
) -> SensorHistory:
    """Read what the likelihood analysis would read (blocking, executor).

    Args:
        coordinator: The coordinator.
        area_name: The area.
        binary: Binary sensors and their active states.
        numeric: Numeric sensors.
        now: End of the window.
    """
    db = coordinator.db
    entry_id = coordinator.entry_id
    start = now - timedelta(days=LIKELIHOOD_WINDOW_DAYS)
    occupied = get_occupied_intervals_for_analysis(db, area_name, start, now)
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
    coordinator: AreaOccupancyCoordinator,
) -> dict[str, dict[int, dict[str, float]]] | None:
    """The database's transition counts, keyed like the live learner's.

    Read right after the database's own transition step has decayed and
    updated them, so they are current to now. ``None`` on a database error.
    """
    snapshot = await coordinator.hass.async_add_executor_job(
        load_adjacency_snapshot, coordinator.db, coordinator.entry_id
    )
    if snapshot is None:
        return None
    return {
        f"{from_area}|{mid_area}": {h: dict(t) for h, t in by_hour.items()}
        for (from_area, mid_area), by_hour in snapshot.counts.items()
    }


async def async_sensor_seed(
    coordinator: AreaOccupancyCoordinator,
    area_name: str,
    binary: Mapping[str, Sequence[str]],
    numeric: Sequence[str],
    now: datetime,
) -> tuple[dict[datetime, SensorHours], SensorHours]:
    """Read an area's sensor history from the database and turn it into hours."""
    history = await coordinator.hass.async_add_executor_job(
        read_sensor_history, coordinator, area_name, binary, numeric, now
    )
    return sensor_hours(history, now)
