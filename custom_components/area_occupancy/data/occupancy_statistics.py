"""Hourly occupancy statistics: the prior's inputs without the database (#500).

The database prior is fully determined by two series per area:

* occupied seconds (the live ground truth, :mod:`.ground_truth`), and
* observed seconds: when a motion sensor of the area was reporting, plus
  any occupied time, minus time the household was away (#574, #584).

The global prior is ``occupied / observed`` over the learning window, and
each of the 168 weekly slots is the same ratio over the hours that fall in
it (local wall clock), with the number of distinct weeks behind it.

This module keeps those two series as hourly totals, which Home Assistant
stores as long-term statistics (running sums, one row per hour). This file
holds the pure arithmetic, so it can be checked against the database's own
functions; reading and writing the recorder lives beside it.

Hours are UTC hours, as long-term statistics are. A slot is the local hour
an hour starts in, which is exact wherever the UTC offset is a whole number
of hours; in a half-hour zone each UTC hour is attributed to the local hour
it starts in.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from ..const import (
    MAX_PRIOR,
    MIN_PRIOR,
    PRIOR_WARMUP_MIN_SPAN_HOURS,
    TIME_PRIOR_MAX_BOUND,
    TIME_PRIOR_MIN_BOUND,
)
from ..time_utils import ensure_utc_datetime, to_local

HOUR = timedelta(hours=1)

Span = tuple[datetime, datetime]
# hour start (UTC) -> (occupied seconds, observed seconds)
HourlyTotals = dict[datetime, tuple[float, float]]
SlotKey = tuple[int, int]  # (weekday, hour) in local time


def hour_start(moment: datetime) -> datetime:
    """The UTC hour ``moment`` falls in."""
    return ensure_utc_datetime(moment).replace(minute=0, second=0, microsecond=0)


def seconds_per_hour(spans: Iterable[Span]) -> dict[datetime, float]:
    """How many seconds of ``spans`` fall in each UTC hour.

    The spans are assumed not to overlap (merge them first).
    """
    totals: dict[datetime, float] = {}
    for raw_start, raw_end in spans:
        start = ensure_utc_datetime(raw_start)
        end = ensure_utc_datetime(raw_end)
        current = start
        while current < end:
            bucket = hour_start(current)
            step_end = min(end, bucket + HOUR)
            totals[bucket] = (
                totals.get(bucket, 0.0) + (step_end - current).total_seconds()
            )
            current = step_end
    return totals


def hourly_totals(occupied: Iterable[Span], observed: Iterable[Span]) -> HourlyTotals:
    """Combine occupied and observed spans into per-hour totals.

    Args:
        occupied: Occupied spans within the observed time, merged.
        observed: Observed spans (occupied time included), merged.

    Returns:
        Every hour with observed time, mapped to its two totals.
    """
    occupied_by_hour = seconds_per_hour(occupied)
    observed_by_hour = seconds_per_hour(observed)
    return {
        bucket: (min(occupied_by_hour.get(bucket, 0.0), seen), seen)
        for bucket, seen in observed_by_hour.items()
        if seen > 0
    }


@dataclass(frozen=True)
class PriorsFromHours:
    """What the hourly totals say about an area's prior."""

    # None until the window holds PRIOR_WARMUP_MIN_SPAN_HOURS of observed time.
    global_prior: float | None
    time_priors: dict[SlotKey, float]
    data_points: dict[SlotKey, int]
    observed_seconds: float
    occupied_seconds: float


def priors_from_hours(
    hours: Mapping[datetime, tuple[float, float]],
    window_start: datetime,
    now: datetime,
    current: tuple[float, float] = (0.0, 0.0),
) -> PriorsFromHours:
    """The global prior and the weekly time priors, as the database computes them.

    Mirrors ``PriorAnalyzer.calculate_and_update_prior`` and
    ``compute_slot_priors``: the global prior counts every hour in the
    window and the hour in progress; the weekly slots count completed hours
    only, so the present hour can't rewrite its own slot.

    Args:
        hours: Completed hours' ``(occupied, observed)`` seconds.
        window_start: Start of the learning window. Hours that start before
            it are left out, so the window starts on an hour boundary.
        now: The time of the calculation.
        current: The hour in progress, ``(occupied, observed)`` so far.

    Returns:
        The priors, clamped to the database's bounds.
    """
    start = ensure_utc_datetime(window_start)
    current_hour = hour_start(now)
    occupied_total = 0.0
    observed_total = 0.0
    slot_occupied: dict[SlotKey, float] = {}
    slot_observed: dict[SlotKey, float] = {}
    slot_weeks: dict[SlotKey, set[tuple[int, int]]] = {}
    for raw_bucket, (occupied, observed) in hours.items():
        bucket = ensure_utc_datetime(raw_bucket)
        if bucket < start or bucket >= current_hour or observed <= 0:
            continue
        occupied = min(occupied, observed)
        occupied_total += occupied
        observed_total += observed
        local = to_local(bucket)
        key = (local.weekday(), local.hour)
        slot_occupied[key] = slot_occupied.get(key, 0.0) + occupied
        slot_observed[key] = slot_observed.get(key, 0.0) + observed
        year, week, _ = local.isocalendar()
        slot_weeks.setdefault(key, set()).add((year, week))

    current_occupied, current_observed = current
    if current_observed > 0:
        occupied_total += min(current_occupied, current_observed)
        observed_total += current_observed

    global_prior: float | None = None
    if observed_total >= PRIOR_WARMUP_MIN_SPAN_HOURS * 3600:
        global_prior = max(MIN_PRIOR, min(MAX_PRIOR, occupied_total / observed_total))

    time_priors = {
        key: max(
            TIME_PRIOR_MIN_BOUND,
            min(TIME_PRIOR_MAX_BOUND, slot_occupied.get(key, 0.0) / observed),
        )
        for key, observed in slot_observed.items()
        if observed > 0
    }
    data_points = {key: len(slot_weeks[key]) for key in time_priors}
    return PriorsFromHours(
        global_prior=global_prior,
        time_priors=time_priors,
        data_points=data_points,
        observed_seconds=observed_total,
        occupied_seconds=occupied_total,
    )


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    """A UTC datetime, for readable tests and seeding."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC)
