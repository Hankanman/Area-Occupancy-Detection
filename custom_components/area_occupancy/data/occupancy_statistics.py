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
of hours. Where it isn't (India, Iran, parts of Australia), one UTC hour
spans two local hours and can't be split faithfully, so callers keep the
database's weekly slots there (:func:`whole_hour_offsets`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import math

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


def whole_hour_offsets(now: datetime) -> bool:
    """Whether local time is a whole number of hours from UTC, now and half a year ago.

    Only then does each UTC hour fall in exactly one local hour, so the
    weekly slots from hourly statistics match the database's. Checking
    half a year back catches either side of a clock change.
    """
    return all(
        (offset := to_local(moment).utcoffset()) is not None
        and offset.total_seconds() % 3600 == 0
        for moment in (now, now - timedelta(days=182))
    )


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
        window_start: Start of the learning window. Hours that end before
            it are left out; the hour it falls in counts for the part of it
            inside the window, pro rata.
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
        if bucket + HOUR <= start or bucket >= current_hour or observed <= 0:
            continue
        occupied = min(occupied, observed)
        if bucket < start:
            # The window starts mid-hour: keep the share inside it.
            share = (bucket + HOUR - start) / HOUR
            occupied *= share
            observed *= share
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


@dataclass
class HourAccumulator:
    """One area's live totals for the hour in progress (persisted as JSON).

    Each tick credits the time since the previous tick to the previous
    tick's state, split at hour boundaries. A gap longer than
    ``max_gap_seconds`` (Home Assistant was down) credits nothing, so it
    is neither occupied nor observed, as the database treats an outage.
    """

    hour: datetime | None = None
    occupied: float = 0.0
    observed: float = 0.0
    last_tick: datetime | None = None
    last_occupied: bool = False
    last_observed: bool = False

    def observe(
        self,
        now: datetime,
        *,
        occupied: bool,
        observed: bool,
        max_gap_seconds: float,
    ) -> HourlyTotals:
        """Record one tick and return any hours it completed.

        Args:
            now: The tick time.
            occupied: Whether the area is occupied now (the live label).
            observed: Whether the area is observed now (a motion sensor
                reporting or the area occupied, and the household not away).
            max_gap_seconds: Longest gap still credited.

        Returns:
            Completed hours, ``(occupied, observed)`` seconds, oldest first.
        """
        now = ensure_utc_datetime(now)
        completed: HourlyTotals = {}
        last = self.last_tick
        if last is not None and now > last:
            gap = (now - last).total_seconds()
            if gap <= max_gap_seconds:
                current = last
                while current < now:
                    bucket = hour_start(current)
                    step_end = min(now, bucket + HOUR)
                    self._roll(bucket, completed)
                    seconds = (step_end - current).total_seconds()
                    if self.last_observed or self.last_occupied:
                        self.observed += seconds
                        if self.last_occupied:
                            self.occupied += seconds
                    current = step_end
        self._roll(hour_start(now), completed)
        if last is None or now > last:
            self.last_tick = now
        self.last_occupied = occupied
        self.last_observed = observed
        return completed

    def _roll(self, bucket: datetime, completed: HourlyTotals) -> None:
        """Move to ``bucket``, handing over the previous hour if it ended."""
        if self.hour is None:
            self.hour = bucket
            return
        if bucket <= self.hour:
            return
        if self.observed > 0:
            completed[self.hour] = (min(self.occupied, self.observed), self.observed)
        self.hour = bucket
        self.occupied = 0.0
        self.observed = 0.0

    @property
    def current(self) -> tuple[float, float]:
        """The hour in progress, ``(occupied, observed)`` so far."""
        return (min(self.occupied, self.observed), self.observed)

    def to_dict(self) -> dict[str, object]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "hour": self.hour.isoformat() if self.hour else None,
            "occupied": self.occupied,
            "observed": self.observed,
            "last_tick": self.last_tick.isoformat() if self.last_tick else None,
            "last_occupied": self.last_occupied,
            "last_observed": self.last_observed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> HourAccumulator:
        """Restore from storage; a malformed payload starts afresh."""

        def when(key: str) -> datetime | None:
            raw = data.get(key)
            return (
                ensure_utc_datetime(datetime.fromisoformat(raw))
                if isinstance(raw, str)
                else None
            )

        def seconds(key: str) -> float:
            raw = data.get(key)
            value = float(raw) if isinstance(raw, int | float) else 0.0
            return value if math.isfinite(value) and value >= 0 else 0.0

        try:
            return cls(
                hour=when("hour"),
                occupied=seconds("occupied"),
                observed=seconds("observed"),
                last_tick=when("last_tick"),
                last_occupied=data.get("last_occupied") is True,
                last_observed=data.get("last_observed") is True,
            )
        except ValueError, OverflowError:
            return cls()


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    """A UTC datetime, for readable tests and seeding."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC)
