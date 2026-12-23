"""Hourly occupancy statistics: the prior's inputs without the database (#500).

The database prior is fully determined by two series per area:

* occupied seconds (the live ground truth, :mod:`.ground_truth`), and
* observed seconds: when a motion sensor of the area was reporting, plus
  any occupied time, minus time the household was away (#574, #584).

The global prior is ``occupied / observed`` over the learning window, and
each of the 168 weekly slots is the same ratio over the hours that fall in
it (local wall clock), with the number of distinct weeks behind it.

This module keeps those two series as hourly totals, which Home Assistant
stores as long-term statistics (running sums, one row per hour), with the
first half-hour of each kept as well. This file holds the pure arithmetic,
so it can be checked against the database's own functions; reading and
writing the recorder lives beside it.

Hours are UTC hours, as long-term statistics are. Slots are built from
half-hours, each counted in the local hour it starts in. That is exact
wherever local time is a whole number of half-hours from UTC, which covers
India, Iran, Newfoundland and central Australia as well as whole-hour
zones. Where it isn't (Nepal, the Chatham Islands), a half-hour spans two
local hours and is shared between them equally: close to the database's
minute-exact slots, though not identical (:func:`half_hour_offsets`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import math
from typing import NamedTuple

from homeassistant.util import dt as dt_util

from ..const import (
    MAX_PRIOR,
    MIN_PRIOR,
    OBSERVED_GAP_TOLERANCE_SECONDS,
    PRIOR_WARMUP_MIN_SPAN_HOURS,
    TIME_PRIOR_MAX_BOUND,
    TIME_PRIOR_MIN_BOUND,
)
from ..time_utils import ensure_utc_datetime, to_local

HOUR = timedelta(hours=1)
HALF_HOUR = timedelta(minutes=30)
QUARTER_HOUR = timedelta(minutes=15)

Span = tuple[datetime, datetime]
SlotKey = tuple[int, int]  # (weekday, hour) in local time


class HourTotals(NamedTuple):
    """One UTC hour's seconds, and the share of them in its first half-hour."""

    occupied: float
    observed: float
    first_occupied: float = 0.0
    first_observed: float = 0.0

    def halves(self, start: datetime) -> tuple[tuple[datetime, float, float], ...]:
        """The two half-hours as ``(start, occupied, observed)``."""
        return (
            (start, self.first_occupied, self.first_observed),
            (
                start + HALF_HOUR,
                max(0.0, self.occupied - self.first_occupied),
                max(0.0, self.observed - self.first_observed),
            ),
        )


# hour start (UTC) -> its totals
HourlyTotals = dict[datetime, HourTotals]


def _plus(a: HourTotals, b: HourTotals) -> HourTotals:
    return HourTotals(*(x + y for x, y in zip(a, b, strict=True)))


def _less(a: HourTotals, b: HourTotals) -> HourTotals:
    """``a - b``, never below zero."""
    return HourTotals(*(max(0.0, x - y) for x, y in zip(a, b, strict=True)))


def merge_hours(a: HourTotals, b: HourTotals) -> HourTotals:
    """One hour counted in two parts, around a change of the clock.

    Parts that don't fit in an hour can't both be right (the clock was
    wrong for one of them), so the fuller one is kept.
    """
    both = _plus(a, b)
    if all(observed <= 1800 for _, _, observed in both.halves(datetime.min)):
        return both
    return max(a, b, key=lambda totals: totals.observed)


def hour_start(moment: datetime) -> datetime:
    """The UTC hour ``moment`` falls in."""
    return ensure_utc_datetime(moment).replace(minute=0, second=0, microsecond=0)


def clock_went_back(
    now: datetime,
    last_tick: datetime | None,
    hour: datetime | None,
    max_gap_seconds: float,
) -> bool:
    """Whether the clock was set back past what's been counted.

    A small step back is waited out. After a larger one (the clock was days
    ahead, say) waiting would stop the counting until the old time comes
    round again, so the counting starts afresh from the new time.
    """
    if last_tick is None:  # just restored
        return hour is not None and hour_start(now) < hour
    return (last_tick - now).total_seconds() > max_gap_seconds


def seconds_per_half_hour(spans: Iterable[Span]) -> dict[datetime, float]:
    """How many seconds of ``spans`` fall in each UTC half-hour.

    The spans are assumed not to overlap (merge them first).
    """
    totals: dict[datetime, float] = {}
    for raw_start, raw_end in spans:
        start = ensure_utc_datetime(raw_start)
        end = ensure_utc_datetime(raw_end)
        current = start
        while current < end:
            bucket = hour_start(current)
            if current >= bucket + HALF_HOUR:
                bucket += HALF_HOUR
            step_end = min(end, bucket + HALF_HOUR)
            totals[bucket] = (
                totals.get(bucket, 0.0) + (step_end - current).total_seconds()
            )
            current = step_end
    return totals


def seconds_per_hour(spans: Iterable[Span]) -> dict[datetime, float]:
    """How many seconds of ``spans`` fall in each UTC hour."""
    totals: dict[datetime, float] = {}
    for bucket, seconds in seconds_per_half_hour(spans).items():
        hour = hour_start(bucket)
        totals[hour] = totals.get(hour, 0.0) + seconds
    return totals


def hourly_totals(occupied: Iterable[Span], observed: Iterable[Span]) -> HourlyTotals:
    """Combine occupied and observed spans into per-hour totals.

    Args:
        occupied: Occupied spans within the observed time, merged.
        observed: Observed spans (occupied time included), merged.

    Returns:
        Every hour with observed time, mapped to its totals.
    """
    occupied_by_half = seconds_per_half_hour(occupied)
    observed_by_half = seconds_per_half_hour(observed)
    halves: dict[datetime, list[float]] = {}
    for bucket, seen in observed_by_half.items():
        if seen <= 0:
            continue
        busy = min(occupied_by_half.get(bucket, 0.0), seen)
        row = halves.setdefault(hour_start(bucket), [0.0, 0.0, 0.0, 0.0])
        row[0] += busy
        row[1] += seen
        if bucket.minute < 30:
            row[2] += busy
            row[3] += seen
    return {hour: HourTotals(*row) for hour, row in halves.items()}


def half_hour_offsets(now: datetime) -> bool:
    """Whether local time is a whole number of half-hours from UTC, now and half a year ago.

    Only then does each UTC half-hour fall in exactly one local hour, so
    the weekly slots from the statistics match the database's. Checking
    half a year back catches either side of a clock change.
    """
    return all(
        (offset := to_local(moment).utcoffset()) is not None
        and offset.total_seconds() % 1800 == 0
        for moment in (now, now - timedelta(days=182))
    )


def _local_hour_start(now: datetime) -> datetime:
    """The start, in UTC, of the local hour ``now`` falls in."""
    local = to_local(now)
    return ensure_utc_datetime(local.replace(minute=0, second=0, microsecond=0))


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
    hours: Mapping[datetime, HourTotals],
    window_start: datetime,
    now: datetime,
    current: HourTotals | None = None,
) -> PriorsFromHours:
    """The global prior and the weekly time priors, as the database computes them.

    Mirrors ``PriorAnalyzer.calculate_and_update_prior`` and
    ``compute_slot_priors``: the global prior counts every hour in the
    window and the hour in progress; the weekly slots count completed local
    hours only, so the present hour can't rewrite its own slot.

    Args:
        hours: Completed hours' totals.
        window_start: Start of the learning window. Half-hours that end
            before it are left out; the one it falls in counts for the part
            of it inside the window, pro rata.
        now: The time of the calculation.
        current: The hour in progress so far.

    Returns:
        The priors, clamped to the database's bounds.
    """
    start = ensure_utc_datetime(window_start)
    current_hour = hour_start(now)
    slot_cutoff = _local_hour_start(now)
    occupied_total = 0.0
    observed_total = 0.0
    slot_occupied: dict[SlotKey, float] = {}
    slot_observed: dict[SlotKey, float] = {}
    slot_weeks: dict[SlotKey, set[tuple[int, int]]] = {}

    def add(bucket: datetime, occupied: float, observed: float) -> None:
        nonlocal occupied_total, observed_total
        if bucket + HALF_HOUR <= start or observed <= 0:
            return
        occupied = min(occupied, observed)
        retained_start = max(bucket, start)
        if bucket < start:
            # The window starts mid-way: keep the share inside it.
            share = (bucket + HALF_HOUR - start) / HALF_HOUR
            occupied *= share
            observed *= share
        occupied_total += occupied
        observed_total += observed
        # A half-hour lies in one local hour wherever the clock is a whole
        # number of half-hours from UTC. Where it isn't (Nepal, the Chatham
        # Islands), it straddles two, and each gets its quarter-hour's share
        # of the time kept: half each, unless the window starts inside it.
        if to_local(bucket).minute % 30 == 0:
            parts: tuple[tuple[datetime, float], ...] = ((bucket, 1.0),)
        else:
            kept = bucket + HALF_HOUR - retained_start
            parts = tuple(
                (
                    part,
                    max(timedelta(0), part + QUARTER_HOUR - max(part, retained_start))
                    / kept,
                )
                for part in (bucket, bucket + QUARTER_HOUR)
            )
        for part_start, share in parts:
            if part_start >= slot_cutoff or share <= 0:
                continue
            local = to_local(part_start)
            key = (local.weekday(), local.hour)
            slot_occupied[key] = slot_occupied.get(key, 0.0) + occupied * share
            slot_observed[key] = slot_observed.get(key, 0.0) + observed * share
            year, week, _ = local.isocalendar()
            slot_weeks.setdefault(key, set()).add((year, week))

    for raw_bucket, totals in hours.items():
        bucket = ensure_utc_datetime(raw_bucket)
        if bucket >= current_hour:
            continue
        for half, occupied, observed in HourTotals(*totals).halves(bucket):
            add(half, occupied, observed)
    # The hour in progress: its first half-hour can belong to a completed
    # local hour (in a half-hour zone, after :30); the rest only counts
    # for the global prior.
    current = current or HourTotals(0.0, 0.0)
    first, (_, second_occupied, second_observed) = current.halves(current_hour)
    add(*first)
    occupied_total += min(second_occupied, second_observed)
    observed_total += second_observed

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


def seed_cutoff(last_tick: datetime | None, now: datetime) -> datetime:
    """Where a seed ends and live counting takes over: the last live tick.

    An analysis takes its time once and then readies the areas one by one,
    which can take minutes. Seeding up to the area's own last tick, not the
    analysis's time, leaves nothing between the two uncounted, or counted
    twice when the hour turned meanwhile.

    Args:
        last_tick: The last live tick counted, if any.
        now: The time of the analysis, used when no tick is recent enough
            for the next one to count the time since it, or when the last
            one is still to come (the clock was put back).
    """
    if last_tick is None or last_tick > dt_util.utcnow():
        return now
    waited = (ensure_utc_datetime(now) - last_tick).total_seconds()
    return now if waited > OBSERVED_GAP_TOLERANCE_SECONDS else last_tick


@dataclass
class HourAccumulator:
    """One area's live totals for the hour in progress (persisted as JSON).

    Each tick credits the time since the previous tick to the previous
    tick's state, split at half-hour boundaries. A gap longer than
    ``max_gap_seconds`` (Home Assistant was down) credits nothing, so it
    is neither occupied nor observed, as the database treats an outage.
    """

    hour: datetime | None = None
    occupied: float = 0.0
    observed: float = 0.0
    first_occupied: float = 0.0
    first_observed: float = 0.0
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
            Completed hours' totals, oldest first.
        """
        now = ensure_utc_datetime(now)
        completed: HourlyTotals = {}
        if clock_went_back(now, self.last_tick, self.hour, max_gap_seconds):
            if self.hour is not None and self.observed > 0:
                completed[self.hour] = self.current
            self.start_hour(hour_start(now), HourTotals(0.0, 0.0))
            self.last_tick = None
        last = self.last_tick
        if last is not None and now > last:
            gap = (now - last).total_seconds()
            if gap <= max_gap_seconds:
                current = last
                while current < now:
                    bucket = hour_start(current)
                    first_half = current < bucket + HALF_HOUR
                    step_end = min(now, bucket + (HALF_HOUR if first_half else HOUR))
                    self._roll(bucket, completed)
                    self._credit((step_end - current).total_seconds(), first_half)
                    current = step_end
        self._roll(hour_start(now), completed)
        if last is None or now > last:
            self.last_tick = now
        self.last_occupied = occupied
        self.last_observed = observed
        return completed

    def _credit(self, seconds: float, first_half: bool) -> None:
        """Credit ``seconds`` of the previous tick's state."""
        if not (self.last_observed or self.last_occupied):
            return
        self.observed += seconds
        if first_half:
            self.first_observed += seconds
        if self.last_occupied:
            self.occupied += seconds
            if first_half:
                self.first_occupied += seconds

    def _roll(self, bucket: datetime, completed: HourlyTotals) -> None:
        """Move to ``bucket``, handing over the previous hour if it ended."""
        if self.hour is None:
            self.hour = bucket
            return
        if bucket <= self.hour:
            return
        if self.observed > 0:
            completed[self.hour] = self.current
        self.hour = bucket
        self.occupied = self.observed = 0.0
        self.first_occupied = self.first_observed = 0.0

    def start_hour(self, hour: datetime, totals: HourTotals) -> None:
        """Continue ``hour`` from totals gathered elsewhere (the database)."""
        self.hour = hour
        self.occupied, self.observed = totals.occupied, totals.observed
        self.first_occupied = totals.first_occupied
        self.first_observed = totals.first_observed

    def snapshot(self) -> tuple[datetime | None, HourTotals]:
        """The hour in progress and its totals, taken when a seed starts."""
        return self.hour, self._raw

    @property
    def _raw(self) -> HourTotals:
        return HourTotals(
            self.occupied, self.observed, self.first_occupied, self.first_observed
        )

    def hand_over(
        self,
        hour: datetime,
        seed: HourTotals,
        before: tuple[datetime | None, HourTotals],
        rolled: HourlyTotals,
    ) -> HourlyTotals:
        """Continue ``hour`` from a seed, keeping what was counted after it.

        The seed covers ``hour`` up to the moment ``before`` was taken (its
        cut-off). Ticks counted live while it loaded are added on top: the
        live totals less those at the cut-off (to tick resolution).

        Args:
            hour: The hour the seed's totals are for (its cut-off's).
            seed: The seed's totals for ``hour``, up to the cut-off.
            before: :meth:`snapshot` at the cut-off.
            rolled: Hours the live totals completed since the cut-off.

        Returns:
            Completed hours to write: ``hour`` (seed plus live) if it ended
            while the seed loaded, and any later hour that ended too.
        """
        before_hour, before_totals = before
        base = before_totals if before_hour == hour else HourTotals(0, 0, 0, 0)
        if self.hour == hour:
            self.start_hour(hour, _plus(seed, _less(self._raw, base)))
            return {}
        if self.hour is not None and self.hour > hour:
            live = rolled.get(hour, base)
            done = {hour: _plus(seed, _less(live, base))}
            done.update({h: v for h, v in rolled.items() if h > hour})
            return done
        # Nothing counted live in this hour yet.
        self.start_hour(hour, seed)
        return {}

    @property
    def current(self) -> HourTotals:
        """The hour in progress so far."""
        return HourTotals(
            min(self.occupied, self.observed),
            self.observed,
            min(self.first_occupied, self.first_observed),
            self.first_observed,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "hour": self.hour.isoformat() if self.hour else None,
            "occupied": self.occupied,
            "observed": self.observed,
            "first_occupied": self.first_occupied,
            "first_observed": self.first_observed,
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
                first_occupied=seconds("first_occupied"),
                first_observed=seconds("first_observed"),
                last_tick=when("last_tick"),
                last_occupied=data.get("last_occupied") is True,
                last_observed=data.get("last_observed") is True,
            )
        except ValueError, OverflowError:
            return cls()


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    """A UTC datetime, for readable tests and seeding."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC)
