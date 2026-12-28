"""Hourly sensor statistics: the likelihoods' inputs (#500).

Each sensor's likelihoods come from 30 days of its history against the
area's occupied time. Every figure is a ratio of sums, so the sums are kept
per hour, as long-term statistics, and the figures computed from any window:

* a binary sensor: seconds it was active while the area was occupied and
  while it was empty, and seconds it reported any state at all. With the
  area's occupied seconds these give ``p(active | occupied)`` and
  ``p(active | empty)``, over the time the sensor was watched.
* a numeric sensor: the count, sum and sum of squares of its samples (one
  per value change) while occupied and while empty. These give each
  class's mean and standard deviation and the Pearson correlation of the
  value with occupancy.

Occupied here is the live label including time the household was away:
unlike the prior, likelihoods don't leave away time out.

This file holds the pure arithmetic; reading and writing the recorder lives beside it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Any, NamedTuple, cast

from ..const import (
    CORRELATION_MODERATE_THRESHOLD,
    CORRELATION_WEAK_THRESHOLD,
    MIN_CORRELATION_SAMPLES,
)
from ..data.entity_type import CorrelationType
from ..time_utils import ensure_utc_datetime
from .occupancy_statistics import HOUR, clock_went_back, hour_start

# The clamp on binary likelihoods.
BINARY_MIN = 0.05
BINARY_MAX = 0.95
# The learning window for likelihoods.
LIKELIHOOD_WINDOW_DAYS = 30

# ``analysis_error`` strings that mark a failed analysis (as opposed to
# designed exclusions like ``not_analyzed`` or ``motion_sensor_excluded``).
# Single source of truth: the pipeline health check in ``learning.analysis``
# counts them for the correlation_failures ratio. ``no_correlation`` is left out:
# the analysis ran and found that the sensor doesn't follow occupancy, which
# is a result, not a failure (#843). So is ``NEVER_ACTIVE``: a sensor that
# reports but has never been on works, and has nothing to teach yet (#1202).
NEVER_ACTIVE = "no_active_intervals"
CORRELATION_FAILURE_ERRORS: frozenset[str] = frozenset(
    {
        "no_occupied_intervals",
        "no_occupied_time",
        "no_unoccupied_time",
        "no_occupancy_data",
        "no_sensor_data",
        "no_state_changes",
        "no_active_during_occupied",
        "no_occupied_samples",
        "no_unoccupied_samples",
        "insufficient_data",
        "too_few_samples",
        "too_few_samples_after_filtering",
        "zero_samples_after_filtering",
    }
)
# Those that leave a sensor on its default values.
NOTHING_LEARNED_ERRORS: frozenset[str] = CORRELATION_FAILURE_ERRORS | {NEVER_ACTIVE}


class BinaryHour(NamedTuple):
    """One hour of a binary sensor, in seconds."""

    active_occupied: float = 0.0
    active_empty: float = 0.0
    reported: float = 0.0


class NumericHour(NamedTuple):
    """One hour of a numeric sensor's samples, split by occupancy."""

    occupied_count: float = 0.0
    occupied_sum: float = 0.0
    occupied_squares: float = 0.0
    empty_count: float = 0.0
    empty_sum: float = 0.0
    empty_squares: float = 0.0


def window_totals[T: tuple[float, ...]](
    hours: Mapping[datetime, T],
    window_start: datetime,
    now: datetime,
    current: T | None = None,
) -> tuple[float, ...] | None:
    """Sum hourly tuples over ``[window_start, now]``.

    The hour ``window_start`` falls in counts for the part of it inside the
    window, pro rata; ``current`` is the hour in progress.

    Returns:
        The field-wise sums, or ``None`` if nothing fell in the window.
    """
    start = ensure_utc_datetime(window_start)
    current_hour = hour_start(now)
    totals: list[float] | None = None

    def add(bucket: datetime, values: tuple[float, ...]) -> None:
        nonlocal totals
        if bucket + HOUR <= start:
            return
        share = (bucket + HOUR - start) / HOUR if bucket < start else 1.0
        if totals is None:
            totals = [0.0] * len(values)
        for index, value in enumerate(values):
            totals[index] += value * share

    for raw_bucket, values in hours.items():
        bucket = ensure_utc_datetime(raw_bucket)
        if bucket < current_hour:
            add(bucket, values)
    if current is not None:
        add(current_hour, current)
    return tuple(totals) if totals is not None else None


@dataclass(frozen=True)
class BinaryLikelihood:
    """What a binary sensor's statistics say."""

    prob_given_true: float | None
    prob_given_false: float | None
    analysis_error: str | None


def watched_seconds(row: BinaryHour, occupied: float) -> tuple[float, float]:
    """An hour's occupied and empty seconds in which the sensor reported.

    Nothing is known of a sensor while AOD is off or the sensor is
    unavailable, so that time is neither (#1053). Only the hour's totals are
    kept, not which part of it the sensor missed: the reported time is taken
    as occupied first, but never less than either class saw it active. So a
    sensor missing for part of a partly occupied hour leans towards
    occupied; whole hours missed are exact.
    """
    seen = min(occupied, row.reported - row.active_empty)
    seen = max(seen, row.active_occupied, 0.0)
    return seen, max(row.reported - seen, row.active_empty, 0.0)


def binary_likelihood(
    sensor: BinaryHour | None, occupied_seconds: float, watched_seconds: float
) -> BinaryLikelihood:
    """``p(active | occupied)`` and ``p(active | empty)`` for one sensor.

    Empty time is the watched time less the occupied time, and the result is
    clamped to ``[BINARY_MIN, BINARY_MAX]``.

    Args:
        sensor: The sensor's sums over the window, or ``None`` if it has
            none.
        occupied_seconds: The occupied seconds in which the sensor reported.
        watched_seconds: All the seconds in which it reported.
    """
    if sensor is None or sensor.reported <= 0:
        return BinaryLikelihood(None, None, "no_sensor_data")
    if occupied_seconds <= 0:
        return BinaryLikelihood(None, None, "no_occupied_intervals")
    empty_seconds = watched_seconds - occupied_seconds
    if empty_seconds <= 0:
        return BinaryLikelihood(None, None, "no_unoccupied_time")
    if sensor.active_occupied + sensor.active_empty <= 0:
        return BinaryLikelihood(None, None, NEVER_ACTIVE)
    if sensor.active_occupied <= 0:
        return BinaryLikelihood(None, None, "no_active_during_occupied")

    def clamp(value: float) -> float:
        return max(BINARY_MIN, min(BINARY_MAX, value))

    return BinaryLikelihood(
        clamp(sensor.active_occupied / occupied_seconds),
        clamp(sensor.active_empty / empty_seconds),
        None,
    )


def numeric_likelihood(sums: NumericHour | None) -> dict[str, Any]:
    """Class means, deviations and correlation for one numeric sensor.

    For numeric sensors:
    population standard deviations, the Pearson correlation of the value
    with an occupied flag, the same strength bands, confidence and
    thresholds, and the same errors.

    Returns:
        The result fields (``correlation_coefficient``,
        ``correlation_type``, ``analysis_error``, ``sample_count``,
        ``confidence``, the class means and deviations, the thresholds).
    """
    n1, s1, q1, n0, s0, q0 = sums or NumericHour()
    n = n1 + n0
    if n < MIN_CORRELATION_SAMPLES:
        return {"sample_count": round(n), "analysis_error": "too_few_samples"}
    correlation = _pearson(n, s1 + s0, q1 + q0, n1, s1)
    if n1 <= 0:
        return {"sample_count": round(n), "analysis_error": "no_occupied_samples"}
    if n0 <= 0:
        return {"sample_count": round(n), "analysis_error": "no_unoccupied_samples"}
    mean_occupied = s1 / n1
    mean_empty = s0 / n0
    std_occupied = math.sqrt(max(0.0, q1 / n1 - mean_occupied**2))
    std_empty = math.sqrt(max(0.0, q0 / n0 - mean_empty**2))

    strength = abs(correlation)
    analysis_error: str | None = None
    if strength >= CORRELATION_MODERATE_THRESHOLD:
        correlation_type = (
            CorrelationType.STRONG_POSITIVE
            if correlation > 0
            else CorrelationType.STRONG_NEGATIVE
        )
    elif strength >= CORRELATION_WEAK_THRESHOLD:
        correlation_type = (
            CorrelationType.POSITIVE if correlation > 0 else CorrelationType.NEGATIVE
        )
    else:
        correlation_type = CorrelationType.NONE
        analysis_error = "no_correlation"
    return {
        "correlation_coefficient": correlation,
        "correlation_type": correlation_type,
        "analysis_error": analysis_error,
        "sample_count": round(n),
        "confidence": min(1.0, strength * (1.0 - MIN_CORRELATION_SAMPLES / n)),
        "mean_value_when_occupied": mean_occupied,
        "mean_value_when_unoccupied": mean_empty,
        "std_dev_when_occupied": std_occupied,
        "std_dev_when_unoccupied": std_empty,
        "threshold_active": mean_occupied + std_occupied,
        "threshold_inactive": mean_empty - std_empty,
    }


def _pearson(n: float, total: float, squares: float, n1: float, s1: float) -> float:
    """Pearson's r between the values and a 0/1 occupied flag, from sums.

    With ``y`` in {0, 1}: ``Σy = Σy² = n1`` and ``Σxy`` is the occupied
    values' sum. A zero variance on either side gives 0.
    """
    numerator = n * s1 - total * n1
    var_x = n * squares - total**2
    var_y = n * n1 - n1**2
    if var_x <= 0 or var_y <= 0:
        return 0.0
    value = numerator / math.sqrt(var_x * var_y)
    return value if math.isfinite(value) else 0.0


def rekey[V](table: dict[str, V], old: str, new: str) -> None:
    """Move ``table[old]`` to ``table[new]``, if there is one."""
    if old in table:
        table[new] = table.pop(old)


@dataclass
class SensorHourAccumulator:
    """One area's sensor totals for the hour in progress (persisted as JSON).

    Each tick credits the time since the previous tick to the previous
    tick's states, split at hour boundaries; a gap longer than
    ``max_gap_seconds`` credits nothing. A numeric sensor adds a sample
    when its value changes, to the class of the area's state at that tick.
    """

    hour: datetime | None = None
    occupied: float = 0.0
    binary: dict[str, list[float]] = field(default_factory=dict)
    numeric: dict[str, list[float]] = field(default_factory=dict)
    last_tick: datetime | None = None
    last_occupied: bool = False
    last_binary: dict[str, tuple[bool, bool]] = field(default_factory=dict)
    last_values: dict[str, float] = field(default_factory=dict)

    def observe(
        self,
        now: datetime,
        *,
        occupied: bool,
        binary: Mapping[str, tuple[bool, bool]],
        numeric: Mapping[str, float],
        max_gap_seconds: float,
    ) -> dict[datetime, SensorHours]:
        """Record one tick and return any hours it completed.

        Args:
            now: The tick time.
            occupied: The area's live label (away time included).
            binary: Each binary sensor's ``(active, reported)``.
            numeric: Each numeric sensor's value, when it has one.
            max_gap_seconds: Longest gap still credited.

        Returns:
            Completed hours, oldest first.
        """
        now = ensure_utc_datetime(now)
        completed: dict[datetime, SensorHours] = {}
        if clock_went_back(now, self.last_tick, self.hour, max_gap_seconds):
            if self.hour is not None:
                completed[self.hour] = self.current
            self.start_hour(hour_start(now), SensorHours(0.0, {}, {}))
            self.last_tick = None
        last = self.last_tick
        if last is not None and now > last:
            if (now - last).total_seconds() <= max_gap_seconds:
                current = last
                while current < now:
                    bucket = hour_start(current)
                    step_end = min(now, bucket + HOUR)
                    self._roll(bucket, completed)
                    self._credit((step_end - current).total_seconds())
                    current = step_end
        self._roll(hour_start(now), completed)
        for entity_id, value in numeric.items():
            if math.isfinite(value) and self.last_values.get(entity_id) != value:
                sums = self.numeric.setdefault(entity_id, [0.0] * 6)
                offset = 0 if occupied else 3
                sums[offset] += 1
                sums[offset + 1] += value
                sums[offset + 2] += value * value
                self.last_values[entity_id] = value
        if last is None or now > last:
            self.last_tick = now
        self.last_occupied = occupied
        self.last_binary = dict(binary)
        return completed

    def _credit(self, seconds: float) -> None:
        if self.last_occupied:
            self.occupied += seconds
        for entity_id, (active, reported) in self.last_binary.items():
            row = self.binary.setdefault(entity_id, [0.0, 0.0, 0.0])
            if reported:
                row[2] += seconds
            if active:
                row[0 if self.last_occupied else 1] += seconds

    def _roll(self, bucket: datetime, completed: dict[datetime, SensorHours]) -> None:
        if self.hour is None:
            self.hour = bucket
            return
        if bucket <= self.hour:
            return
        completed[self.hour] = self.current
        self.hour = bucket
        self.occupied = 0.0
        self.binary = {}
        self.numeric = {}

    def rename(self, old: str, new: str) -> None:
        """Carry a sensor's totals over to its new entity id."""
        rekey(self.binary, old, new)
        rekey(self.numeric, old, new)
        rekey(self.last_binary, old, new)
        rekey(self.last_values, old, new)

    def replace_sensors(
        self, hour: datetime, totals: SensorHours, entity_ids: Iterable[str]
    ) -> None:
        """Take some sensors' totals for the hour in progress from elsewhere.

        A sensor new to a seeded area is seeded on its own: its share of
        the hour so far comes from the seed, the rest of the hour stays as
        counted live. Nothing changes if ``hour`` isn't the hour in progress.
        """
        if self.hour != hour:
            return
        for entity_id in entity_ids:
            _ = self.binary.pop(entity_id, None)
            _ = self.numeric.pop(entity_id, None)
            if entity_id in totals.binary:
                self.binary[entity_id] = list(totals.binary[entity_id])
            if entity_id in totals.numeric:
                self.numeric[entity_id] = list(totals.numeric[entity_id])

    def start_hour(self, hour: datetime, totals: SensorHours) -> None:
        """Continue ``hour`` from totals gathered elsewhere (the seed)."""
        self.hour = hour
        self.occupied = totals.occupied
        self.binary = {k: list(v) for k, v in totals.binary.items()}
        self.numeric = {k: list(v) for k, v in totals.numeric.items()}

    def snapshot(self) -> tuple[datetime | None, SensorHours]:
        """The hour in progress and its totals, taken when a seed starts."""
        return self.hour, self.current

    def hand_over(
        self,
        hour: datetime,
        seed: SensorHours,
        before: tuple[datetime | None, SensorHours],
        rolled: Mapping[datetime, SensorHours],
        only: Collection[str] | None = None,
    ) -> dict[datetime, SensorHours]:
        """Continue ``hour`` from a seed, keeping what was counted after it.

        The seed covers ``hour`` up to the moment ``before`` was taken (its
        cut-off). What was counted live while it loaded is added on top:
        the live totals less those at the cut-off (to tick resolution).

        Args:
            hour: The hour the seed's totals are for (its cut-off's).
            seed: The seed's totals for ``hour``, up to the cut-off.
            before: :meth:`snapshot` at the cut-off.
            rolled: Hours the live totals completed since the cut-off.
            only: Hand over just these sensors (new to a seeded area); the
                area's occupied time and other sensors stay as counted
                live. ``None``: everything.

        Returns:
            Completed hours to write: ``hour`` (seed plus live) if it ended
            while the seed loaded, and any later hour that ended too; with
            ``only``, just those sensors' share of them.
        """
        before_hour, before_totals = before
        empty = SensorHours(0.0, {}, {})
        base = before_totals if before_hour == hour else empty

        def merged(live: SensorHours) -> SensorHours:
            keys = only if only is not None else None
            occupied = (
                live.occupied
                if only is not None
                else seed.occupied + max(0.0, live.occupied - base.occupied)
            )
            return SensorHours(
                occupied,
                _merge_rows(seed.binary, live.binary, base.binary, keys, BinaryHour),
                _merge_rows(
                    seed.numeric, live.numeric, base.numeric, keys, NumericHour
                ),
            )

        if self.hour == hour:
            result = merged(self.current)
            if only is None:
                self.start_hour(hour, result)
            else:
                self.replace_sensors(hour, result, only)
            return {}
        if self.hour is not None and self.hour > hour:
            done = {hour: merged(rolled.get(hour, base))}
            done.update({h: v for h, v in rolled.items() if h > hour})
            if only is not None:
                done = {h: _subset(v, only) for h, v in done.items()}
            return done
        # Nothing counted live in this hour yet.
        if only is None:
            self.start_hour(hour, seed)
        elif self.hour is None:
            self.hour = hour
            self.replace_sensors(hour, seed, only)
        # Otherwise the live totals are still on an earlier hour (no tick
        # since it ended), which the area's other sensors haven't written
        # yet: the new sensors' minutes of this hour are left out.
        return {}

    @property
    def current(self) -> SensorHours:
        """The hour in progress so far."""
        return SensorHours(
            occupied=self.occupied,
            binary={k: BinaryHour(*v) for k, v in self.binary.items()},
            numeric={k: NumericHour(*v) for k, v in self.numeric.items()},
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "hour": self.hour.isoformat() if self.hour else None,
            "occupied": self.occupied,
            "binary": self.binary,
            "numeric": self.numeric,
            "last_tick": self.last_tick.isoformat() if self.last_tick else None,
            "last_occupied": self.last_occupied,
            "last_binary": {k: list(v) for k, v in self.last_binary.items()},
            "last_values": self.last_values,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SensorHourAccumulator:
        """Restore from storage; a malformed payload starts afresh."""
        try:
            occupied = data.get("occupied")
            return cls(
                hour=_when(data.get("hour")),
                occupied=float(occupied) if isinstance(occupied, int | float) else 0.0,
                binary=_rows(data.get("binary"), 3),
                numeric=_rows(data.get("numeric"), 6),
                last_tick=_when(data.get("last_tick")),
                last_occupied=data.get("last_occupied") is True,
                last_binary={
                    k: (v[0] > 0, v[1] > 0)
                    for k, v in _rows(data.get("last_binary"), 2).items()
                },
                last_values={
                    k: v[0]
                    for k, v in _rows(
                        {
                            str(k): [v]
                            for k, v in _mapping(data.get("last_values")).items()
                        },
                        1,
                    ).items()
                },
            )
        except ValueError, OverflowError:
            return cls()


def _mapping(raw: object) -> dict[str, object]:
    return (
        {str(k): v for k, v in cast(dict[object, object], raw).items()}
        if isinstance(raw, dict)
        else {}
    )


def _when(raw: object) -> datetime | None:
    return (
        ensure_utc_datetime(datetime.fromisoformat(raw))
        if isinstance(raw, str)
        else None
    )


def _rows(raw: object, width: int) -> dict[str, list[float]]:
    """``{key: [numbers]}`` rows of ``width`` finite numbers (bools as 0/1)."""
    rows: dict[str, list[float]] = {}
    for key, value in _mapping(raw).items():
        if not isinstance(value, list | tuple):
            continue
        items = list(cast(list[object], value))
        if len(items) != width or not all(
            isinstance(x, int | float) and math.isfinite(x) for x in items
        ):
            continue
        rows[key] = [float(cast(float, x)) for x in items]
    return rows


@dataclass(frozen=True)
class SensorHours:
    """One hour (or the hour in progress) of an area's sensor statistics."""

    occupied: float
    binary: dict[str, BinaryHour]
    numeric: dict[str, NumericHour]

    def to_dict(self) -> dict[str, object]:
        """Serialize for a Store; ``SensorHourAccumulator.from_dict`` reads it."""
        return {
            "occupied": self.occupied,
            "binary": {k: list(v) for k, v in self.binary.items()},
            "numeric": {k: list(v) for k, v in self.numeric.items()},
        }


def _merge_rows[R: tuple[float, ...]](
    seed: Mapping[str, R],
    live: Mapping[str, R],
    base: Mapping[str, R],
    keys: Collection[str] | None,
    make: Callable[..., R],
) -> dict[str, R]:
    """Each sensor's seed totals plus what was counted live after the cut-off.

    With ``keys``, only those sensors: the rest keep their live totals.
    Seconds never go down; a sum of samples does, below zero.
    """
    least = 0.0 if make is BinaryHour else -math.inf
    out: dict[str, R] = {}
    for key in {*seed, *live}:
        if keys is not None and key not in keys:
            if key in live:
                out[key] = live[key]
            continue
        s, now, then = seed.get(key), live.get(key), base.get(key)
        width = len(s or now or then or ())
        values = [
            (s[i] if s else 0.0)
            + max(least, (now[i] if now else 0.0) - (then[i] if then else 0.0))
            for i in range(width)
        ]
        out[key] = make(*values)
    return out


def merge_sensor_hours(a: SensorHours, b: SensorHours) -> SensorHours:
    """One hour counted in two parts, as ``merge_hours`` does the prior's."""
    both = SensorHours(
        a.occupied + b.occupied,
        _merge_rows(a.binary, b.binary, {}, None, BinaryHour),
        _merge_rows(a.numeric, b.numeric, {}, None, NumericHour),
    )

    def fullest(hours: SensorHours) -> float:
        return max(hours.occupied, *(r.reported for r in hours.binary.values()), 0.0)

    return both if fullest(both) <= 3600 else max(a, b, key=fullest)


def _subset(hours: SensorHours, keys: Collection[str]) -> SensorHours:
    """Just these sensors' share of an hour."""
    return SensorHours(
        hours.occupied,
        {k: v for k, v in hours.binary.items() if k in keys},
        {k: v for k, v in hours.numeric.items() if k in keys},
    )
