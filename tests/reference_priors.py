"""Priors worked straight from intervals: what the hourly statistics are checked against."""

from collections.abc import Sequence
from datetime import datetime, timedelta

from custom_components.area_occupancy.const import (
    MAX_PRIOR,
    MIN_PRIOR,
    PRIOR_WARMUP_MIN_SPAN_HOURS,
    TIME_PRIOR_MAX_BOUND,
    TIME_PRIOR_MIN_BOUND,
)
from custom_components.area_occupancy.data.types import ZonePriors
from custom_components.area_occupancy.learning.intervals import (
    intersect_intervals,
    merge_intervals,
    observed_coverage,
)
from custom_components.area_occupancy.time_utils import (
    ensure_utc_datetime,
    to_local,
    to_utc,
)


def _total_seconds(spans: list[tuple[datetime, datetime]]) -> float:
    return sum((end - start).total_seconds() for start, end in spans)


def _slot_seconds(
    intervals: list[tuple[datetime, datetime]],
    start_utc: datetime,
    end_utc: datetime,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], set[tuple[int, int]]]]:
    """Seconds each weekly slot spends inside ``intervals``, and its weeks.

    Slots are local wall-clock hours; overlap arithmetic is in UTC so DST
    fall-back (a repeated local hour) is walked correctly.
    """
    seconds: dict[tuple[int, int], float] = {}
    weeks: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for start, end in intervals:
        start_c = max(to_utc(start), start_utc)
        end_c = min(to_utc(end), end_utc)
        current_utc = start_c
        while current_utc < end_c:
            current_local = to_local(current_utc)
            fold = getattr(current_local, "fold", 0)
            slot_start_local = current_local.replace(
                minute=0, second=0, microsecond=0, fold=fold
            )
            slot_end_utc = to_utc(slot_start_local + timedelta(hours=1))
            slot_start_utc = to_utc(slot_start_local)
            if slot_end_utc <= slot_start_utc:
                break
            overlap = (
                min(end_c, slot_end_utc) - max(current_utc, slot_start_utc)
            ).total_seconds()
            if overlap > 0:
                key = (slot_start_local.weekday(), slot_start_local.hour)
                seconds[key] = seconds.get(key, 0.0) + overlap
                year, week_number, _ = slot_start_local.isocalendar()
                weeks.setdefault(key, set()).add((year, week_number))
            current_utc = slot_end_utc
    return seconds, weeks


def reference_slot_priors(
    occupied_intervals: list[tuple[datetime, datetime]],
    period_start: datetime,
    period_end: datetime,
    observed: list[tuple[datetime, datetime]] | None = None,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
    """Time priors for all 168 weekly slots from occupied intervals.

    Args:
        occupied_intervals: ``(start, end)`` occupied periods, merged.
        period_start: Start of the data period.
        period_end: End of the data period.
        observed: The time that was actually observed (#574). A slot's
            denominator is its observed time, so an hour when every
            ground-truth sensor was offline (or the household was away)
            counts neither as occupied nor as empty. ``None`` treats the
            whole period as observed.

    Returns:
        ``(time_priors, data_points)``: slot to bounded prior, and slot to
        the number of distinct weeks observed.
    """
    period_start_utc = to_utc(period_start)
    period_end_utc = to_utc(period_end)
    # Completed hours only. The hour in progress is the live present, not
    # history: counting it let an hour of occupancy (real or a stuck
    # sensor) rewrite its own slot's prior at the :57 analysis, and the
    # prior dropped back when the slot rolled over on the hour.
    end_local = to_local(period_end_utc)
    hour_start_utc = to_utc(end_local.replace(minute=0, second=0, microsecond=0))
    period_end_utc = min(period_end_utc, hour_start_utc)

    # Denominators: every slot the period (or its observed part) covered.
    # A covered slot with zero occupancy is a real learned observation
    # ("empty on Tuesdays at 04:00") and must be stored, not left unwritten
    # to read back as a neutral-high default.
    denominator_intervals = (
        [(period_start_utc, period_end_utc)] if observed is None else observed
    )
    slot_total_seconds, slot_weeks = _slot_seconds(
        denominator_intervals, period_start_utc, period_end_utc
    )
    slot_occupied_seconds, _ = _slot_seconds(
        occupied_intervals, period_start_utc, period_end_utc
    )

    time_priors: dict[tuple[int, int], float] = {}
    data_points: dict[tuple[int, int], int] = {}
    for slot_key, total_slot_seconds in slot_total_seconds.items():
        if total_slot_seconds <= 0:
            continue
        occupied_seconds = min(
            slot_occupied_seconds.get(slot_key, 0.0), total_slot_seconds
        )
        prior_value = occupied_seconds / total_slot_seconds
        prior_value = max(TIME_PRIOR_MIN_BOUND, min(TIME_PRIOR_MAX_BOUND, prior_value))
        time_priors[slot_key] = prior_value
        data_points[slot_key] = len(slot_weeks.get(slot_key, set()))

    return time_priors, data_points


def reference_zone_priors(
    member_intervals: list[list[tuple[datetime, datetime]]],
    period_start: datetime,
    period_end: datetime,
    member_observed: list[list[tuple[datetime, datetime]]] | None = None,
    excluded: Sequence[tuple[datetime, datetime]] = (),
) -> ZonePriors | None:
    """Priors for an aggregate zone from the union of its rooms' intervals.

    "Anyone in the zone" is occupied whenever any member room is, so the
    union of their occupied intervals is the zone's own occupied history,
    and it gets exactly the room arithmetic: global prior over the window,
    time priors per weekly slot (#557).

    Args:
        member_intervals: Each member room's occupied intervals.
        period_start: Start of the observation window.
        period_end: End of the observation window.
        member_observed: Each member room's observed spans (#574). ``None``
            treats the whole window as observed.
        excluded: Spans to leave out (household away, #584).

    Returns:
        The zone priors, or None when the window (or its observed part) is
        shorter than the prior warm-up span.
    """
    period_start = ensure_utc_datetime(period_start)
    period_end = ensure_utc_datetime(period_end)
    span = (period_end - period_start).total_seconds()
    if span < PRIOR_WARMUP_MIN_SPAN_HOURS * 3600:
        return None
    clamped = [
        (
            max(ensure_utc_datetime(start), period_start),
            min(ensure_utc_datetime(end), period_end),
        )
        for intervals in member_intervals
        for start, end in intervals
    ]
    union = merge_intervals([(s, e) for s, e in clamped if s < e])
    observed: list[tuple[datetime, datetime]] | None = None
    if member_observed is not None:
        # "Nobody in the zone" is only observed while every room is (#574);
        # time any room was occupied is observed for the zone regardless.
        shared = [(period_start, period_end)]
        for spans in member_observed:
            shared = intersect_intervals(shared, merge_intervals(spans))
        observed, union = observed_coverage(
            shared, union, period_start, period_end, excluded
        )
        span = _total_seconds(observed)
        if span < PRIOR_WARMUP_MIN_SPAN_HOURS * 3600:
            return None
    occupied = _total_seconds(union)
    time_priors, data_points = reference_slot_priors(
        union, period_start, period_end, observed=observed
    )
    return ZonePriors(
        global_prior=max(MIN_PRIOR, min(MAX_PRIOR, occupied / span)),
        time_priors=time_priors,
        data_points=data_points,
        computed_at=period_end,
    )
