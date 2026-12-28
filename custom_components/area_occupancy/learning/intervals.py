"""Time spans and recorded states: the arithmetic every history read shares.

Pure functions only, no reads.
"""

from __future__ import annotations

import bisect
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
import itertools
from typing import TYPE_CHECKING, Any

from ..const import INVALID_STATES
from ..data.entity_type import DEFAULT_TYPES, InputType
from ..time_utils import ensure_utc_datetime, to_utc
from ..utils import map_binary_state_to_semantic

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator
    from ..data.config import SensorStates

Span = tuple[datetime, datetime]
Row = tuple[str, datetime, datetime]

# Rows of one state closer than this are one stretch: a read can split a
# state at a boundary by a fraction of a second.
COALESCE_TOLERANCE = timedelta(seconds=1)
_NO_GAP = timedelta(0)


# ─────────────────────────── Active-state resolution ────────────────────────────
#
# Issue #520: what is learned from history and what is read live must agree on
# which states count as *occupied*, or the learned prior and the running
# probability describe different rooms. A media player parked in ``paused``,
# a state the area had removed from its active states, once drove the global
# prior to the 0.99 clamp.
#
# So active states are resolved as ``EntityType`` does: the area's configured
# list when non-empty, the type default otherwise. ``resolve_active_states``
# answers from the area config (well-defined even for a type with no entity
# loaded); ``entity_active_states`` answers per entity from the live
# ``Entity`` objects, which a history read needs to tell whether a recorded
# state was active for the entity that reported it.


def is_active_state(state: str, active_states: Collection[str]) -> bool:
    """Return whether a stored state counts as active for the given state set.

    Applies the same binary→semantic mapping as :attr:`Entity.evidence` so a
    door/window configured with ``open``/``closed`` matches the ``on``/``off``
    that Home Assistant actually records.

    Args:
        state: The stored state string, as recorded by Home Assistant.
        active_states: States that count as active for this entity or type.

    Returns:
        True if the state counts as active, False otherwise (including when
        ``active_states`` is empty).
    """
    if not active_states:
        return False
    mapped = map_binary_state_to_semantic(state, sorted(active_states))
    return mapped in active_states


def entity_active_states(
    coordinator: AreaOccupancyCoordinator,
) -> dict[str, set[str]]:
    """Map every configured entity_id to the states that count as active for it.

    Spans all areas. An entity shared between areas takes the union of its
    per-area active states, so a state active in *any* area is treated as
    active — the conservative direction for the interval-length cap, whose
    job is to bound implausibly long active stretches.

    ``active_states`` is read defensively: an entity object that doesn't
    expose it (a numeric sensor resolves an active *range* instead, and
    duck-typed stand-ins may carry neither) simply contributes nothing here,
    and the caller falls back to "on" semantics for it. One unusual entity
    must not take the whole read down.

    Args:
        coordinator: Coordinator whose areas supply the configured entities.

    Returns:
        Mapping of entity_id to the states counting as active for it. Entities
        exposing no active states are omitted.
    """
    resolved: dict[str, set[str]] = {}
    for area in coordinator.areas.values():
        for entity_id, entity in area.entities.entities.items():
            states = getattr(entity, "active_states", None)
            if states:
                resolved.setdefault(entity_id, set()).update(states)
    return resolved


def resolve_active_states(
    sensor_states: SensorStates | None, input_type: InputType
) -> set[str]:
    """Return the states that count as active for an input type in an area.

    Mirrors how :class:`EntityType` resolves them for :attr:`Entity.evidence`:
    the area's configured list wins when non-empty, otherwise the type default
    applies (an empty configured list means "use defaults", not "nothing is
    active"). ``sensor_states`` has no field for every input type — sleep, for
    one — and those fall through to the defaults, exactly as the live path does.

    Args:
        sensor_states: The area's configured sensor states, or None when the
            area has no config (the type default then applies).
        input_type: The input type whose active states are wanted.

    Returns:
        The states counting as active, empty if the type defines none.
    """
    configured = getattr(sensor_states, input_type.value, None)
    if configured:
        return set(configured)
    defaults = DEFAULT_TYPES.get(input_type)
    return set((defaults and defaults.get("active_states")) or ())


def is_valid_state(state: Any) -> bool:
    """Check if a state is valid."""
    return state not in INVALID_STATES


# ─────────────────────────── Recorded states as rows ────────────────────────────


def coalesce_state_rows(
    rows: list[Row],
    active_states: frozenset[str] | set[str],
    *,
    cap_seconds: float | None,
) -> list[Row]:
    """Merge one entity's touching same-state rows into one row per stretch.

    An active stretch is then capped at ``cap_seconds`` from its real start.

    Args:
        rows: ``(state, start, end)`` for one entity, none overlapping.
        active_states: States that count as active for the entity.
        cap_seconds: Longest active stretch kept; ``None`` for no limit.

    Returns:
        The merged rows, in start order.
    """
    merged: list[list[Any]] = []
    for state, start, end in sorted(rows, key=lambda r: (r[1], r[2])):
        if (
            merged
            and merged[-1][0] == state
            and start <= merged[-1][2] + COALESCE_TOLERANCE
        ):
            merged[-1][2] = max(merged[-1][2], end)
        else:
            merged.append([state, start, end])
    cap = None if cap_seconds is None else timedelta(seconds=cap_seconds)
    result: list[Row] = []
    for state, start, end in merged:
        if end <= start:
            continue
        if cap and end - start > cap and is_active_state(state, active_states):
            end = start + cap
        result.append((state, start, end))
    return result


# ─────────────────────────── Span arithmetic ────────────────────────────


def merge_intervals(
    intervals: list[Span], tolerance: timedelta = _NO_GAP
) -> list[Span]:
    """Merge overlapping and touching intervals, dropping empty ones.

    Intervals separated by at most ``tolerance`` are joined too.
    """
    merged: list[list[datetime]] = []
    for start, end in sorted(intervals, key=lambda x: x[0]):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + tolerance:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def subtract_intervals(intervals: list[Span], removed: list[Span]) -> list[Span]:
    """``intervals`` minus ``removed``; both sorted and non-overlapping."""
    result: list[Span] = []
    first = 0
    for start, end in intervals:
        # Both are in order: what ended before this span can't cut a later one.
        while first < len(removed) and removed[first][1] <= start:
            first += 1
        cursor = start
        for r_start, r_end in itertools.islice(removed, first, None):
            if r_start >= end:
                break
            if r_start > cursor:
                result.append((cursor, r_start))
            cursor = max(cursor, r_end)
        if cursor < end:
            result.append((cursor, end))
    return result


def intersect_intervals(a: list[Span], b: list[Span]) -> list[Span]:
    """Time covered by both; inputs sorted and non-overlapping."""
    result: list[Span] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if start < end:
            result.append((start, end))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return result


def prepare_occupied_intervals(
    intervals: list[Span],
) -> tuple[list[datetime], list[datetime]]:
    """Build an indexed view of occupied intervals for repeated lookups.

    Pair with ``is_timestamp_in_prepared_intervals``. Each endpoint is
    converted to UTC-aware *once* and the intervals are sorted by start
    so a subsequent membership check is O(log N) instead of an O(N) scan
    (with two ``astimezone`` calls per scanned element). Use this whenever
    the same interval set is checked against many timestamps.

    Assumes intervals are non-overlapping, as every in-tree caller's are.
    With overlapping inputs ``bisect`` only sees the latest-starting
    interval per timestamp, which is still a correct ``contains`` answer
    when intervals overlap fully or nest, but loses coverage of points that
    lie inside an earlier interval that ends after a later one's start.

    Returns:
        Parallel ``(starts, ends)`` arrays sorted by start time.
    """
    if not intervals:
        return [], []
    normalised = sorted(
        ((to_utc(start), to_utc(end)) for start, end in intervals),
        key=lambda iv: iv[0],
    )
    starts = [s for s, _ in normalised]
    ends = [e for _, e in normalised]
    return starts, ends


def is_timestamp_in_prepared_intervals(
    timestamp: datetime,
    starts: list[datetime],
    ends: list[datetime],
) -> bool:
    """O(log N) membership test against a prepared interval index.

    Pair with ``prepare_occupied_intervals``. End times are exclusive.
    """
    if not starts:
        return False
    ts = to_utc(timestamp)
    idx = bisect.bisect_right(starts, ts) - 1
    if idx < 0:
        return False
    return ts < ends[idx]


def observed_coverage(
    observed: list[Span],
    occupied: list[Span],
    period_start: datetime,
    period_end: datetime,
    excluded: Sequence[Span] = (),
) -> tuple[list[Span], list[Span]]:
    """The time a prior should learn from, and the occupied part of it (#574).

    Observed time is when a motion sensor had a recorded state, plus any
    occupied time (seen occupied is seen). Within the period, ``excluded``
    spans (the household marked away, #584) are removed from both: that
    time says nothing about the at-home pattern.

    Args:
        observed: Merged spans when the area's motion sensors reported.
        occupied: Occupied spans.
        period_start: Start of the learning window.
        period_end: End of the learning window.
        excluded: Spans to leave out entirely.

    Returns:
        ``(coverage, occupied_in_coverage)``, both merged and clipped.
    """
    start = ensure_utc_datetime(period_start)
    end = ensure_utc_datetime(period_end)

    def clip(spans: list[Span]) -> list[Span]:
        return [
            (max(ensure_utc_datetime(s), start), min(ensure_utc_datetime(e), end))
            for s, e in spans
            if ensure_utc_datetime(e) > start and ensure_utc_datetime(s) < end
        ]

    removed = merge_intervals(clip(list(excluded)))
    occupied_c = merge_intervals(clip(occupied))
    coverage = merge_intervals(clip(observed) + occupied_c)
    return (
        subtract_intervals(coverage, removed),
        subtract_intervals(occupied_c, removed),
    )
