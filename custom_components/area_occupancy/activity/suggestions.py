"""Suggested tags: AOD's own account of a period, offered to be checked (#788).

Built from an area's recorded occupied/clear state and its Detected activity:

- occupied with an activity: an occupied suggestion with that activity;
- occupied and ``idle``: an occupied suggestion with no activity;
- clear: a clear suggestion.

Occupied and clear are settled first: a change shorter than ``MIN_RUN`` merges
into its longer neighbour, so a short visit keeps a suggestion of its own
(#1066). Each occupied run is then split by activity, where one shorter than
``MIN_ACTIVITY_RUN`` merges into the longer activity beside it, so the
household sees "Watching TV 19:40-22:15", not slivers. A suggestion is cut
where a real tag already covers the time. Nothing here is stored: a
suggestion becomes a tag only when it is accepted or corrected.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
import itertools
from typing import Any, Final

from .detection import NON_ACTIVITY_STATES
from .tags import ACTIVITIES, Tag

MIN_RUN: Final = timedelta(seconds=30)
MIN_ACTIVITY_RUN: Final = timedelta(minutes=2)
# Widest window suggested at once: the timeline's widest view is a day.
MAX_SUGGEST_WINDOW: Final = timedelta(days=2)
_NON_ACTIVITIES: Final = frozenset(a.value for a in NON_ACTIVITY_STATES)


@dataclass(slots=True)
class Suggestion:
    """One suggested tag."""

    start: datetime
    end: datetime
    occupied: bool
    activity: str | None
    # AOD's mean activity confidence over the run (0-1), or None when the
    # Activity confidence sensor kept no history (it is disabled by default).
    confidence: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """For the page."""
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "occupied": self.occupied,
            "activities": [self.activity] if self.activity else [],
            "confidence": (
                round(self.confidence, 3) if self.confidence is not None else None
            ),
        }


def _value_at(states: list[tuple[datetime, Any]], when: datetime) -> Any:
    """The value in force at ``when``; ``states`` is sorted by time."""
    i = bisect_right(states, when, key=lambda p: p[0])
    return states[i - 1][1] if i else None


def _cuts(
    series: Iterable[list[tuple[datetime, Any]]], start: datetime, end: datetime
) -> list[datetime]:
    points = {start, end}
    for states in series:
        points.update(at for at, _ in states if start < at < end)
    return sorted(points)


def suggest_tags(
    occupied: list[tuple[datetime, bool | None]],
    activity: list[tuple[datetime, str | None]],
    start: datetime,
    end: datetime,
    *,
    tags: Iterable[Tag] = (),
    confidence: list[tuple[datetime, float | None]] | None = None,
    now: datetime | None = None,
) -> list[Suggestion]:
    """Suggested tags over ``start``..``end``, oldest first.

    Each series is ``(when, value)``, oldest first, with None while the
    entity was unavailable; unknown occupancy suggests nothing.
    """
    if end <= start:
        return []
    now = now or end

    def activity_label(when: datetime) -> tuple[bool, str | None]:
        act = _value_at(activity, when)
        return True, (act if act in ACTIVITIES and act not in _NON_ACTIVITIES else None)

    # (start, end, label); label is None where occupancy was unknown.
    runs: list[list[Any]] = []
    for a, b, occ in _absorb_short(
        _runs(occupied, start, end, lambda when: _value_at(occupied, when)), MIN_RUN
    ):
        if occ:
            # On its own, so an activity never merges into a clear stretch.
            within = _runs(activity, a, b, activity_label)
            runs += _absorb_short(within, MIN_ACTIVITY_RUN)
        else:
            runs.append([a, b, None if occ is None else (False, None)])

    out: list[Suggestion] = []
    covered = sorted((t.start, t.ends(now)) for t in tags)
    for a, b, label in runs:
        if label is None:
            continue
        for piece_a, piece_b in _uncovered(a, b, covered):
            if piece_b - piece_a < MIN_RUN:
                continue
            out.append(
                Suggestion(
                    piece_a,
                    piece_b,
                    label[0],
                    label[1],
                    _mean(confidence, piece_a, piece_b) if label[1] else None,
                )
            )
    return out


def _runs(
    states: list[tuple[datetime, Any]],
    start: datetime,
    end: datetime,
    label: Callable[[datetime], Any],
) -> list[list[Any]]:
    """``[start, end, label]`` over the window, one per change of label."""
    runs: list[list[Any]] = []
    for a, b in itertools.pairwise(_cuts((states,), start, end)):
        value = label(a)
        if runs and runs[-1][2] == value:
            runs[-1][1] = b
        else:
            runs.append([a, b, value])
    return runs


def _absorb_short(runs: list[list[Any]], shortest: timedelta) -> list[list[Any]]:
    """Merge runs shorter than ``shortest`` into their longer known neighbour.

    The shortest is merged first, so a sliver between two halves of one
    activity joins them. Unknown stretches are never grown nor absorbed. A run
    that fills the whole period stays, however short.
    """
    runs = [r[:] for r in runs]
    while True:
        short = [
            i for i, r in enumerate(runs) if r[2] is not None and r[1] - r[0] < shortest
        ]
        if not short or len(runs) == 1:
            return runs
        i = min(short, key=lambda k: runs[k][1] - runs[k][0])
        neighbours = [
            j
            for j in (i - 1, i + 1)
            if 0 <= j < len(runs)
            and runs[j][2] is not None
            and (runs[j][1] == runs[i][0] or runs[j][0] == runs[i][1])
        ]
        if not neighbours:
            runs[i][2] = None  # an isolated sliver: suggest nothing for it
            continue
        j = max(neighbours, key=lambda k: runs[k][1] - runs[k][0])
        lo, hi = min(i, j), max(i, j)
        merged = [runs[lo][0], runs[hi][1], runs[j][2]]
        runs[lo : hi + 1] = [merged]
        # Neighbours that now share a label become one run.
        k = max(lo - 1, 0)
        while k + 1 < len(runs):
            if runs[k][2] == runs[k + 1][2] and runs[k][1] == runs[k + 1][0]:
                runs[k : k + 2] = [[runs[k][0], runs[k + 1][1], runs[k][2]]]
            else:
                k += 1


def _uncovered(
    a: datetime, b: datetime, covered: list[tuple[datetime, datetime]]
) -> list[tuple[datetime, datetime]]:
    pieces: list[tuple[datetime, datetime]] = []
    at = a
    for c_start, c_end in covered:
        if c_end <= at or c_start >= b:
            continue
        if c_start > at:
            pieces.append((at, c_start))
        at = max(at, c_end)
        if at >= b:
            break
    if at < b:
        pieces.append((at, b))
    return pieces


def _mean(
    series: list[tuple[datetime, float | None]] | None, a: datetime, b: datetime
) -> float | None:
    """Time-weighted mean over ``a``..``b`` as 0-1 (the sensor is a percentage)."""
    if not series:
        return None
    total = weight = 0.0
    points = _cuts((series,), a, b)
    for p, q in itertools.pairwise(points):
        value = _value_at(series, p)
        if value is None:
            continue
        seconds = (q - p).total_seconds()
        total += value * seconds
        weight += seconds
    return total / weight / 100 if weight > 0 else None
