"""Adjacent areas: the household's recent trajectory and transition lookups.

The adjacency boost and decay modifier (#454) that once bent each area's
probability by hand-tuned gains are gone (#690): house-wide context learns
what a neighbour's recent occupancy means for each room from its own
history. What remains here is shared plumbing for the learners that still
read the household's movements (sojourn, prediction): the
:class:`Trajectory` a move left behind, and the :class:`AdjacencySnapshot`
of neighbours and transition counts with its lookups.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol

from ..const import (
    ADJACENCY_N_CHAIN,
    ADJACENCY_N_HOUR,
    ADJACENCY_N_PAIR,
    ADJACENCY_N_SPECIFIC,
)

if TYPE_CHECKING:
    from datetime import datetime


# How much an adjacent area counts for when no level has enough data.
ADJACENT_INFLUENCE: Final = 0.3


# A small Protocol matching the signature of ``AdjacencySnapshot.lookup`` so
# callers and tests can pass either the real function or a stub. Keyword-only
# fields match the public API.
class TransitionLookupFn(Protocol):
    """Callable that returns ``P(to | from, mid, hour)`` with smoothing fallback."""

    def __call__(
        self,
        *,
        from_area: str,
        mid_area: str,
        to_area: str,
        hour_of_week: int,
    ) -> TransitionLookupResult:
        """Return ``P(to_area | from_area, mid_area, hour_of_week)``."""
        ...


@dataclass(frozen=True)
class Trajectory:
    """The household's recent departures.

    Attributes:
        prev_area: The area most recently left (one hop back). ``None``
            when no other area was left within the trajectory window.
        prev_prev_area: The area left before ``prev_area`` (two hops
            back). ``None`` until a 2-hop trajectory exists.
        hour_of_week: 0..167 bucket for time-of-day learning. Caller
            computes this from the current local time.
        prev_end_time: When ``prev_area`` was left.
    """

    prev_area: str | None
    prev_prev_area: str | None
    hour_of_week: int
    prev_end_time: datetime | None = None


# ─── lookup: six-level smoothing fallback ────────────────────────────


# Public level labels — surfaced in diagnostics so users can see which
# fallback level decided their probability.
LEVEL_2HOP_HOUR_OF_WEEK = "2hop_hour_of_week"
LEVEL_2HOP_HOUR_OF_DAY = "2hop_hour_of_day"
LEVEL_2HOP_UNBUCKETED = "2hop_unbucketed"
LEVEL_1HOP_HOUR_OF_WEEK = "1hop_hour_of_week"
LEVEL_1HOP_UNBUCKETED = "1hop_unbucketed"
LEVEL_STATIC_DEFAULT = "static_default"


@dataclass(frozen=True)
class TransitionLookupResult:
    """Result of a transition probability lookup.

    ``probability`` is in [0, 1]. ``level`` is one of the ``LEVEL_*``
    constants describing which fallback layer fired. ``observed_count``
    is the count of the matching ``to_area`` observations at that
    level (0 for the static default). ``total_count`` is the total
    of the normalisation denominator at the level (count of all
    observed destinations from the same source).
    """

    probability: float
    level: str
    observed_count: float
    total_count: float


@dataclass(frozen=True)
class TransitionDistribution:
    """Full destination distribution from one trusted fallback level.

    ``probabilities`` maps each observed destination to its share of the
    level's total (an unobserved destination at a trusted level is a
    real zero — simply absent). ``level`` is the ``LEVEL_*`` constant
    that fired; ``total_count`` its normalisation denominator. At
    ``LEVEL_STATIC_DEFAULT`` the map is empty and ``total_count`` is 0:
    no level had enough data to trust.
    """

    probabilities: dict[str, float]
    level: str
    total_count: float


@dataclass(frozen=True)
class AdjacencySnapshot:
    """In-memory copy of one entry's adjacency index and transition counts.

    The coordinator refreshes on every sensor state change and every decay
    tick, so what it looks up is kept ready here. It rebuilds the snapshot
    when the configuration is saved, an area is purged, or the hourly
    analysis has run.

    ``counts`` maps ``(from_area, mid_area)`` → ``hour_of_week`` →
    ``to_area`` → count. The hour-of-day and whole-week sums that the wider
    fallback levels need are added up once, on construction, so each level
    of a per-tick lookup is a dict read rather than a pass over every hour.
    """

    adjacency_index: dict[str, set[str]] = field(default_factory=dict)
    counts: dict[tuple[str, str], dict[int, dict[str, float]]] = field(
        default_factory=dict
    )
    _by_hour_of_day: dict[tuple[str, str], dict[int, dict[str, float]]] = field(
        init=False, repr=False, compare=False
    )
    _whole_week: dict[tuple[str, str], dict[str, float]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Pre-sum the hour-of-day and whole-week scopes of ``counts``."""
        by_hour_of_day: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
        whole_week: dict[tuple[str, str], dict[str, float]] = {}
        for chain, by_hour in self.counts.items():
            chain_by_hour_of_day = by_hour_of_day.setdefault(chain, {})
            chain_week = whole_week.setdefault(chain, {})
            for hour, per_to_area in by_hour.items():
                day_sums = chain_by_hour_of_day.setdefault(hour % 24, {})
                for to_area, count in per_to_area.items():
                    day_sums[to_area] = day_sums.get(to_area, 0.0) + count
                    chain_week[to_area] = chain_week.get(to_area, 0.0) + count
        # Frozen dataclass: the derived views are assigned once, here.
        object.__setattr__(self, "_by_hour_of_day", by_hour_of_day)
        object.__setattr__(self, "_whole_week", whole_week)

    def pair_counts(
        self,
        from_area: str,
        mid_area: str,
        *,
        hour_of_week: int | None = None,
        hour_of_day: int | None = None,
    ) -> dict[str, float]:
        """Return counts summed by ``to_area`` for the requested chain scope.

        ``hour_of_week`` selects a specific (weekday, hour) bucket.
        ``hour_of_day`` (0..23) collapses across weekdays at a given hour.
        Pass neither to aggregate over the entire week. The returned dict
        is shared with the snapshot and must not be mutated.
        """
        chain = (from_area, mid_area)
        if hour_of_week is not None:
            return self.counts.get(chain, {}).get(hour_of_week, {})
        if hour_of_day is not None:
            return self._by_hour_of_day.get(chain, {}).get(hour_of_day, {})
        return self._whole_week.get(chain, {})

    def lookup_distribution(
        self,
        *,
        from_area: str,
        mid_area: str,
        hour_of_week: int,
    ) -> TransitionDistribution:
        """Return the full next-area distribution with the six-level fallback.

        Walks six levels of progressively-wider scope until one has
        enough observations to trust, and returns every destination's
        share of that level's total — what a predictive consumer
        ("which area next?") needs. :meth:`lookup` delegates here so
        the single-destination and distribution answers can never
        disagree. Levels:

        1. Specific 2-hop chain at the exact hour-of-week
        2. Specific 2-hop chain at the same hour-of-day (collapsed weekdays)
        3. Specific 2-hop chain un-bucketed
        4. Equivalent 1-hop chain at the exact hour-of-week
        5. Equivalent 1-hop chain un-bucketed
        6. Static default (empty distribution, ``total_count`` 0)

        Chains are stored oldest first, so a 2-hop question ``W → X → ?``
        is ``from_area=W, mid_area=X``, and its equivalent 1-hop chain is
        ``X → ?`` -- levels 4-5 key on ``mid_area``, the most recent area.
        Keying them on ``from_area`` would answer "where do people go
        after W", a different question. Pass ``mid_area=""`` to skip
        levels 1-3 when only a 1-hop trajectory ``from_area → ?`` is
        known. Thresholds come from the ``ADJACENCY_N_*`` constants and
        apply to each level's total, as an unobserved destination at a
        trusted level is a real zero, not "no data".
        """
        hour_of_day = hour_of_week % 24

        levels: list[tuple[dict[str, float], str, int]] = []
        if mid_area:
            levels += [
                (
                    self.pair_counts(from_area, mid_area, hour_of_week=hour_of_week),
                    LEVEL_2HOP_HOUR_OF_WEEK,
                    ADJACENCY_N_SPECIFIC,
                ),
                (
                    self.pair_counts(from_area, mid_area, hour_of_day=hour_of_day),
                    LEVEL_2HOP_HOUR_OF_DAY,
                    ADJACENCY_N_HOUR,
                ),
                (
                    self.pair_counts(from_area, mid_area),
                    LEVEL_2HOP_UNBUCKETED,
                    ADJACENCY_N_CHAIN,
                ),
            ]
        one_hop_from = mid_area or from_area
        levels += [
            (
                self.pair_counts(one_hop_from, "", hour_of_week=hour_of_week),
                LEVEL_1HOP_HOUR_OF_WEEK,
                ADJACENCY_N_SPECIFIC,
            ),
            (
                self.pair_counts(one_hop_from, ""),
                LEVEL_1HOP_UNBUCKETED,
                ADJACENCY_N_PAIR,
            ),
        ]

        for sums, level, threshold in levels:
            total = sum(sums.values())
            if total >= threshold and total > 0:
                return TransitionDistribution(
                    probabilities={dest: count / total for dest, count in sums.items()},
                    level=level,
                    total_count=total,
                )

        return TransitionDistribution(
            probabilities={}, level=LEVEL_STATIC_DEFAULT, total_count=0.0
        )

    def lookup(
        self,
        *,
        from_area: str,
        mid_area: str,
        to_area: str,
        hour_of_week: int,
        static_default: float | None = None,
    ) -> TransitionLookupResult:
        """Look up ``P(to_area | from_area, mid_area, hour_of_week)`` with fallback.

        Delegates to :meth:`lookup_distribution` (single source of the
        six-level walk) and extracts one destination's share. The static
        default (``ADJACENT_INFLUENCE`` unless overridden) fires only when
        no level had enough data — observed/total stay 0 there to signal
        "no data".
        """
        if static_default is None:
            static_default = ADJACENT_INFLUENCE

        distribution = self.lookup_distribution(
            from_area=from_area, mid_area=mid_area, hour_of_week=hour_of_week
        )
        if distribution.level == LEVEL_STATIC_DEFAULT:
            return TransitionLookupResult(
                static_default, LEVEL_STATIC_DEFAULT, 0.0, 0.0
            )

        probability = distribution.probabilities.get(to_area, 0.0)
        return TransitionLookupResult(
            probability,
            distribution.level,
            probability * distribution.total_count,
            distribution.total_count,
        )
