"""Tests for the adjacency snapshot's transition lookups (#454, #502)."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.area_occupancy.learning.adjacency import (
    LEVEL_1HOP_HOUR_OF_WEEK,
    LEVEL_1HOP_UNBUCKETED,
    LEVEL_2HOP_HOUR_OF_DAY,
    LEVEL_2HOP_HOUR_OF_WEEK,
    LEVEL_2HOP_UNBUCKETED,
    LEVEL_STATIC_DEFAULT,
    AdjacencySnapshot,
    TransitionDistribution,
    TransitionLookupResult,
)

Rows = list[tuple[str, str, str, int, float]]


def _snapshot(rows: Rows) -> AdjacencySnapshot:
    """A snapshot of ``(from, mid, to, hour of week, count)`` rows."""
    counts: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
    for from_area, mid_area, to_area, hour, count in rows:
        counts.setdefault((from_area, mid_area), {}).setdefault(hour, {})[to_area] = (
            count
        )
    return AdjacencySnapshot(counts=counts)


def _lookup(rows: Rows, **kwargs: Any) -> TransitionLookupResult:
    return _snapshot(rows).lookup(**kwargs)


def _lookup_distribution(rows: Rows, **kwargs: Any) -> TransitionDistribution:
    return _snapshot(rows).lookup_distribution(**kwargs)


class TestSnapshotLookup:
    """Six-level smoothing fallback exercised one level at a time."""

    def test_level1_specific_two_hop_at_exact_hour(self) -> None:
        """Enough specific 2-hop data → ratio at the exact (weekday, hour)."""
        rows = [
            ("hall", "study", "bathroom", 42, 6.0),
            ("hall", "study", "bedroom", 42, 4.0),
        ]

        result = _lookup(
            rows,
            from_area="hall",
            mid_area="study",
            to_area="bathroom",
            hour_of_week=42,
        )
        assert result.level == LEVEL_2HOP_HOUR_OF_WEEK
        assert result.probability == pytest.approx(0.6)
        assert result.observed_count == pytest.approx(6.0)
        assert result.total_count == pytest.approx(10.0)

    def test_level2_collapses_across_weekdays_when_specific_is_thin(self) -> None:
        """Not enough at the exact hour-of-week → fall through to hour-of-day."""
        # hour_of_week 42 (Wed 18:00) too thin (< N_SPECIFIC=5);
        # but spread across multiple weekdays at hour-of-day 18 we have
        # enough (>= N_HOUR=20).
        rows = [
            ("hall", "study", "bathroom", 42, 1.0),
            ("hall", "study", "bedroom", 42, 1.0),
            # 18 = same hour-of-day across other weekdays (mod 24)
            ("hall", "study", "bathroom", 18, 6.0),
            ("hall", "study", "bedroom", 18, 4.0),
            ("hall", "study", "bathroom", 66, 5.0),
            ("hall", "study", "bedroom", 66, 5.0),
        ]

        result = _lookup(
            rows,
            from_area="hall",
            mid_area="study",
            to_area="bathroom",
            hour_of_week=42,
        )
        assert result.level == LEVEL_2HOP_HOUR_OF_DAY
        # totals: 12 to bathroom, 10 to bedroom = 22 total at hour-of-day 18
        assert result.total_count == pytest.approx(22.0)
        assert result.observed_count == pytest.approx(12.0)
        assert result.probability == pytest.approx(12 / 22)

    def test_level3_falls_through_to_unbucketed_two_hop(self) -> None:
        """Neither hour-of-week nor hour-of-day has enough → un-bucketed 2-hop."""
        # Spread evenly so no single (hour) bucket reaches N_HOUR=20 — but
        # all hours combined exceed N_CHAIN=50.
        rows = []
        for hour in range(0, 168, 12):
            rows.append(("hall", "study", "bathroom", hour, 4.0))
            rows.append(("hall", "study", "bedroom", hour, 1.0))

        result = _lookup(
            rows,
            from_area="hall",
            mid_area="study",
            to_area="bathroom",
            hour_of_week=42,
        )
        assert result.level == LEVEL_2HOP_UNBUCKETED
        # 14 buckets × 4.0 = 56 to bathroom, 14 × 1.0 = 14 to bedroom
        assert result.total_count == pytest.approx(70.0)
        assert result.observed_count == pytest.approx(56.0)
        assert result.probability == pytest.approx(56 / 70)

    def test_level4_falls_through_to_one_hop_at_exact_hour(self) -> None:
        """No 2-hop data at all → 1-hop at exact hour-of-week takes over."""
        rows = [
            # 1-hop: enough at exact hour for N_SPECIFIC=5
            ("hall", "", "bathroom", 42, 4.0),
            ("hall", "", "bedroom", 42, 2.0),
        ]

        # Trajectory study → hall → ?: chains are stored oldest first, so
        # from=study, mid=hall. No 2-hop rows yet, so the walk falls to the
        # equivalent 1-hop chain hall → ?.
        result = _lookup(
            rows,
            from_area="study",
            mid_area="hall",
            to_area="bathroom",
            hour_of_week=42,
        )
        assert result.level == LEVEL_1HOP_HOUR_OF_WEEK
        assert result.probability == pytest.approx(4 / 6)
        assert result.observed_count == pytest.approx(4.0)
        assert result.total_count == pytest.approx(6.0)

    def test_level5_falls_through_to_one_hop_unbucketed(self) -> None:
        """1-hop at exact hour too thin → 1-hop un-bucketed."""
        rows = []
        for hour in range(0, 168, 8):
            rows.append(("hall", "", "bathroom", hour, 1.0))
            rows.append(("hall", "", "bedroom", hour, 1.0))

        result = _lookup(
            rows,
            from_area="study",
            mid_area="hall",
            to_area="bathroom",
            hour_of_week=42,
        )
        assert result.level == LEVEL_1HOP_UNBUCKETED
        # 21 bucket-pairs × 1.0 each = 21 to each → 42 total
        assert result.total_count == pytest.approx(42.0)
        assert result.probability == pytest.approx(0.5)

    def test_one_hop_fallback_uses_the_most_recent_area(self) -> None:
        """For ``study → hall → ?`` the 1-hop fallback is ``hall → ?``.

        Both areas have 1-hop rows with different shapes, so the two readings
        give different answers: from hall, P(bathroom) = 4 / (4 + 2) = 0.667;
        from study (the bug, "where do people go after the study") it would
        be 1 / (1 + 9) = 0.1.
        """
        rows = [
            ("hall", "", "bathroom", 42, 4.0),
            ("hall", "", "bedroom", 42, 2.0),
            ("study", "", "bathroom", 42, 1.0),
            ("study", "", "bedroom", 42, 9.0),
        ]

        result = _lookup(
            rows,
            from_area="study",
            mid_area="hall",
            to_area="bathroom",
            hour_of_week=42,
        )

        assert result.level == LEVEL_1HOP_HOUR_OF_WEEK
        assert result.probability == pytest.approx(4 / 6)

    def test_level6_static_default_when_no_data(self) -> None:
        """No data at any level → static default."""
        result = _lookup(
            [],
            from_area="hall",
            mid_area="study",
            to_area="bathroom",
            hour_of_week=42,
        )
        assert result.level == LEVEL_STATIC_DEFAULT
        assert result.probability == pytest.approx(0.3)
        assert result.observed_count == 0.0
        assert result.total_count == 0.0

    def test_static_default_override_is_respected(self) -> None:
        """Caller-supplied static_default overrides the constants module value."""
        result = _lookup(
            [],
            from_area="A",
            mid_area="",
            to_area="B",
            hour_of_week=0,
            static_default=0.123,
        )
        assert result.level == LEVEL_STATIC_DEFAULT
        assert result.probability == pytest.approx(0.123)

    def test_empty_mid_area_skips_two_hop_levels(self) -> None:
        """``mid_area=""`` means no W known — skip levels 1-3.

        Even if there's plenty of 2-hop data with some other mid, the
        caller is asking the 1-hop question.
        """
        # Plenty of 2-hop data — but caller signals 1-hop only.
        rows = [
            ("hall", "study", "bathroom", 42, 99.0),
            ("hall", "study", "bedroom", 42, 99.0),
            # 1-hop also has data
            ("hall", "", "bathroom", 42, 7.0),
            ("hall", "", "bedroom", 42, 3.0),
        ]

        result = _lookup(
            rows,
            from_area="hall",
            mid_area="",
            to_area="bathroom",
            hour_of_week=42,
        )
        assert result.level == LEVEL_1HOP_HOUR_OF_WEEK
        assert result.probability == pytest.approx(0.7)


class TestLookupTransitionDistribution:
    """The full-distribution lookup (#502) and its probability equivalence."""

    def test_distribution_matches_probability_per_destination(self) -> None:
        """Every destination's share equals the single-destination lookup.

        The probability function delegates to the distribution function;
        this guards the contract from the other side, including the
        real-zero for a destination unobserved at a trusted level.
        """
        rows = [
            ("hall", "study", "bathroom", 42, 6.0),
            ("hall", "study", "bedroom", 42, 4.0),
        ]

        dist = _lookup_distribution(
            rows, from_area="hall", mid_area="study", hour_of_week=42
        )
        assert dist.level == LEVEL_2HOP_HOUR_OF_WEEK
        assert dist.total_count == pytest.approx(10.0)
        assert dist.probabilities == {
            "bathroom": pytest.approx(0.6),
            "bedroom": pytest.approx(0.4),
        }
        assert sum(dist.probabilities.values()) == pytest.approx(1.0)

        for destination in ("bathroom", "bedroom", "kitchen"):
            single = _lookup(
                rows,
                from_area="hall",
                mid_area="study",
                to_area=destination,
                hour_of_week=42,
            )
            assert single.probability == pytest.approx(
                dist.probabilities.get(destination, 0.0)
            )
            assert single.level == dist.level

    def test_empty_mid_area_skips_two_hop_levels(self) -> None:
        """mid_area='' starts the walk at the 1-hop levels, like the scalar lookup."""
        rows = [
            ("hall", "", "bathroom", 42, 8.0),
            ("hall", "", "bedroom", 42, 2.0),
        ]
        dist = _lookup_distribution(
            rows, from_area="hall", mid_area="", hour_of_week=42
        )
        assert dist.level == LEVEL_1HOP_HOUR_OF_WEEK
        assert dist.probabilities["bathroom"] == pytest.approx(0.8)

    def test_no_data_returns_static_default_level(self) -> None:
        """With nothing seeded, the distribution is empty at level 6."""
        dist = _lookup_distribution(
            [], from_area="nowhere", mid_area="", hour_of_week=0
        )
        assert dist.level == LEVEL_STATIC_DEFAULT
        assert dist.probabilities == {}
        assert dist.total_count == 0.0
