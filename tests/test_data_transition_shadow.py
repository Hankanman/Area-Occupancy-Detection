"""Tests for live area transitions (#603)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import math
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.transition_shadow import (
    TransitionShadow,
    TransitionShadowState,
    _hour_of_week,
)
from custom_components.area_occupancy.db.transitions import (
    _AreaEvent,
    _detect_transitions,
)

T = datetime(2026, 10, 7, 12, tzinfo=UTC)
ADJACENCY = {
    "Bedroom": {"Hall"},
    "Hall": {"Bedroom", "Kitchen"},
    "Kitchen": {"Hall", "Lounge"},
    "Lounge": {"Kitchen"},
}
# (seconds, area, now occupied?) — Bedroom 0-100, Hall 110-200,
# Kitchen from 230, Lounge from 400.
STEPS = [
    (0, "Bedroom", True),
    (100, "Bedroom", False),
    (110, "Hall", True),
    (200, "Hall", False),
    (230, "Kitchen", True),
    (400, "Lounge", True),
]


def _t(seconds: float) -> datetime:
    return T + timedelta(seconds=seconds)


def _live() -> TransitionShadow:
    shadow = TransitionShadow()
    labels: dict[str, bool] = {}
    for seconds, area, occupied in STEPS:
        labels[area] = occupied
        shadow.observe(now=_t(seconds), labels=dict(labels), adjacency=ADJACENCY)
    return shadow


def _flatten(shadow: TransitionShadow) -> list[tuple[str, str, str, int]]:
    out = []
    for chain, by_hour in shadow.state.counts.items():
        from_area, mid_area = chain.split("|")
        for hour, tos in by_hour.items():
            out.extend(
                (from_area, mid_area, to_area, hour)
                for to_area, n in tos.items()
                if n > 0.5
            )
    return sorted(out)


class TestDetection:
    def test_hand_computed_walk(self) -> None:
        """Bedroom -> Hall -> Kitchen, with the 2-hop chain; Lounge too late."""
        hour = _hour_of_week(_t(110))
        assert _flatten(_live()) == sorted(
            [
                ("Bedroom", "", "Hall", hour),
                ("Hall", "", "Kitchen", hour),
                ("Bedroom", "Hall", "Kitchen", hour),
            ]
        )

    def test_matches_the_database_detector(self) -> None:
        """The same event stream through db.transitions gives the same set."""
        events = [
            _AreaEvent(timestamp=_t(s), area_name=a, is_start=occ)
            for s, a, occ in STEPS
        ]
        assert sorted(_detect_transitions(events, ADJACENCY)) == _flatten(_live())

    def test_non_adjacent_rooms_are_not_counted(self) -> None:
        shadow = TransitionShadow()
        shadow.observe(now=_t(0), labels={"Bedroom": True}, adjacency=ADJACENCY)
        shadow.observe(now=_t(10), labels={"Bedroom": False}, adjacency=ADJACENCY)
        shadow.observe(
            now=_t(20), labels={"Bedroom": False, "Lounge": True}, adjacency=ADJACENCY
        )
        assert shadow.state.counts == {}

    def test_counts_decay_with_the_recency_half_life(self) -> None:
        shadow = _live()
        before = shadow.state.counts["Bedroom|"]
        hour = next(iter(before))
        shadow.observe(now=_t(400) + timedelta(days=30), labels={}, adjacency=ADJACENCY)
        # 30 days is one half-life; the count, made at 110 s, had also
        # decayed for the 290 s before that (x0.99992).
        assert shadow.state.counts["Bedroom|"][hour]["Hall"] == pytest.approx(
            0.5, abs=1e-3
        )


class TestRobustness:
    """Bad stored data, out-of-order ticks and dead counts (#673)."""

    @pytest.mark.parametrize(("days", "kept"), [(390, True), (420, False)])
    def test_dead_counts_are_dropped(self, days: int, kept: bool) -> None:
        """A count of 1 falls below 1e-4 after about 399 days (13.3 half-lives)."""
        shadow = TransitionShadow(
            TransitionShadowState(
                counts={"Hall|": {12: {"Kitchen": 1.0}}}, last_decay=_t(0)
            )
        )
        shadow.observe(now=_t(0) + timedelta(days=days), labels={}, adjacency=ADJACENCY)
        assert ("Hall|" in shadow.state.counts) is kept

    def test_an_out_of_order_tick_does_not_move_the_decay_back(self) -> None:
        shadow = TransitionShadow(
            TransitionShadowState(
                counts={"Hall|": {12: {"Kitchen": 4.0}}}, last_decay=_t(3600)
            )
        )
        shadow.observe(now=_t(0), labels={}, adjacency=ADJACENCY)
        assert shadow.state.last_decay == _t(3600)
        # Before: the anchor moved back an hour, so the next tick decayed
        # that hour a second time.
        shadow.observe(now=_t(3600), labels={}, adjacency=ADJACENCY)
        assert shadow.state.counts["Hall|"][12]["Kitchen"] == pytest.approx(4.0)

    def test_bad_parts_of_stored_state_are_dropped_one_by_one(self) -> None:
        state = TransitionShadowState.from_dict(
            {
                "counts": {
                    "Hall|": {
                        "12": {"Kitchen": 3, "Bad": "x", "Neg": -1},
                        "999": {"Kitchen": 1},
                    },
                    "Junk|": "not a mapping",
                },
                "last_decay": "not a date",
                "occupied": {"Hall": 1},
                "recent_ends": [["Hall", T.isoformat()], ["Bad"], 7],
                "diff_history": [
                    {"date": "2026-10-07", "max_diff": 0.1},
                    {"date": "nope", "max_diff": 0.2},
                ],
            }
        )
        # Before: any one bad value emptied the whole state.
        assert state.counts == {"Hall|": {12: {"Kitchen": 3.0}}}
        assert state.last_decay is None
        assert state.occupied == {"Hall": True}
        assert state.recent_ends == [("Hall", T)]
        assert state.diff_history == [{"date": "2026-10-07", "max_diff": 0.1}]

    def test_an_overflowing_number_drops_only_its_entry(self) -> None:
        state = TransitionShadowState.from_dict(
            {
                "occupied": {"Hall": True},
                "diff_history": [
                    {"date": "2026-10-06", "max_diff": 10**400},
                    {"date": "2026-10-07", "max_diff": 0.1},
                ],
            }
        )
        assert state.occupied == {"Hall": True}
        assert state.diff_history == [{"date": "2026-10-07", "max_diff": 0.1}]

    def test_an_overflowing_timestamp_or_hour_drops_only_itself(self) -> None:
        """Year 1 at +01:00 overflows converting to UTC; an infinite hour key."""
        state = TransitionShadowState.from_dict(
            {
                "counts": {"Hall|": {math.inf: {"Kitchen": 1}, 12: {"Kitchen": 2}}},
                "last_decay": "0001-01-01T00:00:00+01:00",
                "occupied": {"Hall": True},
            }
        )
        assert state.last_decay is None
        assert state.counts == {"Hall|": {12: {"Kitchen": 2.0}}}
        assert state.occupied == {"Hall": True}

    def test_a_streak_reaching_the_first_date_stops_there(self) -> None:
        shadow = TransitionShadow(
            TransitionShadowState(
                diff_history=[
                    {"date": "0001-01-01", "max_diff": 0.0},
                    {"date": "0001-01-02", "max_diff": 0.0},
                ]
            )
        )
        assert shadow.days_within_tolerance(0.05) == 2

    @pytest.mark.parametrize("data", [None, [], "x", 3])
    def test_a_non_mapping_restores_empty(self, data: object) -> None:
        assert TransitionShadowState.from_dict(data) == TransitionShadowState()


class TestCompare:
    def test_next_room_shares(self) -> None:
        """Live Hall -> Kitchen 4, Bedroom 1 (0.8/0.2); DB 3/2 (0.6/0.4): 0.2."""
        shadow = TransitionShadow(
            TransitionShadowState(counts={"Hall|": {12: {"Kitchen": 4, "Bedroom": 1}}})
        )
        result = shadow.compare({"Hall|": {12: {"Kitchen": 3, "Bedroom": 2}}})
        assert result["max_diff"] == pytest.approx(0.2)

    def test_thin_chains_are_not_compared(self) -> None:
        shadow = TransitionShadow(
            TransitionShadowState(counts={"Hall|": {12: {"Kitchen": 2}}})
        )
        assert shadow.compare({"Hall|": {12: {"Bedroom": 9}}})["max_diff"] is None

    def test_round_trip(self) -> None:
        shadow = _live()
        assert TransitionShadowState.from_dict(shadow.state.to_dict()) == shadow.state


class TestCoordinatorWiring:
    async def test_ticks_feed_the_shadow(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        await coordinator.update()
        area_name = coordinator.get_area_names()[0]
        assert area_name in coordinator.transition_shadow.state.occupied


class TestSeedAndSwitch:
    """The live counts take over from the database's once seeded (#500)."""

    def test_seed_replaces_the_counts_and_decays_from_then(self) -> None:
        shadow = _live()
        shadow.seed({"Hall|": {12: {"Kitchen": 8.0}}}, T)
        assert shadow.state.seeded
        assert shadow.snapshot_counts() == {("Hall", ""): {12: {"Kitchen": 8.0}}}
        shadow.observe(now=T + timedelta(days=30), labels={}, adjacency=ADJACENCY)
        assert shadow.state.counts["Hall|"][12]["Kitchen"] == pytest.approx(4.0)
        restored = TransitionShadowState.from_dict(shadow.state.to_dict())
        assert restored.seeded

    def test_forget_area_drops_its_chains(self) -> None:
        shadow = _live()
        shadow.forget_area("Hall")
        assert all("Hall" not in chain.split("|") for chain in shadow.state.counts)
        assert all(
            "Hall" not in tos
            for by_hour in shadow.state.counts.values()
            for tos in by_hour.values()
        )
        assert "Hall" not in shadow.state.occupied

    async def test_coordinator_seeds_once_and_the_snapshot_uses_live_counts(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        database = {"A|": {5: {"B": 3.0}}}
        seed = AsyncMock(return_value=database)
        with (
            patch(
                "custom_components.area_occupancy.database_seed.async_transition_seed",
                seed,
            ),
            patch.object(
                coordinator, "async_seed_database", AsyncMock(return_value=Mock())
            ),
        ):
            await coordinator.async_seed_transitions()
            await coordinator.async_seed_transitions()
        seed.assert_awaited_once()
        assert coordinator.transition_shadow.state.seeded

        coordinator.transition_shadow.state.counts["A|"][5]["B"] = 5.0
        await coordinator.async_load_adjacency_snapshot()
        snapshot = coordinator._adjacency_snapshot  # noqa: SLF001
        assert snapshot.counts[("A", "")][5]["B"] == 5.0
