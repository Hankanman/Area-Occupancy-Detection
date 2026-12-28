"""Tests for live area transitions (#603)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import math
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.transitions import (
    TransitionShadow,
    TransitionShadowState,
    _hour_of_week,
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


def _walked(
    *steps: tuple[float, str, bool], adjacency: dict[str, set[str]] = ADJACENCY
) -> dict[str, dict[str, float]]:
    """The counts after these steps, over all hours: chain -> to -> count."""
    shadow = TransitionShadow()
    labels: dict[str, bool] = {}
    for seconds, area, occupied in steps:
        labels[area] = occupied
        shadow.observe(now=_t(seconds), labels=dict(labels), adjacency=adjacency)
    return _over_hours(shadow)


def _over_hours(shadow: TransitionShadow) -> dict[str, dict[str, float]]:
    totals: dict[str, dict[str, float]] = {}
    for chain, by_hour in shadow.state.counts.items():
        for tos in by_hour.values():
            for to_area, n in tos.items():
                row = totals.setdefault(chain, {})
                row[to_area] = round(row.get(to_area, 0.0) + n, 2)
    return totals


class TestDetectTransitions:
    """Which walks count, and which are too slow or not walks at all."""

    @pytest.mark.parametrize(("gap", "counted"), [(60, True), (61, False)])
    def test_transition_outside_window_skipped(self, gap: int, counted: bool) -> None:
        counts = _walked(
            (0, "Hall", True), (100, "Hall", False), (100 + gap, "Kitchen", True)
        )
        assert counts == ({"Hall|": {"Kitchen": 1.0}} if counted else {})

    def test_two_hop_chain_emitted_alongside_one_hop(self) -> None:
        assert _walked(
            (0, "Bedroom", True),
            (60, "Bedroom", False),
            (90, "Hall", True),
            (120, "Hall", False),
            (150, "Kitchen", True),
        ) == {
            "Bedroom|": {"Hall": 1.0},
            "Hall|": {"Kitchen": 1.0},
            "Bedroom|Hall": {"Kitchen": 1.0},
        }

    def test_two_hop_skipped_when_the_first_pair_is_not_adjacent(self) -> None:
        assert _walked(
            (0, "Lounge", True),
            (60, "Lounge", False),
            (90, "Hall", True),
            (120, "Hall", False),
            (150, "Bedroom", True),
        ) == {"Hall|": {"Bedroom": 1.0}}

    def test_self_transition_never_recorded(self) -> None:
        """Even if the area is set as its own neighbour."""
        assert (
            _walked(
                (0, "Lounge", True),
                (60, "Lounge", False),
                (90, "Lounge", True),
                adjacency={"Lounge": {"Lounge"}},
            )
            == {}
        )

    @pytest.mark.parametrize("order", [("Hall", "Kitchen"), ("Kitchen", "Hall")])
    def test_leaving_and_arriving_in_one_tick_counts(
        self, order: tuple[str, str]
    ) -> None:
        """Whichever area is looked at first."""
        shadow = TransitionShadow()
        for seconds, occupied in ((0, "Hall"), (60, "Kitchen")):
            shadow.observe(
                now=_t(seconds),
                labels={name: name == occupied for name in order},
                adjacency=ADJACENCY,
            )
        assert _over_hours(shadow) == {"Hall|": {"Kitchen": 1.0}}

    def test_a_flicker_in_the_middle_room_keeps_the_two_hop_chain(self) -> None:
        """The hall's ends in a row are one, so the bedroom is still before it."""
        counts = _walked(
            (0, "Bedroom", True),
            (60, "Bedroom", False),
            (90, "Hall", True),
            (120, "Hall", False),
            (130, "Hall", True),
            (140, "Hall", False),
            (150, "Kitchen", True),
        )
        assert counts["Bedroom|Hall"] == {"Kitchen": 1.0}

    @pytest.mark.parametrize(("arrives", "chained"), [(360, True), (361, False)])
    def test_a_two_hop_chain_starts_within_five_minutes(
        self, arrives: int, chained: bool
    ) -> None:
        """Bedroom left at 60 s; only the arrival in the kitchen is later."""
        counts = _walked(
            (0, "Bedroom", True),
            (60, "Bedroom", False),
            (90, "Hall", True),
            (340, "Hall", False),
            (arrives, "Kitchen", True),
        )
        assert counts["Hall|"] == {"Kitchen": 1.0}
        assert ("Bedroom|Hall" in counts) is chained

    @pytest.mark.parametrize(("left", "chained"), [(300, True), (301, False)])
    def test_the_two_ends_of_a_chain_are_within_five_minutes(
        self, left: int, chained: bool
    ) -> None:
        """Also after a clock went back.

        The end recorded under the wrong, later time comes first, so the
        old ones behind it aren't dropped before the kitchen fills.
        """
        shadow = TransitionShadow(
            TransitionShadowState(
                occupied={"Hall": True},
                recent_ends=[("Lounge", _t(7200)), ("Bedroom", _t(0))],
            )
        )
        for seconds, kitchen in ((left, False), (left + 10, True)):
            shadow.observe(
                now=_t(seconds),
                labels={"Hall": False, "Kitchen": kitchen},
                adjacency=ADJACENCY,
            )
        counts = _over_hours(shadow)
        assert counts["Hall|"] == {"Kitchen": 1.0}
        assert ("Bedroom|Hall" in counts) is chained


YEAR = timedelta(days=365)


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
        shadow.observe(now=_t(3570), labels={}, adjacency=ADJACENCY)
        assert shadow.state.last_decay == _t(3600)
        # Before: the anchor moved back, so the next tick decayed that time a
        # second time.
        shadow.observe(now=_t(3600), labels={}, adjacency=ADJACENCY)
        assert shadow.state.counts["Hall|"][12]["Kitchen"] == pytest.approx(4.0)

    def test_a_clock_that_was_ahead_does_not_stop_the_decay(self) -> None:
        shadow = TransitionShadow(
            TransitionShadowState(
                counts={"Hall|": {12: {"Kitchen": 4.0}}}, last_decay=_t(0) + YEAR
            )
        )
        shadow.observe(now=_t(0), labels={}, adjacency=ADJACENCY)
        assert shadow.state.last_decay == _t(0)
        shadow.observe(now=_t(0) + YEAR, labels={}, adjacency=ADJACENCY)
        assert shadow.state.counts["Hall|"][12]["Kitchen"] < 1.0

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

    @pytest.mark.parametrize("data", [None, [], "x", 3])
    def test_a_non_mapping_restores_empty(self, data: object) -> None:
        assert TransitionShadowState.from_dict(data) == TransitionShadowState()

    def test_round_trip(self) -> None:
        shadow = _live()
        assert TransitionShadowState.from_dict(shadow.state.to_dict()) == shadow.state


class TestCoordinatorWiring:
    async def test_ticks_feed_the_shadow(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        await coordinator.update()
        area_name = coordinator.get_area_names()[0]
        assert area_name in coordinator.transitions.shadow.state.occupied


class TestSeedAndSwitch:
    """The live counts carry on from the recorder's history (#500)."""

    def test_seed_replaces_the_counts_and_decays_from_then(self) -> None:
        shadow = _live()
        shadow.seed({"Hall|": {12: {"Kitchen": 8.0}}}, T)
        assert shadow.state.seeded
        assert shadow.snapshot_counts() == {("Hall", ""): {12: {"Kitchen": 8.0}}}
        shadow.observe(now=T + timedelta(days=30), labels={}, adjacency=ADJACENCY)
        assert shadow.state.counts["Hall|"][12]["Kitchen"] == pytest.approx(4.0)
        restored = TransitionShadowState.from_dict(shadow.state.to_dict())
        assert restored.seeded

    def test_live_counts_that_go_back_further_are_kept(self) -> None:
        """A month of live counts isn't swapped for ten days of history."""
        shadow = TransitionShadow(
            TransitionShadowState(
                counts={"Hall|": {12: {"Kitchen": 40.0}}}, last_decay=T
            )
        )
        shadow.seed({"Hall|": {12: {"Kitchen": 8.0}}}, T + timedelta(days=30))
        assert shadow.state.seeded
        # Decayed by one half-life to the time of the seed: 20 > 8.
        assert shadow.state.counts["Hall|"][12]["Kitchen"] == pytest.approx(20.0)
        assert shadow.state.last_decay == T + timedelta(days=30)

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
        history = {"A|": {5: {"B": 3.0}}}
        seed = AsyncMock(return_value=history)
        with patch.object(
            coordinator, "seed_source", return_value=Mock(async_transitions=seed)
        ):
            await coordinator.transitions.async_seed()
            await coordinator.transitions.async_seed()
        seed.assert_awaited_once()
        assert coordinator.transitions.shadow.state.seeded

        coordinator.transitions.shadow.state.counts["A|"][5]["B"] = 5.0
        await coordinator.transitions.async_load_snapshot()
        snapshot = coordinator.transitions.snapshot
        assert snapshot.counts[("A", "")][5]["B"] == 5.0
