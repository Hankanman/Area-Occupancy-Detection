"""Tests for house-wide context and the prior shift it gives (#690)."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
from unittest.mock import PropertyMock, patch

import pytest

from custom_components.area_occupancy.const import (
    CONTEXT_MAX_LOGIT,
    CONTEXT_MIN_OBSERVED_SECONDS,
    CONTEXT_PSEUDO_SECONDS,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.house_context import (
    ANYONE_HOME,
    COUNTED,
    PRESENCE_KNOWN,
    ROOMS_OCCUPIED,
    ContextCounts,
    HouseContext,
    HouseHours,
    cell_key,
    neighbour_bin,
    parse_cell,
)
from custom_components.area_occupancy.data.occupancy_statistics import utc
from custom_components.area_occupancy.db.transitions import AdjacencySnapshot
from custom_components.area_occupancy.utils import logit
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

T0 = utc(2026, 12, 1, 9, 59)
KEY = "zone_house"
DAY = 86400.0
HOUR = 3600.0


def _t(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


class TestCells:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0.0, 0),
            (59.9, 0),
            (60.0, 1),
            (179.0, 1),
            (180.0, 2),
            (599.0, 2),
            (600.0, 3),
            (None, 3),
        ],
    )
    def test_neighbour_bins(self, seconds: float | None, expected: int) -> None:
        assert neighbour_bin(seconds) == expected

    def test_others_are_bucketed_at_three_or_more(self) -> None:
        assert cell_key("home", 0, 0) == "home|0|0"
        assert cell_key("away", 7, 9) == "away|3|3"

    @pytest.mark.parametrize(
        "key", ["home|4|0", "out|0|0", "home|x|0", "home|0|4", "home|0", ""]
    )
    def test_malformed_keys_are_rejected(self, key: str) -> None:
        assert parse_cell(key) is None

    def test_round_trip(self) -> None:
        assert parse_cell(cell_key("unknown", 2, 1)) == ("unknown", 2, 1)


class TestFactor:
    """The logit shift a cell's history gives the prior."""

    def test_nothing_before_a_day_of_counted_time(self) -> None:
        """Same shares either side of the day gate: shifted only at a day.

        The target cell is occupied half its time and the rest 10%, so it
        would shift the prior well clear of zero if the gate weren't there.
        """

        def counts(total: float) -> ContextCounts:
            return ContextCounts(
                cells={
                    "home|1|0": [0.25 * total, 0.5 * total],
                    "home|0|3": [0.05 * total, 0.5 * total],
                }
            )

        assert counts(CONTEXT_MIN_OBSERVED_SECONDS - 1).factor("home|1|0") == 0.0
        assert counts(CONTEXT_MIN_OBSERVED_SECONDS).factor("home|1|0") > 0.1

    def test_hand_computed_shift(self) -> None:
        """Overall 20% occupied; a 10-hour cell occupied 50% of its time.

        Shrunk share = (5 h + 12 h × 0.2) / (10 h + 12 h) = 7.4 / 22
        Shift = logit(7.4 / 22) − logit(0.2) ≈ 0.707 (inside the ±1 bound).
        """
        assert CONTEXT_PSEUDO_SECONDS == 12 * HOUR
        counts = ContextCounts(
            cells={"home|1|0": [5 * HOUR, 10 * HOUR], "home|0|3": [3 * HOUR, 30 * HOUR]}
        )
        occupied, observed = counts.totals()
        assert occupied / observed == pytest.approx(0.2)
        expected = logit(7.4 / 22) - logit(0.2)
        assert counts.factor("home|1|0") == pytest.approx(expected)

    def test_an_unseen_cell_shifts_nothing(self) -> None:
        counts = ContextCounts(cells={"home|0|3": [0.2 * DAY * 2, DAY * 2]})
        assert counts.factor("away|0|3") == pytest.approx(0.0)
        assert counts.factor(None) == 0.0

    def test_the_shift_is_bounded(self) -> None:
        counts = ContextCounts(
            cells={"home|0|3": [0.0, 30 * DAY], "away|0|3": [30 * DAY, 30 * DAY]}
        )
        # Overall 50%; one cell all occupied, the other never: both clamp.
        assert counts.factor("away|0|3") == pytest.approx(CONTEXT_MAX_LOGIT)
        assert counts.factor("home|0|3") == pytest.approx(-CONTEXT_MAX_LOGIT)


class TestContextCounts:
    def test_hand_computed_sequence(self) -> None:
        """10 s ticks; time goes to the previous tick's cell and label."""
        counts = ContextCounts()
        steps = [
            (0, "home|0|0", True, True),
            (10, "home|1|1", False, True),
            (20, "away|0|3", False, False),
            (30, "away|0|3", True, True),
            (100, "away|0|3", True, True),  # after a 70 s gap
        ]
        for seconds, cell, occupied, observed in steps:
            counts.observe(_t(seconds), cell, occupied=occupied, observed=observed)
        assert counts.cells == {"home|0|0": [10.0, 10.0], "home|1|1": [0.0, 10.0]}

    def test_snapshot(self) -> None:
        counts = ContextCounts(
            cells={"home|0|3": [900.0, 3600.0], "home|1|0": [10.0, 20.0]},
            last_cell="home|1|0",
        )
        snap = counts.snapshot()
        assert snap["current_cell"] == "home|1|0"
        assert snap["current_factor"] == 0.0  # under a day counted
        assert snap["cells"]["home|0|3"]["p_occupied"] == 0.25
        assert snap["cells"]["home|1|0"]["p_occupied"] is None
        assert snap["by_factor"]["neighbour_since"][">10m"]["observed_hours"] == 1.0

    def test_round_trip_and_malformed(self) -> None:
        counts = ContextCounts()
        counts.observe(_t(0), "home|2|1", occupied=True, observed=True)
        counts.observe(_t(10), "home|2|1", occupied=True, observed=True)
        assert ContextCounts.from_dict(counts.to_dict()) == counts

        bad = ContextCounts.from_dict(
            {
                "cells": {
                    "home|0|0": [50.0, 20.0],
                    "nonsense": [1.0, 1.0],
                    "away|0|0": [float("nan"), -5.0],
                },
                "last_tick": "not a date",
                "last_cell": "nonsense",
            }
        )
        assert bad.cells == {"home|0|0": [20.0, 20.0], "away|0|0": [0.0, 0.0]}
        assert bad.last_tick is None
        assert bad.last_cell is None


class TestHouseHours:
    def test_rates_are_split_at_the_hour(self) -> None:
        hours = HouseHours()
        rates = {
            COUNTED: 1.0,
            ROOMS_OCCUPIED: 2.0,
            ANYONE_HOME: 1.0,
            PRESENCE_KNOWN: 1.0,
        }
        done: dict[datetime, dict[str, float]] = {}
        for seconds in range(0, 100, 10):
            done |= hours.observe(_t(seconds), rates)
        assert done[utc(2026, 12, 1, 9)] == {
            COUNTED: 60.0,
            ROOMS_OCCUPIED: 120.0,
            ANYONE_HOME: 60.0,
            PRESENCE_KNOWN: 60.0,
        }
        assert hours.totals[COUNTED] == 30.0
        assert HouseHours.from_dict(hours.to_dict()) == hours


class TestObserve:
    def test_others_and_neighbour_bins(self, hass: HomeAssistant) -> None:
        context = HouseContext(hass, "entry")
        adjacency = {"Hall": {"Lounge"}, "Lounge": {"Hall"}, "Bed": set()}

        def tick(seconds: float, labels: dict[str, bool]) -> dict[str, str]:
            context.observe(
                _t(seconds),
                labels=labels,
                observed={},
                adjacency=adjacency,
                home="home",
                stat_key=KEY,
            )
            return context.last_context["cells"]

        cells = tick(0, {"Hall": True, "Lounge": False, "Bed": True})
        # Lounge's neighbour Hall is occupied now: the "under a minute" bin.
        assert cells == {"Hall": "home|1|3", "Lounge": "home|2|0", "Bed": "home|1|3"}
        assert tick(120, {"Hall": False, "Lounge": False, "Bed": False})["Lounge"] == (
            "home|0|1"
        )
        assert tick(300, {"Hall": False, "Lounge": False, "Bed": False})["Lounge"] == (
            "home|0|2"
        )
        assert tick(600, {"Hall": False, "Lounge": False, "Bed": False})["Lounge"] == (
            "home|0|3"
        )

    async def _saved(self, hass: HomeAssistant) -> HouseContext:
        context = HouseContext(hass, "entry")
        for seconds in (0, 10):
            context.observe(
                _t(seconds),
                labels={"Hall": True, "Gone": False},
                observed={"Gone": True},
                adjacency={},
                home="home",
                stat_key=KEY,
            )
        context._pending[utc(2026, 12, 1, 8)] = {COUNTED: 3600.0}  # noqa: SLF001
        await context.async_save({"Hall": "hall_id", "Gone": "gone_id"})
        return context

    async def test_store_round_trip_keeps_known_areas(
        self, hass: HomeAssistant
    ) -> None:
        """Keyed by area id; recent occupancy and held hours come back."""
        context = await self._saved(hass)
        restored = HouseContext(hass, "entry")
        await restored.async_load({"Hall": "hall_id"}, now=_t(20))
        assert restored.counts_for("Hall").cells == context.counts_for("Hall").cells
        assert restored.counts_for("Hall").last_cell == "home|0|3"
        assert restored.counts_for("Gone") is None
        assert restored._last_occupied["Hall"] == _t(10)  # noqa: SLF001
        assert restored.snapshot()["pending_hours"] == 1
        restored.forget_area("Hall")
        assert restored.counts_for("Hall") is None

    async def test_a_rename_keeps_counts_and_a_reused_name_inherits_none(
        self, hass: HomeAssistant
    ) -> None:
        context = await self._saved(hass)
        renamed = HouseContext(hass, "entry")
        # The Hall was renamed, and a new area took its old name.
        await renamed.async_load({"Landing": "hall_id", "Hall": "new_id"}, now=_t(20))
        assert renamed.counts_for("Landing").cells == context.counts_for("Hall").cells
        assert renamed.counts_for("Hall") is None

    async def test_after_a_long_gap_the_cell_and_recency_are_dropped(
        self, hass: HomeAssistant
    ) -> None:
        await self._saved(hass)
        restored = HouseContext(hass, "entry")
        await restored.async_load({"Hall": "hall_id"}, now=_t(3600))
        counts = restored.counts_for("Hall")
        assert counts.cells  # the learned counts stay
        assert counts.last_cell is None  # but not as this tick's context
        assert restored.factor_for("Hall") == 0.0
        assert "Hall" not in restored._last_occupied  # noqa: SLF001

    def test_an_older_sample_keeps_the_newest(self) -> None:
        counts = ContextCounts()
        counts.observe(_t(10), "home|1|0", occupied=True, observed=True)
        counts.observe(_t(5), "away|0|3", occupied=False, observed=False)
        assert counts.last_tick == _t(10)
        assert counts.last_cell == "home|1|0"
        hours = HouseHours()
        hours.observe(_t(10), {COUNTED: 1.0, ROOMS_OCCUPIED: 2.0})
        hours.observe(_t(5), {COUNTED: 1.0, ROOMS_OCCUPIED: 0.0})
        assert hours.last_tick == _t(10)
        assert hours.last_rates[ROOMS_OCCUPIED] == 2.0

    def test_an_overflowing_stored_counter_is_dropped(self) -> None:
        counts = ContextCounts.from_dict({"cells": {"home|0|0": [10**400, 10**400]}})
        assert counts.cells == {"home|0|0": [0.0, 0.0]}


class TestCoordinator:
    """Context shifts the prior in force; away mode takes over while away."""

    def _learned(self, coordinator: AreaOccupancyCoordinator, area_name: str) -> None:
        """Two days counted: 20% overall, 50% in the cell the area is in now."""
        counts = ContextCounts(
            cells={
                "home|1|0": [5 * HOUR, 10 * HOUR],
                "home|0|3": [4.6 * HOUR, 38 * HOUR],
            },
            last_cell="home|1|0",
        )
        coordinator.house_context._counts[area_name] = counts  # noqa: SLF001

    async def test_the_prior_in_force_carries_the_shift(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.prior.global_prior = 0.3
        home_prior = area.prior.value
        assert area.area_prior() == home_prior  # nothing counted yet

        self._learned(coordinator, area_name)
        offset = coordinator.house_context.factor_for(area_name)
        assert offset > 0
        assert area.area_prior() == pytest.approx(
            1 / (1 + math.exp(-(logit(home_prior) + offset)))
        )

    async def test_a_raise_stops_short_of_the_threshold(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Context alone can't hold an empty room occupied (as floors, #435)."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.prior.global_prior = 0.45
        home_prior = area.prior.value
        threshold = area.config.threshold
        assert home_prior < threshold
        # A night context: occupied nearly all of 3 days, the rest 10%.
        coordinator.house_context._counts[area_name] = ContextCounts(  # noqa: SLF001
            cells={
                "home|3|3": [72 * HOUR, 72 * HOUR],
                "home|0|3": [7.2 * HOUR, 72 * HOUR],
            },
            last_cell="home|3|3",
        )
        assert coordinator.house_context.factor_for(area_name) > 0
        assert area.area_prior() == pytest.approx(threshold - 0.01)

    async def test_away_mode_takes_over_while_away(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.prior.global_prior = 0.3
        self._learned(coordinator, area_name)
        coordinator.hass.states.async_set("input_boolean.away", "on")
        with patch.object(
            type(coordinator.integration_config),
            "away_mode_entity",
            new_callable=PropertyMock,
            return_value="input_boolean.away",
        ):
            assert coordinator.household_away() is True
            assert area.area_prior() == pytest.approx(0.01)

    async def test_the_timer_publishes_when_a_context_shift_changes(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Decay off: a shift changing with no sensor event triggers a refresh."""
        area_name = coordinator.get_area_names()[0]
        for area in coordinator.areas.values():
            area.config.decay.enabled = False
        coordinator._published_shifts = {}  # noqa: SLF001
        timer = "custom_components.area_occupancy.coordinator.async_track_point_in_time"
        with (
            patch.object(coordinator, "async_refresh") as refresh,
            patch(timer, return_value=None),
        ):
            # Nothing counted: no shift, no refresh.
            await coordinator._handle_decay_timer(dt_util.utcnow())  # noqa: SLF001
            refresh.assert_not_awaited()

            self._learned(coordinator, area_name)
            with patch.object(coordinator.house_context, "observe"):
                await coordinator._handle_decay_timer(dt_util.utcnow())  # noqa: SLF001
            refresh.assert_awaited_once()

    async def test_a_neighbour_band_ticking_over_publishes_once(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Through the real observe(): a quiet neighbour crosses one minute.

        The area has learned that "neighbour under a minute ago" and "1-3
        minutes ago" differ. With decay off, the tick that crosses the
        boundary refreshes; the next, unchanged one doesn't.
        """
        area_name = coordinator.get_area_names()[0]
        for area in coordinator.areas.values():
            area.config.decay.enabled = False
        context = coordinator.house_context
        context._counts[area_name] = ContextCounts(  # noqa: SLF001
            cells={
                "home|0|0": [20 * HOUR, 24 * HOUR],
                "home|0|1": [2 * HOUR, 24 * HOUR],
            }
        )
        coordinator.hass.states.async_set("person.a", "home")
        start = dt_util.utcnow()
        context._last_occupied["Neighbour"] = start  # noqa: SLF001
        timer = "custom_components.area_occupancy.coordinator.async_track_point_in_time"
        coordinator._adjacency_snapshot = AdjacencySnapshot(  # noqa: SLF001
            adjacency_index={area_name: {"Neighbour"}}
        )
        clock = {"now": start + timedelta(seconds=50)}
        with (
            patch("homeassistant.util.dt.utcnow", side_effect=lambda: clock["now"]),
            patch.object(coordinator, "async_refresh") as refresh,
            patch(timer, return_value=None),
        ):
            coordinator._latest_labels = {area_name: False}  # noqa: SLF001
            await coordinator._handle_decay_timer(clock["now"])  # noqa: SLF001
            coordinator._published_shifts = coordinator._context_shifts()  # noqa: SLF001
            refresh.reset_mock()

            clock["now"] = start + timedelta(seconds=70)  # under 1 min -> 1-3 min
            await coordinator._handle_decay_timer(clock["now"])  # noqa: SLF001
            refresh.assert_awaited_once()

            coordinator._published_shifts = coordinator._context_shifts()  # noqa: SLF001
            refresh.reset_mock()
            clock["now"] = start + timedelta(seconds=80)
            await coordinator._handle_decay_timer(clock["now"])  # noqa: SLF001
            refresh.assert_not_awaited()

    async def test_update_counts_context_without_moving_a_cold_area(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        await coordinator.update()
        before = area.probability()
        coordinator.hass.states.async_set("person.a", "home")
        await coordinator.update()
        assert coordinator.house_context.counts_for(area_name) is not None
        assert coordinator.house_context.last_context["home"] == "home"
        # Under a day of counted context: the probability is untouched.
        assert area.probability() == before
