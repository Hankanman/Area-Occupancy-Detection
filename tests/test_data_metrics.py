"""Tests for the shadow-mode accuracy metrics (trust score, #499)."""

from datetime import UTC, datetime, timedelta
import json
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
import pytest

from custom_components.area_occupancy.const import ACCURACY_HISTORY_DAYS
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.analysis import _run_shadow_metrics
from custom_components.area_occupancy.data.metrics import (
    SUGGEST_THRESHOLD_MIN_SAMPLES,
    AccuracyMetrics,
    AccuracyTally,
    CalibrationBin,
    TickSample,
    accuracy_summary,
    compute_accuracy_metrics,
    metrics_from_tally,
    metrics_to_diagnostics,
    suggest_threshold,
    tally_by_day,
    threshold_cost,
)
from custom_components.area_occupancy.diagnostics import (
    async_get_config_entry_diagnostics,
)
from homeassistant.core import HomeAssistant

T0 = datetime(2026, 7, 6, 12, 0, 0, tzinfo=UTC)


def _samples(spec: list[tuple[float, bool]]) -> list[TickSample]:
    """Build ticks 10s apart from (probability, occupied) pairs."""
    return [
        TickSample(timestamp=T0 + timedelta(seconds=10 * i), probability=p, occupied=o)
        for i, (p, o) in enumerate(spec)
    ]


class TestComputeAccuracyMetrics:
    """Pure-math behavior of compute_accuracy_metrics."""

    def test_empty_samples_returns_unknowns(self) -> None:
        """No data means rates are None (unknown), not zero."""
        out = compute_accuracy_metrics([], [])
        assert out.sample_count == 0
        assert out.expected_calibration_error is None
        assert out.agreement is None
        assert out.false_on_rate is None
        assert out.false_off_rate is None

    def test_well_calibrated_confident_stream(self) -> None:
        """0.9 while occupied and 0.1 while empty scores ECE=0.1, agreement=1."""
        # Truth: first 5 ticks occupied, last 5 not
        intervals = [(T0, T0 + timedelta(seconds=50))]
        samples = _samples([(0.9, True)] * 5 + [(0.1, False)] * 5)

        out = compute_accuracy_metrics(samples, intervals)

        assert out.sample_count == 10
        # Bin 0.9: mean 0.9 vs observed 1.0; bin 0.1: mean 0.1 vs 0.0
        # ECE = 0.5*0.1 + 0.5*0.1 = 0.1
        assert abs(out.expected_calibration_error - 0.1) < 1e-9
        assert out.agreement == 1.0
        assert out.false_on_rate == 0.0
        assert out.false_off_rate == 0.0
        assert out.decision_transitions == 1
        assert out.truth_transitions == 1

    def test_anti_calibrated_stream(self) -> None:
        """Confident and always wrong: agreement 0, max false rates."""
        intervals = [(T0, T0 + timedelta(seconds=50))]
        # Occupied period predicted empty; empty period predicted occupied
        samples = _samples([(0.1, False)] * 5 + [(0.9, True)] * 5)

        out = compute_accuracy_metrics(samples, intervals)

        assert out.agreement == 0.0
        assert out.false_on_rate == 1.0
        assert out.false_off_rate == 1.0
        # ECE: bin 0.1 observed 1.0 (|0.1-1.0|=0.9), bin 0.9 observed 0.0
        assert abs(out.expected_calibration_error - 0.9) < 1e-9

    def test_flip_counting_spurious_decisions(self) -> None:
        """A flappy decision stream racks up decision flips truth lacks."""
        intervals = [(T0, T0 + timedelta(seconds=100))]  # truth: always on
        samples = _samples(
            [(0.6, True), (0.4, False), (0.6, True), (0.4, False), (0.6, True)]
        )

        out = compute_accuracy_metrics(samples, intervals)

        assert out.decision_transitions == 4
        assert out.truth_transitions == 0
        assert out.false_off_rate == 2 / 5

    def test_interval_boundaries_are_half_open(self) -> None:
        """A tick exactly at interval end counts as not occupied."""
        intervals = [(T0, T0 + timedelta(seconds=10))]
        samples = _samples([(0.5, False), (0.5, False)])  # t=0 inside, t=10 at end

        out = compute_accuracy_metrics(samples, intervals)

        # First tick truth=True (false_off), second truth=False (true_off)
        assert out.false_off_rate == 1.0
        assert out.agreement == 0.5

    def test_probability_out_of_range_is_clamped_into_bins(self) -> None:
        """Probabilities outside [0,1] land in the edge bins, not crash."""
        out = compute_accuracy_metrics(
            _samples([(1.2, True), (-0.3, False)]), [(T0, T0 + timedelta(seconds=5))]
        )
        assert out.sample_count == 2
        assert sum(b.count for b in out.bins) == 2

    def test_quiet_tail_counts_as_unoccupied(self) -> None:
        """Samples after the last interval score as truth=False (#483 lesson)."""
        intervals = [(T0, T0 + timedelta(seconds=10))]
        samples = _samples([(0.9, True)] * 6)  # only the first tick is truly occupied

        out = compute_accuracy_metrics(samples, intervals)

        assert out.agreement == 1 / 6
        assert out.false_on_rate == 1.0

    def test_non_uniform_ticks_are_time_weighted_not_sample_weighted(self) -> None:
        """A burst of evidence-triggered ticks must not outweigh a long quiet span.

        One correct tick spanning 990s vs nine wrong ticks crammed into the
        following 9s (1s apart, as evidence-triggered refreshes would be).
        Sample-weighted agreement would read 1/10 = 0.1; time-weighted
        agreement should read ~990/999 ≈ 0.99.
        """
        intervals = [(T0, T0 + timedelta(seconds=990))]
        samples = [
            TickSample(timestamp=T0, probability=0.9, occupied=True),
        ] + [
            TickSample(
                timestamp=T0 + timedelta(seconds=990 + i),
                probability=0.9,
                occupied=True,
            )
            for i in range(1, 10)
        ]

        out = compute_accuracy_metrics(samples, intervals)

        assert out.sample_count == 10
        assert out.agreement > 0.9
        assert out.false_on_rate == 1.0  # all 9 wrong ticks predict occupied=True
        # All 10 samples share one calibration bin (p=0.9). Sample-weighted,
        # observed_rate would be 1/10 = 0.1 (only the first tick is truth=True);
        # time-weighted it should be ~990/999 ≈ 0.991, since that first tick
        # covers nearly the whole window.
        populated = [b for b in out.bins if b.count]
        assert len(populated) == 1
        assert populated[0].observed_rate == pytest.approx(990 / 999, abs=1e-5)
        # ECE = |mean_probability(0.9) - observed_rate(~0.991)| ≈ 0.091, far
        # below the ~0.8 a sample-weighted computation would produce.
        assert out.expected_calibration_error == pytest.approx(0.0910, abs=1e-3)
        # bin_count still reflects raw sample counts for diagnostics
        assert sum(b.count for b in out.bins) == 10

    def test_last_tick_reuses_preceding_gap_as_weight(self) -> None:
        """The final sample (no 'next tick' gap) is weighted like its predecessor."""
        intervals = [(T0, T0 + timedelta(seconds=100))]
        samples = [
            TickSample(timestamp=T0, probability=0.9, occupied=True),
            TickSample(
                timestamp=T0 + timedelta(seconds=50), probability=0.9, occupied=True
            ),
        ]

        out = compute_accuracy_metrics(samples, intervals)

        # Both ticks correct and equally weighted (50s each) -> agreement 1.0
        assert out.agreement == 1.0

    def test_all_duplicate_timestamps_falls_back_to_uniform_weight(self) -> None:
        """Zero-gap samples don't divide by zero; each counts equally instead."""
        intervals = [(T0, T0 + timedelta(seconds=10))]
        samples = [
            TickSample(timestamp=T0, probability=0.9, occupied=True),
            TickSample(timestamp=T0, probability=0.9, occupied=True),
        ]

        out = compute_accuracy_metrics(samples, intervals)

        assert out.agreement == 1.0
        assert out.sample_count == 2


class TestDiagnosticsShape:
    """metrics_to_diagnostics output contract."""

    def test_json_safe_and_skips_empty_bins(self) -> None:
        """The block serializes and only carries populated bins."""
        intervals = [(T0, T0 + timedelta(seconds=50))]
        out = compute_accuracy_metrics(
            _samples([(0.9, True)] * 5 + [(0.1, False)] * 5), intervals
        )

        block = metrics_to_diagnostics(out)

        json.dumps(block)
        assert block["shadow_mode"] is True
        assert block["sample_count"] == 10
        assert len(block["calibration_bins"]) == 2
        assert block["window_start"] == T0.isoformat()


class TestShadowWiring:
    """Coordinator buffer, pipeline step, and diagnostics export."""

    async def test_update_records_tick_samples(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Every update() appends one sample per area."""
        area_name = coordinator.get_area_names()[0]

        await coordinator.update()
        await coordinator.update()

        samples = coordinator.accuracy_samples_for(area_name)
        assert len(samples) == 2
        assert 0.0 <= samples[0].probability <= 1.0
        assert isinstance(samples[0].occupied, bool)

    async def test_pipeline_step_caches_metrics(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """_run_accuracy_metrics scores buffered ticks against DB truth."""
        area_name = coordinator.get_area_names()[0]
        await coordinator.update()

        with patch.object(
            coordinator.db,
            "get_occupied_intervals",
            return_value=[],
        ):
            await _run_shadow_metrics(coordinator)

        metrics = coordinator.accuracy_metrics_for(area_name)
        assert metrics is not None
        assert metrics.sample_count >= 1
        # With no occupied intervals, truth is always False
        assert metrics.false_off_rate is None

    async def test_no_samples_no_metrics(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The step is a no-op for areas with an empty tick buffer."""
        area_name = coordinator.get_area_names()[0]

        await _run_shadow_metrics(coordinator)

        assert coordinator.accuracy_metrics_for(area_name) is None

    async def test_diagnostics_exports_accuracy_block(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Cached metrics surface under current.accuracy and stay JSON-safe."""
        area_name = coordinator.get_area_names()[0]
        entry = coordinator.config_entry
        entry.runtime_data = coordinator

        coordinator.set_accuracy_metrics(
            area_name,
            compute_accuracy_metrics(
                _samples([(0.8, True)] * 3),
                [(T0, T0 + timedelta(seconds=100))],
            ),
        )

        result = await async_get_config_entry_diagnostics(hass, entry)

        area_snapshot = next(a for a in result["areas"] if a["area_name"] == area_name)
        accuracy = area_snapshot["current"]["accuracy"]
        assert accuracy["shadow_mode"] is True
        assert accuracy["sample_count"] == 3
        json.dumps(result)

    async def test_metrics_never_touch_probability_path(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Shadow contract: cached metrics don't change area probability."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        before = area.probability()

        coordinator.set_accuracy_metrics(area_name, AccuracyMetrics(sample_count=999))

        assert area.probability() == before


def _ten_bins(populated: dict[int, tuple[float, float]]) -> list[CalibrationBin]:
    """Build 10 standard bins; ``populated`` maps bin index -> (weight, rate)."""
    bins = []
    for i in range(10):
        weight, rate = populated.get(i, (0.0, 0.0))
        bins.append(
            CalibrationBin(
                lower=i / 10,
                upper=(i + 1) / 10,
                count=int(weight) if weight else 0,
                mean_probability=(i + 0.5) / 10 if weight else 0.0,
                observed_rate=rate,
                weight=weight,
            )
        )
    return bins


class TestSuggestThreshold:
    """suggest_threshold: hand-computed expectations, per Law 1 discipline."""

    def test_picks_edge_minimizing_combined_error(self) -> None:
        """Hand-computed optimum at t=0.2.

        Bins: [0.0-0.1] weight=600 rate=0.0, [0.1-0.2] weight=200 rate=0.2,
        [0.8-0.9] weight=300 rate=1.0.
        truth_on = 600*0 + 200*0.2 + 300*1 = 340; truth_off = 600 + 160 = 760.
        t=0.1: on-side = bins 1,8 -> false_on = 160, false_off = 0
               -> cost = 160/760          = 0.2105
        t=0.2: on-side = bin 8   -> false_on = 0,  false_off = 40
               -> cost = 40/340           = 0.1176  <- minimum (first)
        t=0.3..0.8: identical decision boundary (no populated bin between)
               -> same cost; tie resolves to the lowest edge, 0.2
        t=0.9: everything off    -> false_off = 340 -> cost = 1.0
        """
        metrics = AccuracyMetrics(
            sample_count=SUGGEST_THRESHOLD_MIN_SAMPLES,
            bins=_ten_bins({0: (600.0, 0.0), 1: (200.0, 0.2), 8: (300.0, 1.0)}),
        )
        assert suggest_threshold(metrics) == pytest.approx(0.2)

    def test_threshold_cost_matches_the_hand_computed_costs(self) -> None:
        """threshold_cost is the cost suggest_threshold minimises (#824).

        Same bins as above: 0.1 -> 160/760, 0.2 -> 40/340, and 0.5 (no
        populated bin between 0.2 and 0.8) the same as 0.2, a tie, so the
        0.2 suggestion is no better than a current 0.5.
        """
        metrics = AccuracyMetrics(
            sample_count=SUGGEST_THRESHOLD_MIN_SAMPLES,
            bins=_ten_bins({0: (600.0, 0.0), 1: (200.0, 0.2), 8: (300.0, 1.0)}),
        )
        assert threshold_cost(metrics, 0.1) == pytest.approx(160 / 760)
        assert threshold_cost(metrics, 0.2) == pytest.approx(40 / 340)
        assert threshold_cost(metrics, 0.5) == pytest.approx(40 / 340)
        assert threshold_cost(metrics, 0.9) == pytest.approx(1.0)

    def test_a_threshold_inside_a_bin_gets_the_benefit_of_the_doubt(self) -> None:
        """CodeRabbit's case on #826: a current 55% that is never wrong.

        200 empty ticks at 0.05 and 200 occupied at 0.59, 20 s each. 55%
        decides every tick right, but the bins can't see inside [0.5, 0.6):
        the plain cost counts the whole bin "on" (lower 0.5 < 0.55 means
        "off", so its occupied seconds are false_off: cost 1). The best case
        counts that bin as no error, so 0 -- and 0.1, which also costs 0, is
        no improvement.
        """
        metrics = AccuracyMetrics(
            sample_count=400,
            bins=_ten_bins({0: (4000.0, 0.0), 5: (4000.0, 1.0)}),
        )
        assert threshold_cost(metrics, 0.55) == pytest.approx(1.0)
        assert threshold_cost(metrics, 0.55, best_case=True) == pytest.approx(0.0)
        assert threshold_cost(metrics, 0.1) == pytest.approx(0.0)
        # On a bin edge there is nothing to doubt: the same either way.
        assert threshold_cost(metrics, 0.5, best_case=True) == pytest.approx(
            threshold_cost(metrics, 0.5)
        )

    def test_threshold_cost_none_where_no_suggestion_is_possible(self) -> None:
        """The same guards as suggest_threshold."""
        thin = AccuracyMetrics(
            sample_count=SUGGEST_THRESHOLD_MIN_SAMPLES - 1,
            bins=_ten_bins({0: (600.0, 0.0), 8: (300.0, 1.0)}),
        )
        one_class = AccuracyMetrics(
            sample_count=1000, bins=_ten_bins({0: (600.0, 0.0), 8: (300.0, 0.0)})
        )
        assert threshold_cost(thin, 0.5) is None
        assert threshold_cost(one_class, 0.5) is None

    def test_none_below_minimum_samples(self) -> None:
        """A near-empty window yields no suggestion."""
        metrics = AccuracyMetrics(
            sample_count=SUGGEST_THRESHOLD_MIN_SAMPLES - 1,
            bins=_ten_bins({0: (600.0, 0.0), 8: (300.0, 1.0)}),
        )
        assert suggest_threshold(metrics) is None

    def test_none_with_empty_bins(self) -> None:
        """No populated bins yields no suggestion."""
        metrics = AccuracyMetrics(sample_count=1000, bins=_ten_bins({}))
        assert suggest_threshold(metrics) is None

    def test_none_when_single_truth_class(self) -> None:
        """A window that never saw one truth class has no tradeoff to tune."""
        never_occupied = AccuracyMetrics(
            sample_count=1000,
            bins=_ten_bins({0: (600.0, 0.0), 8: (300.0, 0.0)}),
        )
        always_occupied = AccuracyMetrics(
            sample_count=1000,
            bins=_ten_bins({0: (600.0, 1.0), 8: (300.0, 1.0)}),
        )
        assert suggest_threshold(never_occupied) is None
        assert suggest_threshold(always_occupied) is None

    def test_end_to_end_from_computed_metrics(self) -> None:
        """suggest_threshold works on compute_accuracy_metrics output.

        120 well-separated ticks (60 at p=0.05 truly empty, 60 at p=0.85
        truly occupied): any interior edge between the two populated bins
        gives zero combined error; the tie resolves to the lowest, 0.1.
        """
        n = 60
        samples = _samples([(0.05, False)] * n + [(0.85, True)] * n)
        occupied = [
            (T0 + timedelta(seconds=10 * n), T0 + timedelta(seconds=10 * 2 * n))
        ]
        metrics = compute_accuracy_metrics(samples, occupied)
        assert metrics.sample_count >= SUGGEST_THRESHOLD_MIN_SAMPLES
        assert suggest_threshold(metrics) == pytest.approx(0.1)

    def test_diagnostics_include_suggested_threshold(self) -> None:
        """metrics_to_diagnostics carries the suggestion (or None)."""
        metrics = AccuracyMetrics(
            sample_count=SUGGEST_THRESHOLD_MIN_SAMPLES,
            bins=_ten_bins({0: (600.0, 0.0), 1: (200.0, 0.2), 8: (300.0, 1.0)}),
        )
        diag = metrics_to_diagnostics(metrics)
        assert diag["suggested_threshold"] == pytest.approx(0.2)
        json.dumps(diag)


class TestMinClassSeconds:
    """A rate over minutes of one truth class isn't reported (live report).

    Live: a bedroom occupied all night showed false_on_rate = 1.0 from two
    mis-scored ticks of "empty".
    """

    def test_rates_need_an_hour_of_each_class(self) -> None:
        start = datetime(2026, 10, 6, 0, tzinfo=UTC)
        # 2 h occupied with the decision on, then 60 s empty, decision still on.
        samples = [
            TickSample(
                timestamp=start + timedelta(seconds=10 * i),
                probability=0.9,
                occupied=True,
            )
            for i in range(726)
        ]
        truth = [(start, start + timedelta(hours=2))]

        guarded = compute_accuracy_metrics(samples, truth, min_class_seconds=3600)
        unguarded = compute_accuracy_metrics(samples, truth)

        assert unguarded.false_on_rate == pytest.approx(1.0)
        assert guarded.false_on_rate is None
        assert guarded.false_off_rate == pytest.approx(0.0)
        assert suggest_threshold(guarded) is None

    def test_daily_summary_carries_the_headline_numbers(self) -> None:
        metrics = AccuracyMetrics(sample_count=5, agreement=0.9, false_on_rate=0.1)
        summary = accuracy_summary(metrics)
        assert summary["samples"] == 5
        assert summary["agreement"] == 0.9
        assert summary["false_on_rate"] == 0.1
        assert summary["suggested_threshold"] is None


class TestAccuracyHistory:
    """Daily tallies survive restarts and pool into a month (#499)."""

    def test_tallies_add_per_day_and_cap(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area = coordinator.get_area_names()[0]
        coordinator.add_accuracy_tallies(
            area, {"2026-10-06": AccuracyTally(samples=1, true_on=10.0)}, T0
        )
        coordinator.add_accuracy_tallies(
            area, {"2026-10-06": AccuracyTally(samples=2, true_on=5.0)}, T0
        )
        days = coordinator.accuracy_days_for(area)
        assert list(days) == ["2026-10-06"]
        assert days["2026-10-06"].samples == 3
        assert days["2026-10-06"].true_on == 15.0

        for day in range(100):
            date = (datetime(2026, 11, 1) + timedelta(days=day)).date().isoformat()
            coordinator.add_accuracy_tallies(area, {date: AccuracyTally(samples=1)}, T0)
        days = coordinator.accuracy_days_for(area)
        assert len(days) == ACCURACY_HISTORY_DAYS
        assert min(days) == "2026-11-11"  # the oldest days went first
        assert coordinator.accuracy_scored_until(area) == T0

    def test_tally_round_trips_through_the_store_format(self) -> None:
        tally = AccuracyTally(samples=4, true_on=1.5, fade=3.0)
        tally.bin_weight[7] = 2.5
        tally.bin_count[7] = 2
        back = AccuracyTally.from_dict(json.loads(json.dumps(tally.to_dict())))
        assert back == tally
        assert isinstance(back.bin_count[7], int)

    def test_tally_with_a_corrupt_bin_is_dropped_whole(self) -> None:
        """Totals kept against empty bins would put agreement above 1."""
        corrupt = AccuracyTally(samples=360, true_on=3600.0)
        corrupt.bin_weight[9], corrupt.bin_count[9] = 3600.0, 360
        data = corrupt.to_dict()
        data["bin_count"] = ["bad"] * len(data["bin_count"])
        restored = AccuracyTally.from_dict(data)
        assert restored == AccuracyTally()

        valid = AccuracyTally(samples=60, true_on=600.0)
        valid.bin_weight[9], valid.bin_count[9] = 600.0, 60
        restored.add(valid)
        assert metrics_from_tally(restored).agreement == pytest.approx(1.0)

    async def test_store_round_trip_and_v1_dropped(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area = coordinator.get_area_names()[0]
        coordinator.add_accuracy_tallies(
            area, {"2026-10-06": AccuracyTally(samples=7, true_off=70.0)}, T0
        )
        await coordinator.async_save_accuracy_history()
        store = coordinator._accuracy_store  # noqa: SLF001
        saved = await store.async_load()
        key = coordinator.get_area(area).statistics_key
        assert saved[key]["scored_until"] == T0.isoformat()
        assert saved[key]["days"]["2026-10-06"]["samples"] == 7
        # The v1 daily rate snapshots can't be pooled: dropped on upgrade.
        v1 = {area: [{"date": "2026-10-06", "agreement": 0.9}]}
        assert await store._async_migrate_func(1, 1, v1) == {}  # noqa: SLF001

    def test_batches_split_at_a_shared_tick_neither_overlap_nor_gap(self) -> None:
        samples = _samples([(0.9, True)] * 7)  # ticks 10 s apart over 60 s
        truth = [(T0, T0 + timedelta(hours=1))]
        first = tally_by_day(samples[:4], truth, lambda _ts: "d", score_last=False)
        second = tally_by_day(samples[3:], truth, lambda _ts: "d", score_last=False)
        whole = tally_by_day(samples, truth, lambda _ts: "d", score_last=False)
        first["d"].add(second["d"])
        assert first["d"].true_on == whole["d"].true_on == pytest.approx(60.0)
        assert first["d"].samples == whole["d"].samples == 6

    def test_ticks_split_by_day(self) -> None:
        start = datetime(2026, 10, 6, 23, 59, 40, tzinfo=UTC)
        samples = [
            TickSample(
                timestamp=start + timedelta(seconds=10 * i),
                probability=0.2,
                occupied=False,
            )
            for i in range(5)
        ]
        tallies = tally_by_day(
            samples, [], lambda ts: ts.date().isoformat(), score_last=False
        )
        assert tallies["2026-10-06"].true_off == pytest.approx(20.0)
        assert tallies["2026-10-07"].true_off == pytest.approx(20.0)

    async def test_diagnostics_pool_the_month(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """The 30-day figure pools seconds; averaging daily rates would not.

        Day 1: 1 h right, 0 h wrong (agreement 1.0). Day 2: 1 h right, 3 h
        false-on (agreement 0.25). Pooled: 2 h right of 5 h = 0.4, where the
        mean of the daily rates would claim 0.625. A day from before the
        last 30 calendar days stays out, even with no days stored between.
        """
        freezer.move_to("2026-10-08T12:00:00+00:00")
        area_name = coordinator.get_area_names()[0]
        entry = coordinator.config_entry
        entry.runtime_data = coordinator
        day1 = AccuracyTally(samples=360, true_off=3600.0)
        day1.bin_weight[1], day1.bin_count[1] = 3600.0, 360
        day2 = AccuracyTally(samples=1440, true_off=3600.0, false_on=10800.0)
        day2.bin_weight[1], day2.bin_count[1] = 3600.0, 360
        day2.bin_weight[9], day2.bin_count[9] = 10800.0, 1080
        coordinator.add_accuracy_tallies(
            area_name,
            {
                "2026-09-01": AccuracyTally(samples=360, false_on=3600.0),
                "2026-10-06": day1,
                "2026-10-07": day2,
            },
            T0,
        )
        coordinator.set_accuracy_metrics(area_name, AccuracyMetrics(sample_count=1))

        result = await async_get_config_entry_diagnostics(hass, entry)

        area = next(a for a in result["areas"] if a["area_name"] == area_name)
        accuracy = area["current"]["accuracy"]
        assert [h["date"] for h in accuracy["history"]] == [
            "2026-09-01",
            "2026-10-06",
            "2026-10-07",
        ]
        month = accuracy["last_30_days"]
        assert month["days"] == 2
        assert month["first_day"] == "2026-10-06"
        assert month["agreement"] == pytest.approx(0.4)
        json.dumps(result)


class TestFade:
    """Fading out with the label off is the configured hold, not an error."""

    def test_fade_left_unscored(self) -> None:
        samples = [
            TickSample(
                timestamp=T0 + timedelta(seconds=10 * i),
                probability=0.7,
                occupied=True,
                truth=False,
                fading=i < 6,  # 60 s of fade, then 40 s of phantom "occupied"
            )
            for i in range(10)
        ]
        metrics = compute_accuracy_metrics(samples, [])
        assert metrics.fade_seconds == pytest.approx(60.0)
        assert metrics.false_on_rate == pytest.approx(1.0)
        # Only the 4 non-fading ticks are scored: 40 s, all false-on.
        assert sum(b.weight for b in metrics.bins) == pytest.approx(40.0)
        assert metrics.agreement == pytest.approx(0.0)

    def test_fade_with_the_label_on_is_scored(self) -> None:
        """Still within the motion timeout (label on), a fading tick counts."""
        samples = [
            TickSample(
                timestamp=T0 + timedelta(seconds=10 * i),
                probability=0.7,
                occupied=True,
                truth=True,
                fading=True,
            )
            for i in range(4)
        ]
        metrics = compute_accuracy_metrics(samples, [])
        assert metrics.fade_seconds == 0.0
        assert metrics.agreement == pytest.approx(1.0)


class TestLiveTruth:
    """Live labels are scored against, and their DB parity reported."""

    def test_label_used_and_parity_measured(self) -> None:
        start = datetime(2026, 10, 6, 0, tzinfo=UTC)
        samples = [
            TickSample(
                timestamp=start + timedelta(seconds=10 * i),
                probability=0.9,
                occupied=True,
                truth=i < 6,  # live label occupied for the first 6 ticks
            )
            for i in range(10)
        ]
        db_truth = [(start, start + timedelta(seconds=40))]  # DB: first 4 ticks

        metrics = compute_accuracy_metrics(samples, db_truth)

        # Scored against the live label: decision on throughout, label on
        # for 6 of 10 ticks -> agreement 0.6. Parity with the DB: they
        # differ on ticks 4 and 5 -> 8 of 10 agree (equal weights).
        assert metrics.agreement == pytest.approx(0.6, abs=0.06)
        assert metrics.truth_agreement_with_db == pytest.approx(0.8, abs=0.06)
