"""Tests for data analysis module."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock, PropertyMock, patch
from zoneinfo import ZoneInfo

import pytest

from custom_components.area_occupancy.const import (
    CONF_AWAY_MODE_ENTITY,
    TIME_PRIOR_MAX_BOUND,
    TIME_PRIOR_MIN_BOUND,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.analysis import (
    PriorAnalyzer,
    _run_pipeline_health_check,
    _run_sensor_health_check,
    compute_slot_priors,
    compute_zone_priors,
    ensure_occupied_intervals_cache,
    observed_coverage,
    run_full_analysis,
    run_interval_aggregation,
    run_numeric_aggregation,
    start_prior_analysis,
)
from custom_components.area_occupancy.data.health import HealthIssueType
from custom_components.area_occupancy.data.occupancy_statistics import PriorsFromHours
from custom_components.area_occupancy.db.utils import (
    apply_motion_timeout,
    find_overlapping_motion_intervals,
    is_timestamp_occupied,
    merge_overlapping_intervals,
    segment_interval_with_motion,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util


# ruff: noqa: SLF001, PLC0415
def _get_next_monday_at_hour(now: datetime, hour: int, minute: int = 0) -> datetime:
    """Get next Monday at specified hour and minute.

    Args:
        now: Current datetime
        hour: Hour (0-23)
        minute: Minute (0-59), defaults to 0

    Returns:
        Next Monday at specified time
    """
    days_until_monday = (0 - now.weekday()) % 7
    if days_until_monday == 0 and now.hour >= hour:
        # If it's already Monday and past the specified hour, use next Monday
        days_until_monday = 7
    return (now + timedelta(days=days_until_monday)).replace(
        hour=hour, minute=minute, second=0, microsecond=0
    )


class TestPriorAnalyzerParameterValidation:
    """Test PriorAnalyzer parameter validation."""

    def test_prior_analyzer_init(self, coordinator: Mock) -> None:
        """Test PriorAnalyzer initialization."""
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)
        assert analyzer.coordinator == coordinator
        assert analyzer.db == coordinator.db
        assert analyzer.area_name == area_name
        assert analyzer.config == coordinator.areas[area_name].config


class TestTimePriorsDST:
    """DST regression tests for local-time bucketing."""

    @pytest.fixture
    def set_tz_america_new_york(self):
        """Temporarily set HA default timezone to America/New_York."""
        original = dt_util.DEFAULT_TIME_ZONE
        dt_util.set_default_time_zone(ZoneInfo("America/New_York"))
        try:
            yield
        finally:
            dt_util.set_default_time_zone(original)

    def test_fall_back_repeated_hour_denominator(
        self, coordinator: AreaOccupancyCoordinator, set_tz_america_new_york
    ) -> None:
        """Ensure repeated DST hour is treated as two hours of possible time.

        On 2025-11-02 in America/New_York, 01:00 occurs twice. We occupy only the
        first 01:00 hour, so the prior for (Sunday, 01:00) should be ~0.5.
        """
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        period_start = datetime(2025, 11, 2, 4, 0, 0, tzinfo=dt_util.UTC)
        period_end = datetime(2025, 11, 2, 8, 0, 0, tzinfo=dt_util.UTC)

        # Occupy only the first 01:00 local hour (05:00-06:00 UTC).
        occupied_intervals = [
            (
                datetime(2025, 11, 2, 5, 0, 0, tzinfo=dt_util.UTC),
                datetime(2025, 11, 2, 6, 0, 0, tzinfo=dt_util.UTC),
            )
        ]

        time_priors, _data_points = analyzer.calculate_time_priors(
            occupied_intervals, period_start, period_end
        )

        # 2025-11-02 is Sunday (weekday=6). Slot=1 for 01:00 local time.
        assert time_priors[(6, 1)] == pytest.approx(0.5, abs=1e-6)

    def test_prior_analyzer_init_invalid_area(self, coordinator: Mock) -> None:
        """Test PriorAnalyzer initialization with invalid area."""
        with pytest.raises(ValueError, match="Area 'Invalid Area' not found"):
            PriorAnalyzer(coordinator, "Invalid Area")


class TestPriorAnalyzerWithRealDB:
    """Integration tests for PriorAnalyzer with real database."""

    def test_get_occupied_intervals_with_real_data(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_occupied_intervals with real database data."""
        db = coordinator.db
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Ensure area exists first (foreign key requirement)
        db.save_area_data(area_name)

        # Create test entity and interval
        end = dt_util.utcnow()
        start = end - timedelta(hours=1)

        with db.get_session() as session:
            entity = db.Entities(
                entry_id=coordinator.entry_id,
                area_name=area_name,
                entity_id="binary_sensor.motion",
                entity_type="motion",
            )
            session.add(entity)
            session.commit()

        with db.get_session() as session:
            interval = db.Intervals(
                entry_id=coordinator.entry_id,
                area_name=area_name,
                entity_id="binary_sensor.motion",
                state="on",
                start_time=start,
                end_time=end,
                duration_seconds=3600.0,
                aggregation_level="raw",
            )
            session.add(interval)
            session.commit()

        # Get occupied intervals
        # Note: Using raw calculation path since cache might not be populated
        intervals = analyzer.get_occupied_intervals()
        assert len(intervals) > 0


class TestPriorAnalyzerCalculateAndUpdatePrior:
    """Test PriorAnalyzer.calculate_and_update_prior method."""

    @pytest.fixture(autouse=True)
    def _fully_observed(self):
        """Treat every moment as observed.

        These tests predate observed time (#574); a fully observed window
        is exactly the old whole-period denominator.
        """
        always = [(datetime(2000, 1, 1, tzinfo=UTC), datetime(2100, 1, 1, tzinfo=UTC))]
        with patch(
            "custom_components.area_occupancy.db.core.AreaOccupancyDB.get_observed_intervals",
            return_value=always,
        ):
            yield

    def test_no_data_at_all_logs_warning_and_preserves_prior(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test #520 Bug A Case 1: no interval data of any kind for this area.

        Regression test for the silent freeze: when
        ``get_first_interval_timestamp`` finds zero rows at all (not just
        zero occupied rows) for the area's current ground-truth sensors,
        the old code's ``_LOGGER.debug(...); return`` silently no-op'd with
        no trace. This must now be visible: at minimum, a WARNING-level log
        line, not DEBUG. The pre-existing prior (if any) is left untouched
        this cycle (not reset to a default) -- but crucially,
        ``last_calculation_at`` is NOT advanced, which is what lets
        ``HealthMonitor``'s staleness check eventually flag a freeze that
        persists across many cycles (see test_data_health.py's
        test_stale_prior_recalculation_flagged).
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        original_prior = area.prior.global_prior
        original_calc_at = area.prior.last_calculation_at

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=[]),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=None
            ),
            patch(
                "custom_components.area_occupancy.data.analysis._LOGGER"
            ) as mock_logger,
        ):
            analyzer.calculate_and_update_prior()

        # Prior value and calculation timestamp are both untouched.
        assert area.prior.global_prior == original_prior
        assert area.prior.last_calculation_at == original_calc_at
        # Must be visible at WARNING, not silently swallowed at DEBUG.
        assert mock_logger.warning.called
        warning_text = str(mock_logger.warning.call_args_list).lower()
        assert "no interval data" in warning_text

    def test_data_exists_zero_occupied_computes_low_prior(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test #520 Bug A Case 2: data exists but none of it is occupied.

        This is a genuinely different situation from "no data at all" and
        must NOT be treated the same way: the area has been observed for
        long enough (clears the warm-up guard) and is legitimately quiet,
        so the prior should move toward MIN_PRIOR rather than staying
        frozen or being skipped.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        now = freeze_time
        first_seen = now - timedelta(hours=48)  # data exists for 48h

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=[]),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # occupied_duration=0 over a 48h span -> clamps to MIN_PRIOR (0.01),
        # and last_calculation_at IS advanced (this was a real calculation,
        # not a skip).
        assert area.prior.global_prior == 0.01
        assert area.prior.last_calculation_at is not None

    def test_warmup_guard_defers_instead_of_clamping_to_max(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test #520 Bug B: a near-empty dataset must not clamp to MAX_PRIOR.

        Before the fix, a single occupied interval starting minutes after a
        sensor swap/reset computed occupied/elapsed ~= 1.0, which clamped
        straight to 0.99 (MAX_PRIOR) every time. With the warm-up guard,
        an observation span below PRIOR_WARMUP_MIN_SPAN_HOURS (25h) defers
        the update entirely rather than trusting the noisy ratio.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        now = freeze_time
        # Sensor first seen only 10 minutes ago; its one interval so far is
        # almost entirely occupied -- the exact shape that used to clamp to
        # 0.99.
        first_seen = now - timedelta(minutes=10)
        occupied_start = first_seen
        occupied_end = now - timedelta(minutes=1)
        intervals = [(occupied_start, occupied_end)]

        original_prior = area.prior.global_prior

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # Must NOT be clamped to 0.99 -- the update is deferred entirely.
        assert area.prior.global_prior != 0.99
        assert area.prior.global_prior == original_prior

    def test_invalid_period_duration_sets_fallback_prior(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test the clock-skew defensive fallback: observation start after 'now'.

        ``get_first_interval_timestamp`` returning a timestamp *after* now
        can only happen from severe clock skew or a timezone bug -- the
        defensive branch sets the safe MIN_PRIOR fallback rather than
        computing a nonsensical negative-duration ratio.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        now = freeze_time
        future_first_seen = now + timedelta(hours=1)

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=[]),
            patch.object(
                analyzer.db,
                "get_first_interval_timestamp",
                return_value=future_first_seen,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # Should set fallback prior of 0.01 (MIN_PRIOR)
        assert area.prior.global_prior == 0.01

    def test_valid_calculation_sets_correct_prior(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that valid calculation produces correct prior value."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create intervals: 4 hours occupied, sensor first seen 32h ago
        # (clears the 25h warm-up-guard minimum from #520 Bug B).
        now = freeze_time
        first_seen = now - timedelta(hours=32)
        occupied_start = now - timedelta(hours=32)
        occupied_end = now - timedelta(hours=28)
        intervals = [(occupied_start, occupied_end)]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            # Mock dt_util.utcnow to return 'now' for period calculation
            analyzer.calculate_and_update_prior()

        # Period calculation:
        # - period_start = max(lookback_start, first_seen) = first_seen (now - 32h)
        # - period_end = now (quiet tail stays in the denominator, #483)
        # - observation_span = 32 hours
        # - occupied_duration = 4 hours
        # - prior = 4h / 32h = 0.125
        assert area.prior.global_prior == pytest.approx(0.125)

    def test_quiet_tail_included_in_denominator(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that a long quiet tail does not inflate the prior (#483).

        Regression test: the period previously ended at last_interval_end
        whenever the area had been quiet for >1h, which dropped the
        known-unoccupied tail from the denominator and inflated the prior
        on every overnight recalculation. The observation span here (30h)
        also clears the #520 warm-up-guard minimum (25h).
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # 6 hours occupied, ending 24 hours ago (long overnight quiet tail);
        # sensor first seen 30 hours ago.
        now = freeze_time
        first_seen = now - timedelta(hours=30)
        occupied_start = now - timedelta(hours=30)
        occupied_end = now - timedelta(hours=24)
        intervals = [(occupied_start, occupied_end)]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # prior = 6h occupied / 30h period = 0.2, NOT 6h / 6h = 0.99
        assert area.prior.global_prior == pytest.approx(0.2)

    def test_prior_bounds_clamping_min(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that prior values < 0.01 are clamped to 0.01."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create intervals: very small occupancy (1 minute) in large period (50 hours)
        now = freeze_time
        occupied_start = now - timedelta(hours=50)
        occupied_end = now - timedelta(hours=50, minutes=1)
        intervals = [(occupied_start, occupied_end)]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db,
                "get_first_interval_timestamp",
                return_value=occupied_start,
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # Should be clamped to 0.01 minimum
        assert area.prior.global_prior == 0.01

    def test_invalid_intervals_filtered_out(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that intervals with start > end are filtered out."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create intervals with one invalid interval (start > end). First
        # seen 26h ago to clear the #520 warm-up-guard minimum (25h).
        now = freeze_time
        first_seen = now - timedelta(hours=26)
        valid_start = now - timedelta(hours=2)
        valid_end = now - timedelta(hours=1)
        invalid_start = now - timedelta(hours=1)
        invalid_end = now - timedelta(hours=2)  # End before start

        intervals = [
            (valid_start, valid_end),  # Valid interval
            (invalid_start, invalid_end),  # Invalid interval (start > end)
        ]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # Should filter out invalid interval and calculate based on valid one
        # The invalid interval should be removed, so calculation proceeds normally
        assert area.prior.global_prior is not None
        assert area.prior.global_prior >= 0.01

    def test_all_invalid_intervals_use_fallback(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that when all intervals are invalid, fallback prior is used."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create only invalid intervals (start > end). First seen 30h ago
        # to clear the #520 warm-up-guard minimum (25h).
        now = freeze_time
        first_seen = now - timedelta(hours=30)
        invalid_intervals = [
            (now - timedelta(hours=1), now - timedelta(hours=2)),  # start > end
            (now - timedelta(hours=3), now - timedelta(hours=4)),  # start > end
        ]

        with (
            patch.object(
                analyzer, "get_occupied_intervals", return_value=invalid_intervals
            ),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # All intervals filtered out -> zero occupied duration -> fallback 0.01
        assert area.prior.global_prior == 0.01

    def test_period_end_before_first_interval_start_uses_now(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test normal calculation with multiple valid intervals."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create valid intervals; first seen 30h ago to clear the #520
        # warm-up-guard minimum (25h).
        now = freeze_time
        first_seen = now - timedelta(hours=30)
        start1 = now - timedelta(hours=8)
        end1 = now - timedelta(hours=7)
        start2 = now - timedelta(hours=6)
        end2 = now - timedelta(hours=5)
        intervals = [(start1, end1), (start2, end2)]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # Should calculate normally since intervals are valid
        assert area.prior.global_prior is not None
        assert area.prior.global_prior >= 0.01

    def test_timezone_aware_intervals_converted_to_utc(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that intervals with different timezones are converted to UTC."""
        from datetime import timezone as tz

        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create intervals with EST timezone (UTC-5)
        est = tz(timedelta(hours=-5))
        now_utc = freeze_time
        now_est = now_utc.astimezone(est)
        first_seen = now_utc - timedelta(hours=26)

        # Create intervals in EST
        start_est = (now_est - timedelta(hours=2)).replace(tzinfo=est)
        end_est = (now_est - timedelta(hours=1)).replace(tzinfo=est)
        intervals = [(start_est, end_est)]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now_utc,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # Should convert to UTC and calculate normally
        assert area.prior.global_prior is not None
        assert area.prior.global_prior >= 0.01

    def test_prior_bounds_clamping_max(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that prior values > 0.99 are clamped to 0.99."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create intervals: almost full occupancy (99.5 hours) in 100 hour period
        now = freeze_time
        start = now - timedelta(hours=100)
        occupied_start = start
        occupied_end = now - timedelta(hours=0.5)
        intervals = [(occupied_start, occupied_end)]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=start
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            analyzer.calculate_and_update_prior()

        # Should be clamped to 0.99 maximum
        assert area.prior.global_prior == 0.99

    @pytest.mark.parametrize(
        ("save_return_value", "save_side_effect", "expected_log_level", "should_log"),
        [
            (True, None, None, False),  # Success: no logging
            (False, None, "warning", True),  # Failure: logs warning
            (
                None,
                RuntimeError("DB error"),
                "warning",
                True,
            ),  # Exception: logs warning
        ],
    )
    def test_database_save_handling(
        self,
        coordinator: AreaOccupancyCoordinator,
        freeze_time: datetime,
        save_return_value: bool | None,
        save_side_effect: Exception | None,
        expected_log_level: str | None,
        should_log: bool,
    ) -> None:
        """Test database save handling for success, failure, and exception cases."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        analyzer = PriorAnalyzer(coordinator, area_name)

        now = freeze_time
        first_seen = now - timedelta(hours=30)
        start = now - timedelta(hours=10)
        intervals = [(start, now - timedelta(hours=8))]

        with (
            patch.object(analyzer, "get_occupied_intervals", return_value=intervals),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=now,
            ),
        ):
            patch_kwargs = {}
            if save_side_effect is not None:
                patch_kwargs["side_effect"] = save_side_effect
            else:
                patch_kwargs["return_value"] = save_return_value

            with (
                patch.object(
                    analyzer.db, "save_global_prior", **patch_kwargs
                ) as mock_save,
                patch.object(analyzer.db, "save_time_priors", return_value=True),
                patch(
                    "custom_components.area_occupancy.data.analysis._LOGGER"
                ) as mock_logger,
            ):
                analyzer.calculate_and_update_prior()

                # Should have called save_global_prior
                assert mock_save.called
                # Prior should still be set regardless of save result
                assert area.prior.global_prior is not None

                # Check logging if expected (only for save_global_prior failures)
                if should_log:
                    # Verify warning was logged for save_global_prior failure
                    warning_calls = [
                        call
                        for call in mock_logger.warning.call_args_list
                        if "global prior" in str(call).lower()
                    ]
                    assert len(warning_calls) > 0

    def test_error_handling_logs_error(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that errors during calculation are logged but don't crash."""
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)
        now = dt_util.utcnow()
        first_seen = now - timedelta(hours=30)

        # Cause an error by making get_occupied_intervals raise ValueError.
        # first_seen must clear the warm-up guard so execution actually
        # reaches the get_occupied_intervals call.
        with (
            patch.object(
                analyzer, "get_occupied_intervals", side_effect=ValueError("Test error")
            ),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=first_seen
            ),
            patch(
                "custom_components.area_occupancy.data.analysis._LOGGER"
            ) as mock_logger,
        ):
            analyzer.calculate_and_update_prior()

        # Should have logged error
        mock_logger.error.assert_called()


class TestPriorAnalyzerCalculateTimePriors:
    """Test PriorAnalyzer.calculate_time_priors method."""

    @pytest.fixture(autouse=True)
    def _set_default_tz_utc(self):
        """Make local bucketing deterministic by forcing local timezone = UTC."""
        original = dt_util.DEFAULT_TIME_ZONE
        dt_util.set_default_time_zone(dt_util.UTC)
        try:
            yield
        finally:
            dt_util.set_default_time_zone(original)

    def test_single_interval_in_one_slot(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test time prior calculation with single interval in one slot."""
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create interval: Monday 10:00-10:30 (30 minutes in slot 10)
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        interval_start = monday
        interval_end = monday + timedelta(minutes=30)
        intervals = [(interval_start, interval_end)]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, data_points = analyzer.calculate_time_priors(
            intervals, period_start, period_end
        )

        # Should have one slot (Monday, 10)
        slot_key = (0, 10)  # Monday = 0, hour 10
        assert slot_key in time_priors
        # 30 minutes = 1800 seconds, 1 week = 3600 seconds per slot
        # prior = 1800 / 3600 = 0.5
        assert abs(time_priors[slot_key] - 0.5) < 0.01
        assert data_points[slot_key] == 1  # 1 week with data

    def test_interval_spanning_multiple_slots(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test time prior calculation with interval spanning multiple slots."""
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create interval: Monday 10:30-11:30 (spans slots 10 and 11)
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10, minute=30)

        interval_start = monday
        interval_end = monday + timedelta(hours=1)
        intervals = [(interval_start, interval_end)]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = analyzer.calculate_time_priors(
            intervals, period_start, period_end
        )

        # Should have two slots
        slot_10 = (0, 10)
        slot_11 = (0, 11)
        assert slot_10 in time_priors
        assert slot_11 in time_priors
        # Each slot should have 30 minutes = 0.5 prior
        assert abs(time_priors[slot_10] - 0.5) < 0.01
        assert abs(time_priors[slot_11] - 0.5) < 0.01

    def test_multiple_weeks_tracking(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that multiple weeks of data are tracked correctly."""
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create intervals on same day/time across 3 weeks
        now = freeze_time
        monday_week1 = _get_next_monday_at_hour(now, hour=10)

        intervals = []
        for week_offset in [0, 7, 14]:
            week_start = monday_week1 + timedelta(days=week_offset)
            intervals.append((week_start, week_start + timedelta(minutes=30)))

        period_start = monday_week1 - timedelta(days=1)
        period_end = monday_week1 + timedelta(days=21)

        time_priors, data_points = analyzer.calculate_time_priors(
            intervals, period_start, period_end
        )

        slot_key = (0, 10)
        assert slot_key in time_priors
        # 3 weeks with data
        assert data_points[slot_key] == 3
        # 30 minutes per week * 3 weeks = 90 minutes total
        # 3 weeks * 3600 seconds = 10800 seconds total
        # prior = 5400 / 10800 = 0.5
        assert abs(time_priors[slot_key] - 0.5) < 0.01

    def test_safety_bounds_clamping(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test that time priors are clamped to [0.03, 0.9] bounds."""
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create interval that would result in very high prior (>0.9)
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        # 55 minutes occupied in 1 hour slot (would be 0.917, should clamp to 0.9)
        interval_start = monday
        interval_end = monday + timedelta(minutes=55)
        intervals = [(interval_start, interval_end)]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = analyzer.calculate_time_priors(
            intervals, period_start, period_end
        )

        slot_key = (0, 10)
        assert slot_key in time_priors
        # Should be clamped to 0.9.
        assert time_priors[slot_key] == TIME_PRIOR_MAX_BOUND

        # Test minimum bound: very low occupancy.
        interval_start2 = monday
        interval_end2 = monday + timedelta(
            seconds=60
        )  # 1 minute = 0.017, should clamp to 0.03.
        intervals2 = [(interval_start2, interval_end2)]

        time_priors2, _ = analyzer.calculate_time_priors(
            intervals2, period_start, period_end
        )

        assert slot_key in time_priors2
        # Should be clamped to 0.03.
        assert time_priors2[slot_key] == TIME_PRIOR_MIN_BOUND

    def test_covered_slots_written_even_when_empty(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Every slot the period covered is written, occupied or not.

        A covered slot with zero occupancy is a real observation ("empty at this
        hour") and must be stored at the lower bound. Leaving it out made it
        read back as the unlearned fallback, which outranks genuinely
        low-occupancy slots.
        """
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create interval only in one slot
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        intervals = [(monday, monday + timedelta(minutes=30))]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = analyzer.calculate_time_priors(
            intervals, period_start, period_end
        )

        # The period spans two days, so all 48 covered slots are written.
        assert len(time_priors) == 48
        # 30 minutes of occupancy in a 60-minute slot.
        assert time_priors[(0, 10)] == pytest.approx(0.5)
        # Neighbouring slots were covered but empty: stored at the lower bound.
        assert time_priors[(0, 9)] == TIME_PRIOR_MIN_BOUND
        assert time_priors[(0, 11)] == TIME_PRIOR_MIN_BOUND

    def test_interval_at_slot_boundary(
        self, coordinator: AreaOccupancyCoordinator, freeze_time: datetime
    ) -> None:
        """Test interval exactly at slot boundary."""
        area_name = coordinator.get_area_names()[0]
        analyzer = PriorAnalyzer(coordinator, area_name)

        # Create interval starting exactly at hour boundary
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        intervals = [(monday, monday + timedelta(hours=1))]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = analyzer.calculate_time_priors(
            intervals, period_start, period_end
        )

        # Occupancy lands in slot 10 only — the end is exclusive at 11:00 — so
        # slot 11 is written as covered-but-empty rather than omitted.
        assert time_priors[(0, 10)] == TIME_PRIOR_MAX_BOUND
        assert time_priors[(0, 11)] == TIME_PRIOR_MIN_BOUND


class TestOrchestrationFunctions:
    """Test orchestration functions in analysis module."""

    async def test_ensure_occupied_intervals_cache_valid(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test ensure_occupied_intervals_cache when cache is valid."""

        with patch(
            "custom_components.area_occupancy.data.analysis.is_occupied_intervals_cache_valid",
            return_value=True,
        ):
            # Should not populate cache if valid
            await ensure_occupied_intervals_cache(coordinator)

    async def test_ensure_occupied_intervals_cache_invalid_populates(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test ensure_occupied_intervals_cache populates cache when invalid."""

        with (
            patch(
                "custom_components.area_occupancy.data.analysis.is_occupied_intervals_cache_valid",
                return_value=False,
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
            ) as mock_analyzer_class,
            patch.object(
                coordinator.db, "save_occupied_intervals_cache", return_value=True
            ) as mock_save,
        ):
            # Mock analyzer instance
            mock_analyzer = Mock()
            mock_analyzer.get_occupied_intervals.return_value = [
                (dt_util.utcnow() - timedelta(hours=1), dt_util.utcnow())
            ]
            mock_analyzer_class.return_value = mock_analyzer

            await ensure_occupied_intervals_cache(coordinator)

            # Should have called save_occupied_intervals_cache
            assert mock_save.called

    async def test_ensure_occupied_intervals_cache_no_intervals_warns(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test ensure_occupied_intervals_cache logs warning when no intervals found."""
        with (
            patch(
                "custom_components.area_occupancy.data.analysis.is_occupied_intervals_cache_valid",
                return_value=False,
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
            ) as mock_analyzer_class,
            patch(
                "custom_components.area_occupancy.data.analysis._LOGGER"
            ) as mock_logger,
        ):
            # Mock analyzer instance returning empty intervals
            mock_analyzer = Mock()
            mock_analyzer.get_occupied_intervals.return_value = []
            mock_analyzer_class.return_value = mock_analyzer

            await ensure_occupied_intervals_cache(coordinator)

            # Should have logged warning
            mock_logger.warning.assert_called()

    @pytest.mark.parametrize(
        ("function_name", "success", "expected_results"),
        [
            (
                "run_interval_aggregation",
                True,
                {"daily": 10, "weekly": 5, "monthly": 2},
            ),
            ("run_interval_aggregation", False, None),
            ("run_numeric_aggregation", True, {"hourly": 100, "weekly": 20}),
            ("run_numeric_aggregation", False, None),
        ],
    )
    async def test_aggregation_function(
        self,
        coordinator: AreaOccupancyCoordinator,
        function_name: str,
        success: bool,
        expected_results: dict[str, int] | None,
    ) -> None:
        """Test aggregation functions (interval/numeric) for success and failure cases."""
        if function_name == "run_interval_aggregation":
            function = run_interval_aggregation
            db_method = "run_interval_aggregation"
        else:
            function = run_numeric_aggregation
            db_method = "run_numeric_aggregation"

        if success:
            with patch.object(coordinator.db, db_method, return_value=expected_results):
                result = await function(coordinator, return_results=True)
                assert result == expected_results
        else:
            with (
                patch.object(
                    coordinator.db,
                    db_method,
                    side_effect=RuntimeError("DB error"),
                ),
                patch(
                    "custom_components.area_occupancy.data.analysis._LOGGER"
                ) as mock_logger,
            ):
                result = await function(coordinator, return_results=True)
                assert result is None
                mock_logger.error.assert_called()

    async def test_start_prior_analysis_success(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test start_prior_analysis calls calculate_and_update_prior."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        with patch(
            "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
        ) as mock_analyzer_class:
            mock_analyzer = Mock()
            mock_analyzer.calculate_and_update_prior = Mock()
            mock_analyzer_class.return_value = mock_analyzer

            await start_prior_analysis(coordinator, area_name, area.prior)

            # Should have called calculate_and_update_prior
            mock_analyzer.calculate_and_update_prior.assert_called_once()

    async def test_start_prior_analysis_error_logs(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test start_prior_analysis logs error but doesn't raise."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        with (
            patch(
                "custom_components.area_occupancy.data.analysis.PriorAnalyzer",
                side_effect=ValueError("Test error"),
            ),
            patch(
                "custom_components.area_occupancy.data.analysis._LOGGER"
            ) as mock_logger,
        ):
            # Should not raise
            await start_prior_analysis(coordinator, area_name, area.prior)
            mock_logger.error.assert_called()

    async def test_start_prior_analysis_reloads_time_priors_after_save(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test the time-prior cache holds this run's saved values afterwards.

        ``time_prior`` never reads SQLite, so refreshes during the analysis
        keep using the previous snapshot; the executor reload once the save
        is done is what publishes this run's values.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        coordinator.db.save_area_data(area_name)
        now = dt_util.utcnow()
        slot = (2, 9)

        def _analyze(_days: int) -> None:
            area.prior.set_global_prior(0.3)
            # A refresh during the analysis reads the cache, not SQLite.
            _ = area.prior.time_prior
            assert coordinator.db.save_time_priors(
                area_name=area_name,
                time_priors={slot: 0.42},
                data_period_start=now - timedelta(days=7),
                data_period_end=now,
                data_points_per_slot={slot: 5},
            )

        with patch(
            "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
        ) as mock_analyzer_class:
            mock_analyzer_class.return_value.calculate_and_update_prior = Mock(
                side_effect=_analyze
            )
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior._cached_time_priors is not None
        assert area.prior._cached_time_priors[slot] == pytest.approx(0.42)

    async def test_statistics_take_over_once_ready(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The prior from statistics replaces the database's; both are kept."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        coordinator.db.save_area_data(area_name)
        result = PriorsFromHours(
            global_prior=0.2,
            time_priors={(2, 9): 0.6},
            data_points={(2, 9): 4},
            observed_seconds=90000.0,
            occupied_seconds=18000.0,
        )

        with (
            patch(
                "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
            ) as mock_analyzer_class,
            patch.object(
                coordinator.prior_statistics,
                "async_priors",
                AsyncMock(return_value=result),
            ),
        ):
            mock_analyzer_class.return_value.calculate_and_update_prior = Mock(
                side_effect=lambda _days: area.prior.set_global_prior(0.3)
            )
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior.global_prior == pytest.approx(0.2)
        assert area.prior.database_global_prior == pytest.approx(0.3)
        assert area.prior.source == "statistics"
        assert area.prior._cached_time_priors is not None
        assert area.prior._cached_time_priors[(2, 9)] == pytest.approx(0.6)
        assert area.prior._cached_time_prior_points is not None
        assert area.prior._cached_time_prior_points[(2, 9)] == 4
        # An unlearned slot falls back to the statistics' global prior.
        assert area.prior._cached_time_priors[(0, 0)] == pytest.approx(0.2)
        assert area.prior._cached_time_prior_points[(0, 0)] == 0

    @pytest.mark.parametrize(
        "statistics",
        [
            None,
            PriorsFromHours(
                global_prior=None,
                time_priors={},
                data_points={},
                observed_seconds=3600.0,
                occupied_seconds=0.0,
            ),
        ],
        ids=["not-ready", "warming-up"],
    )
    async def test_database_prior_kept_without_statistics(
        self,
        coordinator: AreaOccupancyCoordinator,
        statistics: PriorsFromHours | None,
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        coordinator.db.save_area_data(area_name)

        with (
            patch(
                "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
            ) as mock_analyzer_class,
            patch.object(
                coordinator.prior_statistics,
                "async_priors",
                AsyncMock(return_value=statistics),
            ),
        ):
            mock_analyzer_class.return_value.calculate_and_update_prior = Mock(
                side_effect=lambda _days: area.prior.set_global_prior(0.3)
            )
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior.global_prior == pytest.approx(0.3)
        assert area.prior.source == "database"

    async def test_deferred_database_run_keeps_the_database_values(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A database run that defers must not adopt the statistics' prior.

        Hour 1: database 0.3, statistics 0.2 in use. Hour 2: the database
        defers (sensor-change warm-up) and statistics fail: the database's
        0.3 and its slots come back, labelled "database".
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        coordinator.db.save_area_data(area_name)
        statistics = PriorsFromHours(
            global_prior=0.2,
            time_priors={(2, 9): 0.6},
            data_points={(2, 9): 4},
            observed_seconds=90000.0,
            occupied_seconds=18000.0,
        )
        analyzer = "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
        with (
            patch(analyzer) as mock_analyzer_class,
            patch.object(
                coordinator.prior_statistics,
                "async_priors",
                AsyncMock(return_value=statistics),
            ),
        ):
            mock_analyzer_class.return_value.calculate_and_update_prior = Mock(
                side_effect=lambda _days: area.prior.set_global_prior(0.3)
            )
            await start_prior_analysis(coordinator, area_name, area.prior)
        assert area.prior.global_prior == pytest.approx(0.2)
        database_slots = area.prior.database_time_priors
        assert database_slots is not None
        assert database_slots[(2, 9)] != pytest.approx(0.6)

        with (
            patch(analyzer) as mock_analyzer_class,
            patch.object(
                coordinator.prior_statistics,
                "async_priors",
                AsyncMock(side_effect=HomeAssistantError("recorder gone")),
            ),
        ):
            mock_analyzer_class.return_value.calculate_and_update_prior = Mock()
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior.database_global_prior == pytest.approx(0.3)
        assert area.prior.global_prior == pytest.approx(0.3)
        assert area.prior.source == "database"
        assert area.prior._cached_time_priors is not None
        assert area.prior._cached_time_priors[(2, 9)] == pytest.approx(
            database_slots[(2, 9)]
        )

    async def test_quarter_hour_zones_keep_the_database_slots(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Where the clock is a quarter-hour off, only the global prior switches."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        coordinator.db.save_area_data(area_name)
        statistics = PriorsFromHours(
            global_prior=0.2,
            time_priors={(2, 9): 0.6},
            data_points={(2, 9): 4},
            observed_seconds=90000.0,
            occupied_seconds=18000.0,
        )
        previous = dt_util.get_default_time_zone()
        dt_util.set_default_time_zone(ZoneInfo("Asia/Kathmandu"))
        try:
            with (
                patch(
                    "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
                ) as mock_analyzer_class,
                patch.object(
                    coordinator.prior_statistics,
                    "async_priors",
                    AsyncMock(return_value=statistics),
                ),
            ):
                mock_analyzer_class.return_value.calculate_and_update_prior = Mock(
                    side_effect=lambda _days: area.prior.set_global_prior(0.3)
                )
                await start_prior_analysis(coordinator, area_name, area.prior)
        finally:
            dt_util.set_default_time_zone(previous)

        assert area.prior.global_prior == pytest.approx(0.2)
        assert area.prior.source == "statistics"
        assert area.prior._cached_time_priors is area.prior.database_time_priors

    async def test_a_statistics_failure_keeps_the_database_prior(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        coordinator.db.save_area_data(area_name)

        with (
            patch(
                "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
            ) as mock_analyzer_class,
            patch.object(
                coordinator.prior_statistics,
                "async_priors",
                AsyncMock(side_effect=HomeAssistantError("recorder gone")),
            ),
        ):
            mock_analyzer_class.return_value.calculate_and_update_prior = Mock(
                side_effect=lambda _days: area.prior.set_global_prior(0.3)
            )
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior.global_prior == pytest.approx(0.3)
        assert area.prior.source == "database"

    async def test_start_prior_analysis_reloads_time_priors_on_error(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test a failed analysis still leaves the time-prior cache warm."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        def _fail(_days: int) -> None:
            area.prior.set_global_prior(0.3)
            raise RuntimeError("analysis failed after invalidating the cache")

        with patch(
            "custom_components.area_occupancy.data.analysis.PriorAnalyzer"
        ) as mock_analyzer_class:
            mock_analyzer_class.return_value.calculate_and_update_prior = Mock(
                side_effect=_fail
            )
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior._cached_time_priors is not None

    async def test_refresh_step_reloads_adjacency_snapshot_first(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test the pipeline's refresh sees adjacency data this cycle wrote."""
        calls: list[str] = []

        with (
            patch.object(coordinator.db, "sync_states", new=AsyncMock()),
            patch.object(coordinator.hass, "async_add_executor_job", new=AsyncMock()),
            patch.object(
                coordinator,
                "async_load_adjacency_snapshot",
                new=AsyncMock(side_effect=lambda: calls.append("load_snapshot")),
            ),
            patch.object(
                coordinator,
                "async_refresh",
                new=AsyncMock(side_effect=lambda: calls.append("refresh")),
            ),
            # Other steps fail against the stubbed executor; not under test.
            contextlib.suppress(HomeAssistantError),
        ):
            await run_full_analysis(coordinator)

        assert calls == ["load_snapshot", "refresh"]

    async def test_refresh_step_refreshes_when_snapshot_reload_fails(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test a failed reload still publishes the refresh, then fails the step."""
        with (
            patch.object(coordinator.db, "sync_states", new=AsyncMock()),
            patch.object(coordinator.hass, "async_add_executor_job", new=AsyncMock()),
            patch.object(
                coordinator,
                "async_load_adjacency_snapshot",
                new=AsyncMock(side_effect=RuntimeError("reload failed")),
            ),
            patch.object(coordinator, "async_refresh", new=AsyncMock()) as mock_refresh,
            pytest.raises(HomeAssistantError, match="refresh_coordinator"),
        ):
            await run_full_analysis(coordinator)

        mock_refresh.assert_awaited_once()


class TestRunFullAnalysisCancellation:
    """``run_full_analysis`` must respect ``coordinator.stop_requested``.

    The stop signal is set by the EVENT_HOMEASSISTANT_STOP listener; the
    pipeline polls between steps so an in-flight cycle can unwind before
    HA's "final writes shutdown stage" — the bug behind issue #450's
    ``Task … was still running after final writes shutdown stage``
    warning.
    """

    async def test_no_steps_run_when_stop_requested_at_start(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Stop requested before the pipeline starts → nothing runs.

        Patches the per-step DB calls so we can assert *none* of them
        were invoked. ``run_full_analysis`` must also not raise — clean
        cancellation isn't a failure that should trigger backoff.
        """
        coordinator._stop_requested = True

        with (
            patch.object(coordinator.db, "sync_states", new=AsyncMock()) as mock_sync,
            patch.object(
                coordinator.hass,
                "async_add_executor_job",
                new=AsyncMock(),
            ) as mock_executor,
        ):
            # Pipeline raises only on step-level *failures*; cancellation
            # is silent. Just await and verify no work happened.
            await run_full_analysis(coordinator)

        # Step 1 (``sync_states``) and step 2 (``periodic_health_check`` via
        # executor) both gate behind ``_run_step``'s stop-requested check.
        # If either fired, ``_run_step`` failed to honour the flag.
        mock_sync.assert_not_called()
        mock_executor.assert_not_called()

    async def test_cancelled_run_does_not_pollute_last_analysis_duration(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Cancelled cycles must not write ``_last_analysis_duration_ms``.

        Otherwise a fast-skip duration (microseconds, since no work runs)
        masks a previously-slow successful cycle in
        ``HealthMonitor.check_pipeline_health``'s slow-analysis check —
        the user could have an actual 5-minute analysis problem hidden
        behind a recent shutdown-cancelled cycle's near-zero duration.
        """
        # Seed a previously-recorded slow run so we can verify it survives.
        coordinator._last_analysis_duration_ms = 250_000.0
        coordinator._stop_requested = True

        with (
            patch.object(coordinator.db, "sync_states", new=AsyncMock()),
            patch.object(
                coordinator.hass,
                "async_add_executor_job",
                new=AsyncMock(),
            ),
        ):
            await run_full_analysis(coordinator)

        # The seeded value must survive — cancelled runs are not
        # comparable to real cycles.
        assert coordinator._last_analysis_duration_ms == 250_000.0

    async def test_cancelled_run_logs_cancellation_not_success(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Cancelled cycles log distinctly from a "12/12 succeeded" cycle.

        Without this branching the operator sees ``Full analysis
        completed: 12/12 steps succeeded`` on every shutdown-cancelled
        cycle — it looks like the integration is healthy when it
        actually did no work.
        """
        coordinator._stop_requested = True

        with (
            patch.object(coordinator.db, "sync_states", new=AsyncMock()),
            patch.object(
                coordinator.hass,
                "async_add_executor_job",
                new=AsyncMock(),
            ),
            patch(
                "custom_components.area_occupancy.data.analysis._LOGGER"
            ) as mock_logger,
        ):
            await run_full_analysis(coordinator)

        # Only the cancellation message, never a "12/12 succeeded".
        info_messages = [call.args[0] for call in mock_logger.info.call_args_list]
        assert any("cancelled mid-run" in msg for msg in info_messages), info_messages
        assert not any("succeeded" in msg for msg in info_messages), info_messages


class TestHealthEnabledToggle:
    """Pipeline gates on ``integration_config.health_enabled``.

    When the user disables the global toggle, the analysis pipeline must
    not run health checks and must clear any previously-raised repairs so
    the Repairs UI empties immediately rather than waiting for the
    condition itself to clear.
    """

    async def test_pipeline_health_check_short_circuits_when_disabled(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Disabling the toggle skips per-area work and calls clear instead."""
        with patch.object(
            type(coordinator.integration_config),
            "health_enabled",
            new=False,
        ):
            for area in coordinator.areas.values():
                area._health_monitor = Mock()

            await _run_pipeline_health_check(coordinator)

            for area in coordinator.areas.values():
                area.health_monitor.clear_all_issues.assert_called_once()
                area.health_monitor.check_pipeline_health.assert_not_called()

    async def test_pipeline_health_check_runs_when_enabled(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """With the toggle on, ``check_pipeline_health`` is invoked normally."""
        with (
            patch.object(
                type(coordinator.integration_config),
                "health_enabled",
                new=True,
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.get_area_created_at",
                return_value=dt_util.utcnow() - timedelta(days=30),
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.get_occupied_intervals_cache_age_hours",
                return_value=1.0,
            ),
        ):
            for area in coordinator.areas.values():
                area._health_monitor = Mock()

            await _run_pipeline_health_check(coordinator)

            for area in coordinator.areas.values():
                area.health_monitor.check_pipeline_health.assert_called_once()
                area.health_monitor.clear_all_issues.assert_not_called()


class TestSensorHealthAwayMode:
    """The sensor health step takes away mode from the configured entity.

    Real options, real Home Assistant states and a real health monitor: an
    idle motion sensor (ten days, against a seven day threshold) is the probe.
    """

    AWAY_ENTITY = "input_boolean.vacation_mode"
    MOTION = "binary_sensor.motion"

    def _idle_motion(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        *,
        configured: bool,
        away_state: str,
    ) -> None:
        """Leave the area's motion sensor idle for ten days, and set away mode."""
        options = {CONF_AWAY_MODE_ENTITY: self.AWAY_ENTITY} if configured else {}
        coordinator.config_entry.options = options
        hass.states.async_set(self.AWAY_ENTITY, away_state)
        hass.states.async_set(self.MOTION, "off", {"device_class": "motion"})
        coordinator.get_area().entities.get_entity(self.MOTION).last_updated = (
            dt_util.utcnow() - timedelta(days=10)
        )

    async def _issue_types(self, coordinator: AreaOccupancyCoordinator) -> list:
        with patch("custom_components.area_occupancy.data.health.ir"):
            await _run_sensor_health_check(coordinator)
        return [
            issue.issue_type
            for issue in coordinator.get_area().health_monitor.issues
            if issue.entity_id == self.MOTION
        ]

    async def test_inactivity_alerts_pause_while_the_entity_is_on(
        self, hass: HomeAssistant, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        self._idle_motion(
            hass, coordinator_with_sensors, configured=True, away_state="on"
        )

        assert await self._issue_types(coordinator_with_sensors) == []

    async def test_inactivity_alerts_run_while_the_entity_is_off(
        self, hass: HomeAssistant, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        self._idle_motion(
            hass, coordinator_with_sensors, configured=True, away_state="off"
        )

        assert await self._issue_types(coordinator_with_sensors) == [
            HealthIssueType.STUCK_INACTIVE
        ]

    async def test_the_entity_is_ignored_until_it_is_configured(
        self, hass: HomeAssistant, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """An entity that reads on changes nothing when no option names it."""
        self._idle_motion(
            hass, coordinator_with_sensors, configured=False, away_state="on"
        )

        assert await self._issue_types(coordinator_with_sensors) == [
            HealthIssueType.STUCK_INACTIVE
        ]


class TestMergeOverlappingIntervals:
    """Test merge_overlapping_intervals function."""

    @pytest.mark.parametrize(
        ("intervals", "expected"),
        [
            ([], []),
            ([(0, 1)], [(0, 1)]),
            ([(0, 1), (2, 3), (4, 5)], [(0, 1), (2, 3), (4, 5)]),
            ([(0, 2), (1, 3)], [(0, 3)]),
            ([(0, 1), (1, 2)], [(0, 2)]),
            ([(2, 3), (0, 1), (1, 2)], [(0, 3)]),
            ([(0, 1), (0.5, 2), (1.5, 3), (2.5, 4)], [(0, 4)]),
            ([(0, 1), (0.5, 2), (3, 4), (3.5, 5)], [(0, 2), (3, 5)]),
            ([(0, 0), (0, 0), (1, 1)], [(0, 0), (1, 1)]),
            ([(0, 3), (1, 2)], [(0, 3)]),
            ([(0, 1), (0, 1), (0, 1)], [(0, 1)]),
            ([(0, 1), (100, 101), (200, 201)], [(0, 1), (100, 101), (200, 201)]),
            ([(0, 0.000001), (0.000001, 0.000002)], [(0, 0.000002)]),
        ],
    )
    def test_merge_overlapping_intervals(
        self, freeze_time: datetime, intervals: list, expected: list
    ) -> None:
        """Test merge_overlapping_intervals with various scenarios."""
        now = freeze_time
        # Convert relative intervals to absolute timestamps
        input_intervals = [
            (now + timedelta(hours=start), now + timedelta(hours=end))
            for start, end in intervals
        ]
        expected_intervals = [
            (now + timedelta(hours=start), now + timedelta(hours=end))
            for start, end in expected
        ]
        result = merge_overlapping_intervals(input_intervals)
        assert result == expected_intervals


class TestFindOverlappingMotionIntervals:
    """Test find_overlapping_motion_intervals function."""

    def test_no_overlapping_intervals(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with no overlapping intervals."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=1))
        motion_intervals = [
            (now + timedelta(hours=2), now + timedelta(hours=3)),
            (now + timedelta(hours=4), now + timedelta(hours=5)),
        ]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        assert result == []

    def test_single_overlapping_interval(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with single overlapping interval."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=3)),
            (now + timedelta(hours=4), now + timedelta(hours=5)),
        ]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        assert len(result) == 1
        assert result[0] == (now + timedelta(hours=1), now + timedelta(hours=3))

    def test_multiple_overlapping_intervals(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with multiple overlapping intervals."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=3))
        motion_intervals = [
            (now - timedelta(hours=1), now + timedelta(hours=1)),  # Starts before
            (now + timedelta(hours=1), now + timedelta(hours=2)),  # Within
            (now + timedelta(hours=2), now + timedelta(hours=4)),  # Extends past
            (now + timedelta(hours=5), now + timedelta(hours=6)),  # After
        ]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        assert len(result) == 3
        assert (now - timedelta(hours=1), now + timedelta(hours=1)) in result
        assert (now + timedelta(hours=1), now + timedelta(hours=2)) in result
        assert (now + timedelta(hours=2), now + timedelta(hours=4)) in result

    def test_partially_overlapping_intervals(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with partially overlapping intervals."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now + timedelta(minutes=30), now + timedelta(hours=1, minutes=30)),
            (
                now + timedelta(hours=1, minutes=45),
                now + timedelta(hours=2, minutes=30),
            ),
        ]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        assert len(result) == 2

    def test_intervals_at_boundaries(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with intervals at boundaries."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now, now + timedelta(hours=1)),  # Starts at merged start
            (now + timedelta(hours=1), now + timedelta(hours=2)),  # Ends at merged end
            (
                now + timedelta(hours=2),
                now + timedelta(hours=3),
            ),  # Starts at merged end (touching)
        ]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        # Current implementation treats touching intervals as overlapping
        assert len(result) == 3
        assert (now, now + timedelta(hours=1)) in result
        assert (now + timedelta(hours=1), now + timedelta(hours=2)) in result
        assert (now + timedelta(hours=2), now + timedelta(hours=3)) in result

    def test_interval_completely_within_merged(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with interval completely within merged."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=3))
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=2)),
        ]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        assert len(result) == 1
        assert result[0] == (now + timedelta(hours=1), now + timedelta(hours=2))

    def test_empty_motion_intervals(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with empty motion_intervals."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=1))
        result = find_overlapping_motion_intervals(merged_interval, [])
        assert result == []

    def test_motion_interval_exactly_same_as_merged(
        self, freeze_time: datetime
    ) -> None:
        """Test find_overlapping_motion_intervals with motion interval exactly matching merged."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [(now, now + timedelta(hours=2))]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        assert len(result) == 1
        assert result[0] == (now, now + timedelta(hours=2))

    def test_motion_interval_starts_before_ends_after(
        self, freeze_time: datetime
    ) -> None:
        """Test find_overlapping_motion_intervals with motion extending beyond merged."""
        now = freeze_time
        merged_interval = (now + timedelta(hours=1), now + timedelta(hours=2))
        motion_intervals = [(now, now + timedelta(hours=3))]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        assert len(result) == 1
        assert result[0] == (now, now + timedelta(hours=3))

    def test_motion_intervals_touching_at_start(self, freeze_time: datetime) -> None:
        """Test find_overlapping_motion_intervals with motion touching merged start."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [(now - timedelta(hours=1), now)]
        result = find_overlapping_motion_intervals(merged_interval, motion_intervals)
        # Current implementation treats touching as overlapping
        assert len(result) == 1


class TestSegmentIntervalWithMotion:
    """Test segment_interval_with_motion function."""

    def test_no_motion_overlap(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with no motion overlap."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now + timedelta(hours=3), now + timedelta(hours=4)),
        ]
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds=300
        )
        assert result == [merged_interval]

    def test_motion_covers_entire_interval(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with motion covering entire interval."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now, now + timedelta(hours=2)),
        ]
        timeout_seconds = 600
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        # Should be single segment with timeout applied
        assert len(result) == 1
        assert result[0][0] == now
        # End time should be clamped to merged_end (timeout extends motion end but is clamped)
        # Implementation: motion_timeout_end = min(clamped_end + timeout_delta, merged_end)
        # Since motion covers entire interval, clamped_end = merged_end, so timeout is clamped
        assert result[0][1] == now + timedelta(hours=2)

    def test_motion_at_start(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with motion at start."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now, now + timedelta(hours=1)),
        ]
        timeout_seconds = 300
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        # Should have: motion segment (with timeout) + after segment
        assert len(result) == 2
        assert result[0] == (now, now + timedelta(hours=1, seconds=timeout_seconds))
        assert result[1] == (
            now + timedelta(hours=1, seconds=timeout_seconds),
            now + timedelta(hours=2),
        )

    def test_motion_at_end(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with motion at end."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=2)),
        ]
        timeout_seconds = 300
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        # Should have: before segment + motion segment (with timeout)
        assert len(result) >= 2
        assert result[0][0] == now
        assert result[0][1] == now + timedelta(hours=1)
        assert result[1][0] == now + timedelta(hours=1)
        assert result[1][1] >= now + timedelta(hours=2)

    def test_motion_in_middle(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with motion in middle."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=3))
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=2)),
        ]
        timeout_seconds = 300
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        # Should have: before + motion (with timeout) + after
        assert len(result) == 3
        assert result[0] == (now, now + timedelta(hours=1))
        assert result[1] == (
            now + timedelta(hours=1),
            now + timedelta(hours=2, seconds=timeout_seconds),
        )
        assert result[2] == (
            now + timedelta(hours=2, seconds=timeout_seconds),
            now + timedelta(hours=3),
        )

    def test_multiple_motion_intervals(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with multiple motion intervals."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=3))
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=1, minutes=30)),
            (now + timedelta(hours=1, minutes=45), now + timedelta(hours=2)),
        ]
        timeout_seconds = 300
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        # Should have: before + motion1 (with timeout) + gap + motion2 (with timeout) + after
        assert len(result) == 5
        assert result[0] == (now, now + timedelta(hours=1))  # Before
        assert result[1] == (
            now + timedelta(hours=1),
            now + timedelta(hours=1, minutes=30, seconds=timeout_seconds),
        )  # Motion1 with timeout
        assert result[2] == (
            now + timedelta(hours=1, minutes=30, seconds=timeout_seconds),
            now + timedelta(hours=1, minutes=45),
        )  # Gap between motions
        assert result[3] == (
            now + timedelta(hours=1, minutes=45),
            now + timedelta(hours=2, seconds=timeout_seconds),
        )  # Motion2 with timeout
        assert result[4] == (
            now + timedelta(hours=2, seconds=timeout_seconds),
            now + timedelta(hours=3),
        )  # After

    def test_timeout_application_only_to_motion(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion applies timeout only to motion segment."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=1, minutes=30)),
        ]
        timeout_seconds = 600
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        # Before segment should have no timeout
        assert result[0] == (now, now + timedelta(hours=1))
        # Motion segment should have timeout
        assert result[1] == (
            now + timedelta(hours=1),
            now + timedelta(hours=1, minutes=30, seconds=timeout_seconds),
        )
        # After segment should have no timeout applied to it
        assert result[2] == (
            now + timedelta(hours=1, minutes=30, seconds=timeout_seconds),
            now + timedelta(hours=2),
        )

    def test_motion_exactly_at_merged_start(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with motion starting exactly at merged start."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [(now, now + timedelta(hours=1))]
        timeout_seconds = 300
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        assert len(result) == 2
        assert result[0][0] == now
        assert result[1][0] == now + timedelta(hours=1, seconds=timeout_seconds)

    def test_motion_exactly_at_merged_end(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with motion ending exactly at merged end."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [(now + timedelta(hours=1), now + timedelta(hours=2))]
        timeout_seconds = 300
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        assert len(result) == 2
        assert result[0][1] == now + timedelta(hours=1)
        assert result[1][0] == now + timedelta(hours=1)

    def test_zero_timeout(self, freeze_time: datetime) -> None:
        """Test segment_interval_with_motion with zero timeout."""
        now = freeze_time
        merged_interval = (now, now + timedelta(hours=2))
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=1, minutes=30))
        ]
        timeout_seconds = 0
        result = segment_interval_with_motion(
            merged_interval, motion_intervals, timeout_seconds
        )
        # Should still segment correctly, just no timeout extension
        assert len(result) == 3
        assert result[1][1] == now + timedelta(hours=1, minutes=30)


class TestApplyMotionTimeout:
    """Test apply_motion_timeout function."""

    def test_empty_merged_intervals(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout with empty merged intervals."""
        result = apply_motion_timeout([], [], timeout_seconds=300)
        assert result == []

    def test_single_merged_interval_with_no_motion(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout with single merged interval and no motion."""
        now = freeze_time
        merged_intervals = [(now, now + timedelta(hours=1))]
        motion_intervals = []
        result = apply_motion_timeout(
            merged_intervals, motion_intervals, timeout_seconds=300
        )
        # Should return interval as-is
        assert result == merged_intervals

    def test_multiple_merged_intervals(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout with multiple merged intervals."""
        now = freeze_time
        merged_intervals = [
            (now, now + timedelta(hours=1)),
            (now + timedelta(hours=2), now + timedelta(hours=3)),
        ]
        motion_intervals = [
            (now + timedelta(minutes=30), now + timedelta(minutes=45)),
        ]
        timeout_seconds = 600
        result = apply_motion_timeout(
            merged_intervals, motion_intervals, timeout_seconds
        )
        # First interval should be segmented (before + motion+timeout + after = 3 segments)
        # Second interval should be unchanged (1 segment)
        # Total should be 4 segments (or fewer if segments merge)
        assert len(result) >= 2
        # First interval should be segmented
        assert result[0][0] == now
        # Second interval should remain unchanged - find it in results
        second_interval_found = any(
            start == now + timedelta(hours=2) and end == now + timedelta(hours=3)
            for start, end in result
        )
        assert second_interval_found

    def test_complex_merging_after_timeout(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout with complex merging after timeout extension."""
        now = freeze_time
        merged_intervals = [
            (now, now + timedelta(hours=1)),
            (now + timedelta(hours=1, minutes=30), now + timedelta(hours=2)),
        ]
        motion_intervals = [
            (now + timedelta(minutes=50), now + timedelta(hours=1, minutes=10)),
        ]
        timeout_seconds = 1800  # 30 minutes
        result = apply_motion_timeout(
            merged_intervals, motion_intervals, timeout_seconds
        )
        # Timeout extension is clamped to merged interval end
        # Motion ends at 1h10m, but first merged interval ends at 1h
        # So timeout is clamped to 1h, and intervals don't merge
        assert isinstance(result, list)
        assert len(result) == 2  # Intervals don't merge because timeout is clamped
        # First interval should be segmented
        assert result[0][0] == now
        # Second interval should remain unchanged
        assert result[1] == (
            now + timedelta(hours=1, minutes=30),
            now + timedelta(hours=2),
        )

    def test_timeout_creates_overlap(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout where timeout creates overlap that merges."""
        now = freeze_time
        merged_intervals = [
            (now, now + timedelta(hours=1)),
            (now + timedelta(hours=1, minutes=5), now + timedelta(hours=2)),
        ]
        motion_intervals = [
            (now + timedelta(minutes=55), now + timedelta(hours=1, minutes=5)),
        ]
        timeout_seconds = 600  # 10 minutes - should extend past second interval start
        result = apply_motion_timeout(
            merged_intervals, motion_intervals, timeout_seconds
        )
        # Should merge because timeout extension overlaps with second interval
        assert len(result) >= 1
        assert result[0][0] == now

    def test_zero_timeout(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout with zero timeout."""
        now = freeze_time
        merged_intervals = [(now, now + timedelta(hours=1))]
        motion_intervals = [(now + timedelta(minutes=30), now + timedelta(minutes=45))]
        result = apply_motion_timeout(
            merged_intervals, motion_intervals, timeout_seconds=0
        )
        # Should still segment but without extension
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_very_large_timeout(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout with very large timeout causing massive overlap."""
        now = freeze_time
        merged_intervals = [
            (now, now + timedelta(hours=1)),
            (now + timedelta(hours=2), now + timedelta(hours=3)),
        ]
        motion_intervals = [
            (now + timedelta(minutes=55), now + timedelta(hours=1, minutes=5)),
        ]
        timeout_seconds = 86400  # 24 hours - should merge both intervals
        result = apply_motion_timeout(
            merged_intervals, motion_intervals, timeout_seconds
        )
        # Should merge due to large timeout extension
        assert len(result) >= 1

    def test_multiple_motion_intervals_per_merged(self, freeze_time: datetime) -> None:
        """Test apply_motion_timeout with multiple motion intervals per merged interval."""
        now = freeze_time
        merged_intervals = [(now, now + timedelta(hours=3))]
        motion_intervals = [
            (now + timedelta(hours=1), now + timedelta(hours=1, minutes=30)),
            (now + timedelta(hours=2), now + timedelta(hours=2, minutes=30)),
        ]
        timeout_seconds = 600
        result = apply_motion_timeout(
            merged_intervals, motion_intervals, timeout_seconds
        )
        # Should segment and potentially merge if timeouts overlap
        assert isinstance(result, list)
        assert len(result) >= 1


class TestIsTimestampOccupied:
    """Test is_timestamp_occupied function."""

    def test_empty_occupied_intervals(self, freeze_time: datetime) -> None:
        """Test is_timestamp_occupied with empty occupied_intervals."""
        now = freeze_time
        result = is_timestamp_occupied(now, [])
        assert result is False

    def test_timestamp_within_interval_middle(self, freeze_time: datetime) -> None:
        """Test is_timestamp_occupied with timestamp in middle of interval."""
        now = freeze_time
        occupied_intervals = [
            (now, now + timedelta(hours=1)),
            (now + timedelta(hours=2), now + timedelta(hours=3)),
        ]
        result = is_timestamp_occupied(now + timedelta(minutes=30), occupied_intervals)
        assert result is True

    def test_single_point_interval(self, freeze_time: datetime) -> None:
        """Test is_timestamp_occupied with single point interval."""
        now = freeze_time
        occupied_intervals = [
            (now, now),  # Zero duration interval
        ]
        # start <= timestamp < end: now <= now < now is False (can't be < self)
        result = is_timestamp_occupied(now, occupied_intervals)
        assert result is False

    def test_multiple_identical_intervals(self, freeze_time: datetime) -> None:
        """Test is_timestamp_occupied with multiple identical intervals."""
        now = freeze_time
        occupied_intervals = [
            (now, now + timedelta(hours=1)),
            (now, now + timedelta(hours=1)),
            (now, now + timedelta(hours=1)),
        ]
        result = is_timestamp_occupied(now + timedelta(minutes=30), occupied_intervals)
        assert result is True

    def test_very_large_interval(self, freeze_time: datetime) -> None:
        """Test is_timestamp_occupied with very large interval."""
        now = freeze_time
        occupied_intervals = [
            (now, now + timedelta(days=365)),
        ]
        result = is_timestamp_occupied(now + timedelta(days=100), occupied_intervals)
        assert result is True

    @pytest.mark.parametrize(
        ("timestamp_offset", "expected_result", "description"),
        [
            # Before intervals
            (timedelta(hours=-1), False, "timestamp before all intervals"),
            # After intervals
            (timedelta(hours=4), False, "timestamp after all intervals"),
            # At interval start (inclusive)
            (timedelta(hours=0), True, "timestamp at interval start"),
            # Just before start (exclusive)
            (timedelta(microseconds=-1), False, "timestamp just before start"),
            # Just after end (exclusive)
            (timedelta(hours=1, microseconds=1), False, "timestamp just after end"),
            # In gap between intervals
            (
                timedelta(hours=1, minutes=30),
                False,
                "timestamp in gap between intervals",
            ),
            # Far future
            (timedelta(days=1000), False, "timestamp far in future"),
            # Far past
            (timedelta(days=-1000), False, "timestamp far in past"),
        ],
    )
    def test_timestamp_position(
        self,
        freeze_time: datetime,
        timestamp_offset: timedelta,
        expected_result: bool,
        description: str,
    ) -> None:
        """Test is_timestamp_occupied with various timestamp positions."""
        now = freeze_time
        # Use intervals that work for all test cases
        occupied_intervals = [
            (now, now + timedelta(hours=1)),
            (now + timedelta(hours=2), now + timedelta(hours=3)),
        ]
        timestamp = now + timestamp_offset
        result = is_timestamp_occupied(timestamp, occupied_intervals)
        assert result == expected_result, f"Failed for {description}"


T0 = datetime(2026, 9, 20, 0, tzinfo=UTC)


def _h(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


class TestObservedCoverage:
    """Unobserved time leaves the denominator instead of reading as empty (#574).

    Live: a Lounge motion sensor was unavailable for days, yet the Lounge's
    weekly slots for that time were learned as "empty".
    """

    OBSERVED = [(_h(0), _h(10)), (_h(34), _h(48))]  # offline 10h-34h
    OCCUPIED = [(_h(5), _h(7)), (_h(40), _h(41))]

    def test_outage_is_not_counted(self) -> None:
        """24 h observed, 3 h occupied: 3/24 = 0.125 (old: 3/48 = 0.0625)."""
        coverage, occupied = observed_coverage(
            self.OBSERVED, self.OCCUPIED, _h(0), _h(48)
        )

        assert sum((e - s).total_seconds() for s, e in coverage) == 24 * 3600
        assert sum((e - s).total_seconds() for s, e in occupied) == 3 * 3600

    def test_away_time_is_left_out(self) -> None:
        """Away 36h-46h: observed 14 h, occupied 2 h -> 2/14 = 0.1429."""
        coverage, occupied = observed_coverage(
            self.OBSERVED, self.OCCUPIED, _h(0), _h(48), [(_h(36), _h(46))]
        )

        assert coverage == [(_h(0), _h(10)), (_h(34), _h(36)), (_h(46), _h(48))]
        assert occupied == [(_h(5), _h(7))]

    def test_occupied_time_counts_as_observed(self) -> None:
        """Seen occupied is seen, even with no motion row (media, sleep)."""
        coverage, _ = observed_coverage([], [(_h(1), _h(2))], _h(0), _h(48))
        assert coverage == [(_h(1), _h(2))]

    def test_slot_denominators_skip_the_outage(self) -> None:
        """A slot never observed gets no prior; an observed one keeps its own."""
        observed = [(_h(0), _h(1))]
        priors, points = compute_slot_priors([], _h(0), _h(48), observed=observed)
        full, _ = compute_slot_priors([], _h(0), _h(48))

        assert len(priors) == 1
        assert len(full) == 48
        assert set(points.values()) == {1}


class TestPriorUsesObservedTime:
    """End to end through the DB: the motion sensor's rows define observed time."""

    def test_global_prior_over_observed_time(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Motion rows 0-10h and 24-48h (offline between), occupied 3 h.

        Expected 3/34 = 0.0882; the whole-window denominator gave 0.0625.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        db = coordinator.db
        db.save_area_data(area_name)
        with db.get_session() as session:
            session.add(
                db.Entities(
                    entry_id=coordinator.entry_id,
                    area_name=area_name,
                    entity_id="binary_sensor.motion_574",
                    entity_type="motion",
                )
            )
            for state, start, end in (
                ("off", 0, 5),
                ("on", 5, 7),
                ("off", 7, 10),
                ("off", 24, 40),
                ("on", 40, 41),
                ("off", 41, 48),
            ):
                session.add(
                    db.Intervals(
                        entry_id=coordinator.entry_id,
                        area_name=area_name,
                        entity_id="binary_sensor.motion_574",
                        state=state,
                        start_time=_h(start).replace(tzinfo=None),
                        end_time=_h(end).replace(tzinfo=None),
                        duration_seconds=(end - start) * 3600.0,
                        aggregation_level="raw",
                    )
                )
            session.commit()
        analyzer = PriorAnalyzer(coordinator, area_name)

        with (
            patch.object(
                analyzer,
                "get_occupied_intervals",
                return_value=[(_h(5), _h(7)), (_h(40), _h(41))],
            ),
            patch.object(
                analyzer.db, "get_first_interval_timestamp", return_value=_h(0)
            ),
            patch(
                "custom_components.area_occupancy.data.analysis.dt_util.utcnow",
                return_value=_h(48),
            ),
            patch(
                "custom_components.area_occupancy.db.queries.dt_util.utcnow",
                return_value=_h(48),
            ),
        ):
            analyzer.calculate_and_update_prior()

        assert area.prior.global_prior == pytest.approx(3 / 34)


class TestZoneObservedTime:
    def test_zone_is_observed_only_while_every_room_is(self) -> None:
        """Room B observed only 0-30h: zone observed 30 h, occupied 2 h.

        2/30 = 0.0667; over the whole window it was 2/48 = 0.0417.
        """
        zone = compute_zone_priors(
            [[(_h(10), _h(12))], []],
            _h(0),
            _h(48),
            member_observed=[[(_h(0), _h(48))], [(_h(0), _h(30))]],
        )

        assert zone is not None
        assert zone.global_prior == pytest.approx(2 / 30)


class TestAwaySpans:
    """Away-mode entity history becomes spans prior learning leaves out."""

    async def test_on_stretches_become_spans(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        def state(value: str, hours: float) -> Mock:
            return Mock(state=value, last_changed=_h(hours))

        history = {
            "input_boolean.away": [
                state("off", 0),
                state("on", 10),
                state("off", 20),
                state("unavailable", 25),
                state("on", 30),
            ]
        }
        with (
            patch.object(
                type(coordinator.integration_config),
                "away_mode_entity",
                new_callable=PropertyMock,
                return_value="input_boolean.away",
            ),
            patch(
                "homeassistant.components.recorder.history.get_significant_states",
                return_value=history,
            ),
            patch(
                "homeassistant.helpers.recorder.get_instance",
                return_value=Mock(
                    async_add_executor_job=AsyncMock(side_effect=lambda f: f())
                ),
            ),
            patch(
                "custom_components.area_occupancy.coordinator.dt_util.utcnow",
                return_value=_h(48),
            ),
        ):
            await coordinator.async_refresh_away_spans()

        assert coordinator.away_spans == [(_h(10), _h(20)), (_h(30), _h(48))]

    async def test_no_away_entity_means_no_spans(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        coordinator.away_spans = [(_h(0), _h(1))]
        with patch.object(
            type(coordinator.integration_config),
            "away_mode_entity",
            new_callable=PropertyMock,
            return_value=None,
        ):
            await coordinator.async_refresh_away_spans()
        assert coordinator.away_spans == []
