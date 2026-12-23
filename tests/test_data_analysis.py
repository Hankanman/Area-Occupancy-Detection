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
    _run_pipeline_health_check,
    _run_sensor_health_check,
    compute_slot_priors,
    compute_zone_priors,
    observed_coverage,
    run_full_analysis,
    start_prior_analysis,
    truth_intervals,
)
from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.entity import Entity
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.data.health import HealthIssueType
from custom_components.area_occupancy.data.intervals import merge_overlapping_intervals
from custom_components.area_occupancy.data.likelihood_statistics import (
    CORRELATION_FAILURE_ERRORS,
)
from custom_components.area_occupancy.data.metrics import TickSample
from custom_components.area_occupancy.data.occupancy_statistics import PriorsFromHours
from custom_components.area_occupancy.data.sensor_statistics import (
    get_correlatable_entities_by_area,
)
from custom_components.area_occupancy.db.utils import (
    apply_motion_timeout,
    find_overlapping_motion_intervals,
    is_timestamp_occupied,
    segment_interval_with_motion,
)
from homeassistant.const import STATE_ON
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
        period_start = datetime(2025, 11, 2, 4, 0, 0, tzinfo=dt_util.UTC)
        period_end = datetime(2025, 11, 2, 8, 0, 0, tzinfo=dt_util.UTC)

        # Occupy only the first 01:00 local hour (05:00-06:00 UTC).
        occupied_intervals = [
            (
                datetime(2025, 11, 2, 5, 0, 0, tzinfo=dt_util.UTC),
                datetime(2025, 11, 2, 6, 0, 0, tzinfo=dt_util.UTC),
            )
        ]

        time_priors, _data_points = compute_slot_priors(
            occupied_intervals, period_start, period_end
        )

        # 2025-11-02 is Sunday (weekday=6). Slot=1 for 01:00 local time.
        assert time_priors[(6, 1)] == pytest.approx(0.5, abs=1e-6)


class TestSlotPriors:
    """``compute_slot_priors``: the weekly slots' arithmetic."""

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

        # Create interval: Monday 10:00-10:30 (30 minutes in slot 10)
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        interval_start = monday
        interval_end = monday + timedelta(minutes=30)
        intervals = [(interval_start, interval_end)]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, data_points = compute_slot_priors(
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

        # Create interval: Monday 10:30-11:30 (spans slots 10 and 11)
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10, minute=30)

        interval_start = monday
        interval_end = monday + timedelta(hours=1)
        intervals = [(interval_start, interval_end)]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = compute_slot_priors(intervals, period_start, period_end)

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

        # Create intervals on same day/time across 3 weeks
        now = freeze_time
        monday_week1 = _get_next_monday_at_hour(now, hour=10)

        intervals = []
        for week_offset in [0, 7, 14]:
            week_start = monday_week1 + timedelta(days=week_offset)
            intervals.append((week_start, week_start + timedelta(minutes=30)))

        period_start = monday_week1 - timedelta(days=1)
        period_end = monday_week1 + timedelta(days=21)

        time_priors, data_points = compute_slot_priors(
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

        # Create interval that would result in very high prior (>0.9)
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        # 55 minutes occupied in 1 hour slot (would be 0.917, should clamp to 0.9)
        interval_start = monday
        interval_end = monday + timedelta(minutes=55)
        intervals = [(interval_start, interval_end)]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = compute_slot_priors(intervals, period_start, period_end)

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

        time_priors2, _ = compute_slot_priors(intervals2, period_start, period_end)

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

        # Create interval only in one slot
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        intervals = [(monday, monday + timedelta(minutes=30))]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = compute_slot_priors(intervals, period_start, period_end)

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

        # Create interval starting exactly at hour boundary
        now = freeze_time
        monday = _get_next_monday_at_hour(now, hour=10)

        intervals = [(monday, monday + timedelta(hours=1))]
        period_start = monday - timedelta(days=1)
        period_end = monday + timedelta(days=1)

        time_priors, _ = compute_slot_priors(intervals, period_start, period_end)

        # Occupancy lands in slot 10 only — the end is exclusive at 11:00 — so
        # slot 11 is written as covered-but-empty rather than omitted.
        assert time_priors[(0, 10)] == TIME_PRIOR_MAX_BOUND
        assert time_priors[(0, 11)] == TIME_PRIOR_MIN_BOUND


class TestOrchestrationFunctions:
    """Test orchestration functions in analysis module."""

    async def test_the_prior_comes_from_the_statistics(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The global prior and every weekly slot come from the statistics."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        result = PriorsFromHours(
            global_prior=0.2,
            time_priors={(2, 9): 0.6},
            data_points={(2, 9): 4},
            observed_seconds=90000.0,
            occupied_seconds=18000.0,
        )

        with patch.object(
            coordinator.prior_statistics,
            "async_priors",
            AsyncMock(return_value=result),
        ):
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior.global_prior == pytest.approx(0.2)
        assert area.prior.last_calculation_at is not None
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
    async def test_the_last_prior_is_kept_until_the_statistics_have_one(
        self,
        coordinator: AreaOccupancyCoordinator,
        statistics: PriorsFromHours | None,
    ) -> None:
        """Not ready, or still warming up: the restored prior stays, unchanged.

        ``last_calculation_at`` doesn't move either, so the health check can
        still flag a prior that never updates (#520).
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        calculated = dt_util.utcnow() - timedelta(hours=5)
        area.prior.set_global_prior(0.3, calculation_date=calculated)
        area.prior.source = "database"

        with patch.object(
            coordinator.prior_statistics,
            "async_priors",
            AsyncMock(return_value=statistics),
        ):
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior.global_prior == pytest.approx(0.3)
        assert area.prior.last_calculation_at == calculated
        assert area.prior.source == "database"

    async def test_quarter_hour_zones_use_the_statistics_slots(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Nepal's slots come from the statistics too, now nothing else has them."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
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
            with patch.object(
                coordinator.prior_statistics,
                "async_priors",
                AsyncMock(return_value=statistics),
            ):
                await start_prior_analysis(coordinator, area_name, area.prior)
        finally:
            dt_util.set_default_time_zone(previous)

        assert area.prior.source == "statistics"
        assert area.prior._cached_time_priors is not None
        assert area.prior._cached_time_priors[(2, 9)] == pytest.approx(0.6)

    async def test_a_statistics_failure_keeps_the_last_prior(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.prior.set_global_prior(0.3)
        area.prior.publish_time_priors({(2, 9): (0.5, 3)})

        with patch.object(
            coordinator.prior_statistics,
            "async_priors",
            AsyncMock(side_effect=HomeAssistantError("recorder gone")),
        ):
            await start_prior_analysis(coordinator, area_name, area.prior)

        assert area.prior.global_prior == pytest.approx(0.3)
        assert area.prior._cached_time_priors is not None
        assert area.prior._cached_time_priors[(2, 9)] == pytest.approx(0.5)

    async def test_refresh_step_reloads_adjacency_snapshot_first(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test the pipeline's refresh sees adjacency data this cycle wrote."""
        calls: list[str] = []

        with (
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

        Patches the steps' work so we can assert *none* of it was invoked.
        ``run_full_analysis`` must also not raise — clean cancellation
        isn't a failure that should trigger backoff.
        """
        coordinator._stop_requested = True

        with (
            patch.object(
                coordinator, "async_prepare_prior_statistics", new=AsyncMock()
            ) as mock_prepare,
            patch.object(
                coordinator, "async_apply_sensor_statistics", new=AsyncMock()
            ) as mock_likelihoods,
            patch.object(
                coordinator.hass,
                "async_add_executor_job",
                new=AsyncMock(),
            ) as mock_executor,
        ):
            # Pipeline raises only on step-level *failures*; cancellation
            # is silent. Just await and verify no work happened.
            await run_full_analysis(coordinator)

        # Every step gates behind ``_run_step``'s stop-requested check. If
        # any fired, ``_run_step`` failed to honour the flag.
        mock_prepare.assert_not_called()
        mock_likelihoods.assert_not_called()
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

        with patch.object(
            coordinator.hass,
            "async_add_executor_job",
            new=AsyncMock(),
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


def test_no_correlation_is_a_result_not_a_failure() -> None:
    """A sensor that doesn't follow occupancy isn't a broken pipeline (#843)."""
    assert "no_correlation" not in CORRELATION_FAILURE_ERRORS
    assert "too_few_samples" in CORRELATION_FAILURE_ERRORS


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
        """With the toggle on, ``check_pipeline_health`` is invoked normally.

        The area's age comes from when AOD first saw it (the learned-state
        Store).
        """
        created = dt_util.utcnow() - timedelta(days=30)
        for area in coordinator.areas.values():
            coordinator.learned_state.capture(area, {}, created_at=created)
        with patch.object(
            type(coordinator.integration_config),
            "health_enabled",
            new=True,
        ):
            for area in coordinator.areas.values():
                area._health_monitor = Mock()

            await _run_pipeline_health_check(coordinator)

            for area in coordinator.areas.values():
                area.health_monitor.check_pipeline_health.assert_called_once()
                area.health_monitor.clear_all_issues.assert_not_called()
                kwargs = area.health_monitor.check_pipeline_health.call_args.kwargs
                assert kwargs["area_age_hours"] == pytest.approx(30 * 24, abs=0.1)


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
    """Through the seed: the motion sensor's rows define observed time."""

    def test_global_prior_over_observed_time(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Motion rows 0-10h and 24-48h (offline between), occupied 3 h.

        Expected 3/34 = 0.0882; the whole-window denominator gave 0.0625.
        The seed reads the database's observed spans and turns them into the
        hours the statistics keep; the prior from those hours is the answer.
        """
        from custom_components.area_occupancy.data.occupancy_statistics import (
            priors_from_hours,
        )
        from custom_components.area_occupancy.recorder_seed import prior_hours

        area_name = coordinator.get_area_names()[0]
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

        with patch(
            "custom_components.area_occupancy.db.queries.dt_util.utcnow",
            return_value=_h(48),
        ):
            observed = db.get_observed_intervals(area_name, start_time=_h(0))
        hours, current = prior_hours(
            [(_h(5), _h(7)), (_h(40), _h(41))], observed, [], _h(0), _h(48)
        )
        result = priors_from_hours(hours, _h(0), _h(48), current)

        assert result.global_prior == pytest.approx(3 / 34)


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


class TestTruthIntervals:
    """The accuracy scores' ground truth, from the ticks' live labels (#721)."""

    @staticmethod
    def _tick(hours: float, truth: bool | None) -> TickSample:
        return TickSample(
            timestamp=_h(hours), probability=0.5, occupied=False, truth=truth
        )

    def test_each_label_holds_until_the_next_tick(self) -> None:
        ticks = [
            self._tick(0, False),
            self._tick(1, True),
            self._tick(2, True),
            self._tick(3, False),
            self._tick(5, True),
        ]
        assert truth_intervals(ticks, _h(6)) == [(_h(1), _h(3)), (_h(5), _h(6))]

    def test_an_unknown_label_is_not_occupied(self) -> None:
        ticks = [self._tick(0, None), self._tick(1, True), self._tick(2, None)]
        assert truth_intervals(ticks, _h(3)) == [(_h(1), _h(2))]

    def test_no_ticks_no_truth(self) -> None:
        assert truth_intervals([], _h(1)) == []


class TestGetCorrelatableEntitiesByArea:
    """Test get_correlatable_entities_by_area function.

    Tests discovery of entities that can be analyzed for correlation:
    - Binary sensors (media, appliances, doors, windows)
    - Numeric sensors (temperature, humidity, etc.)
    - Exclusion of motion sensors (they define occupancy, not correlate with it)
    """

    @pytest.mark.parametrize(
        (
            "entity_id",
            "input_type",
            "is_binary",
            "active_states",
            "active_range",
            "state_provider",
            "description",
        ),
        [
            (
                "media_player.tv",
                InputType.MEDIA,
                True,
                [STATE_ON],
                None,
                lambda x: STATE_ON,
                "binary sensors",
            ),
            (
                "sensor.temperature",
                InputType.TEMPERATURE,
                False,
                None,
                None,
                lambda x: "20.0",
                "numeric sensors",
            ),
        ],
    )
    def test_get_correlatable_entities(
        self,
        coordinator: AreaOccupancyCoordinator,
        entity_id,
        input_type,
        is_binary,
        active_states,
        active_range,
        state_provider,
        description,
    ):
        """Test discovery of correlatable entities (binary and numeric)."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        # Create entity type
        entity_type = EntityType(
            input_type=input_type,
            weight=0.7 if is_binary else 0.1,
            prob_given_true=0.5,
            prob_given_false=0.5,
            active_states=active_states,
            active_range=active_range,
        )

        # Create entity
        entity = Entity(
            entity_id=entity_id,
            type=entity_type,
            prob_given_true=0.5,
            prob_given_false=0.5,
            decay=Decay(half_life=60.0),
            state_provider=state_provider,
            last_updated=dt_util.utcnow(),
        )
        area.entities.entities[entity_id] = entity

        result = get_correlatable_entities_by_area(coordinator)

        assert area_name in result
        assert entity_id in result[area_name]
        assert result[area_name][entity_id]["is_binary"] is is_binary
        assert result[area_name][entity_id]["active_states"] == active_states

    def test_get_correlatable_entities_excludes_motion(
        self, coordinator: AreaOccupancyCoordinator
    ):
        """Test that motion sensors are excluded from correlatable entities."""
        area_name = coordinator.get_area_names()[0]

        # Motion sensors should not appear in correlatable entities
        result = get_correlatable_entities_by_area(coordinator)

        # Check that motion sensors are not included
        if area_name in result:
            for entity_id in result[area_name]:
                entity_info = result[area_name][entity_id]
                # Should not have motion sensors
                assert entity_info["input_type"] != InputType.MOTION
