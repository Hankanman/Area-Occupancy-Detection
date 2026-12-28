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
from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.entity import Entity
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.health.monitor import HealthIssueType
from custom_components.area_occupancy.learning.analysis import (
    _run_pipeline_health_check,
    _run_sensor_health_check,
    compute_slot_priors,
    compute_zone_priors,
    observed_coverage,
    run_full_analysis,
    start_prior_analysis,
    truth_intervals,
)
from custom_components.area_occupancy.learning.intervals import (
    merge_overlapping_intervals,
)
from custom_components.area_occupancy.learning.likelihood_statistics import (
    CORRELATION_FAILURE_ERRORS,
    BinaryHour,
    binary_likelihood,
)
from custom_components.area_occupancy.learning.metrics import TickSample
from custom_components.area_occupancy.learning.occupancy_statistics import (
    PriorsFromHours,
    priors_from_hours,
)
from custom_components.area_occupancy.learning.recorder_seed import prior_hours
from custom_components.area_occupancy.learning.sensor_statistics import (
    get_correlatable_entities_by_area,
)
from homeassistant.const import STATE_ON
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util


# ruff: noqa: SLF001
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
                coordinator.transitions,
                "async_load_snapshot",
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
                coordinator.transitions,
                "async_load_snapshot",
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
                "custom_components.area_occupancy.learning.analysis._LOGGER"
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


def test_a_sensor_never_on_is_not_a_failure() -> None:
    """A working sensor with nothing to teach yet raises no repair (#1202).

    A carried devices sensor in a room no phone has visited reports "off"
    all the time, which read as "1 of 1 sensors failed".
    """
    never_on = binary_likelihood(BinaryHour(0, 0, 50), 100, 86400).analysis_error
    assert never_on is not None
    assert never_on not in CORRELATION_FAILURE_ERRORS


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
            coordinator.learned_state.capture(area, {})
            coordinator.learned_state.areas[area.statistics_key]["created_at"] = (
                created.isoformat()
            )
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
        coordinator.get_area(coordinator.get_area_names()[0]).entities.get_entity(
            self.MOTION
        ).last_updated = dt_util.utcnow() - timedelta(days=10)

    async def _issue_types(self, coordinator: AreaOccupancyCoordinator) -> list:
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            await _run_sensor_health_check(coordinator)
        return [
            issue.issue_type
            for issue in coordinator.get_area(
                coordinator.get_area_names()[0]
            ).health_monitor.issues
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

    def test_global_prior_over_observed_time(self) -> None:
        """Watched 0-10h and 24-48h (offline between), occupied 3 h.

        Expected 3/34 = 0.0882; the whole-window denominator gave 0.0625.
        """
        hours, current = prior_hours(
            [(_h(5), _h(7)), (_h(40), _h(41))],
            [(_h(0), _h(10)), (_h(24), _h(48))],
            [],
            _h(0),
            _h(48),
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
            await coordinator.household.async_refresh_away_spans()

        assert coordinator.household.away_spans == [(_h(10), _h(20)), (_h(30), _h(48))]

    async def test_no_away_entity_means_no_spans(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        coordinator.household.away_spans = [(_h(0), _h(1))]
        with patch.object(
            type(coordinator.integration_config),
            "away_mode_entity",
            new_callable=PropertyMock,
            return_value=None,
        ):
            await coordinator.household.async_refresh_away_spans()
        assert coordinator.household.away_spans == []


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


async def test_the_health_check_leaves_the_sleep_sensor_alone(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """It is AOD's own, so an idle night isn't a stuck sensor."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    area.sleep_entity_id = "binary_sensor.asleep"
    with (
        patch.object(
            type(coordinator.integration_config),
            "health_enabled",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch.object(area.health_monitor, "check_health", return_value=[]) as check,
    ):
        await _run_sensor_health_check(coordinator)

    assert check.call_args.kwargs["excluded_entity_ids"] == {"binary_sensor.asleep"}


async def test_a_prior_for_a_removed_area_is_skipped(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """An area removed while the analysis ran keeps nothing and raises nothing."""
    prior = Mock(spec=[])

    await start_prior_analysis(coordinator, "Removed", prior)

    assert "Removed" not in coordinator.areas
