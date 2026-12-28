"""Analysis classes for Area Occupancy Detection."""

from __future__ import annotations

import calendar
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
import logging
import time
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from ..const import (
    ACCURACY_WINDOW_HOURS,
    DEFAULT_LOOKBACK_DAYS,
    PRIOR_WARMUP_MIN_SPAN_HOURS,
)
from ..errors import failed
from ..time_utils import to_local
from .area_statistics import (
    async_apply_sensor_statistics,
    async_prepare_prior_statistics,
)
from .likelihood_statistics import CORRELATION_FAILURE_ERRORS
from .prior import DEFAULT_SLOT_MINUTES, Prior
from .sensor_statistics import learnable_sensors

if TYPE_CHECKING:
    from ..area.area import Area
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ZonePriors:
    """Empirical priors for an aggregate zone ("All Areas" or a floor) (#557).

    Measured from the union of the member rooms' occupied intervals, so they
    answer "how often was anyone in this zone", which an average of the
    rooms' own priors understates.

    Attributes:
        global_prior: Fraction of the observation window in which any member
            room was occupied, bounded like a room's global prior.
        time_priors: ``(day_of_week, hour)`` to the same fraction per weekly
            slot, bounded like a room's time priors.
        data_points: ``(day_of_week, hour)`` to the weeks observed.
        computed_at: When these were computed.
    """

    global_prior: float
    time_priors: dict[tuple[int, int], float]
    data_points: dict[tuple[int, int], int]
    computed_at: datetime


async def run_full_analysis(
    coordinator: AreaOccupancyCoordinator, _now: datetime | None = None
) -> None:
    """Run the full analysis chain for all areas.

    Everything comes from Home Assistant's long-term statistics and AOD's
    own Stores (#500, #721). Something seen for the first time is seeded
    from the recorder (``recorder_seed``).

    1. Sensor health check (per-entity anomalies → repair issues)
    2. Priors for every area and zone, from the statistics
    3. Likelihoods for every learnable sensor, from the statistics
    4. Transition seeding (once; the counts are learned live each tick)
    5. Accuracy scores against ground truth (shadow, #499) and learned
       fusion's training (#501), then the per-tick learners' Stores
    6. Activity models, fitted from the recorder's history
    7. Pipeline health check (per-area calc anomalies → repair issues)
    8. Refresh coordinator
    9. Save the learned state
    10. Bermuda's distance sensors (off, and wanted → a repair, #1146)

    Args:
        coordinator: The coordinator instance containing the areas
        _now: Optional timestamp for the analysis run (used by timer)
    """
    if _now is None:
        _now = dt_util.utcnow()

    analysis_start_time = time.perf_counter()
    failed_steps: list[str] = []
    cancelled = False

    async def _run_step(
        step_num: int,
        step_name: str,
        step: Callable[[], Coroutine[Any, Any, object]],
    ) -> None:
        """Run a single analysis step with timing and error tracking."""
        nonlocal cancelled
        # Skip remaining steps once HA has signalled shutdown. We don't append
        # to ``failed_steps`` because a clean cancellation isn't a failure
        # the caller should back off on, but we *do* set ``cancelled`` so
        # the summary path can suppress the misleading "10/10 succeeded"
        # log line and skip writing ``_last_analysis_duration_ms`` (which
        # otherwise pollutes the slow-analysis health threshold with a
        # near-zero fast-skip duration).
        if coordinator.stop_requested:
            cancelled = True
            _LOGGER.debug(
                "Step %d: %s skipped — shutdown in progress", step_num, step_name
            )
            return
        start = time.perf_counter()
        try:
            _ = await step()
            elapsed_ms = (time.perf_counter() - start) * 1000
            _LOGGER.info(
                "Step %d: %s completed in %.2f ms", step_num, step_name, elapsed_ms
            )
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000
            failed_steps.append(step_name)
            _LOGGER.exception(
                "Step %d: %s FAILED in %.2f ms",
                step_num,
                step_name,
                elapsed_ms,
            )

    async def _recalculate_priors() -> None:
        await coordinator.household.async_refresh_away_spans()
        await async_prepare_prior_statistics(coordinator)
        for area in coordinator.areas.values():
            await area.run_prior_analysis()
        await _recalculate_zone_priors(coordinator)

    async def _learn_activities() -> None:
        # Lazy: recorder history is only needed here.
        from ..activity.learning import async_fit_area  # noqa: PLC0415

        for area in coordinator.areas.values():
            area.activity_model = await async_fit_area(coordinator.hass, area)

    async def _distance_sensors_check() -> None:
        # Lazy: it reads the page's Bermuda setup, which reads the coordinator.
        from ..integrations.bermuda.distance_repair import async_check_distances  # noqa: PLC0415

        # A failed step runs the whole analysis again soon, which this isn't worth.
        try:
            await async_check_distances(coordinator.hass, coordinator)
        except Exception:
            _LOGGER.exception("Could not check Bermuda's distance sensors")

    async def _refresh() -> None:
        # The refresh path reads the neighbours from memory. Rebuild them
        # first.
        try:
            await coordinator.transitions.async_load_snapshot()
        finally:
            await coordinator.async_refresh()
        if not coordinator.last_update_success:  # logged, never raised
            coordinator.analysis.problems.append("the refreshed readings")

    steps: tuple[tuple[str, Callable[[], Coroutine[Any, Any, object]]], ...] = (
        ("sensor_health_check", partial(_run_sensor_health_check, coordinator)),
        ("recalculate_priors", _recalculate_priors),
        ("learn_likelihoods", partial(async_apply_sensor_statistics, coordinator)),
        ("seed_transitions", coordinator.transitions.async_seed),
        ("shadow_metrics", partial(_run_shadow_metrics, coordinator)),
        ("learn_activities", _learn_activities),
        ("pipeline_health_check", partial(_run_pipeline_health_check, coordinator)),
        ("refresh_coordinator", _refresh),
        ("save_learned_state", coordinator.async_save_learned_state),
        ("distance_sensors_check", _distance_sensors_check),
    )
    total_steps = len(steps)

    try:
        for step_num, (step_name, step) in enumerate(steps, 1):
            await _run_step(step_num, step_name, step)

    except Exception as err:
        _LOGGER.error("Fatal error during analysis pipeline: %s", err)
        failed_steps.append("FATAL")
        raise

    finally:
        # Whatever happened, let go of what seeding read.
        await coordinator.async_close_seed_source()
        succeeded = total_steps - len(failed_steps)
        final_elapsed_ms = (time.perf_counter() - analysis_start_time) * 1000
        if cancelled:
            # Cancelled mid-run by EVENT_HOMEASSISTANT_STOP. Report the
            # outcome distinctly (the per-step debug logs already record
            # which steps were skipped) and skip both the success log
            # line and the duration write — a fast-skip duration would
            # mask a previously-slow successful cycle in the
            # slow-analysis health check.
            _LOGGER.info(
                "Analysis cancelled mid-run after %.2f ms — shutdown in progress",
                final_elapsed_ms,
            )
        elif failed_steps:
            _LOGGER.warning(
                "Analysis completed: %d/%d steps succeeded (FAILED: %s) in %.2f ms",
                succeeded,
                total_steps,
                ", ".join(failed_steps),
                final_elapsed_ms,
            )
        else:
            # Only persist the duration on a fully successful run — a partial
            # / aborted cycle's duration isn't comparable to the slow-analysis
            # threshold and would let a fast-failing run mask a previously-
            # slow successful one (or vice versa).
            coordinator._last_analysis_duration_ms = final_elapsed_ms  # noqa: SLF001
            _LOGGER.info(
                "Full analysis completed: %d/%d steps succeeded in %.2f ms",
                total_steps,
                total_steps,
                final_elapsed_ms,
            )

    # Reached only when no fatal error occurred — step-level failures should
    # still trigger coordinator backoff via the raised exception.
    if failed_steps:
        raise failed("analysis_steps", steps=", ".join(failed_steps))


async def _run_sensor_health_check(coordinator: AreaOccupancyCoordinator) -> None:
    """Check per-entity sensor health for every area (repairs pipeline)."""
    if not coordinator.integration_config.health_enabled:
        coordinator.sensor_health_repairs.clear()
        for area in coordinator.areas.values():
            area.health_monitor.clear_all_issues()
            for entity in area.entities.entities.values():
                entity.stuck_since = None
        return
    away_entity = coordinator.integration_config.away_mode_entity
    # Know every sensor's rooms before publishing the first finding: an
    # Ignore saved under a later room's legacy repair ID applies everywhere.
    for area in coordinator.areas.values():
        coordinator.sensor_health_repairs.register_area(
            area.config.area_id or area.area_name,
            area.area_name,
            set(area.entities.entity_ids),
        )
    for area in coordinator.areas.values():
        excluded = set()
        if area.sleep_entity_id:
            excluded.add(area.sleep_entity_id)
        issues = area.health_monitor.check_health(
            area.entities.entities,
            excluded_entity_ids=excluded or None,
            away_entity=away_entity,
        )
        if issues:
            _LOGGER.info(
                "Area '%s' has %d sensor health issue(s)",
                area.area_name,
                len(issues),
            )


def _peak_learned_prior(area: Area) -> tuple[float, str] | None:
    """The highest learned prior over the week, and when it occurs.

    Uses ``prior_for``, the same learned prior the live estimate takes for
    each weekly slot. ``None`` until a global prior has been learned.
    """
    prior = area.prior
    if prior.global_prior is None:
        return None
    slots_per_day = 1440 // DEFAULT_SLOT_MINUTES
    peak, day, slot = max(
        (prior.prior_for(d, t), d, t) for d in range(7) for t in range(slots_per_day)
    )
    minutes = slot * DEFAULT_SLOT_MINUTES
    return peak, f"{calendar.day_name[day]} {minutes // 60:02d}:{minutes % 60:02d}"


def warnable_peak_prior(area: Area) -> tuple[float, str] | None:
    """The learned peak to hold against the threshold, where that means anything.

    ``None`` on the room tracker as well: it stands in for the prior, so a
    high one leaves its sensors with just as much to decide (#1117).
    """
    return None if area.room_tracker() is not None else _peak_learned_prior(area)


def recheck_thresholds(coordinator: AreaOccupancyCoordinator) -> None:
    """Settle the threshold repairs as soon as settings are saved (#1117).

    The rest of the pipeline check waits for the hourly analysis.
    """
    if not coordinator.integration_config.health_enabled:
        return
    for area in coordinator.areas.values():
        area.health_monitor.recheck_threshold(
            warnable_peak_prior(area), area.config.threshold
        )


async def _run_shadow_metrics(coordinator: AreaOccupancyCoordinator) -> None:
    """Score each area's probability stream against ground truth (#499).

    The calibration and decision-stability metrics of the rolling ticks in
    ``coordinator.accuracy`` are shadow only: cached for diagnostics, added to
    the daily tallies and logged. The same pass trains learned fusion (#501),
    whose weights do reach the probability while an area's gate is open.
    """
    from .metrics import (  # noqa: PLC0415
        ACCURACY_MIN_CLASS_SECONDS,
        compute_accuracy_metrics,
        tally_by_day,
    )

    now = dt_util.utcnow()
    window_start = now - timedelta(hours=ACCURACY_WINDOW_HOURS)
    for area_name in coordinator.areas:
        buffered = coordinator.accuracy.samples_for(area_name)
        samples = [s for s in buffered if s.timestamp >= window_start]
        if not samples:
            continue
        # Ticks not yet in the daily tallies: those since the last batch
        # ended (it ends on a tick it doesn't score, which starts this one).
        scored_until = coordinator.accuracy.scored_until(area_name)
        unscored = [
            s for s in buffered if scored_until is None or s.timestamp >= scored_until
        ]
        metrics = compute_accuracy_metrics(
            samples, min_class_seconds=ACCURACY_MIN_CLASS_SECONDS
        )
        coordinator.accuracy.set_metrics(area_name, metrics)
        if len(unscored) >= 2:
            coordinator.accuracy.add_tallies(
                area_name,
                tally_by_day(
                    unscored,
                    lambda ts: to_local(ts).date().isoformat(),
                    score_last=False,
                ),
                scored_until=unscored[-1].timestamp,
            )

        coordinator.fusion.train(area_name, window_start)
        _LOGGER.debug(
            "Accuracy (shadow) for area %s: samples=%d ece=%.4f agreement=%.3f "
            "false_on=%s false_off=%s decision_flips=%d truth_flips=%d",
            area_name,
            metrics.sample_count,
            metrics.expected_calibration_error or 0.0,
            metrics.agreement or 0.0,
            f"{metrics.false_on_rate:.3f}"
            if metrics.false_on_rate is not None
            else "n/a",
            f"{metrics.false_off_rate:.3f}"
            if metrics.false_off_rate is not None
            else "n/a",
            metrics.decision_transitions,
            metrics.truth_transitions,
        )

    await coordinator.transitions.async_save()
    await coordinator.accuracy.async_save()
    await coordinator.household.async_save_away_priors()
    await coordinator.ground_truth.async_save()
    await coordinator.door_holds.async_save()
    await coordinator.room_trackers.async_save()
    await coordinator.fusion.async_save()


async def _run_pipeline_health_check(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Check pipeline-scope anomalies after priors + likelihoods have run.

    Reads the area's age from the learned-state Store and the prior +
    likelihood state from in-memory area objects, and feeds the inputs to
    ``HealthMonitor.check_pipeline_health``. The monitor
    merges these with the sensor-scope issues from step 1 and updates the
    HA repair registry in one pass. Extracted from ``run_full_analysis``
    to keep the orchestrator's complexity inside ruff's threshold.
    """
    if not coordinator.integration_config.health_enabled:
        coordinator.sensor_health_repairs.clear()
        for area in coordinator.areas.values():
            area.health_monitor.clear_all_issues()
        return

    now_aware = dt_util.utcnow()
    for area in coordinator.areas.values():
        created_at = coordinator.learned_state.created_at(area.statistics_key)
        area_age_hours: float | None = (
            (now_aware - created_at).total_seconds() / 3600
            if created_at is not None
            else None
        )

        # Denominator: the sensors the likelihood analysis learns. Filtering by
        # ``analysis_error`` alone would miss reclassifications and warm-up.
        # Numerator: among those, the subset whose last attempt landed in
        # a real failure mode (CORRELATION_FAILURE_ERRORS). ``not_analyzed``
        # is treated as not-yet-attempted and excluded from the failure
        # count — so a brand-new area doesn't fire the issue while priors
        # are still warming up.
        learnable = learnable_sensors(area.entities.entities)
        correlatable_ids = {*learnable.binary, *learnable.numeric}
        correlatable_count = len(correlatable_ids)
        failure_count = sum(
            1
            for entity_id in correlatable_ids
            if (entity := area.entities.entities.get(entity_id)) is not None
            and entity.analysis_error in CORRELATION_FAILURE_ERRORS
        )

        last_calculation_at = area.prior.last_calculation_at
        last_prior_calculation_hours_ago: float | None = (
            (now_aware - last_calculation_at).total_seconds() / 3600
            if last_calculation_at is not None
            else None
        )

        _ = area.health_monitor.check_pipeline_health(
            area_age_hours=area_age_hours,
            has_global_prior=area.prior.global_prior is not None,
            last_prior_calculation_hours_ago=last_prior_calculation_hours_ago,
            last_analysis_duration_ms=coordinator.last_analysis_duration_ms,
            correlation_failure_count=failure_count,
            correlatable_entity_count=correlatable_count,
            peak_prior=warnable_peak_prior(area),
            threshold=area.config.threshold,
        )


async def start_prior_analysis(
    coordinator: AreaOccupancyCoordinator,
    area_name: str,
    prior: Prior,
    analysis_period_days: int = DEFAULT_LOOKBACK_DAYS,
) -> None:
    """Compute an area's prior from its hourly statistics (#500, #721).

    Until the statistics are ready (the recorder is still starting) or
    past the warm-up, the area keeps the prior it has: the last one
    computed, restored at startup. ``last_calculation_at`` then stays put,
    so the health check can still flag a prior that never updates.
    """
    area = coordinator.areas.get(area_name)
    if area is None:
        return
    now = dt_util.utcnow()
    try:
        result = await coordinator.prior_statistics.async_priors(
            area_name, area.statistics_key, now, analysis_period_days
        )
    except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
        _LOGGER.warning(
            "Could not read the prior statistics for area %s; keeping its "
            "last prior: %s",
            area_name,
            err,
        )
        coordinator.analysis.problems.append(f"the prior statistics for {area_name}")
        return
    if result is None:
        return
    if result.global_prior is None:
        _LOGGER.debug(
            "Prior for area %s deferred: %.1fh observed (warm-up %dh)",
            area_name,
            result.observed_seconds / 3600,
            PRIOR_WARMUP_MIN_SPAN_HOURS,
        )
        return
    prior.apply_statistics(result.global_prior, result.time_priors, result.data_points)
    _LOGGER.debug(
        "Prior for area %s from statistics: %.4f", area_name, result.global_prior
    )


async def _recalculate_zone_priors(
    coordinator: AreaOccupancyCoordinator, days: int = DEFAULT_LOOKBACK_DAYS
) -> None:
    """Refresh the empirical priors of "All Areas" and every floor (#557).

    From each zone's own statistics (anyone in the zone, while every member
    is watched), with the rooms' arithmetic. Runs after the rooms' own
    priors. A zone whose statistics aren't ready (the recorder isn't up)
    keeps its previous values; one with too little observed time for a
    prior goes back to the max-of-rooms fallback. A failure never fails the step.
    """
    now = dt_util.utcnow()
    for key, (zone, names) in coordinator.zones.members().items():
        try:
            result = await coordinator.zone_statistics.async_priors(
                key, coordinator.zones.statistics_key(key), now, days
            )
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.warning("Zone prior calculation failed for %s: %s", names, err)
            coordinator.analysis.problems.append(f"the statistics for {zone.name}")
            continue
        if result is None:
            continue
        zone.empirical = (
            ZonePriors(
                global_prior=result.global_prior,
                time_priors=result.time_priors,
                data_points=result.data_points,
                computed_at=now,
            )
            if result.global_prior is not None
            else None
        )
