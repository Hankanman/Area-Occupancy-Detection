"""Analysis classes for Area Occupancy Detection."""

from __future__ import annotations

import calendar
from collections.abc import Coroutine, Sequence
from datetime import date, datetime, timedelta
import logging
import time
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from ..const import (
    ACCURACY_WINDOW_HOURS,
    DEFAULT_LOOKBACK_DAYS,
    MAX_PRIOR,
    MIN_PRIOR,
    PRIOR_WARMUP_MIN_SPAN_HOURS,
    TIME_PRIOR_MAX_BOUND,
    TIME_PRIOR_MIN_BOUND,
)
from ..db.correlation import (
    CORRELATION_FAILURE_ERRORS,
    get_correlatable_entities_by_area,
)
from ..db.queries import (
    get_area_created_at,
    get_occupied_intervals_cache_age_hours,
    is_occupied_intervals_cache_valid,
)
from ..db.utils import (
    intersect_intervals,
    merge_overlapping_intervals,
    merge_with_tolerance,
    subtract_intervals,
)
from ..time_utils import ensure_utc_datetime, to_local, to_utc
from ..utils import format_area_names
from .entity import entity_signature, ground_truth_signature
from .entity_type import BINARY_INPUT_TYPES, NUMERIC_INPUT_TYPES
from .occupancy_statistics import half_hour_offsets
from .online_prior import OnlinePriorEstimator, is_stale
from .prior import DEFAULT_SLOT_MINUTES, Prior
from .types import ZonePriors

if TYPE_CHECKING:
    from ..area.area import Area
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


async def run_full_analysis(
    coordinator: AreaOccupancyCoordinator, _now: datetime | None = None
) -> None:
    """Run the full analysis chain for all areas.

    This function orchestrates the complete 14-step analysis process:
    1. Sync states from recorder
    2. Database health check and pruning
    3. Sensor health check (per-entity anomalies → repair issues)
    4. Populate occupied intervals cache
    5. Run interval aggregation
    6. Run numeric aggregation
    7. Recalculate priors for all areas
    8. Run correlation analysis
    9. Transition learning (adjacent-areas Phase 3: count chain
       observations into ``AreaTransitions`` for the Bayesian boost
       and decay modifier)
    10. Shadow metrics (no feedback into behavior): trust-score
        calibration + decision stability vs ground truth (#499), and
        the online-prior diff vs the DB-computed prior (#500)
    11. Pipeline health check (per-area calc anomalies → repair issues)
    12. Save data (preserve decay state before refresh)
    13. Refresh coordinator
    14. Save data (persist all changes)

    Args:
        coordinator: The coordinator instance containing areas and database
        _now: Optional timestamp for the analysis run (used by timer)
    """
    from ..db.correlation import run_correlation_analysis  # noqa: PLC0415

    if _now is None:
        _now = dt_util.utcnow()

    analysis_start_time = time.perf_counter()
    failed_steps: list[str] = []
    cancelled = False
    total_steps = 14

    async def _run_step(
        step_num: int, step_name: str, coro: Coroutine[Any, Any, object]
    ) -> None:
        """Run a single analysis step with timing and error tracking."""
        nonlocal cancelled
        # Skip remaining steps once HA has signalled shutdown — the inner
        # awaitable would still create the coroutine object so we close it
        # to avoid a "coroutine was never awaited" warning. We don't append
        # to ``failed_steps`` because a clean cancellation isn't a failure
        # the caller should back off on, but we *do* set ``cancelled`` so
        # the summary path can suppress the misleading "12/12 succeeded"
        # log line and skip writing ``_last_analysis_duration_ms`` (which
        # otherwise pollutes the slow-analysis health threshold with a
        # near-zero fast-skip duration).
        if coordinator.stop_requested:
            cancelled = True
            coro.close()
            _LOGGER.debug(
                "Step %d: %s skipped — shutdown in progress", step_num, step_name
            )
            return
        start = time.perf_counter()
        try:
            await coro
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

    async def _sync_states() -> None:
        await coordinator.db.sync_states()

    async def _recalculate_priors() -> None:
        await coordinator.async_refresh_away_spans()
        await coordinator.async_prepare_prior_statistics()
        for area in coordinator.areas.values():
            await area.run_prior_analysis()
        await _recalculate_zone_priors(coordinator)

    async def _run_correlations() -> None:
        await run_correlation_analysis(coordinator)
        await coordinator.async_refresh_correlations()
        await coordinator.async_apply_sensor_statistics()

    async def _pipeline_health_check() -> None:
        await _run_pipeline_health_check(coordinator)

    async def _save_data() -> None:
        await coordinator.hass.async_add_executor_job(coordinator.db.save_data)

    async def _refresh() -> None:
        # The refresh path reads adjacency data from memory. Reload it first
        # so it reflects everything this cycle wrote: learned transitions,
        # relationships re-synced by the save, and any DB recovery.
        try:
            await coordinator.async_load_adjacency_snapshot()
        finally:
            await coordinator.async_refresh()

    try:
        await _run_step(1, "sync_states", _sync_states())
        await _run_step(
            2, "health_check_and_prune", _run_health_check_and_prune(coordinator)
        )
        await _run_step(3, "sensor_health_check", _run_sensor_health_check(coordinator))
        await _run_step(
            4,
            "populate_occupied_intervals_cache",
            ensure_occupied_intervals_cache(coordinator),
        )
        await _run_step(
            5, "interval_aggregation", run_interval_aggregation(coordinator, _now)
        )
        await _run_step(
            6, "numeric_aggregation", run_numeric_aggregation(coordinator, _now)
        )
        await _run_step(7, "recalculate_priors", _recalculate_priors())
        await _run_step(8, "correlation_analysis", _run_correlations())
        await _run_step(9, "transition_learning", _run_transition_learning(coordinator))
        await _run_step(10, "shadow_metrics", _run_shadow_metrics(coordinator))
        await _run_step(11, "pipeline_health_check", _pipeline_health_check())
        await _run_step(12, "save_data_before_refresh", _save_data())
        await _run_step(13, "refresh_coordinator", _refresh())
        await _run_step(14, "save_data_after_refresh", _save_data())

    except Exception as err:
        _LOGGER.error("Fatal error during analysis pipeline: %s", err)
        failed_steps.append("FATAL")
        raise

    finally:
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
        raise HomeAssistantError(
            f"Analysis pipeline had {len(failed_steps)} failed step(s): "
            f"{', '.join(failed_steps)}"
        )


async def _run_health_check_and_prune(coordinator: AreaOccupancyCoordinator) -> None:
    """Run the periodic DB health check and prune old intervals."""
    # One-time heal of rows stored before #576 (a no-op once it has run),
    # before anything downstream reads interval durations.
    await coordinator.hass.async_add_executor_job(
        coordinator.db.coalesce_stored_intervals
    )
    health_ok = await coordinator.hass.async_add_executor_job(
        coordinator.db.periodic_health_check
    )
    if not health_ok:
        _LOGGER.warning(
            "Database health check found issues for areas: %s",
            format_area_names(coordinator),
        )
    await coordinator.hass.async_add_executor_job(coordinator.db.prune_old_intervals)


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
        if area.wasp_entity_id:
            excluded.add(area.wasp_entity_id)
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


async def _run_transition_learning(coordinator: AreaOccupancyCoordinator) -> None:
    """Record adjacent-area transition observations (Phase 3 learning)."""
    # Lazy import — db.transitions only matters when adjacency is in use.
    from ..db.transitions import record_transitions_for_entry  # noqa: PLC0415

    if coordinator.config_entry is None:
        return
    await coordinator.hass.async_add_executor_job(
        record_transitions_for_entry,
        coordinator.db,
        coordinator.config_entry.entry_id,
    )
    await coordinator.async_seed_transitions()


def _db_occupied_seconds(
    coordinator: AreaOccupancyCoordinator, area_name: str, day: str
) -> tuple[float, float]:
    """Return the DB's occupied seconds within a local day, and its length."""
    start = to_utc(dt_util.start_of_local_day(date.fromisoformat(day)))
    end = to_utc(
        dt_util.start_of_local_day(date.fromisoformat(day) + timedelta(days=1))
    )
    intervals = coordinator.db.get_occupied_intervals(
        area_name=area_name, start_time=start
    )
    occupied = intersect_intervals(
        merge_overlapping_intervals(
            [(ensure_utc_datetime(a), ensure_utc_datetime(b)) for a, b in intervals]
        ),
        [(start, end)],
    )
    return (
        sum((b - a).total_seconds() for a, b in occupied),
        (end - start).total_seconds(),
    )


async def _compare_online_days(
    coordinator: AreaOccupancyCoordinator,
    area_name: str,
    estimator: OnlinePriorEstimator,
    now: datetime,
) -> None:
    """Compare each completed day's live occupied time with the DB's."""
    for day in estimator.days_to_compare(now):
        db_seconds, day_seconds = await coordinator.hass.async_add_executor_job(
            _db_occupied_seconds, coordinator, area_name, day
        )
        entry = estimator.record_day(day, db_seconds, day_seconds)
        _LOGGER.debug(
            "Online prior (shadow) for area %s, %s: online=%ds db=%ds "
            "diff=%+.4f partial=%s",
            area_name,
            day,
            entry["online_seconds"],
            entry["db_seconds"],
            entry["diff"],
            entry["partial"],
        )


async def _run_shadow_metrics(coordinator: AreaOccupancyCoordinator) -> None:
    """Score each area's probability stream against ground truth (#499).

    Shadow mode: computes calibration + decision-stability metrics from
    the coordinator's rolling tick buffer and the motion-confirmed
    occupied intervals, caches them for diagnostics, and logs a summary.
    Nothing feeds back into probability, thresholds, or decay.
    """
    # Lazy import mirrors the transition-learning step's pattern.
    from .metrics import (  # noqa: PLC0415
        ACCURACY_MIN_CLASS_SECONDS,
        compute_accuracy_metrics,
        tally_by_day,
    )

    now = dt_util.utcnow()
    window_start = now - timedelta(hours=ACCURACY_WINDOW_HOURS)
    for area_name in coordinator.areas:
        buffered = coordinator.accuracy_samples_for(area_name)
        samples = [s for s in buffered if s.timestamp >= window_start]
        if not samples:
            continue
        # Ticks not yet in the daily tallies: those since the last batch
        # ended (it ends on a tick it doesn't score, which starts this one).
        scored_until = coordinator.accuracy_scored_until(area_name)
        unscored = [
            s for s in buffered if scored_until is None or s.timestamp >= scored_until
        ]
        since = min(window_start, unscored[0].timestamp) if unscored else window_start
        intervals = await coordinator.hass.async_add_executor_job(
            lambda name=area_name, since=since: coordinator.db.get_occupied_intervals(
                area_name=name, start_time=since
            )
        )
        metrics = compute_accuracy_metrics(
            samples, intervals, min_class_seconds=ACCURACY_MIN_CLASS_SECONDS
        )
        coordinator.set_accuracy_metrics(area_name, metrics)
        if len(unscored) >= 2:
            coordinator.add_accuracy_tallies(
                area_name,
                tally_by_day(
                    unscored,
                    intervals,
                    lambda ts: to_local(ts).date().isoformat(),
                    score_last=False,
                ),
                scored_until=unscored[-1].timestamp,
            )

        # Learned-fusion shadow update (#501): one gradient pass over the
        # same window's fusion ticks against the SAME ground-truth
        # intervals the metrics above scored with. Weight defaults (the
        # L2 anchors / cold-start values) are the live pipeline's current
        # effective weights.
        learner = coordinator.fusion_learner_for(area_name)
        if learner is not None:
            dropped = learner.sync_entities(
                {
                    entity_id: entity_signature(entity)
                    for entity_id, entity in coordinator.areas[
                        area_name
                    ].entities.entities.items()
                }
            )
            if dropped:
                _LOGGER.debug(
                    "Fusion (shadow) for area %s: forgot %s", area_name, dropped
                )
        fusion_ticks = [
            t
            for t in coordinator.fusion_ticks_for(area_name)
            if t.timestamp >= window_start
        ]
        if fusion_ticks:
            area = coordinator.areas[area_name]
            defaults = {
                entity_id: getattr(entity, "effective_weight", entity.weight)
                for entity_id, entity in area.entities.entities.items()
            }
            learner = coordinator.ensure_fusion_learner(area_name)
            # Score first, so each tick is predicted by weights that have
            # not trained on it yet.
            learner.score(fusion_ticks, intervals, defaults, area.config.threshold)
            consumed = learner.update(fusion_ticks, intervals, defaults)
            _LOGGER.debug(
                "Fusion (shadow) for area %s: consumed=%d total_samples=%d "
                "tracked_entities=%d",
                area_name,
                consumed,
                learner.state.samples,
                len(learner.state.weights),
            )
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

    # Online-prior shadow diff (#500): compare the incremental estimator
    # against the DB-computed prior that step 7 just recalculated, fold
    # the result into the persisted daily divergence history (what makes
    # the issue's "30 days within tolerance" gate measurable), and do the
    # same per weekly slot where both sides have data. A persistent,
    # growing divergence means a bug in one of them.
    for area_name, area in coordinator.areas.items():
        estimator = coordinator.online_prior_for(area_name)
        if estimator is None:
            continue
        # Statistics gathered under another sensor set (or before a DB
        # reset) would never line up with the DB again: start them over.
        signature = ground_truth_signature(
            area.entities.entities, area.config.sensors.motion_timeout
        )
        db_first_seen = None
        if estimator.state.config_signature is None:
            db_first_seen = await coordinator.hass.async_add_executor_job(
                coordinator.db.get_first_interval_timestamp, area_name
            )
        if is_stale(estimator.state, signature, db_first_seen):
            _LOGGER.info(
                "Online prior (shadow) for area %s restarted: its sensors or "
                "history changed since it began",
                area_name,
            )
            coordinator.reset_online_prior(area_name, signature)
            continue
        estimator.state.config_signature = signature
        await _compare_online_days(coordinator, area_name, estimator, now)
        online = estimator.prior(now)
        if online is None:
            continue
        stored = area.prior.database_global_prior
        if stored is None:
            stored = area.prior.global_prior
        if stored is None:
            _LOGGER.debug(
                "Online prior (shadow) for area %s: online=%.4f db=<not yet "
                "calculated> observed_days=%.2f",
                area_name,
                online,
                estimator.observed_days(now),
            )
            continue

        # Per-slot comparison against the DB time priors. Reads the
        # in-memory cache directly (never a public accessor that could
        # fall through to a DB load — this runs on the event loop). Skips
        # entirely when the cache isn't warm; skips slots the online
        # estimator hasn't observed past its floor; and, when the
        # points map exists, skips slots the DB side never learned
        # (their cache value is a fill, not an observation).
        bucket_diff: float | None = None
        buckets_compared = 0
        db_slots = area.prior.database_time_priors
        db_points = area.prior.database_time_prior_points
        if db_slots:
            diffs: list[float] = []
            for (day_of_week, time_slot), db_value in db_slots.items():
                if db_points is not None and not db_points.get(
                    (day_of_week, time_slot)
                ):
                    continue
                online_slot = estimator.time_prior(day_of_week * 24 + time_slot)
                if online_slot is None:
                    continue
                diffs.append(abs(online_slot - db_value))
            if diffs:
                buckets_compared = len(diffs)
                bucket_diff = sum(diffs) / buckets_compared

        estimator.record_divergence(
            now=now,
            scalar_diff=online - stored,
            bucket_diff=bucket_diff,
            buckets_compared=buckets_compared,
        )
        _LOGGER.debug(
            "Online prior (shadow) for area %s: online=%.4f db=%.4f diff=%+.4f "
            "bucket_diff=%s buckets=%d observed_days=%.2f",
            area_name,
            online,
            stored,
            online - stored,
            f"{bucket_diff:.4f}" if bucket_diff is not None else "n/a",
            buckets_compared,
            estimator.observed_days(now),
        )
    # Shadow likelihoods (#603): compare with what the database taught each
    # sensor, and fold the day's worst gap into the switch-over streak.
    today = to_local(now).date().isoformat()
    for area_name, area in coordinator.areas.items():
        shadow = coordinator.likelihood_shadow_for(area_name)
        if shadow is None:
            continue
        shadow.forget_others(set(area.entities.entities))
        result = shadow.compare(
            coordinator.database_likelihoods.get(area_name) or db_likelihoods(area)
        )
        shadow.record_divergence(today, result["max_diff"])
    transitions = coordinator.transition_shadow
    transitions.record_divergence(
        today, transitions.compare(coordinator.db_transition_counts())["max_diff"]
    )
    await coordinator.async_save_transition_shadow()
    await coordinator.async_save_likelihood_shadow()
    await coordinator.async_save_online_priors()
    await coordinator.async_save_accuracy_history()
    await coordinator.async_save_away_shadow()
    await coordinator.async_save_ground_truth()
    await coordinator.async_save_door_holds()
    await coordinator.async_save_continuity()
    await coordinator.async_save_shower_shadow()
    await coordinator.async_save_fusion_state()


async def _run_pipeline_health_check(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Check pipeline-scope anomalies after priors + correlation have run.

    Reads area age and cache age from the DB (executor-offloaded), reads
    the prior + correlation state from in-memory area objects, and feeds
    the inputs to ``HealthMonitor.check_pipeline_health``. The monitor
    merges these with the sensor-scope issues from step 3 and updates the
    HA repair registry in one pass. Extracted from ``run_full_analysis``
    to keep the orchestrator's complexity inside ruff's threshold.
    """
    if not coordinator.integration_config.health_enabled:
        coordinator.sensor_health_repairs.clear()
        for area in coordinator.areas.values():
            area.health_monitor.clear_all_issues()
        return

    now_aware = dt_util.utcnow()
    # Canonical correlatable set per area — defined by the same helper
    # the correlation runner uses, so the denominator matches what the
    # pipeline actually attempts. Filtering by ``analysis_error`` alone
    # would miss reclassifications and warm-up state.
    correlatable_by_area = get_correlatable_entities_by_area(coordinator)

    for area in coordinator.areas.values():
        try:
            created_at = await coordinator.hass.async_add_executor_job(
                get_area_created_at, coordinator.db, area.area_name
            )
            cache_age_hours = await coordinator.hass.async_add_executor_job(
                get_occupied_intervals_cache_age_hours,
                coordinator.db,
                area.area_name,
            )
        except (ValueError, TypeError, RuntimeError, OSError) as err:
            _LOGGER.debug(
                "Pipeline health: failed to read DB state for area '%s': %s",
                area.area_name,
                err,
                exc_info=True,
            )
            continue

        area_age_hours: float | None = (
            (now_aware - created_at).total_seconds() / 3600
            if created_at is not None
            else None
        )

        # Denominator: entities that the correlation runner would attempt.
        # Numerator: among those, the subset whose last attempt landed in
        # a real failure mode (CORRELATION_FAILURE_ERRORS). ``not_analyzed``
        # is treated as not-yet-attempted and excluded from the failure
        # count — so a brand-new area doesn't fire the issue while priors
        # are still warming up.
        correlatable_ids = correlatable_by_area.get(area.area_name, {})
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

        area.health_monitor.check_pipeline_health(
            area_age_hours=area_age_hours,
            has_global_prior=area.prior.global_prior is not None,
            last_prior_calculation_hours_ago=last_prior_calculation_hours_ago,
            cache_age_hours=cache_age_hours,
            last_analysis_duration_ms=coordinator.last_analysis_duration_ms,
            correlation_failure_count=failure_count,
            correlatable_entity_count=correlatable_count,
            peak_prior=_peak_learned_prior(area),
            threshold=area.config.threshold,
        )


async def start_prior_analysis(
    coordinator: AreaOccupancyCoordinator,
    area_name: str,
    prior: Prior,
    analysis_period_days: int = DEFAULT_LOOKBACK_DAYS,
) -> None:
    """Start prior analysis for an area (wrapper for PriorAnalyzer)."""
    calculated_before = prior.last_calculation_at
    try:
        analyzer = PriorAnalyzer(coordinator, area_name)
        await coordinator.hass.async_add_executor_job(
            analyzer.calculate_and_update_prior, analysis_period_days
        )
    except (ValueError, TypeError, RuntimeError) as e:
        _LOGGER.error("Error during prior analysis for area %s: %s", area_name, e)

    # Publish the time priors this run saved. Refreshes keep using the
    # previous snapshot until this completes; time_prior never reads SQLite.
    # When the database deferred, the live global prior may be the
    # statistics', so unlearned slots are filled from the database's own.
    global_calculated = prior.last_calculation_at != calculated_before
    loaded = await coordinator.hass.async_add_executor_job(
        prior.load_time_priors,
        None if global_calculated else prior.database_global_prior,
    )
    prior.remember_database_priors(
        global_calculated=global_calculated, slots_loaded=loaded is not None
    )

    # The same priors from the hourly statistics (#500), which take over
    # once they're seeded and past the warm-up. The database's values stay
    # in use otherwise, and in diagnostics for comparison.
    if not await _apply_statistics_prior(
        coordinator, area_name, prior, analysis_period_days
    ):
        prior.restore_database_priors()


async def _apply_statistics_prior(
    coordinator: AreaOccupancyCoordinator,
    area_name: str,
    prior: Prior,
    analysis_period_days: int,
) -> bool:
    """Put the statistics' priors in use, if they're ready (#500).

    Returns:
        Whether the statistics' priors are now in use.
    """
    area = coordinator.areas.get(area_name)
    if area is None:
        return False
    now = dt_util.utcnow()
    try:
        result = await coordinator.prior_statistics.async_priors(
            area_name, area.statistics_key, now, analysis_period_days
        )
    except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
        _LOGGER.warning(
            "Could not read the prior statistics for area %s; using the "
            "database's prior: %s",
            area_name,
            err,
        )
        return False
    if result is None or result.global_prior is None:
        return False
    # Half-hours can't be split between two local hours, so where the clock
    # is offset by a quarter-hour (Nepal, the Chatham Islands) the weekly
    # slots stay the database's; the global prior doesn't depend on them.
    prior.apply_statistics(
        result.global_prior,
        result.time_priors if half_hour_offsets(now) else None,
        result.data_points,
    )
    _LOGGER.debug(
        "Prior for area %s from statistics: %.4f (database: %s)",
        area_name,
        result.global_prior,
        f"{prior.database_global_prior:.4f}"
        if prior.database_global_prior is not None
        else "none",
    )
    return True


def db_likelihoods(area: Area) -> dict[str, dict[str, float]]:
    """What the database-driven analysis has taught each sensor (#603).

    Binary sensors: ``p_true``/``p_false`` once analysed without error.
    Numeric sensors: the Gaussian means and deviations and the Pearson
    coefficient. The baseline the shadow likelihoods are compared against.
    """
    values: dict[str, dict[str, float]] = {}
    for entity_id, entity in area.entities.entities.items():
        input_type = entity.type.input_type
        if input_type in BINARY_INPUT_TYPES:
            if entity.analysis_error is None:
                values[entity_id] = {
                    "p_true": entity.prob_given_true,
                    "p_false": entity.prob_given_false,
                }
        elif input_type in NUMERIC_INPUT_TYPES:
            params = entity.learned_gaussian_params
            coefficient = entity.correlation_coefficient
            if params is not None and coefficient is not None:
                values[entity_id] = {
                    "mean_occupied": params.mean_occupied,
                    "std_occupied": params.std_occupied,
                    "mean_unoccupied": params.mean_unoccupied,
                    "std_unoccupied": params.std_unoccupied,
                    "correlation": coefficient,
                }
    return values


def observed_coverage(
    observed: list[tuple[datetime, datetime]],
    occupied: list[tuple[datetime, datetime]],
    period_start: datetime,
    period_end: datetime,
    excluded: Sequence[tuple[datetime, datetime]] = (),
) -> tuple[list[tuple[datetime, datetime]], list[tuple[datetime, datetime]]]:
    """The time a prior should learn from, and the occupied part of it (#574).

    Observed time is when a motion sensor had a recorded state, plus any
    occupied time (seen occupied is seen). Within the period, ``excluded``
    spans (the household marked away, #584) are removed from both: that
    time says nothing about the at-home pattern.

    Args:
        observed: Merged spans when the area's motion sensors reported.
        occupied: Occupied spans.
        period_start: Start of the learning window.
        period_end: End of the learning window.
        excluded: Spans to leave out entirely.

    Returns:
        ``(coverage, occupied_in_coverage)``, both merged and clipped.
    """
    start = ensure_utc_datetime(period_start)
    end = ensure_utc_datetime(period_end)

    def clip(spans: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
        return [
            (max(ensure_utc_datetime(s), start), min(ensure_utc_datetime(e), end))
            for s, e in spans
            if ensure_utc_datetime(e) > start and ensure_utc_datetime(s) < end
        ]

    removed = merge_with_tolerance(clip(list(excluded)), timedelta(0))
    occupied_c = merge_with_tolerance(clip(occupied), timedelta(0))
    coverage = merge_with_tolerance(clip(observed) + occupied_c, timedelta(0))
    return (
        subtract_intervals(coverage, removed),
        subtract_intervals(occupied_c, removed),
    )


def _total_seconds(spans: list[tuple[datetime, datetime]]) -> float:
    return sum((end - start).total_seconds() for start, end in spans)


def _slot_seconds(
    intervals: list[tuple[datetime, datetime]],
    start_utc: datetime,
    end_utc: datetime,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], set[tuple[int, int]]]]:
    """Seconds each weekly slot spends inside ``intervals``, and its weeks.

    Slots are local wall-clock hours; overlap arithmetic is in UTC so DST
    fall-back (a repeated local hour) is walked correctly.
    """
    seconds: dict[tuple[int, int], float] = {}
    weeks: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for start, end in intervals:
        start_c = max(to_utc(start), start_utc)
        end_c = min(to_utc(end), end_utc)
        current_utc = start_c
        while current_utc < end_c:
            current_local = to_local(current_utc)
            fold = getattr(current_local, "fold", 0)
            slot_start_local = current_local.replace(
                minute=0, second=0, microsecond=0, fold=fold
            )
            slot_end_utc = to_utc(slot_start_local + timedelta(hours=1))
            slot_start_utc = to_utc(slot_start_local)
            if slot_end_utc <= slot_start_utc:
                break
            overlap = (
                min(end_c, slot_end_utc) - max(current_utc, slot_start_utc)
            ).total_seconds()
            if overlap > 0:
                key = (slot_start_local.weekday(), slot_start_local.hour)
                seconds[key] = seconds.get(key, 0.0) + overlap
                year, week_number, _ = slot_start_local.isocalendar()
                weeks.setdefault(key, set()).add((year, week_number))
            current_utc = slot_end_utc
    return seconds, weeks


def compute_slot_priors(
    occupied_intervals: list[tuple[datetime, datetime]],
    period_start: datetime,
    period_end: datetime,
    observed: list[tuple[datetime, datetime]] | None = None,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
    """Time priors for all 168 weekly slots from occupied intervals.

    Pure: shared by every room (``PriorAnalyzer.calculate_time_priors``)
    and by the aggregate zones, which pass the union of their rooms'
    intervals (#557), so both follow exactly the same slot arithmetic,
    local-time bucketing and bounds.

    Args:
        occupied_intervals: ``(start, end)`` occupied periods, merged.
        period_start: Start of the data period.
        period_end: End of the data period.
        observed: The time that was actually observed (#574). A slot's
            denominator is its observed time, so an hour when every
            ground-truth sensor was offline (or the household was away)
            counts neither as occupied nor as empty. ``None`` treats the
            whole period as observed.

    Returns:
        ``(time_priors, data_points)``: slot to bounded prior, and slot to
        the number of distinct weeks observed.
    """
    period_start_utc = to_utc(period_start)
    period_end_utc = to_utc(period_end)
    # Completed hours only. The hour in progress is the live present, not
    # history: counting it let an hour of occupancy (real or a stuck
    # sensor) rewrite its own slot's prior at the :57 analysis, and the
    # prior dropped back when the slot rolled over on the hour.
    end_local = to_local(period_end_utc)
    hour_start_utc = to_utc(end_local.replace(minute=0, second=0, microsecond=0))
    period_end_utc = min(period_end_utc, hour_start_utc)

    # Denominators: every slot the period (or its observed part) covered.
    # A covered slot with zero occupancy is a real learned observation
    # ("empty on Tuesdays at 04:00") and must be stored, not left unwritten
    # to read back as a neutral-high default.
    denominator_intervals = (
        [(period_start_utc, period_end_utc)] if observed is None else observed
    )
    slot_total_seconds, slot_weeks = _slot_seconds(
        denominator_intervals, period_start_utc, period_end_utc
    )
    slot_occupied_seconds, _ = _slot_seconds(
        occupied_intervals, period_start_utc, period_end_utc
    )

    time_priors: dict[tuple[int, int], float] = {}
    data_points: dict[tuple[int, int], int] = {}
    for slot_key, total_slot_seconds in slot_total_seconds.items():
        if total_slot_seconds <= 0:
            continue
        occupied_seconds = min(
            slot_occupied_seconds.get(slot_key, 0.0), total_slot_seconds
        )
        prior_value = occupied_seconds / total_slot_seconds
        prior_value = max(TIME_PRIOR_MIN_BOUND, min(TIME_PRIOR_MAX_BOUND, prior_value))
        time_priors[slot_key] = prior_value
        data_points[slot_key] = len(slot_weeks.get(slot_key, set()))

    return time_priors, data_points


def compute_zone_priors(
    member_intervals: list[list[tuple[datetime, datetime]]],
    period_start: datetime,
    period_end: datetime,
    member_observed: list[list[tuple[datetime, datetime]]] | None = None,
    excluded: Sequence[tuple[datetime, datetime]] = (),
) -> ZonePriors | None:
    """Priors for an aggregate zone from the union of its rooms' intervals.

    "Anyone in the zone" is occupied whenever any member room is, so the
    union of their occupied intervals is the zone's own occupied history,
    and it gets exactly the room arithmetic: global prior over the window,
    time priors per weekly slot (#557).

    Args:
        member_intervals: Each member room's occupied intervals.
        period_start: Start of the observation window.
        period_end: End of the observation window.
        member_observed: Each member room's observed spans (#574). ``None``
            treats the whole window as observed.
        excluded: Spans to leave out (household away, #584).

    Returns:
        The zone priors, or None when the window (or its observed part) is
        shorter than the prior warm-up span.
    """
    period_start = ensure_utc_datetime(period_start)
    period_end = ensure_utc_datetime(period_end)
    span = (period_end - period_start).total_seconds()
    if span < PRIOR_WARMUP_MIN_SPAN_HOURS * 3600:
        return None
    clamped = [
        (
            max(ensure_utc_datetime(start), period_start),
            min(ensure_utc_datetime(end), period_end),
        )
        for intervals in member_intervals
        for start, end in intervals
    ]
    union = merge_overlapping_intervals([(s, e) for s, e in clamped if s < e])
    observed: list[tuple[datetime, datetime]] | None = None
    if member_observed is not None:
        # "Nobody in the zone" is only observed while every room is (#574);
        # time any room was occupied is observed for the zone regardless.
        shared = [(period_start, period_end)]
        for spans in member_observed:
            shared = intersect_intervals(shared, merge_overlapping_intervals(spans))
        observed, union = observed_coverage(
            shared, union, period_start, period_end, excluded
        )
        span = _total_seconds(observed)
        if span < PRIOR_WARMUP_MIN_SPAN_HOURS * 3600:
            return None
    occupied = _total_seconds(union)
    time_priors, data_points = compute_slot_priors(
        union, period_start, period_end, observed=observed
    )
    return ZonePriors(
        global_prior=max(MIN_PRIOR, min(MAX_PRIOR, occupied / span)),
        time_priors=time_priors,
        data_points=data_points,
        computed_at=period_end,
    )


def calculate_zone_priors_for(
    coordinator: AreaOccupancyCoordinator,
    area_names: list[str],
    days: int = DEFAULT_LOOKBACK_DAYS,
) -> ZonePriors | None:
    """Read the members' intervals and compute zone priors (executor only).

    The observation window follows the room rule (#520): from the later of
    the lookback start and the earliest data point among the members.

    Args:
        coordinator: The coordinator, for its database.
        area_names: The zone's member area names.
        days: Lookback window in days.

    Returns:
        The zone priors, or None without members, data or enough history.
    """
    db = coordinator.db
    firsts = [
        ensure_utc_datetime(first)
        for name in area_names
        if (first := db.get_first_interval_timestamp(name)) is not None
    ]
    if not firsts:
        return None
    now = ensure_utc_datetime(dt_util.utcnow())
    period_start = max(now - timedelta(days=days), min(firsts))
    member_intervals = [
        db.get_occupied_intervals(area_name=name, start_time=period_start)
        for name in area_names
    ]
    member_observed = [
        db.get_observed_intervals(name, start_time=period_start) for name in area_names
    ]
    return compute_zone_priors(
        member_intervals,
        period_start,
        now,
        member_observed=member_observed,
        excluded=coordinator.away_spans,
    )


async def _recalculate_zone_priors(coordinator: AreaOccupancyCoordinator) -> None:
    """Refresh the empirical priors of "All Areas" and every floor (#557).

    Runs at the end of step 7, after the rooms' own priors. A failure for
    one zone is logged and leaves that zone on its previous values (or the
    max-of-rooms fallback); it never fails the step.
    """
    zones = [coordinator.get_all_areas(), *coordinator.get_floor_aggregators().values()]
    for zone in zones:
        names = [area.area_name for area in zone.areas()]
        if not names:
            continue
        try:
            zone.empirical = await coordinator.hass.async_add_executor_job(
                calculate_zone_priors_for, coordinator, names
            )
        except (SQLAlchemyError, ValueError, TypeError, RuntimeError, OSError) as err:
            _LOGGER.warning("Zone prior calculation failed for %s: %s", names, err)


class PriorAnalyzer:
    """Analyzes historical data to calculate prior probabilities."""

    def __init__(self, coordinator: AreaOccupancyCoordinator, area_name: str) -> None:
        """Initialize the analyzer."""
        self.coordinator = coordinator
        self.area_name = area_name
        self.hass = coordinator.hass
        self.db = coordinator.db
        if area_name not in coordinator.areas:
            raise ValueError(f"Area '{area_name}' not found")
        self.area = coordinator.areas[area_name]
        self.config = self.area.config

    def get_occupied_intervals(
        self,
        days: int = DEFAULT_LOOKBACK_DAYS,
    ) -> list[tuple[datetime, datetime]]:
        """Get intervals where the area was occupied based on motion sensors only.

        Occupied intervals are determined exclusively by motion sensors to ensure
        consistent ground truth for prior calculations.
        """
        # Calculate time range
        end_time = dt_util.utcnow()
        start_time = end_time - timedelta(days=days)

        # Get occupied intervals from database (motion sensors only)
        # The query automatically includes all motion sensors for the area
        return self.db.get_occupied_intervals(
            area_name=self.area_name,
            start_time=start_time,
        )

    def calculate_and_update_prior(self, days: int = DEFAULT_LOOKBACK_DAYS) -> None:
        """Calculate and update the prior probability for the area.

        Fixes two related bugs from issue #520:

        - Bug A (silent freeze): if this area's current motion/sleep/media
          sensors have *no* interval data at all (e.g. right after a sensor
          swap wiped the old sensor's history, or a brand-new area before
          the recorder sync has run), the old code silently no-op'd at
          DEBUG level and left ``global_prior`` at whatever it last was —
          forever, since nothing else flags a prior that's stopped
          updating. This now logs at WARNING and (via
          ``Prior.last_calculation_at`` staying unset) makes the
          staleness detectable by
          ``HealthMonitor._check_insufficient_priors``.
        - Bug B (0.99 clamp): the observation-window denominator used to be
          "now minus the first *occupied* interval's start", so a single
          occupied interval minutes after a reset/swap computed
          occupied/elapsed ~= 1.0 and clamped straight to ``MAX_PRIOR``
          every time. The denominator basis is now "now minus the later of
          the configured lookback start and the earliest data point we
          have for the current sensor configuration" (any state, not just
          occupied), with an explicit minimum-span warm-up guard below
          which the calculation is deferred entirely rather than trusted.
        """
        _LOGGER.debug(
            "Starting prior analysis for area %s (lookback: %d days)",
            self.area_name,
            days,
        )

        try:
            # 1. Ground-truth data check. Looks at *any* interval state
            # (not just "on") for this area's current motion/sleep/media
            # sensors, so it tells us whether we have data at all for the
            # current sensor configuration — independent of whether any of
            # it happens to be occupied.
            first_seen = self.db.get_first_interval_timestamp(self.area_name)
            if first_seen is None:
                # Case 1 (#520 Bug A): genuinely no data yet for this
                # area's current sensors. Don't silently keep whatever
                # global_prior happens to be in memory forever — log
                # loudly and leave last_calculation_at untouched so the
                # staleness check can eventually flag it.
                _LOGGER.warning(
                    "No interval data of any kind found for area %s's "
                    "current sensors (lookback: %d days) — prior "
                    "calculation skipped this cycle; global_prior remains "
                    "%s. Expected right after a sensor swap or new area "
                    "until recorder history syncs; if it persists, check "
                    "that the configured motion/sleep/media sensors are "
                    "reporting state changes",
                    self.area_name,
                    days,
                    self.area.prior.global_prior,
                )
                return

            first_seen = ensure_utc_datetime(first_seen)
            now = ensure_utc_datetime(dt_util.utcnow())
            lookback_start = now - timedelta(days=days)

            # Warm-up-guard denominator basis (#520 Bug B): the observed
            # period starts at the later of the configured lookback window
            # and the earliest data point we actually have for the current
            # sensor configuration — never at the first *occupied*
            # interval, which is what let a single occupied interval
            # minutes after a reset compute occupied/elapsed ~= 1.0.
            period_start = max(lookback_start, first_seen)

            if period_start > now:
                _LOGGER.error(
                    "'now' (%s) is before the observation period start "
                    "(%s) for area %s. This indicates severe clock skew "
                    "or timezone issues. Using fallback prior.",
                    now,
                    period_start,
                    self.area_name,
                )
                self.area.prior.set_global_prior(MIN_PRIOR)
                return

            observation_span_seconds = (now - period_start).total_seconds()
            min_span_seconds = PRIOR_WARMUP_MIN_SPAN_HOURS * 3600

            if observation_span_seconds < min_span_seconds:
                # Case 2a (#520 Bug B): data exists but not enough of it
                # yet to trust a computed ratio. Leave global_prior as-is —
                # None falls back to MIN_PRIOR (+ any purpose floor) via
                # Prior.value; a pre-existing value from before a swap is
                # left alone rather than replaced by a noisy one-sample
                # estimate. Deliberately do NOT advance
                # last_calculation_at, so a warm-up that never completes
                # still eventually surfaces via the staleness check once
                # the area is old enough.
                _LOGGER.debug(
                    "Observation span too short for area %s (%.1fh < "
                    "%.1fh warm-up minimum) — deferring prior update",
                    self.area_name,
                    observation_span_seconds / 3600,
                    min_span_seconds / 3600,
                )
                return

            # 2. Occupied intervals (ground-truth "on" time) over the same
            # window. May legitimately be empty — an area with data but
            # genuinely zero occupied time is a valid, low prior, not the
            # same condition as "no data" handled above (Case 2b).
            occupied_intervals = self.get_occupied_intervals(days)

            if occupied_intervals:
                invalid_intervals = [
                    (start, end)
                    for start, end in occupied_intervals
                    if ensure_utc_datetime(start) > ensure_utc_datetime(end)
                ]
                if invalid_intervals:
                    _LOGGER.error(
                        "Invalid interval data for area %s: %d intervals "
                        "have start > end; excluding them",
                        self.area_name,
                        len(invalid_intervals),
                    )
                    occupied_intervals = [
                        (start, end)
                        for start, end in occupied_intervals
                        if ensure_utc_datetime(start) <= ensure_utc_datetime(end)
                    ]

            # 2b. Observed time (#574): an hour no motion sensor could see,
            # or one the household was away for, is neither occupied nor
            # empty, so it leaves the denominator instead of reading as
            # empty and dragging the prior down.
            coverage, occupied_intervals = observed_coverage(
                self.db.get_observed_intervals(self.area_name, start_time=period_start),
                occupied_intervals,
                period_start,
                now,
                self.coordinator.away_spans,
            )
            observation_span_seconds = _total_seconds(coverage)
            if observation_span_seconds < min_span_seconds:
                _LOGGER.debug(
                    "Too little observed time for area %s (%.1fh < %.1fh) — "
                    "deferring prior update",
                    self.area_name,
                    observation_span_seconds / 3600,
                    min_span_seconds / 3600,
                )
                return

            occupied_duration = _total_seconds(occupied_intervals)

            # Ensure valid probability (MIN_PRIOR to MAX_PRIOR)
            global_prior = max(
                MIN_PRIOR,
                min(MAX_PRIOR, occupied_duration / observation_span_seconds),
            )

            # 3. Update the Prior object
            self.area.prior.set_global_prior(global_prior)

            _LOGGER.debug(
                "Prior analysis completed for area %s: global_prior=%.3f (occupied: %.1f hours over %.1f days, %d intervals)",
                self.area_name,
                global_prior,
                occupied_duration / 3600,
                observation_span_seconds / 86400,
                len(occupied_intervals),
            )

            # 4. Save global prior to database
            try:
                success = self.db.save_global_prior(
                    area_name=self.area_name,
                    prior_value=global_prior,
                    data_period_start=period_start,
                    data_period_end=now,
                    total_occupied_seconds=occupied_duration,
                    total_period_seconds=observation_span_seconds,
                    interval_count=len(occupied_intervals),
                    calculation_method="interval_analysis",
                )
                if success:
                    _LOGGER.info(
                        "Global prior saved for area %s: %.3f (period: %.1f days, %d intervals)",
                        self.area_name,
                        global_prior,
                        observation_span_seconds / 86400,
                        len(occupied_intervals),
                    )
                else:
                    _LOGGER.warning(
                        "Failed to save global prior for area %s", self.area_name
                    )
            except Exception as e:  # noqa: BLE001
                _LOGGER.warning(
                    "Failed to save global prior for area %s: %s", self.area_name, e
                )
                # Don't fail the entire prior calculation if save fails

            # 5. Calculate and save time priors
            try:
                time_priors, data_points_per_slot = self.calculate_time_priors(
                    occupied_intervals,
                    period_start,
                    now,
                    observed=coverage,
                )
                if time_priors:
                    success = self.db.save_time_priors(
                        area_name=self.area_name,
                        time_priors=time_priors,
                        data_period_start=period_start,
                        data_period_end=now,
                        data_points_per_slot=data_points_per_slot,
                    )
                    if success:
                        # No invalidation here: start_prior_analysis() publishes
                        # these rows via load_time_priors() right after this
                        # returns, and the previous snapshot keeps serving until
                        # then. Clearing it would drop refreshes to the unlearned
                        # fallback, and leave it there if that reload failed.
                        _LOGGER.info(
                            "Time priors saved for area %s: %d slots populated",
                            self.area_name,
                            len(time_priors),
                        )
                    else:
                        _LOGGER.warning(
                            "Failed to save time priors for area %s", self.area_name
                        )
                else:
                    _LOGGER.debug(
                        "No time priors calculated for area %s (insufficient data)",
                        self.area_name,
                    )
            except Exception as e:  # noqa: BLE001
                _LOGGER.warning(
                    "Failed to calculate time priors for area %s: %s", self.area_name, e
                )
                # Don't fail the entire prior calculation if time priors fail

        except (ValueError, TypeError, RuntimeError) as e:
            _LOGGER.error(
                "Failed to calculate prior for area %s: %s", self.area_name, e
            )

    def calculate_time_priors(
        self,
        occupied_intervals: list[tuple[datetime, datetime]],
        period_start: datetime,
        period_end: datetime,
        observed: list[tuple[datetime, datetime]] | None = None,
    ) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
        """Calculate time priors for all 168 time slots (7 days × 24 hours).

        Args:
            occupied_intervals: List of (start_time, end_time) tuples representing
                occupied periods (already merged and extended)
            period_start: Start of the data period
            period_end: End of the data period
            observed: Observed time (see ``observed_coverage``); ``None``
                treats the whole period as observed

        Returns:
            Tuple of:
            - Dictionary mapping (day_of_week, time_slot) to prior_value
            - Dictionary mapping (day_of_week, time_slot) to data_points (weeks with data)
        """
        _LOGGER.debug(
            "Calculating time priors for area %s (%d intervals, period: %s to %s)",
            self.area_name,
            len(occupied_intervals),
            period_start,
            period_end,
        )
        time_priors, data_points = compute_slot_priors(
            occupied_intervals, period_start, period_end, observed=observed
        )
        _LOGGER.debug(
            "Time priors calculated for area %s: %d slots populated out of 168",
            self.area_name,
            len(time_priors),
        )
        return time_priors, data_points


async def ensure_occupied_intervals_cache(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Ensure OccupiedIntervalsCache is populated for all areas.

    This function checks cache validity and populates it from raw intervals
    if needed. This ensures the cache exists before interval aggregation
    deletes raw intervals older than the retention period.

    Known follow-up (#520, Fix 4, deliberately deferred out of that PR):
    ``OccupiedIntervalsCache`` currently has no read-path consumers anywhere
    in the codebase — prior calculation and everything else that needs
    occupied intervals queries the raw ``Intervals`` table directly (see
    ``PriorAnalyzer.get_occupied_intervals`` / ``db.queries.get_occupied_intervals``).
    That means this step spends a full pipeline cycle maintaining a table
    nothing reads, and (because it skips saving when intervals are empty)
    it silently goes stale in lockstep with the exact "no occupied data"
    condition it might otherwise have helped diagnose, rather than
    surfacing it. Either wire this cache in as a real fast-path/cross-check
    for prior calculation, or remove the step and the table's population
    code — left as a follow-up rather than a destructive schema change
    bundled into the #520 fix.

    Args:
        coordinator: The coordinator instance containing areas and database
    """
    for area_name in coordinator.areas:
        # Check if cache is valid
        cache_valid = await coordinator.hass.async_add_executor_job(
            is_occupied_intervals_cache_valid, coordinator.db, area_name
        )

        if not cache_valid:
            _LOGGER.debug(
                "OccupiedIntervalsCache invalid or missing for %s, populating from raw intervals",
                area_name,
            )
            # Calculate occupied intervals from raw intervals (motion sensors only)
            analyzer = PriorAnalyzer(coordinator, area_name)
            intervals = await coordinator.hass.async_add_executor_job(
                analyzer.get_occupied_intervals,
                DEFAULT_LOOKBACK_DAYS,
            )

            # Defensive check: warn if no intervals found (may indicate missing entities)
            if not intervals:
                _LOGGER.warning(
                    "No occupied intervals found for area %s when populating cache. "
                    "This may indicate: (1) entities not saved to database yet, "
                    "(2) no motion sensor intervals synced, or (3) no motion sensors configured.",
                    area_name,
                )

            # Save to cache
            if intervals:
                success = await coordinator.hass.async_add_executor_job(
                    coordinator.db.save_occupied_intervals_cache,
                    area_name,
                    intervals,
                    "motion_sensors",
                )
                if success:
                    _LOGGER.debug(
                        "Populated OccupiedIntervalsCache for %s with %d intervals",
                        area_name,
                        len(intervals),
                    )
                else:
                    _LOGGER.warning(
                        "Failed to save OccupiedIntervalsCache for %s", area_name
                    )


async def run_interval_aggregation(
    coordinator: AreaOccupancyCoordinator,
    _now: datetime | None = None,
    return_results: bool = False,
) -> dict[str, int] | None:
    """Run interval aggregation.

    This function aggregates raw intervals older than the retention period
    into daily/weekly/monthly aggregates.

    Args:
        coordinator: The coordinator instance containing areas and database
        _now: Optional timestamp for the aggregation run
        return_results: If True, returns aggregation results dictionary

    Returns:
        Dictionary with aggregation results (daily, weekly, monthly counts) if
        return_results is True, None otherwise.
    """
    if _now is None:
        _now = dt_util.utcnow()

    try:
        results = await coordinator.hass.async_add_executor_job(
            coordinator.db.run_interval_aggregation
        )
        area_names = format_area_names(coordinator)
        _LOGGER.debug(
            "Interval aggregation completed for areas %s: %s",
            area_names,
            results,
        )
    except Exception as err:  # noqa: BLE001
        area_names = format_area_names(coordinator)
        _LOGGER.error(
            "Interval aggregation failed for areas %s: %s",
            area_names,
            err,
        )
        # Don't raise - allow analysis to continue even if aggregation fails
        return None
    else:
        return results if return_results else None


async def run_numeric_aggregation(
    coordinator: AreaOccupancyCoordinator,
    _now: datetime | None = None,
    return_results: bool = False,
) -> dict[str, int] | None:
    """Run numeric aggregation.

    This function aggregates raw numeric samples older than the retention period
    into hourly/weekly aggregates for seasonal trend analysis.

    Args:
        coordinator: The coordinator instance containing areas and database
        _now: Optional timestamp for the aggregation run
        return_results: If True, returns aggregation results dictionary

    Returns:
        Dictionary with aggregation results (hourly, weekly counts) if
        return_results is True, None otherwise.
    """
    if _now is None:
        _now = dt_util.utcnow()

    try:
        results = await coordinator.hass.async_add_executor_job(
            coordinator.db.run_numeric_aggregation
        )
        area_names = format_area_names(coordinator)
        _LOGGER.debug(
            "Numeric aggregation completed for areas %s: %s",
            area_names,
            results,
        )
    except Exception as err:  # noqa: BLE001
        area_names = format_area_names(coordinator)
        _LOGGER.error(
            "Numeric aggregation failed for areas %s: %s",
            area_names,
            err,
        )
        # Don't raise - allow analysis to continue even if aggregation fails
        return None
    else:
        return results if return_results else None
