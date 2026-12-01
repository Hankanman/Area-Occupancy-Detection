"""Analysis classes for Area Occupancy Detection."""

from __future__ import annotations

import calendar
from collections.abc import Coroutine, Sequence
from datetime import datetime, timedelta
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
from ..db.utils import (
    intersect_intervals,
    merge_overlapping_intervals,
    merge_with_tolerance,
    subtract_intervals,
)
from ..time_utils import ensure_utc_datetime, to_local, to_utc
from .entity import entity_signature, ground_truth_signature
from .entity_type import BINARY_INPUT_TYPES, NUMERIC_INPUT_TYPES
from .online_prior import is_stale
from .prior import DEFAULT_SLOT_MINUTES, Prior
from .types import ZonePriors

if TYPE_CHECKING:
    from ..area.area import Area
    from ..coordinator import AreaOccupancyCoordinator
    from .metrics import TickSample

_LOGGER = logging.getLogger(__name__)


async def run_full_analysis(
    coordinator: AreaOccupancyCoordinator, _now: datetime | None = None
) -> None:
    """Run the full analysis chain for all areas.

    Everything comes from Home Assistant's long-term statistics and AOD's
    own Stores (#500, #721); nothing reads or writes a database, except to
    seed something seen for the first time (``database_seed``).

    1. Sensor health check (per-entity anomalies → repair issues)
    2. Priors for every area and zone, from the statistics
    3. Likelihoods for every learnable sensor, from the statistics
    4. Transition seeding (once; the counts are learned live each tick)
    5. Shadow metrics (no feedback into behavior): trust-score
       calibration + decision stability vs ground truth (#499), and the
       online-prior diff vs the live prior (#500)
    6. Pipeline health check (per-area calc anomalies → repair issues)
    7. Refresh coordinator
    8. Save the learned state

    Args:
        coordinator: The coordinator instance containing the areas
        _now: Optional timestamp for the analysis run (used by timer)
    """
    if _now is None:
        _now = dt_util.utcnow()

    analysis_start_time = time.perf_counter()
    failed_steps: list[str] = []
    cancelled = False
    total_steps = 8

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

    async def _recalculate_priors() -> None:
        await coordinator.async_refresh_away_spans()
        await coordinator.async_prepare_prior_statistics()
        for area in coordinator.areas.values():
            await area.run_prior_analysis()
        await _recalculate_zone_priors(coordinator)

    async def _learn_likelihoods() -> None:
        await coordinator.async_apply_sensor_statistics()

    async def _seed_transitions() -> None:
        await coordinator.async_seed_transitions()

    async def _pipeline_health_check() -> None:
        await _run_pipeline_health_check(coordinator)

    async def _refresh() -> None:
        # The refresh path reads adjacency data from memory. Rebuild it
        # first so it has the transitions seeded or learned since.
        try:
            await coordinator.async_load_adjacency_snapshot()
        finally:
            await coordinator.async_refresh()

    async def _save_learned_state() -> None:
        await coordinator.async_save_learned_state()

    try:
        await _run_step(1, "sensor_health_check", _run_sensor_health_check(coordinator))
        await _run_step(2, "recalculate_priors", _recalculate_priors())
        await _run_step(3, "learn_likelihoods", _learn_likelihoods())
        await _run_step(4, "seed_transitions", _seed_transitions())
        await _run_step(5, "shadow_metrics", _run_shadow_metrics(coordinator))
        await _run_step(6, "pipeline_health_check", _pipeline_health_check())
        await _run_step(7, "refresh_coordinator", _refresh())
        await _run_step(8, "save_learned_state", _save_learned_state())

    except Exception as err:
        _LOGGER.error("Fatal error during analysis pipeline: %s", err)
        failed_steps.append("FATAL")
        raise

    finally:
        # Whatever happened, don't leave the throwaway seed database behind.
        await coordinator.async_finish_seeding()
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


def truth_intervals(
    samples: Sequence[TickSample], end: datetime
) -> list[tuple[datetime, datetime]]:
    """When the live ground-truth label was on, from the recorded ticks.

    Each tick's label holds until the next tick (the last one until
    ``end``). The live label follows the rule the old database applied
    after the fact (``data.ground_truth``), so this is the occupied time
    it would have returned for the same window.
    """
    spans: list[tuple[datetime, datetime]] = []
    if not samples:
        return spans
    for current, following in zip(samples, [*samples[1:], None], strict=True):
        if not current.truth:
            continue
        stop = following.timestamp if following is not None else end
        if stop > current.timestamp:
            spans.append((current.timestamp, stop))
    return merge_overlapping_intervals(spans)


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
        intervals = truth_intervals(buffered, now)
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
    # against the live prior step 2 just computed from the statistics, fold
    # the result into the persisted daily divergence history, and do the
    # same per weekly slot where both sides have data.
    for area_name, area in coordinator.areas.items():
        estimator = coordinator.online_prior_for(area_name)
        if estimator is None:
            continue
        # Statistics gathered under another sensor set would never line up
        # with the live prior again: start them over.
        signature = ground_truth_signature(
            area.entities.entities, area.config.sensors.motion_timeout
        )
        if is_stale(estimator.state, signature, None):
            _LOGGER.info(
                "Online prior (shadow) for area %s restarted: its sensors or "
                "history changed since it began",
                area_name,
            )
            coordinator.reset_online_prior(area_name, signature)
            continue
        estimator.state.config_signature = signature
        online = estimator.prior(now)
        if online is None:
            continue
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

        # Per-slot comparison against the live time priors: only slots the
        # statistics learned (the rest are fills, not observations), and
        # only those the online estimator has observed past its floor.
        bucket_diff: float | None = None
        buckets_compared = 0
        live_slots, _weeks = area.prior.learned_slots()
        if live_slots:
            diffs: list[float] = []
            for (day_of_week, time_slot), db_value in live_slots.items():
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
    # Shadow likelihoods (#603): compare with what the statistics taught each
    # sensor, and fold the day's worst gap into the divergence history.
    today = to_local(now).date().isoformat()
    for area_name, area in coordinator.areas.items():
        shadow = coordinator.likelihood_shadow_for(area_name)
        if shadow is None:
            continue
        shadow.forget_others(set(area.entities.entities))
        result = shadow.compare(live_likelihoods(area))
        shadow.record_divergence(today, result["max_diff"])
    await coordinator.async_save_transition_shadow()
    await coordinator.async_save_likelihood_shadow()
    await coordinator.async_save_online_priors()
    await coordinator.async_save_accuracy_history()
    await coordinator.async_save_away_shadow()
    await coordinator.async_save_ground_truth()
    await coordinator.async_save_door_holds()
    await coordinator.async_save_continuity()
    await coordinator.async_save_sojourn()
    await coordinator.async_save_shower_shadow()
    await coordinator.async_save_fusion_state()


async def _run_pipeline_health_check(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Check pipeline-scope anomalies after priors + likelihoods have run.

    Reads the area's age from the learned-state Store and the prior +
    likelihood state from in-memory area objects, and feeds the inputs to
    ``HealthMonitor.check_pipeline_health``. The monitor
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
        created_at = coordinator.learned_state.created_at(area.statistics_key)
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

        _ = area.health_monitor.check_pipeline_health(
            area_age_hours=area_age_hours,
            has_global_prior=area.prior.global_prior is not None,
            last_prior_calculation_hours_ago=last_prior_calculation_hours_ago,
            # The occupied-intervals cache went with the database.
            cache_age_hours=None,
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


def live_likelihoods(area: Area) -> dict[str, dict[str, float]]:
    """What the hourly analysis has taught each sensor (#603).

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


async def _recalculate_zone_priors(
    coordinator: AreaOccupancyCoordinator, days: int = DEFAULT_LOOKBACK_DAYS
) -> None:
    """Refresh the empirical priors of "All Areas" and every floor (#557).

    From each zone's own statistics (anyone in the zone, while every member
    is watched), with the rooms' arithmetic. Runs after the rooms' own
    priors. A zone whose statistics aren't ready (the recorder isn't up)
    keeps its previous values; one with too little observed time for a
    prior goes back to the max-of-rooms fallback, as the database's zone
    prior did. A failure never fails the step.
    """
    now = dt_util.utcnow()
    for key, (zone, names) in coordinator.zone_members().items():
        try:
            result = await coordinator.zone_statistics.async_priors(
                key, coordinator.zone_statistics_key(key), now, days
            )
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.warning("Zone prior calculation failed for %s: %s", names, err)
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
