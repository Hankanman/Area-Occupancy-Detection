"""Diagnostics support for Area Occupancy Detection.

Exposes a structured, JSON-serializable snapshot of the integration's
runtime state so users (and triagers) can inspect priors, per-entity
weights/likelihoods, current evidence, decay state, learned correlations,
sensor health, and learning progress without enabling DEBUG logging.

Each section is captured defensively — a failure in one area must not
prevent the rest of the diagnostic from being produced.
"""

from __future__ import annotations

from collections.abc import Generator
import contextlib
from dataclasses import asdict, fields
from datetime import datetime
import logging
import math
from typing import TYPE_CHECKING, Any

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .const import CONF_VERSION, CONF_VERSION_MINOR, DEVICE_SW_VERSION
from .data.entity_type import InputType
from .learning.area_statistics import statistics_seeded
from .learning.metrics import (
    ACCURACY_MIN_CLASS_SECONDS,
    accuracy_summary,
    metrics_from_tally,
    metrics_to_diagnostics,
)

if TYPE_CHECKING:
    from .area.area import Area
    from .coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator
    from .data.entity import Entity

_LOGGER = logging.getLogger(__name__)


def _isoformat(value: datetime | None) -> str | None:
    """Return an ISO-8601 string for a datetime, or None."""
    return value.isoformat() if value is not None else None


def _entity_snapshot(entity: Entity, correlation: float | None) -> dict[str, Any]:
    """Capture a JSON-friendly snapshot of an Entity's diagnostic fields."""
    decay = entity.decay
    gaussian = entity.learned_gaussian_params
    return {
        "entity_id": entity.entity_id,
        "input_type": entity.type.input_type.value,
        "weight": entity.type.weight,
        "prob_given_true": entity.prob_given_true,
        "prob_given_false": entity.prob_given_false,
        "evidence": entity.evidence,
        "previous_evidence": entity.previous_evidence,
        "last_updated": _isoformat(entity.last_updated),
        "analysis_error": entity.analysis_error,
        "likelihood_source": entity.likelihood_source,
        "correlation_type": entity.correlation_type,
        "correlation_strength": correlation,
        "learned_active_range": (
            # JSON has no infinity: an open end is null.
            [
                bound if math.isfinite(bound) else None
                for bound in entity.learned_active_range
            ]
            if entity.learned_active_range is not None
            else None
        ),
        "learned_gaussian_params": (
            {
                "mean_occupied": gaussian.mean_occupied,
                "std_occupied": gaussian.std_occupied,
                "mean_unoccupied": gaussian.mean_unoccupied,
                "std_unoccupied": gaussian.std_unoccupied,
            }
            if gaussian is not None
            else None
        ),
        "decay": {
            "is_decaying": decay.is_decaying,
            "half_life": decay.half_life,
            "decay_start": _isoformat(decay.decay_start),
            "decay_factor": decay.decay_factor,
        },
    }


def _area_config_snapshot(area: Area) -> dict[str, Any]:
    """Capture the area's configuration shape (counts, not entity IDs)."""
    config = area.config
    sensors = config.sensors
    weights = config.weights
    decay = config.decay
    wasp = config.wasp_in_box
    sensor_counts = {
        field.name: len(value)  # pyright: ignore[reportUnknownArgumentType]
        for field in fields(sensors)
        # The coverage overrides are subsets of the motion sensors, not a type.
        if field.name not in ("partial_coverage", "whole_room")
        and isinstance(value := getattr(sensors, field.name), list)
    }
    return {
        "decay": {"enabled": decay.enabled, "half_life": decay.half_life},
        "wasp_in_box": {
            "enabled": config.closed_door_hold,
            "max_duration": wasp.max_duration,
        },
        "weights": asdict(weights),
        "min_prior_override": getattr(config, "min_prior_override", None),
        "motion_timeout": sensors.motion_timeout,
        "sensor_counts": sensor_counts,
    }


def _health_snapshot(area: Area) -> dict[str, Any]:
    """Capture cached health issues without re-running checks.

    ``HealthIssue.entity_id`` and ``HealthIssue.input_type`` are both
    ``None`` for pipeline-scope issues (``insufficient_priors`` etc.) — the
    issue applies to the whole area. Both are null-safe here so a
    pipeline-scope issue doesn't poison the entire area's diagnostic.
    """
    monitor = area.health_monitor
    return {
        "issue_count": len(monitor.issues),
        "last_check": _isoformat(monitor.last_check),
        "issues": [
            {
                "entity_id": issue.entity_id,
                "issue_type": issue.issue_type.value,
                "input_type": (
                    issue.input_type.value if issue.input_type is not None else None
                ),
                "since": _isoformat(issue.since),
                "duration_hours": issue.duration_hours,
                "details": issue.details,
            }
            for issue in monitor.issues
        ],
    }


def _series_state(series: Any) -> dict[str, Any]:
    """How far an hourly statistics series has got; ``series`` may be None."""
    return {
        "seeded": series.seeded if series else False,
        "ready": series.ready if series else False,
        "last_hour_written": series.last_written.isoformat()
        if series and series.last_written
        else None,
        "pending_hours": series.waiting if series else 0,
    }


def _prior_statistics(
    coordinator: AreaOccupancyCoordinator, area_name: str, area: Area
) -> dict[str, Any]:
    """Where the prior comes from, and its statistics' state (#500)."""
    prior = area.prior
    series = coordinator.prior_statistics.series(area_name)
    occupied, observed, *_ = series.accumulator.current if series else (0.0, 0.0)
    return {
        "source": prior.source,
        "global_prior": round(prior.global_prior, 4)
        if prior.global_prior is not None
        else None,
        "statistics_key": area.statistics_key,
        **_series_state(series),
        "current_hour_occupied_seconds": round(occupied, 1),
        "current_hour_observed_seconds": round(observed, 1),
    }


def _accuracy_days(
    coordinator: AreaOccupancyCoordinator, area_name: str
) -> dict[str, Any]:
    """An area's accuracy by day (last two weeks) and over the last month.

    Both come from the persisted tallies, so unlike the 24-hour window
    they survive restarts. The month figure pools the seconds, not the
    daily rates.
    """
    days = coordinator.accuracy.days_for(area_name)
    history = [
        {
            "date": day,
            **accuracy_summary(
                metrics_from_tally(tally, min_class_seconds=ACCURACY_MIN_CLASS_SECONDS)
            ),
        }
        for day, tally in list(days.items())[-14:]
    ]
    recent, pooled = coordinator.accuracy.recent(area_name)
    return {
        "history": history,
        "last_30_days": {
            "days": len(recent),
            "first_day": recent[0] if recent else None,
            **accuracy_summary(
                metrics_from_tally(pooled, min_class_seconds=ACCURACY_MIN_CLASS_SECONDS)
            ),
        },
    }


@contextlib.contextmanager
def _section(
    snapshot: dict[str, Any],
    area_name: str,
    key: str,
    what: str,
    errors: type[Exception] | tuple[type[Exception], ...] = Exception,
) -> Generator[None]:
    """Keep a failing part of an area's snapshot from losing the rest.

    The failure is logged with its stack trace and noted as ``<key>_error``.
    """
    try:
        yield
    except errors as err:
        _LOGGER.warning(
            "Diagnostics: failed to %s for '%s': %s",
            what,
            area_name,
            err,
            exc_info=True,
        )
        snapshot[f"{key}_error"] = repr(err)


def area_snapshot(
    coordinator: AreaOccupancyCoordinator, area_name: str, area: Area
) -> dict[str, Any]:
    """Capture a snapshot for a single area, defending each subsection.

    The calls below touch a wide surface (probability maths, state lookups,
    cache reads, lazily-initialised components), so each subsection is
    guarded on its own (see :func:`_section`).
    """
    snapshot: dict[str, Any] = {"area_name": area_name}

    with _section(
        snapshot, area_name, "config", "read area config", (AttributeError, KeyError)
    ):
        snapshot["area_id"] = area.config.area_id
        snapshot["purpose"] = area.config.purpose
        snapshot["threshold"] = area.config.threshold

    with _section(snapshot, area_name, "current", "compute current state"):
        current: dict[str, Any] = {
            "probability": area.probability(),
            "occupied": area.occupied(),
            "decay_factor": area.decay(),
            "active_entity_count": len(area.entities.active_entities),
            "decaying_entity_count": len(area.entities.decaying_entities),
            "entity_count": len(area.entities.entities),
        }
        # House-wide context (#690): the area's cells, and the logit offset
        # its current one gives the prior.
        house_counts = coordinator.household.context.counts_for(area_name)
        if house_counts is not None:
            current["house_context"] = house_counts.snapshot()
        accuracy = coordinator.accuracy.metrics_for(area_name)
        if accuracy is not None:
            current["accuracy"] = metrics_to_diagnostics(accuracy)
            current["accuracy"].update(_accuracy_days(coordinator, area_name))
        current["prior_statistics"] = _prior_statistics(coordinator, area_name, area)
        sensors = coordinator.sensor_statistics.area(area_name)
        current["sensor_statistics"] = {
            **_series_state(sensors),
            "from_statistics": sorted(
                entity_id
                for entity_id, entity in area.entities.entities.items()
                if entity.likelihood_source == "statistics"
            ),
        }
        away_prior = coordinator.household.away_prior_for(area_name)
        if away_prior is not None:
            current["away"] = away_prior.snapshot(
                area.prior.value, engaged=coordinator.household.away()
            )
        tracker = coordinator.room_trackers.tracker_for(area_name)
        if tracker is not None:
            current["room_tracker"] = {
                **tracker.summary(),
                "on_threshold": coordinator.room_trackers.on_threshold(area_name, area),
                "clear_threshold": coordinator.room_trackers.clear_threshold(area_name),
                # Engaged but decay turned off: the area keeps the old engine.
                "in_use": area.room_tracker() is not None,
            }
        # Each motion sensor's kind and the rule that decided it (#896).
        current["sensor_kinds"] = {
            entity_id: dict(
                zip(
                    ("kind", "why"),
                    coordinator.ground_truth.sensor_kind(entity_id),
                    strict=True,
                )
            )
            for entity_id, entity in area.entities.entities.items()
            if entity.type.input_type == InputType.MOTION
        }
        door_hold = coordinator.door_holds.hold_for(area_name)
        current["door_hold"] = {
            "enabled": area.config.closed_door_hold,
            **(door_hold.state.to_dict() if door_hold is not None else {}),
            # Learned from the recorder (#868); a sensor not listed has none.
            "clear_times": {
                entity_id: seconds
                for entity_id, seconds in coordinator.door_holds.clear_times.items()
                if entity_id in area.entities.entities
            },
        }
        fusion = coordinator.fusion.learner_for(area_name)
        if fusion is not None:
            current["fusion"] = fusion.snapshot(
                coordinator.fusion.defaults(area),
                dt_util.utcnow(),
                tracked=area.room_tracker() is not None,
            )
        # What the experimental whole-home model says instead (#1235).
        whole_home = coordinator.whole_home.room_snapshot(area_name)
        if whole_home is not None:
            current["whole_home"] = whole_home
        snapshot["current"] = current

    with _section(snapshot, area_name, "prior", "read prior snapshot"):
        snapshot["prior"] = area.prior.diagnostic_snapshot()

    with _section(
        snapshot,
        area_name,
        "config_snapshot",
        "capture config snapshot",
        (AttributeError, TypeError),
    ):
        snapshot["config"] = _area_config_snapshot(area)

    with _section(snapshot, area_name, "entities", "capture entity snapshots"):
        correlations = coordinator.get_cached_correlations(area_name)
        snapshot["entities"] = [
            _entity_snapshot(entity, correlations.get(entity.entity_id))
            for entity in area.entities.entities.values()
        ]

    with _section(
        snapshot,
        area_name,
        "health",
        "capture health snapshot",
        (AttributeError, TypeError),
    ):
        snapshot["health"] = _health_snapshot(area)

    return snapshot


def _storage_section(coordinator: AreaOccupancyCoordinator) -> dict[str, Any]:
    """Where learning is kept, and how far seeding has got (#721)."""
    zones: dict[str, Any] = {}
    for key in coordinator.zones.members():
        series = coordinator.zone_statistics.series(key)
        zones[key] = {
            "seeded": series.seeded if series else False,
            "ready": series.ready if series else False,
        }
    return {
        "backend": "statistics",
        # Only 2026.12 read the old database: nothing waits for it now.
        "migrated_from_database": True,
        "all_seeded": statistics_seeded(coordinator),
        "zones": zones,
    }


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
) -> dict[str, Any]:
    """Return a diagnostic snapshot of integration runtime state."""
    del hass  # The platform's signature; everything comes from the entry.
    coordinator: AreaOccupancyCoordinator | None = getattr(entry, "runtime_data", None)
    if coordinator is None:
        return {
            "error": "coordinator_not_initialized",
            "entry_id": entry.entry_id,
            "entry_state": str(entry.state),
        }

    integration_section: dict[str, Any] = {
        "version": DEVICE_SW_VERSION,
        "config_version": CONF_VERSION,
        "config_version_minor": CONF_VERSION_MINOR,
        "entry_id": entry.entry_id,
        "entry_title": entry.title,
        "setup_complete": coordinator.setup_complete,
        "area_count": len(coordinator.areas),
    }
    try:
        integration_config = coordinator.integration_config
        integration_section["sleep_start"] = integration_config.sleep_start
        integration_section["sleep_end"] = integration_config.sleep_end
        integration_section["people_count"] = len(integration_config.people)
    except (AttributeError, TypeError, KeyError) as err:
        _LOGGER.warning(
            "Diagnostics: failed to read integration config: %s", err, exc_info=True
        )
        integration_section["config_error"] = repr(err)

    areas_section = [
        area_snapshot(coordinator, area_name, area)
        for area_name, area in coordinator.areas.items()
    ]

    try:
        storage_section = _storage_section(coordinator)
    except Exception as err:
        _LOGGER.warning(
            "Diagnostics: failed to describe storage: %s", err, exc_info=True
        )
        storage_section = {"error": repr(err)}

    transitions = coordinator.transitions.shadow
    return {
        "integration": integration_section,
        "areas": areas_section,
        "storage": storage_section,
        # Area transitions, learned live (#603), for sojourn and prediction.
        "transitions": {
            "seeded": transitions.state.seeded,
            "chains": len(transitions.snapshot_counts()),
        },
        # Away mode (#584): what the phones say, and whether motion has
        # overridden them.
        "household": coordinator.household.snapshot(),
        # The experimental whole-home model (#1235).
        "whole_home": coordinator.whole_home.snapshot(),
        # House-wide context (#690): the current context and the hourly
        # series' state.
        "house_context": coordinator.household.context.snapshot(),
    }
