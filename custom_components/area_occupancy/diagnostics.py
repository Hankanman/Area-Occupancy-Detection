"""Diagnostics support for Area Occupancy Detection.

Exposes a structured, JSON-serializable snapshot of the integration's
runtime state so users (and triagers) can inspect priors, per-entity
weights/likelihoods, current evidence, decay state, learned correlations,
sensor health, and learning progress without enabling DEBUG logging.

Each section is captured defensively — a failure in one area must not
prevent the rest of the diagnostic from being produced.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
import math
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .const import (
    ACCURACY_SUMMARY_DAYS,
    CONF_VERSION,
    CONF_VERSION_MINOR,
    DEVICE_SW_VERSION,
)
from .data.entity_type import InputType
from .learning.metrics import (
    ACCURACY_MIN_CLASS_SECONDS,
    accuracy_summary,
    metrics_from_tally,
    metrics_to_diagnostics,
    pool_days,
)

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry

    from .area.area import Area
    from .coordinator import AreaOccupancyCoordinator
    from .data.entity import Entity

_LOGGER = logging.getLogger(__name__)

# What reading learned state for the snapshot may raise.
_READ_EXCEPTIONS: tuple[type[BaseException], ...] = (
    SQLAlchemyError,
    ValueError,
    TypeError,
    RuntimeError,
    OSError,
)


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
        "motion": len(sensors.motion),
        "media": len(sensors.media),
        "appliance": len(sensors.appliance),
        "button": len(sensors.button),
        "door": len(sensors.door),
        "lock": len(sensors.lock),
        "window": len(sensors.window),
        "cover": len(sensors.cover),
        "power": len(sensors.power),
        "wifi_clients": len(sensors.wifi_clients),
        "custom_binary": len(sensors.custom_binary),
        "custom_numeric": len(sensors.custom_numeric),
        "illuminance": len(sensors.illuminance),
        "humidity": len(sensors.humidity),
        "temperature": len(sensors.temperature),
        "co2": len(sensors.co2),
        "co": len(sensors.co),
        "sound_pressure": len(sensors.sound_pressure),
        "pressure": len(sensors.pressure),
        "air_quality": len(sensors.air_quality),
        "voc": len(sensors.voc),
        "pm25": len(sensors.pm25),
        "pm10": len(sensors.pm10),
    }
    return {
        "decay": {"enabled": decay.enabled, "half_life": decay.half_life},
        "wasp_in_box": {
            "enabled": wasp.enabled,
            "max_duration": wasp.max_duration,
        },
        "weights": {
            "motion": weights.motion,
            "media": weights.media,
            "appliance": weights.appliance,
            "button": weights.button,
            "door": weights.door,
            "lock": weights.lock,
            "window": weights.window,
            "cover": weights.cover,
            "environmental": weights.environmental,
            "power": weights.power,
            "wifi_clients": weights.wifi_clients,
            "custom_binary": weights.custom_binary,
            "custom_numeric": weights.custom_numeric,
        },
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
        "seeded": series.seeded if series else False,
        "ready": series.ready if series else False,
        "last_hour_written": series.last_written.isoformat()
        if series and series.last_written
        else None,
        "pending_hours": series.waiting if series else 0,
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
    recent, pooled = pool_days(
        days,
        (dt_util.now().date() - timedelta(days=ACCURACY_SUMMARY_DAYS - 1)).isoformat(),
    )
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


def area_snapshot(
    coordinator: AreaOccupancyCoordinator, area_name: str, area: Area
) -> dict[str, Any]:
    """Capture a snapshot for a single area, defending each subsection.

    Each subsection is wrapped in a broad ``except Exception`` because the
    underlying calls touch a wide surface (probability math, state lookups,
    cache reads, sub-property access on lazily-initialized components) and
    we don't want a single failure to discard the rest of the diagnostic.
    Failures are surfaced both in the diagnostic dump (as a
    ``<section>_error`` key) and in the HA log with a stack trace, so a
    triager can act on them.
    """
    snapshot: dict[str, Any] = {"area_name": area_name}

    try:
        snapshot["area_id"] = area.config.area_id
        snapshot["purpose"] = area.config.purpose
        snapshot["threshold"] = area.config.threshold
    except (AttributeError, KeyError) as err:
        _LOGGER.warning(
            "Diagnostics: failed to read area config for '%s': %s",
            area_name,
            err,
            exc_info=True,
        )
        snapshot["config_error"] = repr(err)

    try:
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
            "seeded": sensors.seeded if sensors else False,
            "ready": sensors.ready if sensors else False,
            "last_hour_written": sensors.last_written.isoformat()
            if sensors and sensors.last_written
            else None,
            "pending_hours": sensors.waiting if sensors else 0,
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
            fusion_defaults = {
                entity_id: entity.configured_weight
                for entity_id, entity in area.entities.entities.items()
            }
            current["fusion"] = fusion.snapshot(fusion_defaults, dt_util.utcnow())
        snapshot["current"] = current
    except Exception as err:
        _LOGGER.warning(
            "Diagnostics: failed to compute current state for '%s': %s",
            area_name,
            err,
            exc_info=True,
        )
        snapshot["current_error"] = repr(err)

    try:
        snapshot["prior"] = area.prior.diagnostic_snapshot()
    except Exception as err:
        _LOGGER.warning(
            "Diagnostics: failed to read prior snapshot for '%s': %s",
            area_name,
            err,
            exc_info=True,
        )
        snapshot["prior_error"] = repr(err)

    try:
        snapshot["config"] = _area_config_snapshot(area)
    except (AttributeError, TypeError) as err:
        _LOGGER.warning(
            "Diagnostics: failed to capture config snapshot for '%s': %s",
            area_name,
            err,
            exc_info=True,
        )
        snapshot["config_snapshot_error"] = repr(err)

    try:
        correlations = coordinator.get_cached_correlations(area_name)
        snapshot["entities"] = [
            _entity_snapshot(entity, correlations.get(entity.entity_id))
            for entity in area.entities.entities.values()
        ]
    except Exception as err:
        _LOGGER.warning(
            "Diagnostics: failed to capture entity snapshots for '%s': %s",
            area_name,
            err,
            exc_info=True,
        )
        snapshot["entities_error"] = repr(err)

    try:
        snapshot["health"] = _health_snapshot(area)
    except (AttributeError, TypeError) as err:
        _LOGGER.warning(
            "Diagnostics: failed to capture health snapshot for '%s': %s",
            area_name,
            err,
            exc_info=True,
        )
        snapshot["health_error"] = repr(err)

    return snapshot


def _storage_section(coordinator: AreaOccupancyCoordinator) -> dict[str, Any]:
    """Where learning is kept, and how far seeding has got (#721)."""
    zones: dict[str, Any] = {}
    for key in coordinator.zone_members():
        series = coordinator.zone_statistics.series(key)
        zones[key] = {
            "seeded": series.seeded if series else False,
            "ready": series.ready if series else False,
        }
    return {
        "backend": "statistics",
        # Only 2026.12 read the old database: nothing waits for it now.
        "migrated_from_database": True,
        "all_seeded": coordinator.statistics_seeded(),
        "zones": zones,
    }


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: ConfigEntry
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
        # House-wide context (#690): the current context and the hourly
        # series' state.
        "house_context": coordinator.household.context.snapshot(),
    }
