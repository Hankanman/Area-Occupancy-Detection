"""Sensor platform for Area Occupancy Detection integration."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from typing import TYPE_CHECKING, Any, final, override

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.const import PERCENTAGE, EntityCategory
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_track_time_change
from homeassistant.util import dt as dt_util

from .activity.detection import ActivityId
from .area import AllAreas, FloorAreas
from .area_devices import suggest_matching_ids
from .data.entity_type import InputType
from .entity import AreaOccupancyCoordinatorEntity, aggregate_sources, areas_to_set_up
from .health.monitor import EXCLUDED_TYPES
from .learning.forecast_hours import ForecastEntry, hourly_forecast, next_hour
from .learning.metrics import AccuracyMetrics, suggest_threshold
from .utils import format_float, format_percentage

if TYPE_CHECKING:
    from .area import Area
    from .coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator
    from .learning.prior import Prior

_LOGGER = logging.getLogger(__name__)

# Entities only read what the coordinator has: nothing to limit.
PARALLEL_UPDATES = 0

NAME_PRIORS_SENSOR = "Prior Probability"
NAME_DECAY_SENSOR = "Decay Status"
NAME_PROBABILITY_SENSOR = "Occupancy Probability"
NAME_EVIDENCE_SENSOR = "Evidence"
NAME_PRESENCE_PROBABILITY_SENSOR = "Presence Confidence"
NAME_ENVIRONMENTAL_CONFIDENCE_SENSOR = "Environmental Confidence"
NAME_DETECTED_ACTIVITY_SENSOR = "Detected Activity"
NAME_ACTIVITY_CONFIDENCE_SENSOR = "Activity Confidence"
NAME_SENSOR_HEALTH_SENSOR = "Sensor Health"
NAME_ACCURACY_SENSOR = "Accuracy"
NAME_FORECAST_SENSOR = "Occupancy Forecast"

FORECAST_SENSOR_HOURS = 24


class AreaOccupancySensorBase(AreaOccupancyCoordinatorEntity, SensorEntity):
    """Base class for area occupancy sensors."""

    _attr_suggested_display_precision: int | None = 1

    def _get_sensor_precision(self) -> int:
        """Return the configured sensor precision."""
        return self.coordinator.integration_config.sensor_precision

    def _percent(self, fraction: float) -> float:
        """A fraction as a percentage, at the configured precision."""
        return format_float(fraction * 100, self._get_sensor_precision())

    def _source(self) -> Area | AllAreas | FloorAreas | None:
        """What the figures come from: the floor or All Areas, else the area."""
        return self._all_areas if self._all_areas is not None else self._get_area()


@final
class PriorsSensor(AreaOccupancySensorBase):
    """The learned prior, in whole percent.

    What an area has learned for this time of the week. The prior in force also
    moves with house context, several times a minute in a busy home. It isn't
    shown here even as an attribute: the recorder adds a row whenever any
    attribute changes, unrecorded ones too (#894). The Occupancy page has it.
    """

    _id_name: str = NAME_PRIORS_SENSOR

    # Only the All Areas and floor sensors have "areas": every area's priors,
    # so any one area moving gave the recorder the whole list again (#894).
    # Each area's own prior sensor keeps its history.
    _unrecorded_attributes: frozenset[str] = frozenset({"areas"})

    _attr_translation_key = "prior_probability"
    _attr_suggested_display_precision: int | None = 0
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> int | None:
        """Return the learned prior as the state."""
        if self._all_areas is not None:
            return round(self._all_areas.area_prior() * 100)
        area = self._get_area()
        if area is None:
            return None
        return round(area.prior.value * 100)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return entity specific state attributes."""
        if not self.coordinator.data:
            return {}
        # Fractions, rounded as finely as the other sensors' percentages and no
        # finer: at full precision each refresh recorded a new row (#894).
        digits = self._get_sensor_precision() + 2

        def rounded(value: float | None) -> float | None:
            return None if value is None else round(float(value), digits)

        def prior_attrs(prior: Prior) -> dict[str, float | None]:
            return {
                "global_prior": rounded(prior.global_prior),
                "combined_prior": rounded(prior.value),
                "time_prior": rounded(prior.time_prior),
                "day_of_week": prior.day_of_week,
                "time_slot": prior.time_slot,
            }

        try:
            # For aggregate entities (All Areas / Floor), return aggregated priors.
            if self._all_areas is not None:
                return {
                    "areas": {
                        each.area_name: prior_attrs(each.prior)
                        for each in self._all_areas.areas()
                    }
                }
            area = self._get_area()
            if area is None:
                return dict.fromkeys(
                    (
                        "global_prior",
                        "combined_prior",
                        "time_prior",
                        "day_of_week",
                        "time_slot",
                    )
                )
            return prior_attrs(area.prior)
        except TypeError, AttributeError, KeyError:
            return {}


@final
class ProbabilitySensor(AreaOccupancySensorBase):
    """Probability sensor for current area occupancy."""

    _id_name: str = NAME_PROBABILITY_SENSOR

    # Each decay factor moves on every 10-second refresh, so recording it
    # gave the recorder a new attribute row for nearly every state (~70,000
    # a week for one room). Still on the entity; not kept in history.
    _unrecorded_attributes: frozenset[str] = frozenset({"decaying_entities"})

    _attr_translation_key = "occupancy_probability"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT

    @property
    def native_value(self) -> float | None:
        """Return the current occupancy probability as a percentage."""
        if self._all_areas is not None:
            return self._percent(self._all_areas.probability())
        area = self._get_area()
        if area is None:
            return None
        return self._percent(area.tick_probability())

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return diagnostic attributes exposing what drives the probability.

        Surfaces the prior's learned components and the floor (if any) that
        was applied, plus lists of currently active and decaying entities
        with their decay factors. Helps users diagnose "stuck" occupancy
        reports without needing debug logging.
        """
        if self._all_areas is not None:
            return {}
        area = self._get_area()
        if area is None:
            return {}
        try:
            snapshot = area.prior.diagnostic_snapshot()
            active_entities = [e.entity_id for e in area.entities.active_entities]
            decaying_entities = [
                {"entity_id": e.entity_id, "decay_factor": e.decay.decay_factor}
                for e in area.entities.decaying_entities
            ]
        except AttributeError, KeyError, TypeError:
            return {}
        return {
            **snapshot,
            "active_entities": active_entities,
            "decaying_entities": decaying_entities,
        }


@final
class EvidenceSensor(AreaOccupancySensorBase):
    """Sensor for all evidence."""

    _id_name: str = NAME_EVIDENCE_SENSOR

    _unrecorded_attributes = frozenset({"evidence", "no_evidence", "total", "details"})

    _attr_translation_key = "evidence"
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> int | None:
        """Return the number of entities."""
        area = self._get_area()
        if area is None:
            return None
        return len(area.entities.entities)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return entity specific state attributes."""
        if not self.coordinator.data:
            return {}
        try:
            area = self._get_area()
            if area is None:
                return {}
            active_entity_names = ", ".join(
                [entity.name for entity in area.entities.active_entities if entity.name]
            )
            inactive_entity_names = ", ".join(
                [
                    entity.name
                    for entity in area.entities.inactive_entities
                    if entity.name
                ]
            )
            health_monitor = area.health_monitor

            def _health_status(entity_id: str, input_type: InputType) -> str:
                if input_type in EXCLUDED_TYPES:
                    return "excluded"
                issue = health_monitor.get_issue_for_entity(entity_id)
                return issue.issue_type if issue else "healthy"

            return {
                "evidence": active_entity_names,
                "no_evidence": inactive_entity_names,
                "total": len(area.entities.entities),
                "details": [
                    {
                        "id": entity.entity_id,
                        "name": entity.name,
                        "evidence": entity.evidence,
                        "prob_given_true": entity.prob_given_true,
                        "prob_given_false": entity.prob_given_false,
                        "weight": entity.weight,
                        "state": entity.state,
                        "decaying": entity.decay.is_decaying,
                        # In tenths: the exact factor moves every tick, and each
                        # change sends the whole list to every open page (#1042).
                        "decay_factor": round(entity.decay.decay_factor, 1),
                        "health_status": _health_status(
                            entity.entity_id, entity.type.input_type
                        ),
                    }
                    for entity in sorted(
                        area.entities.entities.values(),
                        key=lambda x: (not x.evidence, -x.type.weight),
                    )
                ],
            }
        except TypeError, AttributeError, KeyError:
            return {}


@final
class DecaySensor(AreaOccupancySensorBase):
    """Decay status sensor for area occupancy."""

    _id_name: str = NAME_DECAY_SENSOR

    # Each entry's decay moves on every refresh (#894). The average is the
    # state, so its history is kept.
    _unrecorded_attributes: frozenset[str] = frozenset({"decaying"})

    _attr_translation_key = "decay_status"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> float | None:
        """Return the decay status as a percentage."""
        source = self._source()
        return None if source is None else self._percent(1 - source.decay())

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return entity specific state attributes."""

        def decaying(area: Area) -> list[dict[str, Any]]:
            return [
                {
                    "id": entity.entity_id,
                    "decay": format_percentage(entity.decay.decay_factor),
                    "half_life": entity.decay.half_life,
                }
                for entity in area.entities.decaying_entities
            ]

        try:
            # For aggregate entities (All Areas / Floor), aggregate decaying entities.
            if self._all_areas is not None:
                return {
                    "decaying": [
                        {"area": each.area_name, **row}
                        for each in self._all_areas.areas()
                        for row in decaying(each)
                    ]
                }
            area = self._get_area()
            return {} if area is None else {"decaying": decaying(area)}
        except TypeError, AttributeError, KeyError:
            return {}


@final
class PresenceProbabilitySensor(AreaOccupancySensorBase):
    """Presence probability sensor showing probability from strong binary indicators."""

    _id_name: str = NAME_PRESENCE_PROBABILITY_SENSOR

    _attr_translation_key = "presence_confidence"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> float | None:
        """Return the presence probability as a percentage."""
        source = self._source()
        if source is None:
            return None
        return self._percent(source.presence_probability())


@final
class EnvironmentalConfidenceSensor(AreaOccupancySensorBase):
    """Environmental confidence sensor showing support from environmental sensors."""

    _id_name: str = NAME_ENVIRONMENTAL_CONFIDENCE_SENSOR

    _attr_translation_key = "environmental_confidence"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> float | None:
        """Return the environmental confidence as a percentage.

        50% is neutral (no environmental influence).
        >50% means environmental data supports occupancy.
        <50% means environmental data opposes occupancy.
        """
        source = self._source()
        if source is None:
            return None
        return self._percent(source.environmental_confidence())


@final
class DetectedActivitySensor(AreaOccupancySensorBase):
    """Enum sensor reporting the detected activity in an area."""

    _id_name: str = NAME_DETECTED_ACTIVITY_SENSOR

    # "confidence" steps on every refresh while an activity holds, giving
    # the recorder a new attribute row each time. Still on the entity; its
    # history is the Activity Confidence sensor's state (a diagnostic,
    # disabled by default, enable it to keep that history).
    # "all_scores" is no longer an attribute and so has no effect.
    _unrecorded_attributes: frozenset[str] = frozenset({"all_scores", "confidence"})

    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = [a.value for a in ActivityId]
    _attr_translation_key = "detected_activity"

    @property
    def native_value(self) -> str | None:
        """Return the detected activity identifier."""
        area = self._get_area()
        if area is None:
            return None
        return area.detected_activity().activity_id.value

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the confidence and the matching indicators."""
        try:
            area = self._get_area()
            if area is None:
                return {}
            result = area.detected_activity()
            return {
                "confidence": round(result.confidence * 100, 1),
                "matching_indicators": result.matching_indicators,
            }
        except TypeError, AttributeError, KeyError:
            return {}


@final
class ActivityConfidenceSensor(AreaOccupancySensorBase):
    """Percentage sensor reporting confidence in the detected activity."""

    _id_name: str = NAME_ACTIVITY_CONFIDENCE_SENSOR

    _attr_translation_key = "activity_confidence"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> float | None:
        """Return the activity confidence as a percentage."""
        area = self._get_area()
        if area is None:
            return None
        return self._percent(area.detected_activity().confidence)


@final
class SensorHealthSensor(AreaOccupancySensorBase):
    """Diagnostic sensor reporting sensor health issues for an area."""

    _id_name: str = NAME_SENSOR_HEALTH_SENSOR

    _unrecorded_attributes = frozenset({"issues"})

    _attr_translation_key = "sensor_health"
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> int | None:
        """Return the number of health issues (0 = all healthy)."""
        area = self._get_area()
        if area is None:
            return None
        return area.health_monitor.issue_count

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return health issue details."""
        try:
            area = self._get_area()
            if area is None:
                return {}
            monitor = area.health_monitor
            return {
                "issues": [
                    {
                        "entity_id": issue.entity_id,
                        "type": issue.issue_type,
                        "input_type": issue.input_type,
                        "since": issue.since.isoformat() if issue.since else None,
                        "duration_hours": issue.duration_hours,
                        "details": issue.details,
                    }
                    for issue in monitor.issues
                ],
                # Sensor issues only: a pipeline issue (no entity) isn't an
                # unhealthy sensor, and could take this below zero (#884).
                "healthy_count": max(
                    monitor.checked_count - monitor.unhealthy_sensor_count, 0
                ),
                "checked_count": monitor.checked_count,
                "total_count": len(area.entities.entities),
                "last_check": (
                    monitor.last_check.isoformat() if monitor.last_check else None
                ),
            }
        except TypeError, AttributeError, KeyError:
            return {}


@final
class AccuracySensor(AreaOccupancySensorBase):
    """Diagnostic sensor exposing the shadow accuracy metrics (#499 phase 2).

    State is the time-weighted agreement between the occupancy decision and
    motion-confirmed ground truth over the metrics window; the attributes
    carry the full report card (calibration error, false-on/false-off
    rates, and the read-only ``suggested_threshold``). Everything here is
    exposure only — nothing in the decision path consumes these values;
    auto-threshold remains gated on the metric proving stable first.

    Shows ``unknown`` (native_value ``None``, entity still available)
    until the first hourly analysis run after startup, since the metrics
    live in coordinator memory only (deliberate: they describe a rolling
    observation window, which restarts with the process).
    """

    _id_name: str = NAME_ACCURACY_SENSOR

    _unrecorded_attributes = frozenset({"calibration_bins"})

    _attr_translation_key = "accuracy"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    def _metrics(self) -> AccuracyMetrics | None:
        return self.coordinator.accuracy.metrics_for(self._area_name)

    @property
    def native_value(self) -> float | None:
        """Return decision/truth agreement over the window, as a percent."""
        metrics = self._metrics()
        if metrics is None or metrics.agreement is None:
            return None
        return self._percent(metrics.agreement)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the full accuracy report card."""
        try:
            metrics = self._metrics()
            if metrics is None:
                return {}
            suggested = suggest_threshold(metrics)
            return {
                "expected_calibration_error": metrics.expected_calibration_error,
                "false_on_rate": metrics.false_on_rate,
                "false_off_rate": metrics.false_off_rate,
                "decision_transitions": metrics.decision_transitions,
                "truth_transitions": metrics.truth_transitions,
                "sample_count": metrics.sample_count,
                "window_start": (
                    metrics.window_start.isoformat() if metrics.window_start else None
                ),
                "window_end": (
                    metrics.window_end.isoformat() if metrics.window_end else None
                ),
                # Percent, matching the threshold number entity's unit.
                # Read-only: nothing consumes this — see suggest_threshold.
                "suggested_threshold": (
                    round(suggested * 100, 1) if suggested is not None else None
                ),
                "calibration_bins": [
                    {
                        "band": f"{b.lower:.1f}-{b.upper:.1f}",
                        "count": b.count,
                        "mean_probability": round(b.mean_probability, 4),
                        "observed_rate": round(b.observed_rate, 4),
                    }
                    for b in metrics.bins
                    if b.count
                ],
            }
        except TypeError, AttributeError, KeyError:
            return {}


@final
class ForecastSensor(AreaOccupancySensorBase):
    """The learned probability that the area is occupied in the next hour (#695).

    The state is the next clock hour and the ``forecast`` attribute the 24
    hours from it: the habit alone, as ``slots_baseline`` on the time priors
    card, with no live evidence. So it moves only when the hour turns or the
    analysis relearns. ``unknown`` for an hour never observed.

    No state class: long-term statistics of a forecast would cost recorder
    rows and describe nothing that happened.
    """

    _id_name: str = NAME_FORECAST_SENSOR

    # 24 entries that shift every hour; the state keeps the history (#894).
    _unrecorded_attributes: frozenset[str] = frozenset({"forecast"})

    _attr_translation_key = "occupancy_forecast"
    _attr_native_unit_of_measurement = PERCENTAGE

    #: The last forecast, and what it was worked out from.
    _worked_out: tuple[object, list[ForecastEntry]] | None = None

    @override
    async def async_added_to_hass(self) -> None:
        """Move on at the top of each hour.

        The coordinator only refreshes when something happens, which in an
        empty room can be hours apart.
        """
        await super().async_added_to_hass()
        self.async_on_remove(
            async_track_time_change(self.hass, self._async_new_hour, minute=0, second=0)
        )

    @callback
    def _async_new_hour(self, _now: datetime) -> None:
        self.async_write_ha_state()

    def _forecast(self) -> list[ForecastEntry]:
        area = self._get_area()
        if area is None:
            return []
        start = next_hour(dt_util.utcnow())
        # Every refresh writes this sensor, so don't work out a day each time.
        source = (start, dt_util.get_default_time_zone(), area.prior.learned)
        if self._worked_out is None or self._worked_out[0] != source:
            end = start + timedelta(hours=FORECAST_SENSOR_HOURS)
            self._worked_out = (source, hourly_forecast(area.prior, start, end))
        return self._worked_out[1]

    @property
    @override
    def native_value(self) -> float | None:
        """Return the next hour's probability as a percentage."""
        forecast = self._forecast()
        if not forecast or (probability := forecast[0]["probability"]) is None:
            return None
        return self._percent(probability)

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the next 24 hours, with probabilities as fractions."""
        return {"forecast": self._forecast()}


async def async_setup_entry(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry, async_add_entities: Any
) -> None:
    """Set up the Area Occupancy sensors based on a config entry."""
    coordinator: AreaOccupancyCoordinator = entry.runtime_data

    # Create per-area sensors, each under its area's subentry. Aggregate
    # sensors ("All Areas", floors) span areas and stay on the entry.
    for area_name, subentry_id in areas_to_set_up(coordinator):
        area_handle = coordinator.get_area_handle(area_name)
        _LOGGER.debug("Creating sensors for area: %s", area_name)

        area_entities: list[SensorEntity] = [
            ProbabilitySensor(area_handle=area_handle),
            DecaySensor(area_handle=area_handle),
            PriorsSensor(area_handle=area_handle),
            EvidenceSensor(area_handle=area_handle),
            PresenceProbabilitySensor(area_handle=area_handle),
            EnvironmentalConfidenceSensor(area_handle=area_handle),
            DetectedActivitySensor(area_handle=area_handle),
            ActivityConfidenceSensor(area_handle=area_handle),
            SensorHealthSensor(area_handle=area_handle),
            AccuracySensor(area_handle=area_handle),
            ForecastSensor(area_handle=area_handle),
        ]
        if (area := coordinator.get_area(area_name)) and area.config.area_id:
            suggest_matching_ids(hass, entry, area.config.area_id, area_entities)

        async_add_entities(
            area_entities,
            update_before_add=False,
            config_subentry_id=subentry_id,
        )

    # "All Areas" and the floors.
    for source in aggregate_sources(coordinator):
        _LOGGER.debug("Creating aggregation sensors for %s", type(source).__name__)
        async_add_entities(
            [
                ProbabilitySensor(all_areas=source),
                DecaySensor(all_areas=source),
                PriorsSensor(all_areas=source),
                PresenceProbabilitySensor(all_areas=source),
                EnvironmentalConfidenceSensor(all_areas=source),
            ],
            update_before_add=False,
        )
