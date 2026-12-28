"""Area class for individual device areas.

The Area class encapsulates all area-specific behavior and components,
including configuration, entities, prior probability, and purpose management.
This represents a single device area in the multi-area architecture.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.util import dt as dt_util

from ..activity.detection import (
    ActivityId,
    DetectedActivity,
    activity_fits_purpose,
    detect_activity,
)
from ..activity.learning import ActivityModel
from ..const import (
    DEVICE_MANUFACTURER,
    DEVICE_MODEL,
    DEVICE_SW_VERSION,
    DOMAIN,
    MIN_PROBABILITY,
)
from ..data.entity_type import InputType
from ..health.monitor import HealthMonitor, delete_pipeline_repairs
from ..learning.analysis import start_prior_analysis
from ..tracker.door_hold import DoorHold
from ..tracker.room_tracker import RoomTracker, in_sleep_window
from ..utils import (
    activity_boost_fade,
    apply_activity_boost,
    clamp_probability,
    combined_probability as calc_combined,
    environmental_confidence as calc_env,
    logit,
    presence_probability as calc_presence,
    sigmoid,
    tracker_presence_probability,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..coordinator import AreaOccupancyCoordinator
    from ..data.config import AreaConfig
    from ..data.entity import Entity, EntityFactory, EntityManager
    from ..data.purpose import Purpose
    from ..learning.prior import Prior
else:
    from ..data.config import AreaConfig
    from ..data.entity import EntityFactory, EntityManager
    from ..data.purpose import Purpose
    from ..learning.prior import Prior

_LOGGER = logging.getLogger(__name__)


class AreaDeviceHandle:
    """Lightweight reference to an Area instance that survives reloads."""

    def __init__(self, coordinator: AreaOccupancyCoordinator, area_name: str) -> None:
        """Initialize a new handle for the given area.

        Args:
            coordinator: Coordinator that manages the area.
            area_name: Name of the area represented by this handle.
        """
        self.coordinator = coordinator
        self.area_name = area_name
        self._area: Area | None = None

    def attach(self, area: Area | None) -> None:
        """Attach the latest Area implementation."""
        self._area = area

    @property
    def area(self) -> Area | None:
        """Return the currently attached Area."""
        return self._area

    def resolve(self) -> Area | None:
        """Return the current Area, refreshing from the coordinator."""
        area = self.coordinator.get_area(self.area_name)
        self._area = area
        return area

    def device_info(self) -> DeviceInfo | None:
        """Return DeviceInfo for the attached Area, if available."""
        area = self.resolve()
        if area is None:
            return None
        return area.device_info()


class Area:
    """Represents an individual device area in the multi-area architecture.

    The Area class encapsulates all area-specific components and behavior:
    - Configuration (sensors, weights, thresholds)
    - Entity management (tracking sensor states)
    - Prior probability calculation
    - Purpose management (area purpose and decay settings)

    This class is self-contained and handles all area-specific operations.
    """

    def __init__(
        self,
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        area_data: dict[str, Any] | None = None,
        subentry_id: str | None = None,
    ) -> None:
        """Initialize the Area instance.

        Args:
            coordinator: The coordinator instance managing this area
            area_name: Name/identifier for this area
            area_data: Optional area-specific configuration data
            subentry_id: Config subentry this area is stored in. The entity
                platforms need it to register their entities under the area's
                subentry rather than the entry as a whole.

        Note:
            The area must be added to coordinator.areas BEFORE components
            are initialized. Components will be initialized lazily on first access
            to ensure the area exists in coordinator.areas first.
        """
        self.coordinator = coordinator
        self.area_name = area_name
        self.config = AreaConfig(
            coordinator,
            area_name=area_name,
            area_data=area_data,
            subentry_id=subentry_id,
        )

        # Components will be initialized lazily after area is added to coordinator.areas
        # This avoids circular dependency issues during initialization
        self._factory: EntityFactory | None = None
        self._prior: Prior | None = None
        self._purpose: Purpose | None = None
        self._entities: EntityManager | None = None
        self._health_monitor: HealthMonitor | None = None

        # Entity IDs for platform entities (set by platform modules)
        self.occupancy_entity_id: str | None = None
        self.sleep_entity_id: str | None = None
        # Whether the people who sleep here read asleep, from the sleep sensor
        # (None: it can't tell).
        self.people_say_asleep: Callable[[], bool | None] | None = None
        self.carried_entity_id: str | None = None

        # Learned from the area's tags (#788); None until a fit finds an
        # activity ready, and the rules alone decide.
        self.activity_model: ActivityModel | None = None
        # Activity detection cache
        self._activity_cache: DetectedActivity | None = None
        self._activity_cache_key: (
            tuple[
                frozenset[str],
                float,
                frozenset[tuple[str, str | None, bool]],
                tuple[int, frozenset[tuple[str, bool]]] | None,
            ]
            | None
        ) = None

    @property
    def factory(self) -> EntityFactory:
        """Get or create the EntityFactory for this area."""
        if self._factory is None:
            self._factory = EntityFactory(self.coordinator, area_name=self.area_name)
        return self._factory

    @property
    def prior(self) -> Prior:
        """Get or create the Prior instance for this area."""
        if self._prior is None:
            self._prior = Prior(
                self.coordinator, area_name=self.area_name, config=self.config
            )
        return self._prior

    @property
    def purpose(self) -> Purpose:
        """The area's Purpose, as its settings have it now.

        A settings edit updates the config in place, without a reload, so the
        cached one is rebuilt when the config no longer agrees (#1208).
        """
        purpose_value = getattr(self.config, "purpose", None)
        if self._purpose is None or self._purpose.purpose != purpose_value:
            self._purpose = Purpose(purpose=purpose_value)
        return self._purpose

    @property
    def entities(self) -> EntityManager:
        """Get or create the EntityManager for this area."""
        if self._entities is None:
            self._entities = EntityManager(self.coordinator, area_name=self.area_name)
        return self._entities

    @property
    def health_monitor(self) -> HealthMonitor:
        """Get or create the HealthMonitor for this area."""
        if self._health_monitor is None:
            area_id = self.config.area_id or self.area_name
            self._health_monitor = HealthMonitor(
                self.area_name,
                area_id,
                self.coordinator.hass,
                sensor_repairs=self.coordinator.sensor_health_repairs,
            )
        # Set on every access: the purpose can change without a reload.
        self._health_monitor.set_purpose(self.purpose.purpose)
        return self._health_monitor

    @property
    def statistics_key(self) -> str:
        """The key of the area's long-term statistics: its id, which survives a rename."""
        return self.config.area_id or self.area_name

    async def run_prior_analysis(self) -> None:
        """Run prior analysis for this area."""
        await start_prior_analysis(self.coordinator, self.area_name, self.prior)

    async def async_cleanup(self, *, removed: bool = True) -> None:
        """Clean up the area's resources.

        This should be called when the area is being removed or the
        integration is shutting down. Pass ``removed=False`` on an unload or
        shutdown so the area's pipeline repairs, and their age, survive the
        reload (#683).
        """
        # Clear prior cache first to release cached data
        if self._prior is not None:
            self._prior.clear_cache()
        # Clean up health monitor repair issues to prevent orphans
        if self._health_monitor is not None:
            self._health_monitor.cleanup(delete_repairs=removed)
        else:
            # Options updates can replace an Area before its lazy monitor is
            # accessed. Withdraw any findings its previous instance reported.
            area_key = self.config.area_id or self.area_name
            self.coordinator.sensor_health_repairs.remove_area(area_key)
            if removed:
                # Repairs kept from an earlier unload (#683) have no monitor
                # in memory to delete them.
                delete_pipeline_repairs(self.coordinator.hass, area_key)
        await self.entities.cleanup()
        self.purpose.cleanup()

    def device_info(self) -> DeviceInfo:
        """Return device info for this area.

        Returns:
            DeviceInfo for this area
        """
        # Use area_id for device identifier (stable even if area is renamed)
        # Fallback to area_name if area_id is not available
        device_identifier = self.config.area_id or self.area_name
        return DeviceInfo(
            identifiers={(DOMAIN, device_identifier)},
            name=self.config.name,
            manufacturer=DEVICE_MANUFACTURER,
            model=DEVICE_MODEL,
            sw_version=DEVICE_SW_VERSION,
            entry_type=DeviceEntryType.SERVICE,
        )

    def _base_probability(self, prior: float | None = None) -> float:
        """Calculate sensor-only occupancy probability (no activity boost).

        Combines presence probability (from strong binary indicators) with
        environmental confidence (from environmental sensors) as an additive
        update in logit space.

        This is the first phase of the two-phase probability calculation.
        Activity detection receives this value to avoid circular dependency.

        Returns:
            Probability value (0.0-1.0)
        """
        entities = self.entities.entities
        if not entities:
            return MIN_PROBABILITY

        presence = self.presence_probability(prior=prior)
        env = self.environmental_confidence()

        # Short-circuit on neutral environmental confidence. 0.5 is what
        # environmental_confidence() returns whenever the environmental channel
        # contributes nothing — no environmental sensors configured, or none of
        # them currently active. calc_combined() is continuous at that point
        # (logit(0.5) == 0, so it returns presence unchanged) — this just skips
        # a redundant logit/sigmoid round-trip.
        if env == 0.5:
            return presence

        return calc_combined(presence, env)

    def probability(self) -> float:
        """Calculate occupancy probability with the activity boost.

        Two phases:
        1. ``_base_probability()`` computes the sensor-only probability,
           from the prior in force (:meth:`area_prior`: away mode and the
           house-wide context, #584 and #690, act there).
        2. Activity detection runs against the base probability;
           a strong activity boosts in logit space.

        Returns:
            Probability value (0.0-1.0)
        """
        return self._probability_from_base(self._base_probability())

    def _probability_from_base(self, base: float) -> float:
        """Apply the activity boost and the door hold to a base probability."""
        is_occupied = base >= self.config.threshold

        activity = detect_activity(self, base_probability=base, is_occupied=is_occupied)

        if activity.activity_id in (ActivityId.UNOCCUPIED, ActivityId.IDLE):
            result = base
        else:
            # Fade the boost in above the threshold: activity is only detected
            # while ``base`` is at or above it, so a full-strength boost was
            # removed in a single step as ``base`` crossed.
            result = apply_activity_boost(
                base,
                activity.occupancy_boost,
                activity.confidence * activity_boost_fade(base, self.config.threshold),
            )
        return self._apply_door_hold(result)

    def _apply_door_hold(self, result: float) -> float:
        """Floor the probability while the closed-door hold is on (#558).

        Applied last, as a floor rather than evidence, so it never adds to
        what the sensors say and nothing can dilute it. It applies on the
        room tracker as well (#866): the tracker only hears a door when it
        opens, so once it has wrongly decided the room emptied, someone
        keeping still behind the shut door can't bring it back. The floor
        clears the switch-on level the area is actually using (a tracker's
        learned level may sit above the slider).

        On the tracker only a confirmed hold floors: motion started behind
        the shut door, or a stronger signal said someone is there. A hold
        armed only by "came through the door, then it shut" is also someone
        shutting it on their way out, and the tracker reads those better
        than an hour-long floor would.
        """
        if not self.config.closed_door_hold:
            return result
        hold = self.coordinator.door_holds.hold_for(self.area_name)
        if not isinstance(hold, DoorHold):
            return result
        if self.room_tracker() is not None and not hold.state.confirmed:
            return result
        floor = hold.floor_logit(
            dt_util.utcnow(),
            # The prior in force (away, house context), where the sensors
            # settle, not the learned one (#890).
            bias=logit(self.area_prior()),
            threshold=max(
                self.config.threshold,
                self.coordinator.room_trackers.on_threshold(self.area_name, self),
            ),
            fade_half_life=self.config.decay.half_life,
        )
        if floor is None:
            return result
        return max(result, clamp_probability(sigmoid(floor)))

    def presence_probability(
        self, prior: float | None = None, *, without_sleep: bool = False
    ) -> float:
        """Calculate presence probability from strong binary indicators.

        Uses motion, media, appliances, doors, windows, covers, power, and
        Wi-Fi client-count sensors to determine presence likelihood.

        Args:
            prior: Prior to use instead of the one in force. ``None`` uses
                :meth:`area_prior`.
            without_sleep: Leave the sleep presence sensor out, for asking
                whether the room is occupied by anything else (#895).

        Returns:
            Probability value (0.0-1.0)
        """
        entities = self.counted_entities()
        if without_sleep:
            entities = {
                eid: e
                for eid, e in entities.items()
                if e.type.input_type not in (InputType.SLEEP, InputType.CARRIED_DEVICES)
            }
        if not entities:
            return MIN_PROBABILITY

        correlations = self._get_entity_correlations()
        prior_in_force = self.area_prior() if prior is None else prior
        tracker = self.room_tracker()
        if tracker is not None:
            # On its room tracker (#743): the tracker stands in for the
            # motion and media sensors, their fades and the prior.
            return tracker_presence_probability(
                entities,
                tracker.probability,
                tracker.state.channels,
                prior=prior_in_force,
                correlations=correlations,
                threshold=self.config.threshold,
            )

        return calc_presence(
            entities,
            prior=prior_in_force,
            correlations=correlations,
            threshold=self.config.threshold,
        )

    def counted_entities(self) -> dict[str, Entity]:
        """The area's entities, without the ones that don't count for now.

        A media player on by itself in a room whose own sensors have seen no
        one, or paused for long (#1106, ``data/media_support.py``), nor its
        fade after it goes off. On the room tracker, a sleep sensor that is no
        longer on, unless :meth:`_fading_sleep_counts`.
        """
        entities = self.entities.entities
        ignored = set(self.coordinator.room_trackers.silent_media(self.area_name))
        fading = {
            eid
            for eid, e in entities.items()
            if e.type.input_type == InputType.SLEEP and e.evidence is not True
        }
        if fading and self.room_tracker() and not self._fading_sleep_counts():
            ignored |= fading
        if not ignored:
            return entities
        return {eid: e for eid, e in entities.items() if eid not in ignored}

    def _fading_sleep_counts(self) -> bool:
        """Whether a sleep sensor that went off still counts on the tracker (#1135).

        At night, as a sleeper's sensor can drop out for a while, and while
        the people's own sensors still say asleep: past the end of the sleep
        window, ours turns off for someone lying in too still for the room's
        sensors. Never while the house is away. Its strength grows as the
        prior falls, and the tracker takes the prior out again, so away
        mode's lower one made an old fade read 99%. Nor by day: the fade
        lasts hours, and an occupied room clears so low that it held an empty
        bedroom for most of them.
        """
        if self.coordinator.household.away():
            return False
        if self.people_say_asleep is not None and self.people_say_asleep():
            return True
        config = self.coordinator.integration_config
        return in_sleep_window(dt_util.utcnow(), config.sleep_start, config.sleep_end)

    def room_tracker(self) -> RoomTracker | None:
        """The area's room tracker when it is engaged, else None.

        Engaged once it has a week of history and passes its own check
        (see ``tracker/room_tracker.py``). Never for an area with decay turned
        off: there the user has asked for the room not to be held.
        """
        if not self.config.decay.enabled:
            return None
        tracker = self.coordinator.room_trackers.tracker_for(self.area_name)
        if isinstance(tracker, RoomTracker) and tracker.engaged:
            return tracker
        return None

    def environmental_confidence(self) -> float:
        """Calculate environmental support confidence.

        Uses temperature, humidity, illuminance, CO2, and other environmental
        sensors to determine how much the environment supports occupancy.

        Returns:
            Confidence value (0.0-1.0), where 0.5 is neutral
        """
        entities = self.entities.entities
        if not entities:
            return 0.5  # Neutral when no entities

        correlations = self._get_entity_correlations()

        return calc_env(entities, correlations=correlations)

    def _get_entity_correlations(self) -> dict[str, float]:
        """Get cached correlation strengths for this area.

        Returns correlations loaded asynchronously by the coordinator.

        Returns:
            Dict of entity_id -> correlation strength. Empty dict if no data.
        """
        return self.coordinator.get_cached_correlations(self.area_name)

    def area_prior(self) -> float:
        """The prior in force: P(area occupied) before any sensor evidence.

        The learned prior (``self.prior.value``) normally, and the area's
        away prior while the house is away (#584).

        Returns:
            Prior probability (0.0-1.0)
        """
        return self.coordinator.household.prior_in_force(
            self.area_name, self.prior.value, self.config.threshold
        )

    def decay(self) -> float:
        """Calculate the current decay probability (0.0-1.0) for this area.

        Returns:
            Decay probability (0.0-1.0)
        """
        entities = self.entities.entities
        if not entities:
            return 1.0

        decay_sum = sum(entity.decay.decay_factor for entity in entities.values())
        return decay_sum / len(entities)

    def tick_decay(self) -> None:
        """Tick all entity decays to update their state.

        This method should be called periodically (e.g., by the decay timer)
        to transition decay states when factors drop below threshold.
        """
        for entity in self.entities.entities.values():
            entity.decay.tick()

    def occupied(self) -> bool:
        """Return the current occupancy state (True/False) for this area.

        On its room tracker, an occupied area stays occupied until the
        probability falls below the clear level (the room trackers' latch).

        Returns:
            True if occupied, False otherwise
        """
        probability = self.probability()
        if self.room_tracker() is None:
            return probability >= self.config.threshold
        coordinator = self.coordinator
        if probability >= coordinator.room_trackers.on_threshold(self.area_name, self):
            return True
        return coordinator.room_trackers.occupied_latch(
            self.area_name
        ) and probability >= (coordinator.room_trackers.clear_threshold(self.area_name))

    def button_press_counts(self) -> bool:
        """Whether a button press is evidence right now.

        Not while the room reads occupied, which on its room tracker it can
        well below the threshold: the press adds nothing there (#1208).
        """
        return not self.occupied()

    def _tick_entry(self) -> dict[str, Any] | None:
        """This area's figures from the coordinator's latest refresh, if any."""
        # None until the first refresh, whatever the coordinator's type says.
        data: dict[str, Any] | None = self.coordinator.data
        if not data:
            return None
        entry = data.get(self.area_name)
        return cast("dict[str, Any]", entry) if isinstance(entry, dict) else None

    def tick_probability(self) -> float:
        """The probability the coordinator's latest refresh worked out.

        For what shows a refresh's result (the entities, the All Areas and
        floor figures, the Occupancy page): read from the refresh instead
        of recalculated by every reader, which cost several full
        recalculations per area per refresh. Before the first refresh it
        is ``probability()``. The integration's own logic keeps calling
        ``probability()``, as it needs the value at that moment.
        """
        entry = self._tick_entry()
        if entry is None:
            return self.probability()
        return float(entry["probability"])

    def tick_occupied(self) -> bool:
        """Whether the coordinator's latest refresh found the area occupied.

        The counterpart of :meth:`tick_probability` for :meth:`occupied`.
        """
        entry = self._tick_entry()
        if entry is None:
            return self.occupied()
        return bool(entry["occupied"])

    def detected_activity(self) -> DetectedActivity:
        """Detect the current activity in this area.

        Results are cached and recomputed only when the set of active
        entity IDs, the base probability or what an active media player
        says it is playing (which decides TV or music) changes.

        Returns:
            DetectedActivity with activity_id, confidence, and matching indicators.
        """
        active = self.entities.active_entities
        active_ids = frozenset(e.entity_id for e in active)
        media = frozenset(
            (e.entity_id, e.media_content_kind, e.media_is_tv_source)
            for e in active
            if e.type.input_type == InputType.MEDIA
        )
        base = self._base_probability()
        prob = round(base, 4)
        model = self.activity_model
        # The learned model reads every sensor it knows, unknown left out:
        # that whole snapshot is part of the key (an inactive sensor going
        # unavailable changes the answer, not the active set).
        evidence = self._learned_evidence(model) if model is not None else None
        learned_key = (
            (id(model), frozenset(evidence.items())) if evidence is not None else None
        )
        cache_key = (active_ids, prob, media, learned_key)

        if self._activity_cache_key == cache_key and self._activity_cache is not None:
            return self._activity_cache

        result = detect_activity(
            self, base_probability=base, is_occupied=base >= self.config.threshold
        )
        if (
            model is not None
            and evidence is not None
            and result.activity_id != ActivityId.UNOCCUPIED
        ):
            result = self._learned_activity(model, evidence, result)
        self._activity_cache = result
        self._activity_cache_key = cache_key
        return result

    def _learned_evidence(self, model: ActivityModel) -> dict[str, bool]:
        """Each sensor the model knows: active or not, unknown left out."""
        evidence: dict[str, bool] = {}
        for entity_id in model.entity_types:
            entity = self.entities.entities.get(entity_id)
            active = entity.evidence if entity is not None else None
            if active is not None:
                evidence[entity_id] = active
        return evidence

    def _learned_activity(
        self, model: ActivityModel, evidence: dict[str, bool], rule: DetectedActivity
    ) -> DetectedActivity:
        """The tags' answer where it is confident, else the rules' (#788).

        Only for the sensor: the probability takes its boost from the rules
        in :meth:`_probability_from_base`, so learning never moves occupancy.
        """
        purpose = self.purpose.purpose
        allowed = [
            a for a in model.ready if activity_fits_purpose(ActivityId(a), purpose)
        ]
        learned = model.predict(evidence, allowed)
        if learned is None:
            return rule
        return DetectedActivity(
            activity_id=ActivityId(learned.activity_id),
            confidence=learned.confidence,
            matching_indicators=learned.matching,
            # Not applied anywhere: occupancy reads the rules' boost.
            occupancy_boost=0.0,
        )

    def occupied_without_sleep(self, *, held: bool = False) -> bool:
        """Whether the room's presence evidence, leaving sleep out, reads occupied.

        For sleep presence outside the sleep window (#895): motion, media,
        doors, appliances and the room tracker, never the sleep sensor itself
        (it would hold the room on and so itself) nor the environmental
        sensors (a temperature reading alone can't say someone is there).

        On its room tracker the levels are the area's own, as
        :meth:`occupied`: on at the learned on level, and with ``held`` (the
        caller already on) until the clear level, so a quiet room's dipping
        belief doesn't flip it on every tick. Not the area's latch, which
        the sleep sensor's own contribution holds.

        Args:
            held: Whether the caller is already on.
        """
        probability = self.presence_probability(without_sleep=True)
        if self.room_tracker() is None:
            return probability >= self.config.threshold
        coordinator = self.coordinator
        if probability >= coordinator.room_trackers.on_threshold(self.area_name, self):
            return True
        return held and probability >= coordinator.room_trackers.clear_threshold(
            self.area_name
        )

    def threshold(self) -> float:
        """Return the current occupancy threshold (0.0-1.0) for this area.

        Returns:
            Threshold value (0.0-1.0)
        """
        return self.config.threshold
