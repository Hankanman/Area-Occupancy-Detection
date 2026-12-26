"""Area Occupancy Coordinator."""

from __future__ import annotations

# Standard library imports
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
import contextlib
from datetime import UTC, date, datetime, timedelta
import logging
import math
from typing import Any, cast

from sqlalchemy.exc import SQLAlchemyError

# Home Assistant imports
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    EVENT_HOMEASSISTANT_STOP,
    STATE_ON,
    STATE_PAUSED,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.core import (
    CALLBACK_TYPE,
    Event,
    HomeAssistant,
    State,
    callback,
    valid_entity_id,
)
from homeassistant.exceptions import ConfigEntryNotReady, HomeAssistantError
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
    floor_registry as fr,
)
from homeassistant.helpers.event import (
    async_track_entity_registry_updated_event,
    async_track_point_in_time,
    async_track_state_change_event,
)
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

# Local imports
from .area import AllAreas, Area, AreaDeviceHandle, FloorAreas
from .carried_sensor import register_known_sensors
from .config_helpers import iter_area_subentries
from .const import (
    ACCURACY_HISTORY_DAYS,
    ACCURACY_STORE_KEY_PREFIX,
    ACCURACY_STORE_VERSION,
    ACCURACY_TICK_BUFFER_MAXLEN,
    AWAY_STORE_KEY_PREFIX,
    AWAY_STORE_VERSION,
    CONF_AREA_ID,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_NAME,
    DOMAIN,
    DOOR_HOLD_STORE_KEY_PREFIX,
    DOOR_HOLD_STORE_VERSION,
    ENVIRONMENTAL_DAMPING,
    FUSION_STORE_KEY_PREFIX,
    FUSION_STORE_VERSION,
    GROUND_TRUTH_STORE_KEY_PREFIX,
    GROUND_TRUTH_STORE_VERSION,
    MAX_PRIOR,
    MIN_PRIOR,
    OBSERVED_GAP_TOLERANCE_SECONDS,
    PRESENCE_RELEASE_HALF_LIFE,
    PRIOR_FLOOR_THRESHOLD_MARGIN,
    RETIRED_STORES,
    ROOM_TRACKER_ADAPT_INTERVAL_SECONDS,
    ROOM_TRACKER_CLEAR_DEFAULT,
    ROOM_TRACKER_SAVE_INTERVAL_SECONDS,
    ROOM_TRACKER_STORE_KEY_PREFIX,
    ROOM_TRACKER_STORE_VERSION,
    SAVE_INTERVAL,
    TRANSITION_SHADOW_STORE_KEY_PREFIX,
    TRANSITION_SHADOW_STORE_VERSION,
)
from .data.config import IntegrationConfig
from .data.entity import Entity, entity_signature
from .data.entity_type import (
    BINARY_INPUT_TYPES,
    ENVIRONMENTAL_INPUT_TYPES,
    GROUND_TRUTH_INPUT_TYPES,
    NUMERIC_INPUT_TYPES,
    PRESENCE_INPUT_TYPES,
    InputType,
)
from .data.media_support import MediaSupport, PlayerLook, WayIn
from .data.purpose import AreaPurpose
from .data.sensor_kind import has_fixed_tail, sensor_kind, with_behaviour
from .health.monitor import SensorHealthRepairs
from .learning.adjacency import AdjacencySnapshot, Trajectory
from .learning.analysis import run_full_analysis
from .learning.away import AwayPrior, AwayPriorState, Home, HouseholdAway, anyone_home
from .learning.fusion import FusionLearner, FusionState, FusionTick
from .learning.ground_truth import LabelerState, LiveLabeler, holds_like_presence
from .learning.house_context import HOUSE_STATISTICS_KEY, HouseContext
from .learning.learned_state import LearnedState, correlation_strength
from .learning.likelihood_statistics import SensorHours, rekey
from .learning.metrics import AccuracyMetrics, AccuracyTally, TickSample
from .learning.occupancy_statistics import HourlyTotals, HourTotals
from .learning.old_database import delete_files, old_database_path, seed_copy_files
from .learning.prior_statistics import (
    KEYED_BY_STATISTICS_KEY,
    KEYED_MARKER,
    ZONE_STORE_KEY_PREFIX,
    PriorStatistics,
    keyed_store_data,
    zone_statistics_key,
)
from .learning.recorder_seed import RecorderSeed, async_clear_times
from .learning.removal import async_statistic_ids, async_sweep_removed
from .learning.sensor_statistics import (
    LearnableSensors,
    SensorStatistics,
    learnable_sensors,
)
from .learning.statistics_store import one_wait
from .learning.trajectory import TrajectoryTracker
from .learning.transitions import UNCONFIGURED, TransitionShadow, TransitionShadowState
from .time_utils import to_local
from .tracker.backfill import RoomInputs, RoomMedia, Series, replay
from .tracker.door_hold import DOOR_HOLD_CONFIRMING_TYPES, DoorHold, DoorHoldState
from .tracker.room_tracker import (
    GROUP_BATHROOM,
    GROUP_OTHER,
    GROUP_PASSAGEWAY,
    GROUP_SLEEPING,
    KIND_MEDIA,
    KIND_PIR,
    KIND_PRESENCE,
    STEP_SECONDS,
    RoomTracker,
    TrackerState,
    any_reading,
    is_night,
    run_adapt,
)
from .utils import evidence_value, format_area_names, fusion_logit, logit, sigmoid

_LOGGER = logging.getLogger(__name__)


def _walk_strings(value: object, found: Callable[[str], object]) -> None:
    """Call ``found`` with every string in a config structure, at any depth."""
    if isinstance(value, str):
        _ = found(value)
    elif isinstance(value, Mapping):
        for item in cast("Mapping[object, object]", value).values():
            _walk_strings(item, found)
    elif isinstance(value, list | tuple):
        for item in cast("list[object]", value):
            _walk_strings(item, found)


def _replace_strings(value: Any, old: str, new: str) -> Any:
    """A copy of a config structure with every string equal to ``old`` replaced."""
    if isinstance(value, str):
        return new if value == old else value
    if isinstance(value, Mapping):
        return {
            key: _replace_strings(item, old, new)
            for key, item in cast("Mapping[Any, Any]", value).items()
        }
    if isinstance(value, list):
        return [_replace_strings(item, old, new) for item in cast("list[Any]", value)]
    if isinstance(value, tuple):
        return tuple(
            _replace_strings(item, old, new) for item in cast("tuple[Any, ...]", value)
        )
    return value


def _motion_active(area: Area) -> bool:
    """Whether a non-stuck motion or presence sensor of the area is on (#584)."""
    return any(
        entity.type.input_type == InputType.MOTION
        and entity.evidence is True
        and getattr(entity, "is_stuck", False) is not True
        for entity in area.entities.entities.values()
    )


def _ground_truth_present(area: Area, *, include_stuck: bool = False) -> bool:
    """Return whether any of the area's ground-truth sensors is active.

    Motion, media and sleep: the evidence the learned
    priors and area transitions are built from.

    Args:
        area: The area.
        include_stuck: Count sensors flagged stuck active. The trajectory
            tracker needs this: flagging a sensor that is still on is not
            anyone leaving, and dropping it would record a departure.
    """
    return any(
        entity.evidence is True
        and entity.type.input_type in GROUND_TRUTH_INPUT_TYPES
        and (include_stuck or getattr(entity, "is_stuck", False) is not True)
        for entity in area.entities.entities.values()
    )


#: Recorded states that read as unreadable, as ``Entity.state`` treats them.
_UNREADABLE_STATES = frozenset({STATE_UNKNOWN, STATE_UNAVAILABLE, "", "NaN", "nan"})


def _channel_reading(entity: Any, state: Any) -> bool | None:
    """Read a room-tracker channel, treating unavailable media as off."""
    if state is None or state in _UNREADABLE_STATES:
        return False if entity.type.input_type == InputType.MEDIA else None
    return entity.evidence_for(state) is True


def _channel_on(entity: Any) -> bool | None:
    """A room tracker channel's raw state, without the motion timeout.

    An unreadable entity stays unknown; unavailable media is off, and a
    sensor flagged stuck active is off.
    """
    if getattr(entity, "is_stuck", False) is True:
        return False
    reading = entity.evidence
    if reading is None and entity.type.input_type == InputType.MEDIA:
        return False
    return reading


def _raw_activity(
    area: Area, media: Mapping[str, bool | None] | None = None
) -> bool | None:
    """Whether a neighbour's sensors are on; None when none can be read.

    One dead sensor doesn't hide what the room's others say. ``media`` is
    what its players say (:meth:`AreaOccupancyCoordinator.media_readings`):
    one that came on by itself is no one next door either, so it mustn't pass
    for someone walking between the rooms (#1106).
    """
    says = media or {}
    return any_reading(
        says[entity.entity_id] if entity.entity_id in says else _channel_on(entity)
        for entity in area.entities.entities.values()
        if entity.type.input_type in (InputType.MOTION, InputType.MEDIA)
    )


# Presence types whose "active" state is a standing condition (a door left open,
# a lock or window in its usual state, a cover raised, a phone left on a desk)
# rather than a sign of someone being there right now. They can sit active all
# day, so they don't count as explaining why an area is on.
_STANDING_STATE_INPUT_TYPES = frozenset(
    {
        InputType.DOOR,
        InputType.LOCK,
        InputType.WINDOW,
        InputType.COVER,
        InputType.CARRIED_DEVICES,
    }
)


_DOOR_OPEN_STATES = frozenset({"on", "open"})
_DOOR_CLOSED_STATES = frozenset({"off", "closed"})


# Device classes of a motion channel that report the room itself, so one on
# a door sensor's device is not that door's own swing detector.
_ROOM_PRESENCE_DEVICE_CLASSES = frozenset({"presence", "occupancy"})


def _is_door_motion_channel(entity: Any, door_devices: set[str]) -> bool:
    """Whether a motion entity is a door sensor's own swing channel (#558).

    It shares a device with one of the area's doors and does not report
    room presence or occupancy (a "moving" or vibration entity does not).
    """
    return (
        entity.type.input_type == InputType.MOTION
        and entity.device_id in door_devices
        and entity.ha_device_class not in _ROOM_PRESENCE_DEVICE_CLASSES
    )


def _doors(area: Area) -> list[Entity]:
    """The area's door sensors."""
    return [
        entity
        for entity in area.entities.entities.values()
        if entity.type.input_type == InputType.DOOR
    ]


def _door_motion(area: Area) -> frozenset[str]:
    """The area's motion entities that report a door, not the room (#558)."""
    devices = {
        device_id for door in _doors(area) if (device_id := door.device_id) is not None
    }
    return frozenset(
        entity.entity_id
        for entity in area.entities.entities.values()
        if _is_door_motion_channel(entity, devices)
    )


def _doors_open(states: Iterable[str]) -> bool | None:
    """Whether an area's doors are open: True, False, or None if unreadable.

    Open wins (one open door releases the hold whatever the others read).
    Otherwise a door that isn't plainly closed, such as ``unknown``,
    ``unavailable`` or mid-travel, makes the answer None: it must neither
    arm a closed-door hold nor release one.
    """
    seen_unknown = False
    for state in states:
        if state in _DOOR_OPEN_STATES:
            return True
        if state not in _DOOR_CLOSED_STATES:
            seen_unknown = True
    return None if seen_unknown else False


def _door_reading(state: Any) -> bool | None:
    """One door's state as the hold reads it: open, closed or unreadable."""
    return _doors_open([str(state.state)] if state is not None else ["unavailable"])


def _area_is_fading(area: Area) -> bool:
    """Return whether the area is on only because sensors are fading out.

    True when some sensor is decaying and no sensor that says someone is
    there right now is active. Environmental sensors don't count as active
    (they can only add support to a presence reading, never hold a room on),
    and neither do standing-state sensors: a temperature sensor whose range
    covers the room's everyday readings, or a door left open, is "active" all
    day and would hide every fade, so the whole decay tail after motion read
    as a false "on" in the accuracy numbers.
    """
    return bool(area.entities.decaying_entities) and not any(
        entity.evidence is True
        and entity.type.input_type in PRESENCE_INPUT_TYPES
        and entity.type.input_type not in _STANDING_STATE_INPUT_TYPES
        for entity in area.entities.active_entities
    )


class AccuracyStore(Store[dict[str, dict[str, Any]]]):
    """Store for the daily accuracy tallies.

    v1 kept one rates snapshot a day. Rates can't be pooled into a longer
    figure, so the upgrade drops them and starts the tallies afresh; the
    hook must exist, or ``Store.async_load`` raises on the version change.
    """

    async def _async_migrate_func(
        self,
        old_major_version: int,
        old_minor_version: int,
        old_data: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        return {}


class AreaOccupancyCoordinator(DataUpdateCoordinator[dict[str, Any]]):
    """Manage fetching and combining data for area occupancy."""

    def __init__(self, hass: HomeAssistant, config_entry: ConfigEntry) -> None:
        """Initialize the coordinator."""
        super().__init__(
            hass,
            _LOGGER,
            name=DEFAULT_NAME,
            update_interval=None,
            setup_method=self.setup,
            update_method=self.update,
        )
        self.config_entry = config_entry
        self.entry_id = config_entry.entry_id
        # What was learned, restored at startup until the analysis has run (#721).
        self.learned_state: LearnedState = LearnedState(hass, self.entry_id)
        # Where statistics that have never been counted start from: the
        # recorder's history, kept while an analysis needs it.
        self._seed_source: RecorderSeed | None = None

        # Integration-level configuration (global settings for entire integration)
        self.integration_config = IntegrationConfig(self, config_entry)
        self.sensor_health_repairs = SensorHealthRepairs(hass)

        # Multi-area architecture: dict[str, Area] keyed by area name
        self.areas: dict[str, Area] = {}
        self._area_handles: dict[str, AreaDeviceHandle] = {}

        # All Areas aggregator (lazy initialization)
        self._all_areas: AllAreas | None = None

        # Floor-based aggregators keyed by floor ID.
        self._floor_aggregators: dict[str, FloorAreas] = {}

        # Per-area state listeners (area_name -> callback)
        self._area_state_listeners: dict[str, CALLBACK_TYPE] = {}
        self._global_decay_timer: CALLBACK_TYPE | None = None
        self._analysis_timer: CALLBACK_TYPE | None = None
        self._save_timer: CALLBACK_TYPE | None = None
        self._setup_complete: bool = False
        # Set while what's in memory came from the Stores, so a save can't
        # put a half set up or torn down coordinator over them.
        self._stores_loaded: bool = False
        self._analysis_running: bool = False
        self._cached_correlations: dict[str, dict[str, float]] = {}
        # Most recent full-analysis duration in milliseconds, written by
        # learning.analysis.run_full_analysis at the end of each pipeline run.
        # Read by HealthMonitor.check_pipeline_health to flag slow analysis.
        self._last_analysis_duration_ms: float | None = None
        # Set to True by the EVENT_HOMEASSISTANT_STOP listener so the
        # in-flight analysis pipeline (and the sync correlation work it
        # dispatches to the executor) can bail at the next loop boundary
        # instead of riding through HA's "final writes shutdown stage".
        # Read by learning.analysis.run_full_analysis and its loops.
        self._stop_requested: bool = False
        # Cancels the startup deferral of the first analysis (#881).
        self._at_started_remove: CALLBACK_TYPE | None = None
        self._stop_listener_remove: CALLBACK_TYPE | None = None

        # The trajectory tracker records departures across the household
        # (where each person was before the area they're in now).
        # ``_ground_truth_presence`` holds whether each area's ground-truth
        # sensors were active on the previous tick, which is how ``update``
        # spots a departure.
        self._trajectory_tracker = TrajectoryTracker()
        self._ground_truth_presence: dict[str, bool] = {}
        # In-memory adjacency index + transition counts. ``update`` runs on
        # every sensor state change, so it is kept ready here;
        # ``async_load_adjacency_snapshot`` rebuilds it whenever it can
        # change (setup, options update, area purge, hourly analysis).
        self._adjacency_snapshot = AdjacencySnapshot()
        # Trust-score epic (#499), shadow mode: rolling per-area tick
        # observations scored hourly against motion-confirmed ground
        # truth. maxlen bounds memory to ~24h at the 10s decay cadence.
        # Nothing here feeds back into probability or thresholds.
        self._accuracy_ticks: dict[str, deque[TickSample]] = {}
        self._accuracy_metrics: dict[str, AccuracyMetrics] = {}
        # Spans the away-mode entity was on over the learning window,
        # refreshed before each prior recalculation; prior learning leaves
        # them out (#574/#584). Empty without an away-mode entity.
        self.away_spans: list[tuple[datetime, datetime]] = []
        # The seconds behind the above, one tally per local day, persisted
        # so a month's accuracy survives restarts (the tick window is
        # memory-only), and how far each area's ticks have been tallied.
        self._accuracy_days: dict[str, dict[str, AccuracyTally]] = {}
        self._accuracy_scored_until: dict[str, datetime] = {}
        self._accuracy_store: Store[dict[str, dict[str, Any]]] = AccuracyStore(
            hass,
            ACCURACY_STORE_VERSION,
            f"{ACCURACY_STORE_KEY_PREFIX}.{self.entry_id}",
        )
        # The prior's hourly statistics (#500): occupied and observed time,
        # accumulated each tick and kept in the recorder's long-term
        # statistics; the hourly analysis computes the prior from them.
        self.prior_statistics: PriorStatistics = PriorStatistics(hass, self.entry_id)
        # The likelihoods' hourly statistics (#500), per learnable sensor.
        self.sensor_statistics: SensorStatistics = SensorStatistics(hass, self.entry_id)
        # The zones' prior statistics (All Areas and each floor, #557):
        # anyone in the zone, while every member is watched.
        self.zone_statistics: PriorStatistics = PriorStatistics(
            hass, self.entry_id, ZONE_STORE_KEY_PREFIX
        )
        # When each area last had a motion sensor reporting, for observed
        # time (gaps up to OBSERVED_GAP_TOLERANCE_SECONDS are bridged).
        self._motion_reported_at: dict[str, datetime] = {}
        # Live ground-truth labellers (#603): label each tick by the same
        # rule the recorder seed applies after the fact.
        self._labelers: dict[str, LiveLabeler] = {}
        # Each motion sensor's kind (PIR or presence) and why, read from the
        # device (data.sensor_kind); cleared when the entity registry changes.
        self._sensor_kinds: dict[str, tuple[str, str]] = {}
        self._ground_truth_store: Store[dict[str, dict[str, Any]]] = Store(
            hass,
            GROUND_TRUTH_STORE_VERSION,
            f"{GROUND_TRUTH_STORE_KEY_PREFIX}.{self.entry_id}",
        )
        # The room tracker (#743): each area's "is anyone still here?" in
        # place of its decay, once engaged (tracker/room_tracker.py).
        self._room_trackers: dict[str, RoomTracker] = {}
        self._room_tracker_store: Store[dict[str, dict[str, Any]]] = Store(
            hass,
            ROOM_TRACKER_STORE_VERSION,
            f"{ROOM_TRACKER_STORE_KEY_PREFIX}.{self.entry_id}",
        )
        self._room_tracker_saved: datetime | None = None
        self._room_tracker_adapting: bool = False
        # Which of each area's media players count (#1106). Not saved.
        self._media_support: dict[str, MediaSupport] = {}
        #: Per area, how many times its tracker was reset (so a backfill
        #: started before a reset doesn't install after it).
        self._room_tracker_resets: dict[str, int] = {}
        # Each area's decision last tick: an engaged area stays occupied
        # until its probability falls below the clear level.
        self._occupied_latch: dict[str, bool] = {}
        # Closed-door holds (#558), persisted so a restart keeps a hold.
        self._door_holds: dict[str, DoorHold] = {}
        # Motion sensors' clear times in seconds (#868), from the recorder.
        self.motion_clear_times: dict[str, float] = {}
        # Areas whose Wasp in Box sensor the platform created; when the
        # setting changes, the entry reloads to add or remove it (#705).
        self.wasp_sensor_areas: set[str] = set()
        self._door_hold_store: Store[dict[str, dict[str, Any]]] = Store(
            hass,
            DOOR_HOLD_STORE_VERSION,
            f"{DOOR_HOLD_STORE_KEY_PREFIX}.{self.entry_id}",
        )
        # Live transition counts (#603), fed every area's latest label.
        self._latest_labels: dict[str, bool] = {}
        # Each area's observed flag this tick, for the zones' statistics.
        self._latest_observed: dict[str, bool] = {}
        self._transition_shadow = TransitionShadow()
        self._transition_shadow_store: Store[dict[str, Any]] = Store(
            hass,
            TRANSITION_SHADOW_STORE_VERSION,
            f"{TRANSITION_SHADOW_STORE_KEY_PREFIX}.{self.entry_id}",
        )
        # Away mode (#584): whether the house reads away, and each area's
        # learned away prior, used in place of its prior while it does.
        self._household: HouseholdAway = HouseholdAway()
        # House-wide context (#690): per-area counts by context cell, which
        # shift each area's prior, and house-wide hourly statistics.
        self.house_context: HouseContext = HouseContext(hass, self.entry_id)
        # Whether the house read away, and each area's context shift, at the
        # last published refresh, so the decay timer can publish when either
        # changes with no sensor event.
        self._published_away: bool = False
        self._published_shifts: dict[str, float] = {}
        # Each area's last non-stuck motion, for its away prior.
        self._last_area_motion: dict[str, datetime] = {}
        self._away_priors: dict[str, AwayPrior] = {}
        self._away_store: Store[dict[str, dict[str, Any]]] = Store(
            hass,
            AWAY_STORE_VERSION,
            f"{AWAY_STORE_KEY_PREFIX}.{self.entry_id}",
        )
        # Learned fusion (#501): per-area training ticks (sparse per-entity
        # features) and per-area learners. While an area's gate is open its
        # sensors carry their learned weights (apply_learned_fusion).
        self._fusion_ticks: dict[str, deque[FusionTick]] = {}
        self._fusion_learners: dict[str, FusionLearner] = {}
        # The local date the gates were last checked. A gate only changes
        # with the scores (each analysis) or the date (its 14-day window),
        # so a new day re-checks them before the next tick uses a weight.
        self._fusion_gate_date: date | None = None
        self._fusion_store: Store[dict[str, dict[str, Any]]] = Store(
            hass,
            FUSION_STORE_VERSION,
            f"{FUSION_STORE_KEY_PREFIX}.{self.entry_id}",
        )

    def _by_area_name(
        self, stored: Mapping[str, Any] | None, names_then: Mapping[str, str]
    ) -> dict[str, Any]:
        """A per-area Store's entries for the configured areas, by name.

        Stores are keyed by area id (#1052). One without the marker was saved
        by 2026.12.x or earlier, keyed by the name each area had at the time:
        ``names_then`` (from the learned state) says which area that was, so
        a rename or a swap of names keeps each area its own entry.
        """
        stored = stored or {}
        keyed = stored.get(KEYED_MARKER) == KEYED_BY_STATISTICS_KEY
        taken = set(names_then.values())
        found: dict[str, Any] = {}
        for name, key in self._area_statistics_keys().items():
            if keyed:
                lookup = key
            else:
                # An area with no recorded name goes by its current one,
                # unless that name was another area's when the file was saved.
                lookup = names_then.get(key) or (None if name in taken else name)
            if lookup is not None and lookup in stored:
                found[name] = stored[lookup]
        return found

    @property
    def _can_save(self) -> bool:
        """Whether the Stores may be written from what is in memory.

        Not before they have all been read, nor after shutdown: Home
        Assistant shuts a coordinator down a second time once its areas are
        gone, and saving then would empty them (#1052).
        """
        return self._stores_loaded and bool(self.areas)

    def _by_area_id(self, by_name: Mapping[str, Any]) -> dict[str, Any]:
        """A per-area Store's data as saved: keyed by area id, and marked.

        An entry whose area has no known id is left out, never written under
        its name: the marker says every key is an id.
        """
        ids = self._area_ids()
        return keyed_store_data(
            {ids[name]: data for name, data in by_name.items() if name in ids}
        )

    def _area_ids(self) -> dict[str, str]:
        """Each loaded area's name to its area id."""
        return {
            name: area.config.area_id
            for name, area in self.areas.items()
            if area.config.area_id
        }

    async def _async_restore_transitions(self, names_then: Mapping[str, str]) -> None:
        """Restore the live transition counts (#603), back under area names.

        An area that isn't configured is marked (``UNCONFIGURED``), so it
        can't be taken for one with the same name, until the sweep for
        removed areas forgets it.
        """
        stored = await self._transition_shadow_store.async_load()
        if not stored:
            return
        shadow = TransitionShadow(TransitionShadowState.from_dict(stored))
        ids = self._area_statistics_keys()
        names = {key: name for name, key in ids.items()}

        def name_of(key: str) -> str:
            area_id = key.removeprefix(UNCONFIGURED)
            return names.get(area_id, UNCONFIGURED + area_id)

        if stored.get(KEYED_MARKER) == KEYED_BY_STATISTICS_KEY:
            shadow.rekey(name_of)
        else:
            # Name to id then; where two areas had one name, a configured
            # area wins over a leftover.
            ids_then = {
                name: key
                for key, name in sorted(
                    names_then.items(), key=lambda item: item[0] in names
                )
            }

            def name_now(old: str) -> str:
                if old.startswith(UNCONFIGURED):
                    return name_of(old)
                area_id = ids_then.get(old)
                # An area with no recorded name goes by its current one.
                if area_id is None and ids.get(old) not in names_then:
                    area_id = ids.get(old)
                # 2026.12.x, gone back to, saves the ids it finds here as if
                # they were names, beside its own (#1065).
                if area_id is None and old in names:
                    area_id = old
                # No area known by it: "?" can't be in an area id.
                return name_of(f"?{old}" if area_id is None else area_id)

            shadow.rekey(name_now)
        self._transition_shadow = shadow

    async def _async_restore_learned_state(self) -> None:
        """Put back what was learned before this start (#721).

        From the learned-state Store, which every save keeps current and
        which was loaded at the start of ``setup``. Whatever it lacks is
        learned from the statistics, seeded from the recorder.
        """
        restored = 0
        for area in self.areas.values():
            if self.learned_state.restore(area):
                restored += 1
                self._cached_correlations[area.area_name] = (
                    self.learned_state.correlations(area.statistics_key)
                )
        _LOGGER.debug("Restored learned state for %d area(s)", restored)

    async def _async_delete_seed_copies(self) -> None:
        """Delete a copy of the old database that 2026.12's upgrade left (#721)."""
        _, errors = await self.hass.async_add_executor_job(
            delete_files, seed_copy_files(self.hass)
        )
        for err in errors:
            _LOGGER.warning("Could not delete a leftover seed database: %s", err)

    def _nothing_learned(self) -> bool:
        """Whether no Store holds what an area learned.

        So for a new install, an upgrade from a release that learned in the
        old database, or a home whose Stores were lost.
        """
        return not self.learned_state.loaded and not any(
            any(self._halves_seeded(name)) for name in self.areas
        )

    async def _async_explain_old_database(self) -> None:
        """Say why learning starts again beside an old database.

        For a home that skipped 2026.12, the only release that read it. A
        home with statistics didn't, and learns on from them without its
        Stores; if they can't be read, nothing is said.
        """
        path = old_database_path(self.hass)
        if not await self.hass.async_add_executor_job(path.is_file):
            return
        try:
            # One small read, and no wait: this is part of the start.
            if await async_statistic_ids(self.hass, settle=False):
                return
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.debug("Could not look for earlier statistics: %s", err)
            return
        _LOGGER.warning(
            "This version can't read what Area Occupancy Detection learned "
            "before 2026.12, kept in %s. Learning starts again from the "
            "history in Home Assistant's recorder; your areas and settings "
            "are unchanged, and the file is left as it is. To keep the old "
            "learning instead, restore a backup made before this update, "
            "install 2026.12.3, leave it running for a few hours, then "
            "update again",
            path,
        )

    def seed_source(self) -> RecorderSeed:
        """Where seeds come from, opened on first use."""
        if self._seed_source is None:
            self._seed_source = RecorderSeed(self)
        return self._seed_source

    async def async_close_seed_source(self) -> None:
        """Drop what seeding read, once an analysis is done with it."""
        source, self._seed_source = self._seed_source, None
        if source is not None:
            await source.async_close()

    def set_correlations(self, area_name: str, correlations: dict[str, float]) -> None:
        """Replace an area's correlation multipliers (from the statistics)."""
        self._cached_correlations[area_name] = correlations

    def forget_correlations(self, area_name: str) -> None:
        """Drop an area's correlation multipliers (its history was purged)."""
        _ = self._cached_correlations.pop(area_name, None)

    def get_cached_correlations(self, area_name: str) -> dict[str, float]:
        """Return cached correlation strengths for the given area.

        Args:
            area_name: Name of the area to get correlations for

        Returns:
            Dict of entity_id -> correlation strength. Empty dict if no data.
        """
        return self._cached_correlations.get(area_name, {})

    def _load_areas_from_config(
        self, target_dict: dict[str, Area] | None = None
    ) -> list[str]:
        """Load areas from the config entry's area subentries.

        Reads one area configuration per ``SUBENTRY_TYPE_AREA`` subentry;
        the ``CONF_AREAS`` list it used to read is gone as of CONF_VERSION 19.

        Args:
            target_dict: Optional dict to load areas into. If None, loads into self.areas.

        Returns:
            List of area_ids that were not found in the Home Assistant registry
            (orphaned areas whose HA area was deleted).
        """
        # Use target_dict if provided, otherwise use self.areas
        areas_dict = target_dict if target_dict is not None else self.areas
        orphaned_area_ids: list[str] = []

        area_reg = ar.async_get(self.hass)

        for subentry_id, area_data in iter_area_subentries(self.config_entry):
            area_id = area_data.get(CONF_AREA_ID)

            if not area_id:
                _LOGGER.warning("Skipping area config without area ID")
                continue

            # Validate that area ID exists in Home Assistant.
            area_entry = area_reg.async_get_area(area_id)
            if not area_entry:
                _LOGGER.warning(
                    "Area ID '%s' not found in Home Assistant registry. "
                    "Area may have been deleted. Skipping.",
                    area_id,
                )
                orphaned_area_ids.append(area_id)
                continue

            # Resolve area name from ID.
            area_name = area_entry.name

            # Check for duplicate area names.
            if area_name in areas_dict:
                _LOGGER.warning("Duplicate area name %s, skipping", area_name)
                continue

            # Create Area for this area.
            areas_dict[area_name] = Area(
                coordinator=self,
                area_name=area_name,
                area_data=area_data,
                subentry_id=subentry_id,
            )
            self.get_area_handle(area_name).attach(areas_dict[area_name])
            _LOGGER.debug("Loaded area: %s (ID: %s)", area_name, area_id)

        return orphaned_area_ids

    def get_area_handle(self, area_name: str) -> AreaDeviceHandle:
        """Return a stable handle for the requested area."""
        handle = self._area_handles.get(area_name)
        if handle is None:
            handle = AreaDeviceHandle(self, area_name)
            self._area_handles[area_name] = handle
        return handle

    def get_area(self, area_name: str | None = None) -> Area | None:
        """Get area by name, or return first area if None.

        Args:
            area_name: Optional area name, None returns first area

        Returns:
            Area instance (always returns first area when area_name is None),
            or None if the specified area_name doesn't exist or no areas exist
        """
        if area_name is None:
            # Return first area (at least one area always exists in normal operation)
            # Handle empty case for tests/edge cases
            if not self.areas:
                return None
            return next(iter(self.areas.values()))
        return self.areas.get(area_name)

    def get_area_names(self) -> list[str]:
        """Get list of all configured area names."""
        return list(self.areas.keys())

    def get_all_areas(self) -> AllAreas:
        """Get or create the AllAreas aggregator instance.

        Returns:
            AllAreas instance for aggregating data across all areas
        """
        if self._all_areas is None:
            self._all_areas = AllAreas(self)
        return self._all_areas

    def _build_floor_aggregators(self) -> None:
        """Discover floors from configured areas and create FloorAreas aggregators."""
        area_reg = ar.async_get(self.hass)
        floor_reg = fr.async_get(self.hass)

        seen_floors: dict[str, str] = {}  # floor_id -> floor_name
        for area in self.areas.values():
            if not area.config.area_id:
                continue
            area_entry = area_reg.async_get_area(area.config.area_id)
            if (
                area_entry
                and area_entry.floor_id
                and area_entry.floor_id not in seen_floors
            ):
                floor_entry = floor_reg.async_get_floor(area_entry.floor_id)
                if floor_entry:
                    seen_floors[area_entry.floor_id] = floor_entry.name

        self._floor_aggregators = {
            floor_id: FloorAreas(self, floor_id, floor_name)
            for floor_id, floor_name in seen_floors.items()
        }

        if self._floor_aggregators:
            _LOGGER.debug(
                "Built %d floor aggregator(s): %s",
                len(self._floor_aggregators),
                ", ".join(f.floor_name for f in self._floor_aggregators.values()),
            )

    def get_floor_aggregators(self) -> dict[str, FloorAreas]:
        """Return floor-based aggregators keyed by floor_id."""
        return self._floor_aggregators

    def zone_members(self) -> dict[str, tuple[AllAreas | FloorAreas, list[str]]]:
        """Each zone with its member area names, by zone key (#557).

        The key names the zone's statistics and survives renaming it:
        ``all_areas``, or ``floor_<floor id>``.
        """
        zones: dict[str, tuple[AllAreas | FloorAreas, list[str]]] = {}
        all_areas = self.get_all_areas()
        zones["all_areas"] = (all_areas, [a.area_name for a in all_areas.areas()])
        for floor_id, floor in self._floor_aggregators.items():
            zones[f"floor_{floor_id}"] = (floor, [a.area_name for a in floor.areas()])
        return {key: zone for key, zone in zones.items() if zone[1]}

    def zone_statistics_key(self, zone_key: str) -> str:
        """The statistics key of a zone's series, clear of every area's."""
        return zone_statistics_key(
            zone_key, {area.statistics_key for area in self.areas.values()}
        )

    def _prune_learned_state(self) -> None:
        """Forget saved state of areas no longer configured.

        An area removed while AOD wasn't running would otherwise get its old
        state back if it were added again. Keyed by area id, so an area that
        was only renamed keeps its state.
        """
        configured = {area.statistics_key for area in self.areas.values()}
        for key in list(self.learned_state.areas):
            if key not in configured:
                self.learned_state.forget(key)

    def _capture_learned_state(self) -> None:
        """Record every area's live learned state for the next start."""
        for area_name, area in self.areas.items():
            self.learned_state.capture(
                area, self._cached_correlations.get(area_name, {})
            )

    @property
    def setup_complete(self) -> bool:
        """Return whether setup is complete."""
        return self._setup_complete

    @property
    def last_analysis_duration_ms(self) -> float | None:
        """Return the most recent full-analysis duration in milliseconds, if any."""
        return self._last_analysis_duration_ms

    @property
    def stop_requested(self) -> bool:
        """Return whether HA has signalled shutdown.

        The analysis pipeline and the sync correlation loops poll this so
        they can bail at the next loop boundary instead of riding through
        HA's "final writes shutdown stage" and tripping its
        ``Thread … is still running at shutdown`` warning.
        """
        return self._stop_requested

    async def _on_homeassistant_stop(self, _event: Event) -> None:
        """Handle HA's ``EVENT_HOMEASSISTANT_STOP``.

        Setting the flag is enough for the analysis pipeline (which polls
        it inside long-running sync work). Cancelling timers here too
        prevents a fresh callback from kicking off save / decay work after
        HA has already entered shutdown but before ``async_shutdown``
        runs. The ``_handle_*_timer`` handlers also poll the flag — that
        catches the race where a callback is already in-flight when this
        runs (we can't yank it from the loop, but we can stop it from
        rearming and from starting new executor work).
        """
        self._stop_requested = True
        if self._analysis_timer is not None:
            self._analysis_timer()
            self._analysis_timer = None
        if self._global_decay_timer is not None:
            self._global_decay_timer()
            self._global_decay_timer = None
        # Cancel the periodic save too, and have ``_handle_save_timer``
        # return early on the flag: the final save is made here.
        if self._save_timer is not None:
            self._save_timer()
            self._save_timer = None
        # HA does not unload config entries when it stops, so this is the
        # only chance to keep what was learned since the last periodic save.
        await self.async_save_stores()
        _LOGGER.info(
            "Saved learned state before Home Assistant stopped, for areas: %s",
            format_area_names(self),
        )

    # --- Public Methods ---
    def _validate_areas_configured(self) -> None:
        """Validate that at least one area is configured.

        Raises:
            HomeAssistantError: If no areas are configured
        """
        if not self.areas:
            raise HomeAssistantError("No areas configured")

    def _reconcile_entity_state(self) -> None:
        """Reconcile restored entity state with current HA sensor states.

        After restoring saved state, entities may have stale decay and
        evidence state from the previous session.  This method:
        1. Ticks all decays so that any that have expired are resolved.
        2. Calls has_new_evidence() on every entity so that previous_evidence
           is reconciled against the live HA state.
        """
        for area in self.areas.values():
            # Resolve expired decays immediately
            area.tick_decay()
            # Reconcile previous_evidence with current HA state
            for entity in area.entities.entities.values():
                entity.has_new_evidence()

    async def setup(self) -> None:
        """Initialize the coordinator and its components (fast startup mode)."""
        try:
            # Load areas from config entry
            orphaned_area_ids = self._load_areas_from_config()

            # What was learned, keyed by area id: read before the orphan
            # cleanup, which looks removed areas' names and sensors up in it.
            await self.learned_state.async_load()
            # For Stores still keyed by name: the name each area had at the
            # last save before they were keyed by id, read before the pruning
            # and capture below, and kept from then on.
            if not self.learned_state.legacy_names:
                self.learned_state.legacy_names = {
                    key: str(saved["name"])
                    for key, saved in self.learned_state.areas.items()
                    if saved.get("name")
                } or {key: name for name, key in self._area_statistics_keys().items()}
            names_then = self.learned_state.legacy_names

            # Clean up areas whose HA area was deleted (removes config, device,
            # entities and statistics so the user isn't left with orphans)
            if orphaned_area_ids:
                await self._cleanup_orphaned_areas(orphaned_area_ids)
            self._prune_learned_state()

            self._validate_areas_configured()
            register_known_sensors(self.hass, self.config_entry, self.areas.values())

            await self.sensor_health_repairs.async_load()

            # The online prior and shadow likelihoods were removed in
            # 2026.12.1 (#745): statistics are the only source. Delete
            # their Stores.
            await self._async_remove_retired_stores()

            # Restore the prior statistics' hours in progress (#500)
            # Keyed by each area's id, so a rename keeps them (#892).
            await self.prior_statistics.async_load(self._area_statistics_keys())
            await self.sensor_statistics.async_load(self._area_statistics_keys())
            # The house-wide context counts and hour in progress (#690)
            await self.house_context.async_load(self._area_statistics_keys())

            # Restore the daily accuracy tallies (#499) for known areas
            stored_accuracy = self._by_area_name(
                await self._accuracy_store.async_load(), names_then
            )
            for area_name in self.areas:
                stored = cast("object", stored_accuracy.get(area_name))
                if not isinstance(stored, dict):
                    continue
                stored = cast("dict[str, Any]", stored)
                days = stored.get("days")
                if isinstance(days, dict):
                    self._accuracy_days[area_name] = {
                        day: AccuracyTally.from_dict(tally)
                        for day, tally in days.items()
                        if isinstance(tally, dict)
                    }
                scored_until = dt_util.parse_datetime(
                    str(stored.get("scored_until") or "")
                )
                if scored_until is not None:
                    self._accuracy_scored_until[area_name] = scored_until

            # Restore the live ground-truth labellers (#603) for known areas
            stored_labels = self._by_area_name(
                await self._ground_truth_store.async_load(), names_then
            )
            for area_name in self.areas:
                if area_name in stored_labels:
                    self._labelers[area_name] = LiveLabeler(
                        LabelerState.from_dict(stored_labels[area_name])
                    )

            await self._restore_door_state(names_then)
            await self._async_restore_transitions(names_then)

            # Restore the learned away priors (#584) for known areas
            stored_away = self._by_area_name(
                await self._away_store.async_load(), names_then
            )
            for area_name in self.areas:
                if area_name in stored_away:
                    restored = AwayPriorState.from_dict(stored_away[area_name])
                    # Downtime isn't away time: credit nothing for it (#891).
                    restored.last_tick = None
                    self._away_priors[area_name] = AwayPrior(restored)

            # Restore learned fusion (#501) for known areas, and hand the
            # sensors of any area whose gate is open their learned weights.
            stored_fusion = self._by_area_name(
                await self._fusion_store.async_load(), names_then
            )
            for area_name in self.areas:
                if area_name in stored_fusion:
                    self._fusion_learners[area_name] = FusionLearner(
                        FusionState.from_dict(stored_fusion[area_name])
                    )
                _ = self.apply_learned_fusion(area_name)

            _LOGGER.info(
                "Initializing Area Occupancy for %d area(s): %s",
                len(self.areas),
                ", ".join(self.areas.keys()),
            )

            # Priors, likelihoods, decay and evidence as they were (#721).
            await self._async_delete_seed_copies()
            nothing_learned = self._nothing_learned()
            await self._async_restore_learned_state()
            # Reconcile restored entity state with current HA reality: the
            # saved decay and evidence date from before the restart.
            self._reconcile_entity_state()

            # Record every area as it is now (saved below).
            self._capture_learned_state()
            await self.async_load_adjacency_snapshot()

            # Track entity state changes for all areas
            all_entity_ids = []
            for area in self.areas.values():
                all_entity_ids.extend(area.entities.entity_ids)

            # Remove duplicates
            all_entity_ids = list(set(all_entity_ids))
            await self.track_entity_state_changes(all_entity_ids)

            # Start timers only after everything is ready
            self._start_decay_timer()
            self._start_save_timer()
            # Analysis timer is async and runs in background
            await self._start_analysis_timer()

            # Wire up an early shutdown signal so an in-flight analysis
            # pipeline can bail before HA's "final writes shutdown stage"
            # rather than after, which is what triggered the
            # ``Task … was still running after final writes shutdown stage``
            # warning users were seeing on restart.
            if self._stop_listener_remove is None:
                self._stop_listener_remove = self.hass.bus.async_listen_once(
                    EVENT_HOMEASSISTANT_STOP, self._on_homeassistant_stop
                )

            # Build floor-based aggregators from area floor assignments
            self._build_floor_aggregators()
            await self.zone_statistics.async_load(
                {key: self.zone_statistics_key(key) for key in self.zone_members()}
            )

            # Every Store has been read: from here they may be saved. Save now,
            # so a crash before the first periodic save loses nothing. A
            # failed save isn't fatal: the periodic save tries again.
            self._stores_loaded = True
            try:
                await self.async_save_transition_shadow()
                await self.async_save_ground_truth()
                await self.async_save_room_trackers()
                await self.async_save_door_holds()
                await self.async_save_away_priors()
                await self.async_save_accuracy_history()
                await self.async_save_fusion_state()
                await self.learned_state.async_save()
            except (HomeAssistantError, OSError) as err:
                _LOGGER.warning("Could not save the learned state: %s", err)
            else:
                # Once: the next start finds the Store just written.
                if nothing_learned:
                    await self._async_explain_old_database()

            # Mark setup as complete before initial refresh to prevent debouncer conflicts
            self._setup_complete = True

            # Log initialization summary
            total_entities = sum(
                len(area.entities.entities) for area in self.areas.values()
            )
            _LOGGER.info(
                "Successfully initialized %d area(s) with %d total entities",
                len(self.areas),
                total_entities,
            )
        except HomeAssistantError as err:
            self._cancel_timers_and_listeners()
            _LOGGER.error("Failed to set up coordinator: %s", err)
            raise ConfigEntryNotReady(f"Failed to set up coordinator: {err}") from err
        except (OSError, RuntimeError) as err:
            self._cancel_timers_and_listeners()
            _LOGGER.exception("Unexpected error during coordinator setup")
            raise ConfigEntryNotReady(f"Setup failed: {err}. Will retry.") from err
        except Exception:
            # Anything else still fails setup, but leaves nothing running.
            self._cancel_timers_and_listeners()
            raise

    async def update(self) -> dict[str, Any]:
        """Update and return the current coordinator data (in-memory only).

        Returns:
            Dictionary with area data keyed by area name
        """
        now = dt_util.utcnow()
        # Motion anywhere ends "away" before any area's prior is read (#584).
        self._observe_household_motion(now)
        self._published_away = self.household_away(now)
        self._published_shifts = self._context_shifts()
        # A fusion gate whose scores left its window at midnight shuts
        # before this tick's probabilities use a learned weight (#501).
        _ = self.refresh_fusion_gates(now)
        # Record departures before this tick's boosts are computed. An area
        # is left when its ground-truth sensors go quiet, which is the event
        # the transition learner records. Its probability dropping below the
        # threshold is not a departure: that happens minutes later as the
        # decay tail runs out, and in an empty house it would make every
        # fading area look like someone moving on to its neighbours.
        for area_name, area in self.areas.items():
            present = _ground_truth_present(area, include_stuck=True)
            self._trajectory_tracker.observe(
                area_name,
                was_present=self._ground_truth_presence.get(area_name, False),
                is_present=present,
                now=now,
            )
            self._ground_truth_presence[area_name] = present

        for area_name, area in self.areas.items():
            self._observe_door_hold(area_name, area, now)

        # Step the room trackers before any probability is read, so this
        # refresh's evidence (an arrival) counts on this refresh (#743).
        for area_name, area in self.areas.items():
            self._observe_room_tracker(area_name, area, now)

        result = {}
        for area_name, area in self.areas.items():
            probability = area.probability()
            is_occupied = self._decide_occupied(area_name, area, probability)
            self._record_shadow_tick(area_name, area, now, probability, is_occupied)
            result[area_name] = {
                "probability": probability,
                "occupied": is_occupied,
                "threshold": area.threshold(),
                "prior": area.area_prior(),
                "decay": area.decay(),
                "last_updated": now,
            }
        self._observe_zones(now)
        self._observe_house_context(now)
        return result

    def _observe_house_context(self, now: datetime) -> None:
        """Feed this tick into the house-wide context (#690).

        Read on the next tick: an area's factor comes from its previous
        cell, so nothing decided this tick feeds back into its context.
        """
        labels = {
            name: self._latest_labels[name]
            for name in self.areas
            if name in self._latest_labels
        }
        if not labels:
            return
        # The house's state as the probability sees it: people moving about
        # count as home whatever the phones say (away, or nobody tracked).
        if self.household_away(now):
            home: Home = "away"
        elif self.anyone_home() == "unknown" and not self._household.overridden(now):
            home = "unknown"
        else:
            home = "home"
        self.house_context.observe(
            now,
            labels=labels,
            observed=self._latest_observed,
            adjacency=self._adjacency_snapshot.adjacency_index,
            home=home,
            stat_key=HOUSE_STATISTICS_KEY,
        )

    def _observe_zones(self, now: datetime) -> None:
        """Feed this tick into the zones' prior statistics (#557).

        Counted as the old zone prior counted the rooms' history: the zone
        is occupied while any member is, and watched while every member is
        (or while it is occupied); time the away-mode entity is on is
        neither, as for the rooms.
        """
        away = self.away_entity_on()
        for key, (_zone, names) in self.zone_members().items():
            if any(name not in self._latest_labels for name in names):
                continue
            occupied = any(self._latest_labels[name] for name in names)
            observed = occupied or all(
                self._latest_observed.get(name, False) for name in names
            )
            self.zone_statistics.observe(
                key,
                self.zone_statistics_key(key),
                now,
                occupied=occupied and not away,
                observed=observed and not away,
                max_gap_seconds=OBSERVED_GAP_TOLERANCE_SECONDS,
            )

    def _record_shadow_tick(
        self,
        area_name: str,
        area: Area,
        now: datetime,
        probability: float,
        is_occupied: bool,
    ) -> None:
        """Record one shadow-mode accuracy/online-prior sample for an area.

        Read-only: does not touch ``self.data`` or notify listeners, so
        calling it outside a full ``update()`` (see
        ``_handle_decay_timer``) has no effect on entity state or the
        production refresh cadence.
        """
        truth = self._label_ground_truth(area_name, area, now)
        self._observe_likelihoods(area_name, area, now, truth)
        self._latest_labels[area_name] = truth
        self._transition_shadow.observe(
            now=now,
            labels=self._latest_labels,
            adjacency=self._adjacency_snapshot.adjacency_index,
        )
        self._accuracy_ticks.setdefault(
            area_name, deque(maxlen=ACCURACY_TICK_BUFFER_MAXLEN)
        ).append(
            TickSample(
                timestamp=now,
                probability=probability,
                occupied=is_occupied,
                truth=truth,
                fading=_area_is_fading(area),
            )
        )
        away = self.household_away(now)
        # Every tick, so the last-reported time stays fresh while occupied.
        reporting = self._motion_reporting(area_name, area, now)
        self._latest_observed[area_name] = truth or reporting
        # The prior's statistics (#500): time the away-mode entity is on (a
        # holiday) is neither occupied nor observed. Everyday outings stay
        # in, so the prior is how often the room is occupied at that hour;
        # whether anyone is home is house-wide context (#690), applied on
        # top, not folded into the prior.
        vacation = self.away_entity_on()
        self.prior_statistics.observe(
            area_name,
            area.statistics_key,
            now,
            occupied=truth and not vacation,
            observed=(truth or reporting) and not vacation,
            max_gap_seconds=OBSERVED_GAP_TOLERANCE_SECONDS,
        )
        # The area's away prior (#584), learned over the time the phones
        # (or the away entity) said away, before motion overrides it, from
        # motion alone (bridged by the motion timeout): a TV on a timer
        # mustn't teach the room it's occupied while everyone is out.
        if _motion_active(area):
            self._last_area_motion[area_name] = now
        last_motion = self._last_area_motion.get(area_name)
        moving = last_motion is not None and (
            (now - last_motion).total_seconds() <= area.config.sensors.motion_timeout
        )
        self._away_priors.setdefault(area_name, AwayPrior()).observe(
            now=now, away=self.anyone_home() == "away", present=moving, engaged=away
        )
        # Learned-fusion training row (#501): each sensor's feature product
        # and the rest of the uncapped live logit as a fixed offset, so a
        # weight learns only what its sensor adds to everything else.
        # evidence_value() is the helper sigmoid_probability uses, so the
        # features cannot drift from the live math. MOTION/SLEEP are left
        # out: the ground-truth label is made from them. Environmental
        # sensors enter the live logit at ENVIRONMENTAL_DAMPING, so their
        # features carry it too; a type in neither channel isn't counted.
        correlations = self.get_cached_correlations(area_name)
        features: dict[str, float] = {}
        # Σ effective_weight · x, the part of the live logit being learned.
        learnable = 0.0
        counted = area.counted_entities()
        for entity_id, entity in counted.items():
            input_type = entity.type.input_type
            if entity.weight <= 0 or input_type in (
                InputType.MOTION,
                InputType.SLEEP,
            ):
                continue
            if input_type in ENVIRONMENTAL_INPUT_TYPES:
                channel = ENVIRONMENTAL_DAMPING
            elif input_type in PRESENCE_INPUT_TYPES:
                channel = 1.0
            else:
                continue
            evidence = evidence_value(entity)
            if evidence <= 0.0:
                continue
            correlation = correlations.get(entity_id, 1.0)
            strength_multiplier = getattr(entity.type, "strength_multiplier", 2.0)
            features[entity_id] = (
                channel
                * evidence
                * correlation
                * entity.prob_given_true
                * strength_multiplier
            )
            learnable += entity.effective_weight * features[entity_id]
        live_logit = fusion_logit(
            counted,
            area.area_prior(),
            correlations,
            area.config.threshold,
        )
        self._fusion_ticks.setdefault(
            area_name, deque(maxlen=ACCURACY_TICK_BUFFER_MAXLEN)
        ).append(
            FusionTick(
                timestamp=now,
                fixed_logit=live_logit - learnable,
                features=features,
                truth=truth,
                probability=probability,
            )
        )

    def _label_ground_truth(self, area_name: str, area: Area, now: datetime) -> bool:
        """This tick's ground-truth label for an area (learning.ground_truth).

        Motion sensors are tracked one by one (for the PIR-or-presence
        call); media and sleep count as present while active. Sensors
        flagged stuck active don't count.
        """
        motion: dict[str, bool] = {}
        other_present = False
        for entity_id, entity in area.entities.entities.items():
            input_type = entity.type.input_type
            if input_type not in GROUND_TRUTH_INPUT_TYPES:
                continue
            active = (
                entity.evidence is True
                and getattr(entity, "is_stuck", False) is not True
            )
            if input_type == InputType.MOTION:
                motion[entity_id] = active
            elif active:
                other_present = True
        labeler = self._labelers.setdefault(area_name, LiveLabeler())
        timeout = area.config.sensors.motion_timeout
        label = labeler.observe(
            now=now,
            motion=motion,
            other_present=other_present,
            timeout_seconds=timeout,
            pulse={
                entity_id: self.sensor_kind(entity_id)[0] == KIND_PIR
                for entity_id in motion
            },
        )
        # The live probability bridges a PIR sensor's gaps the same way:
        # it counts in full for the motion timeout after it turns off, then
        # decays. Sensors that hold "on" while someone is there don't.
        for entity_id in motion:
            entity = area.entities.entities[entity_id]
            pulse = labeler.state.pulse.get(entity_id, True)
            entity.decay_delay = float(timeout) if pulse else 0.0
            # A presence sensor turning off is the room emptying (#697).
            entity.decay.release_half_life = (
                None if pulse else PRESENCE_RELEASE_HALF_LIFE
            )
        return label

    def _observe_likelihoods(
        self, area_name: str, area: Area, now: datetime, truth: bool
    ) -> None:
        """Feed this tick into the area's likelihood statistics (#500)."""
        binary: dict[str, bool] = {}
        numeric: dict[str, float] = {}
        for entity_id, entity in area.entities.entities.items():
            input_type = entity.type.input_type
            if input_type in BINARY_INPUT_TYPES:
                binary[entity_id] = entity.evidence is True
            elif input_type in NUMERIC_INPUT_TYPES:
                if entity.state is None:
                    continue
                try:
                    numeric[entity_id] = float(entity.state)
                except TypeError, ValueError:
                    continue
        # The learnable sensors only, labelled with away time included.
        learnable = learnable_sensors(area.entities.entities)
        entities = area.entities.entities
        self.sensor_statistics.observe(
            area_name,
            area.statistics_key,
            now,
            occupied=truth,
            binary={
                entity_id: (binary.get(entity_id, False), entities[entity_id].available)
                for entity_id in learnable.binary
            },
            numeric={k: v for k, v in numeric.items() if k in learnable.numeric},
            max_gap_seconds=OBSERVED_GAP_TOLERANCE_SECONDS,
        )

    @property
    def transition_shadow(self) -> TransitionShadow:
        """The live transition counts (#603)."""
        return self._transition_shadow

    async def async_save_transition_shadow(self) -> None:
        """Persist the live transition counts via the HA storage helper."""
        if not self._can_save:
            return
        ids = self._area_ids()
        shadow = TransitionShadow(
            TransitionShadowState.from_dict(self._transition_shadow.state.to_dict())
        )
        # A removed area is already marked; an unmarked name no area has is
        # never written.
        shadow.rekey(
            lambda name: (
                ids.get(name) or (name if name.startswith(UNCONFIGURED) else None)
            )
        )
        await self._transition_shadow_store.async_save(
            keyed_store_data(shadow.state.to_dict())
        )

    def learn_activations(
        self, area_name: str, recorded: Mapping[str, Sequence[float]]
    ) -> set[str]:
        """Take the recorder seed's activations, and say which sensors are PIRs.

        The seed and the live labeller so judge a sensor by one history and
        one rule, and apply the motion timeout to the same sensors (#1055).

        Args:
            area_name: The area being seeded.
            recorded: entity_id -> lengths in seconds of its finished "on"
                stretches, oldest first.
        """
        self._labelers.setdefault(area_name, LiveLabeler()).adopt(recorded)
        return {e for e in recorded if self.sensor_kind(e)[0] == KIND_PIR}

    async def async_save_ground_truth(self) -> None:
        """Persist the live labellers via the HA storage helper."""
        if not self._can_save:
            return
        await self._ground_truth_store.async_save(
            self._by_area_id(
                {n: labeler.state.to_dict() for n, labeler in self._labelers.items()}
            )
        )

    def door_hold_for(self, area_name: str) -> DoorHold | None:
        """The area's closed-door hold, if it has one (#558)."""
        return self._door_holds.get(area_name)

    def _observe_door_hold(self, area_name: str, area: Area, now: datetime) -> None:
        """Update an area's closed-door hold from its doors and motion (#558).

        Doors are read by their raw state (``on``/``open`` is open), so the
        hold works whatever the door's configured active state is.

        Motion channels of a door sensor itself (a contact sensor's
        vibration or "moving" entity, configured as motion) are left out:
        they fire whenever the door swings, so one going on just before the
        door shuts looked like someone arriving, and the hold armed for
        someone who had just left. They still count as motion evidence.
        A presence or occupancy channel on the door's device reports the
        room, not the door, so it still arms the hold.
        """
        doors = _doors(area)
        if not area.config.closed_door_hold or not doors:
            self._door_holds.pop(area_name, None)
            return
        door_motion = _door_motion(area)
        sensors = [
            entity
            for entity in area.entities.entities.values()
            if getattr(entity, "is_stuck", False) is not True
            and entity.entity_id not in door_motion
        ]
        decay = area.config.decay
        media = self.media_readings(area_name, area, now)
        active_motion = [
            entity.entity_id
            for entity in sensors
            if entity.evidence is True and entity.type.input_type == InputType.MOTION
        ]
        motion_runs = {
            entity.entity_id: (since, self.motion_clear_times[entity.entity_id])
            for entity in sensors
            if entity.entity_id in active_motion
            and entity.entity_id in self.motion_clear_times
            and (since := entity.state_changed_at) is not None
        }
        self._door_holds.setdefault(area_name, DoorHold()).observe(
            now,
            doors_open=_doors_open(str(door.state) for door in doors),
            motion_on=bool(active_motion),
            # Per sensor, so a second PIR starting while the first is still
            # on counts as fresh motion behind the shut door.
            active_motion=active_motion,
            motion_runs=motion_runs,
            presence_on=any(
                entity.evidence is True
                # A player that came on by itself confirms no one (#1106).
                and media.get(entity.entity_id, True) is True
                and (
                    entity.type.input_type in DOOR_HOLD_CONFIRMING_TYPES
                    or (
                        # By what the device is (#896), not its device class:
                        # an mmWave reporting ``occupancy`` is presence too.
                        entity.type.input_type == InputType.MOTION
                        and self.sensor_kind(entity.entity_id)[0] == KIND_PRESENCE
                    )
                )
                for entity in sensors
            ),
            # The area's motion timeout, for every area (the Wasp in Box
            # timeout no longer feeds the hold).
            motion_window=float(area.config.sensors.motion_timeout),
            max_hold=float(area.config.wasp_in_box.max_duration),
            fade_half_life=decay.half_life,
        )

    async def async_learn_clear_times(self) -> None:
        """Learn the clear times the closed-door holds use (#868).

        From the recorder's history of each motion sensor in an area with a
        hold. Without them (no recorder yet, too little history) a hold arms
        as it would without this.
        """
        if "recorder" not in self.hass.config.components:
            return
        sensors = {
            entity.entity_id: entity.active_states or [STATE_ON]
            for area in self.areas.values()
            if area.config.closed_door_hold and _doors(area)
            for entity in area.entities.entities.values()
            if entity.type.input_type == InputType.MOTION
            and entity.entity_id not in _door_motion(area)
            and has_fixed_tail(self.hass, entity.entity_id)
        }
        try:
            self.motion_clear_times = await async_clear_times(
                self.hass, sensors, dt_util.utcnow()
            )
        except SQLAlchemyError as err:
            _LOGGER.warning("Could not read motion sensor history: %s", err)

    async def _restore_door_state(
        self, names_then: Mapping[str, str] | None = None
    ) -> None:
        """Restore closed-door holds (#558) and the room trackers (#743)."""
        stored_holds = self._by_area_name(
            await self._door_hold_store.async_load(), names_then or {}
        )
        stored_trackers = self._by_area_name(
            await self._room_tracker_store.async_load(), names_then or {}
        )
        for area_name, data in stored_trackers.items():
            try:
                restored = RoomTracker(TrackerState.from_dict(data))
                self._room_trackers[area_name] = restored
                # A room held between the clear and switch-on levels must
                # not read vacant after a restart: bring back the decision
                # saved with the belief (an older save has none, so infer it).
                saved = data.get("occupied")
                if isinstance(saved, bool):
                    self._occupied_latch[area_name] = saved
                elif restored.engaged:
                    self._occupied_latch[area_name] = bool(
                        restored.probability >= self.clear_threshold(area_name)
                    )
                self._resume_media(area_name, restored)
            except (ValueError, KeyError, TypeError, AttributeError) as err:
                # A malformed store starts the room over (on decay meanwhile).
                _LOGGER.warning("Room tracker for %s not restored: %s", area_name, err)
        for area_name in self.areas:
            if area_name in stored_holds:
                self._door_holds[area_name] = DoorHold(
                    DoorHoldState.from_dict(stored_holds[area_name])
                )

    def _resume_media(self, area_name: str, tracker: RoomTracker) -> None:
        """Let a restored, occupied room's media players go on counting (#1106).

        Occupied as it was decided and by the tracker's own belief, which
        runs for an area on decay too. Read once, here, before the first
        tick, so a player can't come to support itself.
        """
        state = tracker.state
        look = state.history.last_look(len(state.channels))
        if (
            look is None
            or not self._occupied_latch.get(area_name, False)
            or tracker.probability < self.clear_threshold(area_name)
        ):
            return
        seen_at, readable = look
        support = self._media_support.setdefault(area_name, MediaSupport())
        support.resume(
            seen_at,
            [
                entity_id
                for entity_id, kind, read in zip(
                    state.channels, state.kinds, readable, strict=False
                )
                # One on without counting then is recorded as unread.
                if kind == KIND_MEDIA and read
            ],
        )

    # --- The room tracker (#743) ---

    def room_tracker_for(self, area_name: str) -> RoomTracker | None:
        """The area's room tracker, if it has one."""
        return self._room_trackers.get(area_name)

    def forget_room_tracker(self, area_name: str) -> None:
        """Drop the area's room tracker and its decision (a learning reset).

        The area goes back to decay and starts collecting history again. A
        fit still running applies to the dropped tracker, not the new one,
        and the next save isn't held back by the hourly limit.
        """
        _ = self._room_trackers.pop(area_name, None)
        _ = self._occupied_latch.pop(area_name, None)
        self._room_tracker_saved = None
        # A backfill already running for the area mustn't install after this.
        self._room_tracker_resets[area_name] = (
            self._room_tracker_resets.get(area_name, 0) + 1
        )

    async def async_backfill_room_tracker(
        self, area_name: str, days: float
    ) -> dict[str, Any]:
        """Rebuild the area's tracker history from the recorder, then fit it.

        Replays the last ``days`` of the room's entities through a new
        tracker (:mod:`.tracker.backfill`) and runs the daily fit
        on it straight away, so the room can engage now rather than after a
        week of live history. The result replaces the live tracker only if
        it holds more history than the live one already does.

        Returns:
            What happened: ``backfilled`` (bool), the history's days before
            and after, and the tracker's summary: the new one when it was
            replaced, the live one when the live history was already longer.
        """
        # Lazy import: recorder history is only needed here and for the seed.
        from homeassistant.components.recorder.history import get_significant_states  # noqa: PLC0415
        from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

        area = self.areas[area_name]
        channels, kinds, group = self._room_tracker_inputs(area_name, area)
        # A reset (purge) while this runs must not be undone by it.
        resets = self._room_tracker_resets.get(area_name, 0)

        def live_days() -> float:
            live = self._room_trackers.get(area_name)
            if live is None or live.state.channels != channels:
                return 0.0
            return live.state.history.observed_steps * STEP_SECONDS / 86400

        days_before = live_days()
        if not channels:
            return {
                "backfilled": False,
                "reason": "no motion sensors or media players to track",
                "history_days_before": round(days_before, 2),
            }

        entities = area.entities.entities
        doors = [
            entity_id
            for entity_id, entity in entities.items()
            if entity.type.input_type == InputType.DOOR
        ]
        # Every motion sensor, weighted or not, decides whether a step was
        # seen, as it does live.
        motion = [
            entity_id
            for entity_id, entity in entities.items()
            if entity.type.input_type == InputType.MOTION
        ]
        neighbour_channels = {
            name: [
                entity
                for entity in self.areas[name].entities.entities.values()
                if entity.type.input_type in (InputType.MOTION, InputType.MEDIA)
            ]
            for name in self._adjacency_snapshot.adjacency_index.get(area_name, set())
            if name in self.areas
        }
        wanted = sorted(
            {*channels, *doors, *motion}
            | {e.entity_id for es in neighbour_channels.values() for e in es}
            | {e.entity_id for n in neighbour_channels for e in _doors(self.areas[n])}
        )

        end = dt_util.utcnow()
        start = end - timedelta(days=days)
        history = await get_instance(self.hass).async_add_executor_job(
            lambda: get_significant_states(
                self.hass, start, end, wanted, minimal_response=False
            )
        )
        changes: dict[str, list[tuple[datetime, str]]] = {
            entity_id: [
                (st.last_changed, st.state)
                for st in cast("list[State]", (history or {}).get(entity_id, []))
            ]
            for entity_id in wanted
        }

        def active(entity: Any, entity_id: str) -> Series[bool | None]:
            return Series[bool | None].from_changes(
                (
                    (at, _channel_reading(entity, state))
                    for at, state in changes[entity_id]
                ),
                before=_channel_reading(entity, None),
            )

        def room_media(of: Area) -> RoomMedia:
            """A room's players and what must back them (#1106)."""
            room = of.entities.entities.values()
            return RoomMedia(
                motion={
                    e.entity_id: active(e, e.entity_id)
                    for e in room
                    if e.type.input_type == InputType.MOTION
                    and e.weight > 0
                    and e.entity_id in changes
                },
                doors=[
                    Series[str].from_changes(changes[door.entity_id])
                    for door in _doors(of)
                    if of.config.closed_door_hold
                ],
                limit=float(of.config.wasp_in_box.max_duration),
                door_motion=_door_motion(of),
                players={
                    e.entity_id: Series[PlayerLook].from_changes(
                        (
                            at,
                            PlayerLook(
                                on=_channel_reading(e, state) is True,
                                paused=state == STATE_PAUSED,
                                changed=at,
                            ),
                        )
                        for at, state in changes[e.entity_id]
                    )
                    for e in room
                    # One weighted 0 isn't read for its own room.
                    if e.type.input_type == InputType.MEDIA and e.entity_id in changes
                },
            )

        inputs = RoomInputs(
            channels=channels,
            kinds=kinds,
            group=group,
            channel_on={eid: active(entities[eid], eid) for eid in channels},
            motion=[active(entities[eid], eid) for eid in motion],
            doors=[Series[str].from_changes(changes[eid]) for eid in doors],
            neighbours={
                name: [
                    active(e, e.entity_id)
                    for e in es
                    if e.type.input_type == InputType.MOTION
                ]
                for name, es in neighbour_channels.items()
            },
            media=room_media(area),
            neighbour_media={
                name: room_media(self.areas[name]) for name in neighbour_channels
            },
            partial_override=self._partial_override(area),
        )
        sleep_start = self.integration_config.sleep_start
        sleep_end = self.integration_config.sleep_end
        slider = area.threshold()

        def _build() -> RoomTracker:
            tracker = replay(
                inputs,
                start,
                end,
                doors_open=_doors_open,
                sleep_start=sleep_start,
                sleep_end=sleep_end,
            )
            if not tracker.state.history.observed_steps:
                return tracker  # nothing to fit (and it won't be installed)
            job = tracker.snapshot(slider=slider)
            tracker.apply_adapt(
                job, run_adapt(job, sleep_start, sleep_end), dt_util.utcnow()
            )
            return tracker

        tracker = await self.hass.async_add_executor_job(_build)
        # The entry may have unloaded while the build ran: installing and
        # saving now could rewrite a Store its removal just deleted (#881).
        if self._stop_requested:
            return {
                "backfilled": False,
                "reason": "the integration stopped during the backfill",
                "history_days_before": round(days_before, 2),
            }
        # Read again: the room may have been reset, reconfigured or
        # backfilled by another call while this one waited.
        if (
            self._room_tracker_resets.get(area_name, 0) != resets
            or area_name not in self.areas
            # The channels, and their kinds: a kind can change with no change
            # of channel (a related device's entities changed), and a fit made
            # under the old kind doesn't belong to the room as it is now.
            or self._room_tracker_inputs(area_name, self.areas[area_name])[:2]
            != (channels, kinds)
            or self._partial_override(self.areas[area_name]) != inputs.partial_override
        ):
            return {
                "backfilled": False,
                "reason": "the area was reset or reconfigured during the backfill",
                "history_days_before": round(days_before, 2),
            }
        days_before = live_days()
        new_days = tracker.state.history.observed_steps * STEP_SECONDS / 86400
        if new_days <= days_before:
            # The live tracker stays: show its state, so the response still
            # says whether the room is engaged and how (its fit, coverage).
            live = self._room_trackers.get(area_name)
            # Only a tracker on the same sensors: one left over from before a
            # settings change would describe the old set (live_days() is 0).
            summary = (
                live.summary()
                if live is not None and live.state.channels == channels
                else {}
            )
            # "reason" below says why there was no backfill; the tracker's
            # own (why it isn't engaged) moves aside rather than being lost.
            if "reason" in summary:
                summary["engagement_reason"] = summary.pop("reason")
            return {
                **summary,
                "backfilled": False,
                "reason": "the live history is already as long",
                "history_days_before": round(days_before, 2),
                "history_days_recorded": round(new_days, 2),
            }
        self._room_trackers[area_name] = tracker
        if tracker.engaged:
            self._occupied_latch[area_name] = bool(
                tracker.probability >= self.clear_threshold(area_name)
            )
        self._room_tracker_saved = None
        await self.async_save_room_trackers()
        return {
            "backfilled": True,
            "history_days_before": round(days_before, 2),
            **tracker.summary(),
        }

    def room_tracker_engaged(self, area_name: str) -> bool:
        """Whether the area uses its room tracker in place of decay."""
        tracker = self._room_trackers.get(area_name)
        return tracker is not None and tracker.engaged

    def clear_threshold(self, area_name: str) -> float:
        """The level below which an engaged area's occupancy clears.

        It switches on at :meth:`on_threshold`. The learned level (#499)
        once the area's tracker has learned one, else the default, or a little
        above where the empty room settles if that is higher (#1124).
        """
        tracker = self._room_trackers.get(area_name)
        if tracker is None:
            return ROOM_TRACKER_CLEAR_DEFAULT
        return tracker.clear_level

    def on_threshold(self, area_name: str, area: Area) -> float:
        """The level at which the area switches on.

        For an area on its room tracker, the learned level (#499) once it
        has one (within 0.15 of the slider); otherwise the slider.
        """
        tracker = self._room_trackers.get(area_name)
        if (
            tracker is not None
            and tracker.state.learned_on is not None
            and area.room_tracker() is not None
        ):
            return tracker.state.learned_on
        return area.threshold()

    def _decide_occupied(self, area_name: str, area: Area, probability: float) -> bool:
        """This tick's decision, remembered for the next.

        Occupied at the switch-on level or above. An area on its room
        tracker then stays occupied until the probability falls below the
        clear level: its belief dips a little whenever the room goes quiet,
        and that must not clear someone sitting still. Decay areas keep the
        single threshold.
        """
        # bool(): the tracker's probability is a numpy float, and its
        # comparison a numpy bool, which the store can't write (#871).
        occupied = bool(probability >= self.on_threshold(area_name, area))
        if (
            not occupied
            and self._occupied_latch.get(area_name, False)
            # In use, not just engaged: decay off keeps an area off it.
            and area.room_tracker() is not None
        ):
            occupied = bool(probability >= self.clear_threshold(area_name))
        self._occupied_latch[area_name] = occupied
        return occupied

    def occupied_latch(self, area_name: str) -> bool:
        """The area's decision as of the last tick."""
        return self._occupied_latch.get(area_name, False)

    def sensor_kind(self, entity_id: str) -> tuple[str, str]:
        """A motion sensor's kind (PIR or presence) and the reason for it."""
        found = self._sensor_kinds.get(entity_id)
        if found is None:
            found = sensor_kind(self.hass, entity_id)
            self._sensor_kinds[entity_id] = found
        # Not cached: behaviour changes as the sensor is used (#1055).
        return with_behaviour(found, self._holds_like_presence(entity_id))

    def _holds_like_presence(self, entity_id: str) -> bool:
        """Whether the sensor's recent activations are a presence sensor's.

        Read from the area that has seen the most of them, so a sensor shared
        between areas has one kind.
        """
        seen = [
            labeler.state
            for labeler in self._labelers.values()
            if entity_id in labeler.state.durations
        ]
        if not seen:
            return False
        state = max(seen, key=lambda s: len(s.durations[entity_id]))
        return holds_like_presence(
            state.durations[entity_id], state.pulse.get(entity_id) is False
        )

    @callback
    def _clear_sensor_kinds(self, _event: Event[Any]) -> None:
        """A registry changed (a sibling entity, a model): read kinds again."""
        self._sensor_kinds.clear()

    def _room_tracker_inputs(
        self, area_name: str, area: Area
    ) -> tuple[list[str], list[str], str]:
        """The area's tracker channels, their kinds, and its purpose group.

        Channels are its motion sensors and media players. A motion sensor
        whose device says it holds "on" while someone is there (mmWave, a
        pressure pad, a PC "in use") is a presence channel, otherwise PIR
        (data.sensor_kind).
        """
        channels: list[str] = []
        kinds: list[str] = []
        # The tracker's own order first, so a renamed sensor keeps its
        # column and the room's history; anything new after it, sorted.
        tracker = self._room_trackers.get(area_name)
        known = tracker.state.channels if tracker is not None else []
        present = area.entities.entities
        order = [c for c in known if c in present] + sorted(
            c for c in present if c not in known
        )
        for entity_id in order:
            entity = area.entities.entities[entity_id]
            if entity.weight <= 0:
                # Weight 0 excludes a sensor, as it does in the weighted sum.
                continue
            if entity.type.input_type == InputType.MOTION:
                channels.append(entity_id)
                kinds.append(self.sensor_kind(entity_id)[0])
            elif entity.type.input_type == InputType.MEDIA:
                channels.append(entity_id)
                kinds.append(KIND_MEDIA)
        purpose = area.purpose.purpose
        if purpose == AreaPurpose.SLEEPING:
            group = GROUP_SLEEPING
        elif purpose == AreaPurpose.PASSAGEWAY:
            group = GROUP_PASSAGEWAY
        elif purpose == AreaPurpose.BATHROOM:
            group = GROUP_BATHROOM
        else:
            group = GROUP_OTHER
        return channels, kinds, group

    @staticmethod
    def _partial_override(area: Area) -> dict[str, bool]:
        """The area's coverage settings for its tracker (#767): id -> partial.

        A sensor in both lists (the config flow refuses that) counts as
        partial: ignoring its "off" is the cautious reading.
        """
        sensors = area.config.sensors
        override = dict.fromkeys(sensors.whole_room, False)
        override.update(dict.fromkeys(sensors.partial_coverage, True))
        return override

    def media_readings(
        self, area_name: str, area: Area, now: datetime
    ) -> dict[str, bool | None]:
        """What each of the area's media players says: on, off or nothing (#1106).

        See :class:`MediaSupport`. The sensors that must have seen someone
        are the room's motion and presence sensors, one weighted 0 left out,
        as it is from the tracker.
        """
        entities = area.entities.entities
        players = {
            entity_id: PlayerLook(
                on=_channel_on(entity) is True,
                paused=entity.state == STATE_PAUSED,
                changed=entity.state_changed_at,
            )
            for entity_id, entity in entities.items()
            if entity.type.input_type == InputType.MEDIA
        }
        if not players:
            return {}
        motion = {
            entity_id: _channel_on(entity)
            for entity_id, entity in entities.items()
            if entity.type.input_type == InputType.MOTION and entity.weight > 0
        }
        # Whether a room has one way in is the closed-door hold's setting:
        # with it off, there may be a doorway nothing watches.
        way_in = None
        if area.config.closed_door_hold and (doors := _doors(area)):
            way_in = WayIn(
                doors_open=_doors_open(str(door.state) for door in doors),
                limit=float(area.config.wasp_in_box.max_duration),
                door_motion=_door_motion(area),
            )
        return self._media_support.setdefault(area_name, MediaSupport()).observe(
            now, motion, players, way_in
        )

    def silent_media(self, area_name: str) -> set[str]:
        """The area's media players whose latest "on" doesn't count (#1106)."""
        support = self._media_support.get(area_name)
        return support.silent if support is not None else set()

    def _observe_room_tracker(self, area_name: str, area: Area, now: datetime) -> None:
        """Step the area's room tracker, and start its daily fit when due."""
        channels, kinds, group = self._room_tracker_inputs(area_name, area)
        tracker = self._room_trackers.setdefault(area_name, RoomTracker())
        tracker.configure(channels, kinds, group, self._partial_override(area))
        neighbours = self._adjacency_snapshot.adjacency_index.get(area_name, set())
        entities = area.entities.entities.values()
        # None when a door can't be read: the tracker keeps the last known
        # state rather than see an opening when it comes back.
        doors = [e for e in entities if e.type.input_type == InputType.DOOR]
        doors_open = _doors_open(str(e.state) for e in doors)
        # Motion that can't be read is unseen, not quiet. Media players are
        # often unavailable when off, so they don't count here.
        motion = [e for e in entities if e.type.input_type == InputType.MOTION]
        observed = not motion or any(e.evidence is not None for e in motion)
        # While the household reads away, a media player left playing is not
        # someone in the room (#831): it reads off, as it does when it stops.
        # The room isn't seen quiet, though, so the player reading on again
        # when away ends isn't an arrival.
        away = self.household_away(now)
        media = self.media_readings(area_name, area, now)
        raw = {
            entity_id: media[entity_id]
            if entity_id in media
            else _channel_on(area.entities.entities[entity_id])
            for entity_id in channels
        }
        held_off = {
            entity_id
            for entity_id, kind in zip(channels, kinds, strict=False)
            if away and kind == KIND_MEDIA and raw[entity_id]
        }
        tracker.observe(
            now,
            channel_on={
                entity_id: on and entity_id not in held_off
                for entity_id, on in raw.items()
            },
            doors_open=doors_open,
            neighbour_present={
                name: _raw_activity(
                    self.areas[name],
                    self.media_readings(name, self.areas[name], now),
                )
                for name in neighbours
                if name in self.areas
            },
            night=is_night(
                now,
                self.integration_config.sleep_start,
                self.integration_config.sleep_end,
            ),
            observed=observed,
            has_doors=bool(doors),
            masked=bool(held_off),
        )

    def _maybe_adapt_room_tracker(
        self, area_name: str, tracker: RoomTracker, now: datetime
    ) -> None:
        """Start the area's daily fit if it's due and no other is running."""
        if self._room_tracker_adapting or self._stop_requested:
            return
        fitted = tracker.state.fitted_at
        if (
            fitted is not None
            and (now - fitted).total_seconds() < ROOM_TRACKER_ADAPT_INTERVAL_SECONDS
        ):
            return
        # Nothing recorded yet (every sensor unreadable): there's nothing to
        # fit, and marking the fit done would hold the first real one back a
        # day (#882).
        if tracker.state.history.observed_steps == 0:
            return
        area = self.areas.get(area_name)
        if area is None:
            return
        self._room_tracker_adapting = True
        job = tracker.snapshot(slider=area.threshold())
        sleep_start = self.integration_config.sleep_start
        sleep_end = self.integration_config.sleep_end

        async def _adapt() -> None:
            try:
                result = await self.hass.async_add_executor_job(
                    run_adapt, job, sleep_start, sleep_end
                )
                tracker.apply_adapt(job, result, dt_util.utcnow())
            except Exception as err:  # noqa: BLE001
                # Best effort, whatever went wrong: a failure that left
                # fitted_at alone would repeat the fit every tick and starve
                # the rooms after this one.
                _LOGGER.warning("Room tracker fit failed for %s: %s", area_name, err)
                # Try again tomorrow, not every tick; but not if the room was
                # reconfigured meanwhile (a sensor's kind changed), which
                # cleared the fit and wants a new one now.
                if tracker.job_is_current(job):
                    tracker.state.fitted_at = dt_util.utcnow()
            finally:
                self._room_tracker_adapting = False

        _ = self.hass.async_create_background_task(
            _adapt(), f"{DOMAIN} room tracker fit {area_name}"
        )

    async def async_save_room_trackers(self) -> None:
        """Persist the room trackers, at most hourly (and at shutdown)."""
        if not self._can_save:
            return
        now = dt_util.utcnow()
        if (
            not self._stop_requested
            and self._room_tracker_saved is not None
            and (now - self._room_tracker_saved).total_seconds()
            < ROOM_TRACKER_SAVE_INTERVAL_SECONDS
        ):
            return
        await self._room_tracker_store.async_save(
            self._by_area_id(
                {
                    name: {
                        **t.state.to_dict(),
                        "occupied": bool(self._occupied_latch.get(name, False)),
                    }
                    for name, t in self._room_trackers.items()
                }
            )
        )
        self._room_tracker_saved = now

    async def async_save_door_holds(self) -> None:
        """Persist the closed-door holds via the HA storage helper."""
        if not self._can_save:
            return
        await self._door_hold_store.async_save(
            self._by_area_id(
                {name: hold.state.to_dict() for name, hold in self._door_holds.items()}
            )
        )

    def _motion_reporting(self, area_name: str, area: Area, now: datetime) -> bool:
        """Whether the area is watched: a motion sensor reporting (#574).

        Any state but ``unknown``/``unavailable`` counts, as it does for the
        recorder seed, and a gap of up to
        ``OBSERVED_GAP_TOLERANCE_SECONDS`` since one last reported is
        bridged, as the seed merges its spans.
        """
        if any(
            entity.type.input_type is InputType.MOTION and entity.available
            for entity in area.entities.entities.values()
        ):
            self._motion_reported_at[area_name] = now
            return True
        last = self._motion_reported_at.get(area_name)
        return (
            last is not None
            and (now - last).total_seconds() <= OBSERVED_GAP_TOLERANCE_SECONDS
        )

    async def async_prepare_prior_statistics(self) -> None:
        """Ready each area's and zone's prior statistics before the priors.

        Reads the running sums back from the recorder after a restart and,
        the first time, seeds the history so far (#500, #721). Runs after
        the away spans are refreshed, so the seed leaves out away time.
        """
        now = dt_util.utcnow()
        for area_name, area in self.areas.items():

            async def seed(
                at: datetime, name: str = area_name
            ) -> tuple[HourlyTotals, HourTotals]:
                return await self.seed_source().async_prior(name, at)

            try:
                await self.prior_statistics.async_prepare(
                    area_name, area.statistics_key, now, seed
                )
            except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
                _LOGGER.warning(
                    "Could not prepare the prior statistics for area %s: %s",
                    area_name,
                    err,
                )
        for key, (_zone, names) in self.zone_members().items():

            async def zone_seed(
                at: datetime, members: list[str] = names
            ) -> tuple[HourlyTotals, HourTotals]:
                return await self.seed_source().async_zone(members, at)

            try:
                await self.zone_statistics.async_prepare(
                    key, self.zone_statistics_key(key), now, zone_seed
                )
            except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
                _LOGGER.warning(
                    "Could not prepare the zone statistics for %s: %s", key, err
                )
        try:
            await self.house_context.async_prepare(HOUSE_STATISTICS_KEY)
        except (HomeAssistantError, OSError, RuntimeError) as err:
            _LOGGER.warning("Could not prepare the house context statistics: %s", err)

    async def async_apply_sensor_statistics(self) -> None:
        """Put the statistics' likelihoods in use (#500, #721).

        The first run for an area seeds its history once. An area whose
        statistics aren't ready (the recorder is still starting) keeps the
        likelihoods it has: the last ones learned, restored at startup.
        The correlation multipliers the live calculation uses come from the
        same results (``correlation_strength``).
        """
        now = dt_util.utcnow()
        for area_name, area in self.areas.items():
            sensors = learnable_sensors(area.entities.entities)

            async def seed(
                at: datetime, learn: LearnableSensors, name: str = area_name
            ) -> tuple[dict[datetime, SensorHours], SensorHours]:
                # Only the sensors being seeded: one added later doesn't
                # read the rest of the area.
                return await self.seed_source().async_sensors(
                    name, learn.binary, learn.numeric, at
                )

            try:
                await self.sensor_statistics.async_prepare(
                    area_name, area.statistics_key, sensors, now, seed
                )
                results = await self.sensor_statistics.async_likelihoods(
                    area_name, area.statistics_key, sensors, now
                )
            except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
                _LOGGER.warning(
                    "Could not use the sensor statistics for area %s; keeping "
                    "its last learned likelihoods: %s",
                    area_name,
                    err,
                )
                continue
            if results is None:
                continue
            correlations: dict[str, float] = {}
            for entity_id, result in results.items():
                entity = area.entities.entities.get(entity_id)
                if entity is None:
                    continue
                is_binary = entity_id in sensors.binary
                if is_binary:
                    entity.update_binary_likelihoods(result)
                else:
                    entity.update_correlation(result)
                entity.likelihood_source = "statistics"
                strength = correlation_strength(is_binary, result)
                if strength is not None:
                    correlations[entity_id] = strength
            self.set_correlations(area_name, correlations)

    def _halves_seeded(self, area_name: str) -> tuple[bool, bool]:
        """Whether an area's prior, and its sensors, have been seeded."""
        prior = self.prior_statistics.series(area_name)
        sensors = self.sensor_statistics.area(area_name)
        return bool(prior and prior.seeded), bool(sensors and sensors.seeded)

    def statistics_seeded(self) -> bool:
        """Whether every area, zone and the transitions have been seeded."""
        if not self.areas or not self._transition_shadow.state.seeded:
            return False
        if not all(all(self._halves_seeded(name)) for name in self.areas):
            return False
        for key in self.zone_members():
            zone = self.zone_statistics.series(key)
            if zone is None or not zone.seeded:
                return False
        return True

    def away_entity_on(self) -> bool:
        """Whether the configured away-mode entity reads ``on`` (#573)."""
        entity_id = self.integration_config.away_mode_entity
        if not entity_id:
            return False
        state = self.hass.states.get(entity_id)
        return state is not None and state.state == STATE_ON

    def anyone_home(self) -> Home:
        """What the phones and the away entity say: home, away or unknown.

        From every ``person`` entity, with the away-mode entity overriding
        them while it is on (``learning.away.anyone_home``). Motion isn't
        considered: see :meth:`household_away`.
        """
        return anyone_home(
            (state.state for state in self.hass.states.async_all("person")),
            self.away_entity_on(),
        )

    def household_away(self, now: datetime | None = None) -> bool:
        """Whether the house reads away for the probability (#584).

        The phones (or the away entity) say away, and no motion has been
        seen anywhere in the house for ``AWAY_MOTION_GRACE_SECONDS``.
        Unknown presence never counts as away.
        """
        return self._household.away(self.anyone_home(), now or dt_util.utcnow())

    def household_snapshot(self) -> dict[str, Any]:
        """The away-mode state for diagnostics (#584)."""
        last = self._household.last_override
        return {
            "anyone_home": self.anyone_home(),
            "away_entity_on": self.away_entity_on(),
            "away": self.household_away(),
            # When people moving about last ended (or kept ending) away.
            "last_override": last.isoformat() if last else None,
        }

    def _observe_household_motion(self, now: datetime) -> None:
        """Note each area's motion; people moving about end "away" (#584).

        Non-stuck motion and presence sensors only: a media player can be
        on a timer.
        """
        for area_name, area in self.areas.items():
            if _motion_active(area):
                self._household.saw_motion(area_name, now)

    async def async_refresh_away_spans(self) -> None:
        """Load when the away-mode entity was on, for the one-time seed (#584).

        Only the seed of history from before statistics reads these spans.
        Live prior learning leaves out the same thing, time the away-mode
        entity is on (:meth:`away_entity_on`); everyday outings the phones
        report stay in the prior. The away prior (``learning.away.AwayPrior``)
        learns from the phones. Any state other than ``on`` (including
        ``unavailable``) counts as home, as it does for health alerts. A
        recorder failure leaves the spans empty, which is today's behaviour.
        """
        entity_id = self.integration_config.away_mode_entity
        if not entity_id:
            self.away_spans = []
            return
        # Lazy import: recorder history is only needed with an away entity.
        from homeassistant.components.recorder.history import get_significant_states  # noqa: PLC0415
        from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

        end = dt_util.utcnow()
        start = end - timedelta(days=DEFAULT_LOOKBACK_DAYS)
        try:
            history = await get_instance(self.hass).async_add_executor_job(
                lambda: get_significant_states(
                    self.hass, start, end, [entity_id], minimal_response=False
                )
            )
        except (HomeAssistantError, OSError, RuntimeError) as err:
            _LOGGER.debug("Could not read away-mode history: %s", err)
            self.away_spans = []
            return
        # ``minimal_response=False`` returns full State objects.
        states = sorted(
            cast("list[State]", (history or {}).get(entity_id, [])),
            key=lambda st: st.last_changed,
        )
        spans: list[tuple[datetime, datetime]] = []
        for current, following in zip(states, [*states[1:], None], strict=True):
            if current.state != STATE_ON:
                continue
            span_end = following.last_changed if following is not None else end
            spans.append((current.last_changed, span_end))
        self.away_spans = spans

    # --- Trust score (#499, shadow mode) accessors ---
    def accuracy_samples_for(self, area_name: str) -> list[TickSample]:
        """Return the rolling tick observations for an area, oldest first."""
        return list(self._accuracy_ticks.get(area_name, ()))

    def accuracy_metrics_for(self, area_name: str) -> AccuracyMetrics | None:
        """Return the most recent shadow accuracy snapshot for an area.

        ``None`` until the hourly analysis pipeline has scored the area
        at least once (or when the area has no tick history yet).
        """
        return self._accuracy_metrics.get(area_name)

    def set_accuracy_metrics(self, area_name: str, metrics: AccuracyMetrics) -> None:
        """Cache an area's shadow accuracy snapshot (analysis pipeline)."""
        self._accuracy_metrics[area_name] = metrics

    def accuracy_scored_until(self, area_name: str) -> datetime | None:
        """The last tick an area's daily tallies already cover, if any."""
        return self._accuracy_scored_until.get(area_name)

    def add_accuracy_tallies(
        self,
        area_name: str,
        tallies: dict[str, AccuracyTally],
        scored_until: datetime,
    ) -> None:
        """Fold newly scored ticks into an area's daily tallies.

        Args:
            area_name: The area.
            tallies: The new ticks' tallies, keyed by local date.
            scored_until: The tick they run up to, where the next batch
                starts.
        """
        days = self._accuracy_days.setdefault(area_name, {})
        for day, tally in tallies.items():
            days.setdefault(day, AccuracyTally()).add(tally)
        for day in sorted(days)[:-ACCURACY_HISTORY_DAYS]:
            del days[day]
        self._accuracy_scored_until[area_name] = scored_until

    def accuracy_days_for(self, area_name: str) -> dict[str, AccuracyTally]:
        """Return an area's daily accuracy tallies, keyed by local date."""
        return dict(sorted(self._accuracy_days.get(area_name, {}).items()))

    async def async_save_accuracy_history(self) -> None:
        """Persist the daily accuracy tallies via the HA storage helper."""
        if not self._can_save:
            return
        await self._accuracy_store.async_save(
            self._by_area_id(
                {
                    area_name: {
                        "scored_until": (
                            scored.isoformat()
                            if (scored := self._accuracy_scored_until.get(area_name))
                            else None
                        ),
                        "days": {day: tally.to_dict() for day, tally in days.items()},
                    }
                    for area_name, days in self._accuracy_days.items()
                }
            )
        )

    async def _async_remove_retired_stores(self) -> None:
        """Delete the Stores of learning removed in 2026.12.1 (#745).

        The online prior and the shadow likelihoods duplicated what the
        statistics (#500) learn live. A missing file is fine; a failure is
        logged and tried again at the next start.
        """
        for version, prefix in RETIRED_STORES:
            try:
                await Store(
                    self.hass, version, f"{prefix}.{self.entry_id}"
                ).async_remove()
            except (HomeAssistantError, OSError) as err:
                _LOGGER.debug("Could not remove the retired Store %s: %s", prefix, err)

    def away_prior_for(self, area_name: str) -> AwayPrior | None:
        """The area's away-prior learner, if it has ticked."""
        return self._away_priors.get(area_name)

    def prior_in_force(
        self, area_name: str, home_prior: float, threshold: float | None = None
    ) -> float:
        """An area's prior right now.

        Its away prior while the house is away (#584). Otherwise its learned
        prior shifted by what its current house-wide context has shown
        (#690): no shift until the area has a day of counted context, and
        never raised to the area's threshold.

        Args:
            area_name: The area.
            home_prior: Its learned prior.
            threshold: The area's occupancy threshold, which a raise stops
                short of.
        """
        if self.household_away():
            learner = self._away_priors.get(area_name) or AwayPrior()
            return learner.value(home_prior)
        offset = self.house_context.factor_for(area_name)
        if offset == 0.0:
            return home_prior
        shifted = max(MIN_PRIOR, min(MAX_PRIOR, sigmoid(logit(home_prior) + offset)))
        if offset > 0 and threshold is not None:
            # Context alone must never hold an empty room occupied: raised,
            # the prior stops short of the threshold, as prior floors do
            # (#435). Whether someone is still there is for the evidence
            # (and sojourn) to say. A learned prior already above that line
            # isn't lowered here, just not raised further.
            ceiling = max(home_prior, threshold - PRIOR_FLOOR_THRESHOLD_MARGIN)
            shifted = min(shifted, ceiling)
        return shifted

    def _area_statistics_keys(self) -> dict[str, str]:
        """Each area's name to its stable statistics key (its area id)."""
        return {name: area.statistics_key for name, area in self.areas.items()}

    async def async_save_house_context(self) -> None:
        """Persist the house-wide context, keyed by each area's id (#690)."""
        if not self._can_save:
            return
        await self.house_context.async_save(self._area_statistics_keys())

    def _context_shifts(self) -> dict[str, float]:
        """Each area's current context shift, rounded, for change detection."""
        return {
            name: round(self.house_context.factor_for(name), 3) for name in self.areas
        }

    def _context_shifts_changed(self) -> bool:
        """Whether any area's context shift differs from the last published.

        An area missing from either side counts as no shift, so a house
        whose areas have no counted context yet never triggers a refresh.
        """
        current = self._context_shifts()
        published = self._published_shifts
        return any(
            current.get(name, 0.0) != published.get(name, 0.0)
            for name in current.keys() | published.keys()
        )

    async def async_save_away_priors(self) -> None:
        """Persist the learned away priors via the HA storage helper."""
        if not self._can_save:
            return
        await self._away_store.async_save(
            self._by_area_id(
                {n: learner.state.to_dict() for n, learner in self._away_priors.items()}
            )
        )

    def fusion_learner_for(self, area_name: str) -> FusionLearner | None:
        """Return the area's fusion learner, if any ticks/state exist."""
        return self._fusion_learners.get(area_name)

    def ensure_fusion_learner(self, area_name: str) -> FusionLearner:
        """Return the area's fusion learner, creating it if absent."""
        return self._fusion_learners.setdefault(area_name, FusionLearner())

    def refresh_fusion_gates(self, now: datetime) -> bool:
        """Re-check every area's fusion gate on a new local day.

        Scores leave a gate's window at midnight, so a gate can shut
        between analyses; this runs before each tick's probabilities, in
        ``update()`` and on the decay timer's direct path.

        Returns:
            Whether any sensor's learned weight changed, so the caller can
            publish the new probabilities.
        """
        today = to_local(now).date()
        if today == self._fusion_gate_date:
            return False
        self._fusion_gate_date = today
        before = {
            (area_name, entity_id): entity.learned_fusion
            for area_name, area in self.areas.items()
            for entity_id, entity in area.entities.entities.items()
        }
        for area_name in self.areas:
            _ = self.apply_learned_fusion(area_name, now)
        return any(
            entity.learned_fusion != before.get((area_name, entity_id))
            for area_name, area in self.areas.items()
            for entity_id, entity in area.entities.entities.items()
        )

    def apply_learned_fusion(self, area_name: str, now: datetime | None = None) -> bool:
        """Hand the area's sensors their learned weights while its gate is open.

        Each learnable sensor gets (learned weight, samples), which its
        ``effective_weight`` blends with the configured weight; with the
        gate closed, or for a sensor not learned yet, it gets None and the
        configured weight applies. Motion and sleep are never learned.

        First the learner forgets sensors that left the area or whose
        active states changed, and records the fingerprints of the rest, so
        a weight restored at startup or learned this hour never outlives a
        change of meaning.

        Returns:
            Whether the gate is open.
        """
        area = self.areas.get(area_name)
        if area is None:
            return False
        learner = self._fusion_learners.get(area_name)
        if learner is not None:
            dropped = learner.sync_entities(
                {
                    entity_id: entity_signature(entity)
                    for entity_id, entity in area.entities.entities.items()
                }
            )
            if dropped:
                _LOGGER.debug("Fusion for area %s: forgot %s", area_name, dropped)
        engaged = learner is not None and learner.gate(now or dt_util.utcnow())["open"]
        for entity_id, entity in area.entities.entities.items():
            learned = learner.state.weights.get(entity_id) if learner else None
            if (
                not engaged
                or learner is None
                or learned is None
                or entity.type.input_type in (InputType.MOTION, InputType.SLEEP)
            ):
                entity.learned_fusion = None
                continue
            entity.learned_fusion = (
                learned,
                learner.state.entity_samples.get(entity_id, 0),
            )
        return engaged

    def fusion_ticks_for(self, area_name: str) -> list[FusionTick]:
        """Return a snapshot of the area's fusion training ticks."""
        return list(self._fusion_ticks.get(area_name, ()))

    async def async_save_fusion_state(self) -> None:
        """Persist learned-fusion state via the HA storage helper."""
        if not self._can_save:
            return
        await self._fusion_store.async_save(
            self._by_area_id(
                {n: f.state.to_dict() for n, f in self._fusion_learners.items()}
            )
        )

    def adjacency_index(self) -> dict[str, set[str]]:
        """Each area's configured neighbours, by AOD area name.

        The config stores neighbours as Home Assistant area ids; they are
        resolved to the area names the rest of AOD uses, and a neighbour
        that isn't a configured area is dropped (it could never signal
        occupancy). The rule the old ``AreaRelationships`` sync applied.
        """
        name_by_id = {
            area.config.area_id: name
            for name, area in self.areas.items()
            if area.config.area_id
        }
        index: dict[str, set[str]] = {}
        for name, area in self.areas.items():
            neighbours: set[str] = set()
            adjacent: list[object] = getattr(area.config, "adjacent_areas", None) or []
            for value in adjacent:
                key = str(value) if value else ""
                if key in name_by_id:
                    neighbours.add(name_by_id[key])
                elif key in self.areas:
                    neighbours.add(key)
            if neighbours:
                index[name] = neighbours
        return index

    async def async_load_adjacency_snapshot(self) -> None:
        """Rebuild the in-memory adjacency index and transition counts.

        The index comes from the config, the counts from the live learner
        (#500). Called at setup, after an area purge and after each
        analysis.
        """
        self._adjacency_snapshot = AdjacencySnapshot(
            adjacency_index=self.adjacency_index(),
            counts=self._transition_shadow.snapshot_counts(),
        )

    async def async_seed_transitions(self) -> None:
        """Seed the live transition learner's counts, once (#500, #721).

        From the recorder's history, current to now, unless the live counts
        already hold more: an upgrade from 2026.12 that never finished has
        weeks of them, and the recorder usually keeps ten days. The snapshot
        picks them up when it is rebuilt at the end of the analysis.
        """
        if self._transition_shadow.state.seeded:
            return
        try:
            counts = await self.seed_source().async_transitions()
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.warning("Could not seed the area transitions: %s", err)
            return
        if counts is None:
            return
        self._transition_shadow.seed(counts, dt_util.utcnow())
        await self.async_save_transition_shadow()
        _LOGGER.info(
            "Area transitions seeded: %d chains",
            len(self._transition_shadow.state.counts),
        )

    def trajectory_for(self, target_area: str, *, now: datetime) -> Trajectory:
        """Return the trajectory describing recent ends excluding target.

        Hour-of-week is computed from ``now`` in the user's local
        timezone — matches the bucketing convention in
        ``learning.transitions``.
        """
        local = to_local(now)
        hour_of_week = local.weekday() * 24 + local.hour
        return self._trajectory_tracker.trajectory_for(
            target_area, hour_of_week=hour_of_week, now=now
        )

    async def async_save_stores(self) -> None:
        """Save every learned state kept in Home Assistant Stores.

        Runs on Home Assistant's stop event, on the periodic save timer and
        on unload. HA does not unload config entries when it stops, so
        ``async_shutdown`` alone never ran on a restart and everything
        learned since the last hourly save was lost (the shadow likelihoods,
        saved nowhere else, were never kept at all). Each Store is saved on
        its own, so one failure doesn't stop the rest.
        """
        if not self._can_save:
            return
        saves: tuple[tuple[str, Callable[[], Awaitable[None]]], ...] = (
            ("learned state", self.async_save_learned_state),
            ("prior statistics", self.prior_statistics.async_save),
            ("sensor statistics", self.sensor_statistics.async_save),
            ("zone statistics", self.zone_statistics.async_save),
            ("house context", self.async_save_house_context),
            ("live transition counts", self.async_save_transition_shadow),
            ("ground-truth labellers", self.async_save_ground_truth),
            ("room trackers", self.async_save_room_trackers),
            ("closed-door holds", self.async_save_door_holds),
            ("away priors", self.async_save_away_priors),
            ("accuracy history", self.async_save_accuracy_history),
            ("learned-fusion state", self.async_save_fusion_state),
        )
        for what, save in saves:
            try:
                await save()
            except (HomeAssistantError, OSError, RuntimeError) as err:
                _LOGGER.warning(
                    "Failed to save the %s for areas: %s: %s",
                    what,
                    format_area_names(self),
                    err,
                )

    async def async_save_learned_state(self) -> None:
        """Record every area's live learned state and save it (#721)."""
        if not self._can_save:
            return
        self._capture_learned_state()
        await self.learned_state.async_save()

    def _cancel_timers_and_listeners(self) -> None:
        """Stop every timer and listener this coordinator started.

        Used by ``async_shutdown`` and by a setup that fails part way, so a
        failed setup doesn't leave an orphan refreshing, analysing and
        saving stale data until Home Assistant restarts (#881).
        """
        self._stop_requested = True
        # ``async_listen_once`` removes itself when fired, so this is the
        # unload-without-shutdown case (options reload, integration remove).
        if self._stop_listener_remove is not None:
            self._stop_listener_remove()
            self._stop_listener_remove = None
        if self._at_started_remove is not None:
            self._at_started_remove()
            self._at_started_remove = None
        for listener in self._area_state_listeners.values():
            listener()
        self._area_state_listeners.clear()
        for attr in ("_save_timer", "_global_decay_timer", "_analysis_timer"):
            cancel = cast("CALLBACK_TYPE | None", getattr(self, attr))
            if cancel is not None:
                cancel()
                setattr(self, attr, None)

    async def async_shutdown(self) -> None:
        """Shutdown the coordinator.

        Cleanup order is important to prevent circular references and memory leaks:
        1. Cancel timers and listeners first, so nothing runs after the save
        2. Save final state
        3. Clean up areas (which clears their internal caches and references)
        4. Reset aggregators
        5. Drop what seeding read
        6. Call parent shutdown
        """
        _LOGGER.info(
            "Starting coordinator shutdown for areas: %s",
            format_area_names(self),
        )

        # Mark stop requested so any analysis run that races shutdown bails
        # at the next loop boundary. Idempotent with the EVENT_HOMEASSISTANT_STOP
        # listener — config-entry unloads (e.g. options-flow reload) reach this
        # path without ever firing the bus event.
        self._stop_requested = True

        # Step 1: Cancel every timer and listener before the final save, so
        # no state change or timer runs work the save would miss (#881).
        self._cancel_timers_and_listeners()

        # Step 2: Persist the learned state kept in HA Stores. The areas go
        # below, so nothing may be saved after this.
        await self.async_save_stores()
        self._stores_loaded = False

        # Step 7: Clean up all areas (clears caches, entities, and internal references)
        # Unloading is not area removal: retain shared repairs and their Ignore
        # choices, including choices archived after a problem changed type.
        try:
            await self.sensor_health_repairs.async_shutdown()
        except (HomeAssistantError, OSError, RuntimeError) as err:
            _LOGGER.warning("Failed to save sensor health Ignore choices: %s", err)
        for area in list(self.areas.values()):
            await area.async_cleanup(removed=False)

        # Step 8: Reset AllAreas and floor aggregators to release references to old areas
        # This must be done after areas are cleaned up to break circular references
        self._all_areas = None
        self._floor_aggregators.clear()

        # Step 9: Drop what seeding read
        await self.async_close_seed_source()

        # Step 10: Clear areas dict to release all area references
        # This helps break any remaining circular references
        # Format area names before clearing (since we need them for logging)
        area_names_str = format_area_names(self)
        self.areas.clear()

        _LOGGER.info("Coordinator shutdown completed for areas: %s", area_names_str)
        await super().async_shutdown()

    async def _cleanup_orphaned_areas(self, orphaned_area_ids: list[str]) -> None:
        """Clean up areas whose Home Assistant area was deleted.

        When a user deletes an area from Home Assistant, the AOD config still
        references it. This method removes the orphaned config entries and
        cleans up associated devices, entities, and learned history.

        Args:
            orphaned_area_ids: List of area_ids no longer in the HA registry.
        """
        if not orphaned_area_ids:
            return

        _LOGGER.info(
            "Cleaning up %d orphaned area(s) (HA area deleted): %s",
            len(orphaned_area_ids),
            ", ".join(orphaned_area_ids),
        )

        device_registry = dr.async_get(self.hass)
        entity_registry = er.async_get(self.hass)

        for area_id in orphaned_area_ids:
            # The area's name and sensors, as last saved (keyed by area id).
            saved = self.learned_state.areas.get(area_id, {})
            saved_name = saved.get("name")
            area_name: str | None = saved_name if isinstance(saved_name, str) else None
            saved_ids = saved.get("entity_ids")
            entity_ids = (
                [e for e in cast("list[object]", saved_ids) if isinstance(e, str)]
                if isinstance(saved_ids, list)
                else []
            )

            # Clean up device and entities from registries
            device = device_registry.async_get_device_by_identifier(
                (DOMAIN, area_id), self.entry_id
            )
            if device:
                # Remove entities belonging to this device
                for entity_id, entity_entry in list(entity_registry.entities.items()):
                    if (
                        entity_entry.config_entry_id == self.entry_id
                        and entity_entry.device_id == device.id
                    ):
                        with contextlib.suppress(ValueError, KeyError, AttributeError):
                            entity_registry.async_remove(entity_id)

                # Remove the device itself
                try:
                    device_registry.async_remove_device(device.id)
                    _LOGGER.debug("Removed device for orphaned area_id '%s'", area_id)
                except (ValueError, KeyError, AttributeError) as err:
                    _LOGGER.warning(
                        "Failed to remove device for orphaned area_id '%s': %s",
                        area_id,
                        err,
                    )

            self.prior_statistics.remove(area_name or area_id, area_id)
            orphan = self.areas.get(area_name) if area_name else None
            self.sensor_statistics.remove(
                area_name or area_id,
                area_id,
                list(orphan.entities.entities) if orphan else entity_ids,
            )
            if area_name:
                self._transition_shadow.forget_area(area_name)
                self.house_context.forget_area(area_name)
            self.learned_state.forget(area_id)

            _LOGGER.info(
                "Cleaned up orphaned area (area_id: %s, name: %s)",
                area_id,
                area_name or "unknown",
            )

        # Drop subentries for areas whose HA area was deleted, so the warning
        # does not repeat on every reload.
        orphaned_set = set(orphaned_area_ids)
        orphaned_subentry_ids = [
            subentry_id
            for subentry_id, area_data in iter_area_subentries(self.config_entry)
            if area_data.get(CONF_AREA_ID) in orphaned_set
        ]

        if orphaned_subentry_ids:
            try:
                for subentry_id in orphaned_subentry_ids:
                    self.hass.config_entries.async_remove_subentry(
                        self.config_entry, subentry_id
                    )
                _LOGGER.info(
                    "Removed %d orphaned area(s) from configuration",
                    len(orphaned_subentry_ids),
                )
            except (ValueError, KeyError, AttributeError) as err:
                _LOGGER.error(
                    "Failed to update config entry after orphan cleanup: %s", err
                )

    # --- Entity State Tracking ---
    async def async_track_area_entities(self) -> None:
        """Track state changes for every area's current inputs."""
        await self.track_entity_state_changes(
            sorted(
                {
                    eid
                    for area in self.areas.values()
                    for eid in area.entities.entity_ids
                }
            )
        )

    async def track_entity_state_changes(self, entity_ids: list[str]) -> None:
        """Track state changes for a list of entity_ids across all areas."""
        # Clean up existing listeners
        for listener in self._area_state_listeners.values():
            listener()
        self._area_state_listeners.clear()

        # Only create listener if we have entities to track
        if entity_ids:

            async def _refresh_on_state_change(event: Any) -> None:
                # An event racing the final save would update after it (#881).
                if self._stop_requested:
                    return
                entity_id = cast("str | None", event.data.get("entity_id"))
                if not entity_id:
                    return

                # Find which area(s) this entity belongs to
                affected_areas = []
                health_enabled = self.integration_config.health_enabled
                for area_name, area in self.areas.items():
                    try:
                        entity = area.entities.get_entity(entity_id)
                    except ValueError:
                        # Entity doesn't belong to this area, skip it
                        continue
                    count_button_press = not (
                        entity.type.input_type is InputType.BUTTON
                        and area.probability() >= area.threshold()
                    )
                    changed = entity.has_new_evidence(count_button_press)
                    # Wasp in Box (#705): a door going open, closed or
                    # unreadable matters to the hold even when its evidence
                    # doesn't change (unavailable -> open is None -> False
                    # for a door whose active state is closed).
                    if (
                        area.config.closed_door_hold
                        and entity.type.input_type is InputType.DOOR
                        and _door_reading(event.data.get("old_state"))
                        != _door_reading(event.data.get("new_state"))
                    ):
                        changed = True
                    # Take down repairs the change resolved (sensor back
                    # online, no longer stuck) now, not at the next hourly
                    # check. The virtual sensors are never checked.
                    if (
                        health_enabled
                        and entity_id != area.sleep_entity_id
                        and area.health_monitor.entity_changed(entity)
                    ):
                        changed = True
                    if changed:
                        affected_areas.append(area_name)

                # If entity affects any area and setup is complete, refresh
                if affected_areas and self.setup_complete:
                    await self.async_refresh()

            # Create single listener for all entities (more efficient than per-area listeners)
            listener = async_track_state_change_event(
                self.hass, entity_ids, _refresh_on_state_change
            )
            # Store listener (using a single key since we have one listener for all)
            self._area_state_listeners["_all"] = listener

        # Follow the source sensors' entity ids: Home Assistant regenerates
        # them when an area or device is renamed, and a user can change one.
        self._sensor_kinds.clear()
        self._area_state_listeners[f"_kinds_{er.EVENT_ENTITY_REGISTRY_UPDATED}"] = (
            self.hass.bus.async_listen(
                er.EVENT_ENTITY_REGISTRY_UPDATED, self._clear_sensor_kinds
            )
        )
        self._area_state_listeners[f"_kinds_{dr.EVENT_DEVICE_REGISTRY_UPDATED}"] = (
            self.hass.bus.async_listen(
                dr.EVENT_DEVICE_REGISTRY_UPDATED, self._clear_sensor_kinds
            )
        )
        sources = sorted(set(entity_ids) | self._config_entity_ids())
        if sources:
            self._area_state_listeners["_registry"] = (
                async_track_entity_registry_updated_event(
                    self.hass, sources, self._async_source_entity_updated
                )
            )

    # --- Source entity renames ---
    def _config_entity_ids(self) -> set[str]:
        """Every entity id the entry's config names (areas, people, away)."""
        found: set[str] = set()
        entry = self.config_entry
        stores: list[Any] = [entry.data, entry.options]
        stores += [subentry.data for subentry in entry.subentries.values()]
        for store in stores:
            _walk_strings(store, found.add)
        return {value for value in found if valid_entity_id(value)}

    async def _async_source_entity_updated(
        self, event: Event[er.EventEntityRegistryUpdatedData]
    ) -> None:
        """A source sensor's registry entry changed: follow a new entity id."""
        data = event.data
        if data["action"] != "update" or "old_entity_id" not in data:
            return
        old, new = data["old_entity_id"], data["entity_id"]
        registry_entry = er.async_get(self.hass).async_get(new)
        if registry_entry is not None and registry_entry.platform == DOMAIN:
            # AOD's own sensors (the sleep sensor) follow their own renames.
            return
        await self.async_rename_source_entity(old, new)

    async def async_rename_source_entity(self, old: str, new: str) -> None:
        """Carry everything AOD knows about a sensor over to its new entity id.

        The recorder moves the sensor's state history itself; AOD moves its
        own statistics (keyed by entity id), its learned and live state, and
        then rewrites the config, whose in-place refresh keeps the re-keyed
        sensor as it is. Without this, a renamed sensor read as unavailable
        until the user re-picked it, and then started learning from scratch.
        """
        _LOGGER.info("Following an entity id change: %s -> %s", old, new)
        for area_name, area in self.areas.items():
            if not area.entities.rename_entity(old, new):
                continue
            correlations = self._cached_correlations.get(area_name)
            if correlations is not None and old in correlations:
                correlations[new] = correlations.pop(old)
            tracker = self._room_trackers.get(area_name)
            if tracker is not None:
                # Same column, same history: the room isn't started over.
                tracker.state.channels = [
                    new if c == old else c for c in tracker.state.channels
                ]
                # Save it with the new config, not up to an hour later: a
                # crash in between would read the new id as a new channel.
                self._room_tracker_saved = None
            labeler = self._labelers.get(area_name)
            if labeler is not None:
                labeler.rename(old, new)
            # Its learned weight, and the ticks still to be learned from: an
            # old id left in either reads as a sensor that left the room,
            # which also clears the room's scores (#1083).
            learner = self._fusion_learners.get(area_name)
            if learner is not None:
                rekey(learner.state.weights, old, new)
                rekey(learner.state.entity_samples, old, new)
                rekey(learner.state.signatures, old, new)
            for tick in self._fusion_ticks.get(area_name, ()):
                rekey(tick.features, old, new)
            hold = self._door_holds.get(area_name)
            if hold is not None and hold.state.motion_active:
                # Or a sensor that is on would read as having just come on.
                hold.state.motion_active = sorted(
                    new if e == old else e for e in hold.state.motion_active
                )
            area.health_monitor.rename_entity(old, new)
            try:
                await self.sensor_statistics.async_rename_entity(
                    area_name, area.statistics_key, old, new
                )
            except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
                _LOGGER.warning(
                    "Could not move the statistics of %s to %s: %s", old, new, err
                )
        self.sensor_health_repairs.rename_entity(old, new)
        self.learned_state.rename_entity(old, new)
        # The config first: if Home Assistant stops before the Stores are
        # saved, the learned state saved under the old id is still found
        # for the new one by its registry entry (LearnedState.restore).
        self._rewrite_config_entity_id(old, new)
        await self.async_save_stores()

    def _rewrite_config_entity_id(self, old: str, new: str) -> None:
        """Replace an entity id everywhere the entry's config names it."""
        entry = self.config_entry
        entries = self.hass.config_entries
        for subentry in list(entry.subentries.values()):
            data = _replace_strings(subentry.data, old, new)
            if data != subentry.data:
                _ = entries.async_update_subentry(entry, subentry, data=data)
        data = _replace_strings(entry.data, old, new)
        options = _replace_strings(entry.options, old, new)
        if data != entry.data or options != entry.options:
            _ = entries.async_update_entry(entry, data=data, options=options)

    # --- Save Timer Handling ---
    def _start_save_timer(self) -> None:
        """Start the periodic save timer (runs every 10 minutes)."""
        if self._save_timer is not None or not self.hass:
            return

        next_save = dt_util.utcnow() + timedelta(seconds=SAVE_INTERVAL)

        self._save_timer = async_track_point_in_time(
            self.hass, self._handle_save_timer, next_save
        )

    async def _handle_save_timer(self, _now: datetime) -> None:
        """Handle periodic save timer firing - save data and reschedule."""
        self._save_timer = None

        # The stop handler and ``async_shutdown`` make the final save
        # themselves, and after an entry is removed a late save would
        # recreate files it just deleted, so skip this tick then.
        if self._stop_requested:
            return
        try:
            # A power cut skips the stop event: this bounds what it can lose.
            await self.async_save_stores()
            # Room tracker fits are started from here, off the refresh path
            # (refreshes never touch the executor): one area at a time, each
            # once a day.
            now = dt_util.utcnow()
            for area_name, tracker in self._room_trackers.items():
                self._maybe_adapt_room_tracker(area_name, tracker, now)
        except Exception:
            # One bad value mustn't stop every later save (#880).
            _LOGGER.exception("Periodic save failed; trying again next time")
        finally:
            # Reschedule — but not if shutdown was signalled while the
            # Stores saved, or we'd leak a callback ``async_shutdown`` has
            # to clean up.
            if not self._stop_requested:
                self._start_save_timer()

    # --- Decay Timer Handling ---
    def _start_decay_timer(self) -> None:
        """Start the global decay timer (always-on implementation)."""
        if self._global_decay_timer is not None or not self.hass:
            return

        # On the clock, not now + interval: re-arming after the handler ran
        # drifted each tick later, and every ~2 h the drift skipped a room
        # tracker step, recorded as a break (#879).
        interval = self.integration_config.decay_interval
        now = dt_util.utcnow().timestamp()
        next_update = datetime.fromtimestamp(
            (math.floor(now / interval) + 1) * interval, tz=UTC
        )

        self._global_decay_timer = async_track_point_in_time(
            self.hass, self._handle_decay_timer, next_update
        )

    async def _handle_decay_timer(self, _now: datetime) -> None:
        """Handle decay timer firing - refresh coordinator and always reschedule."""
        self._global_decay_timer = None

        # Skip the tick + refresh if shutdown was signalled. The
        # work itself is in-process and quick (no executor), but
        # ``async_refresh`` can fan out to listeners that don't
        # expect to be called once the integration is unwinding.
        if self._stop_requested:
            return

        try:
            # Tick decay for all areas to update state (e.g., stop decay when factor reaches zero)
            # This must be done before refresh to ensure state transitions happen
            for area in self.areas.values():
                if area.config.decay.enabled:
                    area.tick_decay()

            # Refresh the coordinator if decay is enabled for any area
            decay_enabled = any(
                area.config.decay.enabled for area in self.areas.values()
            )
            # A Wasp in Box hold must expire and fade on time even where no
            # area decays (#705): nothing else refreshes a quiet closed room.
            hold_running = any(
                hold.state.held_from is not None
                or hold.state.fade_from is not None
                or (hold.waiting_on_trailing and self.motion_clear_times)
                for hold in self._door_holds.values()
            )
            if decay_enabled or hold_running:
                await self.async_refresh()
            else:
                # This path computes probabilities without update(), so a fusion
                # gate that shut at midnight must be re-checked here too (#501).
                gates_changed = self.refresh_fusion_gates(dt_util.utcnow())
                button_expired = False
                for area in self.areas.values():
                    area_occupied = area.probability() >= area.threshold()
                    for entity in area.entities.entities.values():
                        if entity.type.input_type is not InputType.BUTTON:
                            continue
                        button_expired |= entity.has_new_evidence(
                            count_button_press=not area_occupied
                        )
                if button_expired:
                    await self.async_refresh()
                # Shadow-mode estimators (#499/#500) still need a steady tick
                # cadence even when no area has decay enabled — without this,
                # they'd only observe on evidence-triggered refreshes, whose
                # gaps routinely exceed the online-prior's downtime threshold
                # and starve its occupied-seconds numerator. Record ticks
                # directly rather than going through ``async_refresh()`` so
                # this doesn't change entity refresh cadence for users who
                # disabled decay to reduce state churn.
                now = dt_util.utcnow()
                self._observe_household_motion(now)
                for area_name, area in self.areas.items():
                    self._observe_room_tracker(area_name, area, now)
                for area_name, area in self.areas.items():
                    probability = area.probability()
                    is_occupied = self._decide_occupied(area_name, area, probability)
                    self._record_shadow_tick(
                        area_name, area, now, probability, is_occupied
                    )
                self._observe_zones(now)
                self._observe_house_context(now)
                # The house reading away (or no longer), or an area's context
                # shift changing (a neighbour band ticking over), changes priors
                # with no sensor event. Publish then, and only then, so a house
                # without decay still gets just the refreshes it needs. While it
                # stays away, context isn't applied, so its changes don't count.
                away = self.household_away(now)
                if (
                    gates_changed
                    or away != self._published_away
                    or (not away and self._context_shifts_changed())
                ):
                    await self.async_refresh()
        except Exception:
            # One failing area mustn't stop the tick for good: no decay, no
            # room tracker steps, no shadow ticks until a restart (#880).
            _LOGGER.exception("Decay tick failed; trying again next tick")
        finally:
            # Reschedule — but not if shutdown was signalled during
            # ``async_refresh``. Same rearm-leak avoidance as the save and
            # analysis timers.
            if not self._stop_requested:
                self._start_decay_timer()

    # --- Analysis Timer Handling ---
    async def _start_analysis_timer(self) -> None:
        """Start the historical data import timer.

        Uses async_at_started to ensure the analysis timer doesn't fire during
        Home Assistant bootstrap, which could cause startup timeouts.

        Note: No staggering needed with single-instance architecture.
        """
        if self._analysis_timer is not None or not self.hass:
            return

        async def _schedule_first_analysis(_: HomeAssistant) -> None:
            """Schedule the first analysis after HA is fully started."""
            self._at_started_remove = None
            # Unloaded before HA finished starting: arm nothing (#881).
            if self._stop_requested or self._analysis_timer is not None:
                return

            # First analysis: 5 minutes after HA is fully started
            # This ensures we don't block bootstrap
            next_update = dt_util.utcnow() + timedelta(minutes=5)

            _LOGGER.info(
                "Home Assistant started - scheduling analysis timer for areas: %s",
                format_area_names(self),
            )

            self._analysis_timer = async_track_point_in_time(
                self.hass, self.run_analysis, next_update
            )

        # Use async_at_started to defer analysis until after bootstrap completes
        # This prevents the analysis from blocking HA startup
        self._at_started_remove = async_at_started(self.hass, _schedule_first_analysis)

    async def run_analysis(self, _now: datetime | None = None) -> None:
        """Handle the historical data import timer.

        Always runs analysis for all areas. Prevents concurrent runs by checking
        and setting the _analysis_running flag.

        Args:
            _now: Optional timestamp for the analysis run (used by timer)
        """
        if _now is None:
            _now = dt_util.utcnow()

        # Don't start a new pipeline if HA is shutting down. The
        # EVENT_HOMEASSISTANT_STOP listener already cancelled the timer,
        # but a previously-fired timer's callback can still land here
        # before the listener runs.
        if self._stop_requested:
            return

        # Prevent concurrent analysis runs
        if self._analysis_running:
            _LOGGER.debug("Analysis already running, skipping this trigger")
            # Cancel existing timer before rescheduling to avoid orphaned timers
            if self._analysis_timer is not None:
                self._analysis_timer()
                self._analysis_timer = None
            # Don't re-arm if shutdown has been signalled while another
            # analysis is in flight — the EVENT_HOMEASSISTANT_STOP listener
            # already cancelled the timer slot, and a callback we know
            # will hit the stop_requested guard is just a registry leak
            # until ``async_shutdown`` cleans it up.
            if self._stop_requested:
                return
            # Reschedule to try again later
            next_update = _now + timedelta(minutes=5)
            self._analysis_timer = async_track_point_in_time(
                self.hass, self.run_analysis, next_update
            )
            return

        # Clear timer reference now that we're actually running
        # (timer has fired and called this function)
        self._analysis_timer = None

        self._analysis_running = True
        _failed = False
        try:
            # Run the full analysis chain
            with one_wait(self.hass):
                await run_full_analysis(self, _now)
                if not self._stop_requested:
                    await self.async_learn_clear_times()
                if not self._stop_requested:
                    await async_sweep_removed(self)
        except (HomeAssistantError, OSError, RuntimeError) as err:
            _LOGGER.error("Failed to run historical analysis: %s", err)
            _failed = True
        except Exception:
            # Last-resort safety net — keeps the analysis timer alive
            _LOGGER.exception("Unexpected analysis error")
            _failed = True
        finally:
            self._analysis_running = False

        # All exceptions are handled above, so this runs on every path.
        # If shutdown was signalled DURING the await above, the
        # EVENT_HOMEASSISTANT_STOP listener has already cancelled
        # the timer slot and set ``_stop_requested``. Re-arming
        # here would register a fresh callback that immediately
        # no-ops in the guard at the top of this method — and
        # would only be cleaned up later by ``async_shutdown``.
        # Skip the re-arm entirely.
        if self._stop_requested:
            return
        # Always reschedule — retry sooner on failure
        if _failed:
            next_update = _now + timedelta(minutes=15)
        else:
            next_update = _now + timedelta(
                seconds=self.integration_config.analysis_interval
            )
        self._analysis_timer = async_track_point_in_time(
            self.hass, self.run_analysis, next_update
        )
