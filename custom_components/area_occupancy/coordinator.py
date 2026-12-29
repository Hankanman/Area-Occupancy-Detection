"""Area Occupancy Coordinator."""

from __future__ import annotations

# Standard library imports
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
import logging
import math
from typing import Any

# Home Assistant imports
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers.event import async_track_point_in_time
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

# Local imports
from .area import Area, AreaDeviceHandle, Zones
from .config_helpers import iter_area_subentries
from .const import (
    CONF_AREA_ID,
    DEFAULT_NAME,
    OBSERVED_GAP_TOLERANCE_SECONDS,
    SAVE_INTERVAL,
)
from .data.config import IntegrationConfig
from .data.entity_type import PRESENCE_INPUT_TYPES, InputType
from .errors import failed, not_ready_after
from .health.monitor import SensorHealthRepairs
from .input_entity import register_known_sensors
from .learning.analysis_schedule import AnalysisSchedule
from .learning.area_accuracy import AreaAccuracy
from .learning.area_fusion import AreaFusion
from .learning.area_ground_truth import AreaGroundTruth
from .learning.area_statistics import nothing_learned
from .learning.area_transitions import AreaTransitions
from .learning.household import Household
from .learning.learned_state import LearnedState
from .learning.metrics import TickSample
from .learning.old_database import async_delete_seed_copies, async_explain_old_database
from .learning.prior_statistics import (
    KEYED_BY_STATISTICS_KEY,
    KEYED_MARKER,
    ZONE_STORE_KEY_PREFIX,
    PriorStatistics,
    keyed_store_data,
)
from .learning.recorder_seed import RecorderSeed
from .learning.removal import async_remove_retired_stores
from .learning.sensor_statistics import SensorStatistics, learnable_sensors
from .orphaned_areas import async_cleanup_orphaned_areas
from .source_entities import SourceEntities
from .tracker.door_holds import DoorHolds
from .tracker.room_trackers import RoomTrackers
from .utils import format_area_names
from .whole_home.live import WholeHome

_LOGGER = logging.getLogger(__name__)

#: AOD's config entry: its ``runtime_data`` is the running coordinator.
type AreaOccupancyConfigEntry = ConfigEntry[AreaOccupancyCoordinator]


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


class AreaOccupancyCoordinator(DataUpdateCoordinator[dict[str, Any]]):
    """Manage fetching and combining data for area occupancy."""

    # Home Assistant allows none; this one always has its own.
    config_entry: AreaOccupancyConfigEntry

    def __init__(
        self, hass: HomeAssistant, config_entry: AreaOccupancyConfigEntry
    ) -> None:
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

        # All Areas and each floor, over the areas.
        self.zones: Zones = Zones(self)

        self.source_entities: SourceEntities = SourceEntities(self)
        self._global_decay_timer: CALLBACK_TYPE | None = None
        # The analysis timer, and whether an analysis is running.
        self.analysis: AnalysisSchedule = AnalysisSchedule(self)
        self._save_timer: CALLBACK_TYPE | None = None
        self._setup_complete: bool = False
        # Set while what's in memory came from the Stores, so a save can't
        # put a half set up or torn down coordinator over them.
        self._stores_loaded: bool = False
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
        self._stop_listener_remove: CALLBACK_TYPE | None = None

        # Movement between areas (#603): the counts, and who is next to whom.
        self.transitions: AreaTransitions = AreaTransitions(self)
        # Accuracy (#499): each area's ticks, score and daily tallies.
        self.accuracy: AreaAccuracy = AreaAccuracy(self)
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
        # When someone was really there (#603), and each motion sensor's kind.
        self.ground_truth: AreaGroundTruth = AreaGroundTruth(self)
        # The room trackers (#743), and each area's decision last tick.
        self.room_trackers: RoomTrackers = RoomTrackers(self)
        # Closed-door holds (#558) and motion sensors' clear times (#868).
        self.door_holds: DoorHolds = DoorHolds(self)
        # Areas whose Wasp in Box sensor the platform created; when the
        # setting changes, the entry reloads to add or remove it (#705).
        self.wasp_sensor_areas: set[str] = set()
        # Who is home (#584, #690), and what that does to each area's prior.
        self.household: Household = Household(self)
        # Learned fusion (#501): while an area's gate is open its sensors
        # carry their learned weights.
        self.fusion: AreaFusion = AreaFusion(self)
        # The experimental whole-home model (#1235); idle while switched off.
        self.whole_home: WholeHome = WholeHome(self)

    def by_area_name(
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
        lookup: str | None
        for name, key in self.area_ids().items():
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
    def can_save(self) -> bool:
        """Whether the Stores may be written from what is in memory.

        Not before they have all been read, nor after shutdown: Home
        Assistant shuts a coordinator down a second time once its areas are
        gone, and saving then would empty them (#1052).
        """
        return self._stores_loaded and bool(self.areas)

    def by_area_id(self, by_name: Mapping[str, Any]) -> dict[str, Any]:
        """A per-area Store's data as saved: keyed by area id, and marked.

        An entry whose area has no known id is left out, never written under
        its name: the marker says every key is an id.
        """
        ids = self.area_ids()
        return keyed_store_data(
            {ids[name]: data for name, data in by_name.items() if name in ids}
        )

    def area_ids(self) -> dict[str, str]:
        """Each loaded area's name to its area id, its stable statistics key."""
        return {
            name: area.config.area_id
            for name, area in self.areas.items()
            if area.config.area_id
        }

    def area_by_id(self, area_id: str) -> Area | None:
        """The loaded area with this Home Assistant area id."""
        return next(
            (a for a in self.areas.values() if a.config.area_id == area_id), None
        )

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

    def seed_source(self) -> RecorderSeed:
        """Where seeds come from, opened on first use."""
        if self._seed_source is None:
            self._seed_source = RecorderSeed(self)
        return self._seed_source

    async def async_close_seed_source(self) -> None:
        """Drop what seeding read, once an analysis is done with it."""
        self._seed_source = None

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

    def _load_areas_from_config(self) -> list[str]:
        """Load areas from the config entry's area subentries.

        Reads one area configuration per ``SUBENTRY_TYPE_AREA`` subentry;
        the ``CONF_AREAS`` list it used to read is gone as of CONF_VERSION 19.

        Returns:
            List of area_ids that were not found in the Home Assistant registry
            (orphaned areas whose HA area was deleted).
        """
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
            if area_name in self.areas:
                _LOGGER.warning("Duplicate area name %s, skipping", area_name)
                continue

            # Create Area for this area.
            self.areas[area_name] = Area(
                coordinator=self,
                area_name=area_name,
                area_data=area_data,
                subentry_id=subentry_id,
            )
            self.get_area_handle(area_name).attach(self.areas[area_name])
            _LOGGER.debug("Loaded area: %s (ID: %s)", area_name, area_id)

        return orphaned_area_ids

    def get_area_handle(self, area_name: str) -> AreaDeviceHandle:
        """Return a stable handle for the requested area."""
        handle = self._area_handles.get(area_name)
        if handle is None:
            handle = AreaDeviceHandle(self, area_name)
            self._area_handles[area_name] = handle
        return handle

    def get_area(self, area_name: str) -> Area | None:
        """The area of this name, or None if there is none."""
        return self.areas.get(area_name)

    def get_area_names(self) -> list[str]:
        """Get list of all configured area names."""
        return list(self.areas.keys())

    def _prune_learned_state(self) -> None:
        """Forget saved state of areas no longer configured.

        An area whose Home Assistant area was deleted, or one removed while AOD
        wasn't running would otherwise get its old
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
        # The periodic save too: the final save is made here.
        self._cancel_timers()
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
            raise failed("no_areas")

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
                } or {key: name for name, key in self.area_ids().items()}
            names_then = self.learned_state.legacy_names

            # Clean up areas whose HA area was deleted (removes config, device,
            # entities and statistics so the user isn't left with orphans)
            if orphaned_area_ids:
                await async_cleanup_orphaned_areas(self, orphaned_area_ids)
            self._prune_learned_state()

            self._validate_areas_configured()
            register_known_sensors(self)

            await self.sensor_health_repairs.async_load()

            # Delete the Stores of learning removed since (#745).
            await async_remove_retired_stores(self.hass, self.entry_id)

            # Restore the prior statistics' hours in progress (#500)
            # Keyed by each area's id, so a rename keeps them (#892).
            await self.prior_statistics.async_load(self.area_ids())
            await self.sensor_statistics.async_load(self.area_ids())
            # The house-wide context counts and hour in progress (#690)
            await self.household.context.async_load(self.area_ids())

            await self.accuracy.async_restore(names_then)

            await self.ground_truth.async_restore(names_then)

            await self.door_holds.async_restore(names_then)
            await self.room_trackers.async_restore(names_then)
            await self.transitions.async_restore(names_then)

            await self.household.async_restore(names_then)

            await self.fusion.async_restore(names_then)

            _LOGGER.info(
                "Initializing Area Occupancy for %d area(s): %s",
                len(self.areas),
                ", ".join(self.areas.keys()),
            )

            # Priors, likelihoods, decay and evidence as they were (#721).
            await async_delete_seed_copies(self.hass)
            # Asked before the restore, for the old database's explanation below.
            learning_starts_again = nothing_learned(self)
            await self._async_restore_learned_state()
            # Reconcile restored entity state with current HA reality: the
            # saved decay and evidence date from before the restart.
            self._reconcile_entity_state()

            # Record every area as it is now (saved below).
            self._capture_learned_state()
            await self.transitions.async_load_snapshot()

            await self.source_entities.async_track_areas()

            # Start timers only after everything is ready
            self._start_decay_timer()
            self._start_save_timer()
            # Analysis timer is async and runs in background
            await self.analysis.async_start()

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
            self.zones.build_floors()
            await self.zone_statistics.async_load(
                {key: self.zones.statistics_key(key) for key in self.zones.members()}
            )

            # Every Store has been read: from here they may be saved. Save now,
            # so a crash before the first periodic save loses nothing. A
            # failed save isn't fatal: the periodic save tries again.
            self._stores_loaded = True
            try:
                await self.transitions.async_save()
                await self.ground_truth.async_save()
                await self.room_trackers.async_save()
                await self.door_holds.async_save()
                await self.household.async_save_away_priors()
                await self.accuracy.async_save()
                await self.fusion.async_save()
                await self.learned_state.async_save()
            except (HomeAssistantError, OSError) as err:
                _LOGGER.warning("Could not save the learned state: %s", err)
            else:
                # Once: the next start finds the Store just written.
                if learning_starts_again:
                    await async_explain_old_database(self.hass)

            # Mark setup as complete before initial refresh to prevent debouncer conflicts
            self._setup_complete = True
            self.whole_home.start()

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
            raise not_ready_after(err) from err
        except (OSError, RuntimeError) as err:
            self._cancel_timers_and_listeners()
            _LOGGER.exception("Unexpected error during coordinator setup")
            raise not_ready_after(err) from err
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
        self.household.observe_motion(now)
        self.household.mark_published(now)
        # A fusion gate whose scores left its window at midnight shuts
        # before this tick's probabilities use a learned weight (#501).
        _ = self.fusion.refresh_gates(now)
        for area_name, area in self.areas.items():
            self.door_holds.observe(area_name, area, now)

        return self.whole_home.decide(self._tick_areas(now), now)

    def _tick_areas(self, now: datetime) -> dict[str, Any]:
        """Work out every area's figures for this tick, and learn from it.

        Shared by ``update`` and the decay timer's no-decay path, which
        discards the result: the learners need a steady tick either way.
        """
        # Step the room trackers before any probability is read, so this
        # tick's evidence (an arrival) counts on this tick (#743).
        for area_name, area in self.areas.items():
            self.room_trackers.observe(area_name, area, now)

        result = {}
        for area_name, area in self.areas.items():
            probability = area.probability()
            is_occupied = self.room_trackers.decide_occupied(
                area_name, area, probability
            )
            self._record_tick(area_name, area, now, probability, is_occupied)
            result[area_name] = {"probability": probability, "occupied": is_occupied}
        # Once, with every area labelled: a move between two rooms in one
        # tick, and the memory restored after a restart, need the whole
        # picture (#1208).
        self.transitions.shadow.observe(
            now=now,
            labels=self.ground_truth.labels,
            adjacency=self.transitions.snapshot.adjacency_index,
        )
        self._observe_zones(now)
        self.household.observe_context(
            now, latest=self.ground_truth.labels, observed=self.ground_truth.observed
        )
        return result

    def _observe_zones(self, now: datetime) -> None:
        """Feed this tick into the zones' prior statistics (#557).

        Counted as the old zone prior counted the rooms' history: the zone
        is occupied while any member is, and watched while every member is
        (or while it is occupied); time the away-mode entity is on is
        neither, as for the rooms.
        """
        away = self.household.away_entity_on()
        for key, (_zone, names) in self.zones.members().items():
            if any(name not in self.ground_truth.labels for name in names):
                continue
            occupied = any(self.ground_truth.labels[name] for name in names)
            observed = occupied or all(
                self.ground_truth.observed.get(name, False) for name in names
            )
            self.zone_statistics.observe(
                key,
                self.zones.statistics_key(key),
                now,
                occupied=occupied and not away,
                observed=observed and not away,
                max_gap_seconds=OBSERVED_GAP_TOLERANCE_SECONDS,
            )

    def _record_tick(
        self,
        area_name: str,
        area: Area,
        now: datetime,
        probability: float,
        is_occupied: bool,
    ) -> None:
        """Feed one area's tick to accuracy and the learners.

        Does not touch ``self.data`` or notify listeners, so calling it
        outside a full ``update()`` (see ``_handle_decay_timer``) has no
        effect on entity state or the refresh cadence.
        """
        truth = self.ground_truth.label(area_name, area, now)
        self._observe_likelihoods(area_name, area, now, truth)
        self.ground_truth.labels[area_name] = truth
        self.accuracy.record(
            area_name,
            TickSample(
                timestamp=now,
                probability=probability,
                occupied=is_occupied,
                truth=truth,
                fading=_area_is_fading(area),
            ),
        )
        away = self.household.away(now)
        # Every tick, so the last-reported time stays fresh while occupied.
        reporting = self.ground_truth.motion_reporting(area_name, area, now)
        self.ground_truth.observed[area_name] = truth or reporting
        # The prior's statistics (#500): time the away-mode entity is on (a
        # holiday) is neither occupied nor observed. Everyday outings stay
        # in, so the prior is how often the room is occupied at that hour;
        # whether anyone is home is house-wide context (#690), applied on
        # top, not folded into the prior.
        vacation = self.household.away_entity_on()
        self.prior_statistics.observe(
            area_name,
            area.statistics_key,
            now,
            occupied=truth and not vacation,
            observed=(truth or reporting) and not vacation,
            max_gap_seconds=OBSERVED_GAP_TOLERANCE_SECONDS,
        )
        self.household.record(area_name, area, now, away=away)
        self.fusion.record(area_name, area, now, truth=truth)

    def _observe_likelihoods(
        self, area_name: str, area: Area, now: datetime, truth: bool
    ) -> None:
        """Feed this tick into the area's likelihood statistics (#500)."""
        entities = area.entities.entities
        # The learnable sensors only, labelled with away time included.
        learnable = learnable_sensors(entities)
        numeric: dict[str, float] = {}
        for entity_id in learnable.numeric:
            state = entities[entity_id].state
            if state is None:
                continue
            try:
                numeric[entity_id] = float(state)
            except TypeError, ValueError:
                continue
        self.sensor_statistics.observe(
            area_name,
            area.statistics_key,
            now,
            occupied=truth,
            binary={
                entity_id: (
                    entities[entity_id].evidence is True,
                    entities[entity_id].available,
                )
                for entity_id in learnable.binary
            },
            numeric=numeric,
            max_gap_seconds=OBSERVED_GAP_TOLERANCE_SECONDS,
        )

    async def async_save_stores(self) -> None:
        """Save every learned state kept in Home Assistant Stores.

        Runs on Home Assistant's stop event, on the periodic save timer and
        on unload: HA does not unload config entries when it stops, so
        ``async_shutdown`` alone never runs on a restart. Each Store is saved
        on its own, so one failure doesn't stop the rest.
        """
        if not self.can_save:
            return
        saves: tuple[tuple[str, Callable[[], Awaitable[None]]], ...] = (
            ("learned state", self.async_save_learned_state),
            ("prior statistics", self.prior_statistics.async_save),
            ("sensor statistics", self.sensor_statistics.async_save),
            ("zone statistics", self.zone_statistics.async_save),
            ("house context", self.household.async_save_context),
            ("live transition counts", self.transitions.async_save),
            ("ground-truth labellers", self.ground_truth.async_save),
            ("room trackers", self.room_trackers.async_save),
            ("closed-door holds", self.door_holds.async_save),
            ("away priors", self.household.async_save_away_priors),
            ("accuracy history", self.accuracy.async_save),
            ("learned-fusion state", self.fusion.async_save),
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
        if not self.can_save:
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
        self.analysis.cancel_first_run()
        self.source_entities.stop()
        self.whole_home.stop()
        self._cancel_timers()

    def _cancel_timers(self) -> None:
        """Cancel the save, decay and analysis timers, whichever are waiting."""
        for cancel in (self._save_timer, self._global_decay_timer):
            if cancel is not None:
                cancel()
        self._save_timer = self._global_decay_timer = None
        self.analysis.disarm()

    async def async_shutdown(self) -> None:
        """Shutdown the coordinator.

        The order matters: timers and listeners first, so nothing runs after
        the final save; then the areas, the aggregators that refer to them,
        and what seeding read.
        """
        _LOGGER.info(
            "Starting coordinator shutdown for areas: %s",
            format_area_names(self),
        )

        # Cancel every timer and listener before the final save, so no state
        # change or timer runs work the save would miss (#881). This also sets
        # ``stop_requested``: a reload unloads without the stop event, and a
        # racing analysis must still bail.
        self._cancel_timers_and_listeners()

        # Persist the learned state kept in HA Stores. The areas go below, so
        # nothing may be saved after this.
        await self.async_save_stores()
        self._stores_loaded = False

        # Unloading is not area removal: retain shared repairs and their Ignore
        # choices, including choices archived after a problem changed type.
        try:
            await self.sensor_health_repairs.async_shutdown()
        except (HomeAssistantError, OSError, RuntimeError) as err:
            _LOGGER.warning("Failed to save sensor health Ignore choices: %s", err)
        for area in list(self.areas.values()):
            await area.async_cleanup()

        # After the areas, to break the circular references to them.
        self.zones.clear()

        await self.async_close_seed_source()

        # Named before they are cleared, for the log.
        area_names_str = format_area_names(self)
        self.areas.clear()

        _LOGGER.info("Coordinator shutdown completed for areas: %s", area_names_str)
        await super().async_shutdown()

    # --- Save Timer Handling ---
    def _start_save_timer(self) -> None:
        """Start the periodic save timer (runs every 10 minutes)."""
        if self._save_timer is not None:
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
            for area_name, tracker in self.room_trackers.trackers.items():
                self.room_trackers.maybe_adapt(area_name, tracker, now)
            self.whole_home.keep_up(now)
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
        if self._global_decay_timer is not None:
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
            # The whole-home model must step on time in a quiet house too.
            if decay_enabled or self.door_holds.running or self.whole_home.deciding:
                await self.async_refresh()
            else:
                # This path computes probabilities without update(), so a fusion
                # gate that shut at midnight must be re-checked here too (#501).
                gates_changed = self.fusion.refresh_gates(dt_util.utcnow())
                button_expired = False
                for area in self.areas.values():
                    press_counts = area.button_press_counts()
                    for entity in area.entities.entities.values():
                        if entity.type.input_type is not InputType.BUTTON:
                            continue
                        button_expired |= entity.has_new_evidence(
                            count_button_press=press_counts
                        )
                if button_expired:
                    await self.async_refresh()
                # Accuracy and the learners (#499/#500) need a steady tick
                # even when no area has decay enabled: evidence-triggered
                # refreshes leave gaps too long for their statistics. Tick
                # directly rather than through ``async_refresh()``, so users
                # who disabled decay to reduce state churn see no change.
                now = dt_util.utcnow()
                self.household.observe_motion(now)
                _ = self._tick_areas(now)
                # The house reading away (or no longer), or an area's context
                # shift changing, changes priors with no sensor event. Publish
                # then, and only then, so a house without decay still gets
                # just the refreshes it needs.
                house_changed = self.household.changed_since_published(now)
                if gates_changed or house_changed:
                    await self.async_refresh()
        except Exception:
            # One failing area mustn't stop the tick for good: no decay, no
            # room tracker steps, no learning ticks until a restart (#880).
            _LOGGER.exception("Decay tick failed; trying again next tick")
        finally:
            # Reschedule — but not if shutdown was signalled during
            # ``async_refresh``. Same rearm-leak avoidance as the save and
            # analysis timers.
            if not self._stop_requested:
                self._start_decay_timer()
