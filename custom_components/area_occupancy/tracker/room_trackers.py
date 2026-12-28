"""Each area's room tracker (#743), and the decision it leads to.

Holds the areas' trackers with their Store, which media players count
(#1106), and whether each area was occupied as of the last tick. The model
itself is in ``room_tracker``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import logging
from typing import TYPE_CHECKING, Any

from homeassistant.const import STATE_PAUSED
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import (
    DOMAIN,
    ROOM_TRACKER_ADAPT_INTERVAL_SECONDS,
    ROOM_TRACKER_CLEAR_DEFAULT,
    ROOM_TRACKER_SAVE_INTERVAL_SECONDS,
    ROOM_TRACKER_STORE_KEY_PREFIX,
    ROOM_TRACKER_STORE_VERSION,
)
from ..data.entity_type import InputType
from ..data.media_support import MediaSupport, PlayerLook, WayIn
from ..data.purpose import AreaPurpose
from .readings import channel_on, door_motion_of, doors_of, raw_activity, read_doors
from .room_tracker import (
    GROUP_BATHROOM,
    GROUP_OTHER,
    GROUP_PASSAGEWAY,
    GROUP_SLEEPING,
    KIND_MEDIA,
    RoomTracker,
    TrackerState,
    is_night,
    run_adapt,
)

if TYPE_CHECKING:
    from ..area import Area
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


class RoomTrackers:
    """The room trackers of one config entry's areas."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with no trackers; ``async_restore`` reads the Store."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        # The room tracker (#743): each area's "is anyone still here?" in
        # place of its decay, once engaged (tracker/room_tracker.py).
        self.trackers: dict[str, RoomTracker] = {}
        self.store: Store[dict[str, dict[str, Any]]] = Store(
            coordinator.hass,
            ROOM_TRACKER_STORE_VERSION,
            f"{ROOM_TRACKER_STORE_KEY_PREFIX}.{coordinator.entry_id}",
        )
        self.saved_at: datetime | None = None
        self.adapting: bool = False
        # Which of each area's media players count (#1106). Not saved.
        self.media_support: dict[str, MediaSupport] = {}
        #: Per area, how many times its tracker was reset (so a backfill
        #: started before a reset doesn't install after it).
        self.resets: dict[str, int] = {}
        # Each area's decision last tick: an engaged area stays occupied
        # until its probability falls below the clear level.
        self.latch: dict[str, bool] = {}

    async def async_restore(self, names_then: Mapping[str, str] | None = None) -> None:
        """Restore the room trackers (#743)."""
        stored_trackers = self._coordinator.by_area_name(
            await self.store.async_load(), names_then or {}
        )
        for area_name, data in stored_trackers.items():
            try:
                restored = RoomTracker(TrackerState.from_dict(data))
                self.trackers[area_name] = restored
                # A room held between the clear and switch-on levels must
                # not read vacant after a restart: bring back the decision
                # saved with the belief (an older save has none, so infer it).
                saved = data.get("occupied")
                if isinstance(saved, bool):
                    self.latch[area_name] = saved
                elif restored.engaged:
                    self.latch[area_name] = bool(
                        restored.probability >= self.clear_threshold(area_name)
                    )
                self._resume_media(area_name, restored)
            except (ValueError, KeyError, TypeError, AttributeError) as err:
                # A malformed store starts the room over (on decay meanwhile).
                _LOGGER.warning("Room tracker for %s not restored: %s", area_name, err)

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
            or not self.latch.get(area_name, False)
            or tracker.probability < self.clear_threshold(area_name)
        ):
            return
        seen_at, readable = look
        support = self.media_support.setdefault(area_name, MediaSupport())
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

    async def async_save(self) -> None:
        """Persist the room trackers, at most hourly (and at shutdown)."""
        if not self._coordinator.can_save:
            return
        now = dt_util.utcnow()
        if (
            not self._coordinator.stop_requested
            and self.saved_at is not None
            and (now - self.saved_at).total_seconds()
            < ROOM_TRACKER_SAVE_INTERVAL_SECONDS
        ):
            return
        await self.store.async_save(
            self._coordinator.by_area_id(
                {
                    name: {
                        **t.state.to_dict(),
                        "occupied": bool(self.latch.get(name, False)),
                    }
                    for name, t in self.trackers.items()
                }
            )
        )
        self.saved_at = now

    def tracker_for(self, area_name: str) -> RoomTracker | None:
        """The area's room tracker, if it has one."""
        return self.trackers.get(area_name)

    def engaged(self, area_name: str) -> bool:
        """Whether the area uses its room tracker in place of decay."""
        tracker = self.trackers.get(area_name)
        return tracker is not None and tracker.engaged

    def forget(self, area_name: str) -> None:
        """Drop the area's room tracker and its decision (a learning reset).

        The area goes back to decay and starts collecting history again. A
        fit still running applies to the dropped tracker, not the new one,
        and the next save isn't held back by the hourly limit.
        """
        _ = self.trackers.pop(area_name, None)
        _ = self.latch.pop(area_name, None)
        self.saved_at = None
        # A backfill already running for the area mustn't install after this.
        self.resets[area_name] = self.resets.get(area_name, 0) + 1

    def clear_threshold(self, area_name: str) -> float:
        """The level below which an engaged area's occupancy clears.

        It switches on at :meth:`on_threshold`. The learned level (#499)
        once the area's tracker has learned one, else the default, or a little
        above where the empty room settles if that is higher (#1124).
        """
        tracker = self.trackers.get(area_name)
        if tracker is None:
            return ROOM_TRACKER_CLEAR_DEFAULT
        return tracker.clear_level

    def on_threshold(self, area_name: str, area: Area) -> float:
        """The level at which the area switches on.

        For an area on its room tracker, the learned level (#499) once it
        has one (within 0.15 of the slider); otherwise the slider.
        """
        tracker = self.trackers.get(area_name)
        if (
            tracker is not None
            and tracker.state.learned_on is not None
            and area.room_tracker() is not None
        ):
            return tracker.state.learned_on
        return area.threshold()

    def decide_occupied(self, area_name: str, area: Area, probability: float) -> bool:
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
            and self.latch.get(area_name, False)
            # In use, not just engaged: decay off keeps an area off it.
            and area.room_tracker() is not None
        ):
            occupied = bool(probability >= self.clear_threshold(area_name))
        self.latch[area_name] = occupied
        return occupied

    def occupied_latch(self, area_name: str) -> bool:
        """The area's decision as of the last tick."""
        return self.latch.get(area_name, False)

    def inputs(self, area_name: str, area: Area) -> tuple[list[str], list[str], str]:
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
        tracker = self.trackers.get(area_name)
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
                kinds.append(self._coordinator.ground_truth.sensor_kind(entity_id)[0])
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
    def partial_override(area: Area) -> dict[str, bool]:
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
                on=channel_on(entity) is True,
                paused=entity.state == STATE_PAUSED,
                changed=entity.state_changed_at,
            )
            for entity_id, entity in entities.items()
            if entity.type.input_type == InputType.MEDIA
        }
        if not players:
            return {}
        motion = {
            entity_id: channel_on(entity)
            for entity_id, entity in entities.items()
            if entity.type.input_type == InputType.MOTION and entity.weight > 0
        }
        # Whether a room has one way in is the closed-door hold's setting:
        # with it off, there may be a doorway nothing watches.
        way_in = None
        if area.config.closed_door_hold and (doors := doors_of(area)):
            way_in = WayIn(
                doors_open=read_doors(str(door.state) for door in doors),
                limit=float(area.config.wasp_in_box.max_duration),
                door_motion=door_motion_of(area),
            )
        return self.media_support.setdefault(area_name, MediaSupport()).observe(
            now, motion, players, way_in
        )

    def silent_media(self, area_name: str) -> set[str]:
        """The area's media players whose latest "on" doesn't count (#1106)."""
        support = self.media_support.get(area_name)
        return support.silent if support is not None else set()

    def observe(self, area_name: str, area: Area, now: datetime) -> None:
        """Step the area's room tracker."""
        channels, kinds, group = self.inputs(area_name, area)
        tracker = self.trackers.setdefault(area_name, RoomTracker())
        tracker.configure(channels, kinds, group, self.partial_override(area))
        neighbours = self._coordinator.transitions.snapshot.adjacency_index.get(
            area_name, set()
        )
        entities = area.entities.entities.values()
        # None when a door can't be read: the tracker keeps the last known
        # state rather than see an opening when it comes back.
        doors = [e for e in entities if e.type.input_type == InputType.DOOR]
        doors_open = read_doors(str(e.state) for e in doors)
        # Motion that can't be read is unseen, not quiet. Media players are
        # often unavailable when off, so they don't count here.
        motion = [e for e in entities if e.type.input_type == InputType.MOTION]
        observed = not motion or any(e.evidence is not None for e in motion)
        # While the household reads away, a media player left playing is not
        # someone in the room (#831): it reads off, as it does when it stops.
        # The room isn't seen quiet, though, so the player reading on again
        # when away ends isn't an arrival.
        away = self._coordinator.household.away(now)
        media = self.media_readings(area_name, area, now)
        raw = {
            entity_id: media[entity_id]
            if entity_id in media
            else channel_on(area.entities.entities[entity_id])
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
                name: raw_activity(
                    self._coordinator.areas[name],
                    self.media_readings(name, self._coordinator.areas[name], now),
                )
                for name in neighbours
                if name in self._coordinator.areas
            },
            night=is_night(
                now,
                self._coordinator.integration_config.sleep_start,
                self._coordinator.integration_config.sleep_end,
            ),
            observed=observed,
            has_doors=bool(doors),
            masked=bool(held_off),
        )

    def maybe_adapt(self, area_name: str, tracker: RoomTracker, now: datetime) -> None:
        """Start the area's daily fit if it's due and no other is running."""
        if self.adapting or self._coordinator.stop_requested:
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
        area = self._coordinator.areas.get(area_name)
        if area is None:
            return
        self.adapting = True
        job = tracker.snapshot(slider=area.threshold())
        sleep_start = self._coordinator.integration_config.sleep_start
        sleep_end = self._coordinator.integration_config.sleep_end

        async def _adapt() -> None:
            try:
                result = await self._coordinator.hass.async_add_executor_job(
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
                self.adapting = False

        _ = self._coordinator.hass.async_create_background_task(
            _adapt(), f"{DOMAIN} room tracker fit {area_name}"
        )

    def rename_entity(self, area_name: str, old: str, new: str) -> None:
        """Follow a sensor's new entity id."""
        support = self.media_support.get(area_name)
        if support is not None:
            support.rename_entity(old, new)
        tracker = self.trackers.get(area_name)
        if tracker is not None:
            # Same column, same history: the room isn't started over.
            tracker.rename_entity(old, new)
            # Save it with the new config, not up to an hour later: a
            # crash in between would read the new id as a new channel.
            self.saved_at = None
