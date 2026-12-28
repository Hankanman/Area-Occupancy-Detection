"""Each area's closed-door hold (#558), kept from its doors and motion sensors.

Holds the areas' holds with their Store, and the motion sensors' clear times
(#868). The hold itself is in ``door_hold``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import logging
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.const import STATE_ON
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import DOOR_HOLD_STORE_KEY_PREFIX, DOOR_HOLD_STORE_VERSION
from ..data.entity_type import InputType
from ..data.sensor_kind import has_fixed_tail
from ..learning.likelihood_statistics import rekey
from ..learning.recorder_seed import async_clear_times
from .door_hold import DOOR_HOLD_CONFIRMING_TYPES, DoorHold, DoorHoldState
from .readings import door_motion_of, doors_of, read_doors
from .room_tracker import KIND_PRESENCE

if TYPE_CHECKING:
    from ..area import Area
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


class DoorHolds:
    """The closed-door holds of one config entry's areas."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with no holds; ``async_restore`` reads the Store."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        # Persisted, so a restart keeps a hold.
        self.holds: dict[str, DoorHold] = {}
        # Motion sensors' clear times in seconds (#868), from the recorder.
        self.clear_times: dict[str, float] = {}
        self._store: Store[dict[str, dict[str, Any]]] = Store(
            coordinator.hass,
            DOOR_HOLD_STORE_VERSION,
            f"{DOOR_HOLD_STORE_KEY_PREFIX}.{coordinator.entry_id}",
        )

    async def async_restore(self, names_then: Mapping[str, str]) -> None:
        """Restore the closed-door holds (#558) for known areas."""
        stored_holds = self._coordinator.by_area_name(
            await self._store.async_load(), names_then
        )
        for area_name in self._coordinator.areas:
            if area_name in stored_holds:
                self.holds[area_name] = DoorHold(
                    DoorHoldState.from_dict(stored_holds[area_name])
                )

    async def async_save(self) -> None:
        """Persist the closed-door holds via the HA storage helper."""
        if not self._coordinator.can_save:
            return
        await self._store.async_save(
            self._coordinator.by_area_id(
                {name: hold.state.to_dict() for name, hold in self.holds.items()}
            )
        )

    def hold_for(self, area_name: str) -> DoorHold | None:
        """The area's closed-door hold, if it has one (#558)."""
        return self.holds.get(area_name)

    @property
    def running(self) -> bool:
        """Whether a hold must expire or fade on time, so needs the timer."""
        return any(
            hold.state.held_from is not None
            or hold.state.fade_from is not None
            or (hold.waiting_on_trailing and self.clear_times)
            for hold in self.holds.values()
        )

    def observe(self, area_name: str, area: Area, now: datetime) -> None:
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
        doors = doors_of(area)
        if not area.config.closed_door_hold or not doors:
            _ = self.holds.pop(area_name, None)
            return
        door_motion = door_motion_of(area)
        sensors = [
            entity
            for entity in area.entities.entities.values()
            if getattr(entity, "is_stuck", False) is not True
            and entity.entity_id not in door_motion
        ]
        decay = area.config.decay
        media = self._coordinator.room_trackers.media_readings(area_name, area, now)
        active_motion = [
            entity.entity_id
            for entity in sensors
            if entity.evidence is True and entity.type.input_type == InputType.MOTION
        ]
        motion_runs = {
            entity.entity_id: (since, self.clear_times[entity.entity_id])
            for entity in sensors
            if entity.entity_id in active_motion
            and entity.entity_id in self.clear_times
            and (since := entity.state_changed_at) is not None
        }
        self.holds.setdefault(area_name, DoorHold()).observe(
            now,
            doors_open=read_doors(str(door.state) for door in doors),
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
                        and self._coordinator.ground_truth.sensor_kind(
                            entity.entity_id
                        )[0]
                        == KIND_PRESENCE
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
        if "recorder" not in self._coordinator.hass.config.components:
            return
        sensors: dict[str, list[str]] = {}
        for area in self._coordinator.areas.values():
            if not (area.config.closed_door_hold and doors_of(area)):
                continue
            door_motion = door_motion_of(area)
            sensors |= {
                entity.entity_id: entity.active_states or [STATE_ON]
                for entity in area.entities.entities.values()
                if entity.type.input_type == InputType.MOTION
                and entity.entity_id not in door_motion
                and has_fixed_tail(self._coordinator.hass, entity.entity_id)
            }
        try:
            self.clear_times = await async_clear_times(
                self._coordinator.hass, sensors, dt_util.utcnow()
            )
        except SQLAlchemyError as err:
            _LOGGER.warning("Could not read motion sensor history: %s", err)
            self._coordinator.analysis_problems.append("the motion history")

    def rename_entity(self, area_name: str, old: str, new: str) -> None:
        """Follow a sensor's new entity id."""
        # Not learned again until the next analysis.
        rekey(self.clear_times, old, new)
        hold = self.holds.get(area_name)
        if hold is not None and hold.state.motion_active:
            # Or a sensor that is on would read as having just come on.
            hold.state.motion_active = sorted(
                new if e == old else e for e in hold.state.motion_active
            )
