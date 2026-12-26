"""What a room's sensors say right now, as the room tracker and door holds read it.

These read raw states: no motion timeout, no decay and no learned weight.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN

from ..data.entity_type import InputType
from .room_tracker import any_reading

if TYPE_CHECKING:
    from ..area import Area
    from ..data.entity import Entity

#: Recorded states that read as unreadable, as ``Entity.state`` treats them.
_UNREADABLE_STATES = frozenset({STATE_UNKNOWN, STATE_UNAVAILABLE, "", "NaN", "nan"})

_DOOR_OPEN_STATES = frozenset({"on", "open"})
_DOOR_CLOSED_STATES = frozenset({"off", "closed"})

# Device classes of a motion channel that report the room itself, so one on
# a door sensor's device is not that door's own swing detector.
_ROOM_PRESENCE_DEVICE_CLASSES = frozenset({"presence", "occupancy"})


def channel_reading(entity: Any, state: Any) -> bool | None:
    """Read a room-tracker channel, treating unavailable media as off."""
    if state is None or state in _UNREADABLE_STATES:
        return False if entity.type.input_type == InputType.MEDIA else None
    return entity.evidence_for(state) is True


def channel_on(entity: Any) -> bool | None:
    """A room tracker channel's raw state, without the motion timeout.

    An unreadable entity stays unknown; unavailable media is off, and a
    sensor flagged stuck active is off.
    """
    if getattr(entity, "is_stuck", False) is True:
        return False
    reading: bool | None = entity.evidence
    if reading is None and entity.type.input_type == InputType.MEDIA:
        return False
    return reading


def raw_activity(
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
        says[entity.entity_id] if entity.entity_id in says else channel_on(entity)
        for entity in area.entities.entities.values()
        if entity.type.input_type in (InputType.MOTION, InputType.MEDIA)
    )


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


def doors_of(area: Area) -> list[Entity]:
    """The area's door sensors."""
    return [
        entity
        for entity in area.entities.entities.values()
        if entity.type.input_type == InputType.DOOR
    ]


def door_motion_of(area: Area) -> frozenset[str]:
    """The area's motion entities that report a door, not the room (#558)."""
    devices = {
        device_id
        for door in doors_of(area)
        if (device_id := door.device_id) is not None
    }
    return frozenset(
        entity.entity_id
        for entity in area.entities.entities.values()
        if _is_door_motion_channel(entity, devices)
    )


def read_doors(states: Iterable[str]) -> bool | None:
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


def door_reading(state: Any) -> bool | None:
    """One door's state as the hold reads it: open, closed or unreadable."""
    return read_doors([str(state.state)] if state is not None else ["unavailable"])
