"""Build a room's tracker from the recorder's history, on request (#743).

Reads the recorder, replays it through :mod:`.backfill`, fits the result and
installs it if it holds more history than the live tracker.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cache, partial
from typing import TYPE_CHECKING, Any, Self, cast

from homeassistant.const import STATE_ON, STATE_PAUSED
from homeassistant.util import dt as dt_util

from ..data.entity_type import InputType
from .backfill import HouseAway, RoomInputs, RoomMedia, Series, replay
from .fit import run_adapt
from .media_support import PlayerLook
from .model import KIND_MEDIA
from .readings import channel_reading, door_motion_of
from .room_tracker import RoomTracker

if TYPE_CHECKING:
    from homeassistant.core import State

    from ..area import Area
    from ..coordinator import AreaOccupancyCoordinator
    from ..data.entity import Entity


#: Sensors' recorded states: entity id -> when each began, and what it was.
type Changes = Mapping[str, Sequence[tuple[datetime, str]]]


@dataclass(frozen=True)
class Room:
    """A room as it was when the backfill began.

    Reading the recorder takes a while, and the live room can change
    meanwhile: a settings edit rebuilds its entities, a renamed sensor gets a
    new id, a removed room goes.
    """

    entities: dict[str, Entity]
    closed_door_hold: bool
    door_limit: float
    door_motion: frozenset[str]

    @classmethod
    def of(cls, area: Area) -> Self:
        """Note what the replay needs of an area.

        The entities are copies: they are read off the event loop, while the
        live ones go on changing.
        """
        return cls(
            entities={
                entity_id: copy(entity)
                for entity_id, entity in area.entities.entities.items()
            },
            closed_door_hold=area.config.closed_door_hold,
            door_limit=float(area.config.wasp_in_box.max_duration),
            door_motion=door_motion_of(area),
        )

    def ids(self, *kinds: InputType) -> list[str]:
        """The room's entities of these kinds."""
        return [
            entity_id
            for entity_id, entity in self.entities.items()
            if entity.type.input_type in kinds
        ]


def _active(room: Room, entity_id: str, changes: Changes) -> Series[bool | None]:
    """When one of a room's sensors read as on."""
    entity = room.entities[entity_id]
    return Series[bool | None].from_changes(
        ((at, channel_reading(entity, state)) for at, state in changes[entity_id]),
        before=channel_reading(entity, None),
    )


def _reader(room: Room, changes: Changes) -> Callable[[str], Series[bool | None]]:
    """:func:`_active` for one room, building each sensor's series once."""
    return cache(partial(_active, room, changes=changes))


def room_media(
    room: Room,
    changes: Changes,
    active: Callable[[str], Series[bool | None]] | None = None,
) -> RoomMedia:
    """A room's players and what must back them (#1106).

    Args:
        room: The room.
        changes: Its sensors' recorded states: every motion sensor's and
            door's. A player missing here is left out.
        active: The room's :func:`_reader` over ``changes``, if the caller
            has one.
    """
    active = active or _reader(room, changes)
    return RoomMedia(
        motion={
            entity_id: active(entity_id)
            for entity_id in room.ids(InputType.MOTION)
            if room.entities[entity_id].weight > 0
        },
        doors=[
            Series[str].from_changes(changes[entity_id])
            for entity_id in room.ids(InputType.DOOR)
            if room.closed_door_hold
        ],
        limit=room.door_limit,
        door_motion=room.door_motion,
        players={
            entity_id: Series[PlayerLook].from_changes(
                (
                    at,
                    PlayerLook(
                        on=channel_reading(room.entities[entity_id], state) is True,
                        paused=state == STATE_PAUSED,
                        changed=at,
                    ),
                )
                for at, state in changes[entity_id]
            )
            for entity_id in room.ids(InputType.MEDIA)
            # One weighted 0 isn't read for its own room.
            if entity_id in changes
        },
    )


async def async_backfill_room_tracker(
    coordinator: AreaOccupancyCoordinator, area_name: str, days: float
) -> dict[str, Any]:
    """Rebuild the area's tracker history from the recorder, then fit it.

    Replays the last ``days`` of the room's entities through a new
    tracker (:mod:`.backfill`) and runs the daily fit on it straight away,
    so the room can engage now rather than after a week of live history. The
    result replaces the live tracker only if it holds more history than the
    live one already does.

    Returns:
        What happened: ``backfilled`` (bool), the history's days before
        and after, and the tracker's summary: the new one when it was
        replaced, the live one when the live history was already longer.
    """
    # Lazy import: recorder history is only needed here and for the seed.
    from homeassistant.components.recorder.history import get_significant_states  # noqa: PLC0415
    from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

    trackers = coordinator.room_trackers
    area = coordinator.areas[area_name]
    channels, kinds, group = trackers.inputs(area_name, area)
    # A reset (purge) while this runs must not be undone by it.
    resets = trackers.resets.get(area_name, 0)

    def live_days() -> float:
        live = trackers.trackers.get(area_name)
        if live is None or live.state.channels != channels:
            return 0.0
        return live.state.history.observed_days

    days_before = live_days()
    if not channels:
        return {
            "backfilled": False,
            "reason": "no motion sensors or media players to track",
            "history_days_before": round(days_before, 2),
        }

    # From here on, only these and never the live rooms: see Room.
    room = Room.of(area)
    neighbours = {
        name: Room.of(coordinator.areas[name])
        for name in coordinator.transitions.snapshot.adjacency_index.get(
            area_name, set()
        )
        if name in coordinator.areas
    }
    partial_override = trackers.partial_override(area)
    doors = room.ids(InputType.DOOR)
    # Every motion sensor, weighted or not, decides whether a step was
    # seen, as it does live.
    motion = room.ids(InputType.MOTION)
    has_media = KIND_MEDIA in kinds
    away_entity = coordinator.integration_config.away_mode_entity if has_media else None
    people = (
        [state.entity_id for state in coordinator.hass.states.async_all("person")]
        if has_media
        else []
    )
    away_rooms = (
        {
            name: (
                room if name == area_name else neighbours.get(name) or Room.of(other)
            )
            for name, other in coordinator.areas.items()
        }
        if people or away_entity
        else {}
    )
    away_entity_ids: set[str] = {away_entity} if away_entity else set()
    wanted = sorted(
        {*channels, *doors, *motion}
        | {
            entity_id
            for neighbour in neighbours.values()
            for entity_id in neighbour.ids(
                InputType.MOTION, InputType.MEDIA, InputType.DOOR
            )
        }
        | set(people)
        | away_entity_ids
        | {
            entity_id
            for other in away_rooms.values()
            for entity_id in other.ids(InputType.MOTION)
        }
    )

    end = dt_util.utcnow()
    start = end - timedelta(days=days)
    history = await get_instance(coordinator.hass).async_add_executor_job(
        lambda: get_significant_states(
            coordinator.hass, start, end, wanted, minimal_response=False
        )
    )
    sleep_start = coordinator.integration_config.sleep_start
    sleep_end = coordinator.integration_config.sleep_end
    slider = area.threshold()

    def _build() -> RoomTracker:
        # Off the event loop: all of this walks days of recorded states.
        changes: dict[str, list[tuple[datetime, str]]] = {
            entity_id: [
                (st.last_changed, st.state)
                for st in cast("list[State]", (history or {}).get(entity_id, []))
            ]
            for entity_id in wanted
        }
        active = _reader(room, changes)
        near = {
            name: _reader(neighbour, changes) for name, neighbour in neighbours.items()
        }
        away_readers = {
            name: (
                active
                if name == area_name
                else near.get(name) or _reader(other, changes)
            )
            for name, other in away_rooms.items()
        }
        away = (
            HouseAway(
                people=[Series[str].from_changes(changes[eid]) for eid in people],
                away_entity=(
                    Series[bool].from_changes(
                        ((at, state == STATE_ON) for at, state in changes[away_entity]),
                        before=False,
                    )
                    if away_entity
                    else None
                ),
                motion={
                    name: [
                        away_readers[name](eid) for eid in other.ids(InputType.MOTION)
                    ]
                    for name, other in away_rooms.items()
                },
            )
            if people or away_entity
            else HouseAway()
        )
        inputs = RoomInputs(
            channels=channels,
            kinds=kinds,
            group=group,
            channel_on={eid: active(eid) for eid in channels},
            motion=[active(eid) for eid in motion],
            doors=[Series[str].from_changes(changes[eid]) for eid in doors],
            neighbours={
                name: [near[name](eid) for eid in neighbour.ids(InputType.MOTION)]
                for name, neighbour in neighbours.items()
            },
            media=room_media(room, changes, active),
            neighbour_media={
                name: room_media(neighbour, changes, near[name])
                for name, neighbour in neighbours.items()
            },
            away=away,
            partial_override=partial_override,
        )
        tracker = replay(
            inputs, start, end, sleep_start=sleep_start, sleep_end=sleep_end
        )
        if not tracker.state.history.observed_steps:
            return tracker  # nothing to fit (and it won't be installed)
        job = tracker.snapshot(slider=slider)
        tracker.apply_adapt(
            job, run_adapt(job, sleep_start, sleep_end), dt_util.utcnow()
        )
        return tracker

    tracker = await coordinator.hass.async_add_executor_job(_build)
    # The entry may have unloaded while the build ran: installing and
    # saving now could rewrite a Store its removal just deleted (#881).
    if coordinator.stop_requested:
        return {
            "backfilled": False,
            "interrupted": True,
            "reason": "the integration stopped during the backfill",
            "history_days_before": round(days_before, 2),
        }
    # Read again: the room may have been reset, reconfigured or
    # backfilled by another call while this one waited.
    if (
        trackers.resets.get(area_name, 0) != resets
        or area_name not in coordinator.areas
        # The channels, and their kinds: a kind can change with no change
        # of channel (a related device's entities changed), and a fit made
        # under the old kind doesn't belong to the room as it is now.
        or trackers.inputs(area_name, coordinator.areas[area_name])[:2]
        != (channels, kinds)
        or trackers.partial_override(coordinator.areas[area_name]) != partial_override
    ):
        return {
            "backfilled": False,
            "interrupted": True,
            "reason": "the area was reset or reconfigured during the backfill",
            "history_days_before": round(days_before, 2),
        }
    days_before = live_days()
    new_days = tracker.state.history.observed_days
    if new_days <= days_before:
        # The live tracker stays: show its state, so the response still
        # says whether the room is engaged and how (its fit, coverage).
        live = trackers.trackers.get(area_name)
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
    trackers.trackers[area_name] = tracker
    if tracker.engaged:
        trackers.latch[area_name] = bool(
            tracker.probability >= trackers.clear_threshold(area_name)
        )
    trackers.saved_at = None
    await trackers.async_save()
    return {
        "backfilled": True,
        "history_days_before": round(days_before, 2),
        **tracker.summary(),
    }
