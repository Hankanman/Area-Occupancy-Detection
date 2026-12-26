"""Build a room's tracker from the recorder's history, on request (#743).

Reads the recorder, replays it through :mod:`.backfill`, fits the result and
installs it if it holds more history than the live tracker.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

from homeassistant.const import STATE_PAUSED
from homeassistant.util import dt as dt_util

from ..data.entity_type import InputType
from ..data.media_support import PlayerLook
from .backfill import RoomInputs, RoomMedia, Series, replay
from .readings import channel_reading, door_motion_of, doors_of, read_doors
from .room_tracker import STEP_SECONDS, RoomTracker, run_adapt

if TYPE_CHECKING:
    from homeassistant.core import State

    from ..area import Area
    from ..coordinator import AreaOccupancyCoordinator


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
            for entity in coordinator.areas[name].entities.entities.values()
            if entity.type.input_type in (InputType.MOTION, InputType.MEDIA)
        ]
        for name in coordinator.transitions.snapshot.adjacency_index.get(
            area_name, set()
        )
        if name in coordinator.areas
    }
    wanted = sorted(
        {*channels, *doors, *motion}
        | {e.entity_id for es in neighbour_channels.values() for e in es}
        | {
            e.entity_id
            for n in neighbour_channels
            for e in doors_of(coordinator.areas[n])
        }
    )

    end = dt_util.utcnow()
    start = end - timedelta(days=days)
    history = await get_instance(coordinator.hass).async_add_executor_job(
        lambda: get_significant_states(
            coordinator.hass, start, end, wanted, minimal_response=False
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
            ((at, channel_reading(entity, state)) for at, state in changes[entity_id]),
            before=channel_reading(entity, None),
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
                for door in doors_of(of)
                if of.config.closed_door_hold
            ],
            limit=float(of.config.wasp_in_box.max_duration),
            door_motion=door_motion_of(of),
            players={
                e.entity_id: Series[PlayerLook].from_changes(
                    (
                        at,
                        PlayerLook(
                            on=channel_reading(e, state) is True,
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
            name: room_media(coordinator.areas[name]) for name in neighbour_channels
        },
        partial_override=trackers.partial_override(area),
    )
    sleep_start = coordinator.integration_config.sleep_start
    sleep_end = coordinator.integration_config.sleep_end
    slider = area.threshold()

    def _build() -> RoomTracker:
        tracker = replay(
            inputs,
            start,
            end,
            doors_open=read_doors,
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

    tracker = await coordinator.hass.async_add_executor_job(_build)
    # The entry may have unloaded while the build ran: installing and
    # saving now could rewrite a Store its removal just deleted (#881).
    if coordinator.stop_requested:
        return {
            "backfilled": False,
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
        or trackers.partial_override(coordinator.areas[area_name])
        != inputs.partial_override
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
