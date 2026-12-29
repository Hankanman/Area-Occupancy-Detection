"""Starts the whole-home model from what the recorder remembers.

A model that has just started doesn't know where anyone is, or what a sensor
usually reads. Replaying the last hours tells it the first, and the last days'
readings the second.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Final, cast

from .home import MOST_MISSED, HomeFollower, HomeLayout
from .learned import Learned
from .readings import UsualRange, number
from .values import NUMERIC_KINDS, StartingValues, load_starting_values

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, State

#: Days of readings a numeric sensor's usual range is worked out from.
HISTORY_DAYS: Final = 14
#: How far back the replay starts, so everyone's place is settled by now.
REPLAY: Final = timedelta(hours=12)

#: Each entity's states and when each began, in order.
type States = Mapping[str, Sequence[tuple[datetime, str]]]


async def async_read_states(
    hass: HomeAssistant, layout: HomeLayout, now: datetime
) -> States:
    """Every state the recorder has of the home's sensors and people."""
    # Lazy import: the recorder is only needed here.
    from homeassistant.components.recorder.history import get_significant_states  # noqa: PLC0415
    from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

    wanted = sorted(layout.entity_ids())
    if not wanted:
        return {}
    history = await get_instance(hass).async_add_executor_job(
        lambda: get_significant_states(
            hass,
            now - timedelta(days=HISTORY_DAYS),
            now,
            wanted,
            significant_changes_only=False,
        )
    )
    return {
        entity_id: [
            (state.last_updated, state.state) for state in cast("list[State]", states)
        ]
        for entity_id, states in history.items()
    }


def usual_ranges(layout: HomeLayout, states: States) -> dict[str, UsualRange]:
    """What each numeric sensor usually reads."""
    numeric = {
        entity_id
        for room in layout.rooms
        for entity_id, kind, _ in room.sensors
        if kind in NUMERIC_KINDS
    }
    ranges: dict[str, UsualRange] = {}
    for entity_id in numeric & states.keys():
        readings = [number(state) for _, state in states[entity_id]]
        usual = UsualRange.of([one for one in readings if one is not None])
        if usual is not None:
            ranges[entity_id] = usual
    return ranges


def replay(
    layout: HomeLayout,
    states: States,
    now: datetime,
    values: StartingValues | None = None,
    learned: Learned | None = None,
) -> HomeFollower:
    """A model that has lived the last hours. Slow: call it in the executor."""
    start = now - REPLAY
    learned = learned or Learned()
    # The ranges the odds were learned with, and a new sensor's own.
    ranges = {**usual_ranges(layout, states), **learned.ranges}
    follower = HomeFollower(
        layout,
        values or load_starting_values(),
        dataclasses.replace(learned, ranges=ranges),
        start,
    )
    changes = sorted(
        (max(at, start), at, entity_id, state)
        for entity_id, entity_states in states.items()
        for at, state in _from(entity_states, start)
    )
    clock = start
    for at, _, entity_id, state in changes:
        clock = _pass(follower, clock, at)
        follower.saw(entity_id, state, at)
    _ = _pass(follower, clock, now)
    _ = follower.advance(now)
    return follower


def _pass(follower: HomeFollower, clock: datetime, until: datetime) -> datetime:
    """Let the time between two changes pass, however quiet it was."""
    while clock < until:
        # Well within the limit: the last step can end a little before the clock.
        clock = min(clock + MOST_MISSED / 2, until)
        if clock < until:
            _ = follower.advance(clock)
    return clock


def _from(
    entity_states: Sequence[tuple[datetime, str]], start: datetime
) -> Sequence[tuple[datetime, str]]:
    """An entity's states from ``start`` on, and the one it was in by then."""
    before = sum(1 for at, _ in entity_states if at <= start)
    return entity_states[max(before - 1, 0) :]
