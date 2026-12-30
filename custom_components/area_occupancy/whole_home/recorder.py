"""Starts the whole-home model from what the recorder remembers.

A model that has just started doesn't know where anyone is, or what a sensor
usually reads. Replaying the last hours tells it the first, and the last days'
readings the second.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from datetime import datetime, timedelta
import sys
from typing import TYPE_CHECKING, Any, Final, cast

from homeassistant.const import COMPRESSED_STATE_LAST_UPDATED, COMPRESSED_STATE_STATE
from homeassistant.util import dt as dt_util

from .home import MOST_MISSED, HomeFollower, HomeLayout
from .learned import Learned
from .readings import UsualRange, number
from .values import NUMERIC_KINDS, STEP_SECONDS, StartingValues, load_starting_values

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

#: Days of readings a numeric sensor's usual range is worked out from.
HISTORY_DAYS: Final = 14
#: How far back the replay starts, so everyone's place is settled by now.
REPLAY: Final = timedelta(hours=12)

_STEP: Final = timedelta(seconds=STEP_SECONDS)

#: Each entity's states and when each began, in order.
type States = Mapping[str, Sequence[tuple[datetime, str]]]


async def async_read_states(
    hass: HomeAssistant, layout: HomeLayout, now: datetime
) -> States:
    """The recorder's states of the home's sensors and people, by entity.

    A day at a time, and of a numeric sensor only the last reading of each
    step: a power sensor can write one every second, and a fortnight of those
    doesn't fit in a small machine's memory.
    """
    # Lazy import: the recorder is only needed here.
    from homeassistant.components.recorder.history import get_significant_states  # noqa: PLC0415
    from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

    wanted = sorted(layout.entity_ids())
    numeric = _numeric(layout)
    found: dict[str, list[tuple[datetime, str]]] = {}
    if not wanted:
        return found

    def read(days_ago: int) -> None:
        start = now - timedelta(days=days_ago)
        history = get_significant_states(
            hass,
            start,
            start + timedelta(days=1),
            wanted,
            # What each was at the very start; later days carry on from there.
            include_start_time_state=days_ago == HISTORY_DAYS,
            significant_changes_only=False,
            no_attributes=True,
            compressed_state_format=True,
        )
        for entity_id, rows in history.items():
            states = found.setdefault(entity_id, [])
            for row in cast("list[dict[str, Any]]", rows):
                at = dt_util.utc_from_timestamp(row[COMPRESSED_STATE_LAST_UPDATED])
                # The same few words over and over: keep one of each.
                state = sys.intern(str(row[COMPRESSED_STATE_STATE]))
                if entity_id in numeric:
                    if number(state) is None:
                        continue  # says nothing, and would hide a reading
                    if states and (now - at) // _STEP == (now - states[-1][0]) // _STEP:
                        _ = states.pop()
                states.append((at, state))

    for days_ago in range(HISTORY_DAYS, 0, -1):
        await get_instance(hass).async_add_executor_job(read, days_ago)
    return found


def _numeric(layout: HomeLayout) -> set[str]:
    """The numeric sensors."""
    return {
        entity_id
        for room in layout.rooms
        for entity_id, kind, _ in room.sensors
        if kind in NUMERIC_KINDS
    }


def usual_ranges(layout: HomeLayout, states: States) -> dict[str, UsualRange]:
    """What each numeric sensor usually reads."""
    ranges: dict[str, UsualRange] = {}
    for entity_id in _numeric(layout) & states.keys():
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
    ranges = usual_ranges(layout, states)
    if learned.days:
        ranges.update(learned.ranges)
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
    for at, since, entity_id, state in changes:
        clock = _pass(follower, clock, at)
        _ = follower.saw(entity_id, state, at, since)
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
    """An entity's states from ``start`` on, and the one it was in by then.

    That one with the time it began: the same state can come several times over,
    after a restart for one.
    """
    before = sum(1 for at, _ in entity_states if at <= start)
    if not before:
        return entity_states
    began, state = entity_states[before - 1]
    for at, earlier in reversed(entity_states[: before - 1]):
        if earlier != state:
            break
        began = at
    return [(began, state), *entity_states[before:]]
