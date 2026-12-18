"""Backfill a room tracker from the recorder's history (#743).

A room tracker engages only after ``ENGAGE_DAYS`` of its own history, which
it otherwise collects live, one 10 s step at a time. Everything a step holds
(the room's channels, its doors and its neighbours' activity) is the state
of an entity, and the recorder keeps those, so the history can be rebuilt by
replaying them through the same :meth:`RoomTracker.observe` the coordinator
calls on each tick.

The replay sees raw states only: a sensor AOD flagged as stuck on counted as
off live, but reads as active here. Media players that are unavailable read
as off, as they do live.

:func:`replay` is pure (no Home Assistant) and runs in an executor; the
coordinator reads the recorder and turns each state into the values it
needs (:class:`Series`) before handing them over.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from heapq import merge
from itertools import groupby
from typing import Generic, TypeVar

from ..time_utils import ensure_utc_datetime
from .room_tracker import KIND_PIR, STEP_SECONDS, RoomTracker, is_night

T = TypeVar("T")


@dataclass
class Series(Generic[T]):
    """One entity's values over time: each holds until the next change.

    Attributes:
        times: When each value began, ascending (UTC).
        values: The values.
        before: The value before the first change.
    """

    times: list[datetime] = field(default_factory=list)
    values: list[T] = field(default_factory=list)
    before: T | None = None

    @classmethod
    def from_changes(
        cls, changes: Iterable[tuple[datetime, T]], before: T | None = None
    ) -> Series[T]:
        """Build from ``(when, value)`` pairs in any order."""
        ordered = sorted(
            ((ensure_utc_datetime(at), value) for at, value in changes),
            key=lambda pair: pair[0],
        )
        return cls(
            times=[at for at, _ in ordered],
            values=[value for _, value in ordered],
            before=before,
        )

    def at(self, when: datetime) -> T | None:
        """The value at ``when``."""
        index = bisect_right(self.times, when) - 1
        return self.before if index < 0 else self.values[index]


class _Cursor(Generic[T]):
    """Walks a :class:`Series` forward in time without searching it again."""

    def __init__(self, series: Series[T]) -> None:
        self._series: Series[T] = series
        self._next: int = 0
        self.value: T | None = series.before

    def advance(self, when: datetime) -> T | None:
        times = self._series.times
        while self._next < len(times) and times[self._next] <= when:
            self.value = self._series.values[self._next]
            self._next += 1
        return self.value


@dataclass
class RoomInputs:
    """What one room's replay needs, read from the recorder.

    Attributes:
        channels: The tracker's channels, in its order.
        kinds: Each channel's sensor kind.
        group: The room's purpose group.
        channel_on: Per channel: active (True), inactive (False), or
            unreadable (None: unknown, unavailable or not yet recorded).
        motion: Every motion sensor of the room, channel or not (a sensor
            weighted 0 isn't a channel), read as for ``channel_on``; when
            none of them can be read, the step is unseen (as it is live).
        doors: Each door's raw state string.
        neighbours: Per adjacent room, its channels' active flags.
    """

    channels: list[str]
    kinds: list[str]
    group: str
    channel_on: dict[str, Series[bool | None]]
    motion: list[Series[bool | None]]
    doors: list[Series[str]] = field(default_factory=list)
    neighbours: dict[str, list[Series[bool | None]]] = field(default_factory=dict)
    #: The area's coverage settings (#767): channel -> partial.
    partial_override: dict[str, bool] = field(default_factory=dict)


def replay(
    inputs: RoomInputs,
    start: datetime,
    end: datetime,
    *,
    doors_open: Callable[[Iterable[str]], bool | None],
    sleep_start: str | None,
    sleep_end: str | None,
) -> RoomTracker:
    """A new tracker with the room's history from ``start`` to ``end``.

    Take a look every ``STEP_SECONDS`` and at each PIR change through ``end``.
    A step with no readable motion sensors stays unseen, so a recorder
    gap or an outage stays a break in the history.

    Args:
        inputs: The room's channels and the entities' histories.
        start: The first step.
        end: Inclusive cutoff, even between ticks.
        doors_open: Turns the doors' states into open, closed or unreadable
            (the coordinator's rule, passed in to keep this module free of it).
        sleep_start: The sleep window's start, for night.
        sleep_end: The sleep window's end.
    """
    start = ensure_utc_datetime(start)
    end = ensure_utc_datetime(end)
    tracker = RoomTracker()
    tracker.configure(
        list(inputs.channels),
        list(inputs.kinds),
        inputs.group,
        dict(inputs.partial_override),
    )

    channels = {
        entity_id: _Cursor(inputs.channel_on.get(entity_id, Series()))
        for entity_id in inputs.channels
    }
    doors = [_Cursor(series) for series in inputs.doors]
    neighbours = {
        name: [_Cursor(series) for series in series_list]
        for name, series_list in inputs.neighbours.items()
    }
    motion = [_Cursor(series) for series in inputs.motion]
    step = timedelta(seconds=STEP_SECONDS)

    # Merge sorted streams lazily. Simultaneous changes and a coincident
    # tick share a single look, after all cursors have advanced.
    ticks = (start + i * step for i in range((end - start) // step + 1))
    changes = [
        inputs.channel_on[channel].times
        for channel, kind in zip(inputs.channels, inputs.kinds, strict=True)
        if kind == KIND_PIR and channel in inputs.channel_on
    ]
    for now, _ in groupby(merge(ticks, *changes)):
        if now < start:
            continue
        if now > end:
            break
        values = {
            entity_id: cursor.advance(now) for entity_id, cursor in channels.items()
        }
        door_states = [cursor.advance(now) for cursor in doors]
        open_now = (
            doors_open(
                state if state is not None else "unknown" for state in door_states
            )
            if doors
            else False
        )
        present = {
            name: any(cursor.advance(now) is True for cursor in cursors)
            for name, cursors in neighbours.items()
        }
        readable = [cursor.advance(now) is not None for cursor in motion]
        observed = not motion or any(readable)
        tracker.observe(
            now,
            channel_on={
                entity_id: value is True for entity_id, value in values.items()
            },
            doors_open=open_now,
            neighbour_present=present,
            night=is_night(now, sleep_start, sleep_end),
            observed=observed,
            has_doors=bool(inputs.doors),
        )
    return tracker
