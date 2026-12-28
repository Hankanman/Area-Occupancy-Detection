"""Backfill a room tracker from the recorder's history (#743).

A room tracker engages only after ``ENGAGE_DAYS`` of its own history, which
it otherwise collects live, one 10 s step at a time. Everything a step holds
(the room's channels, its doors and its neighbours' activity) is the state
of an entity, and the recorder keeps those, so the history can be rebuilt by
replaying them through the same :meth:`RoomTracker.observe` the coordinator
calls on each tick.

The replay sees raw states only: a sensor AOD flagged as stuck on counted as
off live, but reads as active here. Unreadable sensors stay unknown and
unreadable media players read as off, both as live. Media players count by
the live rule (``media_support``, #1106) and are held off while the household
reads away (#831, #1227).

:func:`replay` is pure (no Home Assistant) and runs in an executor;
``recorder_backfill`` reads the recorder and turns each state into the
values it needs (:class:`Series`) before handing them over.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import pairwise
from typing import Generic, TypeVar

from ..learning.away import HouseholdAway, anyone_home
from ..time_utils import is_night, to_utc
from .history import any_reading, step_grid_from
from .media_support import PAUSED_SECONDS, MediaSupport, PlayerLook, WayIn
from .model import KIND_MEDIA, KIND_PIR, STEP_SECONDS
from .readings import read_doors
from .room_tracker import DROPPED_SECONDS, RoomTracker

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
            ((to_utc(at), value) for at, value in changes),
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

    def advance_before(self, when: datetime) -> T | None:
        """Move to just before ``when``: a change at ``when`` isn't applied."""
        times = self._series.times
        while self._next < len(times) and times[self._next] < when:
            self.value = self._series.values[self._next]
            self._next += 1
        return self.value

    def on_within(self, until: datetime) -> bool:
        """Whether the value is True now or turns True before ``until``.

        Doesn't move the cursor. Used for a PIR, which counts as on for a
        step it was on at any moment of (#841), as it does live.
        """
        if self.value is True:
            return True
        times = self._series.times
        values = self._series.values
        i = self._next
        while i < len(times) and times[i] < until:
            if values[i] is True:
                return True
            i += 1
        return False


@dataclass
class RoomMedia:
    """One room's media players, and the sensors that must back them (#1106).

    Attributes:
        motion: The room's motion and presence sensors that count.
        players: Its media players. A player not here is read from
            ``channel_on`` or ``neighbours`` as it is.
        doors: Each door's raw state, for a room with one way in; else empty.
        limit: See :class:`WayIn`.
        door_motion: See :class:`WayIn`.
    """

    motion: dict[str, Series[bool | None]] = field(default_factory=dict)
    players: dict[str, Series[PlayerLook]] = field(default_factory=dict)
    doors: list[Series[str]] = field(default_factory=list)
    limit: float = 0.0
    door_motion: frozenset[str] = frozenset()


class _MediaReplay:
    """Walks a room's media through the rule the live ticks apply."""

    def __init__(self, media: RoomMedia) -> None:
        self._media: RoomMedia = media
        self._motion: dict[str, _Cursor[bool | None]] = {
            entity_id: _Cursor(series) for entity_id, series in media.motion.items()
        }
        self._doors: list[_Cursor[str]] = [_Cursor(series) for series in media.doors]
        # Live, each of these changes is a look of its own.
        self._changes: list[datetime] = sorted(
            {at for series in media.motion.values() for at in series.times}
            | {at for series in media.doors for at in series.times}
        )
        self._next: int = 0
        self._players: dict[str, _Cursor[PlayerLook]] = {
            entity_id: _Cursor(series) for entity_id, series in media.players.items()
        }
        self._support: MediaSupport = MediaSupport()

    def look(self, now: datetime, half: timedelta) -> dict[str, bool | None]:
        """What each player says at the step centred on ``now``."""
        if not self._players:
            return {}
        self._see_changes(now)
        self._see(now)
        # The rest of the step's changes revise it, as live.
        self._see_changes(now + half)
        players = {
            entity_id: cursor.advance(now) or PlayerLook(on=False)
            for entity_id, cursor in self._players.items()
        }
        return self._support.verdicts(now, players)

    def _see_changes(self, until: datetime) -> None:
        """Take a look at each change before ``until``."""
        while self._next < len(self._changes) and self._changes[self._next] < until:
            self._see(self._changes[self._next])
            self._next += 1

    def _see(self, at: datetime) -> None:
        """Take a look at the room's sensors and doors."""
        way_in = None
        if self._doors:
            states = [cursor.advance(at) or "unknown" for cursor in self._doors]
            way_in = WayIn(
                doors_open=read_doors(states),
                limit=self._media.limit,
                door_motion=self._media.door_motion,
            )
        motion = {eid: cursor.advance(at) for eid, cursor in self._motion.items()}
        self._support.see(at, motion, way_in)


#: Just before a change: the last look at what it changed from.
_INSTANT = timedelta(microseconds=1)


def media_counts(
    media: RoomMedia, end: datetime
) -> dict[str, list[tuple[datetime, datetime]]]:
    """When each of a room's players counted as someone there (#1201).

    Looks only when an answer can change, not at every step: just before and
    at each change, and when a pause or a sensor dropping out has lasted too
    long.

    Args:
        media: The room's players and the sensors that must back them.
        end: Where the history ends.

    Returns:
        Per player, its stretches, sorted and not overlapping.
    """
    end = to_utc(end)
    counted: dict[str, list[tuple[datetime, datetime]]] = {
        entity_id: [] for entity_id in media.players
    }
    seen = {at for series in media.motion.values() for at in series.times}
    played = {at for series in media.players.values() for at in series.times}
    changes = seen | played | {at for series in media.doors for at in series.times}
    # A sensor with no history at all is unreadable from the first look.
    dropped = seen | {min(changes, default=end)}
    looks = sorted(
        at
        for at in changes
        | {at - _INSTANT for at in changes}
        | {at + timedelta(seconds=DROPPED_SECONDS) for at in dropped}
        | {at + timedelta(seconds=PAUSED_SECONDS) + _INSTANT for at in played}
        if at < end
    )
    replayed = _MediaReplay(media)
    for at, until in pairwise([*looks, end]):
        for entity_id, says in replayed.look(at, timedelta(0)).items():
            if not says:
                continue
            spans = counted[entity_id]
            if spans and spans[-1][1] == at:
                spans[-1] = (spans[-1][0], until)
            else:
                spans.append((at, until))
    return counted


@dataclass
class HouseAway:
    """Who is home, and the house's motion that ends away (#831, #1227).

    Attributes:
        people: Each ``person`` entity's raw state.
        away_entity: The away-mode entity's active flag (True when on), or
            None if none is configured.
        motion: Per area, its motion sensors' active flags, so people moving
            about in two areas end "away" as they do live.
    """

    people: list[Series[str]] = field(default_factory=list)
    away_entity: Series[bool] | None = None
    motion: dict[str, list[Series[bool | None]]] = field(default_factory=dict)


class _AwayReplay:
    """Walks the household's away state as :class:`Household` does live."""

    def __init__(self, away: HouseAway) -> None:
        self._people: list[_Cursor[str]] = [_Cursor(s) for s in away.people]
        self._away_entity: _Cursor[bool] | None = (
            _Cursor(away.away_entity) if away.away_entity is not None else None
        )
        self._motion: dict[str, list[_Cursor[bool | None]]] = {
            area: [_Cursor(s) for s in series_list]
            for area, series_list in away.motion.items()
        }
        self._changes: list[datetime] = sorted(
            {
                at
                for series_list in away.motion.values()
                for series in series_list
                for at, value in zip(series.times, series.values, strict=True)
                if value is True
            }
        )
        self._next: int = 0
        self._override: HouseholdAway = HouseholdAway()

    def away(self, now: datetime) -> bool:
        """Whether the house reads away at ``now``."""
        if not self._people and self._away_entity is None:
            return False
        self._see_changes(now)
        self._see(now)
        home = anyone_home(
            (cursor.advance(now) for cursor in self._people),
            self._away_entity is not None and bool(self._away_entity.advance(now)),
        )
        return self._override.away(home, now)

    def _see_changes(self, until: datetime) -> None:
        """See each motion onset before ``until``."""
        while self._next < len(self._changes) and self._changes[self._next] < until:
            self._see(self._changes[self._next])
            self._next += 1

    def _see(self, at: datetime) -> None:
        """Record any area with active motion at ``at``."""
        for area, cursors in self._motion.items():
            if any(cursor.advance(at) is True for cursor in cursors):
                self._override.saw_motion(area, at)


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
    #: The room's own media players, and each adjacent room's (#1106).
    media: RoomMedia = field(default_factory=RoomMedia)
    neighbour_media: dict[str, RoomMedia] = field(default_factory=dict)
    #: Household presence and motion, for away hold-off on media (#831, #1227).
    away: HouseAway = field(default_factory=HouseAway)


def replay(
    inputs: RoomInputs,
    start: datetime,
    end: datetime,
    *,
    sleep_start: str | None,
    sleep_end: str | None,
) -> RoomTracker:
    """A new tracker with the room's history from ``start`` to ``end``.

    Steps run every ``STEP_SECONDS`` from ``start``, each a look exactly as
    the coordinator takes one live. A step none of the room's motion sensors
    can be read in is unseen, so a recorder gap or an outage stays a break
    in the history rather than becoming quiet.

    Args:
        inputs: The room's channels and the entities' histories.
        start: The first step.
        end: The last step is at or before this.
        sleep_start: The sleep window's start, for night.
        sleep_end: The sleep window's end.
    """
    # Step on the live tick's clock, so each replayed look sits in the middle
    # of its step as a live tick does (#879). Rounded up: a look before the
    # window would find the sensors unread.
    start = step_grid_from(start)
    end = to_utc(end)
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
    media = _MediaReplay(inputs.media)
    neighbour_media = {
        name: _MediaReplay(room) for name, room in inputs.neighbour_media.items()
    }
    step = timedelta(seconds=STEP_SECONDS)

    pir = {
        entity_id
        for entity_id, kind in zip(inputs.channels, inputs.kinds, strict=False)
        if kind == KIND_PIR
    }
    media_channels = {
        entity_id
        for entity_id, kind in zip(inputs.channels, inputs.kinds, strict=False)
        if kind == KIND_MEDIA
    }
    away_replay = _AwayReplay(inputs.away) if media_channels else None

    # A look at ``now`` falls in the step centred on it (``History.slot_of``
    # rounds), so the step runs from half a step before to half after.
    half = step / 2

    now = start
    while now <= end:
        pir_seen: dict[str, bool] = {}
        for entity_id in pir:
            # On at any moment of the step, as live (#841): live, a look on
            # the pulse's change revises the step and the PIR stays on in it.
            # A change at the window's start belongs to this step, as live
            # (``History.slot_of`` rounds half up), so the PIR's state just
            # before it carries in, as ``held_pir`` carries the last look.
            _ = channels[entity_id].advance_before(now - half)
            pir_seen[entity_id] = channels[entity_id].on_within(now + half)
        values = {
            entity_id: cursor.advance(now) for entity_id, cursor in channels.items()
        }
        for entity_id, seen in pir_seen.items():
            if seen:
                values[entity_id] = True
        for entity_id, says in media.look(now, half).items():
            if entity_id in values:
                values[entity_id] = says
        away = away_replay is not None and away_replay.away(now)
        held_off: set[str] = (
            {entity_id for entity_id in media_channels if values.get(entity_id)}
            if away
            else set()
        )
        for entity_id in held_off:
            values[entity_id] = False
        door_states = [cursor.advance(now) for cursor in doors]
        open_now = (
            read_doors(
                state if state is not None else "unknown" for state in door_states
            )
            if doors
            else False
        )
        present = {
            name: any_reading(
                [cursor.advance(now) for cursor in cursors]
                + (
                    list(neighbour_media[name].look(now, half).values())
                    if name in neighbour_media
                    else []
                )
            )
            for name, cursors in neighbours.items()
        }
        readable = [cursor.advance(now) is not None for cursor in motion]
        observed = not motion or any(readable)
        tracker.observe(
            now,
            channel_on=values,
            doors_open=open_now,
            neighbour_present=present,
            night=is_night(now, sleep_start, sleep_end),
            observed=observed,
            has_doors=bool(inputs.doors),
            masked=bool(held_off),
            whole_step=True,
        )
        now += step
    return tracker
