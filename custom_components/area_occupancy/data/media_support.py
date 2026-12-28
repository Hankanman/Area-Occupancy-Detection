"""Whether a media player says anyone is in the room (#1106).

A player comes on for many reasons that aren't someone in the room: a
speaker joins a group, a phone casts from upstairs, a TV wakes on a timer.
So in a room with a motion or presence sensor a player supports occupancy
but doesn't start it. It counts once those sensors have seen someone, from
``SUPPORT_SECONDS`` before it came on or at any time since. Until then its
"on" is unknown rather than off: it isn't evidence of anyone, nor of nobody,
and it doesn't excuse a quiet PIR.

In a room with one way in (the closed-door hold's setting), someone who moved
behind the shut door can't have left while it stays shut, so they are there for
a player that comes on for as long as the hold would last. Only motion that
*started* behind the shut door says so: a PIR still on as the door shuts is as
likely trailing off after someone who left.

A paused player counts for ``PAUSED_SECONDS``, since people pause to take a
call, then says nothing until it plays again.

A room with no motion or presence sensor has nothing else to go by, so its
players always count.

Pure (no Home Assistant), so live ticks and the replay of the recorder's
history (``room_tracker_backfill``) apply the same rule. Nothing is saved of
its own: a restart goes by what the room tracker saved (:meth:`~MediaSupport
.resume`), so a film carries on. Otherwise a player then counts for nothing
until the room's sensors see someone, which prefers losing its support to
holding an empty room.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..learning.likelihood_statistics import rekey
from ..time_utils import ensure_utc_datetime
from ..tracker.room_tracker import DROPPED_SECONDS, any_reading

#: Someone seen this long before a player came on counts as being there for it.
SUPPORT_SECONDS = 600.0
#: How long a paused player counts, from when it was paused.
PAUSED_SECONDS = 900.0
#: A player that counted and comes on again within this long still counts: the
#: next episode or track starting is not a new arrival.
GAP_SECONDS = 60.0


@dataclass(frozen=True)
class PlayerLook:
    """A media player's state at one look.

    Attributes:
        on: Whether it is in one of its active states.
        paused: Whether that state is paused.
        changed: When it entered that state (Home Assistant's
            ``last_changed``, which a volume or metadata update leaves alone).
    """

    on: bool
    paused: bool = False
    changed: datetime | None = None


@dataclass(frozen=True)
class WayIn:
    """The doors of a room with one way in (on the closed-door hold).

    Attributes:
        doors_open: Whether one is open; None when that can't be read, which
            counts as open: someone may have left by it.
        limit: How long after the last motion behind the shut door someone
            is taken to be there still, in seconds (the hold's maximum
            duration; 0: for as long as it stays shut).
        door_motion: Motion sensors that report the door, not the room.
    """

    doors_open: bool | None
    limit: float
    door_motion: Collection[str] = ()


class MediaSupport:
    """Which of one room's media players count, look by look."""

    def __init__(self) -> None:
        """Start knowing nothing: no one has been seen."""
        self._seen_at: datetime | None = None
        self._readable_at: datetime | None = None
        self._counted_at: dict[str, datetime] = {}
        # The last motion behind the door, while it has stayed shut since.
        self._behind_at: datetime | None = None
        self._limit: float = 0.0
        self._shut: bool = False
        self._motion: dict[str, bool | None] = {}
        # Before a restart: when the room was last seen, and occupied, and
        # the players that weren't on by themselves in it.
        self._resumed_at: datetime | None = None
        self._resumed: frozenset[str] = frozenset()
        #: Players whose latest "on" doesn't count, kept once they go off so
        #: that it isn't faded out as evidence either.
        self.silent: set[str] = set()

    def rename_entity(self, old: str, new: str) -> None:
        """Follow a player's or motion sensor's new entity id."""
        rekey(self._counted_at, old, new)
        rekey(self._motion, old, new)
        if old in self.silent:
            self.silent.remove(old)
            self.silent.add(new)
        if old in self._resumed:
            self._resumed = (self._resumed - {old}) | {new}

    def resume(self, at: datetime, players: Collection[str]) -> None:
        """Carry on from before a restart, in a room that was occupied then.

        That counts as someone seen at ``at``, for these players only.

        Args:
            at: When the room was last looked at. Not now: a player that comes
                back long after says nothing about who was there before.
            players: Its players, without those on but not counting then.
        """
        self._resumed_at = ensure_utc_datetime(at)
        self._resumed = frozenset(players)

    def observe(
        self,
        now: datetime,
        motion: Mapping[str, bool | None],
        players: Mapping[str, PlayerLook],
        way_in: WayIn | None = None,
    ) -> dict[str, bool | None]:
        """Take one look and say what each player tells the room.

        Looking twice at the same moment changes nothing.

        Args:
            now: When.
            motion: Each of the room's motion and presence sensors: on, off,
                or None when it can't be read. Empty if the room has none.
            players: Each of its media players.
            way_in: Its doors, if it is a room with one way in.

        Returns:
            Per player: True (on, and it counts), False (off) or None (on,
            but it says nothing).
        """
        self.see(now, motion, way_in)
        return self.verdicts(now, players)

    def see(
        self,
        now: datetime,
        motion: Mapping[str, bool | None],
        way_in: WayIn | None = None,
    ) -> None:
        """Note what the room's sensors and doors say (see :meth:`observe`)."""
        now = ensure_utc_datetime(now)
        before, self._motion = self._motion, dict(motion)
        reading = any_reading(motion.values())
        if reading is not None or self._readable_at is None:
            self._readable_at = now
        if reading:
            self._seen_at = now
        was_shut = self._shut
        self._shut = way_in is not None and way_in.doors_open is False
        if way_in is None or not self._shut or not was_shut:
            self._behind_at = None
            return
        self._limit = way_in.limit
        inside = {e: on for e, on in motion.items() if e not in way_in.door_motion}
        # Once someone has moved behind it, motion still on is them too.
        if any(
            on and (self._behind_at is not None or before.get(e) is False)
            for e, on in inside.items()
        ):
            self._behind_at = now

    def verdicts(
        self, now: datetime, players: Mapping[str, PlayerLook]
    ) -> dict[str, bool | None]:
        """What each player tells the room, by what was seen so far."""
        now = ensure_utc_datetime(now)
        # Sensors dropping out for a moment don't make it a room without any.
        ruled = (
            bool(self._motion)
            and self._readable_at is not None
            and (now - self._readable_at).total_seconds() <= DROPPED_SECONDS
        )
        verdicts: dict[str, bool | None] = {}
        for entity_id, player in players.items():
            if not player.on:
                verdicts[entity_id] = False
            elif not ruled:
                verdicts[entity_id] = True
                self.silent.discard(entity_id)
            elif self._counts(entity_id, player, now):
                self._counted_at[entity_id] = now
                verdicts[entity_id] = True
                self.silent.discard(entity_id)
            else:
                verdicts[entity_id] = None
                self.silent.add(entity_id)
        return verdicts

    def _counts(self, entity_id: str, player: PlayerLook, now: datetime) -> bool:
        """Whether a player that is on has the room's sensors behind it."""
        changed = ensure_utc_datetime(player.changed or now)
        if player.paused and (now - changed).total_seconds() > PAUSED_SECONDS:
            return False
        counted = self._counted_at.get(entity_id)
        if counted is not None and counted >= changed - timedelta(seconds=GAP_SECONDS):
            return True
        if self._behind_at is not None and (
            self._limit == 0
            or (changed - self._behind_at).total_seconds() <= self._limit
        ):
            return True
        since = changed - timedelta(seconds=SUPPORT_SECONDS)
        if self._resumed_at is not None and entity_id in self._resumed:
            if self._resumed_at >= since:
                return True
        return self._seen_at is not None and self._seen_at >= since
