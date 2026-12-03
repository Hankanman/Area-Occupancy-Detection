"""Single-room handoff: a confirmed move speeds the room left behind.

With one person in the house, only one room can be occupied at a time.
When the sensors show the classic handoff — motion ends in room A, a door
opens, and within a short tolerance motion starts in a room B that was
quiet before — the person has moved, and room A's decay tail is mostly a
lie: whoever was there has gone to B.

The tracker is fed once per coordinator tick with a per-area reading
(ground-truth presence, motion activity, door states) plus the household
size, and answers two questions for the probability path:

* :meth:`departure_factor_for` — a multiplier below 1 for the departed
  area's entity decays, so its evidence half-life shortens while the
  departure is fresh.
* :meth:`damp_logit_for` — a negative logit offset for every *other* area
  without live ground-truth presence, fading out over
  ``HANDOFF_DAMP_SECONDS``. A room that still shows real motion is never
  damped: simultaneous presence stays possible (a guest, a second person).

Everything scales with ``influence``: ``1/persons`` times an activity
factor that shrinks it further while more rooms read occupied than there
are people. One person and one occupied room gives full effect; every
additional person or occupied room turns it down smoothly, so busy
households are barely touched — no guest detection needed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..const import (
    DEFAULT_HANDOFF_TOLERANCE,
    HANDOFF_DAMP_LOGIT,
    HANDOFF_DAMP_SECONDS,
    HANDOFF_DECAY_FACTOR,
    HANDOFF_DEPARTED_SECONDS,
)
from ..time_utils import ensure_utc_datetime


@dataclass(frozen=True)
class HandoffReading:
    """One area's sensor picture for a single tick.

    Attributes:
        present: Ground-truth presence (motion, media or sleep evidence),
            the same label the trajectory tracker uses.
        motion: A non-stuck motion-type entity is active right now.
        doors: Door entity_id -> open, for doors whose state reads
            plainly (unreadable doors are left out by the caller).
    """

    present: bool
    motion: bool
    doors: Mapping[str, bool] = field(default_factory=dict[str, bool])


class HandoffTracker:
    """Rolling per-tick state for the single-room handoff rule.

    In-memory only: a restart simply forgets pending handoffs, which is
    the conservative direction — nothing is accelerated or damped until
    the next confirmed move.
    """

    def __init__(self, tolerance_seconds: float = DEFAULT_HANDOFF_TOLERANCE) -> None:
        """Initialize an empty tracker.

        Args:
            tolerance_seconds: The whole departure → door → arrival chain
                must fit inside this window.
        """
        self._tolerance: timedelta = timedelta(seconds=tolerance_seconds)
        # area -> when its ground-truth presence last fell (pending handoff)
        self._departed_at: dict[str, datetime] = {}
        # area -> when its ground-truth presence was last seen true
        self._last_present_at: dict[str, datetime] = {}
        # area -> when its confirmed departure stops speeding decay
        self._departed_until: dict[str, datetime] = {}
        # area -> (confirmation time, influence) for the damp on bystanders
        self._damps: dict[str, tuple[datetime, float]] = {}
        # entity_id -> door was open at the previous observation
        self._prev_doors: dict[str, bool] = {}
        self._last_door_open: datetime | None = None
        self._prev_present: dict[str, bool] = {}
        self._prev_motion: dict[str, bool] = {}

    def observe(
        self,
        now: datetime,
        readings: Mapping[str, HandoffReading],
        *,
        persons_home: int | None,
        occupants: int,
    ) -> None:
        """Record one tick's readings and confirm any completed handoffs.

        Args:
            now: The tick time.
            readings: area name -> this tick's :class:`HandoffReading`.
            persons_home: Person entities currently ``home``; ``None`` or
                0 means unknown/empty and the configured ``occupants`` is
                used instead.
            occupants: The configured standard resident count.
        """
        now = ensure_utc_datetime(now)
        self._expire(now)
        influence = self._influence(readings, persons_home, occupants)

        arrivals: list[tuple[str, datetime]] = []
        present_now: list[str] = []
        for name, reading in readings.items():
            was_present = self._prev_present.get(name, False)
            was_motion = self._prev_motion.get(name, False)
            if was_present and not reading.present:
                self._departed_at[name] = now
            elif reading.present and not was_present:
                # Someone is back: no departure to accelerate any more,
                # pending or confirmed.
                _ = self._departed_until.pop(name, None)
                _ = self._departed_at.pop(name, None)
            if reading.motion and not was_motion:
                arrivals.append((name, now))
            self._prev_present[name] = reading.present
            self._prev_motion[name] = reading.motion
            if reading.present:
                present_now.append(name)

        self._observe_doors(now, readings)

        # A handoff confirms when, inside the tolerance window after the
        # departure, a door opened and then a previously quiet room showed
        # motion — in that order, as the spec requires.
        for name, departed in list(self._departed_at.items()):
            if now - departed > self._tolerance:
                del self._departed_at[name]
                continue
            door_at = self._last_door_open
            if (
                door_at is None
                or door_at < departed
                or door_at > departed + self._tolerance
            ):
                continue
            target = self._confirmed_target(arrivals, departed, door_at, name)
            if target is None:
                continue
            del self._departed_at[name]
            self._departed_until[name] = now + timedelta(
                seconds=HANDOFF_DEPARTED_SECONDS
            )
            for other in readings:
                if other in (name, target):
                    continue
                self._damps[other] = (now, influence)

        # Updated after confirmation so an arriving room's own tick doesn't
        # count as "recently present" and disqualify it as the target.
        for name in present_now:
            self._last_present_at[name] = now

    def _confirmed_target(
        self,
        arrivals: list[tuple[str, datetime]],
        departed: datetime,
        door_at: datetime,
        source: str,
    ) -> str | None:
        """The room a pending departure moved into, if one qualifies."""
        window_end = departed + self._tolerance
        for name, at in arrivals:
            if name == source or at < door_at or at > window_end:
                continue
            # "Previously quiet": no ground-truth presence for at least the
            # tolerance before the motion arrived.
            last = self._last_present_at.get(name)
            if last is not None and at - last < self._tolerance:
                continue
            return name
        return None

    def _observe_doors(
        self, now: datetime, readings: Mapping[str, HandoffReading]
    ) -> None:
        """Update door edges and remember when the last door opened."""
        current: dict[str, bool] = {}
        for reading in readings.values():
            for entity_id, is_open in reading.doors.items():
                current[entity_id] = is_open
                was = self._prev_doors.get(entity_id)
                if is_open and was is False:
                    self._last_door_open = now
        # Doors that vanished from the readings keep their last state so a
        # config change can't fake an edge; a door first seen already open
        # never produces an edge.
        for entity_id in self._prev_doors:
            if entity_id not in current:
                current[entity_id] = self._prev_doors[entity_id]
        for entity_id, is_open in current.items():
            self._prev_doors[entity_id] = is_open

    def _influence(
        self,
        readings: Mapping[str, HandoffReading],
        persons_home: int | None,
        occupants: int,
    ) -> float:
        """How strongly the rule applies right now, in ``[0, 1]``.

        ``1/persons`` for the household size (live person entities, else
        the configured count), reduced further while more rooms read
        occupied than there are people — the signature of guests or a
        second mover the rule shouldn't fight.
        """
        persons = persons_home or occupants
        persons = max(persons, 1)
        occupied_rooms = sum(1 for r in readings.values() if r.present)
        activity = min(1.0, persons / max(occupied_rooms, persons))
        return min(1.0, (1.0 / persons) * activity)

    def _expire(self, now: datetime) -> None:
        """Drop finished departures and stale damp entries."""
        for name, until in list(self._departed_until.items()):
            if now >= until:
                del self._departed_until[name]
        for name, (at, _influence) in list(self._damps.items()):
            if now - at >= timedelta(seconds=HANDOFF_DAMP_SECONDS):
                del self._damps[name]

    def departure_factor_for(self, area_name: str, now: datetime) -> float:
        """The decay speed-up for ``area_name``: <1 while departed."""
        until = self._departed_until.get(area_name)
        if until is None or ensure_utc_datetime(now) >= until:
            return 1.0
        return HANDOFF_DECAY_FACTOR

    def damp_logit_for(self, area_name: str, now: datetime) -> float:
        """The logit offset damping ``area_name``, ``<= 0``, fading out."""
        entry = self._damps.get(area_name)
        if entry is None:
            return 0.0
        at, influence = entry
        elapsed = (ensure_utc_datetime(now) - at).total_seconds()
        if elapsed >= HANDOFF_DAMP_SECONDS:
            del self._damps[area_name]
            return 0.0
        fade = 1.0 - elapsed / HANDOFF_DAMP_SECONDS
        return -HANDOFF_DAMP_LOGIT * influence * fade

    def reset(self) -> None:
        """Forget everything (feature disabled or entry torn down)."""
        self._departed_at.clear()
        self._last_present_at.clear()
        self._departed_until.clear()
        self._damps.clear()
        self._prev_doors.clear()
        self._last_door_open = None
        self._prev_present.clear()
        self._prev_motion.clear()

    def snapshot(self) -> dict[str, object]:
        """Diagnostics: pending departures and active effects."""
        return {
            "pending_departures": sorted(self._departed_at),
            "departed_until": {
                name: until.isoformat() for name, until in self._departed_until.items()
            },
            "damped": sorted(self._damps),
        }
