"""Single-room handoff: a confirmed move speeds the room left behind.

With one person in the house, only one room can be occupied at a time.
When the sensors show the classic handoff — motion ends in room A and,
within a short tolerance, motion starts in a room B that was quiet
before — the person has moved, and room A's decay tail is mostly a lie:
whoever was there has gone to B.

The tracker is fed once per coordinator tick with a per-area reading
(ground-truth presence, motion activity, presence uncertainty) plus the
household size, and answers two questions for the probability path:

* :meth:`departure_factor_for` — a multiplier below 1 for the departed
  area's entity decays, so its evidence half-life shortens while the
  departure is fresh. It only bites after a safety delay, and it scales
  with ``influence``: at full influence the factor is
  ``HANDOFF_DECAY_FACTOR``, at half influence it is halfway back to 1.
* :meth:`damp_logit_for` — a negative logit offset for bystander rooms,
  fading out over ``HANDOFF_DAMP_SECONDS``. A room that still shows real
  ground-truth presence is never damped: simultaneous presence stays
  possible (a guest, a second person).

Everything scales with ``influence``: ``1/persons`` times an activity
factor that shrinks it further while more rooms read occupied than there
are people. One person and one occupied room gives full effect; every
additional person or occupied room turns it down smoothly, so busy
households are barely touched — no guest detection needed.

Scope guards, all first-pass and deliberately conservative:

* A handoff only confirms between rooms on the same floor (when floors
  are known) — stairs and a 90-second tolerance don't mix.
* The damp only reaches rooms adjacent to the source or target (when
  adjacency is configured) on the target's floor; rooms whose adjacency
  was never configured stay eligible, since there is no evidence they
  are far away.
* An area with a stuck ground-truth sensor has unknowable presence, so
  its edges freeze until the sensor clears — a flagged sensor can
  neither fake a departure nor an arrival.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..const import (
    DEFAULT_HANDOFF_TOLERANCE,
    HANDOFF_DAMP_LOGIT,
    HANDOFF_DAMP_SECONDS,
    HANDOFF_DECAY_DELAY_SECONDS,
    HANDOFF_DECAY_FACTOR,
    HANDOFF_DEPARTED_SECONDS,
)
from ..time_utils import ensure_utc_datetime


@dataclass(frozen=True)
class HandoffReading:
    """One area's sensor picture for a single tick.

    Attributes:
        present: Ground-truth presence (motion, media or sleep evidence),
            excluding sensors flagged stuck — the same label style the
            trajectory tracker uses, minus unreliable channels.
        motion: A non-stuck motion-type entity is active right now.
        presence_uncertain: A ground-truth sensor is flagged stuck, so
            presence can't be trusted this tick; the tracker freezes the
            area's edges instead of reading a fake departure or arrival.
    """

    present: bool
    motion: bool
    presence_uncertain: bool = False


class HandoffTracker:
    """Rolling per-tick state for the single-room handoff rule.

    In-memory only: a restart simply forgets pending handoffs, which is
    the conservative direction — nothing is accelerated or damped until
    the next confirmed move.
    """

    def __init__(self, tolerance_seconds: float = DEFAULT_HANDOFF_TOLERANCE) -> None:
        """Initialize an empty tracker.

        Args:
            tolerance_seconds: The whole departure → arrival chain must
                fit inside this window.
        """
        self._tolerance: timedelta = timedelta(seconds=tolerance_seconds)
        # area -> when its ground-truth presence last fell (pending handoff)
        self._departed_at: dict[str, datetime] = {}
        # area -> when its ground-truth presence was last seen true
        self._last_present_at: dict[str, datetime] = {}
        # area -> (window end, influence, factor-active time) once a
        # handoff out of it is confirmed
        self._departed_until: dict[str, tuple[datetime, float, datetime]] = {}
        # area -> (confirmation time, influence, source, target)
        self._damps: dict[str, tuple[datetime, float, str, str]] = {}
        self._prev_present: dict[str, bool] = {}
        self._prev_motion: dict[str, bool] = {}
        # Areas whose presence is unknowable while a sensor is stuck;
        # their edges are frozen, not evaluated.
        self._frozen: set[str] = set()
        # Latest scope maps, refreshed on every observe(): adjacency
        # (area name -> neighbour names) and floors (area name -> floor id
        # or None). ``None`` means "no information", which is permissive.
        self._neighbors: Mapping[str, Collection[str]] | None = None
        self._adjacency_known: set[str] = set()
        self._floors: Mapping[str, str | None] | None = None

    @property
    def tolerance_seconds(self) -> float:
        """The current departure → arrival window in seconds."""
        return self._tolerance.total_seconds()

    @tolerance_seconds.setter
    def tolerance_seconds(self, value: float) -> None:
        """Update the window without dropping pending state."""
        self._tolerance = timedelta(seconds=value)

    def observe(
        self,
        now: datetime,
        readings: Mapping[str, HandoffReading],
        *,
        persons_home: int | None,
        occupants: int,
        neighbors: Mapping[str, Collection[str]] | None = None,
        floors: Mapping[str, str | None] | None = None,
    ) -> None:
        """Record one tick's readings and confirm any completed handoffs.

        Args:
            now: The tick time.
            readings: area name -> this tick's :class:`HandoffReading`.
            persons_home: Person entities currently ``home``; ``None`` or
                0 means unknown/empty and the configured ``occupants`` is
                used instead.
            occupants: The configured standard resident count.
            neighbors: Each area's configured neighbours by area name, or
                ``None`` when adjacency isn't configured at all.
            floors: Each area's Home Assistant floor id (``None`` when
                unassigned), or ``None`` when floors aren't known.
        """
        now = ensure_utc_datetime(now)
        self._expire(now)
        if neighbors is not None:
            self._neighbors = neighbors
            self._adjacency_known = set(neighbors) | {
                name for group in neighbors.values() for name in group
            }
        if floors is not None:
            self._floors = floors
        influence = self._influence(readings, persons_home, occupants)

        arrivals: list[tuple[str, datetime]] = []
        present_now: list[str] = []
        for name, reading in readings.items():
            if reading.presence_uncertain:
                self._frozen.add(name)
                continue
            if name in self._frozen:
                # First certain reading after a stuck stretch: re-baseline
                # silently. Whatever happened while the sensor was stuck
                # can't be trusted as an edge.
                self._frozen.discard(name)
                self._prev_present[name] = reading.present
                self._prev_motion[name] = reading.motion
                if reading.present:
                    self._last_present_at[name] = now
                continue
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

        # A handoff confirms when, inside the tolerance window after the
        # departure, a previously quiet room showed motion — the person
        # left A and arrived in B. No door edge is required: plenty of
        # homes have doors that stand open or report nothing, and the
        # timing plus the quiet-room evidence carries the confirmation.
        for name, departed in list(self._departed_at.items()):
            if now - departed > self._tolerance:
                del self._departed_at[name]
                continue
            target = self._confirmed_target(arrivals, departed, name)
            if target is None or not self._same_floor(name, target):
                continue
            del self._departed_at[name]
            confirmed_at = now
            self._departed_until[name] = (
                confirmed_at + timedelta(seconds=HANDOFF_DEPARTED_SECONDS),
                influence,
                confirmed_at + timedelta(seconds=HANDOFF_DECAY_DELAY_SECONDS),
            )
            for other in readings:
                if other in (name, target):
                    continue
                self._damps[other] = (now, influence, name, target)

        # Updated after confirmation so an arriving room's own tick doesn't
        # count as "recently present" and disqualify it as the target.
        for name in present_now:
            self._last_present_at[name] = now

    def _confirmed_target(
        self,
        arrivals: list[tuple[str, datetime]],
        departed: datetime,
        source: str,
    ) -> str | None:
        """The room a pending departure moved into, if one qualifies."""
        window_end = departed + self._tolerance
        for name, at in arrivals:
            if name == source or at < departed or at > window_end:
                continue
            # "Previously quiet": no ground-truth presence for at least the
            # tolerance before the motion arrived.
            last = self._last_present_at.get(name)
            if last is not None and at - last < self._tolerance:
                continue
            return name
        return None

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
        occupied_rooms = sum(
            1 for r in readings.values() if r.present and not r.presence_uncertain
        )
        activity = min(1.0, persons / max(occupied_rooms, persons))
        return min(1.0, (1.0 / persons) * activity)

    def _same_floor(self, first: str, second: str) -> bool:
        """Whether two areas may share a handoff (floors unknown = yes)."""
        if not self._floors:
            return True
        floor_first = self._floors.get(first)
        floor_second = self._floors.get(second)
        return (
            floor_first is None or floor_second is None or floor_first == floor_second
        )

    def _damp_eligible(self, source: str, target: str, name: str) -> bool:
        """Whether ``name`` is close enough to the handoff to be damped.

        First-pass scoping: same floor as the target (when both floors
        are known), and — once adjacency is configured — a neighbour of
        the source or the target. Rooms whose adjacency was never
        configured have no evidence of being far away, so they stay
        eligible.
        """
        if self._floors:
            target_floor = self._floors.get(target)
            candidate_floor = self._floors.get(name)
            if (
                target_floor is not None
                and candidate_floor is not None
                and candidate_floor != target_floor
            ):
                return False
        neighbors = self._neighbors
        if neighbors and name in self._adjacency_known:
            return name in neighbors.get(source, set()) or name in neighbors.get(
                target, set()
            )
        return True

    def _expire(self, now: datetime) -> None:
        """Drop finished departures and stale damp entries."""
        for name, entry in list(self._departed_until.items()):
            if now >= entry[0]:
                del self._departed_until[name]
        for name, (at, _influence, _source, _target) in list(self._damps.items()):
            if now - at >= timedelta(seconds=HANDOFF_DAMP_SECONDS):
                del self._damps[name]

    def departure_factor_for(self, area_name: str, now: datetime) -> float:
        """The decay speed-up for ``area_name``: <1 while departed.

        Two guards before the scaled factor applies: nothing happens
        during ``HANDOFF_DECAY_DELAY_SECONDS`` after confirmation (the
        safety window where a missed presence must not be overwritten),
        and the reduction itself scales with the handoff's influence —
        ``1 - (1 - HANDOFF_DECAY_FACTOR) * influence``, so full influence
        keeps the configured 0.2 and half influence only halves the
        speed-up.
        """
        entry = self._departed_until.get(area_name)
        if entry is None:
            return 1.0
        until, influence, active_at = entry
        now = ensure_utc_datetime(now)
        if now >= until or now < active_at:
            return 1.0
        return 1.0 - (1.0 - HANDOFF_DECAY_FACTOR) * influence

    def damp_logit_for(self, area_name: str, now: datetime) -> float:
        """The logit offset damping ``area_name``, ``<= 0``, fading out."""
        entry = self._damps.get(area_name)
        if entry is None:
            return 0.0
        at, influence, source, target = entry
        elapsed = (ensure_utc_datetime(now) - at).total_seconds()
        if elapsed >= HANDOFF_DAMP_SECONDS:
            del self._damps[area_name]
            return 0.0
        if not self._damp_eligible(source, target, area_name):
            return 0.0
        fade = 1.0 - elapsed / HANDOFF_DAMP_SECONDS
        return -HANDOFF_DAMP_LOGIT * influence * fade

    def reset(self) -> None:
        """Forget everything (feature disabled or entry torn down)."""
        self._departed_at.clear()
        self._last_present_at.clear()
        self._departed_until.clear()
        self._damps.clear()
        self._prev_present.clear()
        self._prev_motion.clear()
        self._frozen.clear()
        self._neighbors = None
        self._adjacency_known.clear()
        self._floors = None

    def snapshot(self) -> dict[str, object]:
        """Diagnostics: pending departures and active effects."""
        return {
            "pending_departures": sorted(self._departed_at),
            "departed_until": {
                name: entry[0].isoformat()
                for name, entry in self._departed_until.items()
            },
            "damped": sorted(self._damps),
        }
