"""Away mode: whether the house is empty, and each area's away prior (#584).

While nobody is home, every area's prior drops to its away prior, so a TV
on a schedule, a drifting sensor or a stuck appliance can't hold an empty
house occupied. Real motion still reads occupied: one active motion
sensor carries a room past the threshold from any prior.

Whether anyone is home (:func:`anyone_home`):

* the away-mode entity reading ``on`` means away;
* otherwise any ``person`` at ``home`` means home, and every tracked person
  out means away. People whose location isn't known (no tracker, such as a
  young child, or an unavailable one) are left out; with nobody tracked at
  all it's unknown, which never counts as away.

Phones notice an arrival a minute or two late, and guests and untracked
people have no phone at all, so people moving about (motion in two
areas within a few minutes) end "away" until ``AWAY_MOTION_GRACE_SECONDS``
after the last motion (:class:`HouseholdAway`). Only motion: a media
player can be on a timer. Two areas, not one: a pet settled in one room
shouldn't keep the whole house from reading away.

Each area learns its own away prior (:class:`AwayPrior`): the share of the
time the phones (or the away entity) said away that the area had motion
(bridged by its motion timeout), blended with the fixed ``AWAY_PRIOR``
until it has a few days of away time behind it (a couple of weeks of
ordinary outings). Motion, not the full ground truth: a TV on a timer
would otherwise teach its room that it's occupied while you're out. It's
learned over that raw away time, including the time motion overrode it:
over the overridden time alone it could only ever learn zero.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final, Literal

from ..const import (
    AWAY_MOTION_GRACE_SECONDS,
    AWAY_MOTION_PAIR_SECONDS,
    AWAY_PRIOR,
    AWAY_PRIOR_PSEUDO_SECONDS,
    MAX_TICK_GAP_SECONDS,
    MIN_PRIOR,
)
from ..time_utils import ensure_utc_datetime

Home = Literal["home", "away", "unknown"]

# person/device_tracker states that mean "not known"; anything else that
# isn't ``home`` (``not_home``, a zone's name) means out.
_UNKNOWN_STATES: Final = frozenset({"unknown", "unavailable", ""})


def anyone_home(person_states: Iterable[str | None], away_entity_on: bool) -> Home:
    """Whether anyone is home, from the people's states and the away entity.

    Args:
        person_states: Each ``person`` entity's state (``None`` if missing).
        away_entity_on: Whether the configured away-mode entity is ``on``.

    Returns:
        ``away`` while the away entity is on or every tracked person is out;
        ``home`` if anyone is home; ``unknown`` when nobody's location is
        known, which never counts as away. Untracked people are left out:
        motion covers them (:class:`HouseholdAway`).
    """
    if away_entity_on:
        return "away"
    tracked = [state for state in person_states if (state or "") not in _UNKNOWN_STATES]
    if not tracked:
        return "unknown"
    if any(state == "home" for state in tracked):
        return "home"
    return "away"


@dataclass
class HouseholdAway:
    """Away for the probability: the phones say so and nobody is moving about.

    Motion in two different areas within ``AWAY_MOTION_PAIR_SECONDS`` ends
    "away": someone arriving walks through the hall into a room, while a
    cat mostly settles in one place. Once ended, motion anywhere keeps it
    ended (a guest settled in one room), until
    ``AWAY_MOTION_GRACE_SECONDS`` pass with none.

    Not persisted: after a restart the house reads away as soon as the
    phones do, until people are seen moving about.
    """

    # Each area's last motion.
    last_motion: dict[str, datetime] = field(default_factory=dict)
    # When motion last ended (or kept ending) "away".
    last_override: datetime | None = None

    def saw_motion(self, area: str, now: datetime) -> None:
        """Record motion in an area."""
        now = ensure_utc_datetime(now)
        elsewhere = any(
            other != area and (now - seen).total_seconds() <= AWAY_MOTION_PAIR_SECONDS
            for other, seen in self.last_motion.items()
        )
        if elsewhere or self.overridden(now):
            self.last_override = now
        self.last_motion[area] = now

    def overridden(self, now: datetime) -> bool:
        """Whether people moving about have ended "away" for now."""
        if self.last_override is None:
            return False
        since = (ensure_utc_datetime(now) - self.last_override).total_seconds()
        return since < AWAY_MOTION_GRACE_SECONDS

    def away(self, home: Home, now: datetime) -> bool:
        """Whether the house reads away now.

        Args:
            home: What the phones and the away entity say (:func:`anyone_home`).
            now: The time of the reading.
        """
        return home == "away" and not self.overridden(now)


@dataclass
class AwayPriorState:
    """Serializable accumulators for one area."""

    away_seconds: float = 0.0
    occupied_away_seconds: float = 0.0
    # The part of the away time the house actually read away (no motion
    # for the grace period): how often motion, a pet's included, overrides.
    engaged_seconds: float = 0.0
    last_tick: datetime | None = None
    last_away: bool = False
    last_present: bool = False
    last_engaged: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "away_seconds": self.away_seconds,
            "occupied_away_seconds": self.occupied_away_seconds,
            "engaged_seconds": self.engaged_seconds,
            "last_tick": self.last_tick.isoformat() if self.last_tick else None,
            "last_away": self.last_away,
            "last_present": self.last_present,
            "last_engaged": self.last_engaged,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AwayPriorState:
        """Restore from storage; malformed payloads fall back to empty.

        Shadow-era payloads (2026.10.2 to 2026.12.1-pre1) carry two extra
        counters, which are dropped. Their away time was the away entity's
        alone, which is still away time.
        """
        try:
            away = max(0.0, float(data.get("away_seconds", 0.0)))
            occupied = max(0.0, float(data.get("occupied_away_seconds", 0.0)))
            engaged = max(0.0, float(data.get("engaged_seconds", 0.0)))
            return cls(
                away_seconds=away,
                occupied_away_seconds=min(occupied, away),
                engaged_seconds=min(engaged, away),
                last_engaged=bool(data.get("last_engaged", False)),
                last_tick=(
                    ensure_utc_datetime(datetime.fromisoformat(raw))
                    if (raw := data.get("last_tick"))
                    else None
                ),
                last_away=bool(data.get("last_away", False)),
                last_present=bool(data.get("last_present", False)),
            )
        except AttributeError, TypeError, ValueError:
            return cls()


class AwayPrior:
    """Learns one area's away prior."""

    def __init__(self, state: AwayPriorState | None = None) -> None:
        """Initialize from persisted state (or empty)."""
        self.state: AwayPriorState = state or AwayPriorState()

    def observe(
        self, *, now: datetime, away: bool, present: bool, engaged: bool = False
    ) -> None:
        """Record one tick.

        Each tick credits the time since the previous tick to the previous
        tick's state; a gap longer than ``MAX_TICK_GAP_SECONDS`` (a restart,
        a stall) credits nothing.

        Args:
            now: The tick time.
            away: Whether the phones (or the away entity) say away, before
                motion overrides it.
            present: Whether the area had non-stuck motion, bridged by its
                motion timeout. Not the full ground-truth label: media and
                sleep sensors are left out, so a TV on a timer can't raise
                the away prior.
            engaged: Whether the house reads away for the probability (away,
                and no motion for the grace period).
        """
        now = ensure_utc_datetime(now)
        state = self.state
        last = state.last_tick
        if last is not None and 0 < (last - now).total_seconds() <= (
            MAX_TICK_GAP_SECONDS
        ):
            # As ``ContextCounts.observe``: a small step back is waited out,
            # and after a larger one counting starts from the new time.
            return
        if state.last_tick is not None:
            gap = (now - state.last_tick).total_seconds()
            if 0 < gap <= MAX_TICK_GAP_SECONDS and state.last_away:
                state.away_seconds += gap
                if state.last_present:
                    state.occupied_away_seconds += gap
                if state.last_engaged:
                    state.engaged_seconds += gap
        state.last_tick = now
        state.last_away = away
        state.last_present = present
        state.last_engaged = away and engaged

    def value(self, home_prior: float) -> float:
        """The away prior: learned, blended with ``AWAY_PRIOR`` by away time.

        ``(occupied + AWAY_PRIOR × S) / (away + S)`` with ``S`` =
        ``AWAY_PRIOR_PSEUDO_SECONDS``: exactly ``AWAY_PRIOR`` with no away
        time, mostly learned after a few weeks of it. Never below
        ``MIN_PRIOR``, and never above the area's prior while someone is
        home: being out can't make a room more likely occupied.

        Args:
            home_prior: The area's learned prior.
        """
        state = self.state
        learned = (
            state.occupied_away_seconds + AWAY_PRIOR * AWAY_PRIOR_PSEUDO_SECONDS
        ) / (state.away_seconds + AWAY_PRIOR_PSEUDO_SECONDS)
        return max(MIN_PRIOR, min(learned, home_prior))

    def snapshot(self, home_prior: float, engaged: bool) -> dict[str, Any]:
        """The JSON-safe diagnostics block."""
        state = self.state
        return {
            "engaged": engaged,
            "away_prior": round(self.value(home_prior), 4),
            "away_hours": round(state.away_seconds / 3600, 2),
            "engaged_hours": round(state.engaged_seconds / 3600, 2),
            "occupied_away_hours": round(state.occupied_away_seconds / 3600, 2),
        }
