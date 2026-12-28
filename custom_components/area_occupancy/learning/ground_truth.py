"""What counts as "occupied" when learning: the ground-truth rule.

Every learner (priors, likelihoods, transitions, the shadow metrics) is
trained against the same definition: an area is occupied while one of its
motion, media or sleep sensors is active, plus, for PIR-style motion
sensors only, the area's motion timeout after each activation. A media player
counts only while the area's motion sensors back it, as it does live
(:mod:`..data.media_support`, #1201).

The timeout exists for PIR sensors: they pulse "on" for a few seconds per
detection and go quiet while someone sits still, so without it a person
reading in a chair looks like a string of separate visits with empty gaps.
mmWave and other presence sensors hold "on" while someone is there, so
extending them would count time after the person left. Which kind a sensor
is comes from what the device is (:mod:`..data.sensor_kind`). Only where nothing
says, its own history decides (:func:`holds_like_presence`).

The rule is shared by the recorder seed (:mod:`.recorder_seed`, applied
after the fact) and :class:`LiveLabeler` (applied as each moment happens), so
both always give the same answer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ..time_utils import to_utc
from .likelihood_statistics import rekey

# Recent activations kept per motion sensor for the PIR-or-presence call.
ACTIVATION_HISTORY = 50
# A presence sensor's "on" stretch that no PIR's hold time explains.
LONG_HOLD_SECONDS = 1800.0
# Presence from this share of long stretches, PIR again only below the
# second, so a sensor near the line doesn't flip back and forth.
LONG_HOLD_SHARE = 0.10
LONG_HOLD_KEEP_SHARE = 0.05
# With fewer activations a sensor stays a PIR. From 20 up, one long stretch
# (a lost "off") is never enough.
LONG_HOLD_MIN_ACTIVATIONS = 20
# A sensor on when Home Assistant stopped often reads unavailable at first
# and then on again: within this time that is still the same stretch.
RESUMED_SECONDS = 600.0


def holds_like_presence(durations: Sequence[float], before: bool = False) -> bool:
    """Whether a sensor nothing identifies behaves like a presence sensor.

    Args:
        durations: Lengths in seconds of its latest finished "on" stretches.
        before: Whether it is taken for a presence sensor already.

    Returns:
        True to treat it as a presence sensor.
    """
    recent = durations[-ACTIVATION_HISTORY:]
    if len(recent) < LONG_HOLD_MIN_ACTIVATIONS:
        return False
    share = sum(v > LONG_HOLD_SECONDS for v in recent) / len(recent)
    return share >= (LONG_HOLD_KEEP_SHARE if before else LONG_HOLD_SHARE)


def extend_pulses(
    motion: Mapping[str, list[tuple[datetime, datetime]]],
    pulse_ids: set[str],
    timeout: timedelta,
) -> list[tuple[datetime, datetime]]:
    """Motion "on" stretches, PIR-like ones extended by ``timeout``.

    Args:
        motion: entity_id -> its "on" stretches.
        pulse_ids: The PIR sensors, which are extended.
        timeout: The area's motion timeout.

    Returns:
        All the stretches (unmerged).
    """
    return [
        (start, end + timeout if entity_id in pulse_ids else end)
        for entity_id, spans in motion.items()
        for start, end in spans
    ]


@dataclass
class LabelerState:
    """Per-area live labeller state (persisted)."""

    on_since: dict[str, datetime] = field(default_factory=dict)
    last_off: dict[str, datetime] = field(default_factory=dict)
    durations: dict[str, list[float]] = field(default_factory=dict)
    # Whether each sensor is a PIR, as last decided (data.sensor_kind).
    pulse: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "on_since": {k: v.isoformat() for k, v in self.on_since.items()},
            "last_off": {k: v.isoformat() for k, v in self.last_off.items()},
            "durations": {k: list(v) for k, v in self.durations.items()},
            "pulse": dict(self.pulse),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LabelerState:
        """Restore from storage; malformed payloads fall back to empty."""
        try:
            return cls(
                on_since={
                    str(k): to_utc(datetime.fromisoformat(v))  # pyright: ignore[reportUnknownArgumentType]
                    for k, v in (data.get("on_since") or {}).items()
                },
                last_off={
                    str(k): to_utc(datetime.fromisoformat(v))  # pyright: ignore[reportUnknownArgumentType]
                    for k, v in (data.get("last_off") or {}).items()
                },
                durations={
                    str(k): [float(x) for x in v][-ACTIVATION_HISTORY:]
                    for k, v in (data.get("durations") or {}).items()
                },
                pulse={str(k): bool(v) for k, v in (data.get("pulse") or {}).items()},
            )
        except AttributeError, TypeError, ValueError:
            return cls()


class LiveLabeler:
    """Labels each moment occupied or not, live, by the ground-truth rule.

    The same definition the recorder seed builds after the fact: a
    ground-truth sensor active now, or a PIR-like motion sensor that went
    off less than the area's motion timeout ago. Because the timeout only
    ever extends forward from an activation, it can be applied as it
    happens, so learners need no stored history to know the label.
    """

    def __init__(self, state: LabelerState | None = None) -> None:
        """Initialize from persisted state (or empty)."""
        self.state = state or LabelerState()
        # Stretches that were running when the state was saved. How long they
        # really lasted isn't known (Home Assistant was down), so their
        # lengths aren't kept. A sensor stays here until it comes on afresh.
        self._carried: set[str] = set(self.state.on_since)

    def adopt(self, recorded: Mapping[str, Sequence[float]]) -> None:
        """Take the recorder's activations where they are more than those seen.

        So a new install, or a lost Store, judges a sensor by the same history
        as the seed does.
        """
        for entity_id, lengths in recorded.items():
            recent = lengths[-ACTIVATION_HISTORY:]
            if len(recent) > len(self.state.durations.get(entity_id, ())):
                self.state.durations[entity_id] = list(recent)

    def rename(self, old: str, new: str) -> None:
        """Carry a sensor's history over to its new entity id."""
        state = self.state
        rekey(state.on_since, old, new)
        rekey(state.last_off, old, new)
        rekey(state.durations, old, new)
        rekey(state.pulse, old, new)
        if old in self._carried:
            self._carried = (self._carried - {old}) | {new}

    def observe(
        self,
        *,
        now: datetime,
        motion: Mapping[str, bool],
        other_present: bool,
        timeout_seconds: float,
        pulse: Mapping[str, bool] | None = None,
    ) -> bool:
        """Record one tick and return whether the area is occupied.

        Args:
            now: The tick time.
            motion: entity_id -> whether that motion sensor is active.
            other_present: Whether a media or sleep sensor is active.
            timeout_seconds: The area's motion timeout.
            pulse: entity_id -> whether it is a PIR (the coordinator's
                ``sensor_kind``); a sensor never named here counts as one.

        Returns:
            The ground-truth label for this moment.
        """
        now = to_utc(now)
        state = self.state
        for entity_id, active in motion.items():
            if active and entity_id not in state.on_since:
                state.on_since[entity_id] = now
                off = state.last_off.get(entity_id)
                if off is None or now - off > timedelta(seconds=RESUMED_SECONDS):
                    self._carried.discard(entity_id)
            elif not active and entity_id in state.on_since:
                started = state.on_since.pop(entity_id)
                if entity_id not in self._carried:
                    history = state.durations.setdefault(entity_id, [])
                    history.append((now - started).total_seconds())
                    del history[:-ACTIVATION_HISTORY]
                state.last_off[entity_id] = now
        if pulse is not None:
            state.pulse.update(pulse)
        if other_present or any(motion.values()):
            return True
        window = timedelta(seconds=timeout_seconds)
        return any(
            state.pulse.get(entity_id, True)
            and (off := state.last_off.get(entity_id)) is not None
            and now - off < window
            for entity_id in motion
        )
