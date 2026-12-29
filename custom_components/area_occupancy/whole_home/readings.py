"""Turns what sensors report into what the whole-home model reads each step.

Pure: states go in with their times, live or from the recorder, and the same
code reads both. Knows nothing of Home Assistant beyond its state strings.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, final

import numpy as np

from ..const import UNREADABLE_STATES
from .model import Did
from .values import BLIPPED, CHANGED, DIRECTIONS, NUMERIC_KINDS, STEADY

#: States that mean on, for any on/off sensor. A paused player is off.
ON_STATES: Final = frozenset(
    {"on", "open", "opening", "closing", "playing", "unlocked"}
)
#: Where a reading sits in its sensor's usual range, as four boundaries.
_LEVEL_EDGES: Final = (0.1, 0.3, 0.55, 0.8)
#: A move of less than this share of the range is no move.
_LEVEL_MOVE: Final = 0.04
#: A range needs at least this many readings.
_ENOUGH_READINGS: Final = 20
_NO_MOVE: Final = 1


@dataclass(frozen=True)
class UsualRange:
    """What a numeric sensor usually reads: its 5th to 95th percentile."""

    low: float
    high: float

    @classmethod
    def of(cls, readings: Sequence[float]) -> UsualRange | None:
        """Work it out, or ``None`` from too few readings."""
        if len(readings) < _ENOUGH_READINGS:
            return None
        low, high = np.quantile(readings, (0.05, 0.95))
        return cls(float(low), float(high))

    def place(self, reading: float) -> float:
        """Where a reading sits in the range: 0 is the bottom, 1 the top."""
        return (reading - self.low) / max(self.high - self.low, 1e-6)


def number(state: str) -> float | None:
    """A numeric sensor's reading, ``None`` if it has none."""
    if state in UNREADABLE_STATES:
        return None
    try:
        reading = float(state)
    except ValueError:
        return None
    return reading if np.isfinite(reading) else None


class SensorReader(Protocol):
    """Follows one sensor: told of its states as they come, asked once a step."""

    def saw(self, state: str) -> None:
        """Take in a state."""

    def take(self) -> Did | None:
        """What it did since the last call, ``None`` if that can't be told."""


@final
class OnOffReader:
    """A sensor that is on or off."""

    def __init__(self, on_states: Collection[str] = ON_STATES) -> None:
        """Start not knowing."""
        self._on_states = on_states
        self._before: bool | None = None
        self._now: bool | None = None
        self._moved = False

    @property
    def on(self) -> bool | None:
        """What it last said."""
        return self._now

    def saw(self, state: str) -> None:
        """Take in a state."""
        now = None if state in UNREADABLE_STATES else state in self._on_states
        if now != self._now:
            self._now = now
            self._moved = True

    def take(self) -> Did | None:
        """What it did since the last call."""
        before, moved = self._before, self._moved
        self._before, self._moved = self._now, False
        if before is None or self._now is None:
            return None
        if before != self._now:
            return Did(int(before), CHANGED)
        return Did(int(before), BLIPPED if moved else STEADY)


@final
class ButtonReader:
    """A button or event: its state is when it was last pressed."""

    def __init__(self) -> None:
        """Start with no press known."""
        self._last: str | None = None
        self._pressed = False

    def saw(self, state: str) -> None:
        """Take in a state; the first only says when it was pressed before."""
        if state in UNREADABLE_STATES:
            return
        self._pressed = self._pressed or self._last not in (None, state)
        self._last = state

    def take(self) -> Did | None:
        """Whether it was pressed since the last call."""
        pressed, self._pressed = self._pressed, False
        return Did(0, BLIPPED if pressed else STEADY)


@final
class NumberReader:
    """A numeric sensor: only a new reading says anything.

    Each step's last reading is compared with the last one before that step,
    so a sensor that reports every second moves as much as one that reports
    every minute, and the recorder needn't be asked for every row.
    """

    def __init__(self, usual: UsualRange | None) -> None:
        """Start with no reading."""
        self._usual = usual
        self._before: float | None = None
        self._now: float | None = None

    def saw(self, state: str) -> None:
        """Take in a state; one that can't be read is skipped."""
        reading = number(state)
        if reading is not None:
            self._now = reading

    def take(self) -> Did | None:
        """The last new reading since the last call."""
        before, now = self._before, self._now
        if self._usual is None or now is None or now == before:
            return None
        self._before = now
        place = self._usual.place(now)
        direction = _NO_MOVE
        if before is not None:
            move = place - self._usual.place(before)
            direction = bisect_right((-_LEVEL_MOVE, _LEVEL_MOVE), move)
        return Did(0, bisect_right(_LEVEL_EDGES, place) * DIRECTIONS + direction)


def reader_for(
    kind: str,
    usual: UsualRange | None = None,
    on_states: Collection[str] = ON_STATES,
) -> SensorReader:
    """The reader for a kind of sensor."""
    if kind in NUMERIC_KINDS:
        return NumberReader(usual)
    return ButtonReader() if kind == "button" else OnOffReader(on_states)
