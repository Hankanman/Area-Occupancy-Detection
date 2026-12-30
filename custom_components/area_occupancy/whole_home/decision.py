"""When a room turns on and off on the whole-home model.

On at once for a motion or presence sensor and for as long as it stays on, or
when the model is sure enough; off only after the model has had the room near
empty for a while, so it doesn't flicker. The figures were chosen on simulated
homes (#1235).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

#: The model turns a room on at this probability. Lower for a passageway: few
#: steps have someone in one, so the model is never sure.
ON_LEVEL: Final = 0.5
PASSAGEWAY_LEVEL: Final = 0.1
#: Under this the room is on its way to clearing.
CLEAR_LEVEL: Final = 0.05
#: A motion or presence sensor coming on holds its room this long by itself.
SENSOR_HOLD: Final = timedelta(seconds=60)
#: How long a room has to be on its way before it clears.
CLEAR_AFTER: Final = timedelta(seconds=120)


def levels(*, passageway: bool) -> tuple[float, float]:
    """The probabilities a room turns on at, and stays on from."""
    if passageway:
        return PASSAGEWAY_LEVEL, PASSAGEWAY_LEVEL
    return ON_LEVEL, CLEAR_LEVEL


@dataclass
class RoomDecision:
    """One room's occupied or not, remembered between updates."""

    passageway: bool = False
    occupied: bool = False
    #: Whether a motion or presence sensor is on, or has only just come on.
    sensed: bool = False
    _kept_at: datetime | None = None

    def update(
        self,
        probability: float,
        now: datetime,
        sensor_on_at: datetime | None,
        *,
        sensor_on: bool = False,
    ) -> bool:
        """Decide.

        Args:
            probability: The model's.
            now: The time, in UTC.
            sensor_on_at: When a motion or presence sensor here last came on,
                in UTC.
            sensor_on: Whether one is on now, and can be believed.
        """
        on_level, clear_level = levels(passageway=self.passageway)
        self.sensed = sensor_on or (
            sensor_on_at is not None
            and timedelta(0) <= now - sensor_on_at < SENSOR_HOLD
        )
        if self.sensed or probability >= on_level:
            self.occupied = True
            self._kept_at = now
        elif self.occupied and probability >= clear_level:
            self._kept_at = now
        elif self._kept_at is None or not (
            timedelta(0) <= now - self._kept_at <= CLEAR_AFTER
        ):
            # A clock set back must not hold a room for as long as it moved.
            self.occupied = False
        return self.occupied
