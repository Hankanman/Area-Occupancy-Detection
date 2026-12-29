"""How the whole-home model and today's maths differ while the model decides.

For diagnostics only: neither is the truth, but a room where they disagree for
hours is where to look first (#1235). In memory, from when the model took over.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Final, final

#: Refreshes come at least this often while the model decides. A longer gap is
#: a pause (sleep, a clock that jumped), and says nothing about either.
_LONGEST_GAP: Final = timedelta(minutes=5)


@final
@dataclass
class RoomComparison:
    """One room's two answers, added up."""

    model: bool = False
    usual: bool = False
    #: Seconds by (model occupied, usual occupied).
    seconds: dict[tuple[bool, bool], float] = field(
        default_factory=dict[tuple[bool, bool], float]
    )
    model_turned_on: int = 0
    usual_turned_on: int = 0

    def as_dict(self) -> dict[str, Any]:
        """For diagnostics, in hours."""

        def hours(model: bool, usual: bool) -> float:
            return round(self.seconds.get((model, usual), 0.0) / 3600, 2)

        return {
            "both_occupied_hours": hours(True, True),
            "both_clear_hours": hours(False, False),
            "only_model_occupied_hours": hours(True, False),
            "only_usual_occupied_hours": hours(False, True),
            "model_turned_on": self.model_turned_on,
            "usual_turned_on": self.usual_turned_on,
        }


@final
class Comparison:
    """Every room's comparison since the model took over."""

    def __init__(self) -> None:
        """Start with nothing compared."""
        self.since: datetime | None = None
        self.rooms: dict[str, RoomComparison] = {}
        self._last: datetime | None = None

    def add(
        self,
        model: Mapping[str, Mapping[str, Any]],
        usual: Mapping[str, Mapping[str, Any]],
        now: datetime,
    ) -> None:
        """Take in both answers of a refresh, by area name.

        The time since the last refresh goes to what they said then.
        """
        gap = now - self._last if self._last is not None else timedelta(0)
        passed = gap.total_seconds() if timedelta(0) < gap <= _LONGEST_GAP else 0.0
        self.since = self.since or now
        self._last = now
        for name, figures in model.items():
            on, usual_on = bool(figures["occupied"]), bool(usual[name]["occupied"])
            room = self.rooms.get(name)
            if room is None:
                self.rooms[name] = RoomComparison(on, usual_on)
                continue
            then = (room.model, room.usual)
            room.seconds[then] = room.seconds.get(then, 0.0) + passed
            room.model_turned_on += on and not room.model
            room.usual_turned_on += usual_on and not room.usual
            room.model, room.usual = on, usual_on
