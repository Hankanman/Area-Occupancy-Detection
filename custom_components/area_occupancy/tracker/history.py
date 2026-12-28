"""What the room tracker saw: one record per step, kept run-length encoded.

How a step's readings, edge and neighbour activity are packed, the shared 10 s
clock the steps sit on, and :class:`History`, which holds the last
``HISTORY_DAYS`` of them and unpacks them into :class:`Steps`. Imports only
:mod:`.model`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from typing import Any

import numpy as np

from ..time_utils import is_night, to_utc
from .model import STEP_SECONDS, Steps

__all__ = [
    "HISTORY_DAYS",
    "_BREAK",
    "_HISTORY_STEPS",
    "History",
    "_last_readable_neighbours",
    "_neighbours_known",
    "_readability_record",
    "_record",
    "_rising",
    "any_reading",
    "on_step_grid",
    "step_grid_from",
]

HISTORY_DAYS = 14


_HISTORY_STEPS = round(HISTORY_DAYS * 86400 / STEP_SECONDS)


#: A history record marking steps with no observation (a restart).
_BREAK = -1


# --- History ------------------------------------------------------------------


def _rising(
    doors_open: bool,
    neighbour_present: dict[str, bool | None],
    doors_before: bool,
    neighbours_before: dict[str, bool | None],
) -> bool:
    """An edge: a door opened, or a neighbour's sensors came on."""
    return (doors_open and not doors_before) or any(
        present is True and neighbours_before.get(name) is False
        for name, present in neighbour_present.items()
    )


def _last_readable_neighbours(
    previous: dict[str, bool | None], current: dict[str, bool | None]
) -> dict[str, bool | None]:
    """Keep the last readable activity for each currently adjacent room."""
    return {
        name: reading if reading is not None else previous.get(name)
        for name, reading in current.items()
    }


def any_reading(readings: Iterable[bool | None]) -> bool | None:
    """On if any sensor is on, off if any can be read, else None (unknown)."""
    read = [reading for reading in readings if reading is not None]
    return any(read) if read else None


def _neighbours_known(readings: list[bool | None]) -> bool:
    """Whether the rooms next door are known: one is on, or none is unreadable."""
    return any(readings) or None not in readings


def _record(on: list[bool], edge: bool, neighbour: bool) -> int:
    """Pack one step's channels, edge and neighbour activity."""
    mask = 0
    for index, value in enumerate(on):
        if value:
            mask |= 1 << index
    channels = len(on)
    return mask | (int(edge) << channels) | (int(neighbour) << (channels + 1))


def _readability_record(
    known: list[bool] | None, neighbour_known: bool | None
) -> int | None:
    """Pack readability separately from the legacy-compatible step record."""
    if known is None:
        return None
    channels = len(known)
    return sum(int(readable) << index for index, readable in enumerate(known)) | (
        int(neighbour_known is True) << channels
    )


def on_step_grid(at: datetime) -> datetime:
    """``at`` moved to the nearest point of the shared 10 s clock.

    The decay timer ticks on this clock (#879), so a history that starts on
    it puts every tick in the middle of its step, whatever the handler's
    latency, and no tick is ever rounded into the next step.
    """
    at = to_utc(at)
    # Half up, as ``History.slot_of`` rounds, not ``round``'s half-to-even.
    seconds = math.floor(at.timestamp() / STEP_SECONDS + 0.5) * STEP_SECONDS
    return datetime.fromtimestamp(seconds, tz=at.tzinfo)


def step_grid_from(at: datetime) -> datetime:
    """The first point of the shared 10 s clock at or after ``at``."""
    at = to_utc(at)
    seconds = math.ceil(at.timestamp() / STEP_SECONDS) * STEP_SECONDS
    return datetime.fromtimestamp(seconds, tz=at.tzinfo)


@dataclass
class History:
    """The room's recent steps, run-length encoded.

    Attributes:
        start: When the first step was.
        runs: ``[record, count]`` pairs; a record of ``_BREAK`` marks steps
            nothing was seen (a restart).
        readability_runs: Per-step readability masks. Missing masks mean the
            legacy record was readable.
    """

    start: datetime | None = None
    runs: list[list[int]] = field(default_factory=list)
    readability_runs: list[tuple[int | None, int]] = field(default_factory=list)
    #: ``length``, kept up to date by the methods below so a step doesn't
    #: re-sum the whole history (once per tick live, and 86,400 times in a
    #: 10-day backfill). Recounted if ``runs`` is replaced.
    _length: int = field(default=0, init=False, repr=False, compare=False)
    _counted: list[list[int]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def length(self) -> int:
        """Steps held."""
        if self._counted is not self.runs:
            self._length = sum(count for _, count in self.runs)
            self._counted = self.runs
        return self._length

    @property
    def observed_steps(self) -> int:
        """Steps actually seen (breaks left out)."""
        return sum(count for record, count in self.runs if record != _BREAK)

    @property
    def observed_days(self) -> float:
        """Days actually seen: time Home Assistant was off doesn't count."""
        return self.observed_steps * STEP_SECONDS / 86400

    def last_look(self, channels: int) -> tuple[datetime, list[bool]] | None:
        """The latest step that was seen: when, and which channels it read."""
        back = 0
        for record, count in reversed(self.runs):
            if record != _BREAK:
                break
            back += count
        if self.start is None or back >= self.length:
            return None
        at = self.start + timedelta(seconds=(self.length - 1 - back) * STEP_SECONDS)
        mask: int | None = None
        for readability, count in reversed(self.readability_runs):
            if back < count:
                mask = readability
                break
            back -= count
        return at, [mask is None or bool((mask >> c) & 1) for c in range(channels)]

    def slot_of(self, at: datetime) -> int:
        """The step ``at`` falls in, counted from ``start`` on the 10 s clock."""
        if self.start is None:
            return 0
        return math.floor((at - self.start).total_seconds() / STEP_SECONDS + 0.5)

    def replace_last(self, record: int, readability: int | None = None) -> None:
        """Replace the latest step's record and its mask, if provided."""
        if not self.runs:
            return
        self.runs[-1][1] -= 1
        if self.runs[-1][1] == 0:
            _ = self.runs.pop()
        if self.runs and self.runs[-1][0] == record:
            self.runs[-1][1] += 1
        else:
            self.runs.append([record, 1])
        if readability is not None or self.readability_runs:
            length = self.length
            if not self.readability_runs and length:
                self.readability_runs = [(None, length)]
            if self.readability_runs:
                previous_record, previous_count = self.readability_runs[-1]
                if previous_count == 1:
                    _ = self.readability_runs.pop()
                else:
                    self.readability_runs[-1] = (
                        previous_record,
                        previous_count - 1,
                    )
                self._push_readability(readability, 1)

    def _push_readability(self, mask: int | None, count: int) -> None:
        """Add ``count`` steps of ``mask`` to the readability runs."""
        if self.readability_runs and self.readability_runs[-1][0] == mask:
            self.readability_runs[-1] = (mask, self.readability_runs[-1][1] + count)
        else:
            self.readability_runs.append((mask, count))

    def append(
        self,
        record: int,
        at: datetime,
        count: int = 1,
        *,
        readability: int | None = None,
    ) -> None:
        """Append steps and their readability mask, then trim old history."""
        if count <= 0:
            return
        if self.start is None:
            self.start = on_step_grid(at)
        length = self.length  # brings the count up to date first
        if self.runs and self.runs[-1][0] == record:
            self.runs[-1][1] += count
        else:
            self.runs.append([record, count])
        if readability is not None or self.readability_runs:
            if not self.readability_runs and length:
                self.readability_runs = [(None, length)]
            self._push_readability(readability, count)
        self._length = length + count
        excess = self._length - _HISTORY_STEPS
        trim = excess
        while excess > 0 and self.runs:
            first = self.runs[0]
            drop = min(first[1], excess)
            first[1] -= drop
            excess -= drop
            self._length -= drop
            self.start = self.start + timedelta(seconds=drop * STEP_SECONDS)
            if first[1] == 0:
                _ = self.runs.pop(0)
        while trim > 0 and self.readability_runs:
            first_record, first_count = self.readability_runs[0]
            drop = min(first_count, trim)
            trim -= drop
            if first_count == drop:
                _ = self.readability_runs.pop(0)
            else:
                self.readability_runs[0] = (first_record, first_count - drop)

    def steps(
        self, channels: int, sleep_start: str | None, sleep_end: str | None
    ) -> Steps:
        """Unpack into :class:`Steps`."""
        total = self.length
        records = np.empty(total, dtype=np.int64)
        position = 0
        for record, count in self.runs:
            records[position : position + count] = record
            position += count
        observed = records != _BREAK
        clean = np.where(observed, records, 0)
        on = np.array(
            [(clean >> c) & 1 for c in range(channels)], dtype=np.int8
        ).reshape(channels, total)
        edge = ((clean >> channels) & 1).astype(np.int8)
        neighbour = ((clean >> (channels + 1)) & 1).astype(np.int8)
        if self.readability_runs:
            readability = np.empty(total, dtype=np.int64)
            position = 0
            all_readable = (1 << (channels + 1)) - 1
            for mask, count in self.readability_runs:
                readability[position : position + count] = (
                    all_readable if mask is None else mask
                )
                position += count
            if position != total:
                raise ValueError("malformed room tracker readability history")
            neighbour_known = ((readability >> channels) & 1).astype(bool)
            known = np.array(
                [((readability >> c) & 1).astype(bool) for c in range(channels)],
                dtype=bool,
            ).reshape(channels, total)
        else:
            neighbour_known = np.ones(total, dtype=bool)
            known = np.ones((channels, total), dtype=bool)
        known &= observed
        night = np.zeros(total, dtype=np.int8)
        if self.start is not None and total:
            # The sleep window by minute of the day, local time. Once a
            # minute is plenty, on the clock's minutes so the window's edges
            # land within a step of where they are (#770 review).
            base = self.start
            into = base.second + base.microsecond / 1e6
            first = math.ceil((60 - into) / STEP_SECONDS) % 6 if into else 0
            if first:
                night[:first] = is_night(base, sleep_start, sleep_end)
            for t in range(first, total, 6):
                night[t : t + 6] = is_night(
                    base + timedelta(seconds=t * STEP_SECONDS), sleep_start, sleep_end
                )
        return Steps(
            on=on,
            edge=edge,
            neighbour=neighbour,
            neighbour_known=neighbour_known & observed,
            night=night,
            observed=observed.astype(np.int8),
            known=known,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        data: dict[str, Any] = {
            "start": self.start.isoformat() if self.start else None,
            "runs": self.runs,
        }
        if self.readability_runs:
            data["readability_runs"] = [
                [record, count] for record, count in self.readability_runs
            ]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> History:
        """Restore; raises ValueError on malformed data."""
        start = data.get("start")
        runs = [[int(r), int(c)] for r, c in data.get("runs", [])]
        if any(c <= 0 for _, c in runs):
            raise ValueError("malformed room tracker history")
        readability_runs = [
            (None if r is None else int(r), int(c))
            for r, c in data.get("readability_runs", [])
        ]
        if any(c <= 0 for _, c in readability_runs) or (
            readability_runs
            and sum(c for _, c in readability_runs) != sum(c for _, c in runs)
        ):
            raise ValueError("malformed room tracker readability history")
        # A history saved before #879 starts anywhere: moving it onto the
        # clock shifts it by at most half a step.
        return cls(
            start=on_step_grid(datetime.fromisoformat(start)) if start else None,
            runs=runs,
            readability_runs=readability_runs,
        )
