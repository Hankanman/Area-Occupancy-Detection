"""Anonymised training export (#690).

``export_training_data`` writes a file the household can read and attach to
an issue, so a model can be trained on homes other than the maintainer's.
Nothing is sent anywhere.

What makes it anonymous, by construction:

- **No names.** An area becomes its purpose and a number (``sleeping_1``); a
  sensor becomes its input type and a number (``motion_2``). Entity ids,
  device names and area names never reach this module's output.
- **No dates.** Every time is whole seconds from the Monday 00:00 (local
  time) of the week the window starts in, so the day of the week and the
  time of day survive and the calendar date does not.
- **Only what a model needs:** when each sensor was active as AOD reads it,
  when the area was occupied by AOD's own label, the area's purpose,
  threshold and half-life, the daily accuracy seconds, the context counts and
  the hourly series (each area's occupied and observed seconds, and the
  house-wide anyone-home and rooms-occupied seconds).

The functions here take plain values, so what leaves the home is decided in
one testable place.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from homeassistant.util import dt as dt_util

from .metrics import AccuracyTally

EXPORT_FORMAT = 1

# A state change: when, and whether the sensor was active (None: unknown).
Point = tuple[datetime, bool | None]


@dataclass
class RawSensor:
    """One sensor's activity over the window, with no identity."""

    input_type: str
    points: Sequence[Point]


@dataclass
class RawArea:
    """One area's data as gathered from the home, before anonymising."""

    purpose: str
    threshold: float
    half_life: float
    sensors: Sequence[RawSensor] = ()
    occupied: Sequence[Point] = ()
    accuracy: Mapping[str, AccuracyTally] = field(
        default_factory=dict[str, AccuracyTally]
    )
    # Context cell key -> [occupied seconds, observed seconds]. Keys are
    # generic bins (anyone home, rooms occupied, neighbour recency).
    context: Mapping[str, Sequence[float]] = field(
        default_factory=dict[str, Sequence[float]]
    )
    # Each completed hour's [occupied seconds, observed seconds], by start.
    hours: Mapping[datetime, Sequence[float]] = field(
        default_factory=dict[datetime, Sequence[float]]
    )


def _wall(moment: datetime) -> datetime:
    """``moment`` as naive local wall-clock time.

    Every time that reaches the export goes through here, so a UTC time (the
    recorder's statistics are UTC) can never be read as local by mistake.
    """
    if moment.tzinfo is None:
        return moment
    return dt_util.as_local(moment).replace(tzinfo=None)


def week_zero(moment: datetime) -> datetime:
    """The local Monday 00:00 of the week ``moment`` falls in, as a naive time."""
    day = _wall(moment).replace(hour=0, minute=0, second=0, microsecond=0)
    return day - timedelta(days=day.weekday())


def _offset(moment: datetime, zero: datetime) -> int:
    """Whole seconds from ``zero`` to ``moment``, both read as wall-clock."""
    return int((_wall(moment) - zero).total_seconds())


def _span(opened: datetime, closed: datetime, zero: datetime) -> list[int]:
    start = _offset(opened, zero)
    return [start, max(start, _offset(closed, zero))]


def intervals(
    points: Iterable[Point], start: datetime, end: datetime, zero: datetime
) -> list[list[int]]:
    """The stretches of the window where the sensor was on, as offsets.

    Points are state changes in time order; the last state carries to ``end``.
    Unknown (None) and off both close an open stretch.

    Offsets are wall-clock, so a stretch over the autumn clock change can read
    as ending before it starts: it ends where it starts instead.
    """
    result: list[list[int]] = []
    opened: datetime | None = None
    for when, active in sorted(points, key=lambda p: p[0]):
        when = min(max(when, start), end)
        if active is True and opened is None:
            opened = when
        elif active is not True and opened is not None:
            if when > opened:
                result.append(_span(opened, when, zero))
            opened = None
    if opened is not None and end > opened:
        result.append(_span(opened, end, zero))
    return result


def _numbered(counts: dict[str, int], kind: str) -> str:
    counts[kind] = counts.get(kind, 0) + 1
    return f"{kind}_{counts[kind]}"


def build_export(
    areas: Iterable[RawArea],
    start: datetime,
    end: datetime,
    house_hours: Mapping[datetime, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """The anonymised export document for a window.

    ``house_hours`` is the house-wide hourly series (anyone home, rooms
    occupied): each completed hour's seconds by kind.
    """
    zero = week_zero(start)
    area_counts: dict[str, int] = {}
    out: dict[str, Any] = {}
    for area in areas:
        sensor_counts: dict[str, int] = {}
        sensors = {
            _numbered(sensor_counts, sensor.input_type): intervals(
                sensor.points, start, end, zero
            )
            for sensor in area.sensors
        }
        out[_numbered(area_counts, area.purpose)] = {
            "purpose": area.purpose,
            "threshold": round(area.threshold, 4),
            "half_life_seconds": round(area.half_life, 1),
            "occupied": intervals(area.occupied, start, end, zero),
            "sensors": sensors,
            "accuracy_days": [
                {
                    "day": (date.fromisoformat(day) - zero.date()).days,
                    "true_on": round(tally.true_on, 1),
                    "true_off": round(tally.true_off, 1),
                    "false_on": round(tally.false_on, 1),
                    "false_off": round(tally.false_off, 1),
                }
                for day, tally in sorted(area.accuracy.items())
            ],
            "context": {
                cell: [round(float(v), 1) for v in row]
                for cell, row in sorted(area.context.items())
            },
            "hours": [
                [_offset(hour, zero), *(round(float(v), 1) for v in row)]
                for hour, row in sorted(area.hours.items())
            ],
        }
    return {
        "format": EXPORT_FORMAT,
        "about": (
            "Area Occupancy Detection training export. Times are seconds from "
            "the Monday 00:00 (local time) of the first week of the window; "
            "days are whole days from that Monday. No names or dates."
        ),
        "window_seconds": _offset(end, zero) - _offset(start, zero),
        "start_offset": _offset(start, zero),
        "house_hours": [
            {
                "hour": _offset(hour, zero),
                **{kind: round(float(v), 1) for kind, v in sorted(values.items())},
            }
            for hour, values in sorted((house_hours or {}).items())
        ],
        "areas": out,
    }
