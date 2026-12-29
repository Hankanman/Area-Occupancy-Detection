"""Teaches the whole-home model how this home's sensors behave.

Nobody says who was where. Each room goes through its last days, works out how
likely it was to be empty or in use at every step (both ways: what came after
counts too), and counts what its sensors did in each case. The new odds give a
better reading of the same days, so it does that a few times over. The odds
the model starts from count as evidence as well, so little history changes
little.

Pure and slow: run it in the executor. A passageway keeps the starting odds:
a hall's visits are too short to learn from (#1235).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Final, NamedTuple, final

import numpy as np
import numpy.typing as npt

from homeassistant.const import STATE_HOME, STATE_OFF, STATE_ON, STATE_UNAVAILABLE
from homeassistant.util import dt as dt_util

from ..const import UNREADABLE_STATES
from .home import HomeLayout, LayoutPerson, LayoutRoom, asleep
from .learned import Learned, LearnedSensor, symbols
from .readings import OnOffReader, SensorReader, UsualRange, reader_for
from .recorder import HISTORY_DAYS, States, usual_ranges
from .values import (
    BLIPPED,
    CHANGED,
    HAPPENED,
    HAPPENINGS,
    NUMERIC_KINDS,
    NUMERIC_WEIGHT,
    STEP_SECONDS,
    SURROUNDINGS,
    Floats,
    Ints,
    StartingValues,
)

type Codes = npt.NDArray[np.int8]

_STEP: Final = timedelta(seconds=STEP_SECONDS)
_DAY: Final = 24 * 60 * 60 // STEP_SECONDS
#: Days are read side by side, each with this many steps of its neighbours to
#: settle in.
_SETTLE: Final = 4 * 60 * 60 // STEP_SECONDS
_ROUNDS: Final = 4
#: How many steps of evidence the starting odds count for: a room's changes,
#: an on/off sensor's, a numeric sensor's.
_ROOM_COUNTS: Final = 300
_SENSOR_COUNTS: Final = 300
_NUMERIC_COUNTS: Final = 100
#: Movement next door counts for this many steps.
_NEARBY: Final = 3
#: The kind a bedroom's owner's sleep sensor is learned from as.
_OWNER: Final = "owner_asleep"


class _Read(NamedTuple):
    """A sensor's days: what it did at each step, as one number.

    ``before * symbols + symbol``, and twice the symbols for not known.
    """

    entity_id: str
    kind: str
    codes: Codes


def _codes(
    reader: SensorReader,
    kind: str,
    states: Sequence[tuple[datetime, str]],
    start: datetime,
    steps: int,
) -> Codes:
    """Let a sensor's reader, the one used live, go through its days."""
    many = symbols(kind)
    codes = np.empty(steps, np.int8)

    def take() -> int:
        did = reader.take()
        # Before its first state it wasn't there, which a button can't tell.
        if did is None or not seen:
            return 2 * many
        return did.before * many + did.symbol

    seen = False
    current = -1
    for at, state in states:
        # A change on the very end of a step is part of it.
        step = -((start - at) // _STEP) - 1
        if step >= steps:
            break
        if step > current:
            if current >= 0:
                codes[current] = take()
            else:
                _ = take()  # what came before the first step
            # Nothing until this one: the same again at each step.
            if step > current + 1:
                codes[current + 1 : step] = take()
            current = step
        reader.saw(state)
        seen = True
    last = take()
    if current >= 0:
        codes[current] = last
    if current + 1 < steps:
        codes[current + 1 :] = take()
    return codes


@final
class _Home:
    """The home's last days, step by step."""

    def __init__(
        self,
        layout: HomeLayout,
        states: States,
        ranges: Mapping[str, UsualRange],
        start: datetime,
        steps: int,
    ) -> None:
        """Read every sensor and person."""
        self._layout = layout
        self._states = states
        self._start = start
        self._steps = steps
        self.reads = [
            [
                self._read(sensor.entity_id, sensor.kind, reader)
                for sensor in room.sensors
                for reader in (
                    reader_for(
                        sensor.kind, ranges.get(sensor.entity_id), sensor.on_states
                    ),
                )
            ]
            for room in layout.rooms
        ]
        self._slept = [_sleep_states(person, states) for person in layout.people]
        for room, reads in enumerate(self.reads):
            reads.extend(
                _Read(
                    _OWNER,
                    _OWNER,
                    _codes(OnOffReader(), _OWNER, slept, start, steps),
                )
                for person, slept in zip(layout.people, self._slept, strict=True)
                if slept and room in person.bedrooms
            )

    def _read(self, entity_id: str, kind: str, reader: SensorReader) -> _Read:
        states = self._states.get(entity_id, ())
        return _Read(
            entity_id, kind, _codes(reader, kind, states, self._start, self._steps)
        )

    def _was(
        self, states: Sequence[tuple[datetime, str]], test: Callable[[str], bool]
    ) -> npt.NDArray[np.bool_]:
        """At which steps an entity's state passed a test; not before its first."""
        turns = [(at - self._start) / _STEP for at, _ in states]
        now = np.searchsorted(turns, np.arange(1, self._steps + 1), side="right")
        return np.array([False, *(test(state) for _, state in states)])[now]

    def surroundings(self) -> list[Ints]:
        """Per room, what went on around it at each step (:data:`SURROUNDINGS`)."""
        nobody = np.zeros(self._steps, bool)
        # Someone who can't be located may be home. Those only assumed to live
        # here can't tell us either way, so the others decide.
        away = [
            self._was(self._states.get(person.whereabouts, ()), _is_away)
            for person in self._layout.people
            if person.whereabouts
        ]
        home = ~np.all(away, axis=0) if away else ~nobody
        home &= ~self._was(self._states.get(self._layout.away or "", ()), _is_on)
        # By the local clock at the end of each step, whichever day it changes.
        clock = (
            dt_util.as_local(self._start + _STEP * (step + 1))
            for step in range(self._steps)
        )
        minutes = np.array([at.hour * 60 + at.minute for at in clock])
        daytime = (minutes >= 6.5 * 60) & (minutes < 22.5 * 60)
        shared = home * 8 + daytime * 4
        asleep_now = [self._was(slept, _is_on) for slept in self._slept]
        moved = {
            room.name: _nearby(reads, self._steps)
            for room, reads in zip(self._layout.rooms, self.reads, strict=True)
        }
        return [
            shared
            + 2 * np.any([nobody, *(moved[name] for name in room.beside)], axis=0)
            + np.any(
                [
                    nobody,
                    *(
                        slept
                        for person, slept in zip(
                            self._layout.people, asleep_now, strict=True
                        )
                        if index not in person.bedrooms
                    ),
                ],
                axis=0,
            )
            for index, room in enumerate(self._layout.rooms)
        ]


def _is_away(state: str) -> bool:
    return state not in UNREADABLE_STATES and state != STATE_HOME


def _is_on(state: str) -> bool:
    return state == STATE_ON


def _sleep_states(person: LayoutPerson, states: States) -> list[tuple[datetime, str]]:
    """A person's sleep sensors as one."""
    now: dict[str, str] = {}
    together: list[tuple[datetime, str]] = []
    for at, entity_id, state in sorted(
        (at, entity_id, state)
        for entity_id in person.sleep
        for at, state in states.get(entity_id, ())
    ):
        now[entity_id] = state
        says = asleep(person, now)
        slept = STATE_UNAVAILABLE if says is None else STATE_ON if says else STATE_OFF
        together.append((at, slept))
    return together


def _nearby(reads: Sequence[_Read], steps: int) -> npt.NDArray[np.bool_]:
    """At which steps something had just moved in a room."""
    moved = np.zeros(steps, bool)
    for read in reads:
        if read.kind not in NUMERIC_KINDS and read.kind != _OWNER:
            did = read.codes % 3
            moved |= (read.codes < 6) & ((did == CHANGED) | (did == BLIPPED))
    lately = moved.copy()
    for back in range(1, _NEARBY):
        lately[back:] |= moved[:-back]
    return lately


def _shares(counts: Floats) -> Floats:
    return counts / counts.sum(axis=-1, keepdims=True)


def _starting_odds(counts: Floats) -> Floats:
    """For a kind the model never met: what it does whoever is there."""
    whatever = _shares(counts.sum(axis=1, keepdims=True) + 0.5)
    return np.repeat(whatever, HAPPENINGS, axis=1)


def _between(changes: Floats) -> Floats:
    """How likely each change of a room was at each step, given every step.

    Args:
        changes: The weight of each change at each step: (steps, before, after).
    """
    days = len(changes) // _DAY
    # Beyond either end nothing is known: every change is as likely.
    around = np.ones((_SETTLE, 3, 3))
    padded = np.concatenate([around, changes, around])
    length = _DAY + 2 * _SETTLE
    chains = padded[np.arange(length)[:, None] + _DAY * np.arange(days)]
    before = np.full((length, days, 3), 1 / 3)
    now = before[0, :, None, :]
    for step in range(length - 1):
        now = now @ chains[step]
        now = now / now.sum(axis=2, keepdims=True) + 1e-9
        before[step + 1] = now[:, 0]
    after = np.ones((days, 3, 1))
    likely = np.empty((_DAY, days, 3, 3))
    for step in range(length - 1, _SETTLE - 1, -1):
        onward = chains[step] * after[:, None, :, 0]
        if step < _SETTLE + _DAY:
            likely[step - _SETTLE] = before[step][:, :, None] * onward
        after = onward.sum(axis=2, keepdims=True)
        after /= after.max(axis=1, keepdims=True)
    likely /= likely.sum(axis=(2, 3), keepdims=True)
    return likely.swapaxes(0, 1).reshape(-1, 3, 3)


def _learn_room(
    room: LayoutRoom, reads: Sequence[_Read], around: Ints, values: StartingValues
) -> list[Floats]:
    """The odds of each of a room's sensors."""
    first_changes = values.room_changes(room.purpose)
    first = [values.sensor_odds(read.kind, room.purpose) for read in reads]
    changes, odds = first_changes, list(first)
    for _ in range(_ROUNDS):
        says = np.zeros((len(around), HAPPENINGS))
        for read, now in zip(reads, odds, strict=True):
            if now is not None:
                weight = NUMERIC_WEIGHT if read.kind in NUMERIC_KINDS else 1
                table = weight * np.log(now.swapaxes(1, 2).reshape(-1, HAPPENINGS))
                # The last row is a sensor that isn't known: it says nothing.
                says += np.vstack([table, np.zeros(HAPPENINGS)])[read.codes]
        says -= says.max(axis=1, keepdims=True)
        likely = _between(changes[around] * np.exp(says)[:, HAPPENED])
        counts = np.zeros((SURROUNDINGS, 3, 3))
        np.add.at(counts, around, likely)
        changes = _shares(counts + _ROOM_COUNTS * first_changes)
        happened = np.stack(
            [likely[:, happening == HAPPENED].sum(axis=1) for happening in range(5)],
            axis=1,
        )
        for index, (read, start) in enumerate(zip(reads, first, strict=True)):
            many = symbols(read.kind)
            seen = np.stack(
                [
                    np.bincount(read.codes, happened[:, happening], 2 * many + 1)
                    for happening in range(HAPPENINGS)
                ],
                axis=1,
            )[:-1]
            did = seen.astype(float).reshape(2, many, HAPPENINGS).swapaxes(1, 2)
            trust = _NUMERIC_COUNTS if read.kind in NUMERIC_KINDS else _SENSOR_COUNTS
            basis = _starting_odds(did) if start is None else start
            odds[index] = _shares(did + trust * basis)
    return [now for now in odds if now is not None]


def learn(
    layout: HomeLayout, states: States, now: datetime, values: StartingValues
) -> Learned:
    """Learn from the whole days of history there are, up to ``now``.

    With less than a day it only works out what numeric sensors usually read.
    """
    ranges = usual_ranges(layout, states)
    first = min((some[0][0] for some in states.values() if some), default=now)
    days = min((now - first) // timedelta(days=1), HISTORY_DAYS)
    if days < 1:
        return Learned(ranges=ranges, at=now)
    start = now - timedelta(days=days)
    home = _Home(layout, states, ranges, start, days * _DAY)
    sensors: dict[str, dict[str, LearnedSensor]] = {}
    for room, reads, around in zip(
        layout.rooms, home.reads, home.surroundings(), strict=True
    ):
        if room.passageway or not room.sensors:
            continue
        odds = _learn_room(room, reads, around, values)
        sensors[room.name] = {
            read.entity_id: LearnedSensor(read.kind, now_odds)
            for read, now_odds in zip(reads, odds, strict=True)
            if read.kind != _OWNER
        }
    return Learned(days, ranges, sensors, now)
