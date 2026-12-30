"""Follows the people in the home from room to room, one step at a time.

A few hundred to a few thousand guesses each say where every person is, and
whether they're asleep. Each step moves the guesses the way people move,
weighs them by how well they explain what the sensors did, and drops those
that explain it badly (a particle filter). A room's probability is the share
of the guesses, by weight, that have someone in it.

Knows nothing of Home Assistant: :mod:`.values` is all it imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple, final

import numpy as np

from .values import (
    ASLEEP,
    AWAKE,
    EMPTY,
    HAPPENED,
    HAPPENINGS,
    NUMERIC_KINDS,
    NUMERIC_WEIGHT,
    PLACES,
    Floats,
    Ints,
    StartingValues,
    place_kind,
)

GUESSES: Final = 1500
#: People who may call, besides those who live here.
_VISITORS: Final = 1
#: How likely a phone or sleep sensor is to be wrong about its owner.
_PHONE_WRONG: Final = 0.03
_ASLEEP_WRONG: Final = 0.1
#: A sleep sensor is slow to notice sleep, so "awake" says little.
_AWAKE_WRONG: Final = 0.8
#: How often a sensor does something for no reason the model knows. Without it,
#: what never happened in the invented houses couldn't happen in a real one: a
#: button pressed by someone who stays was 200 million to one against them. No
#: on/off sensor's step can now count for more than about 30,000 to one (#1235).
#: Much higher would drown a lamp that comes on once a day, always for someone.
#: Learning doesn't use it: on simulated homes that was no better, or worse.
_UNEXPLAINED: Final = 0.0001


@dataclass(frozen=True)
class ModelRoom:
    """A room, and the odds of what each of its sensors does."""

    purpose: str
    #: Per sensor: its kind and its odds, ``None`` while nothing is known.
    sensors: tuple[tuple[str, Floats | None], ...] = ()


@dataclass(frozen=True)
class ModelPerson:
    """Someone who lives here, and the rooms that may be their bedroom.

    More than one when nobody has said which: what the sensors do decides.
    """

    bedrooms: frozenset[int] = frozenset()


class Did(NamedTuple):
    """What a sensor was before a step, and what it did in it."""

    before: int
    symbol: int


class PersonReading(NamedTuple):
    """What a person's own devices say; ``None`` for no answer."""

    home: bool | None = None
    asleep: bool | None = None


@final
class WholeHomeModel:
    """The home, as a set of weighted guesses of who is where.

    Places are numbered rooms first, then elsewhere in the home, then out, and
    the same again for being asleep there.
    """

    def __init__(
        self,
        values: StartingValues,
        rooms: Sequence[ModelRoom],
        people: Sequence[ModelPerson],
        *,
        guesses: int = GUESSES,
        seed: int = 0,
    ) -> None:
        """Set up the home; the first step places everyone."""
        self._rooms = tuple(rooms)
        self._residents = len(people)
        self._guesses = guesses
        self._random = np.random.default_rng(seed)
        count = len(rooms)
        self._elsewhere, self._out = count, count + 1
        self._awake_places = count + 2
        self._places = 2 * self._awake_places
        everyone = [*people, *[ModelPerson()] * _VISITORS]
        self._movement = np.stack(
            [
                values.movement(self._kinds(person), visitor=i >= len(people))
                for i, person in enumerate(everyone)
            ]
        )
        every = np.arange(self._places)
        self._staying = self._movement[..., every, every]
        self._log_odds = [
            [
                None
                if odds is None
                else np.log((1 - _UNEXPLAINED) * odds + _UNEXPLAINED / odds.shape[-1])
                * (NUMERIC_WEIGHT if kind in NUMERIC_KINDS else 1)
                for kind, odds in room.sensors
            ]
            for room in self._rooms
        ]
        self._where: Ints | None = None
        self._states: Ints = np.zeros((guesses, count), int)
        self._log_weights: Floats = np.zeros(guesses)

    def _kinds(self, person: ModelPerson) -> Ints:
        """What kind of place each place is, to this person."""
        awake = [
            place_kind(room.purpose, own_bedroom=i in person.bedrooms)
            for i, room in enumerate(self._rooms)
        ]
        awake += [PLACES.index("elsewhere"), PLACES.index("out")]
        return np.array([*awake, *(kind + len(PLACES) for kind in awake)])

    def _from_people(self, readings: Sequence[PersonReading]) -> Floats:
        """Log odds of each place from each person's own devices."""
        places = np.arange(self._places)
        out = places % self._awake_places == self._out
        asleep = places >= self._awake_places
        odds = np.zeros((len(self._movement), self._places))
        for row, reading in zip(odds[: self._residents], readings, strict=True):
            if reading.home is not None:
                row[out == reading.home] += np.log(_PHONE_WRONG)
            if reading.asleep:
                row[~asleep] += np.log(_ASLEEP_WRONG)
            elif reading.asleep is not None:
                row[asleep] += np.log(_AWAKE_WRONG)
        return odds

    def _from_sensors(self, did: Sequence[Sequence[Did | None]]) -> Floats:
        """Log odds of each happening in each room: (rooms, happenings)."""
        odds = np.zeros((len(self._rooms), HAPPENINGS))
        for row, sensors, room_did in zip(odds, self._log_odds, did, strict=True):
            for sensor, what in zip(sensors, room_did, strict=True):
                if sensor is not None and what is not None:
                    row += sensor[what.before, :, what.symbol]
        return odds - odds.max(axis=1, keepdims=True)

    def _room_states(self, where: Ints) -> Ints:
        """Each room's state in each guess; awake wins over asleep."""
        there = np.zeros((len(where), self._places), bool)
        there[np.arange(len(where))[:, None], where] = True
        count = len(self._rooms)
        asleep = there[:, self._awake_places : self._awake_places + count]
        return np.where(there[:, :count], AWAKE, np.where(asleep, ASLEEP, EMPTY))

    def _place_everyone(self, from_people: Floats) -> Ints:
        """The first guesses: residents anywhere their devices allow."""
        where = np.empty((self._guesses, len(from_people)), int)
        for person, log_odds in enumerate(from_people):
            odds = np.exp(log_odds)
            odds[self._elsewhere] *= 0.2
            if person >= self._residents:
                odds[:] = 1e-3
                odds[self._out] = 1
            where[:, person] = self._random.choice(
                self._places, self._guesses, p=odds / odds.sum()
            )
        self._states = self._room_states(where)
        return where

    def _move(self, where: Ints, part: int) -> Ints:
        """Move the guesses on a step; returns the rooms' new states."""
        people = np.arange(len(self._movement))
        draw = self._random.random(where.shape)
        guess, person = np.nonzero(draw >= self._staying[people, part, where])
        if not len(guess):
            return self._states
        before = where[guess, person]
        odds = self._movement[person, part, before]
        odds[np.arange(len(guess)), before] = 0
        reach = np.cumsum(odds, axis=1)
        draw = self._random.random((len(guess), 1)) * reach[:, -1:]
        where[guess, person] = np.minimum((reach < draw).sum(axis=1), self._places - 1)
        changed = np.unique(guess)
        states = self._states.copy()
        states[changed] = self._room_states(where[changed])
        return states

    def step(
        self,
        did: Sequence[Sequence[Did | None]],
        people: Sequence[PersonReading],
        part: int,
    ) -> Floats:
        """Take in one step and return each room's probability.

        Args:
            did: Per room, what each of its sensors did; ``None`` if unknown.
            people: Per resident, what their own devices say.
            part: The part of the day (:data:`.values.DAY_PARTS`).
        """
        # Read everything first: a mistake in it must not leave the guesses half
        # moved.
        from_people = self._from_people(people)
        from_sensors = self._from_sensors(did)
        where = self._where
        if where is None:
            where = self._place_everyone(from_people)
        states = self._move(where, part)
        happened = HAPPENED[self._states, states]
        from_rooms = from_sensors[np.arange(len(self._rooms)), happened]
        self._log_weights += from_rooms.sum(axis=1)
        self._log_weights += from_people[np.arange(len(from_people)), where].sum(axis=1)
        self._log_weights -= self._log_weights.max()
        weights = np.exp(self._log_weights)
        weights /= weights.sum()
        occupied = weights @ (states != EMPTY)
        if 1 / (weights @ weights) < self._guesses / 2:
            # Too few guesses still count: copy those, drop the rest.
            spread = self._random.random() + np.arange(self._guesses)
            kept = np.searchsorted(np.cumsum(weights), spread / self._guesses)
            kept = np.minimum(kept, self._guesses - 1)
            where, states = where[kept], states[kept]
            self._log_weights = np.zeros(self._guesses)
        self._where, self._states = where, states
        return occupied
