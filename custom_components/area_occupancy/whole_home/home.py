"""The home as the whole-home model sees it: rooms, sensors and people.

:class:`HomeLayout` is a snapshot of what AOD is set up with, safe to read off
the event loop. :class:`HomeFollower` is told of every state change in time
order, live or replayed, and steps the model every 30 seconds.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Final, NamedTuple, final

from homeassistant.const import STATE_HOME, STATE_ON, STATE_STANDBY
from homeassistant.util import dt as dt_util

from ..const import UNREADABLE_STATES
from ..data.entity_type import InputType
from ..data.purpose import AreaPurpose
from ..health.monitor import stuck_active_threshold
from ..tracker.model import KIND_PRESENCE
from .decision import ON_LEVEL, RoomDecision
from .learned import Learned
from .model import ModelPerson, ModelRoom, PersonReading, WholeHomeModel
from .readings import ON_STATES, OnOffReader, SensorReader, number, reader_for
from .values import DAY_PARTS, STEP_SECONDS, StartingValues

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from ..coordinator import AreaOccupancyCoordinator
    from ..data.config import PersonConfig
    from ..data.entity import Entity

_STEP: Final = timedelta(seconds=STEP_SECONDS)
#: Steps missed for longer than this (a suspended host) aren't made up.
MOST_MISSED: Final = timedelta(minutes=10)

#: Kinds that see a person directly, so one coming on is enough.
MOTION, PRESENCE = "motion", "mmwave"
_DIRECT: Final = frozenset({MOTION, PRESENCE})
#: Not evidence for this model: a person's sleep sensor is read as theirs, and
#: carried devices already follow someone from room to room.
_NOT_READ: Final = frozenset(
    {InputType.SLEEP, InputType.CARRIED_DEVICES, InputType.UNKNOWN, InputType.MOTION}
)


#: The kinds of room every home has.
_EVERY_HOME: Final = (
    AreaPurpose.SLEEPING,
    AreaPurpose.SOCIAL,
    AreaPurpose.FOOD_PREP,
    AreaPurpose.BATHROOM,
    AreaPurpose.PASSAGEWAY,
)


#: A bedroom sleeps this many before someone must have another.
_PER_BEDROOM: Final = 2


class LayoutSensor(NamedTuple):
    """A sensor: its entity, the model's name for its kind, and what is on."""

    entity_id: str
    kind: str
    on_states: frozenset[str] = ON_STATES


@dataclass(frozen=True)
class LayoutRoom:
    """A room and its sensors."""

    name: str
    purpose: str
    sensors: tuple[LayoutSensor, ...]
    #: The names of the rooms next to it.
    beside: frozenset[str] = frozenset()

    @property
    def passageway(self) -> bool:
        """Whether people pass through it rather than stay."""
        return self.purpose == AreaPurpose.PASSAGEWAY


@dataclass(frozen=True)
class LayoutPerson:
    """Someone who lives here, and the entities that say where they are."""

    #: The rooms that may be their bedroom.
    bedrooms: frozenset[int] = frozenset()
    #: Their person entity or device tracker.
    whereabouts: str | None = None
    #: Their sleep sensors.
    sleep: tuple[str, ...] = ()
    #: The confidence at which a numeric sleep sensor means asleep.
    asleep_at: float = 0


def _sensor(coordinator: AreaOccupancyCoordinator, entity: Entity) -> LayoutSensor:
    """A sensor as the model reads it."""
    entity_id, input_type = entity.entity_id, entity.type.input_type
    if input_type == InputType.MOTION:
        holds = coordinator.ground_truth.sensor_kind(entity_id)[0] == KIND_PRESENCE
        return LayoutSensor(entity_id, PRESENCE if holds else MOTION)
    active = frozenset(entity.type.active_states or ())
    if input_type == InputType.CUSTOM_BINARY:
        # Only the user knows what on means for one of these.
        return LayoutSensor(entity_id, input_type.value, active)
    if input_type == InputType.APPLIANCE:
        # Some say what they are doing ("running"). Standby is waiting to be used.
        return LayoutSensor(
            entity_id, input_type.value, ON_STATES | (active - {STATE_STANDBY})
        )
    return LayoutSensor(entity_id, input_type.value)


def _places(
    count: int, set_up: Sequence[LayoutPerson], bedrooms: Sequence[int], seen: int
) -> list[frozenset[int]]:
    """Where people who haven't said may sleep: each gets a choice of rooms.

    All of them in the only bedroom AOD knew kept it occupied all night (#1250).
    So only as many may choose from the bedrooms set up as those have places for:
    one beside each person who has theirs alone, and two in each that is
    nobody's. The rest sleep in the unseen one, which stands for as many as there
    are. Who gets a place is a guess, and several may still choose the same room:
    what the sensors do decides.

    Args:
        count: How many people.
        set_up: Those who have said.
        bedrooms: The rooms that are bedrooms.
        seen: How many rooms are set up; those after them are unseen.
    """
    sleepers = Counter(room for person in set_up for room in person.bedrooms)
    unseen = frozenset(room for room in bedrooms if room >= seen)
    nobodys = frozenset(bedrooms) - unseen - set(sleepers)
    alone = frozenset(room for room in bedrooms if room < seen and sleepers[room] == 1)
    places = [alone | nobodys | unseen] * len(alone)
    places += [nobodys | unseen] * (_PER_BEDROOM * len(nobodys))
    return [*places, *[unseen] * count][:count]


def _people(
    set_up: Sequence[PersonConfig],
    others: Sequence[str],
    area_ids: Sequence[str],
    purposes: Sequence[str],
) -> list[LayoutPerson]:
    """Everyone who lives here, as far as anyone has said.

    Those set up in AOD, then Home Assistant's other people, then someone for
    each bedroom that is still one too many. Without a bedroom to their name
    the model never expects anyone to be asleep, and misses every night
    (#1235). Someone whose bedroom isn't set up in AOD sleeps in an unseen one.

    Nobody has said where the others sleep: :func:`_places` has where they may.

    Args:
        set_up: The people set up in AOD.
        others: Home Assistant's person entities that can be located.
        area_ids: Each room's area id.
        purposes: Each room's purpose, then each unseen room's.
    """
    bedrooms = [
        room for room, purpose in enumerate(purposes) if purpose == AreaPurpose.SLEEPING
    ]
    people = [
        LayoutPerson(
            bedrooms=frozenset(
                room
                for room, area in enumerate(area_ids)
                if area == person.sleep_area_id
            )
            or frozenset(room for room in bedrooms if room >= len(area_ids)),
            whereabouts=person.device_tracker or person.person_entity,
            sleep=tuple(person.sleep_sensors),
            asleep_at=person.confidence_threshold,
        )
        for person in set_up
    ]
    taken = {room for person in people for room in person.bedrooms}
    known = {person.person_entity for person in set_up}
    unnamed = [person for person in others if person not in known]
    people += [
        LayoutPerson(bedrooms=rooms or frozenset(bedrooms), whereabouts=person)
        for person, rooms in zip(
            unnamed,
            _places(len(unnamed), people, bedrooms, len(area_ids)),
            strict=True,
        )
    ]
    free = [room for room in bedrooms if room not in taken]
    missing = max(len(bedrooms) - len(people), 0)
    return people + [
        LayoutPerson(bedrooms=frozenset({room})) for room in free[:missing]
    ]


def _located_people(hass: HomeAssistant) -> list[str]:
    """The person entities with a device to locate them by.

    One without is often an account rather than someone who lives here.
    """
    return sorted(
        state.entity_id
        for state in hass.states.async_all("person")
        if state.attributes.get("device_trackers")
    )


def _sleeps_unseen(
    set_up: Sequence[PersonConfig],
    others: Sequence[str],
    area_ids: Sequence[str],
    purposes: Sequence[str],
) -> bool:
    """Whether someone must sleep in a room that isn't set up in AOD.

    They say so, or the bedrooms that are set up can't sleep everyone and some
    haven't said where they do (#1250).
    """
    if any(person.sleep_area_id not in area_ids for person in set_up):
        return True
    known = {person.person_entity for person in set_up}
    unnamed = set(others) - known
    places = _PER_BEDROOM * list(purposes).count(AreaPurpose.SLEEPING)
    return bool(unnamed) and len(known | unnamed) > places


def _unseen(purposes: Sequence[str], *, bedroom: bool) -> list[str]:
    """The rooms the home must have that aren't set up in AOD, by purpose.

    Someone at home and nowhere to be seen is in one of these. Without them
    the model puts that person in a room it does know, and shows it occupied
    (#1235).

    Args:
        purposes: The purposes of the rooms that are set up.
        bedroom: Whether someone sleeps in a room that isn't set up.
    """
    seen = {
        AreaPurpose.SOCIAL if purpose == AreaPurpose.RELAXING else purpose
        for purpose in purposes
    }
    return [
        purpose.value
        for purpose in _EVERY_HOME
        if purpose not in seen or (bedroom and purpose == AreaPurpose.SLEEPING)
    ]


@dataclass(frozen=True)
class HomeLayout:
    """What AOD is set up with, and what the home must have besides."""

    rooms: tuple[LayoutRoom, ...]
    people: tuple[LayoutPerson, ...]
    #: Purposes of rooms that aren't set up, numbered on from ``rooms``.
    unseen: tuple[str, ...] = ()
    #: The entity that is on while everyone is away, if one is set.
    away: str | None = None

    @classmethod
    def of(cls, coordinator: AreaOccupancyCoordinator) -> HomeLayout:
        """Note the home as it is now. Runs in the event loop."""
        beside = coordinator.transitions.adjacency_index()
        rooms = tuple(
            LayoutRoom(
                name=name,
                purpose=area.purpose.purpose.value,
                beside=frozenset(beside.get(name, ())),
                sensors=tuple(
                    _sensor(coordinator, entity)
                    for _, entity in sorted(area.entities.entities.items())
                    # Weight 0 leaves a sensor out, as everywhere else.
                    if entity.weight > 0
                    and (
                        entity.type.input_type == InputType.MOTION
                        or entity.type.input_type not in _NOT_READ
                    )
                ),
            )
            for name, area in coordinator.areas.items()
        )
        set_up = coordinator.integration_config.people
        area_ids = [area.config.area_id or "" for area in coordinator.areas.values()]
        purposes = [room.purpose for room in rooms]
        located = _located_people(coordinator.hass)
        unseen = _unseen(
            purposes,
            bedroom=_sleeps_unseen(set_up, located, area_ids, purposes),
        )
        people = _people(set_up, located, area_ids, [*purposes, *unseen])
        return cls(
            rooms,
            tuple(people),
            tuple(unseen),
            coordinator.integration_config.away_mode_entity,
        )

    def entity_ids(self) -> set[str]:
        """Every entity the model reads."""
        ids = {sensor.entity_id for room in self.rooms for sensor in room.sensors}
        for person in self.people:
            ids.update(person.sleep)
            if person.whereabouts:
                ids.add(person.whereabouts)
        if self.away:
            ids.add(self.away)
        return ids


def asleep(person: LayoutPerson, states: Mapping[str, str]) -> bool | None:
    """Whether any of a person's sleep sensors says so, ``None`` if none can."""
    known = [
        states[entity_id] == STATE_ON
        if entity_id.startswith("binary_sensor.")
        else (confidence := number(states[entity_id])) is not None
        and confidence >= person.asleep_at
        for entity_id in person.sleep
        if states.get(entity_id, "") not in UNREADABLE_STATES
    ]
    return any(known) if known else None


@final
class HomeFollower:
    """The model, told of the home's states as they change."""

    def __init__(
        self,
        layout: HomeLayout,
        values: StartingValues,
        learned: Learned,
        start: datetime,
        *,
        seed: int = 0,
    ) -> None:
        """Set up a home nothing is known of yet, stepping from ``start``."""
        self.layout = layout
        self.probabilities: dict[str, float] = {}
        self._stepped_to = start
        self._states: dict[str, str] = {}
        self._readers: list[list[tuple[str, SensorReader]]] = [
            [
                (entity_id, reader_for(kind, learned.ranges.get(entity_id), on_states))
                for entity_id, kind, on_states in room.sensors
            ]
            for room in layout.rooms
        ]
        # Which readers each entity feeds: one can serve several rooms.
        self._feeds: dict[str, list[SensorReader]] = {}
        self._direct: dict[str, list[tuple[int, OnOffReader]]] = {}
        for index, (room, readers) in enumerate(
            zip(layout.rooms, self._readers, strict=True)
        ):
            for (entity_id, kind, _), (_, reader) in zip(
                room.sensors, readers, strict=True
            ):
                self._feeds.setdefault(entity_id, []).append(reader)
                if kind in _DIRECT and isinstance(reader, OnOffReader):
                    self._direct.setdefault(entity_id, []).append((index, reader))
        self._motion = {
            entity_id
            for room in layout.rooms
            for entity_id, kind, _ in room.sensors
            if kind == MOTION
        }
        self._moving: set[str] = set()
        self._sensor_on_at: list[datetime | None] = [None] * len(layout.rooms)
        #: Since when each motion or presence sensor that is on has been on.
        self._on_since: dict[str, datetime] = {}
        self._longest_on = [
            stuck_active_threshold(InputType.MOTION, AreaPurpose(room.purpose))
            for room in layout.rooms
        ]
        self._decisions = [RoomDecision(room.passageway) for room in layout.rooms]
        self._model = WholeHomeModel(
            values,
            [
                ModelRoom(
                    room.purpose,
                    tuple(
                        (
                            kind,
                            taught
                            if (taught := learned.odds(room.name, entity_id, kind))
                            is not None
                            else values.sensor_odds(kind, room.purpose),
                        )
                        for entity_id, kind, _ in room.sensors
                    ),
                )
                for room in layout.rooms
            ]
            + [ModelRoom(purpose) for purpose in layout.unseen],
            [ModelPerson(person.bedrooms) for person in layout.people],
            seed=seed,
        )

    def saw(
        self, entity_id: str, state: str, at: datetime, since: datetime | None = None
    ) -> set[str]:
        """Take in a state change. Changes must come in time order.

        Live, :meth:`advance` is called every few seconds as well: a longer
        silence than :data:`MOST_MISSED` is taken for a suspended host.

        Args:
            entity_id: The entity.
            state: Its new state.
            at: When the model is to hear of it.
            since: When it really began, if that was earlier.

        Returns:
            The rooms in which a motion or presence sensor came on.
        """
        # A change on the very end of a step is part of it.
        self._step_until(at, before=True)
        self._states[entity_id] = state
        was_on = [reader.on for _, reader in self._direct.get(entity_id, ())]
        for reader in self._feeds.get(entity_id, ()):
            reader.saw(state)
        found: set[str] = set()
        for (room, reader), before in zip(
            self._direct.get(entity_id, ()), was_on, strict=True
        ):
            if reader.on and not before:
                self._sensor_on_at[room] = at
                self._on_since[entity_id] = since or at
                found.add(self.layout.rooms[room].name)
            elif not reader.on:
                _ = self._on_since.pop(entity_id, None)
        return found

    def advance(self, now: datetime) -> dict[str, bool]:
        """Step the model up to ``now`` and say which rooms are occupied."""
        self._step_until(now)
        return self._decide(now)

    def probability(self, room: str) -> float:
        """How likely someone is in a room, as of the last :meth:`advance`.

        A motion or presence sensor that is on counts whatever the model says.
        """
        likely = self.probabilities.get(room, 0.0)
        sensed = any(
            decision.sensed
            for its, decision in zip(self.layout.rooms, self._decisions, strict=True)
            if its.name == room
        )
        return max(likely, ON_LEVEL) if sensed else likely

    def moving(self, room: str) -> bool:
        """Whether a motion sensor there saw someone, as of the last :meth:`advance`.

        Not a presence sensor: one stays on for someone sitting still.
        """
        return room in self._moving

    def _decide(self, now: datetime) -> dict[str, bool]:
        """Which rooms are occupied, from the last step's probabilities."""
        held = self._held(now)
        self._moving = {self.layout.rooms[room].name for room in held if held[room]}
        return {
            room.name: decision.update(
                self.probabilities.get(room.name, 0.0),
                now,
                sensor_on_at,
                sensor_on=index in held,
            )
            for index, (room, decision, sensor_on_at) in enumerate(
                zip(self.layout.rooms, self._decisions, self._sensor_on_at, strict=True)
            )
        }

    def _held(self, now: datetime) -> dict[int, bool]:
        """The rooms with a motion or presence sensor on, and if any is for motion.

        The model takes one sensor going off for someone leaving, even while
        another in the room still sees them (#1235). Not one on for so long that
        it must be stuck, nor any while everyone is out.
        """
        if not self._on_since or self._everyone_out():
            return {}
        held: dict[int, bool] = {}
        for entity_id, since in self._on_since.items():
            for room, _ in self._direct[entity_id]:
                longest = self._longest_on[room]
                if longest is None or now - since < longest:
                    held[room] = held.get(room, False) or entity_id in self._motion
        return held

    def _everyone_out(self) -> bool:
        """Whether nobody who can be located is home; unknown may be home."""
        if self._states.get(self.layout.away or "") == STATE_ON:
            return True
        where = [
            self._states.get(person.whereabouts, "")
            for person in self.layout.people
            if person.whereabouts
        ]
        return bool(where) and all(
            state not in UNREADABLE_STATES and state != STATE_HOME for state in where
        )

    def _step_until(self, now: datetime, *, before: bool = False) -> None:
        """Take every step that ends by ``now``, or before it."""
        if now - self._stepped_to > MOST_MISSED:
            # Only the last of a long gap: nothing was heard during it.
            self._stepped_to = now - MOST_MISSED
        elif now < self._stepped_to - _STEP:
            # The clock was set back: carry on from there.
            self._stepped_to = now
        while (end := self._stepped_to + _STEP) < now or (end == now and not before):
            self._stepped_to = end
            self._step(end)

    def _step(self, end: datetime) -> None:
        """Take the step that ends at ``end``."""
        people: list[PersonReading] = []
        away = self._states.get(self.layout.away or "") == STATE_ON
        for person in self.layout.people:
            where = self._states.get(person.whereabouts or "", "")
            people.append(
                PersonReading(
                    home=False
                    if away
                    else None
                    if where in UNREADABLE_STATES
                    else where == STATE_HOME,
                    asleep=asleep(person, self._states),
                )
            )
        seen = self._model.step(
            [[reader.take() for _, reader in room] for room in self._readers]
            + [[] for _ in self.layout.unseen],
            people,
            DAY_PARTS[dt_util.as_local(end).hour],
        )
        self.probabilities = {
            room.name: min(float(probability), 1.0)
            for room, probability in zip(self.layout.rooms, seen, strict=False)
        }
        # Every step counts towards a room staying occupied or clearing, asked
        # for or not.
        _ = self._decide(end)
