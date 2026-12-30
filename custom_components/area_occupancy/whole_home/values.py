"""What the whole-home model starts from: how rooms, sensors and people behave.

Counts from 250 invented houses that lived 60 days each, read from
``starting_values.json`` and turned into odds. A kind of room or sensor with
few counts leans on what all of them do together.

The houses are ha-harness's (commit 72c8aa5, ``harness invent`` with seeds 9000
to 9049 and 10000 to 10199). Of every five, the first has ``--sensors plain``,
the next two ``mild`` and the last two ``rough``: presence sensors that never lose anyone taught the model that one
going off means the room is empty (#1235). Bed, seat and computer sensors are
counted as presence sensors, which is how AOD reads them.

Imports nothing from the rest of the integration.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

type Floats = npt.NDArray[np.float64]
type Ints = npt.NDArray[np.int64]

#: Seconds one step covers. The counts are per step, so it can't change alone.
STEP_SECONDS: Final = 30

#: A room's states.
EMPTY, AWAKE, ASLEEP = 0, 1, 2
#: What happened to a room in a step, by the state before and after: it stayed
#: empty, someone there awake, someone there asleep, an arrival, a departure.
HAPPENED: Final[Ints] = np.array([[0, 3, 3], [4, 1, 2], [4, 1, 2]])
HAPPENINGS: Final = 5

#: What an on/off sensor did in a step: nothing, change, or change and back.
STEADY, CHANGED, BLIPPED = 0, 1, 2
#: A reading's symbol is its level (5) by its direction (down, level, up).
LEVELS, DIRECTIONS = 5, 3
NUMERIC_KINDS: Final = frozenset(
    {
        "temperature",
        "humidity",
        "illuminance",
        "co2",
        "co",
        "sound_pressure",
        "pressure",
        "air_quality",
        "voc",
        "pm25",
        "pm10",
        "power",
        "environmental",
        "wifi_clients",
        "custom_numeric",
    }
)
#: Readings drift for reasons other than people, so they count for half.
NUMERIC_WEIGHT: Final = 0.5

#: A room's surroundings: someone home (8), daytime (4), movement next door (2),
#: someone asleep elsewhere (1).
SURROUNDINGS: Final = 16

#: The kinds of place a person can be in; the same again for being asleep there.
PLACES: Final = (
    "own_bed",
    "sleeping",
    "social",
    "food_prep",
    "bathroom",
    "passageway",
    "working",
    "eating",
    "garage",
    "utility",
    "elsewhere",
    "out",
)
#: Parts of the day people move differently in, by local hour.
DAY_PARTS: Final = (0,) * 6 + (1,) * 3 + (2,) * 3 + (3,) * 5 + (4,) * 4 + (5, 5, 0)
_PARTS: Final = 6
#: Room purposes the invented houses don't have, and what they are most like.
_LIKE: Final = {"relaxing": "social"}

_ALL: Final = "*"


def symbols(kind: str) -> int:
    """How many things a sensor of this kind can do in a step."""
    return LEVELS * DIRECTIONS if kind in NUMERIC_KINDS else 3


def place_kind(purpose: str, *, own_bedroom: bool) -> int:
    """The index in :data:`PLACES` of a room, to one person."""
    name = "own_bed" if own_bedroom else _LIKE.get(purpose, purpose)
    return PLACES.index(name if name in PLACES else "elsewhere")


def _shares(counts: Floats) -> Floats:
    """Each row's counts as shares of the row."""
    return counts / counts.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class StartingValues:
    """The counts, and the odds they give."""

    #: Per room purpose: (surroundings, state before, state after).
    rooms: dict[str, Floats]
    #: Per sensor kind and room purpose: (state before, happening, symbol).
    sensors: dict[tuple[str, str], Floats]
    #: (resident or visitor, part of day, place before, place after).
    moves: Floats
    #: (resident or visitor, part of day, place, stayed or left).
    stays: Floats

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> StartingValues:
        """Read the stored counts."""
        sensors: dict[tuple[str, str], Floats] = {}
        for key, counts in data["sensors"].items():
            kind, purpose = key.split("|")
            sensors[kind, purpose] = np.array(counts, float).reshape(
                2, HAPPENINGS, symbols(kind)
            )
        kinds = 2 * len(PLACES)
        return cls(
            rooms={
                purpose: np.array(counts, float).reshape(SURROUNDINGS, 3, 3)
                for purpose, counts in data["rooms"].items()
            },
            sensors=sensors,
            moves=np.array(data["moves"], float).reshape(2, _PARTS, kinds, kinds),
            stays=np.array(data["stays"], float).reshape(2, _PARTS, kinds, 2),
        )

    def room_changes(self, purpose: str) -> Floats:
        """The odds of each next state: (surroundings, before, after)."""
        together = self.rooms[_ALL]
        rarely = np.array([[1, 0.01, 0.001], [0.01, 1, 0.01], [0.001, 0.01, 1]])
        overall = _shares(together + 200 * _shares(together.sum(axis=0) + rarely))
        own = self.rooms.get(_LIKE.get(purpose, purpose))
        return overall if own is None else _shares(own + 300 * overall)

    def sensor_odds(self, kind: str, purpose: str) -> Floats | None:
        """The odds of what a sensor does: (before, happening, symbol).

        ``None`` for a kind the invented houses don't have, which says nothing
        until the home has taught us what it does.
        """
        together = self.sensors.get((kind, _ALL))
        if together is None:
            return None
        whatever = _shares(together.sum(axis=1, keepdims=True) + 0.5)
        overall = _shares(together + 5 * whatever)
        own = self.sensors.get((kind, _LIKE.get(purpose, purpose)))
        return overall if own is None else _shares(own + 20 * overall)

    def movement(self, places: Ints, *, visitor: bool) -> Floats:
        """One person's odds of being in each place next: (part of day, from, to).

        Args:
            places: Each place's kind, those asleep numbered after those awake.
            visitor: Someone who doesn't live here.
        """
        who = int(visitor)
        same_kind = np.bincount(places, minlength=2 * len(PLACES))
        stays, moves = self.stays[who], self.moves[who]
        any_time = stays.sum(axis=0)
        usual = (any_time[:, 1] + 0.05) / (any_time.sum(axis=1) + 10)
        leaves = (stays[:, :, 1] + 20 * usual) / (stays.sum(axis=2) + 20)
        everyone = moves.sum(axis=(0, 1))
        goes = _shares(moves.sum(axis=0) + 0.05 * (everyone + 0.1) / (moves.sum() + 1))
        by_part = _shares(moves + 10 * goes)
        odds = np.zeros((_PARTS, len(places), len(places)))
        for part in range(_PARTS):
            # Places of one kind share that kind's odds.
            to = by_part[part][places][:, places] / same_kind[places]
            to += 1e-6
            np.fill_diagonal(to, 0)
            odds[part] = _shares(to) * leaves[part][places][:, None]
            np.fill_diagonal(odds[part], 1 - leaves[part][places])
        return odds


def load_starting_values() -> StartingValues:
    """Read the shipped counts. Reads a file: call it in the executor."""
    path = Path(__file__).with_name("starting_values.json")
    return StartingValues.from_json(json.loads(path.read_text(encoding="utf-8")))
