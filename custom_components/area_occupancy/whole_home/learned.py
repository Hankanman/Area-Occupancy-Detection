"""What the home taught the whole-home model, and its Store.

Learning takes a while on a small machine, so the last result is kept over a
restart.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
import logging
from typing import Any, Final, NamedTuple, final

import numpy as np

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import DOMAIN
from .readings import UsualRange
from .values import DIRECTIONS, HAPPENINGS, LEVELS, NUMERIC_KINDS, Floats

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.whole_home"


def symbols(kind: str) -> int:
    """How many things a sensor of this kind can do in a step."""
    return LEVELS * DIRECTIONS if kind in NUMERIC_KINDS else 3


class LearnedSensor(NamedTuple):
    """A sensor's odds in one room, and the kind it was when they were learned."""

    kind: str
    odds: Floats


@dataclass(frozen=True)
class Learned:
    """What the home taught the model."""

    #: Whole days of history it came from.
    days: int = 0
    #: What each numeric sensor usually reads: its odds only fit these.
    ranges: Mapping[str, UsualRange] = field(default_factory=dict[str, UsualRange])
    #: Per room name, each entity's.
    sensors: Mapping[str, Mapping[str, LearnedSensor]] = field(
        default_factory=dict[str, Mapping[str, LearnedSensor]]
    )
    #: When it was learned.
    at: datetime | None = None

    def odds(self, room: str, entity_id: str, kind: str) -> Floats | None:
        """A sensor's odds, ``None`` if it has none or has changed its kind."""
        found = self.sensors.get(room, {}).get(entity_id)
        return found.odds if found is not None and found.kind == kind else None

    def as_dict(self) -> dict[str, Any]:
        """For the Store."""
        return {
            "days": self.days,
            "at": self.at.isoformat() if self.at else None,
            "ranges": {
                entity_id: [usual.low, usual.high]
                for entity_id, usual in self.ranges.items()
            },
            "sensors": {
                room: {
                    entity_id: {
                        "kind": sensor.kind,
                        "odds": [float(f"{one:.5g}") for one in sensor.odds.ravel()],
                    }
                    for entity_id, sensor in sensors.items()
                }
                for room, sensors in self.sensors.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Learned:
        """Read :meth:`as_dict` back; raises if it isn't one."""
        sensors: dict[str, dict[str, LearnedSensor]] = {}
        for room, saved in data["sensors"].items():
            sensors[room] = {}
            for entity_id, sensor in saved.items():
                kind = str(sensor["kind"])
                odds = np.array(sensor["odds"], float).reshape(
                    2, HAPPENINGS, symbols(kind)
                )
                if not (np.isfinite(odds) & (odds > 0)).all():
                    raise ValueError(f"odds of {entity_id} are not odds")
                sensors[room][entity_id] = LearnedSensor(kind, odds)
        return cls(
            days=int(data["days"]),
            ranges={
                entity_id: UsualRange(float(low), float(high))
                for entity_id, (low, high) in data["ranges"].items()
            },
            sensors=sensors,
            at=dt_util.parse_datetime(data.get("at") or ""),
        )


@final
class LearnedStore:
    """Keeps :class:`Learned` over a restart."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Set up the Store; nothing is read yet."""
        self._store: Store[dict[str, Any]] = Store(
            hass, STORE_VERSION, f"{STORE_KEY_PREFIX}.{entry_id}"
        )

    async def async_load(self) -> Learned | None:
        """What was saved, ``None`` if there is nothing that can be used."""
        try:
            saved = await self._store.async_load()
            return None if saved is None else Learned.from_dict(saved)
        except (
            AttributeError,
            HomeAssistantError,  # saved by a later version
            KeyError,
            TypeError,
            ValueError,
        ) as err:
            _LOGGER.warning("What the whole-home model learned can't be read: %s", err)
            return None

    async def async_save(self, learned: Learned) -> None:
        """Save it."""
        await self._store.async_save(learned.as_dict())
