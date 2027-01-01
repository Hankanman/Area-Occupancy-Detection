"""Runs the whole-home model beside today's maths, and decides with it.

Behind one switch for the whole home (#1235). Off, nothing here runs. On, it
replays the last hours from the recorder, follows every state change, learns
once a day, and replaces each room's published probability and occupancy.
Today's maths runs on underneath and is never told: it takes over at once when
the switch goes off or the model fails.
"""

from __future__ import annotations

from asyncio import Task
from collections.abc import Mapping
import contextlib
from datetime import datetime, timedelta
import logging
from typing import TYPE_CHECKING, Any, Final, final

from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import (
    CALLBACK_TYPE,
    Event,
    EventStateChangedData,
    HomeAssistant,
    callback,
)
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.start import async_at_started
from homeassistant.util import dt as dt_util

from ..const import DOMAIN
from ..tracker.door_hold import hold_logit
from ..utils import clamp_probability, sigmoid
from .comparison import Comparison
from .decision import ON_LEVEL
from .home import HomeFollower, HomeLayout
from .learned import Learned, LearnedStore
from .learning import learn
from .recorder import States, async_read_states, replay
from .values import StartingValues, load_starting_values

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

#: How often it learns, and how long it waits after something went wrong.
LEARN_EVERY: Final = timedelta(days=1)

_FAILED: Final = "The whole-home model failed; back to the usual calculation"

type _Heard = list[tuple[str, str, datetime]]


def _with_current(
    states: States, current: Mapping[str, tuple[datetime, str]]
) -> States:
    """The recorder's states, and what each entity says now if it lacks that.

    An entity left out of the recorder has none, and the last second or two
    aren't written yet.
    """
    together = {entity_id: list(rows) for entity_id, rows in states.items()}
    for entity_id, (since, state) in current.items():
        rows = together.setdefault(entity_id, [])
        if not rows or rows[-1][1] != state:
            rows.append((max(since, rows[-1][0]) if rows else since, state))
    return together


@final
class WholeHome:
    """The whole-home model for one config entry."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with nothing running."""
        self._coordinator = coordinator
        self._hass: HomeAssistant = coordinator.hass
        self._store = LearnedStore(coordinator.hass, coordinator.entry_id)
        self._values: StartingValues | None = None
        self._learned: Learned | None = None
        self._follower: HomeFollower | None = None
        # The home it listens to: the follower's, or the one being built.
        self._layout: HomeLayout | None = None
        # State changes since a build read the recorder, for it to catch up on.
        self._heard: _Heard | None = None
        self._build: Task[None] | None = None
        self._failed_at: datetime | None = None
        self._comparison = Comparison()
        self._cancel_start: CALLBACK_TYPE | None = None
        self._cancel_listener: CALLBACK_TYPE | None = None

    @property
    def deciding(self) -> bool:
        """Whether the rooms are decided by the model now."""
        return self._follower is not None

    @property
    def status(self) -> str:
        """How it stands, for the page: off, starting, on or failed."""
        if self._follower is not None:
            return "on"
        if not self._coordinator.integration_config.whole_home_model:
            return "off"
        return "starting" if self._failed_at is None else "failed"

    def moving(self, area_name: str) -> bool:
        """Whether a motion sensor in the room sees someone, as the model has it."""
        return self._follower is not None and self._follower.moving(area_name)

    def snapshot(self) -> dict[str, Any]:
        """How it stands, for diagnostics."""
        learned, layout = self._learned, self._layout
        since = self._comparison.since
        return {
            "status": self.status,
            "failed_at": self._failed_at.isoformat() if self._failed_at else None,
            "learned_at": learned.at.isoformat() if learned and learned.at else None,
            "learned_days": learned.days if learned else 0,
            "people": len(layout.people) if layout else None,
            "compared_since": since.isoformat() if since else None,
        }

    def room_snapshot(self, area_name: str) -> dict[str, Any] | None:
        """How the model and today's maths differ in a room, for diagnostics."""
        room = self._comparison.rooms.get(area_name)
        if room is None:
            return None
        figures = (self._coordinator.data or {}).get(area_name, {})
        deciding = bool(figures.get("whole_home"))
        return {
            "deciding": deciding,
            "probability": figures.get("probability") if deciding else None,
            "occupied": figures.get("occupied") if deciding else None,
            **room.as_dict(),
        }

    @callback
    def start(self) -> None:
        """Get the model going, if the switch is on, once Home Assistant has started.

        Before then people and sensors may be missing. One already running
        carries on until the new one has caught up.
        """
        if not self._coordinator.integration_config.whole_home_model:
            return
        self._cancel_waiting()
        self._cancel_start = async_at_started(self._hass, self._begin)

    @callback
    def stop(self) -> None:
        """Hand the rooms back to today's maths, and stop everything."""
        self._cancel_waiting()
        if self._cancel_listener is not None:
            self._cancel_listener()
            self._cancel_listener = None
        self._follower = None
        self._layout = None
        self._failed_at = None

    @callback
    def settings_changed(self) -> None:
        """Follow the switch, and a home that isn't what it was."""
        if not self._coordinator.integration_config.whole_home_model:
            self.stop()
        elif self._follower is None or HomeLayout.of(self._coordinator) != self._layout:
            self.start()

    @callback
    def keep_up(self, now: datetime) -> None:
        """Learn again when it's time. Called every few minutes."""
        if (
            not self._coordinator.integration_config.whole_home_model
            or not self._hass.is_running
            or (self._build is not None and not self._build.done())
            or (
                self._failed_at is not None
                and timedelta(0) <= now - self._failed_at < LEARN_EVERY
            )
        ):
            return
        if self._follower is None or self._should_learn(self._follower.layout, now):
            self._begin(self._hass)

    def decide(self, today: dict[str, Any], now: datetime) -> dict[str, Any]:
        """Each room's figures to publish: the model's, or today's as they came.

        Args:
            today: Today's maths' figures for this refresh, by area name.
            now: The refresh's time.
        """
        follower = self._follower
        if follower is None:
            return today
        try:
            occupied = follower.advance(now)
            model = {
                name: self._figures(
                    name, follower.probability(name), occupied=occupied[name]
                )
                for name in today
                if name in occupied
            }
            self._comparison.add(model, today, now)
        except Exception:
            _LOGGER.exception(_FAILED)
            self._give_up()
            return today
        return {**today, **model}

    def _figures(
        self, area_name: str, probability: float, *, occupied: bool
    ) -> dict[str, Any]:
        """One room's figures, with its closed-door hold on top.

        Only a hold the room itself confirmed: one armed by the door alone is
        also someone shutting it on their way out, which the model reads better.
        """
        hold = self._coordinator.door_holds.hold_for(area_name)
        if (
            hold is not None
            and self._coordinator.areas[area_name].config.closed_door_hold
            and hold.held
            and hold.state.confirmed
        ):
            occupied = True
            probability = max(probability, sigmoid(hold_logit(ON_LEVEL)))
        return {
            "probability": clamp_probability(probability),
            "occupied": occupied,
            "whole_home": True,
        }

    @callback
    def _cancel_waiting(self) -> None:
        """Cancel a start that is waiting or a build under way."""
        if self._cancel_start is not None:
            self._cancel_start()
            self._cancel_start = None
        if self._build is not None:
            _ = self._build.cancel()
            self._build = None
        self._heard = None

    @callback
    def _begin(self, _hass: HomeAssistant) -> None:
        """Build the model in the background."""
        self._failed_at = None
        self._build = self._hass.async_create_background_task(
            self._async_build(), f"{DOMAIN} whole-home model"
        )

    async def _async_build(self) -> None:
        """Bring a model up to now, and learn if it's time."""
        heard: _Heard = []
        before, follows = self._follower, False
        try:
            layout = HomeLayout.of(self._coordinator)
            # One that wasn't told everything meanwhile can't carry on.
            follows = (
                self._follower is not None
                and self._follower.layout == self._layout == layout
            )
            self._layout = layout
            self._listen(layout)
            self._heard = heard
            now = dt_util.utcnow()
            current = {
                entity_id: (state.last_changed, state.state)
                for entity_id in layout.entity_ids()
                if (state := self._hass.states.get(entity_id)) is not None
            }
            run = self._hass.async_add_executor_job
            values = self._values or await run(load_starting_values)
            self._values = values
            if self._learned is None:
                self._learned = await self._store.async_load()
            states = _with_current(
                await async_read_states(self._hass, layout, now), current
            )
            if not follows:
                await self._async_engage(
                    await run(replay, layout, states, now, values, self._learned), heard
                )
            if self._should_learn(layout, now):
                learned = await run(learn, layout, states, now, values)
                follower = await run(replay, layout, states, now, values, learned)
                self._learned = learned
                await self._async_engage(follower, heard)
                await self._store.async_save(learned)
        except Exception:
            _LOGGER.exception(
                "The whole-home model couldn't be brought up to date; trying again"
                " in a day"
            )
            # One already running isn't what failed, unless it missed something.
            if self._follower is None or follows or self._follower is not before:
                self._failed_at = dt_util.utcnow()
            else:
                self._give_up()
                self._refresh_soon()
        finally:
            # A newer build may be listening by now.
            if self._heard is heard:
                self._heard = None

    async def _async_engage(self, follower: HomeFollower, heard: _Heard) -> None:
        """Let a model that has caught up decide from now on."""
        for entity_id, state, at in heard:
            _ = follower.saw(entity_id, state, at)
        if self._follower is None:
            self._comparison = Comparison()
        self._follower = follower
        await self._coordinator.async_refresh()

    def _should_learn(self, layout: HomeLayout, now: datetime) -> bool:
        """Whether a day has passed, or a sensor has no odds of its own yet."""
        learned = self._learned
        if (
            learned is None
            or learned.at is None
            or not timedelta(0) <= now - learned.at < LEARN_EVERY
        ):
            return True
        return learned.days > 0 and any(
            learned.odds(room.name, sensor.entity_id, sensor.kind) is None
            for room in layout.rooms
            if not room.passageway
            for sensor in room.sensors
        )

    @callback
    def _listen(self, layout: HomeLayout) -> None:
        """Hear every change of what the model reads."""
        if self._cancel_listener is not None:
            self._cancel_listener()
        self._cancel_listener = async_track_state_change_event(
            self._hass, sorted(layout.entity_ids()), self._heard_change
        )

    @callback
    def _heard_change(self, event: Event[EventStateChangedData]) -> None:
        """Tell the model, and publish at once when a motion sensor finds someone."""
        old, new = event.data["old_state"], event.data["new_state"]
        if self._coordinator.stop_requested or (
            old is not None and new is not None and old.state == new.state
        ):
            return
        entity_id = event.data["entity_id"]
        state = STATE_UNAVAILABLE if new is None else new.state
        if self._heard is not None:
            self._heard.append((entity_id, state, event.time_fired))
        if self._follower is None:
            return
        try:
            found = self._follower.saw(entity_id, state, event.time_fired)
        except Exception:
            _LOGGER.exception(_FAILED)
            self._give_up()
            found = set(self._coordinator.areas)
        # AOD's own listener may have refreshed already, before the model knew.
        if any(not self._published_occupied(name) for name in found):
            self._refresh_soon()

    @callback
    def _refresh_soon(self) -> None:
        _ = self._hass.async_create_task(self._coordinator.async_refresh())

    def _published_occupied(self, area_name: str) -> bool:
        """Whether the last refresh had the room occupied."""
        with contextlib.suppress(KeyError, TypeError):
            return bool(self._coordinator.data[area_name]["occupied"])
        return False

    @callback
    def _give_up(self) -> None:
        """Hand the rooms back to today's maths for a day."""
        self.stop()
        self._failed_at = dt_util.utcnow()
