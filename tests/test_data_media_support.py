"""A media player supports occupancy but doesn't start it (#1106)."""

# ruff: noqa: SLF001

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
import json
import random
from unittest.mock import patch

import numpy as np
import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.entity import Entity
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.tracker import (
    history as rt_history,
    model as rt_model,
    room_tracker as rt,
    thresholds as rt_thresholds,
)
from custom_components.area_occupancy.tracker.backfill import (
    RoomInputs,
    RoomMedia,
    Series,
    media_counts,
    replay,
)
from custom_components.area_occupancy.tracker.media_support import (
    GAP_SECONDS,
    PAUSED_SECONDS,
    SUPPORT_SECONDS,
    MediaSupport,
    PlayerLook,
    WayIn,
)
from custom_components.area_occupancy.tracker.readings import raw_activity, read_doors
from custom_components.area_occupancy.tracker.recorder_backfill import (
    async_backfill_room_tracker,
)
from homeassistant.core import HomeAssistant, State
from homeassistant.util import dt as dt_util

T0 = datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)
PIR = "binary_sensor.room_motion"
TV = "media_player.room_speaker"
DOOR = "binary_sensor.room_door"


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _playing(since: float) -> PlayerLook:
    return PlayerLook(on=True, changed=_at(since))


def _paused(since: float) -> PlayerLook:
    return PlayerLook(on=True, paused=True, changed=_at(since))


OFF = PlayerLook(on=False)


class TestRule:
    """``MediaSupport`` on its own."""

    @staticmethod
    def _look(
        support: MediaSupport,
        minute: float,
        player: PlayerLook,
        motion: bool | None = False,
    ) -> bool | None:
        return support.observe(_at(minute), {PIR: motion}, {TV: player})[TV]

    def test_a_player_on_by_itself_says_nothing(self) -> None:
        support = MediaSupport()
        assert self._look(support, 0, OFF) is False
        assert self._look(support, 1, _playing(1)) is None
        assert self._look(support, 200, _playing(1)) is None

    @pytest.mark.parametrize(
        ("before", "expected"),
        [(SUPPORT_SECONDS / 60, True), (SUPPORT_SECONDS / 60 + 1, None)],
    )
    def test_someone_seen_shortly_before_supports_it(
        self, before: float, expected: bool | None
    ) -> None:
        support = MediaSupport()
        self._look(support, 0, OFF, motion=True)
        assert self._look(support, before, _playing(before)) is expected
        # Not a matter of when it's looked at, only of when it came on.
        assert self._look(support, before + 180, _playing(before)) is expected

    def test_someone_seen_since_supports_it_from_then_on(self) -> None:
        support = MediaSupport()
        assert self._look(support, 0, _playing(0)) is None
        assert self._look(support, 90, _playing(0), motion=True) is True
        assert self._look(support, 300, _playing(0)) is True

    def test_the_next_episode_still_counts(self) -> None:
        """Three quiet hours in, a short gap isn't a new arrival."""
        support = MediaSupport()
        self._look(support, 0, _playing(0), motion=True)
        self._look(support, 180, _playing(0))
        back = 180 + GAP_SECONDS / 60
        assert self._look(support, back, _playing(back)) is True
        # A longer one is: the player starting again needs someone seen.
        later = back + GAP_SECONDS / 60 + 1
        assert self._look(support, later, _playing(later)) is None

    def test_paused_counts_for_a_while(self) -> None:
        support = MediaSupport()
        self._look(support, 0, _playing(0), motion=True)
        limit = PAUSED_SECONDS / 60
        assert self._look(support, 59.9, _playing(0)) is True
        assert self._look(support, 60, _paused(60)) is True
        assert self._look(support, 60 + limit, _paused(60)) is True
        assert self._look(support, 61 + limit, _paused(60)) is None
        # Motion doesn't bring it back, or walking past would hold the room.
        assert self._look(support, 100, _paused(60), motion=True) is None
        # Playing does, with someone seen around then.
        assert self._look(support, 105, _playing(105)) is True

    def test_resuming_long_after_anyone_was_seen_says_nothing(self) -> None:
        support = MediaSupport()
        self._look(support, 0, _playing(0), motion=True)
        self._look(support, 60, _paused(60))
        assert self._look(support, 120, _paused(60)) is None
        assert self._look(support, 121, _playing(121)) is None

    def test_a_room_without_motion_sensors_is_as_before(self) -> None:
        support = MediaSupport()
        for minute in (0, 60, 600):
            says = support.observe(_at(minute), {}, {TV: _paused(0)})
            assert says == {TV: True}
        assert not support.silent

    def test_sensors_that_drop_out_dont_let_it_through_at_once(self) -> None:
        """Nor at startup, before the sensors are back."""
        support = MediaSupport()
        assert self._look(support, 0, _playing(0), motion=None) is None
        assert self._look(support, 9, _playing(0), motion=None) is None
        # Dead for longer: the room has nothing else to go by.
        assert self._look(support, 11, _playing(0), motion=None) is True
        assert self._look(support, 13, _playing(0)) is None

    def test_one_readable_sensor_is_enough(self) -> None:
        support = MediaSupport()
        for minute in range(0, 60, 5):
            motion = {"binary_sensor.dead": None, PIR: False}
            says = support.observe(_at(minute), motion, {TV: _playing(0)})
            assert says == {TV: None}

    def test_a_silent_player_stays_silent_once_off(self) -> None:
        """So its "on" isn't faded out as evidence."""
        support = MediaSupport()
        self._look(support, 0, _playing(0))
        self._look(support, 5, OFF)
        assert support.silent == {TV}
        self._look(support, 6, _playing(6), motion=True)
        assert support.silent == set()


class TestShutIn:
    """Someone who moved behind a room's one, shut door is there still."""

    # The door opens at 0 and shuts at 0.5; looks are every 6 s.
    @staticmethod
    def _says(
        motion: Callable[[float], bool | None],
        door: Callable[[float], bool | None],
        on_at: float,
        *,
        limit: float = 3600.0,
        door_motion: tuple[str, ...] = (),
    ) -> bool | None:
        support = MediaSupport()
        says: bool | None = None
        for tick in range(round(on_at * 10) + 11):
            minute = tick / 10
            says = support.observe(
                _at(minute),
                {PIR: motion(minute)},
                {TV: _playing(on_at) if minute >= on_at else OFF},
                WayIn(door(minute), limit, door_motion),
            )[TV]
        return says

    def test_they_put_the_tv_on_after_keeping_still(self) -> None:
        moved = _spans((0.2, 1.0), (2.0, 2.5))
        shut = _spans((0, 0.5))
        assert self._says(moved, shut, 40) is True
        # For as long as the hold would last from their last motion.
        assert self._says(moved, shut, 62) is True
        assert self._says(moved, shut, 63) is None
        assert self._says(moved, shut, 300, limit=0) is True

    def test_someone_who_left_and_shut_the_door(self) -> None:
        """The PIR runs on after the door shuts behind them."""
        moved = _spans((0.2, 1.0), (2.0, 2.5), (9.7, 11.0))
        door = _spans((0, 0.5), (10.0, 10.2))
        assert self._says(moved, door, 40) is None

    def test_a_long_empty_room_with_its_door_shut(self) -> None:
        assert self._says(_spans(), _spans(), 180, limit=0) is None

    def test_motion_that_starts_with_the_door_shutting_isnt_enough(self) -> None:
        assert self._says(_spans((0.5, 1.0)), _spans((0, 0.5)), 40) is None

    def test_a_door_that_cant_be_read_may_have_opened(self) -> None:
        moved = _spans((2.0, 2.5))
        lost = lambda m: None if 20 <= m < 21 else False  # noqa: E731
        assert self._says(moved, lambda _m: False, 40) is True
        assert self._says(moved, lost, 40) is None

    def test_a_sensor_coming_back_on_isnt_someone_moving(self) -> None:
        back = lambda m: None if m < 2 else m < 2.5  # noqa: E731
        assert self._says(back, lambda _m: False, 40) is None

    def test_the_doors_own_motion_isnt_someone_inside(self) -> None:
        moved = _spans((2.0, 2.5))
        shut = lambda _m: False  # noqa: E731
        assert self._says(moved, shut, 40, door_motion=(PIR,)) is None

    def test_a_room_that_may_have_another_way_out(self) -> None:
        """No closed-door hold: a doorway nothing watches isn't shut."""
        support = MediaSupport()
        for minute, seen in ((0, False), (1, True), (2, False)):
            support.see(_at(minute), {PIR: seen})
        says = support.observe(_at(40), {PIR: False}, {TV: _playing(40)})
        assert says == {TV: None}


Timeline = Callable[[float], object]


def _spans(*spans: tuple[float, float]) -> Callable[[float], bool]:
    return lambda minute: any(lo <= minute < hi for lo, hi in spans)


def _changes(value: Timeline, minutes: float) -> list[tuple[datetime, object]]:
    """Change points, read every second."""
    out: list[tuple[datetime, object]] = []
    last: object = object()
    for second in range(round(minutes * 60) + 1):
        current = value(second / 60)
        if current != last:
            out.append((T0 + timedelta(seconds=second), current))
            last = current
    return out


def _player(state: Callable[[float], str], minutes: float) -> Series[PlayerLook]:
    return Series[PlayerLook].from_changes(
        (at, PlayerLook(value in ("playing", "paused"), value == "paused", at))
        for at, value in _changes(state, minutes)
    )


def _room(
    minutes: float,
    motion: Callable[[float], bool],
    player: Callable[[float], str],
    door: Callable[[float], bool] = _spans((0, 0.5)),
) -> RoomInputs:
    pir = Series.from_changes(_changes(motion, minutes), before=False)
    return RoomInputs(
        channels=[PIR, TV],
        kinds=[rt_model.KIND_PIR, rt_model.KIND_MEDIA],
        group=rt_model.GROUP_OTHER,
        channel_on={
            PIR: pir,
            TV: Series.from_changes(
                (at, state in ("playing", "paused"))
                for at, state in _changes(player, minutes)
            ),
        },
        motion=[pir],
        doors=[
            Series.from_changes(
                _changes(lambda m: "on" if door(m) else "off", minutes), before="off"
            )
        ],
        media=RoomMedia(motion={PIR: pir}, players={TV: _player(player, minutes)}),
    )


def _replay(inputs: RoomInputs, minutes: float) -> rt.RoomTracker:
    return replay(
        inputs,
        T0,
        _at(minutes),
        sleep_start=None,
        sleep_end=None,
    )


# Someone is in the room for the first few minutes.
ARRIVED = _spans((0.2, 1.0), (1.8, 2.4), (4.0, 4.6))


class TestTracker:
    """What the rule does to the room's belief, through the replay."""

    def test_a_player_alone_never_fills_an_empty_room(self) -> None:
        """The reporter's kitchen: a speaker wakes in a room empty for hours."""
        left = _spans((0, 0.5), (4.5, 5.0))
        player = lambda m: "playing" if m >= 180 else "off"  # noqa: E731
        inputs = _room(200, ARRIVED, player, left)
        tracker = _replay(inputs, 200)
        assert tracker.probability < rt_thresholds.CLEAR_DEFAULT
        # Unknown in the history, so the daily fit doesn't learn from it.
        steps = tracker.state.history.steps(2, None, None)
        assert steps.on[1].sum() == 0
        assert not steps.readable[1, -60:].any()
        assert steps.readable[0].all()
        # Without the rule the same room fills.
        inputs.media = RoomMedia()
        assert _replay(inputs, 200).probability > 0.9

    def test_a_film_holds_the_room_for_a_quiet_evening(self) -> None:
        inputs = _room(190, ARRIVED, lambda m: "playing" if m >= 7 else "off")
        assert _replay(inputs, 190).probability > 0.9

    @pytest.mark.parametrize(("leaves", "stays_on"), [(False, True), (True, False)])
    def test_the_tv_goes_on_after_half_an_hour_of_keeping_still(
        self, leaves: bool, stays_on: bool
    ) -> None:
        """Behind the one, shut door it counts, unless they went out by it."""
        door = _spans((0, 0.5), (4.5, 5.0)) if leaves else _spans((0, 0.5))
        moved = _spans((0.2, 1.0), (1.8, 2.4), (4.0, 5.3))
        inputs = _room(190, moved, lambda m: "playing" if m >= 36 else "off", door)
        inputs.media.doors = inputs.doors
        inputs.media.limit = 3600.0
        probability = float(_replay(inputs, 190).probability)
        assert (probability > 0.9) is stays_on
        assert (probability < rt_thresholds.CLEAR_DEFAULT) is not stays_on

    def test_paused_stops_holding_the_room(self) -> None:
        left = _spans((0, 0.5), (4.5, 5.0))
        inputs = _room(
            120,
            ARRIVED,
            lambda m: "off" if m < 2 else "paused" if m > 4.4 else "playing",
            left,
        )
        assert _replay(inputs, 19).probability > 0.5  # someone took a call
        assert _replay(inputs, 120).probability < rt_thresholds.CLEAR_DEFAULT
        inputs.media = RoomMedia()
        assert _replay(inputs, 120).probability > 0.9

    def test_a_player_that_stops_counting_is_unknown_not_off(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure(
            [PIR, TV], [rt_model.KIND_PIR, rt_model.KIND_MEDIA], rt_model.GROUP_OTHER
        )
        for i, says in enumerate((True, True, None)):
            tracker.observe(
                T0 + timedelta(seconds=i * rt_model.STEP_SECONDS),
                channel_on={PIR: False, TV: says},
                doors_open=False,
                neighbour_present={},
                night=False,
            )
        readable = tracker.state.history.steps(2, None, None).readable
        assert readable[1].tolist() == [True, True, False]


def _set(hass: HomeAssistant, entity_id: str, state: str, at: datetime) -> None:
    """Put a state in HA's state machine as of ``at``."""
    hass.states._states[entity_id] = State(
        entity_id, state, last_changed=at, last_updated=at
    )


@pytest.fixture
def area_name(hass: HomeAssistant, coordinator: AreaOccupancyCoordinator) -> str:
    """An area with one PIR, one speaker and a door, on closed-door hold."""
    name = coordinator.get_area_names()[0]
    area = coordinator.areas[name]
    area.config.closed_door_hold = True
    entities: dict[str, Entity] = {}
    for entity_id, kind, active in (
        (PIR, InputType.MOTION, ["on"]),
        (TV, InputType.MEDIA, ["playing", "paused"]),
        (DOOR, InputType.DOOR, ["on"]),
    ):
        entity_type = EntityType(
            input_type=kind,
            weight=0.7,
            prob_given_true=0.65,
            prob_given_false=0.02,
            active_states=active,
        )
        entities[entity_id] = Entity(
            entity_id=entity_id,
            type=entity_type,
            prob_given_true=0.65,
            prob_given_false=0.02,
            decay=Decay(half_life=300.0),
            hass=hass,
        )
    area.entities._entities = entities
    coordinator.ground_truth.sensor_kinds[PIR] = (rt_model.KIND_PIR, "test")
    for entity_id in (PIR, TV, DOOR):
        _set(hass, entity_id, "off", T0)
    return name


class TestLive:
    """The coordinator's side."""

    @staticmethod
    def _tick(coordinator: AreaOccupancyCoordinator, name: str, now: datetime) -> None:
        area = coordinator.areas[name]
        coordinator.door_holds.observe(name, area, now)
        coordinator.room_trackers.observe(name, area, now)

    def test_a_player_alone_doesnt_arm_the_door_hold(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        self._tick(coordinator, area_name, T0)
        _set(hass, TV, "playing", _at(1))
        self._tick(coordinator, area_name, _at(1))
        hold = coordinator.door_holds.hold_for(area_name)
        assert hold is not None
        assert not hold.held

    def test_a_supported_player_still_confirms_one(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        _set(hass, PIR, "on", T0)
        _set(hass, DOOR, "on", T0)
        self._tick(coordinator, area_name, T0)
        _set(hass, PIR, "off", _at(1))
        _set(hass, DOOR, "off", _at(1))
        self._tick(coordinator, area_name, _at(7))
        coordinator.door_holds.holds.clear()  # the player's own doing from here
        self._tick(coordinator, area_name, _at(8))
        assert not coordinator.door_holds.hold_for(area_name).held
        _set(hass, TV, "playing", _at(8.5))
        self._tick(coordinator, area_name, _at(8.5))
        hold = coordinator.door_holds.hold_for(area_name)
        assert hold.held
        assert hold.state.confirmed

    def test_the_one_way_in_is_the_holds_setting(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """A player after half an hour counts behind a shut door, on it only."""
        area = coordinator.areas[area_name]
        for hold in (True, False):
            area.config.closed_door_hold = hold
            coordinator.room_trackers.media_support.clear()
            for minute, seen in ((0, "off"), (1, "on"), (2, "off")):
                _set(hass, PIR, seen, _at(minute))
                self._tick(coordinator, area_name, _at(minute))
            _set(hass, TV, "playing", _at(32))
            says = coordinator.room_trackers.media_readings(area_name, area, _at(32))
            assert says == {TV: True if hold else None}
            _set(hass, TV, "off", _at(33))

    def test_metadata_updates_dont_restart_the_pause(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.areas[area_name]
        _set(hass, PIR, "on", T0)
        hass.states._states[TV] = State(
            TV,
            "paused",
            {"volume_level": 0.4},
            last_changed=T0,
            last_updated=_at(19),
        )
        assert coordinator.room_trackers.media_readings(area_name, area, T0) == {
            TV: True
        }
        assert coordinator.room_trackers.media_readings(area_name, area, _at(20)) == {
            TV: None
        }

    def test_a_neighbours_player_by_itself_isnt_activity(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.areas[area_name]
        _set(hass, TV, "playing", T0)
        media = coordinator.room_trackers.media_readings(area_name, area, _at(1))
        assert raw_activity(area, media) is False
        _set(hass, PIR, "on", _at(2))
        _ = coordinator.room_trackers.media_readings(area_name, area, _at(2))
        _set(hass, PIR, "off", _at(3))
        media = coordinator.room_trackers.media_readings(area_name, area, _at(4))
        assert raw_activity(area, media) is True

    def test_decay_areas_dont_switch_on_for_it_either(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """At a prior of 40% the default media weight crosses a 50% threshold."""
        area = coordinator.areas[area_name]
        speaker = area.entities.entities[TV]
        _set(hass, TV, "playing", T0)
        assert area.presence_probability(prior=0.4) > 0.5
        self._tick(coordinator, area_name, T0)
        assert area.presence_probability(prior=0.4) == pytest.approx(0.4)
        # Nor for its fade once it goes off.
        _set(hass, TV, "off", _at(5))
        speaker.decay.start_decay()
        self._tick(coordinator, area_name, _at(5))
        assert area.presence_probability(prior=0.4) == pytest.approx(0.4)
        # Someone seen: it adds what it always did.
        _set(hass, PIR, "on", _at(6))
        _set(hass, TV, "playing", _at(6))
        self._tick(coordinator, area_name, _at(6))
        _set(hass, PIR, "off", _at(7))
        self._tick(coordinator, area_name, _at(7))
        assert area.presence_probability(prior=0.4) > 0.5


class TestRestart:
    """A restart or a reload mid-film; the player and its room come back."""

    @staticmethod
    def _run(
        coordinator: AreaOccupancyCoordinator, name: str, start: float, end: float
    ) -> bool:
        """Tick every 10 s, as live, and say what was decided last."""
        area = coordinator.areas[name]
        occupied = False
        for tick in range(round(start * 6), round(end * 6)):
            now = _at(tick / 6)
            with patch.object(dt_util, "utcnow", return_value=now):
                TestLive._tick(coordinator, name, now)
                occupied = coordinator.room_trackers.decide_occupied(
                    name, area, area.probability()
                )
        return occupied

    @staticmethod
    async def _restart(coordinator: AreaOccupancyCoordinator) -> None:
        """Save as at a stop, forget everything, and load it again."""
        saved: dict[str, object] = {}

        async def _keep(data: object) -> None:
            saved["data"] = json.loads(json.dumps(data))

        store = coordinator.room_trackers.store
        coordinator.room_trackers.saved_at = None
        with patch.object(store, "async_save", _keep):
            await coordinator.room_trackers.async_save()
        coordinator.room_trackers.trackers.clear()
        coordinator.room_trackers.media_support.clear()
        coordinator.room_trackers.latch.clear()
        coordinator.door_holds.holds.clear()
        with patch.object(store, "async_load", return_value=saved["data"]):
            await coordinator.room_trackers.async_restore()

    async def _film(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        name: str,
        *,
        hold: bool,
        engaged: bool,
    ) -> None:
        """An hour of film: someone came in, sat down and hasn't moved."""
        coordinator.areas[name].config.closed_door_hold = hold
        if not hold:
            del coordinator.areas[name].entities._entities[DOOR]
        self._run(coordinator, name, 0, 1)
        _set(hass, PIR, "on", _at(1))
        _set(hass, TV, "playing", _at(1.5))
        self._run(coordinator, name, 1, 2)
        _set(hass, PIR, "off", _at(2))
        coordinator.room_trackers.trackers[name].state.engaged = engaged
        self._run(coordinator, name, 2, 60)
        assert coordinator.room_trackers.trackers[name].probability > 0.9
        assert coordinator.room_trackers.silent_media(name) == set()

    @pytest.mark.parametrize("hold", [True, False])
    @pytest.mark.parametrize("reload", [True, False])
    async def test_a_film_goes_on(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        hold: bool,
        reload: bool,
    ) -> None:
        await self._film(hass, coordinator, area_name, hold=hold, engaged=True)
        await self._restart(coordinator)
        if not reload:
            # Two minutes down, and the devices take a while to come back.
            for entity_id in (PIR, TV):
                _set(hass, entity_id, "unavailable", _at(62))
            self._run(coordinator, area_name, 62, 62.5)
            _set(hass, PIR, "off", _at(62.5))
            self._run(coordinator, area_name, 62.5, 63)
            _set(hass, TV, "playing", _at(63))
        assert self._run(coordinator, area_name, 63, 240)
        assert coordinator.room_trackers.trackers[area_name].probability > 0.9

    async def test_it_goes_on_counting_in_an_area_on_decay(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        await self._film(hass, coordinator, area_name, hold=False, engaged=False)
        area = coordinator.areas[area_name]
        assert area.room_tracker() is None
        coordinator.room_trackers.latch[area_name] = True
        before = area.presence_probability(prior=0.4)
        await self._restart(coordinator)
        TestLive._tick(coordinator, area_name, _at(61))
        assert area.presence_probability(prior=0.4) == pytest.approx(before)
        assert before > 0.5

    @pytest.mark.parametrize("engaged", [True, False])
    @pytest.mark.parametrize("on_before", [True, False])
    async def test_an_empty_room_stays_empty(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        engaged: bool,
        on_before: bool,
    ) -> None:
        self._run(coordinator, area_name, 0, 60)
        coordinator.room_trackers.trackers[area_name].state.engaged = engaged
        if on_before:
            _set(hass, TV, "playing", _at(60))
        self._run(coordinator, area_name, 60, 70)
        await self._restart(coordinator)
        _set(hass, TV, "playing", _at(72))
        assert not self._run(coordinator, area_name, 72, 120)
        assert coordinator.room_trackers.silent_media(area_name) == {TV}
        tracker = coordinator.room_trackers.trackers[area_name]
        assert tracker.probability < rt_thresholds.CLEAR_DEFAULT

    async def test_an_old_belief_isnt_trusted(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """Down for hours: whoever was there may have gone long ago."""
        await self._film(hass, coordinator, area_name, hold=False, engaged=True)
        await self._restart(coordinator)
        _set(hass, TV, "playing", _at(240))
        self._run(coordinator, area_name, 240, 240.5)
        assert coordinator.room_trackers.silent_media(area_name) == {TV}
        assert not self._run(coordinator, area_name, 240.5, 360)

    async def test_a_player_that_didnt_count_doesnt_start_to(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """A speaker paused for an hour, someone walks in, then a restart.

        It comes back paused as of the restart, which is not a fresh pause.
        """
        coordinator.areas[area_name].config.closed_door_hold = False
        _set(hass, TV, "paused", T0)
        self._run(coordinator, area_name, 0, 60)
        _set(hass, PIR, "on", _at(60))
        self._run(coordinator, area_name, 60, 61)
        coordinator.room_trackers.trackers[area_name].state.engaged = True
        _set(hass, PIR, "off", _at(61))
        assert self._run(coordinator, area_name, 61, 62)
        assert coordinator.room_trackers.silent_media(area_name) == {TV}
        await self._restart(coordinator)
        _set(hass, TV, "paused", _at(64))
        self._run(coordinator, area_name, 64, 65)
        assert coordinator.room_trackers.silent_media(area_name) == {TV}


def test_the_last_look_skips_what_was_not_seen() -> None:
    history = rt_history.History()
    assert history.last_look(2) is None
    history.append(0b01, T0, count=3, readability=0b101)
    history.append(-1, T0, count=4)
    assert history.last_look(2) == (T0 + timedelta(seconds=20), [True, False])
    only_breaks = rt_history.History()
    only_breaks.append(-1, T0, count=4)
    assert only_breaks.last_look(2) is None


async def test_backfill_and_live_ticks_agree(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, area_name: str
) -> None:
    """The same recorded day, ticked live and read back from the recorder."""
    minutes = 300
    motion = _spans(
        (5.2, 5.9), (8.1, 8.14), (90.3, 90.9), (200.0, 200.5), (230.02, 230.3)
    )
    # Opened and shut within a step, before anyone moves behind it again.
    door = _spans((200.42, 200.48), (260.0, 260.05))

    def speaker(minute: float) -> str:
        if minute < 2.25 or 60 <= minute < 60.25 or 150 <= minute < 170:
            return "off"  # on before anyone is seen, then a next-episode gap
        if minute >= 195:  # behind the shut door, then after it has opened
            return "playing" if 225 <= minute < 226 or minute >= 255 else "off"
        return "paused" if 100 <= minute < 140 else "playing"

    states: dict[str, list[tuple[datetime, object]]] = {
        PIR: _changes(lambda m: "on" if motion(m) else "off", minutes),
        TV: _changes(speaker, minutes),
        DOOR: _changes(lambda m: "on" if door(m) else "off", minutes),
    }
    tick, looks = T0, set()
    while tick <= _at(minutes):
        looks.add(tick)
        tick += timedelta(seconds=rt_model.STEP_SECONDS)
    looks |= {at for at, _ in (*states[PIR], *states[DOOR])}
    area = coordinator.areas[area_name]
    for now in sorted(looks):
        for entity_id, changes in states.items():
            at, value = [c for c in changes if c[0] <= now][-1]
            _set(hass, entity_id, str(value), at)
        coordinator.room_trackers.observe(area_name, area, now)
    live = coordinator.room_trackers.trackers.pop(area_name)

    recorded = {
        entity_id: [
            State(entity_id, str(value), last_changed=at, last_updated=at)
            for at, value in changes
        ]
        for entity_id, changes in states.items()
    }

    class _Instance:
        async def async_add_executor_job(self, job: Callable[[], object]) -> object:
            return job()

    async def _inline(fn: Callable[..., object], *args: object) -> object:
        return fn(*args)

    async def _no_save() -> None:
        return None

    with (
        patch(
            "homeassistant.components.recorder.history.get_significant_states",
            return_value=recorded,
        ),
        patch("homeassistant.helpers.recorder.get_instance", return_value=_Instance()),
        patch.object(dt_util, "utcnow", return_value=_at(minutes)),
        patch.object(hass, "async_add_executor_job", _inline),
        patch.object(coordinator.room_trackers, "async_save", _no_save),
    ):
        result = await async_backfill_room_tracker(
            coordinator, area_name, minutes / 1440
        )
    assert result["backfilled"] is True
    rebuilt = coordinator.room_trackers.trackers[area_name]
    assert rebuilt.state.history.start == live.state.history.start
    ours, theirs = (t.state.history.steps(2, None, None) for t in (live, rebuilt))
    assert np.array_equal(ours.on, theirs.on)
    assert np.array_equal(ours.readable, theirs.readable)
    # And the day exercised each case: counted, silent, and off.
    media = live.state.channels.index(TV)
    assert ours.on[media].any()
    step = 60 / rt_model.STEP_SECONDS
    assert not ours.on[media, int(225 * step) + 1 : int(226 * step) - 1].any()
    assert ours.on[media, int(256 * step) :].all()  # moved behind it at 230
    assert not ours.readable[media].all()


def _random_changes[T](
    rng: random.Random, states: list[T], mean_minutes: float, hours: float
) -> list[tuple[datetime, T]]:
    """A sensor's states at random whole seconds, off the 10 s ticks."""
    changes: list[tuple[datetime, T]] = []
    at = 0.0
    while at < hours * 3600:
        changes.append((T0 + timedelta(seconds=at), rng.choice(states)))
        at += max(1, round(rng.expovariate(1 / (mean_minutes * 60))))
    return changes


@pytest.mark.parametrize("seed", range(12))
def test_history_counts_players_as_live_ticks_do(seed: int) -> None:
    """The recorder seed looks only at changes; live looks every tick (#1201)."""
    rng = random.Random(seed)
    hours = 24.0
    motion = {
        f"binary_sensor.m{n}": Series[bool | None].from_changes(
            _random_changes(rng, [True, False, False, None], 25, hours)
        )
        for n in range(2)
    }
    doors = [
        Series[str].from_changes(_random_changes(rng, ["on", "off", "off"], 90, hours))
    ]
    players = {
        f"media_player.p{n}": Series[PlayerLook].from_changes(
            (at, PlayerLook(on=on, paused=paused, changed=at))
            for at, (on, paused) in _random_changes(
                rng, [(True, False), (True, True), (False, False)], 20, hours
            )
        )
        for n in range(2)
    }
    limit = rng.choice([0.0, 3600.0])
    end = T0 + timedelta(hours=hours)
    counted = media_counts(
        RoomMedia(motion=motion, doors=doors, limit=limit, players=players),
        end,
    )

    # Live: every tick, and every change as it happens.
    support = MediaSupport()
    ticks = {T0 + timedelta(seconds=s) for s in range(0, int(hours * 3600), 10)}
    changes = {
        at for one in (*motion.values(), *doors, *players.values()) for at in one.times
    }
    wrong = 0
    looks = sorted(at for at in ticks | changes if at < end)
    for at in looks:
        live = support.observe(
            at,
            {e: one.at(at) for e, one in motion.items()},
            {e: one.at(at) or OFF for e, one in players.items()},
            WayIn(read_doors([doors[0].at(at) or "unknown"]), limit),
        )
        for player, says in live.items():
            then = any(start <= at < until for start, until in counted[player])
            wrong += then is not (says is True)

    assert any(counted.values())
    # Live reads a pause or a dead sensor running out up to a tick late.
    assert wrong / (len(looks) * len(players)) < 0.005


@pytest.mark.parametrize(
    "motion",
    [
        # Readable until a quarter of an hour in.
        Series(times=[_at(0), _at(15)], values=[False, None]),
        # Never recorded at all.
        Series[bool | None](),
    ],
)
def test_history_counts_a_player_once_the_sensors_have_dropped_out(
    motion: Series[bool | None],
) -> None:
    """Nothing else changes when they have been unreadable for too long."""
    counted = media_counts(
        RoomMedia(
            motion={PIR: motion},
            players={TV: Series(times=[_at(0)], values=[_playing(0)])},
        ),
        _at(60),
    )
    out = motion.times[-1] if motion.times else _at(0)
    [(start, end)] = counted[TV]
    assert end == _at(60)
    assert abs(start - (out + timedelta(seconds=rt.DROPPED_SECONDS))) < timedelta(
        seconds=1
    )


def test_live_learning_leaves_out_a_tv_on_by_itself(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Its label, and so everything learned live, follows the media rule (#1201)."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.areas[area_name]
    entities = area.entities.entities.values()
    now = dt_util.utcnow()
    tv = next(e for e in entities if e.type.input_type is InputType.MEDIA)
    others = [e for e in entities if e is not tv]

    def label(says: bool | None) -> bool:
        with (
            patch.object(type(tv), "evidence", property(lambda self: self is tv)),
            patch.object(
                coordinator.room_trackers,
                "media_readings",
                return_value={tv.entity_id: says},
            ),
        ):
            return coordinator.ground_truth.label(area_name, area, now)

    assert others
    assert label(True) is True
    assert label(None) is False
