"""The room tracker in the engine: what changes for an area once engaged (#743)."""

# ruff: noqa: SLF001

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from custom_components.area_occupancy.const import ROOM_TRACKER_CLEAR_DEFAULT
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.data.purpose import AreaPurpose
from custom_components.area_occupancy.tracker import (
    fit as rt_fit,
    history as rt_history,
    model as rt_model,
    room_tracker as rt,
    thresholds as rt_thresholds,
)
from custom_components.area_occupancy.tracker.door_hold import DoorHold, DoorHoldState
from custom_components.area_occupancy.tracker.model import (
    GROUP_BATHROOM,
    GROUP_OTHER,
    GROUP_PASSAGEWAY,
    GROUP_SLEEPING,
)
from custom_components.area_occupancy.utils import clamp_probability, logit, sigmoid
from homeassistant.helpers.json import json_bytes
from homeassistant.util import dt as dt_util

T0 = datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)


def _engage(
    coordinator: AreaOccupancyCoordinator, area_name: str, probability: float
) -> rt.RoomTracker:
    """Give the area an engaged tracker whose belief says ``probability``."""
    area = coordinator.get_area(area_name)
    channels, kinds, group = coordinator.room_trackers.inputs(area_name, area)
    tracker = rt.RoomTracker()
    tracker.configure(channels, kinds, group)
    tracker.state.engaged = True
    tracker.state.reason = ""
    tracker._belief = [probability, 0.0, 1.0 - probability, 0.0]
    coordinator.room_trackers.trackers[area_name] = tracker
    return tracker


@pytest.fixture
def area_name(coordinator: AreaOccupancyCoordinator) -> str:
    return coordinator.get_area_names()[0]


class TestPresence:
    def test_an_engaged_tracker_stands_in_for_motion_and_the_prior(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # The area's only presence sensor is its motion sensor, a tracker
        # channel, so nothing else adds: presence is the tracker's belief.
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.83)
        assert area.presence_probability() == pytest.approx(clamp_probability(0.83))

    @staticmethod
    def _sleep_reading(
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        *,
        on: bool = False,
        hour: int = 15,
        away: bool = False,
        say_asleep: bool | None = False,
        window: tuple[str, str] = ("23:00:00", "07:00:00"),
    ) -> float:
        """The area's presence with a sleep sensor that is on, or off and fading."""
        area = coordinator.get_area(area_name)
        sleep = Mock(
            evidence=on,
            is_stuck=False,
            decay=Mock(is_decaying=not on),
            decay_factor=1.0 if on else 0.65,
            weight=0.9,
            effective_weight=0.9,
            prob_given_true=0.95,
            device_id=None,
        )
        sleep.type.input_type = InputType.SLEEP
        sleep.type.strength_multiplier = 3.0
        now = datetime(2026, 11, 20, hour, tzinfo=dt_util.get_default_time_zone())
        area.people_say_asleep = (
            None if say_asleep is None else Mock(return_value=say_asleep)
        )
        with (
            patch.dict(area.entities.entities, {"binary_sensor.asleep": sleep}),
            patch.object(
                coordinator,
                "integration_config",
                Mock(sleep_start=window[0], sleep_end=window[1]),
            ),
            patch.object(coordinator.household, "away", return_value=away),
            patch.object(dt_util, "utcnow", return_value=dt_util.as_utc(now)),
        ):
            return area.presence_probability(prior=0.3)

    @pytest.mark.parametrize(
        ("case", "counts"),
        [
            ({"hour": 2}, True),  # a sleeper's sensor dropping out
            ({"hour": 2, "away": True}, False),
            ({}, False),  # up from a nap
            ({"say_asleep": None}, False),  # the sleep sensor is gone
            ({"away": True}, False),
            ({"hour": 7, "say_asleep": True}, True),  # lying in, too still
            ({"hour": 7, "say_asleep": True, "away": True}, False),
            ({"window": ("00:00:00", "00:00:00")}, True),  # no window set
        ],
    )
    def test_when_a_fading_sleep_sensor_counts(
        self,
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        case: dict[str, Any],
        counts: bool,
    ) -> None:
        """#1135: only while someone may be asleep, and never while away."""
        _engage(coordinator, area_name, 0.02)
        presence = self._sleep_reading(coordinator, area_name, **case)
        # hold = 2 * (logit(threshold) - logit(0.3)), faded to 0.65 at weight 0.9
        threshold = coordinator.get_area(area_name).config.threshold
        faded = 0.9 * 0.65 * 2 * (logit(threshold) - logit(0.3))
        expected = sigmoid(logit(0.02) + (faded if counts else 0.0))
        assert presence == pytest.approx(expected)

    def test_a_sleep_sensor_that_is_on_always_counts(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        _engage(coordinator, area_name, 0.02)
        for away in (False, True):
            assert self._sleep_reading(coordinator, area_name, on=True, away=away) > 0.7

    def test_a_fading_sleep_sensor_counts_as_before_on_decay(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        _engage(coordinator, area_name, 0.02).state.engaged = False
        assert self._sleep_reading(coordinator, area_name) > 0.31

    def test_a_tracker_that_is_not_engaged_changes_nothing(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        before = area.presence_probability()
        tracker = _engage(coordinator, area_name, 0.83)
        tracker.state.engaged = False
        assert area.presence_probability() == pytest.approx(before)

    def test_decay_turned_off_keeps_the_old_engine(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.83)
        with patch.object(area.config.decay, "enabled", False):
            assert area.room_tracker() is None


class TestDecision:
    @pytest.mark.parametrize(
        ("probability", "latched", "occupied"),
        [
            pytest.param(0.029, True, False, id="below-clear"),
            pytest.param(0.03, True, True, id="at-clear-held"),
            pytest.param(0.03, False, False, id="at-clear-vacant"),
        ],
    )
    def test_area_occupied_respects_the_clear_boundary(
        self,
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        probability: float,
        latched: bool,
        occupied: bool,
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.5)
        coordinator.room_trackers.latch[area_name] = latched

        with patch.object(type(area), "probability", return_value=probability):
            assert area.occupied() is occupied
        assert (
            coordinator.room_trackers.decide_occupied(area_name, area, probability)
            is occupied
        )

    def test_an_engaged_area_holds_until_the_clear_level(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.5)
        on = area.threshold()
        decide = coordinator.room_trackers.decide_occupied
        assert decide(area_name, area, on)
        assert decide(area_name, area, ROOM_TRACKER_CLEAR_DEFAULT + 0.01)
        assert not decide(area_name, area, ROOM_TRACKER_CLEAR_DEFAULT - 0.01)
        # Cleared: it takes the threshold again to switch on.
        assert not decide(area_name, area, on - 0.01)

    def test_an_area_clears_at_its_trackers_own_level(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # A room that settles above 3% clears a little above that (#1124).
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.5)
        coordinator.room_trackers.latch[area_name] = True
        with patch.object(rt.RoomTracker, "clear_level", 0.08):
            assert coordinator.room_trackers.clear_threshold(area_name) == 0.08
            assert coordinator.room_trackers.decide_occupied(area_name, area, 0.081)
            assert not coordinator.room_trackers.decide_occupied(area_name, area, 0.079)

    def test_live_and_the_stuck_on_check_clear_at_the_same_level(self) -> None:
        # The stuck-on check replays the decision as it runs live.
        assert rt_thresholds.CLEAR_DEFAULT == ROOM_TRACKER_CLEAR_DEFAULT

    def test_a_decay_area_keeps_the_single_threshold(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        decide = coordinator.room_trackers.decide_occupied
        assert decide(area_name, area, area.threshold())
        assert not decide(area_name, area, area.threshold() - 0.01)


class TestDoorHold:
    """A confirmed hold floors a tracker area too (#866).

    The tracker only hears a door when it opens. Once it has wrongly decided
    the room emptied, someone keeping still behind the shut door can't
    bring it back, so a hold confirmed by motion behind the shut door must
    not step aside for it. A hold armed only by someone coming through the
    door does: that is also someone shutting it on their way out.
    """

    @staticmethod
    def _held(
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        *,
        confirmed: bool = True,
    ) -> None:
        coordinator.door_holds.holds[area_name] = DoorHold(
            DoorHoldState(
                held_from=dt_util.utcnow(), doors_open=False, confirmed=confirmed
            )
        )

    def test_an_unconfirmed_hold_leaves_the_tracker_alone(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.01)
        self._held(coordinator, area_name, confirmed=False)
        with patch.object(area.config, "closed_door_hold", True):
            assert area._apply_door_hold(0.01) == 0.01

    def test_a_held_tracker_area_is_floored_and_occupied(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.01)
        assert area.room_tracker() is not None
        self._held(coordinator, area_name)
        with patch.object(area.config, "closed_door_hold", True):
            floored = area._apply_door_hold(0.01)
            assert floored >= 0.75
            with patch.object(type(area), "probability", return_value=floored):
                assert area.occupied()
        coordinator.room_trackers.latch[area_name] = False
        assert coordinator.room_trackers.decide_occupied(area_name, area, floored)

    def test_the_floor_clears_a_learned_switch_on_level(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # A learned level above both the slider and the 75% floor.
        area = coordinator.get_area(area_name)
        tracker = _engage(coordinator, area_name, 0.01)
        tracker.state.learned_on = 0.85
        self._held(coordinator, area_name)
        with (
            patch.object(area.config, "closed_door_hold", True),
            patch.object(area.config, "threshold", 0.8),
        ):
            floored = area._apply_door_hold(0.01)
        assert floored > coordinator.room_trackers.on_threshold(area_name, area) == 0.85
        assert coordinator.room_trackers.decide_occupied(area_name, area, floored)

    def test_the_hold_fades_towards_the_prior_in_force(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """With the house away, the hold heads for the away prior (#890)."""
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.01)
        self._held(coordinator, area_name)
        hold = coordinator.door_holds.holds[area_name]
        biases: list[float] = []

        def _floor(_now: Any, *, bias: float, **_kw: Any) -> float | None:
            biases.append(bias)
            return None

        with (
            patch.object(area.config, "closed_door_hold", True),
            patch.object(type(area), "area_prior", return_value=0.02),
            patch.object(hold, "floor_logit", side_effect=_floor),
        ):
            _ = area._apply_door_hold(0.01)
        assert biases == [pytest.approx(logit(0.02))]

    def test_no_hold_leaves_the_tracker_alone(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.2)
        coordinator.door_holds.holds.pop(area_name, None)
        with patch.object(area.config, "closed_door_hold", True):
            assert area._apply_door_hold(0.2) == 0.2


class TestFeeding:
    def test_presence_like_motion_is_a_presence_channel(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        channels, kinds, _ = coordinator.room_trackers.inputs(area_name, area)
        motion = [
            c for c, k in zip(channels, kinds, strict=True) if k != rt_model.KIND_MEDIA
        ]
        assert motion
        assert all(
            k == rt_model.KIND_PIR
            for c, k in zip(channels, kinds, strict=True)
            if c in motion
        )
        # The kind comes from the device (tracker.sensor_kind), not behaviour.
        for entity_id in motion:
            coordinator.ground_truth.sensor_kinds[entity_id] = (
                rt_model.KIND_PRESENCE,
                "test",
            )
        channels, kinds, _ = coordinator.room_trackers.inputs(area_name, area)
        assert all(
            k == rt_model.KIND_PRESENCE
            for c, k in zip(channels, kinds, strict=True)
            if c in motion
        )

    def test_each_tick_is_a_step(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        entity_class = type(next(iter(area.entities.entities.values())))
        with patch.object(entity_class, "state", "off"):  # readable motion
            for i in range(3):
                coordinator.room_trackers.observe(
                    area_name, area, T0 + timedelta(seconds=i * rt_model.STEP_SECONDS)
                )
        assert (
            coordinator.room_trackers.tracker_for(area_name).state.history.length == 3
        )

    def test_motion_that_cannot_be_read_is_not_recorded_as_quiet(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        entity_class = type(next(iter(area.entities.entities.values())))
        with patch.object(entity_class, "state", "off"):
            coordinator.room_trackers.observe(area_name, area, T0)
        with patch.object(entity_class, "state", None):  # unavailable
            coordinator.room_trackers.observe(
                area_name, area, T0 + timedelta(seconds=rt_model.STEP_SECONDS)
            )
        runs = coordinator.room_trackers.tracker_for(area_name).state.history.runs
        assert runs[-1] == [rt_history._BREAK, 1]

    @pytest.mark.parametrize("away", [False, True])
    def test_media_left_playing_while_away_reads_off(
        self, coordinator: AreaOccupancyCoordinator, area_name: str, away: bool
    ) -> None:
        """#831: while the house reads away, a media player is not someone."""
        area = coordinator.get_area(area_name)
        motion, media = list(area.entities.entities)[:2]
        seen: dict[str, bool] = {}

        def _observe(_self: rt.RoomTracker, _now: datetime, **kwargs: object) -> None:
            seen.update(kwargs["channel_on"])  # type: ignore[arg-type]
            seen["masked"] = bool(kwargs["masked"])

        with (
            patch.object(
                coordinator.room_trackers,
                "inputs",
                return_value=(
                    [motion, media],
                    [rt_model.KIND_PIR, rt_model.KIND_MEDIA],
                    "other",
                ),
            ),
            patch(
                "custom_components.area_occupancy.tracker.room_trackers.channel_on",
                return_value=True,
            ),
            patch.object(coordinator.household, "away", return_value=away),
            patch.object(rt.RoomTracker, "observe", _observe),
        ):
            coordinator.room_trackers.observe(area_name, area, T0)
        assert seen[motion] is True  # motion is never gated
        assert seen[media] is (not away)
        assert seen["masked"] is away  # held off: the room isn't seen quiet

    async def test_the_store_is_written_at_most_hourly(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        save = Mock()

        async def _save(data: object) -> None:
            save(data)

        with patch.object(coordinator.room_trackers.store, "async_save", _save):
            await coordinator.room_trackers.async_save()
            await coordinator.room_trackers.async_save()
            assert save.call_count == 1
            coordinator._stop_requested = True  # shutdown always writes
            await coordinator.room_trackers.async_save()
            assert save.call_count == 2


class TestStoreIsJsonSafe:
    """The tracker store must be writable by Home Assistant's JSON (#871).

    The tracker's probability is a numpy float, which JSON takes, but
    comparing it gives a numpy bool, which it refuses: the whole store then
    failed to save, losing the backfill and every fit at the next restart.
    """

    async def test_a_numpy_decision_saves_as_a_plain_bool(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        _engage(coordinator, area_name, 0.2)
        coordinator.room_trackers.latch[area_name] = np.bool_(True)
        saved: list[object] = []

        async def _save(data: object) -> None:
            saved.append(data)

        with patch.object(coordinator.room_trackers.store, "async_save", _save):
            await coordinator.room_trackers.async_save()
        assert (
            type(saved[0][coordinator.get_area(area_name).statistics_key]["occupied"])
            is bool
        )
        json_bytes(saved[0])  # raises on a numpy bool

    def test_the_live_decision_is_a_plain_bool(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.2)
        for probability in (np.float64(0.99), np.float64(0.01)):
            decided = coordinator.room_trackers.decide_occupied(
                area_name, area, probability
            )
            assert type(decided) is bool
            assert type(coordinator.room_trackers.latch[area_name]) is bool

    async def test_a_restored_decision_is_a_plain_bool(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # An older save has no "occupied": the decision is inferred from the
        # tracker's (numpy) probability.
        tracker = _engage(coordinator, area_name, 0.9)
        tracker.state.belief = [np.float64(x) for x in tracker.belief]
        stored = {area_name: tracker.state.to_dict()}
        coordinator.room_trackers.trackers.clear()
        coordinator.room_trackers.latch.clear()
        with (
            patch.object(
                coordinator.room_trackers.store, "async_load", return_value=stored
            ),
        ):
            await coordinator.room_trackers.async_restore()
        assert type(coordinator.room_trackers.latch[area_name]) is bool


class TestReviewFixes:
    async def test_a_malformed_saved_room_does_not_block_other_restores(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        tracker = _engage(coordinator, area_name, 0.2)
        tracker.state.belief = list(tracker.belief)
        saved = {**tracker.state.to_dict(), "occupied": True}
        damaged_name = "Damaged room"
        removed_name = "Removed room"
        coordinator.room_trackers.trackers.clear()
        coordinator.room_trackers.latch.clear()

        with (
            patch.object(
                coordinator.room_trackers.store,
                "async_load",
                return_value={damaged_name: [], removed_name: saved, area_name: saved},
            ),
            patch.dict(
                coordinator.areas, {damaged_name: coordinator.get_area(area_name)}
            ),
        ):
            await coordinator.room_trackers.async_restore()

        assert coordinator.room_trackers.tracker_for(damaged_name) is None
        assert coordinator.room_trackers.tracker_for(removed_name) is None
        restored = coordinator.room_trackers.tracker_for(area_name)
        assert restored is not None
        assert restored.engaged
        assert restored.probability == pytest.approx(0.2)
        assert coordinator.room_trackers.occupied_latch(area_name)

    async def test_a_source_rename_persists_the_same_tracker_history(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        tracker = _engage(coordinator, area_name, 0.9)
        old, *other_channels = tracker.state.channels
        new = f"{old}_renamed"
        tracker.observe(
            T0,
            channel_on={old: True},
            doors_open=False,
            neighbour_present={},
            night=False,
        )
        assert tracker.state.history.length == 1
        history = tracker.state.history.to_dict()
        coordinator.room_trackers.saved_at = dt_util.utcnow()

        with (
            patch.object(
                coordinator.sensor_statistics, "async_rename_entity", AsyncMock()
            ),
            patch.object(coordinator.source_entities, "rewrite_config"),
            patch.object(
                coordinator,
                "async_save_stores",
                side_effect=coordinator.room_trackers.async_save,
            ),
            patch.object(coordinator.room_trackers.store, "async_save") as save,
        ):
            await coordinator.source_entities.async_rename(old, new)

        save.assert_awaited_once()
        saved = save.call_args.args[0][coordinator.get_area(area_name).statistics_key]
        assert saved["channels"] == [new, *other_channels]
        assert saved["history"] == history
        channels, kinds, group = coordinator.room_trackers.inputs(area_name, area)
        tracker.configure(channels, kinds, group)
        assert tracker.engaged
        assert tracker.state.history.to_dict() == history

    def test_decay_turned_off_keeps_the_single_threshold(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # Engaged but not in use (decay off): no hold at the clear level.
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.5)
        decide = coordinator.room_trackers.decide_occupied
        with patch.object(area.config.decay, "enabled", False):
            assert decide(area_name, area, area.threshold())
            assert not decide(area_name, area, ROOM_TRACKER_CLEAR_DEFAULT + 0.01)

    def test_a_learning_reset_forgets_the_tracker(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        _engage(coordinator, area_name, 0.9)
        coordinator.room_trackers.decide_occupied(area_name, area, 0.9)
        coordinator.room_trackers.saved_at = T0
        coordinator.room_trackers.forget(area_name)
        assert coordinator.room_trackers.tracker_for(area_name) is None
        assert coordinator.room_trackers.occupied_latch(area_name) is False
        # The next save isn't held back by the hourly limit.
        assert coordinator.room_trackers.saved_at is None

    async def test_a_restart_keeps_a_held_room_occupied(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # Belief between the clear and switch-on levels: still held.
        tracker = _engage(coordinator, area_name, 0.2)
        tracker.state.belief = list(tracker._belief)
        stored = {area_name: tracker.state.to_dict()}
        coordinator.room_trackers.trackers.clear()
        coordinator.room_trackers.latch.clear()
        with (
            patch.object(
                coordinator.room_trackers.store, "async_load", return_value=stored
            ),
        ):
            await coordinator.room_trackers.async_restore()
        assert coordinator.room_trackers.occupied_latch(area_name) is True

    async def test_the_refresh_steps_the_tracker_before_reading_it(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # An arrival must count on the refresh it triggers: update() steps
        # every tracker before it reads any area's probability.
        order: list[str] = []
        area = coordinator.get_area(area_name)
        real_probability = type(area).probability

        def read(self_area: object) -> float:
            order.append("read")
            return real_probability(self_area)

        with (
            patch.object(
                coordinator.room_trackers,
                "observe",
                side_effect=lambda *a: order.append("observe"),
            ),
            patch.object(type(area), "probability", read),
        ):
            await coordinator.update()
        assert "observe" in order
        assert "read" in order
        assert order.index("read") > max(
            i for i, what in enumerate(order) if what == "observe"
        )

    def test_a_paused_player_is_on_when_paused_is_active(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        from custom_components.area_occupancy.tracker.readings import channel_on  # noqa: PLC0415

        # A real entity: the configured active states decide, not a flag.
        entity = next(iter(coordinator.get_area(area_name).entities.entities.values()))
        entity_class = type(entity)
        with (
            patch.object(entity_class, "state", "paused"),
            patch.object(entity.type, "active_states", ["playing", "paused"]),
        ):
            assert channel_on(entity) is True
        with (
            patch.object(entity_class, "state", "paused"),
            patch.object(entity.type, "active_states", ["playing"]),
        ):
            assert channel_on(entity) is False
        with (
            patch.object(entity_class, "state", "playing"),
            patch.object(entity.type, "active_states", ["playing"]),
            patch.object(entity_class, "is_stuck", True),
        ):
            assert channel_on(entity) is False

    def test_a_zero_weight_sensor_is_not_a_channel(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        area = coordinator.get_area(area_name)
        channels, _, _ = coordinator.room_trackers.inputs(area_name, area)
        assert channels
        target = channels[0]
        entity = area.entities.entities[target]
        with patch.object(type(entity), "weight", 0.0):
            silenced, _, _ = coordinator.room_trackers.inputs(area_name, area)
        assert target not in silenced

    async def test_a_restart_restores_the_saved_decision(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # Belief 0.2 is above the clear level, but the room was never held:
        # the saved decision says vacant, and restore must not guess.
        tracker = _engage(coordinator, area_name, 0.2)
        tracker.state.belief = list(tracker._belief)
        stored = {area_name: {**tracker.state.to_dict(), "occupied": False}}
        coordinator.room_trackers.trackers.clear()
        coordinator.room_trackers.latch.clear()
        with (
            patch.object(
                coordinator.room_trackers.store, "async_load", return_value=stored
            ),
        ):
            await coordinator.room_trackers.async_restore()
        assert coordinator.room_trackers.occupied_latch(area_name) is False

    async def test_the_latch_is_saved_with_the_trackers(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        _engage(coordinator, area_name, 0.9)
        coordinator.room_trackers.latch[area_name] = True
        saved: list[dict] = []

        async def _save(data: dict) -> None:
            saved.append(data)

        with patch.object(coordinator.room_trackers.store, "async_save", _save):
            await coordinator.room_trackers.async_save()
        assert (
            saved[0][coordinator.get_area(area_name).statistics_key]["occupied"] is True
        )

    async def test_any_failed_fit_waits_a_day(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        tracker = _engage(coordinator, area_name, 0.9)
        tracker.state.history.append(0, T0, count=6)  # something to fit
        tasks: list = []

        def _capture(coro, _name):
            tasks.append(coro)
            return Mock()

        with (
            patch.object(coordinator.hass, "async_create_background_task", _capture),
            patch(
                "custom_components.area_occupancy.tracker.room_trackers.run_adapt",
                side_effect=RuntimeError("boom"),
            ),
        ):
            coordinator.room_trackers.maybe_adapt(area_name, tracker, T0)
            await tasks[0]
        assert tracker.state.fitted_at is not None
        assert coordinator.room_trackers.adapting is False

    async def test_a_failed_fit_from_before_a_kind_change_doesnt_wait(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """A kind changed while the fit ran: the room wants a new fit now."""
        tracker = _engage(coordinator, area_name, 0.9)
        tracker.state.history.append(0, T0, count=6)
        tasks: list = []

        def _capture(coro, _name):
            tasks.append(coro)
            return Mock()

        with (
            patch.object(coordinator.hass, "async_create_background_task", _capture),
            patch(
                "custom_components.area_occupancy.tracker.room_trackers.run_adapt",
                side_effect=RuntimeError("boom"),
            ),
        ):
            coordinator.room_trackers.maybe_adapt(area_name, tracker, T0)
            # A channel's kind changes while the fit runs, as when a related
            # device's entities change: the next tick reconfigures the
            # tracker, which clears the fit.
            old = tracker.state.kinds[0]
            new = (
                rt_model.KIND_PRESENCE
                if old == rt_model.KIND_PIR
                else rt_model.KIND_PIR
            )
            coordinator.ground_truth.sensor_kind = Mock(return_value=(new, "test"))
            coordinator.room_trackers.observe(
                area_name,
                coordinator.get_area(area_name),
                T0 + timedelta(seconds=rt_model.STEP_SECONDS),
            )
            assert tracker.state.kinds[0] == new
            assert tracker.state.fitted_at is None
            await tasks[0]
        assert tracker.state.fitted_at is None
        assert coordinator.room_trackers.adapting is False

    def test_channels_keep_the_trackers_order(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        # A renamed sensor keeps its column (and the room its history),
        # even when the new name sorts differently.
        area = coordinator.get_area(area_name)
        channels, kinds, group = coordinator.room_trackers.inputs(area_name, area)
        tracker = rt.RoomTracker()
        tracker.configure(list(reversed(channels)), list(reversed(kinds)), group)
        coordinator.room_trackers.trackers[area_name] = tracker
        ordered, _, _ = coordinator.room_trackers.inputs(area_name, area)
        assert ordered == list(reversed(channels))


class TestNoFitOnAnEmptyHistory:
    """A tracker with nothing recorded isn't fitted, or marked fitted (#882)."""

    def test_run_adapt_on_an_empty_history_returns_no_fit(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure(
            ["binary_sensor.pir"], [rt_model.KIND_PIR], rt_model.GROUP_OTHER
        )
        result = rt_fit.run_adapt(tracker.snapshot(), None, None)
        assert result.params is None
        assert not result.engaged

    async def test_the_coordinator_leaves_fitted_at_unset(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        tracker = rt.RoomTracker()
        tracker.configure(
            ["binary_sensor.pir"], [rt_model.KIND_PIR], rt_model.GROUP_OTHER
        )
        coordinator.room_trackers.trackers[area_name] = tracker
        with patch.object(
            coordinator.hass, "async_create_background_task"
        ) as start_fit:
            coordinator.room_trackers.maybe_adapt(area_name, tracker, T0)
        start_fit.assert_not_called()
        assert tracker.state.fitted_at is None
        assert coordinator.room_trackers.adapting is False


async def test_the_decay_tick_is_scheduled_on_the_clock(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """The next tick is the next 10 s point, not now + 10 s (#879)."""
    coordinator._global_decay_timer = None
    late = datetime(2026, 11, 20, 12, 0, 3, 700000, tzinfo=UTC)
    with (
        patch(
            "custom_components.area_occupancy.coordinator.dt_util.utcnow",
            return_value=late,
        ),
        patch(
            "custom_components.area_occupancy.coordinator.async_track_point_in_time"
        ) as track,
    ):
        coordinator._start_decay_timer()
    assert track.call_args.args[2] == datetime(2026, 11, 20, 12, 0, 10, tzinfo=UTC)


@pytest.mark.parametrize(
    ("purpose", "group"),
    [
        (AreaPurpose.SLEEPING, GROUP_SLEEPING),
        (AreaPurpose.PASSAGEWAY, GROUP_PASSAGEWAY),
        (AreaPurpose.BATHROOM, GROUP_BATHROOM),
        (AreaPurpose.SOCIAL, GROUP_OTHER),
    ],
)
def test_the_tracker_starts_from_its_purposes_group(
    coordinator: AreaOccupancyCoordinator, purpose: AreaPurpose, group: str
) -> None:
    """Bedrooms, halls and bathrooms start from their own shipped defaults."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    area.config.purpose = purpose
    assert coordinator.room_trackers.inputs(area.area_name, area)[2] == group
