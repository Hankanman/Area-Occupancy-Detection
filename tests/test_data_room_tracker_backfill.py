"""Tests for rebuilding a room tracker's history from the recorder (#743)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
import voluptuous as vol

from custom_components.area_occupancy.area import Area
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.service import (
    BACKFILL_ROOM_TRACKER_SCHEMA,
    _backfill_room_tracker,
)
from custom_components.area_occupancy.tracker import (
    history as rt_history,
    model as rt_model,
    room_tracker as rt,
)
from custom_components.area_occupancy.tracker.backfill import (
    HouseAway,
    RoomInputs,
    Series,
    replay,
)
from custom_components.area_occupancy.tracker.readings import read_doors
from custom_components.area_occupancy.tracker.recorder_backfill import (
    async_backfill_room_tracker,
)
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant, ServiceCall, State
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers.json import json_bytes
from homeassistant.util import dt as dt_util

from .loaded import load
from .test_data_room_tracker import adapt

T0 = datetime(2026, 11, 20, 12, 0, 3, tzinfo=UTC)
STEP = timedelta(seconds=rt_model.STEP_SECONDS)
PIR = "binary_sensor.room_motion"
MEDIA = "media_player.room_tv"
DOOR = "binary_sensor.room_door"
HALL = "binary_sensor.hall_motion"


def _spans(*spans: tuple[float, float]) -> Callable[[datetime], bool]:
    """On between each ``(start, end)`` pair of minutes after T0."""

    def value(at: datetime) -> bool:
        minutes = (at - T0).total_seconds() / 60
        return any(lo <= minutes < hi for lo, hi in spans)

    return value


def _changes(
    value: Callable[[datetime], object], end: datetime
) -> list[tuple[datetime, object]]:
    """The value's change points, read every second (finer than a step)."""
    out: list[tuple[datetime, object]] = []
    at = T0 - timedelta(minutes=1)
    last: object = object()
    while at <= end:
        current = value(at)
        if current != last:
            out.append((at, current))
            last = current
        at += timedelta(seconds=1)
    return out


# A visit: the hall lights up, the door opens, the room's PIR fires a few
# times, the TV runs, then they leave the way they came. Change points fall
# between steps, as they do in a real recorder.
PIR_ON = _spans((10.1, 10.6), (11.3, 12.05), (14.2, 14.4), (47.7, 48.3))
MEDIA_ON = _spans((12.5, 46.9))
HALL_ON = _spans((9.4, 10.2), (48.1, 48.9), (90.0, 90.5))
DOOR_OPEN = _spans((9.9, 10.4), (48.2, 48.7))
PIR_READABLE = _spans((0, 60.0), (75.0, 200.0))  # a 15 min outage


def _inputs(end: datetime) -> RoomInputs:
    def readable(on: Callable[[datetime], bool]) -> Callable[[datetime], object]:
        return lambda at: on(at) if PIR_READABLE(at) else None

    pir = Series.from_changes(_changes(readable(PIR_ON), end))
    return RoomInputs(
        channels=[PIR, MEDIA],
        kinds=[rt_model.KIND_PIR, rt_model.KIND_MEDIA],
        group=rt_model.GROUP_OTHER,
        channel_on={
            PIR: pir,
            MEDIA: Series.from_changes(_changes(MEDIA_ON, end)),
        },
        motion=[pir],
        doors=[
            Series.from_changes(
                _changes(lambda at: "on" if DOOR_OPEN(at) else "off", end)
            )
        ],
        neighbours={"Hall": [Series.from_changes(_changes(HALL_ON, end))]},
    )


def _live(end: datetime) -> rt.RoomTracker:
    """The same room, ticked live as the coordinator does.

    A look every step, and one on every PIR change, as a sensor changing
    refreshes the coordinator.
    """
    tracker = rt.RoomTracker()
    tracker.configure(
        [PIR, MEDIA], [rt_model.KIND_PIR, rt_model.KIND_MEDIA], rt_model.GROUP_OTHER
    )
    looks = set()
    tick = rt_history.step_grid_from(T0)  # the decay timer ticks on the clock (#879)
    while tick <= end:
        looks.add(tick)
        tick += STEP
    looks.update(at for at, _ in _changes(PIR_ON, end) if T0 <= at <= end)
    for now in sorted(looks):
        readable = PIR_READABLE(now)
        tracker.observe(
            now,
            channel_on={PIR: readable and PIR_ON(now), MEDIA: MEDIA_ON(now)},
            doors_open=read_doors(["on" if DOOR_OPEN(now) else "off"]),
            neighbour_present={"Hall": HALL_ON(now)},
            night=False,
            observed=readable,
        )
    return tracker


def test_replay_matches_live_ticks() -> None:
    """A replayed history is the one the live ticks would have stored."""
    end = T0 + timedelta(hours=2)
    live = _live(end)
    rebuilt = replay(
        _inputs(end),
        T0,
        end,
        sleep_start=None,
        sleep_end=None,
    )

    assert rebuilt.state.history.start == live.state.history.start
    assert rebuilt.state.history.runs == live.state.history.runs
    assert rebuilt.belief == pytest.approx(live.belief)
    # The outage is a break, not quiet: 15 minutes of the 2 hours unseen.
    unseen = rebuilt.state.history.length - rebuilt.state.history.observed_steps
    assert unseen == pytest.approx(15 * 60 / rt_model.STEP_SECONDS, abs=1)


def test_replay_keeps_wall_clock_steps() -> None:
    """The history spans the window, one step per 10 s."""
    end = T0 + timedelta(hours=2)
    rebuilt = replay(_inputs(end), T0, end, sleep_start=None, sleep_end=None)
    # From the first clock point at or after T0 (#879) to the end, inclusive.
    first = rt_history.step_grid_from(T0)
    expected = int((end - first).total_seconds() // rt_model.STEP_SECONDS) + 1
    assert rebuilt.state.history.length == expected


def test_replay_with_no_recorded_motion_records_nothing() -> None:
    """A room whose motion sensor was never readable has no history."""
    end = T0 + timedelta(hours=1)
    inputs = RoomInputs(
        channels=[PIR],
        kinds=[rt_model.KIND_PIR],
        group=rt_model.GROUP_OTHER,
        channel_on={PIR: Series()},
        motion=[Series()],
    )
    rebuilt = replay(inputs, T0, end, sleep_start=None, sleep_end=None)
    assert rebuilt.state.history.observed_steps == 0


def test_unreadable_zero_weight_motion_still_breaks_the_history() -> None:
    """A media-only room's steps are unseen while its motion sensor is out.

    The motion sensor (weighted 0) isn't a channel, but live it still says
    whether a step was seen.
    """
    end = T0 + timedelta(hours=1)
    motion = Series.from_changes(
        [(T0, False), (T0 + timedelta(minutes=20), None)], before=None
    )
    inputs = RoomInputs(
        channels=[MEDIA],
        kinds=[rt_model.KIND_MEDIA],
        group=rt_model.GROUP_OTHER,
        channel_on={MEDIA: Series.from_changes([(T0, False)])},
        motion=[motion],
    )
    rebuilt = replay(inputs, T0, end, sleep_start=None, sleep_end=None)
    history = rebuilt.state.history
    assert history.observed_steps == 20 * 6
    # The last 40 minutes on the clock: 12:20:10 to 13:00:00 (T0 is :03).
    assert history.length - history.observed_steps == 40 * 6


def test_replayed_week_engages_on_fit() -> None:
    """Seven days of a plausible room are enough for the fit to engage it."""
    days = 8
    end = T0 + timedelta(days=days)
    changes: list[tuple[datetime, bool]] = []
    hall: list[tuple[datetime, bool]] = []
    for day in range(days):
        base = T0 + timedelta(days=day)
        for hour in (8, 13, 19):
            visit = base + timedelta(hours=hour)
            hall += [(visit - timedelta(seconds=40), True), (visit, False)]
            for minute in range(0, 40, 3):
                at = visit + timedelta(minutes=minute)
                changes += [(at, True), (at + timedelta(seconds=30), False)]
            leave = visit + timedelta(minutes=41)
            hall += [(leave, True), (leave + timedelta(seconds=40), False)]
    inputs = RoomInputs(
        channels=[PIR],
        kinds=[rt_model.KIND_PIR],
        group=rt_model.GROUP_OTHER,
        channel_on={PIR: Series.from_changes(changes, before=False)},
        motion=[Series.from_changes(changes, before=False)],
        neighbours={"Hall": [Series.from_changes(hall, before=False)]},
    )
    tracker = replay(inputs, T0, end, sleep_start=None, sleep_end=None)
    adapt(tracker, end, None, None)

    assert tracker.summary()["history_days"] == pytest.approx(days, abs=0.01)
    assert tracker.engaged, tracker.state.reason


def _recorder(
    states: dict[str, list[tuple[datetime, str]]],
    meanwhile: Callable[[], object] = lambda: None,
) -> Any:
    """Patch the recorder to return ``states`` (entity -> (when, state)).

    ``meanwhile`` runs while the backfill waits for the answer.
    """

    def significant(_hass, _start, _end, entity_ids, **_kwargs):
        return {
            eid: [
                State(eid, value, last_changed=at, last_updated=at)
                for at, value in states.get(eid, [])
            ]
            for eid in entity_ids
        }

    instance = Mock()

    async def run(job):
        result = job()
        meanwhile()
        return result

    instance.async_add_executor_job = run
    return (
        patch(
            "homeassistant.components.recorder.history.get_significant_states",
            significant,
        ),
        patch("homeassistant.helpers.recorder.get_instance", return_value=instance),
    )


def _motion_of(coordinator: AreaOccupancyCoordinator, area_name: str) -> list[str]:
    channels, _kinds, _group = coordinator.room_trackers.inputs(
        area_name, coordinator.get_area(area_name)
    )
    return channels


class TestRecorderBackfill:
    """``async_backfill_room_tracker`` reads the recorder and installs."""

    async def test_backfill_installs_a_longer_history(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        assert channels
        start = dt_util.utcnow() - timedelta(days=3, minutes=1)
        recorded = {eid: [(start, "off")] for eid in channels}
        coordinator.hass.async_add_executor_job = AsyncMock(  # run inline
            side_effect=lambda fn, *args: fn(*args)
        )
        coordinator.room_trackers.async_save = AsyncMock()
        recorder_patch, instance_patch = _recorder(recorded)
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is True
        assert result["history_days"] == pytest.approx(2, abs=0.01)
        tracker = coordinator.room_trackers.tracker_for(area_name)
        assert tracker is not None
        assert tracker.state.fitted_at is not None  # fitted straight away
        assert tracker.state.channels == channels
        coordinator.room_trackers.async_save.assert_awaited_once()

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            ("settings", None),
            ("rename", "reconfigured"),
            ("unload", "stopped"),
            ("neighbour rename", None),
            ("neighbour removed", None),
        ],
    )
    async def test_a_change_during_the_read_doesnt_fail_it(
        self, coordinator: AreaOccupancyCoordinator, change: str, reason: str | None
    ) -> None:
        """The replay uses the rooms as they were when the backfill began."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        subentry = next(iter(coordinator.config_entry.subentries.values()))
        neighbour = Area(coordinator, "Next door", dict(subentry.data))
        coordinator.areas["Next door"] = neighbour
        coordinator.transitions.snapshot = Mock(
            adjacency_index={area_name: {"Next door"}}
        )
        channels = _motion_of(coordinator, area_name)
        start = dt_util.utcnow() - timedelta(days=3, minutes=1)
        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args: fn(*args)
        )
        coordinator.room_trackers.async_save = AsyncMock()
        happened: list[str] = []

        def _meanwhile() -> None:
            happened.append(change)
            if change == "settings":
                area.entities.refresh_from_config()
            elif change == "rename":
                assert area.entities.rename_entity(channels[0], "binary_sensor.new")
            elif change == "unload":
                coordinator._stop_requested = True  # noqa: SLF001
                area.entities.entities.clear()
            elif change == "neighbour rename":
                assert neighbour.entities.rename_entity(
                    channels[0], "binary_sensor.new"
                )
            else:
                del coordinator.areas["Next door"]
                neighbour.entities.entities.clear()

        recorder_patch, instance_patch = _recorder(
            {eid: [(start, "off")] for eid in channels}, _meanwhile
        )
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert happened == [change]
        assert result["backfilled"] is (reason is None)
        if reason is not None:
            assert reason in result["reason"]

    async def test_a_backfill_finishing_after_stop_installs_nothing(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An unload during the build: no install, no save (#881)."""
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        start = dt_util.utcnow() - timedelta(days=3, minutes=1)
        recorded = {eid: [(start, "off")] for eid in channels}
        before = coordinator.room_trackers.tracker_for(area_name)

        def _run_then_stop(fn: Any, *args: Any) -> Any:
            result = fn(*args)
            if getattr(fn, "__name__", "") == "_build":
                coordinator._stop_requested = True  # noqa: SLF001
            return result

        coordinator.hass.async_add_executor_job = AsyncMock(side_effect=_run_then_stop)
        coordinator.room_trackers.async_save = AsyncMock()
        recorder_patch, instance_patch = _recorder(recorded)
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is False
        assert result["interrupted"] is True
        assert "stopped" in result["reason"]
        assert coordinator.room_trackers.tracker_for(area_name) is before
        coordinator.room_trackers.async_save.assert_not_awaited()

    async def test_an_engaging_backfill_saves_as_json(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """#871: the decision set by an engaging backfill must be writable."""
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        start = dt_util.utcnow() - timedelta(days=9, minutes=1)
        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args: fn(*args)
        )
        saved: list[object] = []

        async def _save(data: object) -> None:
            saved.append(data)

        recorder_patch, instance_patch = _recorder(
            {eid: [(start, "off")] for eid in channels}
        )
        with (
            recorder_patch,
            instance_patch,
            patch.object(coordinator.room_trackers.store, "async_save", _save),
        ):
            result = await async_backfill_room_tracker(coordinator, area_name, 8)

        assert result["backfilled"] is True
        assert result["engaged"] is True
        assert saved, "the backfill writes the store straight away"
        assert (
            type(saved[-1][coordinator.get_area(area_name).statistics_key]["occupied"])
            is bool
        )
        json_bytes(saved[-1])

    async def test_backfill_keeps_a_longer_live_history(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        live = rt.RoomTracker()
        live.configure(
            channels, [rt_model.KIND_PIR] * len(channels), rt_model.GROUP_OTHER
        )
        live.state.history.append(0, dt_util.utcnow(), count=int(86400 / 10 * 5))
        coordinator.room_trackers.trackers[area_name] = live
        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args: fn(*args)
        )
        start = dt_util.utcnow() - timedelta(days=3)
        recorder_patch, instance_patch = _recorder(
            {eid: [(start, "off")] for eid in channels}
        )
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is False
        assert coordinator.room_trackers.tracker_for(area_name) is live
        # The live tracker's state is reported, as for a backfilled room.
        assert result["reason"] == "the live history is already as long"
        assert result["history_days"] == live.summary()["history_days"]
        assert "partial" in result
        assert "engaged" in result
        assert result["engagement_reason"] == live.summary()["reason"]

    async def test_a_tracker_on_old_sensors_is_not_reported(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """After a settings change, the old tracker's summary isn't mixed in."""
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        old = rt.RoomTracker()
        old.configure(
            ["binary_sensor.removed"], [rt_model.KIND_PIR], rt_model.GROUP_OTHER
        )
        old.state.history.append(0, dt_util.utcnow(), count=int(86400 / 10 * 5))
        coordinator.room_trackers.trackers[area_name] = old
        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args: fn(*args)
        )
        start = dt_util.utcnow() - timedelta(days=3)
        recorder_patch, instance_patch = _recorder(
            {eid: [(start, STATE_UNAVAILABLE)] for eid in channels}
        )
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is False
        assert result["history_days_before"] == 0
        assert "history_days" not in result
        assert "engaged" not in result

    async def test_unreadable_history_backfills_nothing(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args: fn(*args)
        )
        start = dt_util.utcnow() - timedelta(days=3)
        recorder_patch, instance_patch = _recorder(
            {eid: [(start, STATE_UNAVAILABLE)] for eid in channels}
        )
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is False
        assert coordinator.room_trackers.tracker_for(area_name) is None

    async def test_a_reset_during_the_backfill_wins(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A purge while the replay runs isn't undone when it finishes."""
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)

        def replay_then_reset(fn, *args):
            result = fn(*args)
            coordinator.room_trackers.forget(area_name)  # the purge lands now
            return result

        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=replay_then_reset
        )
        coordinator.room_trackers.async_save = AsyncMock()
        start = dt_util.utcnow() - timedelta(days=3)
        recorder_patch, instance_patch = _recorder(
            {eid: [(start, "off")] for eid in channels}
        )
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is False
        assert result["interrupted"] is True
        assert coordinator.room_trackers.tracker_for(area_name) is None
        coordinator.room_trackers.async_save.assert_not_awaited()

    async def test_a_kind_change_during_the_backfill_wins(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A sensor's kind changes while the replay runs: nothing is installed."""
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        before = coordinator.room_trackers.tracker_for(area_name)

        def replay_then_change(fn, *args):
            result = fn(*args)
            # A related device's entities changed: every channel now reads
            # as presence, with no change of channel.
            coordinator.ground_truth.sensor_kind = Mock(
                return_value=("presence", "test")
            )
            return result

        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=replay_then_change
        )
        coordinator.room_trackers.async_save = AsyncMock()
        start = dt_util.utcnow() - timedelta(days=3)
        recorder_patch, instance_patch = _recorder(
            {eid: [(start, "off")] for eid in channels}
        )
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is False
        assert result["interrupted"] is True
        assert coordinator.room_trackers.tracker_for(area_name) is before
        coordinator.room_trackers.async_save.assert_not_awaited()

    async def test_nan_states_are_unseen(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """``""``, ``NaN`` and ``nan`` are unreadable, as they are live."""
        area_name = coordinator.get_area_names()[0]
        channels = _motion_of(coordinator, area_name)
        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args: fn(*args)
        )
        start = dt_util.utcnow() - timedelta(days=3)
        recorder_patch, instance_patch = _recorder(
            {eid: [(start, "nan")] for eid in channels}
        )
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 2)

        assert result["backfilled"] is False

    async def test_backfill_holds_off_media_while_away(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Recorder backfill holds off a TV playing while everyone is away (#1227)."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        channels, kinds, _ = coordinator.room_trackers.inputs(area_name, area)
        assert rt_model.KIND_MEDIA in kinds
        media_id = channels[kinds.index(rt_model.KIND_MEDIA)]
        motion_ids = [
            eid
            for eid, kind in zip(channels, kinds, strict=True)
            if kind != rt_model.KIND_MEDIA
        ]
        coordinator.hass.states.async_set("person.alice", "not_home")
        coordinator.hass.async_add_executor_job = AsyncMock(
            side_effect=lambda fn, *args: fn(*args)
        )
        coordinator.room_trackers.async_save = AsyncMock()
        start = dt_util.utcnow() - timedelta(days=2, minutes=1)
        recorded: dict[str, list[tuple[datetime, str]]] = {
            **{eid: [(start, "off")] for eid in motion_ids},
            media_id: [(start, "playing")],
            "person.alice": [(start, "not_home")],
        }
        recorder_patch, instance_patch = _recorder(recorded)
        with recorder_patch, instance_patch:
            result = await async_backfill_room_tracker(coordinator, area_name, 1)

        assert result["backfilled"] is True
        tracker = coordinator.room_trackers.tracker_for(area_name)
        assert tracker is not None
        media_idx = tracker.state.channels.index(media_id)
        on = tracker.state.history.steps(len(tracker.state.channels), None, None).on
        assert not np.any(on[media_idx] == 1)


class TestBackfillService:
    """The ``backfill_room_tracker`` service."""

    async def test_unknown_area_is_rejected(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        load(hass, coordinator)
        hass.config.components.add("recorder")
        call = Mock(spec=ServiceCall)
        call.data = {"area_id": "nowhere", "days": 10.0}
        with pytest.raises(ServiceValidationError, match="nowhere"):
            await _backfill_room_tracker(hass, call)

    async def test_without_an_area_every_area_is_backfilled(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        load(hass, coordinator)
        hass.config.components.add("recorder")
        backfill = AsyncMock(
            side_effect=[{"backfilled": True}, RuntimeError("boom")]
            + [{"backfilled": True}] * 10
        )
        coordinator.async_request_refresh = AsyncMock()
        call = Mock(spec=ServiceCall)
        call.data = {"days": 7.0}
        with patch(
            "custom_components.area_occupancy.service.async_backfill_room_tracker",
            backfill,
        ):
            result = await _backfill_room_tracker(hass, call)

        names = coordinator.get_area_names()
        assert set(result["areas"]) == set(names)
        assert backfill.await_count == len(names)
        if len(names) > 1:
            # One area failing doesn't stop the rest.
            assert result["areas"][names[1]]["backfilled"] is False

    async def test_one_area_failing_is_raised(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Asked for one area, the action fails with it (#1157)."""
        load(hass, coordinator)
        hass.config.components.add("recorder")
        area = next(iter(coordinator.areas.values()))
        call = Mock(spec=ServiceCall)
        call.data = {"area_id": area.config.area_id, "days": 7.0}
        with (
            patch(
                "custom_components.area_occupancy.service.async_backfill_room_tracker",
                AsyncMock(side_effect=RuntimeError("boom")),
            ),
            pytest.raises(HomeAssistantError, match="boom"),
        ):
            await _backfill_room_tracker(hass, call)

    async def test_one_area_interrupted_is_raised(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        load(hass, coordinator)
        hass.config.components.add("recorder")
        area = next(iter(coordinator.areas.values()))
        call = Mock(spec=ServiceCall)
        call.data = {"area_id": area.config.area_id, "days": 7.0}
        answer = {"backfilled": False, "interrupted": True, "reason": "it was reset"}
        with (
            patch(
                "custom_components.area_occupancy.service.async_backfill_room_tracker",
                AsyncMock(return_value=answer),
            ),
            pytest.raises(HomeAssistantError, match="was reset or changed"),
        ):
            await _backfill_room_tracker(hass, call)

    async def test_failed_and_interrupted_areas_are_all_named(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        load(hass, coordinator)
        hass.config.components.add("recorder")
        first = next(iter(coordinator.areas))
        coordinator.areas = dict.fromkeys((first, "Den"), coordinator.areas[first])
        call = Mock(spec=ServiceCall)
        call.data = {"days": 7.0}
        answers = [RuntimeError("boom"), {"backfilled": False, "interrupted": True}]
        with (
            patch(
                "custom_components.area_occupancy.service.async_backfill_room_tracker",
                AsyncMock(side_effect=answers),
            ),
            pytest.raises(HomeAssistantError, match=f"{first}: boom, Den"),
        ):
            await _backfill_room_tracker(hass, call)

    async def test_every_area_failing_is_raised(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        load(hass, coordinator)
        hass.config.components.add("recorder")
        call = Mock(spec=ServiceCall)
        call.data = {"days": 7.0}
        with (
            patch(
                "custom_components.area_occupancy.service.async_backfill_room_tracker",
                AsyncMock(side_effect=RuntimeError("boom")),
            ),
            pytest.raises(HomeAssistantError, match="boom"),
        ):
            await _backfill_room_tracker(hass, call)

    async def test_one_area_while_stopping_is_raised(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        load(hass, coordinator)
        hass.config.components.add("recorder")
        area = next(iter(coordinator.areas.values()))
        coordinator._stop_requested = True  # noqa: SLF001
        call = Mock(spec=ServiceCall)
        call.data = {"area_id": area.config.area_id, "days": 7.0}
        with pytest.raises(HomeAssistantError, match="stopped"):
            await _backfill_room_tracker(hass, call)

    async def test_it_ends_when_the_integration_stops(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The rooms still to come are left alone, not reported as failed."""
        load(hass, coordinator)
        hass.config.components.add("recorder")
        first = next(iter(coordinator.areas))
        coordinator.areas = dict.fromkeys((first, "Den"), coordinator.areas[first])
        coordinator.async_request_refresh = AsyncMock()

        async def stops(*_args: Any) -> dict[str, Any]:
            coordinator._stop_requested = True  # noqa: SLF001
            coordinator.areas = {}
            return {"backfilled": True}

        backfill = AsyncMock(side_effect=stops)
        call = Mock(spec=ServiceCall)
        call.data = {"days": 7.0}
        with patch(
            "custom_components.area_occupancy.service.async_backfill_room_tracker",
            backfill,
        ):
            result = await _backfill_room_tracker(hass, call)

        backfill.assert_awaited_once()
        assert result["areas"]["Den"] == {
            "backfilled": False,
            "reason": "the integration stopped",
        }
        coordinator.async_request_refresh.assert_not_awaited()

    async def test_needs_the_recorder(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        load(hass, coordinator)
        if "recorder" in hass.config.components:
            hass.config.components.remove("recorder")
        call = Mock(spec=ServiceCall)
        call.data = {"days": 7.0}
        with pytest.raises(ServiceValidationError, match="recorder"):
            await _backfill_room_tracker(hass, call)

    def test_schema_defaults_and_bounds(self) -> None:
        assert BACKFILL_ROOM_TRACKER_SCHEMA({})["days"] == 10
        with pytest.raises(vol.Invalid):
            BACKFILL_ROOM_TRACKER_SCHEMA({"days": 30})


def test_series_at_reads_the_value_in_force() -> None:
    """Before the first change it's ``before``; then the latest change."""
    series = Series.from_changes(
        [(T0 + timedelta(minutes=5), False), (T0, True)], before=None
    )
    assert series.at(T0 - timedelta(seconds=1)) is None
    assert series.at(T0) is True
    assert series.at(T0 + timedelta(minutes=6)) is False


def test_history_length_stays_counted() -> None:
    """The cached length matches a recount through appends, trims, swaps."""
    history = rt_history.History()
    limit = round(rt_history.HISTORY_DAYS * 86400 / rt_model.STEP_SECONDS)

    def recount() -> int:
        return sum(count for _, count in history.runs)

    history.append(0, T0, count=10)
    history.append(rt_history._BREAK, T0, count=5)  # noqa: SLF001
    history.replace_last(1)
    assert history.length == recount() == 15
    history.append(1, T0, count=limit)  # trims the oldest
    assert history.length == recount() == limit
    history.runs = [[0, 7]]  # replaced wholesale: recounted
    assert history.length == 7
    history.append(0, T0, count=3)
    assert history.length == recount() == 10


def test_short_history_message_rounds_down() -> None:
    """6.96 days reads as 6.9 of 7, not as a met 7.0 of 7."""
    tracker = rt.RoomTracker()
    tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
    tracker.state.history.append(
        0, T0, count=round(6.96 * 86400 / rt_model.STEP_SECONDS)
    )
    adapt(tracker, T0 + timedelta(days=7), None, None)
    assert tracker.state.reason == "collecting history (6.9 of 7 days)"


def test_a_replayed_hallway_has_the_live_arrivals() -> None:
    """A passageway's unseen arrivals (#1070) are the same edges in a replay."""
    end = T0 + timedelta(hours=1)
    # The living room is on throughout; the hallway's PIR fires as someone
    # crosses, between ticks, and the front door never opens.
    motion = _spans((10.1, 10.6), (20.35, 20.7), (21.0, 21.3), (40.2, 40.9))
    living = _spans((5.0, 30.0))
    looks = {at for at, _ in _changes(motion, end) if T0 <= at <= end}
    tick = rt_history.step_grid_from(T0)
    while tick <= end:
        looks.add(tick)
        tick += STEP
    live = rt.RoomTracker()
    live.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_PASSAGEWAY)
    for now in sorted(looks):
        live.observe(
            now,
            channel_on={PIR: motion(now)},
            doors_open=False,
            neighbour_present={"Living": living(now)},
            night=False,
        )
    pir = Series.from_changes(_changes(motion, end))
    rebuilt = replay(
        RoomInputs(
            channels=[PIR],
            kinds=[rt_model.KIND_PIR],
            group=rt_model.GROUP_PASSAGEWAY,
            channel_on={PIR: pir},
            motion=[pir],
            doors=[Series.from_changes([(T0, "off")])],
            neighbours={"Living": [Series.from_changes(_changes(living, end))]},
        ),
        T0,
        end,
        sleep_start=None,
        sleep_end=None,
    )
    edges = rebuilt.state.history.steps(1, None, None).edge
    assert edges.tolist() == live.state.history.steps(1, None, None).edge.tolist()
    # The living room coming on, then the two crossings while it is on.
    assert np.flatnonzero(edges).size == 3


def test_replay_holds_off_media_while_away() -> None:
    """A TV left on while everyone is away is held off in replay as live (#831, #1227)."""
    end = T0 + timedelta(hours=1)
    # Away from minute 5 to 45, TV playing the whole hour.
    person = Series.from_changes(
        [
            (T0, "home"),
            (T0 + timedelta(minutes=5), "not_home"),
            (T0 + timedelta(minutes=45), "home"),
        ]
    )
    pir = Series.from_changes([(T0, False)])
    tv = Series.from_changes([(T0, True)])

    rebuilt = replay(
        RoomInputs(
            channels=[PIR, MEDIA],
            kinds=[rt_model.KIND_PIR, rt_model.KIND_MEDIA],
            group=rt_model.GROUP_OTHER,
            channel_on={PIR: pir, MEDIA: tv},
            motion=[pir],
            away=HouseAway(people=[person]),
        ),
        T0,
        end,
        sleep_start=None,
        sleep_end=None,
    )

    live = rt.RoomTracker()
    live.configure(
        [PIR, MEDIA], [rt_model.KIND_PIR, rt_model.KIND_MEDIA], rt_model.GROUP_OTHER
    )
    now = rt_history.step_grid_from(T0)
    while now <= end:
        away = person.at(now) == "not_home"
        live.observe(
            now,
            channel_on={PIR: False, MEDIA: not away},
            doors_open=False,
            neighbour_present={},
            night=False,
            has_doors=False,
            masked=away,
        )
        now += STEP

    assert rebuilt.state.history.runs == live.state.history.runs
    assert rebuilt.belief == pytest.approx(live.belief)


def test_replay_away_overridden_by_motion_in_two_areas() -> None:
    """People moving in two areas end away in replay, so media counts again (#1227)."""
    end = T0 + timedelta(minutes=30)
    pir = Series.from_changes(
        [
            (T0, False),
            (T0 + timedelta(minutes=10), True),
            (T0 + timedelta(minutes=10, seconds=20), False),
        ]
    )
    hall = Series.from_changes(
        [
            (T0, False),
            (T0 + timedelta(minutes=9), True),
            (T0 + timedelta(minutes=9, seconds=20), False),
        ]
    )
    tv = Series.from_changes([(T0, True)])
    rebuilt = replay(
        RoomInputs(
            channels=[PIR, MEDIA],
            kinds=[rt_model.KIND_PIR, rt_model.KIND_MEDIA],
            group=rt_model.GROUP_OTHER,
            channel_on={PIR: pir, MEDIA: tv},
            motion=[pir],
            away=HouseAway(
                away_entity=Series.from_changes([(T0, True)]),
                motion={"Lounge": [pir], "Hall": [hall]},
            ),
        ),
        T0,
        end,
        sleep_start=None,
        sleep_end=None,
    )
    on = rebuilt.state.history.steps(2, None, None).on
    # Held off before the two-area walk-through (first ~9 min = ~54 steps).
    assert not np.any(on[1, :50] == 1)
    # Counted again once people moved through Hall -> Lounge.
    assert np.any(on[1, 65:] == 1)
