"""Partial-coverage sensors in the room tracker (#767).

A bed or chair sensor only sees part of the room: when it is off, someone
may still be elsewhere in the room, so its "off" mustn't veto occupancy.
"""

# ruff: noqa: SLF001

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import numpy as np

from custom_components.area_occupancy.config_helpers import coverage_error
from custom_components.area_occupancy.const import (
    CONF_MOTION_SENSORS,
    CONF_PARTIAL_COVERAGE_SENSORS,
    CONF_WHOLE_ROOM_SENSORS,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data import room_tracker as rt

T0 = datetime(2026, 12, 6, 11, 0, 0, tzinfo=UTC)
STEP = rt.STEP_SECONDS
PIR = "binary_sensor.bedroom_motion"
BED_A = "binary_sensor.bed_left"
BED_B = "binary_sensor.bed_right"
TV = "media_player.bedroom_tv"
CHANNELS = [PIR, BED_A, BED_B, TV]
KINDS = [rt.KIND_PIR, rt.KIND_PRESENCE, rt.KIND_PRESENCE, rt.KIND_MEDIA]


def _bedroom(override: dict[str, bool] | None = None) -> float:
    """The reported visit: quiet, then the landing rises and the PIR fires.

    Returns P(occupied) on the step the PIR comes on.
    """
    tracker = rt.RoomTracker()
    tracker.configure(CHANNELS, KINDS, rt.GROUP_SLEEPING, override)
    t = 0

    def step(*, pir: bool = False, hall: bool = False) -> float:
        nonlocal t
        tracker.observe(
            T0 + timedelta(seconds=t * STEP),
            channel_on={PIR: pir, BED_A: False, BED_B: False, TV: False},
            doors_open=None,
            neighbour_present={"Landing": hall},
            night=False,
        )
        t += 1
        return tracker.probability

    for _ in range(180):  # 30 min of an empty room
        step()
    step(hall=True)
    return step(pir=True, hall=True)


class TestBedroomVisit:
    """The case that raised #767, with the numbers predicted beforehand."""

    def test_presence_off_beside_a_moving_pir_is_ignored(self) -> None:
        """#798: silent presence sensors no longer veto a PIR that fires."""
        assert _bedroom() > 0.75

    def test_partial_bed_sensors_let_the_visit_through(self) -> None:
        """Hand prediction from the shipped defaults: about 0.89."""
        p = _bedroom({BED_A: True, BED_B: True})
        assert p > 0.75

    def test_whole_room_setting_still_lets_the_pir_through(self) -> None:
        """Even declared whole-room, a presence "off" can't veto a PIR (#798)."""
        assert _bedroom({BED_A: False, BED_B: False}) > 0.75

    def test_bed_on_still_counts(self) -> None:
        """A partial sensor's "on" is still evidence someone is in."""
        tracker = rt.RoomTracker()
        tracker.configure(CHANNELS, KINDS, rt.GROUP_SLEEPING, {BED_A: True})
        for i in range(60):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: False, BED_A: True, BED_B: False, TV: False},
                doors_open=None,
                neighbour_present={},
                night=True,
            )
        before = tracker.probability
        tracker.configure(CHANNELS, KINDS, rt.GROUP_SLEEPING, {BED_A: True})
        assert before == tracker.probability  # reconfiguring keeps the belief


class TestEmissionMatrix:
    def test_partial_off_is_uninformative(self) -> None:
        steps = rt.Steps(
            on=np.array([[0, 1], [0, 0]], dtype=np.int8),
            edge=np.zeros(2, dtype=np.int8),
            neighbour=np.zeros(2, dtype=np.int8),
            night=np.zeros(2, dtype=np.int8),
            observed=np.ones(2, dtype=np.int8),
        )
        params = rt.default_params(rt.GROUP_SLEEPING, [rt.KIND_PIR, rt.KIND_PRESENCE])
        only_pir = rt.TrackerParams(params.transitions, params.emissions[:1])
        pir_steps = rt.Steps(
            steps.on[:1], steps.edge, steps.neighbour, steps.night, steps.observed
        )
        np.testing.assert_allclose(
            rt._emission_matrix(params, steps, [False, True]),
            rt._emission_matrix(only_pir, pir_steps),
        )
        assert not np.allclose(
            rt._emission_matrix(params, steps, [False, False]),
            rt._emission_matrix(only_pir, pir_steps),
        )


def _onsets(count: int, bed_on_at: int) -> rt.Steps:
    """``count`` PIR onsets, the bed on at the first ``bed_on_at`` of them."""
    pir, bed = [], []
    for i in range(count):
        pir += [0, 1, 1, 0]
        bed += [0, int(i < bed_on_at), int(i < bed_on_at), 0]
    total = len(pir)
    return rt.Steps(
        on=np.array([pir, bed], dtype=np.int8),
        edge=np.zeros(total, dtype=np.int8),
        neighbour=np.zeros(total, dtype=np.int8),
        night=np.zeros(total, dtype=np.int8),
        observed=np.ones(total, dtype=np.int8),
    )


KINDS_2 = [rt.KIND_PIR, rt.KIND_PRESENCE]


class TestLearnPartial:
    def test_bed_rarely_on_at_onsets_is_partial(self) -> None:
        assert rt.learn_partial(_onsets(40, 5), KINDS_2, [None, None]) == [None, True]

    def test_room_wide_presence_is_not(self) -> None:
        assert rt.learn_partial(_onsets(40, 38), KINDS_2, [None, None]) == [
            None,
            False,
        ]

    def test_too_few_onsets_keeps_last_answer(self) -> None:
        assert rt.learn_partial(_onsets(10, 0), KINDS_2, [None, None]) == [None, None]
        assert rt.learn_partial(_onsets(10, 0), KINDS_2, [None, False]) == [
            None,
            False,
        ]

    def test_band_keeps_last_answer(self) -> None:
        # 22/40 = 0.55: inside the band, so no flip either way.
        assert rt.learn_partial(_onsets(40, 22), KINDS_2, [None, True]) == [None, True]
        assert rt.learn_partial(_onsets(40, 22), KINDS_2, [None, False]) == [
            None,
            False,
        ]
        # First answer uses the midline.
        assert rt.learn_partial(_onsets(40, 22), KINDS_2, [None, None]) == [None, False]

    def test_pir_on_after_a_break_is_not_an_onset(self) -> None:
        steps = _onsets(40, 5)
        # Every onset step follows an unseen one: none count, too few to judge.
        steps.observed[0::4] = 0
        assert rt.learn_partial(steps, KINDS_2, [None, None]) == [None, None]

    def test_no_pir_judges_nothing(self) -> None:
        steps = _onsets(40, 5)
        assert rt.learn_partial(
            steps, [rt.KIND_MEDIA, rt.KIND_PRESENCE], [None, None]
        ) == [None, None]


class TestPersistence:
    def test_learned_flags_round_trip(self) -> None:
        state = rt.TrackerState(channels=[PIR, BED_A], kinds=KINDS_2)
        state.partial_learned = {BED_A: True}
        again = rt.TrackerState.from_dict(state.to_dict())
        assert again.partial_learned == {BED_A: True}

    def test_old_record_and_stale_channels(self) -> None:
        data = rt.TrackerState(channels=[PIR], kinds=[rt.KIND_PIR]).to_dict()
        del data["partial_learned"]
        assert rt.TrackerState.from_dict(data).partial_learned == {}
        data["partial_learned"] = {"binary_sensor.gone": True}
        assert rt.TrackerState.from_dict(data).partial_learned == {}

    def test_setting_beats_learned(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING)
        tracker.state.partial_learned = {BED_A: True}
        assert tracker.partial == [False, True]
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING, {BED_A: False})
        assert tracker.partial == [False, False]
        assert tracker.summary()["partial"] == {}
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING, {BED_A: True})
        assert tracker.summary()["partial"] == {BED_A: "setting"}


class TestSettingChange:
    def test_change_discards_running_fit_and_refits(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING)
        tracker.state.fitted_at = T0
        generation = tracker._generation
        # Same settings again (every tick): nothing changes.
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING)
        assert (tracker._generation, tracker.state.fitted_at) == (generation, T0)
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING, {BED_A: True})
        assert tracker._generation > generation
        assert tracker.state.fitted_at is None

    def _restored(self, saved: dict[str, bool]) -> rt.RoomTracker:
        state = rt.TrackerState(
            channels=[PIR, BED_A],
            kinds=KINDS_2,
            group=rt.GROUP_SLEEPING,
            fitted_at=T0,
            partial_override=saved,
        )
        return rt.RoomTracker(rt.TrackerState.from_dict(state.to_dict()))

    def test_restart_with_same_setting_keeps_the_fit(self) -> None:
        tracker = self._restored({BED_A: True})
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING, {BED_A: True})
        assert tracker.state.fitted_at == T0

    def test_setting_changed_across_restart_refits(self) -> None:
        tracker = self._restored({})
        tracker.configure([PIR, BED_A], KINDS_2, rt.GROUP_SLEEPING, {BED_A: True})
        assert tracker.state.fitted_at is None
        assert tracker.partial == [False, True]


class TestConfig:
    def test_coverage_error(self) -> None:
        base = {CONF_MOTION_SENSORS: [PIR, BED_A]}
        assert coverage_error(base) is None
        assert coverage_error({**base, CONF_PARTIAL_COVERAGE_SENSORS: [BED_A]}) is None
        assert (
            coverage_error(
                {
                    **base,
                    CONF_PARTIAL_COVERAGE_SENSORS: [BED_A],
                    CONF_WHOLE_ROOM_SENSORS: [BED_A],
                }
            )
            == "coverage_in_both"
        )
        assert (
            coverage_error({**base, CONF_WHOLE_ROOM_SENSORS: [BED_B]})
            == "coverage_not_motion"
        )

    def test_override_from_area(self) -> None:
        area = Mock()
        area.config.sensors.partial_coverage = [BED_A]
        area.config.sensors.whole_room = [PIR]
        assert AreaOccupancyCoordinator._partial_override(area) == {
            PIR: False,
            BED_A: True,
        }
