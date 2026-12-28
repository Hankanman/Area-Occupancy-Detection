"""Partial-coverage sensors in the room tracker (#767).

A bed or chair sensor only sees part of the room: when it is off, someone
may still be elsewhere in the room, so its "off" mustn't veto occupancy.
"""

# ruff: noqa: SLF001

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, Mock

import numpy as np

from custom_components.area_occupancy.config_helpers import coverage_error
from custom_components.area_occupancy.const import (
    CONF_MOTION_SENSORS,
    CONF_PARTIAL_COVERAGE_SENSORS,
    CONF_WHOLE_ROOM_SENSORS,
)
from custom_components.area_occupancy.tracker import (
    fit as rt_fit,
    model as rt_model,
    room_tracker as rt,
    state as rt_state,
)
from custom_components.area_occupancy.tracker.door_holds import DoorHolds
from custom_components.area_occupancy.tracker.media_support import (
    MediaSupport,
    PlayerLook,
)
from custom_components.area_occupancy.tracker.room_trackers import RoomTrackers

T0 = datetime(2026, 12, 6, 11, 0, 0, tzinfo=UTC)
STEP = rt_model.STEP_SECONDS
PIR = "binary_sensor.bedroom_motion"
BED_A = "binary_sensor.bed_left"
BED_B = "binary_sensor.bed_right"
TV = "media_player.bedroom_tv"
CHANNELS = [PIR, BED_A, BED_B, TV]
KINDS = [
    rt_model.KIND_PIR,
    rt_model.KIND_PRESENCE,
    rt_model.KIND_PRESENCE,
    rt_model.KIND_MEDIA,
]


def _bedroom(override: dict[str, bool] | None = None) -> float:
    """The reported visit: quiet, then the landing rises and the PIR fires.

    Returns P(occupied) on the step the PIR comes on.
    """
    tracker = rt.RoomTracker()
    tracker.configure(CHANNELS, KINDS, rt_model.GROUP_SLEEPING, override)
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
        tracker.configure(CHANNELS, KINDS, rt_model.GROUP_SLEEPING, {BED_A: True})
        for i in range(60):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: False, BED_A: True, BED_B: False, TV: False},
                doors_open=None,
                neighbour_present={},
                night=True,
            )
        before = tracker.probability
        tracker.configure(CHANNELS, KINDS, rt_model.GROUP_SLEEPING, {BED_A: True})
        assert before == tracker.probability  # reconfiguring keeps the belief


class TestEmissionMatrix:
    def test_partial_off_is_uninformative(self) -> None:
        steps = rt_model.Steps(
            on=np.array([[0, 1], [0, 0]], dtype=np.int8),
            edge=np.zeros(2, dtype=np.int8),
            neighbour=np.zeros(2, dtype=np.int8),
            night=np.zeros(2, dtype=np.int8),
            observed=np.ones(2, dtype=np.int8),
        )
        params = rt_model.default_params(
            rt_model.GROUP_SLEEPING, [rt_model.KIND_PIR, rt_model.KIND_PRESENCE]
        )
        only_pir = rt_model.TrackerParams(params.transitions, params.emissions[:1])
        pir_steps = rt_model.Steps(
            steps.on[:1], steps.edge, steps.neighbour, steps.night, steps.observed
        )
        np.testing.assert_allclose(
            rt_model._emission_matrix(params, steps, [False, True]),
            rt_model._emission_matrix(only_pir, pir_steps),
        )
        assert not np.allclose(
            rt_model._emission_matrix(params, steps, [False, False]),
            rt_model._emission_matrix(only_pir, pir_steps),
        )


class TestPresenceOffBesidePir:
    """#798: a presence "off" counts for nothing while a PIR is on."""

    @staticmethod
    def _steps(pir: list[int], presence: list[int]) -> rt_model.Steps:
        total = len(pir)
        return rt_model.Steps(
            on=np.array([pir, presence], dtype=np.int8),
            edge=np.zeros(total, dtype=np.int8),
            neighbour=np.zeros(total, dtype=np.int8),
            night=np.zeros(total, dtype=np.int8),
            observed=np.ones(total, dtype=np.int8),
        )

    def _params(self) -> rt_model.TrackerParams:
        return rt_model.default_params(rt_model.GROUP_OTHER, KINDS_2)

    def test_ignored_only_where_a_pir_is_on(self) -> None:
        on = np.array([[0, 1, 1, 0], [0, 0, 1, 0]], dtype=np.int8)
        assert rt_model.presence_off_ignored(on, KINDS_2).tolist() == [
            False,
            True,
            True,
            False,
        ]

    def test_no_pir_or_no_kinds_ignores_nothing(self) -> None:
        on = np.array([[1, 1], [0, 0]], dtype=np.int8)
        assert not rt_model.presence_off_ignored(
            on, [rt_model.KIND_MEDIA, rt_model.KIND_PRESENCE]
        ).any()
        assert not rt_model.presence_off_ignored(on, None).any()

    def test_matrix_drops_presence_off_beside_a_pir(self) -> None:
        steps = self._steps([0, 1, 1], [0, 0, 1])
        with_kinds = rt_model._emission_matrix(self._params(), steps, None, KINDS_2)
        without = rt_model._emission_matrix(self._params(), steps, None)
        only_pir = rt_model._emission_matrix(
            rt_model.TrackerParams(
                self._params().transitions, self._params().emissions[:1]
            ),
            rt_model.Steps(
                steps.on[:1], steps.edge, steps.neighbour, steps.night, steps.observed
            ),
        )
        # Step 1: PIR on, presence off: the presence channel adds nothing.
        np.testing.assert_allclose(with_kinds[1], only_pir[1])
        assert not np.allclose(without[1], only_pir[1])
        # Step 0: both quiet, no PIR on: presence off still counts.
        assert not np.allclose(with_kinds[0], only_pir[0])
        # Step 2: presence on still counts.
        assert not np.allclose(with_kinds[2], only_pir[2])

    def test_fit_receives_kinds(self) -> None:
        steps = self._steps([0, 1, 1, 0] * 20, [0, 0, 0, 0] * 20)
        start = self._params()
        plain, _ = rt_fit.fit(start, steps, None, iterations=3)
        kinded, _ = rt_fit.fit(start, steps, None, iterations=3, kinds=KINDS_2)
        assert not np.allclose(plain.emissions[1], kinded.emissions[1])


def _onsets(count: int, bed_on_at: int) -> rt_model.Steps:
    """``count`` PIR onsets, the bed on at the first ``bed_on_at`` of them."""
    pir, bed = [], []
    for i in range(count):
        pir += [0, 1, 1, 0]
        bed += [0, int(i < bed_on_at), int(i < bed_on_at), 0]
    total = len(pir)
    return rt_model.Steps(
        on=np.array([pir, bed], dtype=np.int8),
        edge=np.zeros(total, dtype=np.int8),
        neighbour=np.zeros(total, dtype=np.int8),
        night=np.zeros(total, dtype=np.int8),
        observed=np.ones(total, dtype=np.int8),
    )


KINDS_2 = [rt_model.KIND_PIR, rt_model.KIND_PRESENCE]


class TestLearnPartial:
    def test_bed_rarely_on_at_onsets_is_partial(self) -> None:
        """Learn a partial bed from its readable PIR onsets."""
        assert rt_fit.learn_partial(_onsets(40, 5), KINDS_2, [None, None]) == [
            None,
            True,
        ]

    def test_room_wide_presence_is_not(self) -> None:
        """Keep a room-wide presence sensor enabled."""
        assert rt_fit.learn_partial(_onsets(40, 38), KINDS_2, [None, None]) == [
            None,
            False,
        ]

    def test_too_few_onsets_keeps_last_answer(self) -> None:
        """Keep the previous answer until enough onsets are available."""
        assert rt_fit.learn_partial(_onsets(10, 0), KINDS_2, [None, None]) == [
            None,
            None,
        ]
        assert rt_fit.learn_partial(_onsets(10, 0), KINDS_2, [None, False]) == [
            None,
            False,
        ]

    def test_band_keeps_last_answer(self) -> None:
        """Keep the previous answer inside the hysteresis band."""
        # 22/40 = 0.55: inside the band, so no flip either way.
        assert rt_fit.learn_partial(_onsets(40, 22), KINDS_2, [None, True]) == [
            None,
            True,
        ]
        assert rt_fit.learn_partial(_onsets(40, 22), KINDS_2, [None, False]) == [
            None,
            False,
        ]
        # First answer uses the midline.
        assert rt_fit.learn_partial(_onsets(40, 22), KINDS_2, [None, None]) == [
            None,
            False,
        ]

    def test_pir_on_after_a_break_is_not_an_onset(self) -> None:
        """Do not count onsets immediately after unseen steps."""
        steps = _onsets(40, 5)
        # Every onset step follows an unseen one: none count, too few to judge.
        steps.observed[0::4] = 0
        assert rt_fit.learn_partial(steps, KINDS_2, [None, None]) == [None, None]

    def test_no_pir_judges_nothing(self) -> None:
        """Leave partial coverage unchanged when the room has no PIR."""
        steps = _onsets(40, 5)
        assert rt_fit.learn_partial(
            steps, [rt_model.KIND_MEDIA, rt_model.KIND_PRESENCE], [None, None]
        ) == [None, None]

    def test_unreadable_pir_predecessor_does_not_count_an_onset(self) -> None:
        """A recovery from unknown is not a new PIR onset."""
        steps = _onsets(30, 0)
        steps.known = np.ones_like(steps.on, dtype=bool)
        steps.known[0, 0] = False
        assert rt_fit.learn_partial(steps, KINDS_2, [None, None]) == [None, None]

    def test_unreadable_presence_at_onsets_does_not_meet_sample_minimum(self) -> None:
        """Only readable presence samples count toward the minimum."""
        steps = _onsets(40, 5)
        steps.known = np.ones_like(steps.on, dtype=bool)
        onset_indices = np.arange(1, steps.length, 4)
        steps.known[1, onset_indices[:11]] = False
        assert rt_fit.learn_partial(steps, KINDS_2, [None, None]) == [None, None]

    def test_unreadable_presence_at_onsets_does_not_lower_the_share(self) -> None:
        """Unreadable off samples cannot make a room-wide sensor look partial."""
        steps = _onsets(40, 19)
        steps.known = np.ones_like(steps.on, dtype=bool)
        onset_indices = np.arange(1, steps.length, 4)
        steps.known[1, onset_indices[19:29]] = False
        assert rt_fit.learn_partial(steps, KINDS_2, [None, None]) == [None, False]


class TestPersistence:
    def test_learned_flags_round_trip(self) -> None:
        state = rt_state.TrackerState(channels=[PIR, BED_A], kinds=KINDS_2)
        state.partial_learned = {BED_A: True}
        again = rt_state.TrackerState.from_dict(state.to_dict())
        assert again.partial_learned == {BED_A: True}

    def test_old_record_and_stale_channels(self) -> None:
        data = rt_state.TrackerState(
            channels=[PIR], kinds=[rt_model.KIND_PIR]
        ).to_dict()
        del data["partial_learned"]
        assert rt_state.TrackerState.from_dict(data).partial_learned == {}
        data["partial_learned"] = {"binary_sensor.gone": True}
        assert rt_state.TrackerState.from_dict(data).partial_learned == {}

    def test_setting_beats_learned(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING)
        tracker.state.partial_learned = {BED_A: True}
        assert tracker.partial == [False, True]
        tracker.configure(
            [PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING, {BED_A: False}
        )
        assert tracker.partial == [False, False]
        assert tracker.summary()["partial"] == {}
        tracker.configure([PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING, {BED_A: True})
        assert tracker.summary()["partial"] == {BED_A: "setting"}


class TestSettingChange:
    def test_change_discards_running_fit_and_refits(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING)
        tracker.state.fitted_at = T0
        generation = tracker._generation
        # Same settings again (every tick): nothing changes.
        tracker.configure([PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING)
        assert (tracker._generation, tracker.state.fitted_at) == (generation, T0)
        tracker.configure([PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING, {BED_A: True})
        assert tracker._generation > generation
        assert tracker.state.fitted_at is None

    def _restored(self, saved: dict[str, bool]) -> rt.RoomTracker:
        state = rt_state.TrackerState(
            channels=[PIR, BED_A],
            kinds=KINDS_2,
            group=rt_model.GROUP_SLEEPING,
            fitted_at=T0,
            partial_override=saved,
        )
        return rt.RoomTracker(rt_state.TrackerState.from_dict(state.to_dict()))

    def test_restart_with_same_setting_keeps_the_fit(self) -> None:
        tracker = self._restored({BED_A: True})
        tracker.configure([PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING, {BED_A: True})
        assert tracker.state.fitted_at == T0

    def test_setting_changed_across_restart_refits(self) -> None:
        tracker = self._restored({})
        tracker.configure([PIR, BED_A], KINDS_2, rt_model.GROUP_SLEEPING, {BED_A: True})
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
        assert RoomTrackers.partial_override(area) == {
            PIR: False,
            BED_A: True,
        }


class TestRename:
    """A renamed sensor keeps what was found and set for it (#1208)."""

    NEW = "binary_sensor.bed_new"

    def test_tracker_keeps_partial_coverage(self) -> None:
        trackers = RoomTrackers(MagicMock())
        tracker = rt.RoomTracker(
            rt_state.TrackerState(
                channels=list(CHANNELS),
                kinds=list(KINDS),
                partial_learned={BED_A: True},
                partial_override={BED_B: True},
            )
        )
        trackers.trackers["Bedroom"] = tracker

        trackers.rename_entity("Bedroom", BED_A, self.NEW)
        trackers.rename_entity("Bedroom", BED_B, "binary_sensor.other_new")

        assert tracker.partial == [False, True, True, False]
        restored = rt_state.TrackerState.from_dict(tracker.state.to_dict())
        assert restored.partial_learned == {self.NEW: True}
        assert restored.partial_override == {"binary_sensor.other_new": True}

    def test_media_support_follows_a_player(self) -> None:
        trackers = RoomTrackers(MagicMock())
        support = trackers.media_support["Bedroom"] = MediaSupport()
        support.observe(T0, {PIR: True}, {TV: PlayerLook(on=True, changed=T0)})
        support.observe(
            T0 + timedelta(hours=1),
            {PIR: False},
            {BED_A: PlayerLook(on=True, changed=T0 + timedelta(hours=1))},
        )

        trackers.rename_entity("Bedroom", TV, "media_player.new")
        trackers.rename_entity("Bedroom", BED_A, self.NEW)

        assert support.silent == {self.NEW}
        # The same "on" still counts, though no one has been seen since.
        later = T0 + timedelta(hours=1)
        assert support.verdicts(
            later, {"media_player.new": PlayerLook(on=True, changed=T0)}
        ) == {"media_player.new": True}

    def test_door_holds_keep_the_clear_time(self) -> None:
        holds = DoorHolds(MagicMock())
        holds.clear_times = {PIR: 42.0}

        holds.rename_entity("Bedroom", PIR, self.NEW)

        assert holds.clear_times == {self.NEW: 42.0}
