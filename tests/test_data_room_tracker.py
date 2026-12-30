"""Tests for the room tracker: is anyone still in this room? (#743)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import gc
from typing import Any

import numpy as np
import pytest

from custom_components.area_occupancy.const import ROOM_TRACKER_CLEAR_DEFAULT
from custom_components.area_occupancy.time_utils import is_night
from custom_components.area_occupancy.tracker import (
    fit as rt_fit,
    history as rt_history,
    model as rt_model,
    room_tracker as rt,
    state as rt_state,
    thresholds as rt_thresholds,
)
from custom_components.area_occupancy.tracker.backfill import RoomInputs, Series, replay
from homeassistant.util import dt as dt_util

T0 = datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)
STEP = rt_model.STEP_SECONDS
PIR = "binary_sensor.room_motion_1"


def _steps(
    on: list[list[int]],
    edge: list[int],
    neighbour: list[int] | None = None,
    known: list[list[int]] | None = None,
    neighbour_known: list[int] | None = None,
) -> rt_model.Steps:
    total = len(edge)
    return rt_model.Steps(
        on=np.array(on, dtype=np.int8).reshape(len(on), total),
        edge=np.array(edge, dtype=np.int8),
        neighbour=np.array(neighbour or [0] * total, dtype=np.int8),
        night=np.zeros(total, dtype=np.int8),
        observed=np.ones(total, dtype=np.int8),
        known=None if known is None else np.array(known, dtype=bool),
        neighbour_known=(
            None if neighbour_known is None else np.array(neighbour_known, dtype=bool)
        ),
    )


def adapt(
    tracker: rt.RoomTracker,
    now: datetime,
    sleep_start: str | None,
    sleep_end: str | None,
) -> dict[str, Any]:
    """Snapshot, fit and apply in one go; returns the summary."""
    job = tracker.snapshot()
    tracker.apply_adapt(job, rt_fit.run_adapt(job, sleep_start, sleep_end), now)
    return tracker.summary()


class Room:
    """Drive a one-PIR room next to a hall, a step at a time."""

    def __init__(self, group: str = rt_model.GROUP_SLEEPING) -> None:
        self.tracker = rt.RoomTracker()
        self.tracker.configure([PIR], [rt_model.KIND_PIR], group)
        self.t = 0
        self.history: list[float] = []

    def step(
        self,
        *,
        pir: bool = False,
        hall: bool = False,
        door: bool = False,
        night: bool = False,
        has_doors: bool = True,
    ) -> float:
        self.tracker.observe(
            T0 + timedelta(seconds=self.t * STEP),
            channel_on={PIR: pir},
            doors_open=door,
            neighbour_present={"Hall": hall},
            night=night,
            has_doors=has_doors,
        )
        self.t += 1
        self.history.append(self.tracker.probability)
        return self.tracker.probability

    def quiet(self, minutes: float, **kwargs: bool) -> None:
        for _ in range(round(minutes * 60 / STEP)):
            self.step(**kwargs)

    def walk_in(self) -> None:
        """Through the hall and in, moving about for a few minutes."""
        self.step(hall=True)
        self.step(hall=True, pir=True)
        for i in range(30):  # 5 min of someone moving: the PIR on most of it
            self.step(pir=i % 6 != 5)

    def walk_out(self) -> None:
        """Up, across the room and out into the hall."""
        for _ in range(6):
            self.step(pir=True)
        self.step(pir=True, hall=True)
        for _ in range(3):
            self.step(hall=True)


class TestNight:
    def test_an_overnight_window_wraps_midnight(self) -> None:
        local = dt_util.get_default_time_zone()
        assert is_night(
            datetime(2026, 11, 20, 23, 30, tzinfo=local), "23:00:00", "07:00:00"
        )
        assert is_night(
            datetime(2026, 11, 21, 6, 30, tzinfo=local), "23:00:00", "07:00:00"
        )
        assert not is_night(
            datetime(2026, 11, 20, 12, 0, tzinfo=local), "23:00:00", "07:00:00"
        )

    @pytest.mark.parametrize(
        ("start", "end"),
        [(None, "07:00:00"), ("x", "07:00:00"), ("07:00:00", "07:00:00")],
    )
    def test_no_valid_window_is_never_night(self, start: str | None, end: str) -> None:
        assert not is_night(datetime(2026, 11, 20, 2, 0, tzinfo=UTC), start, end)


class TestSignal:
    def test_a_neighbour_lighting_up_counts_when_the_room_moved(self) -> None:
        on = np.array([[1, 1, 0]], dtype=bool)
        assert rt_model.signal_at(on, np.array([0, 0, 1], dtype=bool))

    def test_someone_walking_past_a_still_room_does_not_count(self) -> None:
        width = rt_model.SIGNAL_WINDOW_STEPS
        on = np.zeros((1, width), dtype=bool)
        edge = np.zeros(width, dtype=bool)
        edge[-1] = True
        assert not rt_model.signal_at(on, edge)

    def test_leaving_after_sitting_still_counts_from_the_quiet_moment(self) -> None:
        # Quiet for 150 s, then the hall lights up: the room went quiet
        # within the last 180 s, but its own sensors were active only
        # 150 s ago, beyond the 120 s gate.
        on = np.zeros((1, rt_model.SIGNAL_WINDOW_STEPS), dtype=bool)
        quiet_at = rt_model.SIGNAL_WINDOW_STEPS - 15
        on[0, :quiet_at] = True
        edge = np.zeros(rt_model.SIGNAL_WINDOW_STEPS, dtype=bool)
        edge[-1] = True
        assert not rt_model.signal_at(on, edge)
        # Within the gate it counts.
        on[0, : rt_model.SIGNAL_WINDOW_STEPS - 10] = True
        assert rt_model.signal_at(on, edge)

    def test_the_offline_series_matches_the_live_step(self) -> None:
        rng = np.random.default_rng(7)
        total = 600
        on = (rng.random((2, total)) < 0.3).astype(np.int8)
        edge = (rng.random(total) < 0.05).astype(np.int8)
        series = rt_model.signal_series(_steps(on.tolist(), edge.tolist()))
        for t in range(total):
            lo = max(t + 1 - rt_model.SIGNAL_WINDOW_STEPS, 0)
            assert series[t] == rt_model.signal_at(
                on[:, lo : t + 1].astype(bool), edge[lo : t + 1].astype(bool)
            )


class TestEmptyLabels:
    def test_between_a_departure_and_an_arrival_is_empty(self) -> None:
        total = 400
        pir = [0] * total
        edge = [0] * total
        for t in range(10, 20):  # a visit
            pir[t] = 1
        edge[22] = 1  # left
        for t in range(300, 310):  # the next visit, someone coming in
            pir[t] = 1
        edge[299] = 1
        labels = rt_fit.empty_labels(_steps([pir], edge), [0], sleeping=False)
        assert (labels[60:280] == 1).all()
        assert (labels[:20] == -1).all()

    def test_hours_of_silence_are_empty_but_not_a_night_in_a_bedroom(self) -> None:
        hour = round(3600 / STEP)
        total = 6 * hour
        pir = [1] * 10 + [0] * (total - 20) + [1] * 10
        living = rt_fit.empty_labels(_steps([pir], [0] * total), [0], sleeping=False)
        bedroom = rt_fit.empty_labels(_steps([pir], [0] * total), [0], sleeping=True)
        assert (living == 1).sum() > 4 * hour
        assert not (bedroom == 1).any()

    def test_empty_does_not_carry_across_a_restart(self) -> None:
        quiet = round(4 * 3600 / STEP)
        total = 10 + quiet + 5 + 20
        on = [1] * 10 + [0] * quiet + [0] * 5 + [1] * 20
        steps = _steps([on], [0] * total)
        steps.observed[10 + quiet : 10 + quiet + 5] = 0  # a restart
        labels = rt_fit.empty_labels(steps, [0], sleeping=False)
        # The silence is empty; whoever moves after the restart is not.
        assert labels[10 + quiet // 2] == 1
        assert (labels[10 + quiet + 5 :] == -1).all()

    def test_empty_carries_across_a_phantom_until_someone_comes_in(self) -> None:
        hour = round(3600 / STEP)
        quiet = 4 * hour
        total = quiet + 400
        pir = [1] * 5 + [0] * quiet + [0] * 395
        edge = [0] * total
        phantom = 5 + quiet + 50
        pir[phantom] = 1  # a stray trigger, no way in
        arrival = 5 + quiet + 200
        edge[arrival - 1] = 1
        pir[arrival] = 1
        labels = rt_fit.empty_labels(_steps([pir], edge), [0], sleeping=False)
        assert labels[phantom] == 1
        assert labels[arrival] == -1

    def test_an_unreadable_channel_does_not_make_a_quiet_label(self) -> None:
        quiet = round(5 * 3600 / STEP)
        total = quiet + 20
        pir = [1] * 10 + [0] * quiet + [1] * 10
        known = [[1] * total]
        known[0][10 + quiet // 2] = 0
        labels = rt_fit.empty_labels(
            _steps([pir], [0] * total, known=known), [0], sleeping=False
        )
        assert not (labels == 1).any()


class TestBehaviour:
    """What the shipped defaults must do: the reasons the tracker exists."""

    def test_someone_coming_in_occupies_the_room(self) -> None:
        room = Room()
        room.quiet(30)
        room.walk_in()
        assert room.tracker.probability > 0.5

    def test_a_sleeper_holds_the_room_all_night(self) -> None:
        room = Room()
        room.quiet(30)
        room.walk_in()
        start = len(room.history)
        room.quiet(6 * 60, night=True)  # six hours, not a twitch
        assert min(room.history[start:]) > 0.5

    def test_a_sleeper_holds_even_with_someone_moving_outside(self) -> None:
        room = Room()
        room.walk_in()
        room.quiet(60, night=True)
        start = len(room.history)
        for _ in range(4):  # the hall lights up now and then
            room.step(hall=True, night=True)
            room.quiet(20, night=True)
        assert min(room.history[start:]) > 0.5

    def test_someone_leaving_clears_the_room(self) -> None:
        # Below the clear level within a quarter of an hour of leaving (the
        # shipped "other" defaults: about 10 minutes, 0.8% at 15).
        room = Room(rt_model.GROUP_OTHER)
        room.walk_in()
        room.walk_out()
        room.quiet(15)
        assert room.tracker.probability < 0.05

    def test_a_stray_trigger_in_an_empty_room_is_not_a_person(self) -> None:
        room = Room(rt_model.GROUP_OTHER)
        room.quiet(60)
        for _ in range(5):  # one 45-50 s PIR hold, nobody came in
            room.step(pir=True)
        room.quiet(5)
        assert max(room.history[-40:]) < 0.5


class TestFit:
    def test_fixed_transitions_stay_fixed(self) -> None:
        rng = np.random.default_rng(3)
        total = 2000
        on = (rng.random((1, total)) < 0.2).astype(np.int8)
        edge = (rng.random(total) < 0.02).astype(np.int8)
        steps = _steps(on.tolist(), edge.tolist())
        start = rt_model.TrackerParams(
            rt_model.initial_transitions(), [rt_model.initial_emissions()]
        )
        fitted, smoothed = rt_fit.fit(start, steps, None, iterations=2)
        for key in range(4):
            fixed = rt_model._fixed_transitions(key, learn_quiet=True)  # noqa: SLF001
            for (i, j), value in fixed.items():
                # Arrivals with no cue are floored (#778), above the fixed value.
                if (
                    key < 2
                    and j == rt_model.ACTIVE
                    and i in (rt_model.EMPTY, rt_model.PHANTOM)
                ):
                    value = max(value, rt_model.ARRIVAL_FLOOR)
                assert fitted.transitions[key, i, j] == pytest.approx(value)
            assert fitted.transitions[key].sum(axis=1) == pytest.approx(
                np.ones(rt_model.STATES)
            )
        assert smoothed.shape == (total, rt_model.STATES)
        assert smoothed.sum(axis=1) == pytest.approx(np.ones(total))

    def test_labels_clamp_the_state(self) -> None:
        total = 200
        steps = _steps([[0] * total], [0] * total)
        labels = np.full(total, -1, dtype=np.int8)
        labels[50:100] = 1
        start = rt_model.TrackerParams(
            rt_model.initial_transitions(), [rt_model.initial_emissions()]
        )
        _, smoothed = rt_fit.fit(start, steps, labels, iterations=1)
        assert (rt_model.occupied_probability(smoothed[50:100]) < 1e-3).all()


def _fortnight(
    p_occ_occupied: float, p_occ_quiet: float
) -> tuple[np.ndarray, np.ndarray]:
    """Two weeks of steps, occupied 18:00-23:00 each day.

    Each visit has a quiet spell (someone still) in the middle.
    """
    day = round(86400 / STEP)
    total = rt_thresholds.THRESHOLD_LEARN_DAYS * day
    hindsight = np.zeros(total)
    p_occ = np.full(total, 0.01)
    for d in range(rt_thresholds.THRESHOLD_LEARN_DAYS):
        visit = slice(d * day + 18 * 360, d * day + 23 * 360)
        hindsight[visit] = 0.95
        p_occ[visit] = p_occ_occupied
        quiet = slice(d * day + 20 * 360, d * day + 21 * 360)
        p_occ[quiet] = p_occ_quiet
    return p_occ, hindsight


class TestLearnedThreshold:
    def test_hysteresis_holds_between_the_levels(self) -> None:
        p = np.array([0.1, 0.6, 0.3, 0.06, 0.04, 0.3, 0.7])
        assert rt_thresholds.hysteresis(p, 0.5, 0.05).tolist() == [
            False,
            True,
            True,
            True,
            False,
            False,
            True,
        ]

    def test_it_waits_for_a_fortnight(self) -> None:
        p_occ, hindsight = _fortnight(0.9, 0.2)
        half = p_occ.shape[0] // 2
        on, clear, reason = rt_thresholds.learn_levels(
            p_occ[:half],
            hindsight[:half],
            np.ones(half),
            slider=0.5,
            current_on=None,
            current_clear=None,
        )
        assert (on, clear) == (None, None)
        assert reason.startswith("collecting history")

    def test_a_quiet_spell_pulls_the_clear_level_down(self) -> None:
        # Someone still reads 0.2 for an hour each evening: a clear level
        # above that would clear them, so it steps down from the default.
        p_occ, hindsight = _fortnight(0.9, 0.04)
        on, clear, reason = rt_thresholds.learn_levels(
            p_occ,
            hindsight,
            np.ones(p_occ.shape[0]),
            slider=0.5,
            current_on=None,
            current_clear=None,
        )
        assert reason == ""
        assert clear is not None
        assert clear < rt_thresholds.CLEAR_DEFAULT
        assert (
            rt_thresholds.CLEAR_DEFAULT - clear
            <= rt_thresholds.THRESHOLD_MAX_STEP + 1e-9
        )
        assert on is not None
        assert abs(on - 0.5) <= rt_thresholds.THRESHOLD_MAX_STEP + 1e-9

    def test_the_switch_on_level_stays_near_the_slider(self) -> None:
        p_occ, hindsight = _fortnight(0.9, 0.2)
        on = 0.5
        for _ in range(8):  # beyond the band's reach at 0.02 a day
            on, _, _ = rt_thresholds.learn_levels(
                p_occ,
                hindsight,
                np.ones(p_occ.shape[0]),
                slider=0.5,
                current_on=on,
                current_clear=None,
            )
        assert on is not None
        assert 0.35 - 1e-9 <= on <= 0.65 + 1e-9

    def test_moving_the_slider_rebounds_but_does_not_reset(self) -> None:
        p_occ, hindsight = _fortnight(0.9, 0.2)
        on, _, _ = rt_thresholds.learn_levels(
            p_occ,
            hindsight,
            np.ones(p_occ.shape[0]),
            slider=0.8,
            current_on=0.4,
            current_clear=0.05,
        )
        assert on == pytest.approx(0.8 - rt_thresholds.THRESHOLD_BAND)

    def test_levels_survive_a_restart(self) -> None:
        state = rt_state.TrackerState(
            learned_on=0.43, learned_clear=0.03, threshold_reason=""
        )
        restored = rt_state.TrackerState.from_dict(state.to_dict())
        assert (restored.learned_on, restored.learned_clear) == (0.43, 0.03)
        with pytest.raises(ValueError, match="malformed"):
            rt_state.TrackerState.from_dict({**state.to_dict(), "learned_on": 1.5})


class TestHistory:
    def test_the_night_mask_ends_where_the_sleep_window_does(self) -> None:
        """The window's edge lands within a step, not up to a minute late."""
        local = dt_util.get_default_time_zone()
        history = rt_history.History()
        start = datetime(2026, 11, 21, 6, 59, 30, tzinfo=local)
        history.append(0, start, count=12)
        steps = history.steps(1, "23:00:00", "07:00:00")
        # 06:59:30, :40, :50 are night; 07:00:00 onwards isn't.
        assert steps.night.tolist() == [1, 1, 1] + [0] * 9

    def test_runs_are_encoded_and_unpacked(self) -> None:
        history = rt_history.History()
        quiet = rt_history._record([True, False], False, False)  # noqa: SLF001
        busy = rt_history._record([False, True], True, True)  # noqa: SLF001
        records = [quiet] * 3 + [busy]
        for i, record in enumerate(records):
            history.append(record, T0 + timedelta(seconds=i * STEP))
        assert history.runs == [[1, 3], [2 | 4 | 8, 1]]
        steps = history.steps(2, None, None)
        assert steps.on.tolist() == [[1, 1, 1, 0], [0, 0, 0, 1]]
        assert steps.edge.tolist() == [0, 0, 0, 1]
        assert steps.neighbour.tolist() == [0, 0, 0, 1]

    def test_readability_round_trips_and_legacy_records_are_readable(self) -> None:
        history = rt_history.History()
        history.append(
            rt_history._record([False], False, False),  # noqa: SLF001
            T0,
            readability=rt_history._readability_record([False], False),  # noqa: SLF001
        )
        restored = rt_history.History.from_dict(history.to_dict())
        steps = restored.steps(1, None, None)
        assert steps.known is not None
        assert not steps.known[0, 0]
        assert steps.neighbour_known is not None
        assert not steps.neighbour_known[0]

        legacy = rt_history.History(
            start=T0,
            runs=[[rt_history._record([False], False, False), 1]],  # noqa: SLF001
        )
        legacy_steps = legacy.steps(1, None, None)
        assert legacy_steps.known is not None
        assert legacy_steps.known[0, 0]
        assert legacy_steps.neighbour_known is not None
        assert legacy_steps.neighbour_known[0]

    def test_readability_storage_keeps_legacy_records_int64_compatible(self) -> None:
        """Store readability separately so older readers can unpack the step."""
        channels = 30
        history = rt_history.History()
        history.append(
            rt_history._record([False] * channels, False, True),  # noqa: SLF001
            T0,
            readability=rt_history._readability_record(  # noqa: SLF001
                [index == channels - 1 for index in range(channels)], True
            ),
        )
        stored = history.to_dict()
        assert stored["runs"] == [[1 << (channels + 1), 1]]
        assert stored["readability_runs"]
        assert np.asarray(
            [record for record, _ in stored["runs"]], dtype=np.int64
        ).tolist() == [1 << (channels + 1)]
        steps = rt_history.History.from_dict(stored).steps(channels, None, None)
        assert steps.known is not None
        assert not steps.known[:-1, 0].any()
        assert steps.known[-1, 0]
        assert steps.neighbour_known is not None and steps.neighbour_known[0]

    def test_appending_readability_after_legacy_steps_preserves_alignment(self) -> None:
        """Seed the sidecar with legacy-readable steps before new masks."""
        legacy = rt_history._record([False], False, False)  # noqa: SLF001
        history = rt_history.History(start=T0, runs=[[legacy, 2]])
        history.append(
            legacy,
            T0 + timedelta(seconds=2 * STEP),
            readability=rt_history._readability_record([False], False),  # noqa: SLF001
        )
        steps = history.steps(1, None, None)
        assert steps.known is not None
        assert steps.known[:, :2].all()
        assert not steps.known[0, 2]

    def test_only_the_last_fortnight_is_kept(self) -> None:
        history = rt_history.History()
        limit = round(rt_history.HISTORY_DAYS * 86400 / STEP)
        history.runs = [[0, limit]]
        history.readability_runs = [(None, limit)]
        history.start = T0
        history.append(1, T0 + timedelta(seconds=limit * STEP), readability=0)
        assert history.length == limit
        assert history.start == T0 + timedelta(seconds=STEP)
        assert history.readability_runs == [(None, limit - 1), (0, 1)]

    def test_round_trip(self) -> None:
        history = rt_history.History(start=T0, runs=[[3, 10], [rt_history._BREAK, 2]])  # noqa: SLF001
        assert rt_history.History.from_dict(history.to_dict()) == history


class TestTracker:
    def test_unreadable_channel_is_not_recorded_as_off(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        tracker.observe(
            T0,
            channel_on={PIR: None},
            doors_open=False,
            neighbour_present={},
            night=False,
            observed=True,
        )
        steps = tracker.state.history.steps(1, None, None)
        assert steps.observed[-1]
        assert steps.known is not None and not steps.known[0, -1]

    @pytest.mark.parametrize("second_look_seconds", [3, 12])
    def test_held_pir_remains_known_if_it_goes_unavailable_in_the_step(
        self, second_look_seconds: int
    ) -> None:
        """Keep held motion evidence known when its current read is missing."""
        other_pir = "binary_sensor.room_motion_2"
        tracker = rt.RoomTracker()
        tracker.configure(
            [PIR, other_pir],
            [rt_model.KIND_PIR, rt_model.KIND_PIR],
            rt_model.GROUP_OTHER,
        )
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        tracker.observe(
            T0,
            channel_on={PIR: True, other_pir: False},
            **look,
        )
        tracker.observe(
            T0 + timedelta(seconds=second_look_seconds),
            channel_on={PIR: None, other_pir: False},
            **look,
        )
        steps = tracker.state.history.steps(2, None, None)
        assert steps.on[0, -1]
        assert steps.known is not None and steps.known[0, -1]
        params = rt_model.default_params(
            rt_model.GROUP_OTHER, [rt_model.KIND_PIR, rt_model.KIND_PIR]
        )
        emissions = rt_model._emission_matrix(  # noqa: SLF001
            params, steps, kinds=[rt_model.KIND_PIR, rt_model.KIND_PIR]
        )
        steps.known[0, -1] = False
        without_held_evidence = rt_model._emission_matrix(  # noqa: SLF001
            params, steps, kinds=[rt_model.KIND_PIR, rt_model.KIND_PIR]
        )
        assert not np.allclose(emissions[-1], without_held_evidence[-1])

    def test_unknown_neighbour_baseline_is_not_an_onset(self) -> None:
        """A direct unknown-to-active neighbour read is not a rising edge."""
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        for index, neighbour in enumerate((None, True)):
            tracker.observe(
                T0 + timedelta(seconds=index * STEP),
                channel_on={PIR: False},
                doors_open=False,
                neighbour_present={"Hall": neighbour},
                night=False,
            )
        steps = tracker.state.history.steps(1, None, None)
        assert steps.edge.tolist() == [0, 0]
        assert steps.neighbour_known is not None
        assert steps.neighbour_known.tolist() == [False, True]

    def test_readable_neighbour_recovery_within_step_is_an_onset(self) -> None:
        """Use an earlier readable off look after an unknown step baseline."""
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        for seconds, neighbour in ((0, None), (1, False), (2, None), (3, True)):
            tracker.observe(
                T0 + timedelta(seconds=seconds),
                channel_on={PIR: False},
                doors_open=False,
                neighbour_present={"Hall": neighbour},
                night=False,
            )
        steps = tracker.state.history.steps(1, None, None)
        assert steps.edge.tolist() == [1]

    def test_neighbour_flicker_does_not_override_readable_step_baseline(self) -> None:
        """Do not count a false-to-true flicker after a step started active."""
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        for seconds, neighbour in (
            (0, True),
            (STEP, True),
            (STEP + 1, False),
            (STEP + 2, True),
        ):
            tracker.observe(
                T0 + timedelta(seconds=seconds),
                channel_on={PIR: False},
                doors_open=False,
                neighbour_present={"Hall": neighbour},
                night=False,
            )
        steps = tracker.state.history.steps(1, None, None)
        assert steps.edge.tolist() == [0, 0]

    def test_a_reading_after_an_unknown_one_counts_but_is_not_learned_from(
        self,
    ) -> None:
        params = rt_model.TrackerParams(
            rt_model.initial_transitions(), [rt_model.initial_emissions()]
        )
        steps = _steps([[0, 1]], [0, 0], known=[[0, 1]])
        emissions = rt_model._emission_matrix(params, steps)  # noqa: SLF001
        assert np.allclose(emissions[0], 1.0)
        assert not np.allclose(emissions[1], 1.0)

        fitted, _ = rt_fit.fit(params, steps, None, iterations=1, emission_prior=100)
        assert np.array_equal(fitted.emissions[0], params.emissions[0])

    def test_backfill_keeps_missing_channel_readings_unknown(self) -> None:
        inputs = RoomInputs(
            channels=[PIR],
            kinds=[rt_model.KIND_PIR],
            group=rt_model.GROUP_OTHER,
            channel_on={PIR: Series()},
            motion=[Series.from_changes([(T0, False)])],
        )
        tracker = replay(
            inputs,
            T0,
            T0,
            sleep_start=None,
            sleep_end=None,
        )
        steps = tracker.state.history.steps(1, None, None)
        assert steps.observed[-1]
        assert steps.known is not None and not steps.known[0, -1]

    def test_new_channels_start_the_room_over(self) -> None:
        room = Room()
        room.quiet(5)
        assert room.tracker.state.history.length > 0
        room.tracker.configure(
            ["binary_sensor.other"], [rt_model.KIND_PIR], rt_model.GROUP_SLEEPING
        )
        assert room.tracker.state.history.length == 0

    def test_a_gap_is_recorded_as_breaks_on_the_wall_clock(self) -> None:
        room = Room()
        room.walk_in()
        before = room.tracker.state.history.length
        room.t += round(600 / STEP)  # ten minutes unseen
        room.step()
        history = room.tracker.state.history
        assert history.length == before + round(600 / STEP) + 1
        assert history.runs[-2] == [rt_history._BREAK, round(600 / STEP)]  # noqa: SLF001
        # The step after a gap is an edge: a door may have opened unseen.
        steps = history.steps(1, None, None)
        assert steps.edge[-1] == 1

    def test_the_belief_carries_across_a_gap(self) -> None:
        room = Room()
        room.walk_in()
        room.quiet(10)
        held = room.tracker.probability
        room.t += round(600 / STEP)
        assert room.step() == pytest.approx(held, abs=0.05)

    def test_a_look_within_a_step_revises_it(self) -> None:
        # An arrival shows on the refresh it triggers, not the next tick.
        room = Room()
        room.quiet(10)
        empty = room.tracker.probability
        length = room.tracker.state.history.length
        at = T0 + timedelta(seconds=(room.t - 1) * STEP + 3)
        room.tracker.observe(
            at,
            channel_on={PIR: True},
            doors_open=True,
            neighbour_present={"Hall": False},
            night=False,
        )
        assert room.tracker.probability > empty
        history = room.tracker.state.history
        assert history.length == length
        assert history.steps(1, None, None).on[0, -1] == 1

    def test_looks_closer_than_a_step_keep_wall_clock_time(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        for seconds in range(0, 600, 3):  # a refresh every 3 s for 10 min
            tracker.observe(
                T0 + timedelta(seconds=seconds),
                channel_on={PIR: False},
                doors_open=False,
                neighbour_present={},
                night=False,
            )
        # The last look, at 597 s, is in step 60: steps 0 to 60.
        assert tracker.state.history.length == round(597 / STEP) + 1

    def test_a_restart_carries_the_belief_and_the_clock(self) -> None:
        room = Room()
        room.walk_in()
        room.quiet(10)
        held = room.tracker.probability
        restored = rt.RoomTracker(
            rt_state.TrackerState.from_dict(room.tracker.state.to_dict())
        )
        assert restored.probability == pytest.approx(held)
        length = restored.state.history.length
        restored.observe(
            T0 + timedelta(seconds=(room.t + 30) * STEP),  # 5 min later
            channel_on={PIR: False},
            doors_open=False,
            neighbour_present={"Hall": False},
            night=False,
        )
        assert restored.state.history.length == length + 31
        assert restored.state.history.steps(1, None, None).edge[-1] == 1

    def test_days_off_do_not_count_towards_the_week(self) -> None:
        job = self._week_job()
        steps_per_day = round(86400 / STEP)
        quiet = rt_history._record([False], False, False)  # noqa: SLF001
        visit = rt_history._record([True], False, False)  # noqa: SLF001
        job.history.runs = [
            [visit, 30],
            [quiet, 6 * steps_per_day],
            [rt_history._BREAK, 2 * steps_per_day],  # noqa: SLF001
            [visit, 30],
        ]
        result = rt_fit.run_adapt(job, None, None)
        assert result.engaged is False
        assert result.reason.startswith("collecting history")

    def test_a_fit_of_a_replaced_room_is_refused(self) -> None:
        room = Room()
        room.walk_in()
        job = room.tracker.snapshot()
        result = rt_fit.run_adapt(job, None, None)
        room.tracker.configure(
            ["binary_sensor.other"], [rt_model.KIND_PIR], rt_model.GROUP_OTHER
        )
        room.tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_SLEEPING)
        room.tracker.apply_adapt(job, result, T0)
        assert room.tracker.state.params is None
        assert room.tracker.state.fitted_at is None

    def test_held_through_a_silence_by_the_clear_level_is_stuck(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Up at 0.7 once, then 0.1 all through the silence: under 0.5, but
        # live it never falls below the 5% clear level, so the room is held.
        def held_at_ten_percent(
            params, emissions, keys, belief=rt_model.INITIAL_BELIEF
        ):
            out = np.zeros((emissions.shape[0], rt_model.STATES))
            out[:, rt_model.STILL] = 0.1
            out[:, rt_model.EMPTY] = 0.9
            out[:50, rt_model.STILL] = 0.7
            out[:50, rt_model.EMPTY] = 0.3
            return out

        monkeypatch.setattr(rt_fit, "forward", held_at_ten_percent)
        result = rt_fit.run_adapt(self._week_job(), None, None)
        assert result.engaged is False
        assert result.reason.startswith("stuck on")

    @pytest.mark.parametrize(
        ("sleeping", "hours"), [(False, 3), (True, 16)], ids=["daytime", "bedroom"]
    )
    def test_an_unobserved_step_breaks_a_long_silence(
        self, sleeping: bool, hours: int
    ) -> None:
        quiet_steps = round(hours * 3600 / rt_model.STEP_SECONDS)
        steps = _steps([[1, *([0] * quiet_steps)]], [0] * (quiet_steps + 1))
        if sleeping:
            steps.night[:] = 1  # a bedroom's long silence spans the night
        assert rt_fit.long_silences(steps, sleeping=sleeping).any()

        # Neither quiet spell on its own is long enough. Time offline must
        # not stitch them together and count against the room's tracker.
        steps.observed[quiet_steps // 2] = 0
        assert not rt_fit.long_silences(steps, sleeping=sleeping).any()

    def test_bedroom_daytime_silence_counts_after_three_hours(self) -> None:
        """#767: a lived-in bedroom never goes 16 h quiet; daytime 3 h does."""
        total = round(4 * 3600 / STEP)
        steps = _steps([[1] + [0] * (total - 1)], [0] * total)
        assert rt_fit.long_silences(steps, sleeping=True).any()

    def test_bedroom_silence_touching_the_night_needs_sixteen_hours(self) -> None:
        """A sleeper lying still all night isn't an empty room."""
        total = round(10 * 3600 / STEP)
        steps = _steps([[1] + [0] * (total - 1)], [0] * total)
        steps.night[total // 2 :] = 1
        assert not rt_fit.long_silences(steps, sleeping=True).any()
        assert rt_fit.long_silences(steps, sleeping=False).any()

    def test_a_silence_still_going_on_is_checked(self) -> None:
        total = round(5 * 3600 / STEP)
        steps = _steps([[1] * 10 + [0] * (total - 10)], [0] * total)
        mask = rt_fit.long_silences(steps, sleeping=False)
        assert mask.any()
        assert not mask[-rt_fit._QUIET_MARGIN_STEPS :].any()  # noqa: SLF001

    def test_an_unreadable_door_coming_back_open_is_not_an_opening(self) -> None:
        room = Room()
        room.step(door=True)
        room.quiet(1, door=True)
        for _ in range(3):
            room.tracker.observe(
                T0 + timedelta(seconds=room.t * STEP),
                channel_on={PIR: False},
                doors_open=None,
                neighbour_present={"Hall": False},
                night=False,
            )
            room.t += 1
        room.step(door=True)
        assert room.tracker.state.history.steps(1, None, None).edge[-1] == 0

    def test_unreadable_motion_is_unseen_not_quiet(self) -> None:
        room = Room()
        room.walk_in()
        length = room.tracker.state.history.length
        room.tracker.observe(
            T0 + timedelta(seconds=room.t * STEP),
            channel_on={PIR: False},
            doors_open=False,
            neighbour_present={"Hall": False},
            night=False,
            observed=False,
        )
        history = room.tracker.state.history
        assert history.length == length + 1
        assert history.runs[-1] == [rt_history._BREAK, 1]  # noqa: SLF001

    def test_an_unreadable_look_in_a_step_already_taken_leaves_it(self) -> None:
        room = Room()
        room.walk_in()
        before = [list(run) for run in room.tracker.state.history.runs]
        belief = room.tracker.belief
        room.tracker.observe(
            T0 + timedelta(seconds=(room.t - 1) * STEP),
            channel_on={PIR: False},
            doors_open=False,
            neighbour_present={"Hall": False},
            night=False,
            observed=False,
        )
        assert room.tracker.state.history.runs == before
        assert room.tracker.belief == belief

    def test_a_quiet_floor_never_breaks_a_row(self) -> None:
        room = Room()
        room.walk_in()
        room.quiet(5)
        steps = room.tracker.state.history.steps(1, None, None)
        prior = rt_model.default_params(rt_model.GROUP_OTHER, [rt_model.KIND_PIR])
        for key in range(4):
            row = prior.transitions[key, rt_model.ACTIVE]
            # No-signal keys: a very high quiet departure. Signal keys: a
            # row with little room left for the floor to rise into.
            row[:] = [0.05, 0.05, 0.9, 1e-7] if key < 2 else [0.0999, 0.8, 0.1, 1e-7]
        fitted, _ = rt_fit.fit(
            prior.copy(),
            steps,
            None,
            iterations=1,
            prior=prior,
            transition_prior=1e9,
        )
        assert (fitted.transitions >= 0).all()
        assert fitted.transitions.sum(axis=2) == pytest.approx(1.0)

    def test_a_rejected_fit_keeps_an_engaged_room(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_fit = rt_fit.fit

        def broken(*args, **kwargs):
            fitted, smoothed = real_fit(*args, **kwargs)
            fitted.transitions[0, 0, 0] = np.nan
            return fitted, smoothed

        monkeypatch.setattr(rt_fit, "fit", broken)
        job = self._week_job()
        job.engaged = True
        result = rt_fit.run_adapt(job, None, None)
        assert result.params is None
        assert result.engaged is True
        assert result.reason == ""

    def test_a_fit_taken_before_the_kinds_changed_is_refused(self) -> None:
        room = Room()
        room.walk_in()
        job = room.tracker.snapshot()
        result = rt_fit.run_adapt(job, None, None)
        room.tracker.configure([PIR], [rt_model.KIND_PRESENCE], rt_model.GROUP_SLEEPING)
        room.tracker.apply_adapt(job, result, T0)
        assert room.tracker.state.params is None

    def test_a_signal_never_makes_leaving_less_likely_than_quiet(self) -> None:
        params = rt_model.default_params(rt_model.GROUP_OTHER, [rt_model.KIND_PIR])
        # A start where the quiet departure rate is far above the signalled one.
        params.transitions[0, rt_model.ACTIVE, rt_model.EMPTY] = 0.02
        params.transitions[0, rt_model.ACTIVE, rt_model.ACTIVE] = 1.0 - (
            params.transitions[0, rt_model.ACTIVE].sum()
            - params.transitions[0, rt_model.ACTIVE, rt_model.ACTIVE]
        )
        params.transitions[2, rt_model.ACTIVE, rt_model.EMPTY] = 0.001
        params.transitions[2, rt_model.ACTIVE, rt_model.ACTIVE] = 1.0 - (
            params.transitions[2, rt_model.ACTIVE].sum()
            - params.transitions[2, rt_model.ACTIVE, rt_model.ACTIVE]
        )
        steps = _steps([[0] * 50], [0] * 50)
        fitted, _ = rt_fit.fit(params, steps, None, iterations=1, prior=params)
        t = fitted.transitions
        assert (
            t[2, rt_model.ACTIVE, rt_model.EMPTY]
            >= t[0, rt_model.ACTIVE, rt_model.EMPTY]
        )
        assert t[2, rt_model.ACTIVE].sum() == pytest.approx(1.0)

    def test_a_record_that_is_not_a_mapping_is_rejected(self) -> None:
        with pytest.raises(TypeError):
            rt_state.TrackerState.from_dict(None)  # type: ignore[arg-type]

    def test_a_bad_stored_belief_is_ignored(self) -> None:
        state = rt_state.TrackerState.from_dict({"belief": [1, "x", 0, 0]})
        assert state.belief is None

    def test_it_waits_for_a_week_of_history(self) -> None:
        room = Room()
        room.walk_in()
        room.quiet(60)
        summary = adapt(room.tracker, T0, "23:00:00", "07:00:00")
        assert summary["engaged"] is False
        assert summary["reason"].startswith("collecting history")
        assert room.tracker.state.params is not None

    @staticmethod
    def _week_job() -> rt_fit.AdaptJob:
        """Eight days of a room: a visit, all quiet, and a visit at the end."""
        steps_per_day = round(86400 / STEP)
        visit = rt_history._record([True], False, False)  # noqa: SLF001
        quiet = rt_history._record([False], False, False)  # noqa: SLF001
        history = rt_history.History(
            start=T0,
            runs=[[quiet, 10], [visit, 30], [quiet, 8 * steps_per_day], [visit, 30]],
        )
        defaults = rt_model.default_params(rt_model.GROUP_OTHER, [rt_model.KIND_PIR])
        return rt_fit.AdaptJob(
            channels=[PIR],
            kinds=[rt_model.KIND_PIR],
            group=rt_model.GROUP_OTHER,
            history=history,
            start=defaults.copy(),
            prior=defaults,
            warm=True,
        )

    def test_after_a_week_it_engages(self) -> None:
        result = rt_fit.run_adapt(self._week_job(), None, None)
        assert result.engaged is True
        assert result.empty_agreement is not None
        assert result.empty_agreement > 1 - rt_fit.STUCK_SHARE

    def test_levels_are_not_learned_yet(self) -> None:
        # Learned against the tracker's own hindsight, the clear level
        # climbed and doubled false clears; until #499 has a label that sees
        # them, the daily fit leaves both levels alone.
        job = self._week_job()
        job.learned_on, job.learned_clear = 0.4, 0.19
        result = rt_fit.run_adapt(job, None, None)
        assert (result.learned_on, result.learned_clear) == (None, None)
        assert result.threshold_reason.startswith("not learning yet")

    def test_bathrooms_have_their_own_defaults(self) -> None:
        bathroom = rt_model.default_params(rt_model.GROUP_BATHROOM, [rt_model.KIND_PIR])
        other = rt_model.default_params(rt_model.GROUP_OTHER, [rt_model.KIND_PIR])
        assert not np.allclose(bathroom.transitions, other.transitions)

    def test_a_tracker_holding_a_silent_room_is_stuck(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def always_occupied(params, emissions, keys, belief=rt_model.INITIAL_BELIEF):
            out = np.zeros((emissions.shape[0], rt_model.STATES))
            out[:, rt_model.STILL] = 1.0
            return out

        monkeypatch.setattr(rt_fit, "forward", always_occupied)
        result = rt_fit.run_adapt(self._week_job(), None, None)
        assert result.engaged is False
        assert result.reason.startswith("stuck on")

    def test_one_stuck_day_does_not_drop_an_engaged_room(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def always_occupied(params, emissions, keys, belief=rt_model.INITIAL_BELIEF):
            out = np.zeros((emissions.shape[0], rt_model.STATES))
            out[:, rt_model.STILL] = 1.0
            return out

        monkeypatch.setattr(rt_fit, "forward", always_occupied)
        job = self._week_job()
        job.engaged = True
        first = rt_fit.run_adapt(job, None, None)
        assert first.engaged is True
        assert first.stuck_days == 1
        job.stuck_days = first.stuck_days
        second = rt_fit.run_adapt(job, None, None)
        assert second.engaged is False
        assert second.reason.startswith("stuck on")

    def test_a_good_day_resets_the_stuck_run(self) -> None:
        job = self._week_job()
        job.engaged = True
        job.stuck_days = 1
        result = rt_fit.run_adapt(job, None, None)
        assert result.engaged is True
        assert result.stuck_days == 0

    def test_a_non_finite_fit_is_not_stored_or_engaged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_fit = rt_fit.fit

        def broken(*args, **kwargs):
            fitted, smoothed = real_fit(*args, **kwargs)
            fitted.transitions[0, 0, 0] = np.nan
            return fitted, smoothed

        monkeypatch.setattr(rt_fit, "fit", broken)
        result = rt_fit.run_adapt(self._week_job(), None, None)
        assert result.params is None
        assert result.engaged is False
        assert "non-finite" in result.reason

    def test_stuck_days_round_trip(self) -> None:
        state = rt_state.TrackerState(stuck_days=1)
        assert rt_state.TrackerState.from_dict(state.to_dict()).stuck_days == 1

    def test_the_saved_belief_follows_a_coast(self) -> None:
        room = Room()
        room.walk_in()
        before = list(room.tracker.state.belief or [])
        room.tracker._coast(500, False)  # noqa: SLF001
        assert tuple(room.tracker.state.belief or []) == room.tracker.belief
        assert room.tracker.state.belief != before

    def test_state_round_trip(self) -> None:
        room = Room()
        room.walk_in()
        adapt(room.tracker, T0, None, None)
        restored = rt_state.TrackerState.from_dict(room.tracker.state.to_dict())
        assert restored.channels == [PIR]
        assert restored.params is not None
        assert restored.params.transitions == pytest.approx(
            room.tracker.state.params.transitions
        )

    def test_malformed_params_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="malformed"):
            rt_model.TrackerParams.from_dict(
                {"transitions": [[0.5]], "emissions": []}, 1
            )


class TestDefaultsFile:
    def test_preloading_is_the_only_read(self, monkeypatch) -> None:
        """Once preloaded, a tracker's first step reads nothing from disk."""
        reads: list[str] = []

        class Fake:
            def read_text(self) -> str:
                reads.append("read")
                return '{"groups": {}}'

        monkeypatch.setattr(rt_model, "_DEFAULTS_FILE", Fake())
        rt_model._load_defaults.cache_clear()  # noqa: SLF001
        try:
            rt_model.preload_defaults()
            rt_model.default_params("living", [PIR])
            rt_model.default_params("living", [PIR])
            assert reads == ["read"]
        finally:
            rt_model._load_defaults.cache_clear()  # noqa: SLF001


class TestNoDoorOnset:
    """#777: in a room with no door sensor, its own onset is the entry cue."""

    def _record_edges(self, has_doors: bool) -> list[int]:
        room = Room()
        room.quiet(5, has_doors=has_doors)
        room.step(pir=True, has_doors=has_doors)  # no hall, no door: walked in unseen
        steps = room.tracker.state.history.steps(1, None, None)
        return steps.edge.tolist()

    def test_an_onset_after_quiet_is_an_edge_only_without_doors(self) -> None:
        assert self._record_edges(has_doors=False)[-1] == 1
        assert self._record_edges(has_doors=True)[-1] == 0

    def test_motion_that_keeps_going_is_not_a_new_edge(self) -> None:
        room = Room()
        room.quiet(5, has_doors=False)
        for _ in range(6):
            room.step(pir=True, has_doors=False)
        edges = room.tracker.state.history.steps(1, None, None).edge.tolist()
        assert edges[-6:] == [1, 0, 0, 0, 0, 0]

    def test_a_short_pause_is_not_a_new_entry(self) -> None:
        room = Room()
        room.quiet(5, has_doors=False)
        room.step(pir=True, has_doors=False)
        room.quiet(0.5, has_doors=False)  # 30 s: still in the room
        room.step(pir=True, has_doors=False)
        assert room.tracker.state.history.steps(1, None, None).edge.tolist()[-1] == 0

    @pytest.mark.parametrize("masked", [False, True])
    def test_media_activity_after_quiet_is_not_a_doorless_entry(
        self, masked: bool
    ) -> None:
        media = "media_player.room_tv"
        tracker = rt.RoomTracker()
        tracker.configure([media], [rt_model.KIND_MEDIA], rt_model.GROUP_OTHER)
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        for i in range(12):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={media: False},
                has_doors=False,
                masked=masked,
                **look,
            )
        tracker.observe(
            T0 + timedelta(seconds=12 * STEP),
            channel_on={media: True},
            has_doors=False,
            **look,
        )
        edges = tracker.state.history.steps(1, None, None).edge.tolist()
        assert edges[-1] == 0

    def test_active_media_does_not_reset_motion_quiet(self) -> None:
        media = "media_player.room_tv"
        tracker = rt.RoomTracker()
        tracker.configure(
            [PIR, media], [rt_model.KIND_PIR, rt_model.KIND_MEDIA], rt_model.GROUP_OTHER
        )
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        for i in range(12):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: False, media: True},
                has_doors=False,
                **look,
            )
        tracker.observe(
            T0 + timedelta(seconds=12 * STEP),
            channel_on={PIR: True, media: True},
            has_doors=False,
            **look,
        )
        edges = tracker.state.history.steps(2, None, None).edge.tolist()
        assert edges[-1] == 1

    def test_media_activity_in_a_revised_step_is_not_a_doorless_entry(self) -> None:
        media = "media_player.room_tv"
        tracker = rt.RoomTracker()
        tracker.configure(
            [PIR, media], [rt_model.KIND_PIR, rt_model.KIND_MEDIA], rt_model.GROUP_OTHER
        )
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        for i in range(12):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: False, media: False},
                has_doors=False,
                **look,
            )
        start = T0 + timedelta(seconds=12 * STEP)
        tracker.observe(
            start,
            channel_on={PIR: False, media: False},
            has_doors=False,
            **look,
        )
        tracker.observe(
            start + timedelta(seconds=3),
            channel_on={PIR: False, media: True},
            has_doors=False,
            **look,
        )
        edges = tracker.state.history.steps(2, None, None).edge.tolist()
        assert edges[-1] == 0

    def test_a_player_held_off_then_released_in_the_same_step_is_not_an_entry(
        self,
    ) -> None:
        # Quiet, then the player starts while away (held off), and away ends
        # within the same 10 s step: the later look revises that step.
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_MEDIA], rt_model.GROUP_OTHER)
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        for i in range(12):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: False},
                has_doors=False,
                **look,
            )
        start = T0 + timedelta(seconds=12 * STEP)
        tracker.observe(
            start, channel_on={PIR: False}, has_doors=False, masked=True, **look
        )
        tracker.observe(
            start + timedelta(seconds=3),
            channel_on={PIR: True},
            has_doors=False,
            **look,
        )
        edges = tracker.state.history.steps(1, None, None).edge.tolist()
        assert edges[-1] == 0

    def test_motion_in_a_revised_step_with_a_held_off_player_is_an_entry(
        self,
    ) -> None:
        # A PIR comes on later in the step, as a player starts while away:
        # the motion is a real onset even though the player is held off.
        media = "media_player.room_tv"
        tracker = rt.RoomTracker()
        tracker.configure(
            [PIR, media], [rt_model.KIND_PIR, rt_model.KIND_MEDIA], rt_model.GROUP_OTHER
        )
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        for i in range(30):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: False, media: False},
                has_doors=False,
                **look,
            )
        start = T0 + timedelta(seconds=30 * STEP)
        tracker.observe(
            start, channel_on={PIR: False, media: False}, has_doors=False, **look
        )
        tracker.observe(
            start + timedelta(seconds=3),
            channel_on={PIR: True, media: False},
            has_doors=False,
            masked=True,
            **look,
        )
        edges = tracker.state.history.steps(2, None, None).edge.tolist()
        assert edges[-1] == 1


class TestPassagewayArrival:
    """#1070: a hallway's own door isn't how most people come in.

    Its sensor is often on the front door, and people walk in from rooms
    whose sensors were on already, so neither a door nor a neighbour gives
    a cue.
    """

    @staticmethod
    def _edge(group: str, *, hall: bool, quiet: float = 5) -> int:
        """The edge at motion after a quiet spell beside a steady neighbour."""
        room = Room(group)
        room.quiet(5, hall=hall)
        room.step(pir=True, hall=hall)
        room.quiet(quiet, hall=hall)
        room.step(pir=True, hall=hall)
        return room.tracker.state.history.steps(1, None, None).edge.tolist()[-1]

    def test_an_onset_beside_an_active_neighbour_is_an_edge(self) -> None:
        assert self._edge(rt_model.GROUP_PASSAGEWAY, hall=True) == 1

    def test_motion_with_nobody_next_door_stays_suspect(self) -> None:
        assert self._edge(rt_model.GROUP_PASSAGEWAY, hall=False) == 0

    def test_a_short_pause_is_not_a_new_arrival(self) -> None:
        assert self._edge(rt_model.GROUP_PASSAGEWAY, hall=True, quiet=0.5) == 0

    @pytest.mark.parametrize(
        "group",
        [rt_model.GROUP_SLEEPING, rt_model.GROUP_BATHROOM, rt_model.GROUP_OTHER],
    )
    def test_other_rooms_still_need_their_door(self, group: str) -> None:
        assert self._edge(group, hall=True) == 0

    def test_an_unreadable_neighbour_is_not_an_active_one(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_PASSAGEWAY)
        for i in range(31):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: i == 30},
                doors_open=False,
                neighbour_present={"Living": None},
                night=False,
            )
        assert tracker.state.history.steps(1, None, None).edge.tolist()[-1] == 0

    def test_a_look_within_the_step_counts_too(self) -> None:
        # Live, the sensor coming on refreshes the coordinator mid-step.
        room = Room(rt_model.GROUP_PASSAGEWAY)
        room.quiet(5, hall=True)
        room.tracker.observe(
            T0 + timedelta(seconds=(room.t - 1) * STEP + 3),
            channel_on={PIR: True},
            doors_open=False,
            neighbour_present={"Hall": True},
            night=False,
        )
        assert room.tracker.state.history.steps(1, None, None).edge.tolist()[-1] == 1

    def test_a_hallway_that_learned_phantoms_switches_on(self) -> None:
        # Fitted as the reported hallway was: with no cue, motion there is a
        # phantom several times more often than an arrival.
        room = Room(rt_model.GROUP_PASSAGEWAY)
        params = room.tracker.defaults.copy()
        for key in (0, 1):
            params.transitions[key, rt_model.EMPTY] = [0.001, 0.0, 0.991, 0.008]
        params.emissions[0][rt_model.PHANTOM, :, 0] = 0.5
        room.tracker.state.params = params
        room.quiet(10, hall=True)
        assert room.step(pir=True, hall=True) > 0.5
        assert room.tracker.belief[rt_model.PHANTOM] < 0.5


class TestTiePhantom:
    """#777: a presence channel is no evidence for a phantom."""

    def test_presence_rows_follow_empty_and_others_are_untouched(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure(
            ["binary_sensor.pc", PIR],
            [rt_model.KIND_PRESENCE, rt_model.KIND_PIR],
            rt_model.GROUP_OTHER,
        )
        params = tracker.params
        assert np.array_equal(
            params.emissions[0][rt_model.PHANTOM], params.emissions[0][rt_model.EMPTY]
        )
        pir = params.emissions[1]
        assert not np.array_equal(pir[rt_model.PHANTOM], pir[rt_model.EMPTY])


class TestNoDoorOnsetEdges:
    """#777 review: the cue needs seen quiet, and a revise uses the current setting."""

    def _tracker(self) -> rt.RoomTracker:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        return tracker

    def _look(self, tracker: rt.RoomTracker, t: float, pir: bool, **kwargs) -> None:
        tracker.observe(
            T0 + timedelta(seconds=t),
            channel_on={PIR: pir},
            doors_open=None,
            neighbour_present={},
            night=False,
            **kwargs,
        )

    def test_an_outage_is_not_quiet(self) -> None:
        tracker = self._tracker()
        for i in range(3):
            self._look(tracker, i * STEP, False, has_doors=False)
        for i in range(3, 10):  # 70 s the sensors can't be read
            self._look(tracker, i * STEP, False, has_doors=False, observed=False)
        self._look(tracker, 10 * STEP, True, has_doors=False)
        steps = tracker.state.history.steps(1, None, None)
        assert steps.edge.tolist()[-1] == 0

    def test_a_revise_uses_the_current_door_setting(self) -> None:
        tracker = self._tracker()
        for i in range(10):
            self._look(tracker, i * STEP, False, has_doors=True)
        self._look(tracker, 10 * STEP, False, has_doors=True)
        length = tracker.state.history.length
        # Later in the same step: the door sensor was removed, and motion starts.
        self._look(tracker, 10 * STEP + 3, True, has_doors=False)
        assert tracker.state.history.length == length  # revised, not a new step
        steps = tracker.state.history.steps(1, None, None)
        assert steps.edge.tolist()[-1] == 1

    def test_new_channels_start_the_quiet_count_again(self) -> None:
        tracker = self._tracker()
        for i in range(8):
            self._look(tracker, i * STEP, False, has_doors=False)
        tracker.configure(
            [PIR, "binary_sensor.other"], [rt_model.KIND_PIR] * 2, rt_model.GROUP_OTHER
        )
        on = {PIR: False, "binary_sensor.other": False}
        tracker.observe(
            T0 + timedelta(seconds=8 * STEP),
            channel_on=on,
            doors_open=None,
            neighbour_present={},
            night=False,
            has_doors=False,
        )
        on[PIR] = True
        tracker.observe(
            T0 + timedelta(seconds=9 * STEP),
            channel_on=on,
            doors_open=None,
            neighbour_present={},
            night=False,
            has_doors=False,
        )
        steps = tracker.state.history.steps(2, None, None)
        assert steps.edge.tolist()[-1] == 0


class TestPhantomBounds:
    """#778: phantom can't hold a person, and a missed arrival is recoverable."""

    def _params(self) -> rt_model.TrackerParams:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        params = tracker.params.copy()
        params.transitions[0][rt_model.EMPTY] = [0.0, 0.0, 0.999, 0.001]
        params.transitions[0][rt_model.PHANTOM] = [0.0, 0.0, 0.02, 0.98]
        params.emissions[0][rt_model.PHANTOM, 0, 1] = 0.95  # fitted above active's
        return params

    def test_arrivals_are_floored_and_rows_still_sum_to_one(self) -> None:
        params = self._params()
        params.transitions[1][rt_model.EMPTY] = [
            0.0,
            0.0,
            0.0,
            1.0,
        ]  # nothing on the diagonal
        params = rt_model.floor_arrival(params)
        for key in range(4):
            m = params.transitions[key]
            assert m[rt_model.EMPTY, rt_model.ACTIVE] >= rt_model.ARRIVAL_FLOOR
            assert m[rt_model.PHANTOM, rt_model.ACTIVE] >= rt_model.ARRIVAL_FLOOR
            assert np.allclose(m.sum(axis=1), 1.0)

    def test_continued_activity_never_favours_phantom(self) -> None:
        params = rt_model.tie_phantom(self._params(), [rt_model.KIND_PIR])
        table = params.emissions[0]
        assert (table[rt_model.PHANTOM, :, 1] <= table[rt_model.ACTIVE, :, 1]).all()

    def test_a_tracker_uses_the_bounded_values(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_OTHER)
        tracker.state.params = self._params()
        params = tracker.params
        assert (
            params.transitions[0][rt_model.EMPTY, rt_model.ACTIVE]
            >= rt_model.ARRIVAL_FLOOR
        )
        table = params.emissions[0]
        assert table[rt_model.PHANTOM, 0, 1] <= table[rt_model.ACTIVE, 0, 1]

    def test_a_cue_never_makes_an_arrival_less_likely(self) -> None:
        params = rt_model.floor_arrival(self._params())
        for night in (0, 1):
            quiet, cued = params.transitions[night], params.transitions[2 + night]
            for source in (rt_model.EMPTY, rt_model.PHANTOM):
                assert cued[source, rt_model.ACTIVE] >= quiet[source, rt_model.ACTIVE]


class TestStillUnderAHeldSensor:
    """Someone sitting still under a sensor that stays on keeps the room (#850).

    With the shipped values, a quiet PIR beside a held sensor read as the
    room emptying, and in the "other" group at night a held presence sensor
    was itself evidence of empty: the room cleared within minutes.
    """

    MMWAVE = "binary_sensor.room_mmwave"

    def _sit(self, kind: str, group: str, *, night: bool) -> list[float]:
        """Walk in (a minute of PIR), then sit still under the held sensor."""
        tracker = rt.RoomTracker()
        tracker.configure([PIR, self.MMWAVE], [rt_model.KIND_PIR, kind], group)
        out = []
        for i in range(int(3600 / STEP)):
            t = i * STEP
            tracker.observe(
                T0 + timedelta(seconds=t),
                channel_on={PIR: 300 <= t < 360, self.MMWAVE: t >= 300},
                doors_open=False,
                neighbour_present={"hall": 290 <= t < 310},
                night=night,
                has_doors=False,
            )
            out.append(tracker.probability)
        return out

    @pytest.mark.parametrize("kind", [rt_model.KIND_PRESENCE, rt_model.KIND_PIR])
    @pytest.mark.parametrize(
        "group",
        [rt_model.GROUP_OTHER, rt_model.GROUP_SLEEPING, rt_model.GROUP_BATHROOM],
    )
    @pytest.mark.parametrize("night", [False, True])
    def test_the_room_stays_occupied(self, kind: str, group: str, night: bool) -> None:
        probability = self._sit(kind, group, night=night)
        # From 15 minutes in to the end of the hour.
        assert min(probability[int(900 / STEP) :]) > 0.5

    def test_a_quiet_pir_beside_a_held_channel_says_nothing(self) -> None:
        on = np.array([[1, 0, 0, 0], [0, 1, 1, 0]])
        ignored = rt_model.off_beside_held_ignored(
            on, [rt_model.KIND_PIR, rt_model.KIND_PRESENCE]
        )
        # Held from the third step (on then and before), until it goes off.
        assert ignored[0].tolist() == [False, False, True, False]
        assert not ignored[1].any()  # the PIR never held, so nothing to ignore

    def test_a_quiet_presence_beside_a_held_one_says_nothing(self) -> None:
        """A mmWave dropping out beside a PC held in use (#945)."""
        on = np.array([[1, 1, 1, 1, 0], [1, 0, 1, 0, 0]])
        kinds = [rt_model.KIND_PRESENCE, rt_model.KIND_PRESENCE]
        ignored = rt_model.off_beside_held_ignored(on, kinds)
        # Wherever the PC is held (on then and before); its "on" steps never
        # read the mask.
        assert ignored[1].tolist() == [False, True, True, True, False]
        assert not ignored[0].any()

    def test_media_off_beside_a_held_sensor_still_counts(self) -> None:
        on = np.array([[1, 1, 1], [0, 0, 0]])
        ignored = rt_model.off_beside_held_ignored(
            on, [rt_model.KIND_PRESENCE, rt_model.KIND_MEDIA]
        )
        assert not ignored[1].any()

    def test_a_pir_holding_itself_on_silences_nothing(self) -> None:
        on = np.array([[1, 1, 1], [0, 0, 0]])
        ignored = rt_model.off_beside_held_ignored(
            on, [rt_model.KIND_PIR, rt_model.KIND_PIR]
        )
        assert not ignored[0].any()  # it's on, nothing to silence
        assert ignored[1].tolist() == [False, True, True]

    @pytest.mark.parametrize("kind", [rt_model.KIND_PRESENCE, rt_model.KIND_PIR])
    def test_a_held_sensor_never_favours_empty(self, kind: str) -> None:
        for group in (
            rt_model.GROUP_OTHER,
            rt_model.GROUP_PASSAGEWAY,
            rt_model.GROUP_SLEEPING,
        ):
            table = rt_model.tie_phantom(rt_model.default_params(group, [kind]), [kind])
            table = table.emissions[0]
            for state in (rt_model.ACTIVE, rt_model.STILL):
                assert (table[state, :, 1] >= table[rt_model.EMPTY, :, 1]).all()

    def test_media_keeps_its_learned_values(self) -> None:
        before = rt_model.default_params(
            rt_model.GROUP_OTHER, [rt_model.KIND_MEDIA]
        ).emissions[0]
        after = rt_model.tie_phantom(
            rt_model.default_params(rt_model.GROUP_OTHER, [rt_model.KIND_MEDIA]),
            [rt_model.KIND_MEDIA],
        ).emissions[0]
        assert np.array_equal(before[rt_model.STILL], after[rt_model.STILL])


class TestFlappingPresenceBesideAHeldOne:
    """A study with a PC-in-use sensor and a mmWave that drops out (#945).

    The values are a real study's fit, from its stored tracker: on 2026.12.2
    the room flipped about 25 times in 6 hours while someone sat at the desk.
    Each mmWave dropout was strong evidence of empty (p(off | active, held)
    about 0.003 against 0.15 empty), and the PC held in use added almost
    nothing back (0.99999 against 0.977).
    """

    PC = "binary_sensor.pc_in_use"
    MMWAVE = "binary_sensor.study_mmwave"
    TRANSITIONS = [
        [
            [0.9852218340122247, 0.009183109974168926, 0.005594956013606374, 1e-07],
            [0.011970725604715288, 0.9867817831620095, 0.0012473912332753854, 1e-07],
            [0.001, 1e-07, 0.9973485193707876, 0.0016513806292124972],
            [0.001, 1e-07, 0.042205831524188726, 0.9567940684758112],
        ],
        [
            [0.9898794180960557, 0.00965593414312838, 0.0004645477608159031, 1e-07],
            [0.0027523272045825546, 0.9967300019774943, 0.0005175708179231942, 1e-07],
            [0.001, 1e-07, 0.997577683247764, 0.0014222167522360035],
            [0.001, 1e-07, 0.06904620426877166, 0.9299536957312284],
        ],
        [
            [0.8937902924413165, 0.017416876054393095, 0.0887927315042905, 1e-07],
            [0.013486187629926781, 0.9671062784369756, 0.01940743393309768, 1e-07],
            [0.19487812672560084, 1e-07, 0.689619597384727, 0.11550217588967217],
            [0.001, 1e-07, 0.030904150860409544, 0.9680957491395906],
        ],
        [
            [0.8011622903646152, 0.012586491924115853, 0.18625111771126895, 1e-07],
            [0.0026616068036483917, 0.9505021374840444, 0.04683615571230729, 1e-07],
            [0.2901030319130904, 1e-07, 0.7013131564550086, 0.008583711631900972],
            [0.001, 1e-07, 0.07521181137436381, 0.9237880886256362],
        ],
    ]
    PC_EMISSIONS = [
        [
            [0.987858421280631, 0.9999972497252894],
            [0.740857247217581, 0.9266146656360446],
        ],
        [
            [0.5491273720695775, 0.9999943962135904],
            [0.4999924789865486, 0.9266146656360446],
        ],
        [
            [0.0004601749772293269, 0.9767937783711486],
            [1.3146849953861627e-05, 0.9266146656360446],
        ],
        [
            [0.0004601749772293269, 0.9767937783711486],
            [1.3146849953861627e-05, 0.9266146656360446],
        ],
    ]
    MMWAVE_EMISSIONS = [
        [
            [0.9978461801439834, 0.9970787240035512],
            [0.7421911701308468, 0.9265239716337328],
        ],
        [
            [0.5489220347235179, 0.9995821859195622],
            [0.500000249408712, 0.9263371923416033],
        ],
        [
            [0.0019216295531849581, 0.8474300954585113],
            [1.3168728049439763e-05, 0.9260258852140242],
        ],
        [
            [0.0019216295531849581, 0.8474300954585113],
            [1.3168728049439763e-05, 0.9260258852140242],
        ],
    ]

    def _tracker(self) -> rt.RoomTracker:
        tracker = rt.RoomTracker()
        tracker.configure(
            [self.PC, self.MMWAVE],
            [rt_model.KIND_PRESENCE, rt_model.KIND_PRESENCE],
            rt_model.GROUP_OTHER,
        )
        tracker.state.params = rt_model.TrackerParams(
            np.asarray(self.TRANSITIONS),
            [np.asarray(self.PC_EMISSIONS), np.asarray(self.MMWAVE_EMISSIONS)],
        )
        return tracker

    def _run(self, pc, mmwave, seconds: int) -> list[float]:
        tracker = self._tracker()
        out = []
        for i in range(int(seconds / STEP)):
            t = i * STEP
            tracker.observe(
                T0 + timedelta(seconds=t),
                channel_on={self.PC: pc(t), self.MMWAVE: mmwave(t)},
                doors_open=False,
                neighbour_present={"hall": 50 <= t < 70},
                night=False,
                has_doors=False,
            )
            out.append(tracker.probability)
        return out

    def test_the_room_stays_occupied_at_the_desk(self) -> None:
        """At the PC for an hour; the mmWave drops out for 30 s every 2 minutes."""
        probability = self._run(
            pc=lambda t: t >= 60,
            mmwave=lambda t: t >= 60 and (t % 120) >= 30,
            seconds=3600,
        )
        assert min(probability[int(300 / STEP) :]) > ROOM_TRACKER_CLEAR_DEFAULT

    def test_the_room_still_clears_once_both_go_quiet(self) -> None:
        """Leave after 30 minutes: PC idle, mmWave quiet."""
        probability = self._run(
            pc=lambda t: 60 <= t < 1800,
            mmwave=lambda t: 60 <= t < 1800 and (t % 120) >= 30,
            seconds=3600,
        )
        assert probability[-1] < ROOM_TRACKER_CLEAR_DEFAULT


class TestShortPulses:
    """A PIR pulse shorter than a step still counts for it (#841).

    Steps are 10 s, centred on the tick (``History.slot_of`` rounds). Live,
    the coordinator looks every tick and on every sensor change. A pulse of a
    few seconds used to be on at one look and off at the next in the same
    step, and the later look replaced it: the step read quiet. The cases are
    the ones reported on #841, around the tick at 1200 s.
    """

    PRESENCE = "binary_sensor.room_presence"

    def _live(
        self, changes: list[tuple[float, bool]], *, kind: str = rt_model.KIND_PIR
    ) -> rt.RoomTracker:
        """Ticks every step to 1230 s, plus a look on every change."""
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [kind], rt_model.GROUP_BATHROOM)
        looks = sorted({i * STEP for i in range(124)} | {t for t, _ in changes})
        for t in looks:
            state = False
            for at, value in changes:
                if at <= t:
                    state = value
            tracker.observe(
                T0 + timedelta(seconds=t),
                channel_on={PIR: state},
                doors_open=False,
                neighbour_present={},
                night=False,
            )
        return tracker

    @staticmethod
    def _bits(tracker: rt.RoomTracker) -> list[int]:
        return tracker.state.history.steps(1, None, None).on[0].tolist()

    def test_a_pulse_across_a_tick_is_kept(self) -> None:
        # On 1198.4 s, off 1202.6 s: both inside the step at 1200 s.
        tracker = self._live([(1198.364, True), (1202.561, False)])
        assert self._bits(tracker)[120] == 1

    def test_a_pulse_between_ticks_is_kept_in_each_step_it_touched(self) -> None:
        # On 1203.9 s (step 120), off 1208.1 s (step 121).
        tracker = self._live([(1203.938, True), (1208.135, False)])
        bits = self._bits(tracker)
        assert bits[120] == 1
        assert bits[121] == 1
        assert bits[122] == 0

    def test_a_presence_channel_keeps_its_latest_look(self) -> None:
        # A presence sensor dropping out briefly inside a step isn't held on.
        tracker = self._live(
            [(1198.4, True), (1202.6, False)], kind=rt_model.KIND_PRESENCE
        )
        assert self._bits(tracker)[120] == 0

    def test_nothing_carries_across_an_unseen_gap(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_BATHROOM)
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        tracker.observe(T0, channel_on={PIR: True}, **look)
        tracker.observe(T0 + timedelta(seconds=STEP), channel_on={PIR: True}, **look)
        # 60 s unseen, then the PIR reads off.
        tracker.observe(
            T0 + timedelta(seconds=8 * STEP), channel_on={PIR: False}, **look
        )
        assert self._bits(tracker)[-1] == 0

    def test_an_unreadable_look_in_the_step_clears_the_carry(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_BATHROOM)
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        tracker.observe(T0, channel_on={PIR: True}, **look)
        tracker.observe(
            T0 + timedelta(seconds=2), channel_on={PIR: False}, observed=False, **look
        )
        tracker.observe(T0 + timedelta(seconds=STEP), channel_on={PIR: False}, **look)
        assert self._bits(tracker)[-1] == 0

    def test_a_whole_step_reading_does_not_carry_into_live(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure([PIR], [rt_model.KIND_PIR], rt_model.GROUP_BATHROOM)
        look = {"doors_open": False, "neighbour_present": {}, "night": False}
        # A replay step that saw a pulse, then a live look with the PIR off.
        tracker.observe(T0, channel_on={PIR: True}, whole_step=True, **look)
        tracker.observe(T0 + timedelta(seconds=STEP), channel_on={PIR: False}, **look)
        assert self._bits(tracker)[-1] == 0

    def test_the_replay_matches_live(self) -> None:
        for changes in (
            [(1198.364, True), (1202.561, False)],
            [(1203.938, True), (1208.135, False)],
            [(1201.0, True), (1204.0, False)],
            # Changes exactly on a window's edge (step 120 spans 1195-1205).
            [(1200.0, True), (1205.0, False)],
            [(1195.0, True), (1201.0, False)],
        ):
            live = self._live(changes)
            pir = Series.from_changes(
                [(T0 + timedelta(seconds=t), v) for t, v in changes], before=False
            )
            rebuilt = replay(
                RoomInputs(
                    channels=[PIR],
                    kinds=[rt_model.KIND_PIR],
                    group=rt_model.GROUP_BATHROOM,
                    channel_on={PIR: pir},
                    motion=[pir],
                ),
                T0,
                T0 + timedelta(seconds=123 * STEP),
                sleep_start=None,
                sleep_end=None,
            )
            assert self._bits(rebuilt) == self._bits(live), changes


class TestTicksOnTheClock:
    """Live ticks don't drift into one-step breaks (#879)."""

    def test_a_half_step_rounds_up_as_slot_of_does(self) -> None:
        """At exactly xx:xx:05 the grid and ``slot_of`` agree."""
        at = datetime(2026, 11, 20, 12, 0, 5, tzinfo=UTC)
        assert rt_history.on_step_grid(at) == datetime(
            2026, 11, 20, 12, 0, 10, tzinfo=UTC
        )

    def test_ticks_with_handler_latency_record_no_breaks(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure(
            ["binary_sensor.pir"], [rt_model.KIND_PIR], rt_model.GROUP_OTHER
        )
        start = datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)
        # 8 h of ticks on the clock, each run up to 0.9 s late.
        for k in range(8 * 360):
            late = timedelta(milliseconds=(k * 37) % 900)
            tracker.observe(
                start + timedelta(seconds=k * rt_model.STEP_SECONDS) + late,
                channel_on={"binary_sensor.pir": False},
                doors_open=False,
                neighbour_present={},
                night=False,
            )
        history = tracker.state.history
        assert history.length == 8 * 360
        assert history.observed_steps == history.length

    def test_a_history_saved_off_the_clock_moves_onto_it(self) -> None:
        history = rt_history.History.from_dict(
            {"start": "2026-11-20T12:00:04.600000+00:00", "runs": [[0, 3]]}
        )
        assert history.start == datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)

    def test_a_new_history_starts_on_the_clock(self) -> None:
        history = rt_history.History()
        history.append(0, datetime(2026, 11, 20, 12, 0, 7, 200000, tzinfo=UTC))
        assert history.start == datetime(2026, 11, 20, 12, 0, 10, tzinfo=UTC)


class TestFitCoastsAcrossGaps:
    """The fit uses the quiet transitions on unseen steps, as live does (#882)."""

    def test_unseen_steps_after_activity_get_the_quiet_signal(self) -> None:
        start = datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)
        history = rt_history.History()
        history.append(rt_history._record([True], True, False), start, count=2)  # noqa: SLF001
        history.append(rt_history._BREAK, start + timedelta(seconds=20), count=3)  # noqa: SLF001
        steps = history.steps(1, None, None)
        signal = rt_model.signal_series(steps)
        assert signal[0] == 1
        assert signal[2:].tolist() == [0, 0, 0]


class TestSignalSeries:
    """The fit's whole-array signal is the live one, step for step (#1208)."""

    def test_matches_signal_at_over_random_histories(self) -> None:
        rng = np.random.default_rng(1208)
        total = 600
        fired = 0
        for case in range(60):
            channels = case % 4
            # Long runs of on and off, so onsets have something to end.
            rate = rng.uniform(0.02, 0.3)
            flips = rng.random((channels, total)) < rate
            on = (np.cumsum(flips, axis=1) % 2).astype(np.int8)
            observed = np.ones(total, dtype=np.int8)
            for start in rng.integers(0, total, size=case % 5):
                observed[start : start + int(rng.integers(1, 90))] = 0
            known = None
            if case % 3:
                # Single unreadable looks, and a channel out for a stretch.
                known = rng.random((channels, total)) > 0.1
                if channels:
                    known[0, 100 : 100 + int(rng.integers(1, 300))] = False
            steps = rt_model.Steps(
                on=on,
                edge=(rng.random(total) < rng.uniform(0.005, 0.2)).astype(np.int8),
                neighbour=np.zeros(total, dtype=np.int8),
                night=np.zeros(total, dtype=np.int8),
                observed=observed,
                known=known,
            )
            readable = steps.readable
            width = rt_model.SIGNAL_WINDOW_STEPS
            expected = [
                bool(observed[t])
                and rt_model.signal_at(
                    on[:, max(t + 1 - width, 0) : t + 1].astype(bool),
                    steps.edge[max(t + 1 - width, 0) : t + 1].astype(bool),
                    readable[:, max(t + 1 - width, 0) : t + 1],
                )
                for t in range(total)
            ]
            series = rt_model.signal_series(steps)
            assert series.dtype == np.int8
            assert series.tolist() == [int(v) for v in expected], case
            fired += int(series.sum())
        assert fired > 1000

    def test_empty_history(self) -> None:
        assert rt_model.signal_series(_steps([[]], [])).tolist() == []


OTHER = "binary_sensor.room_motion_2"


class TestOneDeadSensor:
    """A sensor that can't be read adds nothing, and hides nothing either (#1036)."""

    @staticmethod
    def _run(
        looks: list[tuple[bool | None, bool | None]],
        neighbour: list[bool | None] | None = None,
        *,
        has_doors: bool = False,
    ) -> rt.RoomTracker:
        tracker = rt.RoomTracker()
        tracker.configure(
            [PIR, OTHER], [rt_model.KIND_PIR, rt_model.KIND_PIR], rt_model.GROUP_OTHER
        )
        for i, (first, second) in enumerate(looks):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: first, OTHER: second},
                doors_open=False,
                neighbour_present={} if neighbour is None else {"Hall": neighbour[i]},
                night=False,
                has_doors=has_doors,
            )
        return tracker

    def test_the_fit_is_told_what_could_not_be_read(self) -> None:
        tracker = self._run([(False, None)] * 3)
        job = tracker.snapshot()
        steps = job.history.steps(2, None, None)
        assert steps.known is not None
        assert steps.known.tolist() == [[True] * 3, [False] * 3]
        # A copy: live steps go on without changing the job.
        before = list(job.history.readability_runs)
        tracker.state.history.append(0, T0 + timedelta(seconds=3 * STEP))
        assert job.history.readability_runs == before

    @pytest.mark.parametrize("dead", [False, None])
    def test_the_others_silence_still_labels_the_room_empty(
        self, dead: bool | None
    ) -> None:
        quiet = round(6 * 3600 / STEP)
        looks = [(True, dead)] * 3 + [(False, dead)] * quiet + [(True, dead)] * 3
        steps = self._run(looks).state.history.steps(2, None, None)
        assert (
            rt_fit.empty_labels(steps, [0, 1], sleeping=False) == 1
        ).sum() > quiet / 2
        assert rt_fit.long_silences(steps, sleeping=False).sum() > quiet / 2

    @pytest.mark.parametrize("dead", [False, None])
    def test_an_arrival_is_still_noticed_without_a_door(
        self, dead: bool | None
    ) -> None:
        looks = [(False, dead)] * 12 + [(True, dead)]
        edges = self._run(looks).state.history.steps(2, None, None).edge.tolist()
        assert edges[-1] == 1

    def test_leaving_registers_as_fast(self) -> None:
        def clears_after(dead: bool | None) -> int:
            here = [(True, dead)] * 30
            tracker = self._run(
                here + [(False, dead)] * 60,
                [False] * 31 + [True] * 3 + [False] * 56,
            )
            steps = tracker.state.history.steps(2, None, None)
            return int(rt_model.signal_series(steps).sum())

        assert clears_after(None) == clears_after(False) > 0

    def test_the_first_reading_after_an_outage_counts(self) -> None:
        def seen(before: bool | None) -> float:
            return self._run(
                [(before, False)] * 12 + [(True, False)], has_doors=True
            ).probability

        assert seen(None) == pytest.approx(seen(False), abs=0.1)

    def test_a_sensor_that_drops_out_while_on_lets_go(self) -> None:
        minute = round(60 / STEP)

        def after(second: bool | None) -> rt.RoomTracker:
            looks = [(False, True)] * 5 * minute + [(False, second)] * 20 * minute
            tracker = rt.RoomTracker()
            tracker.configure(
                [PIR, OTHER],
                [rt_model.KIND_PIR, rt_model.KIND_PRESENCE],
                rt_model.GROUP_OTHER,
            )
            for i, (first, held) in enumerate(looks):
                tracker.observe(
                    T0 + timedelta(seconds=i * STEP),
                    channel_on={PIR: first, OTHER: held},
                    doors_open=False,
                    neighbour_present={},
                    night=False,
                )
            return tracker

        steps = after(None).state.history.steps(2, None, None)
        assert steps.known is not None
        # Off for ten minutes, then unknown.
        assert steps.known[1].tolist() == [True] * 15 * minute + [False] * 10 * minute
        assert after(None).probability < 0.5
        assert after(None).probability == pytest.approx(
            after(False).probability, abs=0.1
        )

    def test_an_unreadable_sensor_did_not_go_quiet(self) -> None:
        # Too long ago to count by itself, but near enough to a leaving.
        recent = rt_model._SIGNAL_STEPS  # noqa: SLF001
        edge = np.array([True] + [False] * (recent + 1))
        on = np.array([[True] * (recent - 1) + [False] * 3])
        assert rt_model.signal_at(on, edge)
        assert not rt_model.signal_at(on, edge, on)

    def test_a_silence_is_not_carried_past_an_unreadable_neighbour(self) -> None:
        quiet = round(5 * 3600 / STEP)
        pir = [1] * 3 + [0] * quiet + [1] * 5
        total = len(pir)
        readable = [1] * total
        labels = rt_fit.empty_labels(
            _steps([pir], [0] * total, neighbour_known=readable), [0], sleeping=False
        )
        assert labels[-1] == 1
        readable[-5:] = [0] * 5
        labels = rt_fit.empty_labels(
            _steps([pir], [0] * total, neighbour_known=readable), [0], sleeping=False
        )
        assert labels[-1] == -1
        assert (labels == 1).any()

    @pytest.mark.parametrize(
        ("readings", "expected"),
        [
            ([], None),
            ([None], None),
            ([None, False], False),
            ([None, True], True),
            ([False, True], True),
        ],
    )
    def test_any_reading(
        self, readings: list[bool | None], expected: bool | None
    ) -> None:
        assert rt_history.any_reading(readings) is expected


class TestClearsWhereItSettles:
    """An empty room whose own values settle above 3% still clears (#1124)."""

    @staticmethod
    def _dull(group: str, sensitivity: float) -> rt_model.TrackerParams:
        """The defaults with a PIR that rarely notices anyone after a quiet."""
        params = rt_model.default_params(group, [rt_model.KIND_PIR])
        params.emissions[0][: rt_model.EMPTY, :, 0] *= sensitivity
        return params

    def _leave(self, group: str, sensitivity: float, *, night: bool = False) -> Room:
        """Half an hour of movement, then eight hours of nothing."""
        room = Room(group)
        room.tracker.state.params = self._dull(group, sensitivity)
        for i in range(round(1800 / STEP)):
            room.step(pir=i % 12 < 6, hall=i < 2, night=night)
        for _ in range(round(8 * 3600 / STEP)):
            room.step(night=night)
        return room

    def test_a_room_that_settles_above_the_default_clears(self) -> None:
        tracker = self._leave(rt_model.GROUP_SLEEPING, 0.2).tracker
        # Where it was stuck: as empty as it gets, and still above 3%.
        assert tracker.probability > ROOM_TRACKER_CLEAR_DEFAULT
        assert tracker.probability < tracker.clear_level <= rt_thresholds.REST_CLEAR_MAX

    @pytest.mark.parametrize("night", [False, True])
    @pytest.mark.parametrize("group", [rt_model.GROUP_OTHER, rt_model.GROUP_BATHROOM])
    def test_the_resting_level_is_where_the_live_tracker_ends_up(
        self, group: str, night: bool
    ) -> None:
        tracker = self._leave(group, 0.3, night=night).tracker
        resting = rt_thresholds.resting_probability(
            tracker.params, [False], night=night
        )
        assert tracker.probability == pytest.approx(resting, rel=0.01)

    @pytest.mark.parametrize(
        "group",
        [
            rt_model.GROUP_SLEEPING,
            rt_model.GROUP_PASSAGEWAY,
            rt_model.GROUP_BATHROOM,
            rt_model.GROUP_OTHER,
        ],
    )
    def test_an_ordinary_room_keeps_the_default(self, group: str) -> None:
        for night in (False, True):
            room = Room(group)
            room.step(night=night)
            assert room.tracker.clear_level == ROOM_TRACKER_CLEAR_DEFAULT

    def test_a_bedroom_at_night_keeps_the_default(self) -> None:
        # It settles high because someone asleep is as quiet as nobody.
        params = self._dull(rt_model.GROUP_SLEEPING, 0.2)
        # Low enough at night to be raised, if the room weren't a bedroom.
        params.emissions[0][:, 1] = params.emissions[0][:, 0]
        params.transitions[1] = params.transitions[0]
        rt_model.floor_arrival(params)
        at = {
            group: rt_thresholds.clear_level(params, [False], group, night=True)
            for group in (rt_model.GROUP_SLEEPING, rt_model.GROUP_OTHER)
        }
        assert at[rt_model.GROUP_SLEEPING] == ROOM_TRACKER_CLEAR_DEFAULT
        assert at[rt_model.GROUP_OTHER] > ROOM_TRACKER_CLEAR_DEFAULT

    def test_a_room_that_settles_too_high_is_left_alone(self) -> None:
        params = self._dull(rt_model.GROUP_SLEEPING, 0.1)
        rt_model.floor_arrival(params)
        resting = rt_thresholds.resting_probability(params, [False], night=False)
        # Only just too high.
        assert rt_thresholds.REST_CLEAR_MAX < resting * rt_thresholds.REST_MARGIN < 0.25
        level = rt_thresholds.clear_level(
            params, [False], rt_model.GROUP_SLEEPING, night=False
        )
        assert level == ROOM_TRACKER_CLEAR_DEFAULT

    def test_a_partial_sensor_says_nothing_about_an_empty_room(self) -> None:
        params = rt_model.default_params(
            rt_model.GROUP_OTHER, [rt_model.KIND_PIR, rt_model.KIND_PRESENCE]
        )
        alone = rt_model.default_params(rt_model.GROUP_OTHER, [rt_model.KIND_PIR])
        assert rt_thresholds.resting_probability(
            params, [False, True], night=False
        ) == pytest.approx(
            rt_thresholds.resting_probability(alone, [False], night=False)
        )

    @pytest.mark.parametrize("group", [rt_model.GROUP_OTHER, rt_model.GROUP_BATHROOM])
    def test_a_room_with_a_dead_sensor_clears(self, group: str) -> None:
        # The working PIR is dull and the presence sensor can't be read, so
        # its silence mustn't count towards where the room settles.
        presence = "binary_sensor.room_presence"
        kinds = [rt_model.KIND_PIR, rt_model.KIND_PRESENCE]
        tracker = rt.RoomTracker()
        tracker.configure([PIR, presence], kinds, group)
        params = rt_model.default_params(group, kinds)
        params.emissions[0][: rt_model.EMPTY, :, 0] *= 0.1
        tracker.state.params = params
        for i in range(round(8 * 3600 / STEP)):
            tracker.observe(
                T0 + timedelta(seconds=i * STEP),
                channel_on={PIR: i < 180 and i % 12 < 6, presence: None},
                doors_open=False,
                neighbour_present={"Hall": i < 2},
                night=False,
            )
        assert tracker.probability > ROOM_TRACKER_CLEAR_DEFAULT
        assert tracker.probability < tracker.clear_level

    def test_the_level_follows_each_step(self) -> None:
        # By day or night, and by which channels could be read at the time.
        kinds = [rt_model.KIND_PIR, rt_model.KIND_PRESENCE]
        params = rt_model.default_params(rt_model.GROUP_OTHER, kinds)
        params.emissions[0][: rt_model.EMPTY, :, 0] *= 0.1
        rt_model.floor_arrival(params)
        steps = _steps([[0] * 4, [0] * 4], [0] * 4, known=[[1] * 4, [1, 0, 1, 0]])
        steps.night[2:] = 1
        levels = rt_thresholds.clear_levels(
            params, steps, [False, False], rt_model.GROUP_OTHER
        )
        expected = [
            rt_thresholds.clear_level(
                params, [False, dead], rt_model.GROUP_OTHER, night=night
            )
            for night in (False, True)
            for dead in (False, True)
        ]
        assert levels.tolist() == pytest.approx(expected)
        assert expected[0] < expected[1]

    def test_the_live_level_follows_the_sleep_window(self) -> None:
        room = Room(rt_model.GROUP_SLEEPING)
        room.tracker.state.params = self._dull(rt_model.GROUP_SLEEPING, 0.2)
        # Values that would raise the level at night too, but for the window.
        rt_model.floor_arrival(room.tracker.state.params)
        room.step(night=False)
        assert room.tracker.clear_level > ROOM_TRACKER_CLEAR_DEFAULT
        room.step(night=True)
        assert room.tracker.clear_level == ROOM_TRACKER_CLEAR_DEFAULT

    def test_a_learned_level_wins(self) -> None:
        tracker = self._leave(rt_model.GROUP_SLEEPING, 0.2).tracker
        tracker.state.learned_clear = 0.01
        assert tracker.clear_level == 0.01

    def test_the_stuck_on_check_clears_at_the_same_level(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Settled just above 3%: stuck on by the default, clear by its own.
        dull = self._dull(rt_model.GROUP_SLEEPING, 0.2)
        rt_model.floor_arrival(dull)
        monkeypatch.setattr(
            rt_fit,
            "fit",
            lambda _start, steps, *_, **__: (dull, np.zeros((steps.length, 4))),
        )
        job = TestTracker._week_job()  # noqa: SLF001
        job.group = rt_model.GROUP_SLEEPING
        result = rt_fit.run_adapt(job, None, None)
        assert result.empty_agreement == 1.0
        assert result.engaged is True


@pytest.mark.parametrize("seed", range(20))
def test_the_live_step_weighs_evidence_as_the_fit_does(seed: int) -> None:
    """``_step`` and ``_emission_matrix`` weigh a step's evidence alike.

    The "off counts for nothing" rules are written twice, once for one step
    and once for a whole history, and must agree on any room: partial
    channels (#767), a silent presence sensor beside a PIR (#798), a quiet
    PIR (#850) or presence sensor (#945) beside a held one, unreadable
    channels, unseen steps and the first step's missing past.
    """
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 5))
    ids = [f"binary_sensor.channel_{i}" for i in range(count)]
    kinds = [str(kind) for kind in rng.choice(rt_model.KINDS, count)]
    tracker = rt.RoomTracker()
    tracker.configure(
        ids, kinds, rt_model.GROUP_OTHER, {c: True for c in ids if rng.random() < 0.25}
    )
    sleep_start, sleep_end = (
        dt_util.as_local(T0 + timedelta(minutes=m)).strftime("%H:%M:00")
        for m in (20, 50)
    )
    on = [bool(rng.random() < 0.5) for _ in ids]
    live: list[tuple[float, ...]] = []
    for t in range(600):
        on = [value != (rng.random() < 0.15) for value in on]
        now = T0 + timedelta(seconds=t * STEP)
        tracker.observe(
            now,
            channel_on={
                c: None if rng.random() < 0.08 else value
                for c, value in zip(ids, on, strict=True)
            },
            doors_open=bool(rng.random() < 0.05),
            neighbour_present={"Hall": bool(rng.random() < 0.1)},
            night=is_night(now, sleep_start, sleep_end),
            observed=t == 0 or bool(rng.random() > 0.03),
        )
        live.append(tracker.belief)

    steps = tracker.state.history.steps(count, sleep_start, sleep_end)
    params = tracker.params
    keys = rt_model._keys(rt_model.signal_series(steps), steps)  # noqa: SLF001
    emissions = rt_model._emission_matrix(params, steps, tracker.partial, kinds)  # noqa: SLF001
    # ``forward`` takes the belief before the first step's evidence.
    first = np.array(rt_model.INITIAL_BELIEF) @ params.transitions[keys[0]]
    fitted = rt_model.forward(params, emissions, keys, tuple(first))

    np.testing.assert_allclose(live, fitted, rtol=1e-9)


def test_going_through_the_history_leaves_no_garbage_to_look_for() -> None:
    """A new list per step made Python hold up Home Assistant to look for garbage.

    A fortnight has 120,000 steps, and a full look takes about a second on a
    small computer.
    """
    rng = np.random.default_rng(3)
    params = rt_model.default_params(rt_model.GROUP_SLEEPING, [rt_model.KIND_PIR])
    emissions, keys = rng.random((20_000, 4)), rng.integers(0, 4, 20_000)
    looks: list[str] = []

    def looked(phase: str, _info: dict[str, int]) -> None:
        looks.append(phase)

    gc.collect()
    gc.callbacks.append(looked)
    try:
        alpha = rt_model.forward(params, emissions, keys)
        beta = rt_model._backward(params, emissions, keys)  # noqa: SLF001
    finally:
        gc.callbacks.remove(looked)

    assert alpha.shape == beta.shape == (20_000, 4)
    assert looks == []
