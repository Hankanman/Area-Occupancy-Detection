"""Tests for the learning ground-truth rule (PIR-only motion timeout)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from custom_components.area_occupancy.learning.ground_truth import (
    LONG_HOLD_MIN_ACTIVATIONS,
    LabelerState,
    LiveLabeler,
    extend_pulses,
    holds_like_presence,
)
from custom_components.area_occupancy.learning.intervals import (
    merge_overlapping_intervals,
)

T = datetime(2026, 10, 6, 12, 0, tzinfo=UTC)


def _at(minutes: float, seconds: float = 0) -> datetime:
    return T + timedelta(minutes=minutes, seconds=seconds)


class TestHoldsLikePresence:
    """What a sensor nothing identifies is taken for, from its stretches (#1055)."""

    def test_a_radar_holds_on(self) -> None:
        assert holds_like_presence([60.0] * 40 + [2400.0] * 10)

    def test_a_pir_with_a_three_minute_hold_does_not(self) -> None:
        # Retriggered holds run to many minutes, never half an hour.
        assert not holds_like_presence([180.0] * 30 + [1200.0] * 20)

    def test_too_few_activations_stay_a_pir(self) -> None:
        assert not holds_like_presence([3600.0] * (LONG_HOLD_MIN_ACTIVATIONS - 1))
        assert holds_like_presence([3600.0] * LONG_HOLD_MIN_ACTIVATIONS)

    def test_one_stuck_stretch_is_not_enough(self) -> None:
        assert not holds_like_presence([3600.0] + [60.0] * 19)

    def test_a_tenth_to_become_presence_a_twentieth_to_stay(self) -> None:
        def stretches(long: int) -> list[float]:
            return [1801.0] * long + [1800.0] * (50 - long)

        assert not holds_like_presence(stretches(4))
        assert holds_like_presence(stretches(5))
        assert holds_like_presence(stretches(3), before=True)
        assert not holds_like_presence(stretches(2), before=True)

    def test_only_the_last_fifty_count(self) -> None:
        assert not holds_like_presence([3600.0] * 20 + [60.0] * 50)


class TestExtendPulses:
    """PIR stretches get the motion timeout; presence ones don't."""

    def test_pir_pulses_chain_into_one_stretch(self) -> None:
        """20 s pulses at 12:00, 12:02, 12:06 with a 300 s timeout.

        Extended: 12:00:00-12:05:20, 12:02:00-12:07:20, 12:06:00-12:11:20,
        which merge to 12:00:00-12:11:20 = 680 s (raw: 60 s in 3 pieces).
        """
        pulses = [(_at(m), _at(m, 20)) for m in (0, 2, 6)]

        merged = merge_overlapping_intervals(
            extend_pulses({"pir": pulses}, {"pir"}, timedelta(seconds=300))
        )

        assert merged == [(_at(0), _at(11, 20))]
        assert (merged[0][1] - merged[0][0]).total_seconds() == 680

    def test_presence_sensor_is_not_extended(self) -> None:
        holds = [(_at(0), _at(5)), (_at(10), _at(15))]

        merged = merge_overlapping_intervals(
            extend_pulses({"mmwave": holds}, set(), timedelta(seconds=300))
        )

        assert merged == holds


def _s(seconds: float) -> datetime:
    return T + timedelta(seconds=seconds)


class TestLiveLabeler:
    """Each moment labelled as it happens, by the same rule as the database."""

    @staticmethod
    def _tick(labeler: LiveLabeler, seconds: float, motion_on: bool) -> bool:
        return labeler.observe(
            now=_s(seconds),
            motion={"pir": motion_on},
            other_present=False,
            timeout_seconds=300,
        )

    def test_pir_pulse_holds_for_the_timeout(self) -> None:
        """Pulse 0-20 s; 300 s timeout: occupied at 200 s, not at 330 s."""
        labeler = LiveLabeler()
        assert self._tick(labeler, 0, True)
        assert self._tick(labeler, 20, False)
        assert self._tick(labeler, 200, False)
        assert not self._tick(labeler, 330, False)
        assert labeler.state.durations["pir"] == [20.0]

    def test_presence_sensor_is_not_extended(self) -> None:
        """Told it isn't a PIR: off means off."""
        labeler = LiveLabeler()
        for seconds, on in ((0, True), (300, False)):
            label = labeler.observe(
                now=_s(seconds),
                motion={"mm": on},
                other_present=False,
                timeout_seconds=300,
                pulse={"mm": False},
            )
        assert not label

    def test_a_stretch_across_a_restart_has_no_known_length(self) -> None:
        """Running when saved: off an hour later says nothing about its length."""
        saved = LiveLabeler()
        assert self._tick(saved, 0, True)
        restored = LiveLabeler(LabelerState.from_dict(saved.state.to_dict()))
        self._tick(restored, 3600, False)
        # Back on soon after: unavailable at startup, so the same stretch.
        self._tick(restored, 3700, True)
        self._tick(restored, 3720, False)
        assert "pir" not in restored.state.durations
        # The next one counts as usual.
        self._tick(restored, 5000, True)
        self._tick(restored, 5030, False)
        assert restored.state.durations["pir"] == [30.0]

    def test_a_rename_keeps_what_was_running_across_a_restart(self) -> None:
        labeler = LiveLabeler(LabelerState(on_since={"old": _s(0)}))
        labeler.rename("old", "pir")
        self._tick(labeler, 7200, False)
        assert "pir" not in labeler.state.durations
        assert "old" not in labeler.state.last_off

    def test_the_recorder_fills_in_only_what_is_longer(self) -> None:
        live = [2400.0] * 10 + [60.0] * 40
        labeler = LiveLabeler(
            LabelerState(durations={"a": [1.0, 2.0], "b": [3.0], "full": live})
        )
        labeler.adopt(
            {"a": [9.0], "b": [4.0, 5.0], "c": [6.0] * 60, "full": [6.0] * 51}
        )
        assert labeler.state.durations == {
            "full": live,
            "a": [1.0, 2.0],
            "b": [4.0, 5.0],
            "c": [6.0] * 50,
        }

    def test_media_or_sleep_counts_as_present(self) -> None:
        assert LiveLabeler().observe(
            now=_s(0), motion={"pir": False}, other_present=True, timeout_seconds=300
        )

    def test_state_round_trips(self) -> None:
        labeler = LiveLabeler()
        self._tick(labeler, 0, True)
        self._tick(labeler, 20, False)
        restored = LabelerState.from_dict(labeler.state.to_dict())
        assert restored == labeler.state
