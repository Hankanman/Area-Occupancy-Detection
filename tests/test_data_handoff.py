"""Tests for the single-room handoff rule (data/handoff.py)."""

from datetime import UTC, datetime, timedelta

import pytest

from custom_components.area_occupancy.const import (
    HANDOFF_DAMP_LOGIT,
    HANDOFF_DAMP_SECONDS,
    HANDOFF_DECAY_FACTOR,
    HANDOFF_DEPARTED_SECONDS,
)
from custom_components.area_occupancy.data.handoff import HandoffReading, HandoffTracker

T0 = datetime(2026, 10, 6, 12, 0, 0, tzinfo=UTC)
TOLERANCE = 90.0


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def _reading(
    *,
    present: bool = False,
    motion: bool = False,
    doors: dict[str, bool] | None = None,
) -> HandoffReading:
    return HandoffReading(present=present, motion=motion, doors=doors or {})


def _tick(
    tracker: HandoffTracker,
    seconds: float,
    readings: dict[str, HandoffReading],
    *,
    persons_home: int | None = 1,
    occupants: int = 2,
) -> None:
    tracker.observe(
        _at(seconds),
        readings,
        persons_home=persons_home,
        occupants=occupants,
    )


def _quiet_house() -> dict[str, HandoffReading]:
    """Three areas: A with motion+door, B with motion, C plain."""
    return {
        "a": _reading(doors={"door.a": False}),
        "b": _reading(doors={"door.b": False}),
        "c": _reading(),
    }


def _run_handoff(tracker: HandoffTracker, *, persons_home: int | None = 1) -> None:
    """Drive the canonical sequence: occupy A, leave, door, arrive B."""
    base = _quiet_house()
    _tick(
        tracker,
        0,
        {
            **base,
            "a": _reading(present=True, motion=True, doors={"door.a": False}),
        },
        persons_home=persons_home,
    )
    # A's motion ends: the departure edge.
    _tick(tracker, 10, base, persons_home=persons_home)
    # A door opens (configured on B, the room being entered).
    _tick(
        tracker,
        20,
        {**base, "b": _reading(doors={"door.b": True})},
        persons_home=persons_home,
    )
    # B was quiet; its motion starts within the tolerance.
    _tick(
        tracker,
        30,
        {
            **base,
            "b": _reading(present=True, motion=True, doors={"door.b": True}),
        },
        persons_home=persons_home,
    )


class TestHandoffConfirmation:
    """The departure → door → arrival chain."""

    def test_confirmed_handoff_speeds_departure_and_damps_bystanders(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)

        assert tracker.departure_factor_for("a", _at(30)) == HANDOFF_DECAY_FACTOR
        # The destination and unrelated-active areas are never damped by
        # the damp lookup itself; only "c" carries a damp entry.
        damp_c = tracker.damp_logit_for("c", _at(30))
        assert damp_c == -HANDOFF_DAMP_LOGIT * 1.0
        assert tracker.damp_logit_for("b", _at(30)) == 0.0
        assert tracker.damp_logit_for("a", _at(30)) == 0.0

    def test_departure_factor_expires(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        after = _at(30 + HANDOFF_DEPARTED_SECONDS + 1)
        assert tracker.departure_factor_for("a", after) == 1.0

    def test_damp_fades_to_zero(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        mid = _at(30 + HANDOFF_DAMP_SECONDS / 2)
        assert tracker.damp_logit_for("c", mid) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.5
        )
        late = _at(30 + HANDOFF_DAMP_SECONDS + 1)
        assert tracker.damp_logit_for("c", late) == 0.0

    def test_no_door_no_confirmation(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        _tick(
            tracker,
            0,
            {**base, "a": _reading(present=True, motion=True)},
        )
        _tick(tracker, 10, base)
        _tick(
            tracker,
            20,
            {**base, "b": _reading(present=True, motion=True)},
        )
        assert tracker.departure_factor_for("a", _at(20)) == 1.0
        assert tracker.damp_logit_for("c", _at(20)) == 0.0

    def test_arrival_after_tolerance_does_not_confirm(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        _tick(
            tracker,
            0,
            {**base, "a": _reading(present=True, motion=True)},
        )
        _tick(tracker, 10, base)
        _tick(tracker, 20, {**base, "b": _reading(doors={"door.b": True})})
        # Motion only after the whole chain's window closed.
        _tick(
            tracker,
            10 + TOLERANCE + 20,
            {**base, "b": _reading(present=True, motion=True)},
        )
        assert tracker.departure_factor_for("a", _at(120)) == 1.0

    def test_busy_target_room_does_not_confirm(self) -> None:
        """B occupied a moment ago isn't an arrival — someone may live there."""
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        # B was occupied until just before A's departure.
        _tick(tracker, 0, {**base, "b": _reading(present=True, motion=True)})
        _tick(tracker, 10, {**base, "a": _reading(present=True, motion=True)})
        _tick(tracker, 20, base)  # both leave
        _tick(tracker, 30, {**base, "a": _reading(doors={"door.a": True})})
        _tick(
            tracker,
            40,
            {**base, "b": _reading(present=True, motion=True)},
        )
        # B's last presence was ~30 s ago < tolerance: not "previously quiet".
        assert tracker.departure_factor_for("a", _at(40)) == 1.0

    def test_door_before_departure_does_not_count(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        _tick(tracker, 0, {**base, "a": _reading(present=True, motion=True)})
        # Door opens while A is still occupied.
        _tick(
            tracker,
            5,
            {
                **base,
                "a": _reading(present=True, motion=True),
                "b": _reading(doors={"door.b": True}),
            },
        )
        _tick(tracker, 10, base)
        _tick(
            tracker,
            20,
            {**base, "b": _reading(present=True, motion=True)},
        )
        assert tracker.departure_factor_for("a", _at(20)) == 1.0

    def test_return_cancels_pending_and_confirmed_departure(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        assert tracker.departure_factor_for("a", _at(40)) == HANDOFF_DECAY_FACTOR
        # A shows presence again: the departure was a false read.
        _tick(
            tracker,
            50,
            {
                "a": _reading(present=True, motion=True),
                "b": _reading(present=True, motion=True),
                "c": _reading(),
            },
        )
        assert tracker.departure_factor_for("a", _at(50)) == 1.0


class TestInfluenceScaling:
    """The rule fades as more people or rooms are active."""

    def test_two_people_halve_the_damp(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, persons_home=2)
        # persons=2, one room occupied at confirm: influence = 1/2.
        assert tracker.damp_logit_for("c", _at(30)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.5
        )

    def test_extra_occupied_room_reduces_influence(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        # C is occupied the whole time: two rooms read present at confirm.
        readings_c = {**base, "c": _reading(present=True, motion=True)}
        _tick(
            tracker,
            0,
            {
                **readings_c,
                "a": _reading(present=True, motion=True),
            },
        )
        _tick(tracker, 10, readings_c)
        _tick(tracker, 20, {**readings_c, "b": _reading(doors={"door.b": True})})
        _tick(
            tracker,
            30,
            {
                **readings_c,
                "b": _reading(present=True, motion=True, doors={"door.b": True}),
            },
        )
        # persons=1 but 2 rooms occupied: influence = 1 * (1/2) = 0.5.
        assert tracker.damp_logit_for("c", _at(30)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.5
        )
        # ...and "c" itself was never damped anyway (it was the third room
        # only in name — here it IS present, so the damp lookup still holds;
        # the coordinator guards live presence). "a" is the departed room.
        assert tracker.departure_factor_for("a", _at(30)) == HANDOFF_DECAY_FACTOR

    def test_no_person_entities_uses_configured_count(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, persons_home=None)
        # persons falls back to occupants=2 → influence 0.5.
        assert tracker.damp_logit_for("c", _at(30)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.5
        )

    def test_many_people_nearly_switches_off(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, persons_home=4)
        assert tracker.damp_logit_for("c", _at(30)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.25
        )


class TestHousekeeping:
    def test_reset_forgets_everything(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        tracker.reset()
        assert tracker.departure_factor_for("a", _at(30)) == 1.0
        assert tracker.damp_logit_for("c", _at(30)) == 0.0
        assert tracker.snapshot()["pending_departures"] == []

    def test_first_seen_open_door_is_not_an_edge(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        _tick(tracker, 0, {**base, "a": _reading(present=True, motion=True)})
        _tick(tracker, 10, base)
        # A door's first reading is already open: no opening edge.
        _tick(
            tracker,
            20,
            {
                **base,
                "b": _reading(present=True, motion=True, doors={"door.new": True}),
            },
        )
        assert tracker.departure_factor_for("a", _at(20)) == 1.0
