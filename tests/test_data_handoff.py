"""Tests for the single-room handoff rule (data/handoff.py)."""

from datetime import UTC, datetime, timedelta

import pytest

from custom_components.area_occupancy.const import (
    HANDOFF_DAMP_LOGIT,
    HANDOFF_DAMP_SECONDS,
    HANDOFF_DECAY_DELAY_SECONDS,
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
    uncertain: bool = False,
) -> HandoffReading:
    return HandoffReading(present=present, motion=motion, presence_uncertain=uncertain)


def _tick(
    tracker: HandoffTracker,
    seconds: float,
    readings: dict[str, HandoffReading],
    *,
    persons_home: int | None = 1,
    occupants: int = 2,
    neighbors: dict[str, set[str]] | None = None,
    floors: dict[str, str | None] | None = None,
) -> None:
    tracker.observe(
        _at(seconds),
        readings,
        persons_home=persons_home,
        occupants=occupants,
        neighbors=neighbors,
        floors=floors,
    )


def _quiet_house() -> dict[str, HandoffReading]:
    """Three areas: A and B with motion, C plain."""
    return {
        "a": _reading(),
        "b": _reading(),
        "c": _reading(),
    }


def _run_handoff(
    tracker: HandoffTracker,
    *,
    persons_home: int | None = 1,
    neighbors: dict[str, set[str]] | None = None,
    floors: dict[str, str | None] | None = None,
    arrive_at: float = 20.0,
) -> None:
    """Drive the canonical sequence: occupy A, leave, arrive B — no door."""
    base = _quiet_house()
    kwargs = {"persons_home": persons_home, "neighbors": neighbors, "floors": floors}
    _tick(
        tracker,
        0,
        {**base, "a": _reading(present=True, motion=True)},
        **kwargs,
    )
    # A's motion ends: the departure edge.
    _tick(tracker, 10, base, **kwargs)
    # B was quiet; its motion starts within the tolerance. Confirmation
    # happens on this tick.
    _tick(
        tracker,
        arrive_at,
        {**base, "b": _reading(present=True, motion=True)},
        **kwargs,
    )


class TestHandoffConfirmation:
    """The departure → arrival chain needs no door edge."""

    def test_confirmed_handoff_speeds_departure_and_damps_bystanders(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)

        # Full influence: the factor is HANDOFF_DECAY_FACTOR once the
        # safety delay has passed.
        active_at = 20 + HANDOFF_DECAY_DELAY_SECONDS + 1
        assert tracker.departure_factor_for("a", _at(active_at)) == pytest.approx(
            HANDOFF_DECAY_FACTOR
        )
        damp_c = tracker.damp_logit_for("c", _at(20))
        assert damp_c == -HANDOFF_DAMP_LOGIT * 1.0
        assert tracker.damp_logit_for("b", _at(20)) == 0.0
        assert tracker.damp_logit_for("a", _at(20)) == 0.0

    def test_departure_factor_waits_out_the_safety_delay(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        # Confirmed at t=20; the factor must stay 1.0 until t=20+delay.
        assert (
            tracker.departure_factor_for("a", _at(20 + HANDOFF_DECAY_DELAY_SECONDS - 1))
            == 1.0
        )
        assert tracker.departure_factor_for(
            "a", _at(20 + HANDOFF_DECAY_DELAY_SECONDS + 1)
        ) == pytest.approx(HANDOFF_DECAY_FACTOR)

    def test_departure_factor_scales_with_influence(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, persons_home=2)
        active_at = 20 + HANDOFF_DECAY_DELAY_SECONDS + 1
        # influence = 1/2 → factor = 1 - (1-0.2)*0.5 = 0.6.
        assert tracker.departure_factor_for("a", _at(active_at)) == pytest.approx(0.6)

    def test_departure_factor_expires(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        after = _at(20 + HANDOFF_DEPARTED_SECONDS + 1)
        assert tracker.departure_factor_for("a", after) == 1.0

    def test_damp_fades_to_zero(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        mid = _at(20 + HANDOFF_DAMP_SECONDS / 2)
        assert tracker.damp_logit_for("c", mid) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.5
        )
        late = _at(20 + HANDOFF_DAMP_SECONDS + 1)
        assert tracker.damp_logit_for("c", late) == 0.0

    def test_arrival_after_tolerance_does_not_confirm(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, arrive_at=10 + TOLERANCE + 20)
        assert tracker.departure_factor_for("a", _at(200)) == 1.0
        assert tracker.damp_logit_for("c", _at(200)) == 0.0

    def test_arrival_before_departure_does_not_count(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        # B's motion starts while A is still occupied.
        _tick(
            tracker,
            0,
            {
                **base,
                "a": _reading(present=True, motion=True),
                "b": _reading(present=True, motion=True),
            },
        )
        _tick(tracker, 10, {**base, "b": _reading(present=True, motion=True)})
        # A leaves later; B's motion edge is long gone.
        _tick(tracker, 20, {**base, "b": _reading(present=True, motion=True)})
        assert tracker.departure_factor_for("a", _at(200)) == 1.0

    def test_busy_target_room_does_not_confirm(self) -> None:
        """B occupied a moment ago isn't an arrival — someone may live there."""
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        # B was occupied until just before A's departure.
        _tick(tracker, 0, {**base, "b": _reading(present=True, motion=True)})
        _tick(tracker, 10, {**base, "a": _reading(present=True, motion=True)})
        _tick(tracker, 20, base)  # both leave
        _tick(
            tracker,
            40,
            {**base, "b": _reading(present=True, motion=True)},
        )
        # B's last presence was ~20 s ago < tolerance: not "previously quiet".
        assert tracker.departure_factor_for("a", _at(200)) == 1.0

    def test_return_cancels_pending_and_confirmed_departure(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        active_at = 20 + HANDOFF_DECAY_DELAY_SECONDS + 1
        assert tracker.departure_factor_for("a", _at(active_at)) == pytest.approx(
            HANDOFF_DECAY_FACTOR
        )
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


class TestStuckSensors:
    """A flagged sensor freezes the area's edges — no fake handoffs."""

    def test_stuck_departure_never_confirms(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        _tick(
            tracker,
            0,
            {**base, "a": _reading(present=True, motion=True)},
        )
        # A's sensor gets flagged stuck: presence becomes unknowable.
        _tick(tracker, 10, {**base, "a": _reading(uncertain=True)})
        # It clears showing the room empty — re-baseline must not read
        # the present→absent transition as a departure edge.
        _tick(tracker, 20, base)
        # B's motion arrives: without a recorded departure, no handoff.
        _tick(
            tracker,
            30,
            {**base, "b": _reading(present=True, motion=True)},
        )
        assert tracker.departure_factor_for("a", _at(200)) == 1.0
        assert tracker.damp_logit_for("c", _at(30)) == 0.0

    def test_stuck_arrival_is_swallowed(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        base = _quiet_house()
        _tick(
            tracker,
            0,
            {**base, "a": _reading(present=True, motion=True)},
        )
        _tick(tracker, 10, base)
        # B's motion arrives while its sensor is stuck — uncertain.
        _tick(
            tracker,
            20,
            {**base, "b": _reading(present=True, motion=True, uncertain=True)},
        )
        # First certain reading re-baselines silently: still no edge.
        _tick(
            tracker,
            30,
            {**base, "b": _reading(present=True, motion=True)},
        )
        assert tracker.departure_factor_for("a", _at(200)) == 1.0


class TestScopeGuards:
    """Floors and adjacency bound where the rule may act."""

    def test_cross_floor_handoff_does_not_confirm(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        floors = {"a": "floor1", "b": "floor2", "c": "floor1"}
        _run_handoff(tracker, floors=floors)
        assert tracker.departure_factor_for("a", _at(200)) == 1.0
        assert tracker.damp_logit_for("c", _at(20)) == 0.0

    def test_unknown_floor_still_confirms(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        floors = {"a": "floor1", "b": None, "c": "floor1"}
        _run_handoff(tracker, floors=floors)
        active_at = 20 + HANDOFF_DECAY_DELAY_SECONDS + 1
        assert tracker.departure_factor_for("a", _at(active_at)) == pytest.approx(
            HANDOFF_DECAY_FACTOR
        )

    def test_damp_skips_other_floors(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        floors = {"a": "floor1", "b": "floor1", "c": "floor2"}
        base = {
            "a": _reading(),
            "b": _reading(),
            "c": _reading(),
            "d": _reading(),
        }
        floors["d"] = "floor1"
        kwargs = {"floors": floors}
        _tick(tracker, 0, {**base, "a": _reading(present=True, motion=True)}, **kwargs)
        _tick(tracker, 10, base, **kwargs)
        _tick(
            tracker,
            20,
            {**base, "b": _reading(present=True, motion=True)},
            **kwargs,
        )
        # c is on another floor: never damped. d shares the target's.
        assert tracker.damp_logit_for("c", _at(20)) == 0.0
        assert tracker.damp_logit_for("d", _at(20)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT
        )

    def test_damp_only_reaches_configured_neighbours(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        # a↔b adjacent; c and d form their own pair; e is unconfigured.
        neighbors = {
            "a": {"b"},
            "b": {"a"},
            "d": {"e"},
            "e": {"d"},
        }
        base = {
            "a": _reading(),
            "b": _reading(),
            "c": _reading(),
            "d": _reading(),
            "e": _reading(),
        }
        kwargs = {"neighbors": neighbors}
        _tick(
            tracker,
            0,
            {**base, "a": _reading(present=True, motion=True)},
            **kwargs,
        )
        _tick(tracker, 10, base, **kwargs)
        _tick(
            tracker,
            20,
            {**base, "b": _reading(present=True, motion=True)},
            **kwargs,
        )
        # d and e are adjacency-known but not neighbours of a or b.
        assert tracker.damp_logit_for("d", _at(20)) == 0.0
        assert tracker.damp_logit_for("e", _at(20)) == 0.0
        # c has no adjacency configuration at all: no evidence it's far.
        assert tracker.damp_logit_for("c", _at(20)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT
        )


class TestInfluenceScaling:
    """The rule fades as more people or rooms are active."""

    def test_two_people_halve_the_damp(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, persons_home=2)
        # persons=2, one room occupied at confirm: influence = 1/2.
        assert tracker.damp_logit_for("c", _at(20)) == pytest.approx(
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
        _tick(
            tracker,
            20,
            {**readings_c, "b": _reading(present=True, motion=True)},
        )
        # persons=1 but 2 rooms occupied: influence = 1 * (1/2) = 0.5.
        assert tracker.damp_logit_for("c", _at(20)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.5
        )
        active_at = 20 + HANDOFF_DECAY_DELAY_SECONDS + 1
        assert tracker.departure_factor_for("a", _at(active_at)) == pytest.approx(0.6)

    def test_no_person_entities_uses_configured_count(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, persons_home=None)
        # persons falls back to occupants=2 → influence 0.5.
        assert tracker.damp_logit_for("c", _at(20)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.5
        )

    def test_many_people_nearly_switches_off(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker, persons_home=4)
        assert tracker.damp_logit_for("c", _at(20)) == pytest.approx(
            -HANDOFF_DAMP_LOGIT * 0.25
        )


class TestHousekeeping:
    def test_reset_forgets_everything(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        _run_handoff(tracker)
        tracker.reset()
        assert tracker.departure_factor_for("a", _at(200)) == 1.0
        assert tracker.damp_logit_for("c", _at(20)) == 0.0
        assert tracker.snapshot()["pending_departures"] == []

    def test_tolerance_updates_without_reset(self) -> None:
        tracker = HandoffTracker(TOLERANCE)
        tracker.tolerance_seconds = 10.0
        assert tracker.tolerance_seconds == 10.0
        base = _quiet_house()
        _tick(
            tracker,
            0,
            {**base, "a": _reading(present=True, motion=True)},
        )
        _tick(tracker, 5, base)
        # Arrival at t=20 is outside the new 10 s window.
        _tick(
            tracker,
            20,
            {**base, "b": _reading(present=True, motion=True)},
        )
        assert tracker.departure_factor_for("a", _at(200)) == 1.0
