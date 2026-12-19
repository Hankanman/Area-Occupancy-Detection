"""Tests for the closed-door hold (#558)."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.config_flow import _closed_door_hold_default
from custom_components.area_occupancy.coordinator import (
    AreaOccupancyCoordinator,
    _doors_open,
)
from custom_components.area_occupancy.data.door_hold import (
    DoorHold,
    DoorHoldState,
    hold_logit,
)
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.data.room_tracker import KIND_PRESENCE
from custom_components.area_occupancy.utils import logit, sigmoid
from homeassistant.const import STATE_OFF, STATE_ON, STATE_OPEN
from tests.test_data_entity import create_test_entity

T0 = datetime(2026, 10, 6, 12, 0, 0, tzinfo=UTC)
WINDOW = 300.0
MAX_HOLD = 3600.0
HALF_LIFE = 450.0


def _observe(
    hold: DoorHold,
    seconds: float,
    *,
    doors_open: bool | None,
    motion_on: bool,
    motion_window: float = WINDOW,
    presence_on: bool = False,
    max_hold: float = MAX_HOLD,
    fade_half_life: float = HALF_LIFE,
) -> None:
    hold.observe(
        T0 + timedelta(seconds=seconds),
        doors_open=doors_open,
        motion_on=motion_on,
        motion_window=motion_window,
        max_hold=max_hold,
        fade_half_life=fade_half_life,
        presence_on=presence_on,
    )


# Each sequence: (name, steps, trace). A step is (seconds, door_open, motion_on)
# or (seconds, door_open, motion_on, presence_on); the trace is one character per
# step, ``H`` where the area is held after that observation and ``-`` where not.
# Motion window 90 s (the area's motion timeout). A closed door says nothing
# about who is behind it, so the hold arms on an arrival or a stronger signal
# and prefers a lost hold to a false one.
DOOR_SEQUENCES = [
    (
        "leave: PIR still on after the door shuts does not arm",
        [
            (0, 0, 1),
            (10, 1, 1),
            (20, 0, 1),
            (30, 0, 1),
            (40, 0, 1),
            (50, 0, 1),
            (60, 0, 0),
            (70, 0, 0),
        ],
        "H-------",
    ),
    (
        "arrive: motion starts while the door is open, then it shuts",
        [
            (0, 0, 0),
            (10, 1, 0),
            (20, 1, 1),
            (30, 0, 1),
            (40, 0, 1),
            (50, 0, 0),
            (200, 0, 0),
        ],
        "---HHHH",
    ),
    (
        "arrive and sit still after shutting the door",
        [(0, 0, 0), (10, 1, 0), (20, 1, 1), (25, 0, 1), (30, 0, 0), (200, 0, 0)],
        "---HHH",
    ),
    (
        "short peek from inside, then still: a lost hold, not a false one",
        [(0, 0, 1), (10, 1, 1), (12, 0, 1), (20, 0, 0), (200, 0, 0)],
        "H----",
    ),
    (
        "longer reopen from inside, then still: lost as well",
        [(0, 0, 1), (10, 1, 1), (20, 0, 1), (30, 0, 0), (200, 0, 0)],
        "H----",
    ),
    (
        "quick exit with the PIR trailing: not held",
        [
            (0, 0, 1),
            (10, 1, 1),
            (12, 0, 1),
            (22, 0, 1),
            (32, 0, 1),
            (42, 0, 0),
            (52, 0, 0),
        ],
        "H------",
    ),
    (
        "a stronger signal (mmWave, media...) confirms: held",
        [
            (0, 0, 1),
            (10, 1, 1),
            (20, 0, 1, 1),
            (30, 0, 1, 1),
            (40, 0, 0, 1),
            (200, 0, 0, 1),
        ],
        "H-HHHH",
    ),
    (
        "door cycles after the PIR lost everyone: nothing to hold",
        [(0, 0, 1), (5, 0, 0), (35, 1, 0), (45, 0, 0), (55, 0, 0)],
        "HH---",
    ),
    (
        "door open at start-up, walk in and shut it behind: held",
        [(0, 1, 0), (10, 1, 1), (20, 0, 1), (30, 0, 1), (60, 0, 0), (200, 0, 0)],
        "--HHHH",
    ),
    (
        "ambiguous close, PIR clears, then fires again inside: held",
        [
            (0, 0, 1),
            (10, 1, 1),
            (20, 0, 1),
            (30, 0, 1),
            (60, 0, 0),
            (100, 0, 0),
            (120, 0, 1),
            (130, 0, 0),
        ],
        "H-----HH",
    ),
    (
        "motion started more than a timeout before the door shuts: not an arrival",
        [(0, 0, 0), (10, 1, 0), (20, 1, 1), (30, 1, 0), (200, 0, 0), (210, 0, 0)],
        "------",
    ),
    # A door that reads unknown/unavailable (the door argument is "?") says
    # nothing: it can't arm a hold and can't release one.
    (
        "door unknown while motion is on: nothing arms",
        [(0, 0, 0), (10, "?", 1), (20, "?", 1), (30, "?", 0)],
        "----",
    ),
    (
        "door goes unknown mid-hold: the hold stays",
        [(0, 0, 1), (10, "?", 1), (20, "?", 0), (200, "?", 0)],
        "HHHH",
    ),
    (
        "unknown, then back to closed: the hold is unchanged",
        [(0, 0, 1), (10, "?", 0), (20, 0, 0), (200, 0, 0)],
        "HHHH",
    ),
    (
        "unknown, then open: the hold is released",
        [(0, 0, 1), (10, "?", 0), (20, 1, 0), (30, 0, 0)],
        "HH--",
    ),
    (
        "door unknown clears a pending arrival: closing afterwards does not arm",
        [(0, 0, 0), (10, 1, 0), (20, 1, 1), (25, "?", 1), (30, 0, 0), (40, 0, 0)],
        "------",
    ),
    (
        "trailing PIR across an unknown door still does not arm",
        [(0, 0, 1), (10, 1, 1), (20, 0, 1), (25, "?", 1), (30, 0, 1), (40, 0, 1)],
        "H-----",
    ),
    (
        "stronger signal behind an already-closed door arms without motion",
        [(0, 0, 0), (10, 0, 0, 1), (20, 0, 0, 0)],
        "-HH",
    ),
    (
        "a stronger signal left on arms once: the hold still runs out",
        [(0, 0, 0), (10, 0, 0, 1), (3000, 0, 0, 1), (3700, 0, 0, 1)],
        "-HH-",
    ),
]


class TestDoorCycles:
    """The hold tells arrivals from departures using only what it can see."""

    @pytest.mark.parametrize(
        ("steps", "trace"),
        [pytest.param(steps, trace, id=name) for name, steps, trace in DOOR_SEQUENCES],
    )
    def test_sequence(self, steps: list[tuple], trace: str) -> None:
        hold = DoorHold()
        seen = ""
        for seconds, door_open, motion, *rest in steps:
            _observe(
                hold,
                seconds,
                doors_open=None if door_open == "?" else bool(door_open),
                motion_on=bool(motion),
                motion_window=90.0,
                presence_on=bool(rest[0]) if rest else False,
            )
            seen += "H" if hold.held else "-"
        assert seen == trace

    def test_motion_window_is_the_areas_timeout(self) -> None:
        """Motion that began 46 s before the door shut is an arrival at 90 s only."""
        for window, held in ((90.0, True), (45.0, False)):
            hold = DoorHold()
            _observe(hold, 0, doors_open=True, motion_on=False, motion_window=window)
            _observe(hold, 10, doors_open=True, motion_on=True, motion_window=window)
            _observe(hold, 56, doors_open=False, motion_on=False, motion_window=window)
            assert hold.held is held


def _floor(hold: DoorHold, seconds: float, *, prior: float = 0.028) -> float | None:
    return hold.floor_logit(
        T0 + timedelta(seconds=seconds),
        bias=logit(prior),
        threshold=0.5,
        fade_half_life=HALF_LIFE,
    )


class TestArming:
    """Basic arming and release."""

    def test_motion_behind_closed_door_holds_at_75(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, 600, doors_open=False, motion_on=False)
        assert hold.held
        assert sigmoid(_floor(hold, 600)) == pytest.approx(0.75)

    def test_door_closed_soon_after_motion_holds(self) -> None:
        """Went in, motion lost them, then shut the door: held."""
        hold = DoorHold()
        _observe(hold, 0, doors_open=True, motion_on=True)
        _observe(hold, 20, doors_open=True, motion_on=False)
        _observe(hold, 200, doors_open=False, motion_on=False)
        assert hold.held

    def test_door_closed_long_after_motion_does_not_hold(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=True, motion_on=True)
        _observe(hold, 20, doors_open=True, motion_on=False)
        _observe(hold, 20 + WINDOW + 1, doors_open=False, motion_on=False)
        assert not hold.held
        assert _floor(hold, 400) is None

    def test_closed_door_without_motion_does_not_hold(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=False)
        _observe(hold, 10, doors_open=False, motion_on=False)
        assert not hold.held

    def test_first_observation_closed_is_not_a_closing(self) -> None:
        """After a restart with no state, a shut door isn't 'just closed'."""
        hold = DoorHold(DoorHoldState())
        _observe(hold, 10, doors_open=False, motion_on=False)
        assert not hold.held

    def test_opening_releases(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, 300, doors_open=True, motion_on=False)
        assert not hold.held
        assert _floor(hold, 300) is None


class TestConfirmation:
    """Whether the hold has evidence of someone behind the shut door (#866).

    Opening the door, coming in and shutting it looks the same as opening
    it, going in briefly and shutting it on the way out: the PIR's run
    started while the door was open either way. Only something seen after
    the door shut tells them apart.
    """

    def _arrived_and_shut(self, hold: DoorHold) -> None:
        # Door opens, the PIR fires as they come through, the door shuts
        # 70 s later with the PIR still on, and the PIR clears a minute on.
        _observe(hold, 0, doors_open=False, motion_on=False)
        _observe(hold, 2, doors_open=True, motion_on=False)
        _observe(hold, 4, doors_open=True, motion_on=True)
        _observe(hold, 74, doors_open=False, motion_on=True)
        _observe(hold, 134, doors_open=False, motion_on=False)

    def test_arrival_alone_holds_but_is_not_confirmed(self) -> None:
        hold = DoorHold()
        self._arrived_and_shut(hold)
        assert hold.held
        assert not hold.state.confirmed

    def test_fresh_motion_behind_the_shut_door_confirms(self) -> None:
        hold = DoorHold()
        self._arrived_and_shut(hold)
        _observe(hold, 600, doors_open=False, motion_on=True)
        assert hold.state.confirmed
        _observe(hold, 610, doors_open=False, motion_on=False)
        assert hold.state.confirmed

    @staticmethod
    def _look(hold: DoorHold, seconds: float, doors_open: bool, active: list[str]):
        hold.observe(
            T0 + timedelta(seconds=seconds),
            doors_open=doors_open,
            motion_on=bool(active),
            active_motion=active,
            motion_window=WINDOW,
            max_hold=MAX_HOLD,
            fade_half_life=HALF_LIFE,
        )

    def test_a_second_pir_starting_while_the_first_is_on_confirms(self) -> None:
        """PIR A on through the close, then PIR B starts: fresh motion."""
        hold = DoorHold()
        self._look(hold, 0, False, [])
        self._look(hold, 2, True, [])
        self._look(hold, 4, True, ["a"])
        self._look(hold, 30, False, ["a"])  # shut with A on: an arrival
        assert hold.held
        assert not hold.state.confirmed
        self._look(hold, 40, False, ["a"])  # A carrying on alone: no
        assert not hold.state.confirmed
        self._look(hold, 50, False, ["a", "b"])  # B starts behind the door
        assert hold.state.confirmed

    def test_a_second_pir_while_awaiting_the_trailing_one_confirms(self) -> None:
        """A on before the door opened and through the close, then B starts."""
        hold = DoorHold()
        self._look(hold, 0, False, ["a"])
        self._look(hold, 2, True, ["a"])  # opened with A already on
        self._look(hold, 30, False, ["a"])  # shut, A still on: awaiting it
        assert not hold.held
        self._look(hold, 40, False, ["a", "b"])  # B starts behind the door
        assert hold.held
        assert hold.state.confirmed

    def test_per_sensor_state_survives_a_restart(self) -> None:
        hold = DoorHold()
        self._look(hold, 0, False, ["a"])
        restored = DoorHold(DoorHoldState.from_dict(hold.state.to_dict()))
        assert restored.state.motion_active == ["a"]

    def test_pir_trailing_on_after_the_close_does_not_confirm(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=False)
        _observe(hold, 2, doors_open=True, motion_on=False)
        _observe(hold, 4, doors_open=True, motion_on=True)
        for seconds in range(74, 200, 10):
            _observe(hold, seconds, doors_open=False, motion_on=True)
        assert hold.held
        assert not hold.state.confirmed

    def test_presence_at_the_close_confirms(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=True, motion_on=True)
        _observe(hold, 30, doors_open=False, motion_on=True, presence_on=True)
        assert hold.state.confirmed

    def test_presence_coming_on_behind_the_shut_door_confirms(self) -> None:
        hold = DoorHold()
        self._arrived_and_shut(hold)
        _observe(hold, 300, doors_open=False, motion_on=False, presence_on=True)
        assert hold.state.confirmed

    def test_opening_clears_confirmation(self) -> None:
        hold = DoorHold()
        self._arrived_and_shut(hold)
        _observe(hold, 600, doors_open=False, motion_on=True)
        _observe(hold, 700, doors_open=True, motion_on=False)
        assert not hold.state.confirmed
        _observe(hold, 704, doors_open=True, motion_on=True)
        _observe(hold, 740, doors_open=False, motion_on=True)
        assert hold.held
        assert not hold.state.confirmed

    def test_confirmation_lasts_through_the_fade_then_clears(self) -> None:
        hold = DoorHold()
        self._arrived_and_shut(hold)
        _observe(hold, 600, doors_open=False, motion_on=True)
        _observe(hold, 610, doors_open=False, motion_on=False)
        _observe(hold, 610 + MAX_HOLD + 1, doors_open=False, motion_on=False)
        assert not hold.held
        assert hold.state.confirmed
        _observe(
            hold, 610 + MAX_HOLD + 7 * HALF_LIFE, doors_open=False, motion_on=False
        )
        assert not hold.state.confirmed

    def test_confirmation_does_not_survive_a_restart(self) -> None:
        # The door may have opened and shut while Home Assistant was down.
        hold = DoorHold()
        self._arrived_and_shut(hold)
        _observe(hold, 600, doors_open=False, motion_on=True)
        assert hold.state.confirmed
        restored = DoorHold(
            DoorHoldState.from_dict({**hold.state.to_dict(), "confirmed": True})
        )
        assert restored.held
        assert not restored.state.confirmed
        # Fresh motion behind the shut door confirms it again.
        _observe(restored, 620, doors_open=False, motion_on=False)
        _observe(restored, 630, doors_open=False, motion_on=True)
        assert restored.state.confirmed


class TestExpiry:
    def test_held_since_stays_through_renewals(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, 60, doors_open=False, motion_on=False)
        _observe(hold, 120, doors_open=False, motion_on=True)
        assert hold.state.held_since == T0

    def test_motion_after_an_unobserved_deadline_starts_a_new_hold(self) -> None:
        """A restart past the deadline: the next hold has its own start (#705)."""
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True, max_hold=60)
        _observe(hold, 10, doors_open=False, motion_on=False, max_hold=60)
        # Nothing observed until well after the 60 s deadline.
        _observe(hold, 80, doors_open=False, motion_on=True, max_hold=60)
        assert hold.held
        assert hold.state.held_since == T0 + timedelta(seconds=80)

    def test_hold_counts_from_the_last_motion(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, 1800, doors_open=False, motion_on=True)
        _observe(hold, 1800 + MAX_HOLD - 1, doors_open=False, motion_on=False)
        assert hold.held

    def test_fades_over_the_half_life_after_max_hold(self) -> None:
        """Hand-computed: prior 2.8%, half-life 450 s.

        b = logit(0.028) = -3.547151, hold = logit(0.75) = 1.098612.
        One half-life into the fade: b + (hold - b) / 2 = -1.224270,
        sigmoid = 0.227186.
        """
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, MAX_HOLD + 100, doors_open=False, motion_on=False)
        assert not hold.held
        # The fade runs from when the hold ran out, not from this tick.
        assert hold.state.fade_from == T0 + timedelta(seconds=MAX_HOLD)
        floor = _floor(hold, MAX_HOLD + HALF_LIFE)
        assert floor == pytest.approx(-1.224270, abs=1e-6)
        assert sigmoid(floor) == pytest.approx(0.227186, abs=1e-6)

    def test_fade_is_dropped_after_six_half_lives(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, MAX_HOLD + 1, doors_open=False, motion_on=False)
        _observe(hold, MAX_HOLD + 6 * HALF_LIFE, doors_open=False, motion_on=False)
        assert hold.state.fade_from is None
        assert _floor(hold, MAX_HOLD + 6 * HALF_LIFE) is None

    def test_zero_max_hold_never_expires(self) -> None:
        """Wasp in Box's maximum duration of 0 means no limit."""
        hold = DoorHold()
        hold.observe(
            T0,
            doors_open=False,
            motion_on=True,
            motion_window=WINDOW,
            max_hold=0,
            fade_half_life=HALF_LIFE,
        )
        hold.observe(
            T0 + timedelta(days=1),
            doors_open=False,
            motion_on=False,
            motion_window=WINDOW,
            max_hold=0,
            fade_half_life=HALF_LIFE,
        )
        assert hold.held

    def test_motion_during_fade_rearms(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, MAX_HOLD + 1, doors_open=False, motion_on=False)
        _observe(hold, MAX_HOLD + 60, doors_open=False, motion_on=True)
        assert hold.held
        assert hold.state.fade_from is None


class TestFloorLevel:
    def test_threshold_above_75_is_cleared(self) -> None:
        """Hand-computed: threshold 0.8 -> logit(0.8) + 0.05 = 1.436294."""
        assert hold_logit(0.8) == pytest.approx(1.436294, abs=1e-6)
        assert sigmoid(hold_logit(0.8)) > 0.8

    def test_threshold_below_75_holds_at_75(self) -> None:
        assert hold_logit(0.5) == pytest.approx(logit(0.75))


class TestState:
    def test_round_trip(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        # Everything but confirmation, which a restart drops (see above).
        assert DoorHoldState.from_dict(hold.state.to_dict()) == replace(
            hold.state, confirmed=False
        )

    def test_malformed_falls_back_to_empty(self) -> None:
        assert DoorHoldState.from_dict({"held_from": "nonsense"}) == DoorHoldState()

    def test_restored_active_hold_carries_on(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        restored = DoorHold(DoorHoldState.from_dict(hold.state.to_dict()))
        _observe(restored, 60, doors_open=False, motion_on=False)
        assert restored.held

    def test_restored_fade_keeps_fading(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, MAX_HOLD + 10, doors_open=False, motion_on=False)
        assert not hold.held
        restored = DoorHold(DoorHoldState.from_dict(hold.state.to_dict()))
        floor = restored.floor_logit(
            T0 + timedelta(seconds=MAX_HOLD + 20),
            bias=logit(0.028),
            threshold=0.5,
            fade_half_life=HALF_LIFE,
        )
        assert floor is not None

    def test_future_timestamp_is_clamped_not_trusted(self) -> None:
        """A hold stamped after "now" must still expire max_hold after now."""
        future = T0 + timedelta(days=30)
        hold = DoorHold(DoorHoldState(held_from=future, doors_open=False))
        _observe(hold, 0, doors_open=False, motion_on=False)
        assert hold.state.held_from == T0
        _observe(hold, MAX_HOLD + 1, doors_open=False, motion_on=False)
        assert not hold.held

    @pytest.mark.parametrize(
        "payload",
        [
            None,
            "text",
            {"held_from": 5},
            {"held_from": "2026-13-45T00:00:00"},
            {"doors_open": "yes", "awaiting": 3},
        ],
    )
    def test_garbage_never_restores_a_hold(self, payload: object) -> None:
        state = DoorHoldState.from_dict(payload)  # type: ignore[arg-type]
        assert state.held_from is None
        assert state.fade_from is None


class TestInvalidSettings:
    """Bad numbers must not turn into a hold that never ends or a NaN floor."""

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -5.0])
    def test_invalid_max_hold_is_not_unlimited(self, bad: float) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True, max_hold=bad)
        _observe(hold, 7200, doors_open=False, motion_on=False, max_hold=bad)
        assert not hold.held

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -5.0])
    def test_invalid_half_life_never_gives_a_nan_floor(self, bad: float) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True)
        _observe(hold, MAX_HOLD + 10, doors_open=False, motion_on=False)
        floor = hold.floor_logit(
            T0 + timedelta(seconds=MAX_HOLD + 20),
            bias=logit(0.028),
            threshold=0.5,
            fade_half_life=bad,
        )
        assert floor is None or floor == floor  # noqa: PLR0124 - NaN check

    def test_invalid_motion_window_is_no_arrival(self) -> None:
        hold = DoorHold()
        _observe(hold, 0, doors_open=True, motion_on=False, motion_window=float("nan"))
        _observe(hold, 10, doors_open=True, motion_on=True, motion_window=float("nan"))
        _observe(
            hold, 20, doors_open=False, motion_on=False, motion_window=float("nan")
        )
        assert not hold.held

    def test_zero_max_hold_is_still_unlimited(self) -> None:
        """An explicit 0 is the documented "never expires", unlike a bad value."""
        hold = DoorHold()
        _observe(hold, 0, doors_open=False, motion_on=True, max_hold=0.0)
        _observe(hold, 10**6, doors_open=False, motion_on=False, max_hold=0.0)
        assert hold.held


class TestDoorsOpen:
    """How the coordinator reads door states (open wins, unreadable is None)."""

    @pytest.mark.parametrize(
        ("states", "expected"),
        [
            (["off"], False),
            (["closed", "off"], False),
            (["on"], True),
            (["open", "off"], True),
            (["unavailable"], None),
            (["unknown", "off"], None),
            (["opening"], None),
            (["unavailable", "on"], True),
            ([], False),
        ],
    )
    def test_reading(self, states: list[str], expected: bool | None) -> None:
        assert _doors_open(states) is expected


class TestAreaIntegration:
    """The hold floors the published probability; it never creates evidence."""

    async def test_held_area_reads_occupied(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.closed_door_hold = True
        coordinator._door_holds[area_name] = DoorHold(  # noqa: SLF001
            DoorHoldState(held_from=datetime.now(UTC), doors_open=False)
        )
        assert area.probability() >= 0.75
        assert area.occupied()

    async def test_setting_off_ignores_a_hold(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.closed_door_hold = False
        before = area.probability()
        coordinator._door_holds[area_name] = DoorHold(  # noqa: SLF001
            DoorHoldState(held_from=datetime.now(UTC), doors_open=False)
        )
        assert area.probability() == before

    async def test_area_without_doors_keeps_no_hold(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.closed_door_hold = True
        has_doors = any(
            e.type.input_type == InputType.DOOR for e in area.entities.entities.values()
        )
        coordinator._observe_door_hold(area_name, area, datetime.now(UTC))  # noqa: SLF001
        assert (coordinator.door_hold_for(area_name) is not None) == has_doors

    async def test_hold_is_not_ground_truth(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A held tick is labelled by the sensors alone (#558 criterion 5)."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        now = datetime.now(UTC)
        area.config.closed_door_hold = False
        label_off = coordinator._label_ground_truth(area_name, area, now)  # noqa: SLF001
        area.config.closed_door_hold = True
        coordinator._door_holds[area_name] = DoorHold(  # noqa: SLF001
            DoorHoldState(held_from=now, doors_open=False)
        )
        label_on = coordinator._label_ground_truth(  # noqa: SLF001
            area_name, area, now + timedelta(seconds=1)
        )
        assert label_on == label_off


class TestDoorDeviceMotion:
    """A door sensor's own motion channel never arms the hold.

    A contact sensor's vibration ("door moving") entity, configured as
    motion, fires as the door swings. Its timing from a real bedroom: on
    0.4 s before the contact read closed, which the hold took for someone
    arriving, so it held the room for whoever had just shut the door on
    their way out.
    """

    DOOR = "binary_sensor.bedroom_door_contact"
    DOOR_MOVING = "binary_sensor.bedroom_door_moving"
    DOOR_PRESENCE = "binary_sensor.bedroom_door_presence"
    ROOM_MOTION = "binary_sensor.bedroom_motion"

    @pytest.fixture
    def area_name(self, coordinator: AreaOccupancyCoordinator) -> str:
        """The first area: a door device (contact, moving, presence), a PIR."""
        from homeassistant.helpers import device_registry as dr, entity_registry as er  # noqa: PLC0415

        hass = coordinator.hass
        owner = MockConfigEntry(domain="test")
        owner.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=owner.entry_id, identifiers={("test", "bedroom_door")}
        )
        registry = er.async_get(hass)
        for object_id in (
            "bedroom_door_contact",
            "bedroom_door_moving",
            "bedroom_door_presence",
        ):
            registry.async_get_or_create(
                "binary_sensor",
                "test",
                object_id,
                suggested_object_id=object_id,
                device_id=device.id,
            )
        door_type = EntityType(
            input_type=InputType.DOOR,
            weight=0.0,
            prob_given_true=0.2,
            prob_given_false=0.02,
            active_states=[STATE_OPEN],
        )
        name = coordinator.get_area_names()[0]
        area = coordinator.get_area(name)
        area.config.closed_door_hold = True
        area.entities._entities = {  # noqa: SLF001
            self.DOOR: create_test_entity(
                entity_id=self.DOOR, entity_type=door_type, coordinator=coordinator
            ),
            self.DOOR_MOVING: create_test_entity(
                entity_id=self.DOOR_MOVING, coordinator=coordinator
            ),
            self.DOOR_PRESENCE: create_test_entity(
                entity_id=self.DOOR_PRESENCE, coordinator=coordinator
            ),
            self.ROOM_MOTION: create_test_entity(
                entity_id=self.ROOM_MOTION, coordinator=coordinator
            ),
        }
        assert area.entities.entities[self.DOOR_MOVING].device_id == device.id
        assert area.entities.entities[self.DOOR_PRESENCE].device_id == device.id
        assert area.entities.entities[self.ROOM_MOTION].device_id is None
        return name

    def _tick(
        self,
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        seconds: float,
        *,
        door: str,
        moving: str = STATE_OFF,
        motion: str = STATE_OFF,
        presence: str = STATE_OFF,
        presence_class: str = "presence",
    ) -> None:
        hass = coordinator.hass
        hass.states.async_set(self.DOOR, door)
        hass.states.async_set(self.DOOR_MOVING, moving, {"device_class": "motion"})
        hass.states.async_set(
            self.DOOR_PRESENCE, presence, {"device_class": presence_class}
        )
        hass.states.async_set(self.ROOM_MOTION, motion)
        coordinator._observe_door_hold(  # noqa: SLF001
            area_name,
            coordinator.get_area(area_name),
            T0 + timedelta(seconds=seconds),
        )

    def _held(self, coordinator: AreaOccupancyCoordinator, area_name: str) -> bool:
        hold = coordinator.door_hold_for(area_name)
        return hold is not None and hold.held

    async def test_leaving_and_shutting_the_door_does_not_hold(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """The recorded sequence: moving on at 0 s, door closed at 0.4 s."""
        self._tick(coordinator, area_name, -60, door=STATE_ON)
        self._tick(coordinator, area_name, 0, door=STATE_ON, moving=STATE_ON)
        self._tick(coordinator, area_name, 0.4, door=STATE_OFF, moving=STATE_ON)
        self._tick(coordinator, area_name, 14, door=STATE_OFF)
        assert not self._held(coordinator, area_name)

    async def test_door_moving_behind_a_closed_door_does_not_hold(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """The moving channel coming on after the close arms nothing either."""
        self._tick(coordinator, area_name, -60, door=STATE_ON)
        self._tick(coordinator, area_name, 0, door=STATE_OFF)
        self._tick(coordinator, area_name, 0.5, door=STATE_OFF, moving=STATE_ON)
        self._tick(coordinator, area_name, 14, door=STATE_OFF)
        assert not self._held(coordinator, area_name)

    async def test_room_motion_then_door_shut_still_holds(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """Someone seen by the room's own sensor, then the door shut: held."""
        self._tick(coordinator, area_name, -60, door=STATE_ON)
        self._tick(coordinator, area_name, 0, door=STATE_ON, motion=STATE_ON)
        self._tick(
            coordinator,
            area_name,
            5,
            door=STATE_OFF,
            moving=STATE_ON,
            motion=STATE_ON,
        )
        assert self._held(coordinator, area_name)

    @pytest.mark.parametrize("presence_class", ["presence", "occupancy"])
    async def test_presence_channel_on_the_door_device_still_holds(
        self,
        coordinator: AreaOccupancyCoordinator,
        area_name: str,
        presence_class: str,
    ) -> None:
        """A room-presence channel sharing the door's device arms the hold."""
        self._tick(coordinator, area_name, -60, door=STATE_ON)
        self._tick(
            coordinator,
            area_name,
            0,
            door=STATE_ON,
            presence=STATE_ON,
            presence_class=presence_class,
        )
        self._tick(
            coordinator,
            area_name,
            5,
            door=STATE_OFF,
            moving=STATE_ON,
            presence=STATE_ON,
            presence_class=presence_class,
        )
        assert self._held(coordinator, area_name)

    async def test_an_mmwave_on_through_the_close_confirms(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """Classified presence by its device, though it reports no presence class."""
        real = coordinator.sensor_kind

        def _kind(entity_id: str) -> tuple[str, str]:
            if entity_id == self.ROOM_MOTION:
                return KIND_PRESENCE, "radar on the same device (test)"
            return real(entity_id)

        with patch.object(coordinator, "sensor_kind", side_effect=_kind):
            self._tick(coordinator, area_name, -60, door=STATE_ON)
            self._tick(coordinator, area_name, 0, door=STATE_ON, motion=STATE_ON)
            self._tick(coordinator, area_name, 300, door=STATE_ON, motion=STATE_ON)
            self._tick(coordinator, area_name, 305, door=STATE_OFF, motion=STATE_ON)
        hold = coordinator.door_hold_for(area_name)
        assert hold is not None
        assert hold.held
        assert hold.state.confirmed

    async def test_door_moving_still_counts_as_motion_evidence(
        self, coordinator: AreaOccupancyCoordinator, area_name: str
    ) -> None:
        """Only the hold ignores it: the probability still rises with it."""
        area = coordinator.get_area(area_name)
        self._tick(coordinator, area_name, 0, door=STATE_ON)
        before = area.probability()
        self._tick(coordinator, area_name, 1, door=STATE_ON, moving=STATE_ON)
        assert area.entities.entities[self.DOOR_MOVING].evidence is True
        assert area.probability() > before


class TestSettingDefaults:
    """Existing areas follow Wasp in Box; new bathrooms start with it on."""

    @pytest.mark.parametrize(
        ("area", "expected"),
        [
            ({"closed_door_hold": False, "wasp_enabled": True}, False),
            ({"closed_door_hold": True, "purpose": "social"}, True),
            ({"wasp_enabled": True, "purpose": "social"}, True),
            ({"wasp_enabled": False, "purpose": "bathroom"}, False),
            ({"purpose": "bathroom"}, True),
            ({"purpose": "social"}, False),
        ],
    )
    def test_form_default(self, area: dict, expected: bool) -> None:
        assert _closed_door_hold_default(area) is expected

    async def test_loader_follows_wasp_when_unset(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area = coordinator.get_area(coordinator.get_area_names()[0])
        config = area.config
        config._load_config({"wasp_enabled": True, "purpose": "social"})  # noqa: SLF001
        assert config.closed_door_hold is True
        config._load_config({"purpose": "bathroom"})  # noqa: SLF001
        assert config.closed_door_hold is False
        config._load_config({"purpose": "bathroom", "closed_door_hold": True})  # noqa: SLF001
        assert config.closed_door_hold is True
