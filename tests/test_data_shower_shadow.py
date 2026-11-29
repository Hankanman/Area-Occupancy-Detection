"""Tests for the showering decay-stretch shadow (#676).

The timings come from the four showers in #676's bathroom (2026-11-24 to
2026-11-28): today's model cleared the room 9.7, 13.2 and 9.9 minutes after
the last motion with the person still in the shower, who moved again 12.1,
14.2 and 15.2 minutes after it.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.activity import ActivityId
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.data.shower_shadow import (
    EPISODE_MAX_SECONDS,
    HUMIDITY_DROP,
    ShowerShadow,
    ShowerState,
)

T0 = datetime(2026, 11, 28, 13, 0, 0, tzinfo=UTC)


def _tick(
    shadow: ShowerShadow,
    seconds: float,
    *,
    present: bool = False,
    occupied: bool = True,
    showering: bool = True,
    humidity: float | None = 99.0,
) -> None:
    shadow.observe(
        T0 + timedelta(seconds=seconds),
        present=present,
        occupied=occupied,
        showering=showering,
        humidity=humidity,
    )


def _quiet_spell(
    shadow: ShowerShadow,
    *,
    live_clear: float,
    resume: float | None,
    humidity: float = 99.0,
    fall_at: float | None = None,
) -> None:
    """Motion at 0, quiet from 1 s; live clears at ``live_clear``."""
    _tick(shadow, 0, present=True, humidity=humidity)
    end = resume if resume is not None else EPISODE_MAX_SECONDS + 60
    second = 1.0
    while second < end:
        falling = fall_at is not None and second >= fall_at
        _tick(
            shadow,
            second,
            occupied=second < live_clear,
            humidity=humidity - HUMIDITY_DROP - 1 if falling else humidity,
        )
        second += 15
    if resume is not None:
        _tick(shadow, resume, present=True, humidity=humidity)


def _stretch(shadow: ShowerShadow, key: str) -> dict:
    summary = shadow.summary()
    assert summary is not None
    return summary["stretches"][key]


class TestFalseVacancies:
    @pytest.mark.parametrize(
        ("live_clear", "resume", "avoided_x15", "avoided_x2"),
        [
            # Shower A: 1.5 x 584 = 876 s >= 727 s.
            (584, 727, 1, 1),
            # Shower C: 1.5 x 789 = 1183.5 s >= 851 s.
            (789, 851, 1, 1),
            # Shower D: 1.5 x 594 = 891 s < 911 s; 2 x 594 = 1188 s.
            (594, 911, 0, 1),
        ],
    )
    def test_showers_from_the_issue(
        self, live_clear: float, resume: float, avoided_x15: int, avoided_x2: int
    ) -> None:
        shadow = ShowerShadow()
        _quiet_spell(shadow, live_clear=live_clear, resume=resume)
        summary = shadow.summary()
        assert summary is not None
        assert summary["false_vacancies_live"] == 1
        assert _stretch(shadow, "x1.5")["false_vacancies_avoided"] == avoided_x15
        assert _stretch(shadow, "x2")["false_vacancies_avoided"] == avoided_x2

    def test_gap_the_live_model_rode_through_is_not_counted(self) -> None:
        shadow = ShowerShadow()
        _quiet_spell(shadow, live_clear=10_000, resume=300)
        assert shadow.summary() is None

    def test_showering_detected_after_motion_stops_still_opens(self) -> None:
        """Shower A: Showering came 25 s after the last motion."""
        shadow = ShowerShadow()
        _tick(shadow, 0, present=True, showering=False)
        _tick(shadow, 10, showering=False)
        assert shadow.state.episode is None
        _tick(shadow, 35)
        assert shadow.state.episode is not None
        assert shadow.state.episode.start == T0 + timedelta(seconds=10)


class TestExtraOccupancy:
    def test_exit_with_saturated_room_costs_the_stretch(self) -> None:
        """Shower C's exit: live cleared at 669 s and humidity stayed up."""
        shadow = ShowerShadow()
        _quiet_spell(shadow, live_clear=669, resume=None)
        summary = shadow.summary()
        assert summary is not None
        assert summary["ended"] == 1
        # 0.5 x 669 = 334.5 s and 669 s.
        assert _stretch(shadow, "x1.5")["extra_occupancy_minutes"] == pytest.approx(5.6)
        assert _stretch(shadow, "x2")["extra_occupancy_minutes"] == pytest.approx(11.2)

    def test_humidity_falling_cuts_the_stretch(self) -> None:
        shadow = ShowerShadow()
        _quiet_spell(shadow, live_clear=600, resume=None, fall_at=751)
        # Humidity first reads as falling on the 751 s tick: 151 s extra.
        assert _stretch(shadow, "x2")["extra_occupancy_minutes"] == pytest.approx(2.5)

    def test_humidity_falling_before_live_clear_costs_nothing(self) -> None:
        shadow = ShowerShadow()
        _quiet_spell(shadow, live_clear=600, resume=None, fall_at=200)
        assert _stretch(shadow, "x2")["extra_occupancy_minutes"] == 0.0

    def test_no_episode_when_humidity_already_falling(self) -> None:
        """Showers B and D: humidity was falling when the motion stopped."""
        shadow = ShowerShadow()
        _tick(shadow, 0, present=True, humidity=99.99)
        _tick(shadow, 10, humidity=99.99 - HUMIDITY_DROP)
        assert shadow.state.episode is None

    def test_late_return_is_a_new_visit(self) -> None:
        shadow = ShowerShadow()
        _quiet_spell(shadow, live_clear=669, resume=EPISODE_MAX_SECONDS + 120)
        summary = shadow.summary()
        assert summary is not None
        assert summary["ended"] == 1
        assert summary["resumed"] == 0

    def test_late_return_with_no_tick_between_is_ended(self) -> None:
        """A return past the window with nothing in between (a restart)."""
        shadow = ShowerShadow()
        _tick(shadow, 0, present=True)
        _tick(shadow, 10)
        _tick(shadow, 600, occupied=False)
        _tick(shadow, EPISODE_MAX_SECONDS + 300, present=True)
        summary = shadow.summary()
        assert summary is not None
        assert summary["ended"] == 1
        assert summary["resumed"] == 0
        assert summary["false_vacancies_live"] == 0


class TestGuards:
    def test_no_episode_without_showering_or_humidity(self) -> None:
        shadow = ShowerShadow()
        _tick(shadow, 0, present=True, showering=False)
        _tick(shadow, 10, showering=False)
        _tick(shadow, 20, humidity=None)
        assert shadow.state.episode is None

    def test_no_episode_when_unoccupied(self) -> None:
        shadow = ShowerShadow()
        _tick(shadow, 0, present=True)
        _tick(shadow, 10, occupied=False)
        assert shadow.state.episode is None


class TestState:
    def test_round_trip(self) -> None:
        shadow = ShowerShadow()
        _quiet_spell(shadow, live_clear=584, resume=727)
        _tick(shadow, 800)
        restored = ShowerState.from_dict(shadow.state.to_dict())
        assert restored == shadow.state

    def test_malformed_falls_back_to_empty(self) -> None:
        assert ShowerState.from_dict({"episode": {"start": "x"}}) == ShowerState()


class TestCoordinator:
    async def test_areas_without_humidity_are_not_scored(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entities = area.entities.entities
        for entity_id in [
            eid
            for eid, entity in entities.items()
            if entity.type.input_type == InputType.HUMIDITY
        ]:
            del entities[entity_id]
        now = datetime.now(UTC)
        coordinator._observe_shower_shadow(area_name, area, now, True)  # noqa: SLF001
        assert coordinator.shower_shadow_for(area_name) is None

        before = area.probability()
        humidity = Mock()
        humidity.type.input_type = InputType.HUMIDITY
        humidity.state = "99.5"
        entities["sensor.test_humidity"] = humidity
        with patch.object(
            type(area),
            "detected_activity",
            return_value=Mock(activity_id=ActivityId.SHOWERING),
        ):
            coordinator._observe_shower_shadow(  # noqa: SLF001
                area_name, area, now, True
            )
        del entities["sensor.test_humidity"]
        assert coordinator.shower_shadow_for(area_name) is not None
        # Shadow only: the live probability is untouched.
        assert area.probability() == before
