"""Tests for away mode: who's home, the motion override and away priors (#584)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import pytest

from custom_components.area_occupancy.const import (
    AWAY_MOTION_GRACE_SECONDS,
    AWAY_MOTION_PAIR_SECONDS,
    AWAY_PRIOR,
    MAX_TICK_GAP_SECONDS,
    MIN_PRIOR,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.away import (
    AwayPrior,
    AwayPriorState,
    HouseholdAway,
    anyone_home,
)
from homeassistant.const import STATE_OFF, STATE_ON
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from tests.conftest import create_test_area

T0 = datetime(2026, 12, 1, 12, tzinfo=UTC)
DAY = 86400.0


def _t(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


class TestAnyoneHome:
    """Phones, the away entity and unknown presence."""

    @pytest.mark.parametrize(
        ("states", "away_on", "expected"),
        [
            (["home", "not_home"], False, "home"),
            (["not_home", "Work"], False, "away"),  # a zone's name is out
            # An untracked child is left out: motion covers them.
            (["not_home", "unknown"], False, "away"),
            (["not_home", None], False, "away"),
            (["unavailable"], False, "unknown"),  # nobody tracked
            (["unknown", "unavailable"], False, "unknown"),
            ([], False, "unknown"),  # nobody to ask: never away
            (["home", "unknown"], False, "home"),
            (["home"], True, "away"),  # the away entity overrides the phones
            ([], True, "away"),
        ],
    )
    def test_truth_table(
        self, states: list[str | None], away_on: bool, expected: str
    ) -> None:
        assert anyone_home(states, away_on) == expected


class TestHouseholdAway:
    def test_motion_in_one_room_is_not_enough(self) -> None:
        """A cat in the bedroom, over and over: still away."""
        household = HouseholdAway()
        for minute in range(0, 60, 5):
            household.saw_motion("bedroom", _t(minute * 60))
        assert household.away("away", _t(3600)) is True

    def test_two_rooms_within_five_minutes_end_away(self) -> None:
        """Someone arrives: hall, then the kitchen four minutes later."""
        household = HouseholdAway()
        household.saw_motion("hallway", T0)
        household.saw_motion("kitchen", _t(240))
        assert household.away("away", _t(240)) is False
        assert household.away("away", _t(240 + AWAY_MOTION_GRACE_SECONDS - 1)) is False
        assert household.away("away", _t(240 + AWAY_MOTION_GRACE_SECONDS)) is True

    def test_two_rooms_too_far_apart_dont(self) -> None:
        household = HouseholdAway()
        household.saw_motion("hallway", T0)
        household.saw_motion("kitchen", _t(AWAY_MOTION_PAIR_SECONDS + 1))
        assert household.away("away", _t(AWAY_MOTION_PAIR_SECONDS + 1)) is True

    def test_once_ended_one_room_keeps_it_ended(self) -> None:
        """A guest settles in the living room after walking in."""
        household = HouseholdAway()
        household.saw_motion("hallway", T0)
        household.saw_motion("living_room", _t(60))
        moment = 60.0
        for _ in range(4):
            moment += AWAY_MOTION_GRACE_SECONDS - 60
            household.saw_motion("living_room", _t(moment))
        assert household.away("away", _t(moment + 60)) is False

    @pytest.mark.parametrize("home", ["home", "unknown"])
    def test_only_away_reads_away(self, home: str) -> None:
        assert HouseholdAway().away(home, T0) is False  # type: ignore[arg-type]


class TestAwayPrior:
    def test_hand_computed_sequence(self) -> None:
        """10 s ticks: away 30 s (10 occupied, 20 engaged), then a 70 s gap.

        The tick at 30 s is still away, so only the gap guard keeps the
        70 s to the next tick from being credited.
        """
        assert MAX_TICK_GAP_SECONDS < 70
        learner = AwayPrior()
        steps = [
            (0, True, False, True),
            (10, True, True, False),  # motion overrode away
            (20, True, False, True),
            (30, True, False, False),
            (100, True, True, True),  # after a 70 s gap: nothing credited
        ]
        for seconds, away, present, engaged in steps:
            learner.observe(
                now=_t(seconds), away=away, present=present, engaged=engaged
            )
        assert learner.state.away_seconds == 30
        assert learner.state.occupied_away_seconds == 10
        assert learner.state.engaged_seconds == 20

    def test_cold_start_is_the_fixed_away_prior(self) -> None:
        assert AwayPrior().value(home_prior=0.3) == AWAY_PRIOR

    def test_learned_value_is_blended_by_away_time(self) -> None:
        """A room occupied 20% of six days away (a house-sitter's).

        (0.2 × 6 d + 0.01 × 1 d) / (6 d + 1 d) = 1.21 / 7 = 0.172857.
        """
        learner = AwayPrior(
            AwayPriorState(away_seconds=6 * DAY, occupied_away_seconds=1.2 * DAY)
        )
        assert learner.value(home_prior=0.3) == pytest.approx(1.21 / 7)

    def test_never_above_the_home_prior_nor_below_the_minimum(self) -> None:
        busy = AwayPrior(AwayPriorState(away_seconds=DAY, occupied_away_seconds=DAY))
        assert busy.value(home_prior=0.2) == 0.2
        empty = AwayPrior(AwayPriorState(away_seconds=30 * DAY))
        assert empty.value(home_prior=0.3) == MIN_PRIOR

    def test_snapshot(self) -> None:
        block = AwayPrior(AwayPriorState(away_seconds=7200)).snapshot(0.3, True)
        assert block == {
            "engaged": True,
            "away_prior": AWAY_PRIOR,
            "away_hours": 2.0,
            "engaged_hours": 0.0,
            "occupied_away_hours": 0.0,
        }

    def test_round_trip_and_shadow_era_payload(self) -> None:
        state = AwayPriorState(away_seconds=5, occupied_away_seconds=1, last_tick=T0)
        assert AwayPriorState.from_dict(state.to_dict()) == state
        shadow_era = {
            "away_seconds": 7200.0,
            "occupied_away_seconds": 72.0,
            "differ_seconds": 30.0,
            "differ_present_seconds": 0.0,
            "last_tick": T0.isoformat(),
            "last_away": True,
            "last_present": False,
            "last_differ": False,
        }
        restored = AwayPriorState.from_dict(shadow_era)
        assert restored.away_seconds == 7200.0
        assert restored.occupied_away_seconds == 72.0
        assert AwayPriorState.from_dict({"away_seconds": "x"}) == AwayPriorState()


class TestCoordinator:
    """Away lowers the probability live; real motion still reads occupied."""

    ENTITY = "input_boolean.away"

    def _away_entity(self, coordinator: AreaOccupancyCoordinator, state: str):
        coordinator.hass.states.async_set(self.ENTITY, state)
        return patch.object(
            type(coordinator.integration_config),
            "away_mode_entity",
            new_callable=PropertyMock,
            return_value=self.ENTITY,
        )

    async def test_phones_decide_without_an_away_entity(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        hass = coordinator.hass
        hass.states.async_set("person.a", "not_home")
        hass.states.async_set("person.b", "Work")
        assert coordinator.household.away() is True
        hass.states.async_set("person.b", "home")
        assert coordinator.household.away() is False

    async def test_an_off_away_entity_leaves_it_to_the_phones(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        coordinator.hass.states.async_set("person.a", "not_home")
        with self._away_entity(coordinator, STATE_OFF):
            assert coordinator.household.away() is True

    async def test_empty_house_reads_lower_and_motion_still_wins(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        coordinator = coordinator_with_sensors
        hass = coordinator.hass
        area = coordinator.get_area(coordinator.get_area_names()[0])
        area.prior.global_prior = 0.3
        for entity_id in ("binary_sensor.motion", "binary_sensor.motion2"):
            hass.states.async_set(entity_id, STATE_OFF, {"device_class": "motion"})
        hass.states.async_set("media_player.tv", "playing", {"device_class": "tv"})
        await hass.async_block_till_done()
        home = area.probability()

        with self._away_entity(coordinator, STATE_ON):
            away = area.probability()
            assert away < home
            assert area.area_prior() == AWAY_PRIOR

            # Motion in this room alone: the room reads occupied, even
            # though the house as a whole still reads away (one room could
            # be a pet).
            hass.states.async_set(
                "binary_sensor.motion", STATE_ON, {"device_class": "motion"}
            )
            await hass.async_block_till_done()
            await coordinator.update()
            assert coordinator.household.away() is True
            assert area.probability() >= area.threshold()

            # Motion in a second room within five minutes: people are moving
            # about, and the house stops reading away.
            coordinator.household._override.saw_motion(  # noqa: SLF001
                "Another Room", dt_util.utcnow()
            )
            assert coordinator.household.away() is False

    async def test_motion_in_two_configured_areas_ends_away(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Through the real motion path: one area isn't enough, two are.

        Two areas with their own motion sensors are configured; their names
        come from the coordinator, and motion reaches the household through
        ``update()``, as a state change would bring it.
        """
        coordinator.areas.clear()
        for name in ("First", "Second"):
            create_test_area(
                coordinator,
                area_name=name,
                entity_ids=[f"binary_sensor.{name.lower()}_motion"],
            )
        first, second = coordinator.get_area_names()
        hass = coordinator.hass

        def motion(area_name: str) -> None:
            entity_id = f"binary_sensor.{area_name.lower()}_motion"
            hass.states.async_set(entity_id, STATE_ON, {"device_class": "motion"})
            coordinator.get_area(area_name).entities.get_entity(
                entity_id
            ).has_new_evidence()

        with self._away_entity(coordinator, STATE_ON):
            motion(first)
            await coordinator.update()
            assert coordinator.household.away() is True  # one room: a pet?

            motion(second)
            await coordinator.update()
            now = dt_util.utcnow()
            assert coordinator.household.away(now) is False
            assert coordinator.household.away(now + timedelta(minutes=29)) is False
            assert coordinator.household.away(now + timedelta(minutes=31)) is True

    async def test_the_timer_publishes_when_the_house_turns_away(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Decay off everywhere: the away flip alone triggers a refresh."""
        for area in coordinator.areas.values():
            area.config.decay.enabled = False
        coordinator.household._published_away = False  # noqa: SLF001
        with (
            self._away_entity(coordinator, STATE_ON),
            patch.object(coordinator, "async_refresh") as refresh,
            patch(
                "custom_components.area_occupancy.coordinator.async_track_point_in_time",
                return_value=None,
            ),
        ):
            await coordinator._handle_decay_timer(dt_util.utcnow())  # noqa: SLF001
            refresh.assert_awaited_once()

            refresh.reset_mock()
            coordinator.household._published_away = True  # noqa: SLF001
            await coordinator._handle_decay_timer(dt_util.utcnow())  # noqa: SLF001
            refresh.assert_not_awaited()

    async def test_only_the_away_entity_is_left_out_of_prior_learning(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Everyday outings stay in the prior; a holiday (the entity) doesn't."""
        area_name = coordinator.get_area_names()[0]
        coordinator.hass.states.async_set("person.a", "not_home")
        with (
            patch.object(
                coordinator.ground_truth, "motion_reporting", return_value=True
            ),
            patch.object(coordinator.prior_statistics, "observe") as observe,
        ):
            await coordinator.update()
            assert coordinator.household.away() is True
            assert observe.call_args.kwargs["observed"] is True
            with self._away_entity(coordinator, STATE_ON):
                await coordinator.update()
            assert observe.call_args.kwargs["observed"] is False
        learner = coordinator.household.away_prior_for(area_name)
        assert learner is not None
        assert learner.state.last_away is True


async def test_an_unreadable_away_history_is_noted_and_skipped(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """The seed goes on with no away spans, and the run says what it lacked."""
    coordinator.household.away_spans = [Mock()]
    recorder = Mock(
        async_add_executor_job=AsyncMock(side_effect=RuntimeError("shut down"))
    )
    with (
        patch.object(
            type(coordinator.integration_config),
            "away_mode_entity",
            new_callable=PropertyMock,
            return_value="input_boolean.away",
        ),
        patch("homeassistant.helpers.recorder.get_instance", return_value=recorder),
    ):
        await coordinator.household.async_refresh_away_spans()

    assert coordinator.household.away_spans == []
    assert "the away-mode history" in coordinator.analysis.problems


@pytest.mark.parametrize("ahead", [timedelta(seconds=10), timedelta(days=30)])
def test_a_clock_that_was_ahead_does_not_stop_the_away_prior(
    ahead: timedelta,
) -> None:
    """A small step back is waited out; after a larger one counting restarts."""
    learner = AwayPrior()
    learner.observe(now=_t(0) + ahead, away=True, present=False)
    for seconds in (0, 30, 60):
        learner.observe(now=_t(seconds), away=True, present=False)
    assert learner.state.away_seconds == (60 if ahead.days else 50)
