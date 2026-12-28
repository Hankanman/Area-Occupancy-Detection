"""Tests for the coordinator's adjacent-areas bookkeeping.

Trajectory recording, the in-memory adjacency snapshot, the neighbours
read from the config, and a small house driven through the real tick to
check that a house emptying or a departure elsewhere never lifts a room.
(The adjacency boost and decay modifier these once tested were retired
for house-wide context, #690.)
"""

from datetime import timedelta
from itertools import pairwise
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.learning.adjacency import (
    LEVEL_2HOP_HOUR_OF_WEEK,
    AdjacencySnapshot,
)
from custom_components.area_occupancy.time_utils import to_local
from homeassistant.util import dt as dt_util
from tests.conftest import create_test_area

# ruff: noqa: SLF001

# A motion sensor configured on the ``coordinator`` fixture's area.
FIXTURE_MOTION = "binary_sensor.motion_sensor_1"


def _motion_on(coordinator: AreaOccupancyCoordinator, area_name: str) -> None:
    """Turn a motion sensor on and run the evidence gate, as the listener does."""
    coordinator.hass.states.async_set(FIXTURE_MOTION, "on")
    coordinator.get_area(area_name).entities.get_entity(
        FIXTURE_MOTION
    ).has_new_evidence()


def _seed_adjacency(
    coordinator: AreaOccupancyCoordinator,
    adjacency: dict[str, set[str]],
    counts: dict[tuple[str, str], dict[str, float]],
) -> None:
    """Set the neighbours and seed identical live transition counts every hour.

    ``counts`` maps ``(from_area, mid_area)`` to ``{to_area: count}``.
    Filling all 168 hour-of-week buckets makes the exact-hour fallback
    levels fire whatever hour the test runs in. The neighbours are set
    directly: they can name areas the fixture doesn't configure, which the
    config can't (see ``TestAdjacencyIndexFromConfig`` for that path).
    """
    index = {area: set(neighbours) for area, neighbours in adjacency.items()}
    coordinator.transitions.adjacency_index = lambda: index  # type: ignore[method-assign]
    coordinator.transitions.shadow.seed(
        {
            f"{from_area}|{mid_area}": {hour: dict(tos) for hour in range(168)}
            for (from_area, mid_area), tos in counts.items()
        },
        dt_util.utcnow(),
    )


class TestTrajectoryBookkeeping:
    """Trajectory observation and hour-of-week bucketing."""

    async def test_departure_recorded_when_sensors_go_quiet(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that the area's motion going off lands in the tracker."""
        area_name = coordinator.get_area_names()[0]
        _motion_on(coordinator, area_name)
        await coordinator.update()
        assert coordinator.transitions.tracker.snapshot() == []

        coordinator.hass.states.async_set(FIXTURE_MOTION, "off")
        coordinator.get_area(area_name).entities.get_entity(
            FIXTURE_MOTION
        ).has_new_evidence()
        await coordinator.update()

        assert [name for name, _ in coordinator.transitions.tracker.snapshot()] == [
            area_name
        ]

    @pytest.mark.parametrize("stuck", [False, True])
    @pytest.mark.parametrize("someone", [False, True])
    async def test_a_player_going_off_is_a_departure_only_if_it_counted(
        self, coordinator: AreaOccupancyCoordinator, someone: bool, stuck: bool
    ) -> None:
        """A TV on a timer counted as someone leaving as it went off (#1205).

        Being called stuck while it is on isn't leaving either, and doesn't
        make one that was on by itself count.
        """
        area_name = coordinator.get_area_names()[0]
        entities = coordinator.get_area(area_name).entities.entities.values()
        motion, player = (
            next(e for e in entities if e.type.input_type is kind)
            for kind in (InputType.MOTION, InputType.MEDIA)
        )
        tracker = coordinator.transitions.tracker
        on: set[str] = set()
        called_stuck: set[str] = set()

        async def update() -> None:
            with (
                patch.object(
                    type(player), "evidence", property(lambda e: e.entity_id in on)
                ),
                patch.object(
                    type(player),
                    "is_stuck",
                    property(lambda e: e.entity_id in called_stuck),
                ),
            ):
                await coordinator.update()

        on.add(player.entity_id)
        if someone:
            on.add(motion.entity_id)
        await update()
        on.discard(motion.entity_id)
        await update()
        if stuck:
            called_stuck.add(player.entity_id)
        await update()
        assert tracker.snapshot() == []

        on.clear()
        await update()
        assert [name for name, _ in tracker.snapshot()] == [area_name] * someone

    async def test_probability_drop_is_not_a_departure(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that falling below the threshold doesn't record a departure.

        The previous tick was occupied and this one computes a low
        probability, but no sensor changed. A decay tail running out is
        not someone leaving; the learner records ends of sensor activity.
        """
        area_name = coordinator.get_area_names()[0]
        coordinator.data = {area_name: {"probability": 0.99, "occupied": True}}

        result = await coordinator.update()

        assert result[area_name]["occupied"] is False
        assert coordinator.transitions.tracker.snapshot() == []

    def test_trajectory_hour_of_week_uses_local_time(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test the 0-167 bucket derives from local weekday and hour."""
        now = dt_util.utcnow().replace(microsecond=0)
        local = to_local(now)
        expected = local.weekday() * 24 + local.hour

        trajectory = coordinator.transitions.trajectory_for("anything", now=now)
        assert trajectory.hour_of_week == expected

    def test_trajectory_excludes_target_area(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that the target's own end events don't feed its trajectory."""
        now = dt_util.utcnow()
        tracker = coordinator.transitions.tracker
        tracker.observe("bedroom", was_present=True, is_present=False, now=now)
        tracker.observe(
            "hallway",
            was_present=True,
            is_present=False,
            now=now + timedelta(seconds=1),
        )

        trajectory = coordinator.transitions.trajectory_for(
            "hallway", now=now + timedelta(seconds=2)
        )
        assert trajectory.prev_area == "bedroom"
        assert trajectory.prev_prev_area is None


class TestAdjacencySnapshot:
    """The refresh path reads adjacency data from memory, never SQLite."""

    async def test_update_runs_no_executor_jobs(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test a refresh stays off the executor pool.

        ``update`` runs on every sensor state change. It used to open a
        SQLite connection per fallback level per adjacency lookup inside
        an executor job, which delayed occupancy updates by seconds on
        slow hosts. With adjacency configured, a 2-hop trajectory (so
        every lookup level can be walked) and a learned prior, the whole
        refresh must now complete without a single executor job. (The
        runtime has no database at all since #721; the static check in
        test_statistics_only keeps it that way.)
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        _seed_adjacency(
            coordinator,
            {area_name: {"hallway"}, "hallway": {area_name, "kitchen"}},
            {("kitchen", "hallway"): {area_name: 6.0, "bedroom": 4.0}},
        )
        await coordinator.transitions.async_load_snapshot()
        # A learned global prior makes probability() consult the time-prior
        # cache; publish it, as the restore does at setup.
        area.prior.set_global_prior(0.3)
        area.prior.publish_time_priors({})

        now = dt_util.utcnow()
        tracker = coordinator.transitions.tracker
        tracker.observe(
            "kitchen",
            was_present=True,
            is_present=False,
            now=now - timedelta(seconds=2),
        )
        tracker.observe(
            "hallway",
            was_present=True,
            is_present=False,
            now=now - timedelta(seconds=1),
        )
        # This area's motion fires after the hallway departure.
        _motion_on(coordinator, area_name)

        with patch.object(
            coordinator.hass,
            "async_add_executor_job",
            side_effect=AssertionError("refresh used the executor"),
        ):
            await coordinator.update()

        # The 2-hop chain still resolves from the in-memory snapshot.
        lookup = coordinator.transitions.snapshot.lookup(
            from_area="kitchen",
            mid_area="hallway",
            to_area=area_name,
            hour_of_week=coordinator.transitions.trajectory_for(
                area_name, now=now
            ).hour_of_week,
        )
        assert lookup.level == LEVEL_2HOP_HOUR_OF_WEEK

    async def test_the_snapshot_holds_the_learned_counts(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The counts in use are the live learner's, once it is seeded."""
        area_name = coordinator.get_area_names()[0]
        _seed_adjacency(
            coordinator,
            {area_name: {"hallway"}, "hallway": {area_name}},
            {("hallway", ""): {area_name: 9.0, "kitchen": 1.0}},
        )
        await coordinator.transitions.async_load_snapshot()
        snapshot = coordinator.transitions.snapshot
        assert snapshot.adjacency_index == {
            area_name: {"hallway"},
            "hallway": {area_name},
        }
        assert snapshot.counts[("hallway", "")][0] == {area_name: 9.0, "kitchen": 1.0}


class TestAdjacencyIndexFromConfig:
    """The neighbours come from the areas' config, not the database (#721)."""

    async def test_ids_resolve_to_names_and_unknown_areas_drop(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Ids become area names, a name is kept, an unconfigured area goes.

        The rule the database's ``AreaRelationships`` sync applied.
        """
        name = coordinator.get_area_names()[0]
        hallway = create_test_area(
            coordinator, area_name="Hallway", entity_ids=["binary_sensor.hall"]
        )
        hallway.config.area_id = "hallway_id"
        coordinator.get_area(name).config.adjacent_areas = ["hallway_id", "attic"]
        hallway.config.adjacent_areas = [name]

        await coordinator.transitions.async_load_snapshot()

        assert coordinator.transitions.snapshot.adjacency_index == {
            name: {"Hallway"},
            "Hallway": {name},
        }


class TestHouse:
    """A small house driven through the real tick, as the decay timer does.

    Bedroom – Hallway – Kitchen in a line, one motion sensor each, the
    default purpose (social), a 50 % threshold, a learned prior of 0.1,
    and learned 1-hop transitions between neighbours (the learner only
    records adjacent pairs).
    """

    AREAS = ("Bedroom", "Hallway", "Kitchen")
    ADJACENCY = {
        "Bedroom": {"Hallway"},
        "Hallway": {"Bedroom", "Kitchen"},
        "Kitchen": {"Hallway"},
    }
    COUNTS = {
        ("Bedroom", ""): {"Hallway": 10.0},
        ("Hallway", ""): {"Kitchen": 8.0, "Bedroom": 2.0},
        ("Kitchen", ""): {"Hallway": 10.0},
    }

    @staticmethod
    def _motion(name: str) -> str:
        return f"binary_sensor.{name.lower()}_motion"

    async def _house(
        self, coordinator: AreaOccupancyCoordinator
    ) -> AreaOccupancyCoordinator:
        """Turn the shared fixture coordinator into the three-area house."""
        # Drop the fixture's own area: its dozen unset sensors aren't part
        # of the house.
        coordinator.areas.clear()
        for name in self.AREAS:
            area = create_test_area(
                coordinator,
                area_name=name,
                entity_ids=[self._motion(name)],
                threshold=0.5,
            )
            area.prior.set_global_prior(0.1)
            area.prior._cached_time_priors = {}
            coordinator.hass.states.async_set(self._motion(name), "off")
        _seed_adjacency(coordinator, self.ADJACENCY, self.COUNTS)
        await coordinator.transitions.async_load_snapshot()
        return coordinator

    async def _run(
        self,
        house: AreaOccupancyCoordinator,
        events: dict[int, list[tuple[str, str]]],
        until: int,
        on_tick: Any = None,
    ) -> list[tuple[int, dict[str, tuple[float, bool]]]]:
        """Apply sensor events and tick every 10 s; return each tick's state."""
        clock = {"now": dt_util.utcnow().replace(microsecond=0)}
        history = []
        with patch("homeassistant.util.dt.utcnow", side_effect=lambda: clock["now"]):
            house.data = await house.update()
            for t in range(0, until + 1, 10):
                for name, state in events.get(t, []):
                    house.hass.states.async_set(self._motion(name), state)
                    house.get_area(name).entities.get_entity(
                        self._motion(name)
                    ).has_new_evidence()
                for area in house.areas.values():
                    area.tick_decay()
                house.data = await house.update()
                if on_tick is not None:
                    on_tick(t, house)
                history.append(
                    (
                        t,
                        {
                            name: (entry["probability"], entry["occupied"])
                            for name, entry in house.data.items()
                        },
                    )
                )
                clock["now"] += timedelta(seconds=10)
        return history

    # Someone walks Bedroom → Hallway → Kitchen and leaves the house from
    # the Kitchen at t = 600 s.
    WALK = {
        0: [("Bedroom", "on")],
        120: [("Bedroom", "off"), ("Hallway", "on")],
        150: [("Hallway", "off"), ("Kitchen", "on")],
        600: [("Kitchen", "off")],
    }

    async def test_empty_house_only_decays(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that after everyone leaves, no probability rises or switches on.

        Each area's probability dropping below the threshold used to count
        as a departure and boost its neighbours for five minutes (up to
        0.5 × logit(0.99) = +2.3 logits here), pushing areas that were
        still decaying back over the threshold.
        """
        house = await self._house(coordinator)

        history = await self._run(house, self.WALK, until=600 + 2400)

        for name in self.AREAS:
            assert any(state[name][1] for t, state in history if t < 600)
        after = [state for t, state in history if t >= 600]
        for name in self.AREAS:
            probabilities = [state[name][0] for state in after]
            occupied = [state[name][1] for state in after]
            rises = [
                (before, now)
                for before, now in pairwise(probabilities)
                if now > before + 1e-9
            ]
            assert rises == [], f"{name} rose after the house emptied: {rises[:3]}"
            assert not any(now and not before for before, now in pairwise(occupied)), (
                f"{name} switched back on after the house emptied"
            )
            assert occupied[-1] is False

    async def test_departure_elsewhere_leaves_an_occupied_area_alone(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that the Bedroom emptying doesn't switch the Kitchen off.

        One person stays in the Kitchen while the Bedroom's motion stops at
        t = 60 s. P(Kitchen | Bedroom) is a learned 0, since the Bedroom's
        only neighbour is the Hallway, and that used to add
        0.5 × logit(0.01) = -2.3 logits to the Kitchen for five minutes
        once the Bedroom decayed below the threshold: its active motion
        sensor then read about 0.23.
        """
        house = await self._house(coordinator)

        history = await self._run(
            house,
            {0: [("Kitchen", "on"), ("Bedroom", "on")], 60: [("Bedroom", "off")]},
            until=1200,
        )

        kitchen = [state["Kitchen"] for t, state in history]
        assert all(occupied for _, occupied in kitchen)
        probabilities = [probability for probability, _ in kitchen]
        assert max(probabilities) - min(probabilities) < 1e-9


class TestMovesBetweenRooms:
    """The live learner sees each tick's labels for every area at once (#1208)."""

    async def _tick(
        self,
        coordinator: AreaOccupancyCoordinator,
        order: tuple[str, str],
        truth: dict[str, bool],
        decay: bool,
    ) -> None:
        if list(coordinator.areas) != list(order):
            coordinator.areas.clear()
            for name in order:
                create_test_area(coordinator, area_name=name)
        coordinator.transitions.snapshot = AdjacencySnapshot(
            adjacency_index={"Hall": {"Kitchen"}, "Kitchen": {"Hall"}}
        )
        for area in coordinator.areas.values():
            area.config.decay.enabled = decay
        with (
            patch.object(
                coordinator.ground_truth,
                "label",
                side_effect=lambda name, area, now: truth[name],
            ),
            patch.object(coordinator, "async_refresh", new=AsyncMock()),
            patch(
                "custom_components.area_occupancy.coordinator.async_track_point_in_time",
                return_value=None,
            ),
        ):
            if decay:
                await coordinator.update()
            else:
                await coordinator._handle_decay_timer(dt_util.utcnow())

    @pytest.mark.parametrize("decay", [True, False], ids=["update", "timer"])
    @pytest.mark.parametrize("order", [("Hall", "Kitchen"), ("Kitchen", "Hall")])
    async def test_a_same_tick_move_counts_in_either_area_order(
        self,
        coordinator: AreaOccupancyCoordinator,
        order: tuple[str, str],
        decay: bool,
    ) -> None:
        await self._tick(coordinator, order, {"Hall": True, "Kitchen": False}, decay)
        await self._tick(coordinator, order, {"Hall": False, "Kitchen": True}, decay)

        counts = coordinator.transitions.shadow.snapshot_counts()
        assert [list(tos) for tos in counts[("Hall", "")].values()] == [["Kitchen"]]

    async def test_the_first_tick_after_a_restart_keeps_the_restored_memory(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A room already occupied isn't someone arriving from next door."""
        state = coordinator.transitions.shadow.state
        state.occupied = {"Hall": False, "Kitchen": True}
        state.recent_ends = [("Hall", dt_util.utcnow() - timedelta(seconds=3))]

        await self._tick(
            coordinator, ("Hall", "Kitchen"), {"Hall": False, "Kitchen": True}, True
        )

        assert coordinator.transitions.shadow.snapshot_counts() == {}
