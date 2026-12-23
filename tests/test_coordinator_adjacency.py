"""Tests for the coordinator's adjacent-areas bookkeeping.

Trajectory recording, the in-memory adjacency snapshot, the neighbours
read from the config, and a small house driven through the real tick to
check that a house emptying or a departure elsewhere never lifts a room.
(The adjacency boost and decay modifier these once tested were retired
for house-wide context, #690.)
"""

from datetime import timedelta
from unittest.mock import patch

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.adjacency import LEVEL_2HOP_HOUR_OF_WEEK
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
    coordinator.adjacency_index = lambda: index  # type: ignore[method-assign]
    coordinator.transition_shadow.seed(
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
        assert coordinator._trajectory_tracker.snapshot() == []

        coordinator.hass.states.async_set(FIXTURE_MOTION, "off")
        coordinator.get_area(area_name).entities.get_entity(
            FIXTURE_MOTION
        ).has_new_evidence()
        await coordinator.update()

        assert [name for name, _ in coordinator._trajectory_tracker.snapshot()] == [
            area_name
        ]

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
        assert coordinator._trajectory_tracker.snapshot() == []

    def test_trajectory_hour_of_week_uses_local_time(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test the 0-167 bucket derives from local weekday and hour."""
        now = dt_util.utcnow().replace(microsecond=0)
        local = to_local(now)
        expected = local.weekday() * 24 + local.hour

        trajectory = coordinator.trajectory_for("anything", now=now)
        assert trajectory.hour_of_week == expected

    def test_trajectory_excludes_target_area(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that the target's own end events don't feed its trajectory."""
        now = dt_util.utcnow()
        tracker = coordinator._trajectory_tracker
        tracker.observe("bedroom", was_present=True, is_present=False, now=now)
        tracker.observe(
            "hallway",
            was_present=True,
            is_present=False,
            now=now + timedelta(seconds=1),
        )

        trajectory = coordinator.trajectory_for(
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
        await coordinator.async_load_adjacency_snapshot()
        # A learned global prior makes probability() consult the time-prior
        # cache; publish it, as the restore does at setup.
        area.prior.set_global_prior(0.3)
        area.prior.publish_time_priors({})

        now = dt_util.utcnow()
        tracker = coordinator._trajectory_tracker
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
        lookup = coordinator._adjacency_snapshot.lookup(
            from_area="kitchen",
            mid_area="hallway",
            to_area=area_name,
            hour_of_week=coordinator.trajectory_for(area_name, now=now).hour_of_week,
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
        await coordinator.async_load_adjacency_snapshot()
        snapshot = coordinator._adjacency_snapshot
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

        await coordinator.async_load_adjacency_snapshot()

        assert coordinator._adjacency_snapshot.adjacency_index == {
            name: {"Hallway"},
            "Hallway": {name},
        }
