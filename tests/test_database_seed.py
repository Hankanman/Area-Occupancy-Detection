"""Tests for the one-off database seed (#500).

What matters: a history copied out of the database and read back from
statistics gives the database's own answers at that moment.
"""

from datetime import datetime, timedelta
import random

from freezegun.api import FrozenDateTimeFactory
import pytest

from custom_components.area_occupancy.const import AGGREGATION_PERIOD_HOURLY
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.data.occupancy_statistics import utc
from custom_components.area_occupancy.data.sensor_statistics import (
    LearnableSensors,
    likelihoods_from_hours,
)
from custom_components.area_occupancy.database_seed import read_sensor_history
from custom_components.area_occupancy.db.correlation import (
    analyze_binary_likelihoods,
    analyze_correlation,
)
from custom_components.area_occupancy.db.utils import (
    merge_with_tolerance,
    subtract_intervals,
)
from custom_components.area_occupancy.recorder_seed import sensor_hours

NOW = utc(2026, 11, 29, 14, 37)
Spans = list[tuple[datetime, datetime]]
DOOR = "binary_sensor.seed_door"
CO2 = "sensor.seed_co2"


def _spans(rng: random.Random, start: datetime, count: int, longest_min: int) -> Spans:
    raw = []
    for _ in range(count):
        s = start + timedelta(seconds=rng.uniform(0, (NOW - start).total_seconds()))
        raw.append(
            (s, min(NOW, s + timedelta(seconds=rng.uniform(60, longest_min * 60))))
        )
    return merge_with_tolerance(raw, timedelta(0))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seeded_likelihoods_equal_the_databases(
    coordinator: AreaOccupancyCoordinator,
    freezer: FrozenDateTimeFactory,
    seed: int,
) -> None:
    """Binary and numeric, numeric with both raw samples and hourly averages."""
    freezer.move_to(NOW)
    rng = random.Random(seed)
    start = NOW - timedelta(days=29)
    occupied = _spans(rng, start, 250, 120)
    reported = subtract_intervals([(start, NOW)], _spans(rng, start, 8, 600))
    candidate = _spans(rng, start, 150, 90)
    # Active only while reporting: candidate ∩ reported.
    active = subtract_intervals(candidate, subtract_intervals(candidate, reported))
    db = coordinator.db
    area_name = coordinator.get_area_names()[0]
    area = coordinator.areas[area_name]
    motion = area.config.sensors.motion[0]
    area.config.sensors.motion_timeout = 0
    db.save_area_data(area_name)
    db.save_entity_data()
    entry_id = coordinator.entry_id

    def busy(at: datetime) -> bool:
        return any(s <= at < e for s, e in occupied)

    with db.get_session() as session:
        for entity_id, spans, state in (
            (motion, occupied, "on"),
            (DOOR, active, "on"),
            (DOOR, subtract_intervals(reported, active), "off"),
        ):
            for s, e in spans:
                session.add(
                    db.Intervals(
                        entry_id=entry_id,
                        area_name=area_name,
                        entity_id=entity_id,
                        start_time=s,
                        end_time=e,
                        state=state,
                        duration_seconds=(e - s).total_seconds(),
                    )
                )
        # Raw samples for the last 7 days...
        for _ in range(500):
            at = NOW - timedelta(seconds=rng.uniform(0, 6.9 * 86400))
            session.add(
                db.NumericSamples(
                    entry_id=entry_id,
                    area_name=area_name,
                    entity_id=CO2,
                    timestamp=at,
                    value=rng.gauss(700 if busy(at) else 450, 60),
                )
            )
        # ...and hourly averages before that.
        hour = (NOW - timedelta(days=29)).replace(minute=0, second=0, microsecond=0)
        while hour < NOW - timedelta(days=7, hours=1):
            mid = hour + timedelta(minutes=30)
            session.add(
                db.NumericAggregates(
                    entry_id=entry_id,
                    area_name=area_name,
                    entity_id=CO2,
                    aggregation_period=AGGREGATION_PERIOD_HOURLY,
                    period_start=hour,
                    period_end=hour + timedelta(hours=1),
                    avg_value=rng.gauss(680 if busy(mid) else 460, 50),
                    sample_count=12,
                )
            )
            hour += timedelta(hours=1)
        session.commit()

    # The old analysis read these spans from its cache; the seed doesn't.
    spans = db.get_occupied_intervals(area_name, start)
    db.save_occupied_intervals_cache(area_name, spans, "motion_sensors")
    db_binary = analyze_binary_likelihoods(
        db, area_name, DOOR, 30, active_states=["on"]
    )
    db_numeric = analyze_correlation(db, area_name, CO2, 30, input_type=InputType.CO2)
    assert db_binary is not None
    assert db_numeric is not None
    assert db_binary["analysis_error"] is None

    sensors = LearnableSensors(binary={DOOR: ["on"]}, numeric=[CO2])
    history = read_sensor_history(db, area_name, sensors.binary, sensors.numeric, NOW)
    hours, current = sensor_hours(
        history.occupied, history.binary.items(), history.numeric.items(), NOW
    )
    mine = likelihoods_from_hours(hours, current, sensors, NOW)

    assert mine[DOOR]["analysis_error"] is None
    assert mine[DOOR]["prob_given_true"] == pytest.approx(
        db_binary["prob_given_true"], abs=1e-12
    )
    assert mine[DOOR]["prob_given_false"] == pytest.approx(
        db_binary["prob_given_false"], abs=1e-12
    )
    for key in (
        "correlation_coefficient",
        "mean_value_when_occupied",
        "mean_value_when_unoccupied",
        "std_dev_when_occupied",
        "std_dev_when_unoccupied",
        "confidence",
    ):
        assert mine[CO2][key] == pytest.approx(db_numeric[key], rel=1e-9), key
    for key in ("correlation_type", "analysis_error", "sample_count"):
        assert mine[CO2][key] == db_numeric[key], key


def test_a_seed_leaves_out_what_is_not_a_number() -> None:
    """Added up, it would spoil its hour, and the seed never be seen written."""
    at = utc(2026, 11, 2)
    sensor = CO2
    samples = [
        (at + timedelta(minutes=minute), value)
        for minute, value in enumerate((20.0, float("nan"), float("inf")))
    ]
    hours, _ = sensor_hours([], [], [(sensor, samples)], at + timedelta(hours=2))
    assert hours[at].numeric[sensor] == (0, 0, 0, 1, 20, 400)
