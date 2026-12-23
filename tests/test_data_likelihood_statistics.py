"""Tests for the hourly sensor statistics behind the likelihoods (#500).

The parity tests build random histories in the database and compute the
likelihoods both ways: with the database's own analysis, and from hourly
sums of the same history.
"""

from datetime import datetime, timedelta
import random

from freezegun.api import FrozenDateTimeFactory
import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.data.intervals import (
    merge_with_tolerance,
    subtract_intervals,
)
from custom_components.area_occupancy.data.likelihood_statistics import (
    BinaryHour,
    NumericHour,
    SensorHourAccumulator,
    binary_likelihood,
    numeric_likelihood,
    window_seconds,
    window_totals,
)
from custom_components.area_occupancy.data.occupancy_statistics import (
    hour_start,
    seconds_per_hour,
    utc,
)
from custom_components.area_occupancy.db.correlation import (
    analyze_binary_likelihoods,
    analyze_correlation,
)

NOW = utc(2026, 11, 29, 14, 37)
DAYS = 30
Spans = list[tuple[datetime, datetime]]


def _spans(rng: random.Random, start: datetime, count: int, longest_min: int) -> Spans:
    raw = []
    for _ in range(count):
        s = start + timedelta(seconds=rng.uniform(0, (NOW - start).total_seconds()))
        raw.append(
            (s, min(NOW, s + timedelta(seconds=rng.uniform(60, longest_min * 60))))
        )
    return merge_with_tolerance(raw, timedelta(0))


def _intersect(a: Spans, b: Spans) -> Spans:
    return subtract_intervals(a, subtract_intervals(a, b))


def _occupied_cache(coordinator: AreaOccupancyCoordinator, occupied: Spans) -> str:
    db = coordinator.db
    area_name = coordinator.get_area_names()[0]
    db.save_area_data(area_name)
    db.save_occupied_intervals_cache(area_name, occupied, "motion_sensors")
    return area_name


def _current(hours: dict[datetime, tuple[float, ...]]) -> tuple[float, ...] | None:
    return hours.pop(hour_start(NOW), None)


class TestBinaryParity:
    @pytest.mark.parametrize("seed", [1, 2, 3, 4])
    def test_same_likelihoods_as_the_database(
        self,
        coordinator: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
        seed: int,
    ) -> None:
        freezer.move_to(NOW)
        rng = random.Random(seed)
        start = NOW - timedelta(days=DAYS - 1)
        occupied = _spans(rng, start, 200, 120)
        # The sensor reports most of the time, with gaps (unavailable).
        reported = subtract_intervals([(start, NOW)], _spans(rng, start, 10, 600))
        active = _intersect(_spans(rng, start, 150, 90), reported)
        area_name = _occupied_cache(coordinator, occupied)
        db = coordinator.db
        entity_id = "binary_sensor.test_door"
        with db.get_session() as session:
            inactive = subtract_intervals(reported, active)
            for spans, state in ((active, "on"), (inactive, "off")):
                for s, e in spans:
                    session.add(
                        db.Intervals(
                            entry_id=db.coordinator.entry_id,
                            area_name=area_name,
                            entity_id=entity_id,
                            start_time=s,
                            end_time=e,
                            state=state,
                            duration_seconds=(e - s).total_seconds(),
                        )
                    )
            session.commit()

        db_result = analyze_binary_likelihoods(
            db, area_name, entity_id, DAYS, active_states=["on"]
        )
        assert db_result is not None
        assert db_result["analysis_error"] is None

        active_occupied = seconds_per_hour(_intersect(active, occupied))
        active_empty = seconds_per_hour(subtract_intervals(active, occupied))
        reported_hours = seconds_per_hour(reported)
        hours = {
            h: (active_occupied.get(h, 0.0), active_empty.get(h, 0.0), r)
            for h, r in reported_hours.items()
        }
        occupied_hours = {h: (v,) for h, v in seconds_per_hour(occupied).items()}
        # Where the sensor's history starts (a day inside the window here),
        # as sensor_statistics.likelihood_results starts it.
        window_start = max(NOW - timedelta(days=DAYS), min(hours))
        sensor = window_totals(hours, window_start, NOW, _current(hours))
        occupied_total = window_totals(
            occupied_hours, window_start, NOW, _current(occupied_hours)
        )
        assert sensor is not None
        assert occupied_total is not None
        mine = binary_likelihood(
            BinaryHour(*sensor), occupied_total[0], window_seconds(window_start, NOW)
        )
        assert mine.analysis_error is None
        assert mine.prob_given_true == pytest.approx(
            db_result["prob_given_true"], abs=1e-12
        )
        assert mine.prob_given_false == pytest.approx(
            db_result["prob_given_false"], abs=1e-12
        )


class TestNumericParity:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_same_correlation_as_the_database(
        self,
        coordinator: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
        seed: int,
    ) -> None:
        """Raw samples (the last 7 days): the same means, deviations and r."""
        freezer.move_to(NOW)
        rng = random.Random(seed)
        start = NOW - timedelta(days=6)
        occupied = _spans(rng, start, 120, 120)
        area_name = _occupied_cache(coordinator, occupied)
        db = coordinator.db
        entity_id = "sensor.test_co2"
        samples: list[tuple[datetime, float]] = []
        for _ in range(600):
            at = start + timedelta(
                seconds=rng.uniform(0, (NOW - start).total_seconds())
            )
            busy = any(s <= at < e for s, e in occupied)
            samples.append((at, rng.gauss(700 if busy else 450, 60)))
        with db.get_session() as session:
            for at, value in samples:
                session.add(
                    db.NumericSamples(
                        entry_id=db.coordinator.entry_id,
                        area_name=area_name,
                        entity_id=entity_id,
                        timestamp=at,
                        value=value,
                    )
                )
            session.commit()

        db_result = analyze_correlation(
            db, area_name, entity_id, DAYS, input_type=InputType.CO2
        )
        assert db_result is not None

        hours: dict[datetime, list[float]] = {}
        for at, value in samples:
            busy = any(s <= at <= e for s, e in occupied)
            row = hours.setdefault(hour_start(at), [0.0] * 6)
            offset = 0 if busy else 3
            row[offset] += 1
            row[offset + 1] += value
            row[offset + 2] += value * value
        as_tuples = {h: tuple(v) for h, v in hours.items()}
        totals = window_totals(
            as_tuples, NOW - timedelta(days=DAYS), NOW, _current(as_tuples)
        )
        mine = numeric_likelihood(NumericHour(*totals) if totals else None)

        for key in (
            "correlation_coefficient",
            "mean_value_when_occupied",
            "mean_value_when_unoccupied",
            "std_dev_when_occupied",
            "std_dev_when_unoccupied",
            "confidence",
            "threshold_active",
            "threshold_inactive",
        ):
            assert mine[key] == pytest.approx(db_result[key], rel=1e-9), key
        for key in ("correlation_type", "analysis_error", "sample_count"):
            assert mine[key] == db_result[key], key


class TestResults:
    def test_binary_errors(self) -> None:
        day = 86400.0
        assert binary_likelihood(BinaryHour(1, 1, 1), 0, day).analysis_error == (
            "no_occupied_intervals"
        )
        assert binary_likelihood(BinaryHour(1, 1, 1), day, day).analysis_error == (
            "no_unoccupied_time"
        )
        assert binary_likelihood(None, 100, day).analysis_error == "no_sensor_data"
        assert binary_likelihood(BinaryHour(0, 0, 50), 100, day).analysis_error == (
            "no_active_intervals"
        )
        assert binary_likelihood(BinaryHour(0, 5, 50), 100, day).analysis_error == (
            "no_active_during_occupied"
        )

    def test_binary_clamps(self) -> None:
        result = binary_likelihood(BinaryHour(100, 0, 86400), 100, 86400 * 2)
        assert (result.prob_given_true, result.prob_given_false) == (0.95, 0.05)

    def test_numeric_errors(self) -> None:
        assert numeric_likelihood(None)["analysis_error"] == "too_few_samples"
        only_empty = NumericHour(0, 0, 0, 60, 60, 60)
        assert numeric_likelihood(only_empty)["analysis_error"] == "no_occupied_samples"
        flat = NumericHour(30, 30, 30, 30, 30, 30)
        result = numeric_likelihood(flat)
        assert result["correlation_coefficient"] == 0.0
        assert result["analysis_error"] == "no_correlation"

    def test_window_start_counts_its_share(self) -> None:
        start = utc(2026, 11, 2)
        hours = {start + timedelta(hours=h): (60.0, 2.0) for h in range(3)}
        now = start + timedelta(hours=3)
        totals = window_totals(hours, start + timedelta(minutes=45), now)
        assert totals == pytest.approx((60 * 2.25, 2 * 2.25))


class TestAccumulator:
    def test_ticks_give_the_same_sums_as_the_spans(self) -> None:
        rng = random.Random(3)
        acc = SensorHourAccumulator()
        t = utc(2026, 11, 2, 9, 40)
        end = t + timedelta(hours=4)
        occupied = False
        door = (False, True)
        value = 20.0
        done: dict[datetime, object] = {}
        expected: dict[datetime, list[float]] = {}
        samples: dict[datetime, list[float]] = {}
        occupied_hours: dict[datetime, float] = {}
        while t < end:
            if rng.random() < 0.05:
                occupied = rng.random() < 0.5
            if rng.random() < 0.05:
                door = (rng.random() < 0.5, rng.random() < 0.9)
            new_value = round(value + rng.choice((0.0, 0.0, 0.5, -0.5)), 1)
            if new_value != value or t == utc(2026, 11, 2, 9, 40):
                row = samples.setdefault(hour_start(t), [0.0] * 6)
                offset = 0 if occupied else 3
                row[offset] += 1
                row[offset + 1] += new_value
                row[offset + 2] += new_value * new_value
            value = new_value
            done.update(
                acc.observe(
                    t,
                    occupied=occupied,
                    binary={"door": door},
                    numeric={"temp": value},
                    max_gap_seconds=60,
                )
            )
            row = expected.setdefault(hour_start(t), [0.0, 0.0, 0.0])
            if door[1]:
                row[2] += 10
            if door[0]:
                row[0 if occupied else 1] += 10
            if occupied:
                occupied_hours[hour_start(t)] = (
                    occupied_hours.get(hour_start(t), 0) + 10
                )
            t += timedelta(seconds=10)
        done.update(
            acc.observe(t, occupied=False, binary={}, numeric={}, max_gap_seconds=60)
        )
        for hour, hours in done.items():
            assert hours.binary["door"] == pytest.approx(tuple(expected[hour])), hour
            assert hours.numeric["temp"] == pytest.approx(tuple(samples[hour])), hour
            assert hours.occupied == pytest.approx(occupied_hours.get(hour, 0.0))

    def test_round_trip_and_malformed(self) -> None:
        acc = SensorHourAccumulator()
        t = utc(2026, 11, 2, 10)
        acc.observe(
            t,
            occupied=True,
            binary={"door": (True, True)},
            numeric={"temp": 21.5},
            max_gap_seconds=60,
        )
        acc.observe(
            t + timedelta(seconds=30),
            occupied=False,
            binary={"door": (False, True)},
            numeric={"temp": 22.0},
            max_gap_seconds=60,
        )
        assert SensorHourAccumulator.from_dict(acc.to_dict()) == acc
        assert SensorHourAccumulator.from_dict({"hour": 5, "binary": [1]}) == (
            SensorHourAccumulator()
        )
