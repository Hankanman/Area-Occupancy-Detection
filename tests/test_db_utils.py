"""Tests for database utility functions."""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import random

import pytest
from sqlalchemy.exc import SQLAlchemyError

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.db.utils import (
    is_intervals_empty,
    occupied_reach,
    overlap_seconds,
    prepare_occupied_intervals,
)
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util


class TestIsIntervalsEmpty:
    """Test is_intervals_empty function."""

    def test_empty_intervals(self, coordinator: AreaOccupancyCoordinator):
        """Test is_intervals_empty with empty intervals table."""
        db = coordinator.db
        result = is_intervals_empty(db)
        assert result is True

    def test_non_empty_intervals(self, coordinator: AreaOccupancyCoordinator):
        """Test is_intervals_empty with non-empty intervals table."""
        db = coordinator.db
        area_name = db.coordinator.get_area_names()[0]
        end = dt_util.utcnow()
        start = end - timedelta(seconds=60)

        # Ensure area and entity exist first (foreign key requirements)
        db.save_area_data(area_name)
        with db.get_session() as session:
            entity = db.Entities(
                entry_id=db.coordinator.entry_id,
                area_name=area_name,
                entity_id="binary_sensor.motion",
                entity_type="motion",
            )
            session.add(entity)
            session.commit()

        with db.get_session() as session:
            interval = db.Intervals(
                entry_id=db.coordinator.entry_id,
                area_name=area_name,
                entity_id="binary_sensor.motion",
                state="on",
                start_time=start,
                end_time=end,
                duration_seconds=60,
                aggregation_level="raw",
            )
            session.add(interval)
            session.commit()

        result = is_intervals_empty(db)
        assert result is False

    def test_no_such_table_error(
        self, coordinator: AreaOccupancyCoordinator, monkeypatch
    ):
        """Test is_intervals_empty when table doesn't exist."""
        db = coordinator.db

        @contextmanager
        def mock_session():
            class MockSession:
                def query(self, *args):
                    raise SQLAlchemyError("no such table: intervals")

                def close(self):
                    pass

            yield MockSession()

        monkeypatch.setattr(db, "get_session", mock_session)
        result = is_intervals_empty(db)
        assert result is True  # Should return True when table doesn't exist

    def test_other_sqlalchemy_error(
        self, coordinator: AreaOccupancyCoordinator, monkeypatch
    ):
        """Test is_intervals_empty with other SQLAlchemy error."""
        db = coordinator.db

        @contextmanager
        def mock_session():
            class MockSession:
                def query(self, *args):
                    raise SQLAlchemyError("Connection error")

                def close(self):
                    pass

            yield MockSession()

        monkeypatch.setattr(db, "get_session", mock_session)
        result = is_intervals_empty(db)
        assert result is True  # Should return True as fallback

    def test_home_assistant_error(
        self, coordinator: AreaOccupancyCoordinator, monkeypatch
    ):
        """Test is_intervals_empty with HomeAssistantError."""
        db = coordinator.db

        @contextmanager
        def mock_session():
            raise HomeAssistantError("Database error")

        monkeypatch.setattr(db, "get_session", mock_session)
        result = is_intervals_empty(db)
        assert result is True  # Should return True as fallback


def _scan_overlap(
    start: datetime, end: datetime, intervals: list[tuple[datetime, datetime]]
) -> float:
    """The full scan analyze_binary_likelihoods used before the index."""
    seconds = 0.0
    for occ_start, occ_end in intervals:
        overlap_start = max(start, occ_start)
        overlap_end = min(end, occ_end)
        if overlap_start < overlap_end:
            seconds += (overlap_end - overlap_start).total_seconds()
    return seconds


class TestOverlapSeconds:
    """``overlap_seconds`` gives exactly what scanning every interval gives."""

    BASE = datetime(2026, 11, 1, tzinfo=UTC)

    def _at(self, minutes: float) -> datetime:
        return self.BASE + timedelta(minutes=minutes)

    def _index(
        self, intervals: list[tuple[datetime, datetime]]
    ) -> tuple[list[datetime], list[datetime], list[datetime]]:
        starts, ends = prepare_occupied_intervals(intervals)
        return starts, ends, occupied_reach(ends)

    def test_no_intervals_cover_nothing(self) -> None:
        assert overlap_seconds(self._at(0), self._at(60), *self._index([])) == 0.0

    def test_touching_ends_do_not_overlap(self) -> None:
        index = self._index([(self._at(0), self._at(10)), (self._at(20), self._at(30))])
        assert overlap_seconds(self._at(10), self._at(20), *index) == 0.0
        assert overlap_seconds(self._at(5), self._at(25), *index) == 600.0

    def test_a_long_early_interval_is_still_found(self) -> None:
        # Starts first, ends last: only the running latest end finds it for
        # a span late in the day (sorted ends alone would skip it).
        long = (self._at(0), self._at(600))
        short = [(self._at(m), self._at(m + 5)) for m in (100, 200, 300)]
        index = self._index([*short, long])
        span = (self._at(500), self._at(550))
        assert overlap_seconds(*span, *index) == 3000.0
        assert overlap_seconds(*span, *index) == _scan_overlap(*span, [*short, long])

    @pytest.mark.parametrize("seed", range(25))
    def test_matches_the_full_scan_on_random_intervals(self, seed: int) -> None:
        rng = random.Random(seed)
        # Unsorted, overlapping, nested and touching: everything the cache
        # could conceivably hold.
        intervals = []
        for _ in range(rng.randint(0, 120)):
            start = rng.uniform(0, 3000)
            intervals.append((self._at(start), self._at(start + rng.uniform(0, 90))))
        index = self._index(intervals)
        for _ in range(200):
            start = rng.uniform(-50, 3050)
            span = (self._at(start), self._at(start + rng.uniform(0, 240)))
            assert overlap_seconds(*span, *index) == pytest.approx(
                _scan_overlap(*span, intervals), abs=1e-9
            )
