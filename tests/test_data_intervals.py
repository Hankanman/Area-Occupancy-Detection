"""Tests for the interval and active-state helpers in learning/intervals."""

from datetime import UTC, datetime, timedelta, timezone
import itertools
from types import SimpleNamespace
from typing import Any

from custom_components.area_occupancy.const import (
    DEFAULT_MEDIA_ACTIVE_STATES,
    DEFAULT_WINDOW_ACTIVE_STATE,
    MAX_INTERVAL_SECONDS,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.learning.intervals import (
    area_active_states_by_type,
    coalesce_state_rows,
    entity_active_states,
    intersect_intervals,
    is_active_state,
    is_timestamp_in_prepared_intervals,
    is_valid_state,
    merge_with_tolerance,
    prepare_occupied_intervals,
    resolve_active_states,
    subtract_intervals,
)
from homeassistant.util import dt as dt_util


class TestIsValidState:
    """Test is_valid_state function."""

    def test_valid_states(self):
        """Test that valid states return True."""
        assert is_valid_state("on") is True
        assert is_valid_state("off") is True
        assert is_valid_state("playing") is True
        assert is_valid_state("idle") is True
        assert is_valid_state(0) is True
        assert is_valid_state(1) is True
        assert is_valid_state(25.5) is True

    def test_invalid_states(self):
        """Test that invalid states return False."""
        assert is_valid_state("unknown") is False
        assert is_valid_state("unavailable") is False
        assert is_valid_state(None) is False
        assert is_valid_state("") is False
        assert is_valid_state("NaN") is False


def _scan(at: datetime, intervals: list[tuple[datetime, datetime]]) -> bool:
    """Whether any interval holds the instant, checked one by one."""
    return any(start <= at < end for start, end in intervals)


class TestPreparedIntervalLookup:
    """Tests for ``prepare_occupied_intervals`` + ``is_timestamp_in_prepared_intervals``.

    Agreement with a plain scan of every interval is the core invariant — the bisect-based lookup is only useful if it
    answers the same questions for the inputs the analysis pipeline
    produces (sorted, non-overlapping intervals).
    """

    def test_empty_inputs(self) -> None:
        starts, ends = prepare_occupied_intervals([])
        assert starts == [] and ends == []
        assert (
            is_timestamp_in_prepared_intervals(dt_util.utcnow(), starts, ends) is False
        )

    def test_membership_matches_a_full_scan(self) -> None:
        """Every probe lands the same answer through both code paths.

        Covers the boundary cases the legacy tests already enforce
        (start inclusive, end exclusive, gap, before, after) plus a
        deliberately-shuffled input order so the sort step inside
        ``prepare_occupied_intervals`` is exercised.
        """
        now = dt_util.utcnow()
        intervals = [
            (now + timedelta(hours=2), now + timedelta(hours=3)),  # second
            (now, now + timedelta(hours=1)),  # first
            (now + timedelta(hours=5), now + timedelta(hours=6)),  # third
        ]
        starts, ends = prepare_occupied_intervals(intervals)
        # Sort guarantee — bisect relies on it.
        assert starts == sorted(starts)

        probes = [
            now - timedelta(seconds=1),
            now,  # at start (inclusive)
            now + timedelta(minutes=30),  # inside first
            now + timedelta(hours=1),  # at end (exclusive)
            now + timedelta(hours=1, minutes=30),  # in gap
            now + timedelta(hours=2, minutes=30),  # inside second
            now + timedelta(hours=4),  # in gap
            now + timedelta(hours=5, minutes=30),  # inside third
            now + timedelta(hours=10),  # past end
        ]
        for probe in probes:
            assert is_timestamp_in_prepared_intervals(probe, starts, ends) == _scan(
                probe, intervals
            ), probe

    def test_naive_inputs_normalised_to_utc(self) -> None:
        """Naive datetimes are interpreted as UTC, matching ``to_utc``.

        The hot loop callers in ``analyze_correlation`` mostly pass
        already-aware datetimes (``from_db_utc`` re-attaches UTC), but
        this guards against a regression that breaks parity with the
        legacy helper for ``tzinfo=None`` inputs.
        """
        naive_now = dt_util.utcnow().replace(tzinfo=None)
        intervals = [(naive_now, naive_now + timedelta(hours=1))]
        starts, ends = prepare_occupied_intervals(intervals)
        # Endpoints are stored UTC-aware after normalisation.
        assert starts[0].tzinfo is not None
        assert ends[0].tzinfo is not None
        # Probe with a non-UTC aware timestamp that converts to a UTC
        # instant inside the interval — the helper must convert the
        # probe to UTC before comparison, otherwise a Sydney clock at
        # 12:30 wouldn't match a UTC interval covering ~04:30 UTC.
        plus_two = timezone(timedelta(hours=2))
        # naive_now + 30min, interpreted as UTC, then re-expressed as +02:00
        probe = (
            (naive_now + timedelta(minutes=30)).replace(tzinfo=UTC).astimezone(plus_two)
        )
        assert is_timestamp_in_prepared_intervals(probe, starts, ends) is True


class TestActiveStateResolution:
    """Active-state resolution shared by the ground-truth and live paths.

    Issue #520: ``build_presence_query`` resolved active states from
    ``DEFAULT_TYPES`` while ``Entity.evidence`` resolved them from the area's
    config. These helpers exist so both paths read one definition and cannot
    drift apart again.
    """

    def test_configured_states_win(self) -> None:
        """A non-empty configured list overrides the type default."""
        sensor_states = SimpleNamespace(media=["playing"])
        assert resolve_active_states(sensor_states, InputType.MEDIA) == {"playing"}

    def test_empty_configured_list_falls_back_to_default(self) -> None:
        """An empty list means "use defaults", matching ``EntityType``."""
        sensor_states = SimpleNamespace(media=[])
        assert resolve_active_states(sensor_states, InputType.MEDIA) == set(
            DEFAULT_MEDIA_ACTIVE_STATES
        )

    def test_missing_field_falls_back_to_default(self) -> None:
        """``SensorStates`` has no 'sleep' field, so sleep uses its default."""
        sensor_states = SimpleNamespace(media=["playing"])
        assert resolve_active_states(sensor_states, InputType.SLEEP) == {"on"}

    def test_no_sensor_states_falls_back_to_default(self) -> None:
        """A missing config object still resolves to the type default."""
        assert resolve_active_states(None, InputType.MEDIA) == set(
            DEFAULT_MEDIA_ACTIVE_STATES
        )

    def test_by_type_reads_area_config(
        self, coordinator: AreaOccupancyCoordinator, default_area: Any
    ) -> None:
        """Per-area resolution reflects that area's configured states."""
        default_area.config.sensor_states.media = ["playing"]

        resolved = area_active_states_by_type(
            coordinator, default_area.area_name, (InputType.MEDIA, InputType.SLEEP)
        )

        assert resolved[InputType.MEDIA] == {"playing"}
        assert resolved[InputType.SLEEP] == {"on"}

    def test_by_type_unknown_area_is_empty(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An unknown area resolves nothing rather than guessing defaults."""
        assert (
            area_active_states_by_type(coordinator, "No Such Area", (InputType.MEDIA,))
            == {}
        )

    def test_entity_map_matches_live_entity_states(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """The per-entity map is the same data ``Entity.evidence`` reads."""
        resolved = entity_active_states(coordinator_with_sensors)
        area = coordinator_with_sensors.get_area(
            coordinator_with_sensors.get_area_names()[0]
        )
        for entity_id, entity in area.entities.entities.items():
            if entity.active_states:
                assert resolved[entity_id] == set(entity.active_states)

    def test_entity_map_tolerates_entity_without_active_states(self) -> None:
        """An entity object that doesn't expose active_states is skipped.

        Numeric sensors resolve an active *range* rather than a state list,
        and duck-typed stand-ins may carry neither. One unusual entity must
        not take the recorder seed down, which falls back to "on" for anything
        missing here.
        """
        entity = SimpleNamespace(entity_id="sensor.co2")
        area = SimpleNamespace(
            entities=SimpleNamespace(entities={"sensor.co2": entity})
        )
        coordinator = SimpleNamespace(areas={"Office": area})

        assert entity_active_states(coordinator) == {}

    def test_is_active_state_plain_match(self) -> None:
        """A state present in the set is active."""
        assert is_active_state("paused", {"playing", "paused"}) is True
        assert is_active_state("idle", {"playing", "paused"}) is False

    def test_is_active_state_empty_set_is_never_active(self) -> None:
        """No configured states means nothing counts as active."""
        assert is_active_state("on", set()) is False

    def test_is_active_state_maps_binary_to_semantic(self) -> None:
        """A window configured as 'open' matches the recorded 'on'.

        Binary sensors record on/off; semantic configs say open/closed. The
        live evidence path maps between them, so ground truth must too.
        """
        semantic = {DEFAULT_WINDOW_ACTIVE_STATE}
        assert semantic == {"open"}
        assert is_active_state("on", semantic) is True
        assert is_active_state("off", semantic) is False


class TestSpanHelpers:
    """Interval arithmetic behind observed time (#574)."""

    T = datetime(2026, 9, 20, tzinfo=UTC)

    def _h(self, hours: float) -> datetime:
        return self.T + timedelta(hours=hours)

    def test_merge_bridges_small_gaps(self) -> None:
        spans = [
            (self._h(0), self._h(1)),
            (self._h(1.1), self._h(2)),
            (self._h(3), self._h(4)),
        ]
        assert merge_with_tolerance(spans, timedelta(minutes=10)) == [
            (self._h(0), self._h(2)),
            (self._h(3), self._h(4)),
        ]

    def test_subtract(self) -> None:
        assert subtract_intervals(
            [(self._h(0), self._h(10))],
            [(self._h(2), self._h(3)), (self._h(8), self._h(12))],
        ) == [(self._h(0), self._h(2)), (self._h(3), self._h(8))]

    def test_intersect(self) -> None:
        assert intersect_intervals(
            [(self._h(0), self._h(5)), (self._h(6), self._h(9))],
            [(self._h(4), self._h(7))],
        ) == [(self._h(4), self._h(5)), (self._h(6), self._h(7))]


class TestCoalesceStateRows:
    """One stored row per stretch, never a chain of overlapping ones (#576)."""

    T0 = datetime(2026, 9, 27, 10, 52, 18)

    def _at(self, hours: float = 0, minutes: float = 0, seconds: float = 0):
        return self.T0 + timedelta(hours=hours, minutes=minutes, seconds=seconds)

    def test_the_live_chain_becomes_one_row(self) -> None:
        """The rows found on a live install, each overlapping the last by 1h."""
        chain = [
            ("on", self.T0, datetime(2026, 9, 27, 11, 57, 30)),
            (
                "on",
                datetime(2026, 9, 27, 10, 57, 30),
                datetime(2026, 9, 27, 12, 57, 30),
            ),
            (
                "on",
                datetime(2026, 9, 27, 11, 57, 30),
                datetime(2026, 9, 27, 13, 57, 30),
            ),
        ]

        assert coalesce_state_rows(chain, {"on"}) == [
            ("on", self.T0, datetime(2026, 9, 27, 13, 57, 30))
        ]

    def test_different_states_stay_apart(self) -> None:
        rows = [
            ("on", self._at(), self._at(minutes=5)),
            ("off", self._at(minutes=5), self._at(hours=1)),
        ]

        assert coalesce_state_rows(rows, {"on"}) == rows

    def test_rows_within_a_second_are_one_stretch(self) -> None:
        rows = [
            ("off", self._at(), self._at(minutes=5)),
            ("off", self._at(minutes=5, seconds=1), self._at(minutes=9)),
        ]

        assert coalesce_state_rows(rows, {"on"}) == [
            ("off", self._at(), self._at(minutes=9))
        ]

    def test_active_stretch_is_capped_from_its_real_start(self) -> None:
        """25h of rows: kept as the first MAX_INTERVAL_SECONDS; off is never capped."""
        on_chain = [("on", self._at(hours=h), self._at(hours=h + 2)) for h in range(24)]
        off = [("off", self._at(hours=26), self._at(hours=60))]

        merged = coalesce_state_rows(on_chain + off, {"on"})

        assert merged == [
            ("on", self._at(), self._at(seconds=MAX_INTERVAL_SECONDS)),
            ("off", self._at(hours=26), self._at(hours=60)),
        ]

    def test_an_inverted_row_does_not_cut_the_row_it_falls_in(self) -> None:
        rows = [
            ("on", self._at(), self._at(hours=4)),
            ("off", self._at(hours=2), self._at(hours=1)),
        ]

        assert coalesce_state_rows(rows, {"on"}) == rows[:1]

    def test_inverted_rows_are_dropped(self) -> None:
        t = datetime(2026, 10, 3, 13, 0)
        rows = [
            ("on", t + timedelta(hours=1, minutes=2), t + timedelta(minutes=7)),
            ("on", t + timedelta(hours=1, minutes=2), t + timedelta(hours=2)),
        ]

        assert coalesce_state_rows(rows, {"on"}) == [
            ("on", t + timedelta(hours=1, minutes=2), t + timedelta(hours=2))
        ]


class TestCrossStateOverlap:
    """A provisional end never overlaps the next state (live leftovers)."""

    def test_earlier_row_is_clipped_at_the_next_state(self) -> None:
        t = datetime(2026, 10, 5, 21, 0)
        rows = [
            ("on", t, t + timedelta(minutes=30)),  # provisional end
            ("off", t + timedelta(minutes=10), t + timedelta(minutes=40)),
        ]

        assert coalesce_state_rows(rows, {"on"}) == [
            ("on", t, t + timedelta(minutes=10)),
            ("off", t + timedelta(minutes=10), t + timedelta(minutes=40)),
        ]

    def test_a_row_swallowed_by_the_next_state_is_dropped(self) -> None:
        t = datetime(2026, 10, 5, 21, 0)
        rows = [
            ("off", t, t + timedelta(minutes=5)),
            ("on", t, t + timedelta(minutes=20)),
        ]

        merged = coalesce_state_rows(rows, {"on"})

        assert all(end > start for _, start, end in merged)
        assert all(a[2] <= b[1] for a, b in itertools.pairwise(merged))
