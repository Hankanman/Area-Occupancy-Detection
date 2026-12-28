"""Tests for the anonymised training export (#690)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
import json
import re
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.metrics import AccuracyTally
from custom_components.area_occupancy.learning.occupancy_statistics import HourTotals
from custom_components.area_occupancy.learning.training_export import (
    RawArea,
    RawSensor,
    build_export,
    intervals,
    week_zero,
)
from custom_components.area_occupancy.service import (
    TRAINING_EXPORT_FILE,
    _export_training_data,
    _state_points,
)
from homeassistant.core import HomeAssistant, ServiceCall, State
from homeassistant.util import dt as dt_util

from .loaded import load

# A Wednesday, so the week's Monday is two days earlier.
LONDON = ZoneInfo("Europe/London")  # UTC in December
WEDNESDAY = datetime(2026, 12, 9, 10, 0, tzinfo=LONDON)


@pytest.fixture(autouse=True)
def _london_time() -> Iterator[None]:
    """Read times as London wall-clock, whatever the test run's default is."""
    original = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(LONDON)
    yield
    dt_util.set_default_time_zone(original)


MONDAY = datetime(2026, 12, 7)
DAY = 86400


def test_week_zero_is_the_local_monday() -> None:
    assert week_zero(WEDNESDAY) == MONDAY


def test_times_are_seconds_from_that_monday() -> None:
    start, end = WEDNESDAY, WEDNESDAY + timedelta(hours=2)
    points = [
        (WEDNESDAY + timedelta(minutes=10), True),
        (WEDNESDAY + timedelta(minutes=40), False),
        (WEDNESDAY + timedelta(minutes=90), True),  # still on at the end
    ]
    zero = week_zero(start)
    got = intervals(points, start, end, zero)
    base = 2 * DAY + 10 * 3600  # Wednesday 10:00
    assert got == [[base + 600, base + 2400], [base + 5400, base + 7200]]


def test_unknown_and_before_window_states_close_or_clip() -> None:
    start, end = WEDNESDAY, WEDNESDAY + timedelta(hours=1)
    zero = week_zero(start)
    base = 2 * DAY + 10 * 3600
    points = [
        (start - timedelta(hours=5), True),  # on before the window: clipped
        (start + timedelta(minutes=20), None),  # unknown closes it
    ]
    assert intervals(points, start, end, zero) == [[base, base + 1200]]


def test_a_stretch_over_the_autumn_change_does_not_end_before_it_starts() -> None:
    """On at 01:50 summer time, off 20 minutes later at 01:10 winter time."""
    opened = datetime(2026, 10, 25, 0, 50, tzinfo=UTC)
    closed = opened + timedelta(minutes=20)
    start = opened - timedelta(hours=1)
    zero = week_zero(start)
    for points in ([(opened, True), (closed, False)], [(opened, True)]):
        ((on, off),) = intervals(points, start, closed, zero)
        assert off == on


def test_areas_and_sensors_become_numbered_types() -> None:
    start, end = WEDNESDAY, WEDNESDAY + timedelta(hours=1)
    areas = [
        RawArea(
            "living",
            0.5,
            480.0,
            sensors=[RawSensor("motion", []), RawSensor("motion", [])],
        ),
        RawArea("living", 0.6, 300.0, sensors=[RawSensor("door", [])]),
    ]
    document = build_export(areas, start, end)
    assert list(document["areas"]) == ["living_1", "living_2"]
    assert list(document["areas"]["living_1"]["sensors"]) == ["motion_1", "motion_2"]
    assert list(document["areas"]["living_2"]["sensors"]) == ["door_1"]
    assert document["areas"]["living_2"]["threshold"] == 0.6


def test_accuracy_days_are_day_offsets_not_dates() -> None:
    start, end = WEDNESDAY, WEDNESDAY + timedelta(hours=1)
    area = RawArea(
        "living",
        0.5,
        480.0,
        accuracy={"2026-12-09": AccuracyTally(true_on=10, false_off=2)},
        context={"home|0|0": [5.0, 9.0]},
    )
    out = build_export([area], start, end)["areas"]["living_1"]
    assert out["accuracy_days"][0]["day"] == 2
    assert out["accuracy_days"][0]["false_off"] == 2.0
    assert out["context"] == {"home|0|0": [5.0, 9.0]}


def test_utc_times_are_read_as_local_in_every_series() -> None:
    """The recorder's hours are UTC; they must land on the same local clock."""
    original = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZoneInfo("America/New_York"))  # UTC-5 in December
    try:
        start = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)  # Wednesday 10:00 local
        end = start + timedelta(hours=3)
        hour = datetime(2026, 12, 9, 16, 0, tzinfo=UTC)  # Wednesday 11:00 local
        document = build_export(
            [RawArea("living", 0.5, 480.0, hours={hour: (1800.0, 3600.0)})],
            start,
            end,
            {hour: {"anyone_home_time": 3600.0}},
        )
    finally:
        dt_util.set_default_time_zone(original)
    base = 2 * DAY + 11 * 3600
    assert document["areas"]["living_1"]["hours"] == [[base, 1800.0, 3600.0]]
    assert document["house_hours"][0]["hour"] == base
    assert document["start_offset"] == 2 * DAY + 10 * 3600


def test_hourly_series_are_offsets_from_the_monday() -> None:
    start, end = WEDNESDAY, WEDNESDAY + timedelta(hours=3)
    hour = WEDNESDAY + timedelta(hours=1)
    document = build_export(
        [RawArea("living", 0.5, 480.0, hours={hour: (1800.0, 3600.0)})],
        start,
        end,
        {hour: {"anyone_home_time": 3600.0, "rooms_occupied_time": 5400.0}},
    )
    base = 2 * DAY + 11 * 3600  # Wednesday 11:00
    assert document["areas"]["living_1"]["hours"] == [[base, 1800.0, 3600.0]]
    assert document["house_hours"] == [
        {"hour": base, "anyone_home_time": 3600.0, "rooms_occupied_time": 5400.0}
    ]


async def test_service_file_has_no_names_or_dates(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, tmp_path
) -> None:
    """The written file carries no entity id, area name or calendar date."""
    load(hass, coordinator)
    hass.config.components.add("recorder")
    now = dt_util.utcnow()
    hour = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    rows: dict[str, list[State]] = {}
    for area in coordinator.areas.values():
        for index, entity_id in enumerate(area.entities.entities):
            rows[entity_id] = [
                State(entity_id, "on", last_changed=now - timedelta(hours=3 - index))
            ]
        if area.occupancy_entity_id:
            rows[area.occupancy_entity_id] = [
                State(
                    area.occupancy_entity_id,
                    "on",
                    last_changed=now - timedelta(hours=2),
                )
            ]
    recorder = Mock()
    recorder.async_add_executor_job = AsyncMock(return_value=rows)
    call = Mock(spec=ServiceCall)
    call.data = {"days": 2.0}

    with (
        patch(
            "custom_components.area_occupancy.service.get_instance",
            return_value=recorder,
        ),
        patch.object(hass.config, "path", side_effect=lambda f: str(tmp_path / f)),
        patch(
            "custom_components.area_occupancy.service.statistics_store.async_read_series",
            AsyncMock(return_value={hour: {"anyone_home_time": 3600.0}}),
        ),
        patch(
            "custom_components.area_occupancy.service.statistics_store.async_read_hours",
            AsyncMock(return_value={hour: HourTotals(1800.0, 3600.0)}),
        ),
    ):
        result = await _export_training_data(hass, call)

    assert result["file"] == TRAINING_EXPORT_FILE
    assert result["areas"] == len(coordinator.areas)
    text = (tmp_path / TRAINING_EXPORT_FILE).read_text(encoding="utf-8")
    document = json.loads(text)
    assert document["format"] == 1
    assert document["house_hours"][0]["anyone_home_time"] == 3600.0
    assert all(
        a["hours"][0][1:] == [1800.0, 3600.0] for a in document["areas"].values()
    )
    assert any(
        spans
        for exported in document["areas"].values()
        for spans in exported["sensors"].values()
    )

    lowered = text.lower()
    for name, area in coordinator.areas.items():
        assert name.lower() not in lowered
        assert area.config.area_id not in text
        for entity_id in area.entities.entities:
            assert entity_id not in text
            assert entity_id.split(".", 1)[1] not in lowered
        if area.occupancy_entity_id:
            assert area.occupancy_entity_id not in text
    # No calendar date or year: only seconds from a Monday.
    assert not re.search(r"\b20\d\d\b", text)
    assert not re.search(r"\d{4}-\d{2}-\d{2}", text)


def test_outages_are_no_observation_not_inactive() -> None:
    """An unreadable state is None, not observed quiet time (#883)."""
    base = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    rows = [
        State("binary_sensor.pir", value, last_changed=base + timedelta(minutes=i))
        for i, value in enumerate(["on", "off", "unavailable", "unknown", "on"])
    ]
    rows.append({"state": "", "last_changed": (base + timedelta(hours=1)).isoformat()})
    points = _state_points(rows, lambda state: state == "on")
    assert [value for _, value in points] == [True, False, None, None, True, None]
