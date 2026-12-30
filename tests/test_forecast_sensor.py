"""Tests for the forecast sensor and the get_forecast action (#695)."""

from __future__ import annotations

from datetime import datetime, timedelta
import itertools
from typing import Any
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
import probatio as vol
import pytest
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.area_occupancy.area import Area
from custom_components.area_occupancy.const import CONF_SENSOR_PRECISION, DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.forecast_hours import (
    hourly_forecast,
    next_hour,
)
from custom_components.area_occupancy.sensor import ForecastSensor
from custom_components.area_occupancy.service import async_setup_services
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.util import dt as dt_util

from .loaded import load

HOUR = timedelta(hours=1)


@pytest.fixture
async def london(hass: HomeAssistant) -> None:
    """Run the house on London time, which changes its clocks."""
    await hass.config.async_set_time_zone("Europe/London")


def _learn(area: Area) -> None:
    """Give every weekly slot its own learned value."""
    area.prior.set_global_prior(0.2)
    _ = area.prior.publish_time_priors(
        {
            (day, hour): (0.05 + 0.03 * hour + 0.01 * day, 4)
            for day in range(7)
            for hour in range(24)
        }
    )


def _sensor(coordinator: AreaOccupancyCoordinator, area: Area) -> ForecastSensor:
    return ForecastSensor(coordinator.get_area_handle(area.area_name))


async def _call(hass: HomeAssistant, service: str, data: dict[str, Any]) -> Any:
    return await hass.services.async_call(
        DOMAIN, service, data, blocking=True, return_response=True
    )


@pytest.fixture
async def services(hass: HomeAssistant, coordinator: AreaOccupancyCoordinator):
    """Register the actions against the test coordinator."""
    load(hass, coordinator)
    await async_setup_services(hass)


@pytest.mark.usefixtures("london")
@pytest.mark.parametrize(
    ("now", "local_hours"),
    [
        # 28 March 2027: 01:00 does not happen.
        ("2027-03-27T23:20:00+00:00", ["00", "02", "03"]),
        # 25 October 2026: 01:00 happens twice.
        ("2026-10-24T22:20:00+00:00", ["00", "01", "01", "02"]),
    ],
)
def test_clock_change_gives_24_real_hours(
    coordinator: AreaOccupancyCoordinator,
    default_area: Area,
    freezer: FrozenDateTimeFactory,
    now: str,
    local_hours: list[str],
) -> None:
    """The list is 24 hours of elapsed time, each with its own offset."""
    freezer.move_to(now)
    _learn(default_area)

    entries = _sensor(coordinator, default_area).extra_state_attributes["forecast"]

    starts = [datetime.fromisoformat(entry["start"]) for entry in entries]
    assert len(starts) == 24
    assert all(start.utcoffset() is not None for start in starts)
    stamps = [start.timestamp() for start in starts]
    assert [b - a for a, b in itertools.pairwise(stamps)] == [3600.0] * 23
    assert [f"{s.hour:02d}" for s in starts[: len(local_hours)]] == local_hours
    # Each entry reads the weekly slot of its own local hour.
    for start, entry in zip(starts, entries, strict=True):
        expected = default_area.prior.prior_for(start.weekday(), start.hour)
        assert entry["probability"] == round(expected, 4)


async def test_next_hour_follows_the_local_clock(hass: HomeAssistant) -> None:
    """A zone offset by half an hour starts its slots at :30 UTC."""
    await hass.config.async_set_time_zone("Asia/Kolkata")
    now = datetime(2026, 12, 21, 9, 45, tzinfo=dt_util.UTC)
    assert next_hour(now) == datetime(2026, 12, 21, 10, 30, tzinfo=dt_util.UTC)


def test_no_history_is_unknown(
    coordinator: AreaOccupancyCoordinator, default_area: Area
) -> None:
    """Nothing learned gives no state and no made-up numbers."""
    sensor = _sensor(coordinator, default_area)

    assert sensor.native_value is None
    entries = sensor.extra_state_attributes["forecast"]
    assert len(entries) == 24
    assert {entry["probability"] for entry in entries} == {None}


def test_unobserved_hour_is_none(default_area: Area) -> None:
    """A learned area still has no number for an hour it has never seen."""
    start = next_hour()
    local = dt_util.as_local(start)
    default_area.prior.set_global_prior(0.2)
    _ = default_area.prior.publish_time_priors(
        {(local.weekday(), local.hour): (0.6, 3)}
    )

    first, second = hourly_forecast(default_area.prior, start, start + 2 * HOUR)

    assert first["probability"] is not None
    assert second["probability"] is None


async def test_works_the_day_out_only_when_it_can_have_changed(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    default_area: Area,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Every refresh reads the sensor twice; a day's sums each time add up."""
    await hass.config.async_set_time_zone("Europe/London")
    freezer.move_to("2026-12-21T09:10:00+00:00")
    _learn(default_area)
    sensor = _sensor(coordinator, default_area)

    def read() -> tuple[int, float | None, list[Any]]:
        """How often the day was worked out, and what the sensor says."""
        with patch(
            "custom_components.area_occupancy.sensor.hourly_forecast",
            wraps=hourly_forecast,
        ) as worked_out:
            value = sensor.native_value
            entries = sensor.extra_state_attributes["forecast"]
        start = next_hour()
        assert entries == hourly_forecast(default_area.prior, start, start + 24 * HOUR)
        return worked_out.call_count, value, entries

    times, first, _ = read()
    assert times == 1
    freezer.move_to("2026-12-21T09:50:00+00:00")
    assert read()[:2] == (0, first)

    freezer.move_to("2026-12-21T10:00:00+00:00")
    times, second, _ = read()
    assert times == 1
    assert second != first

    default_area.prior.set_global_prior(0.6)
    times, third, _ = read()
    assert times == 1
    assert third != second

    _ = default_area.prior.publish_time_priors({})
    assert read()[:2] == (1, None)

    before = read()[2]
    await hass.config.async_set_time_zone("Asia/Tokyo")
    times, _, after = read()
    assert times == 1
    assert after[0]["start"] != before[0]["start"]


def test_attribute_is_not_recorded() -> None:
    """The 24-entry list stays out of the recorder (#894)."""
    assert "forecast" in ForecastSensor._unrecorded_attributes  # noqa: SLF001


@pytest.mark.usefixtures("london", "services")
async def test_sensor_action_and_card_agree(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    default_area: Area,
    freezer: FrozenDateTimeFactory,
) -> None:
    """One set of numbers: the sensor, get_forecast and the card's source."""
    freezer.move_to("2026-12-21T13:20:00+00:00")
    _learn(default_area)
    area_id = default_area.config.area_id
    sensor = _sensor(coordinator, default_area)

    response = await _call(hass, "get_forecast", {"area_id": area_id})
    card = await _call(hass, "get_time_priors", {"area_id": area_id})

    entries = response["areas"][area_id]["forecast"]
    assert entries == sensor.extra_state_attributes["forecast"]
    assert entries[0]["start"] == "2026-12-21T14:00:00+00:00"
    baseline = card["areas"][default_area.area_name]["slots_baseline"]
    for entry in entries:
        start = datetime.fromisoformat(entry["start"])
        assert entry["probability"] == baseline[f"{start.weekday()},{start.hour}"]
    assert sensor.native_value == pytest.approx(
        entries[0]["probability"] * 100, abs=0.5
    )


@pytest.mark.usefixtures("london", "services")
async def test_get_forecast_range(hass: HomeAssistant, default_area: Area) -> None:
    """Times without an offset are local, and the hour holding start counts."""
    area_id = default_area.config.area_id

    response = await _call(
        hass,
        "get_forecast",
        {
            "area_id": [area_id],
            "start": "2026-07-01 08:30:00",
            "end": "2026-07-01 11:00:00",
        },
    )

    assert [e["start"] for e in response["areas"][area_id]["forecast"]] == [
        f"2026-07-01T{hour}:00:00+01:00" for hour in ("08", "09", "10")
    ]


@pytest.mark.usefixtures("services")
@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"start": "2026-07-01 08:00", "end": "2026-07-01 08:00"}, "later"),
        ({"start": "2026-07-01 08:00", "end": "2026-07-08 09:00"}, "at most 7 days"),
        ({"area_id": "nowhere"}, "No configured area"),
    ],
)
async def test_get_forecast_rejects(
    hass: HomeAssistant, default_area: Area, data: dict[str, str], match: str
) -> None:
    """Empty, oversized and unknown requests are refused."""
    with pytest.raises(ServiceValidationError, match=match):
        await _call(
            hass, "get_forecast", {"area_id": default_area.config.area_id} | data
        )


@pytest.mark.usefixtures("services")
async def test_get_forecast_needs_an_area(hass: HomeAssistant) -> None:
    """An empty list of areas is refused."""
    with pytest.raises(vol.Invalid):
        await _call(hass, "get_forecast", {"area_id": []})


async def test_sensor_follows_the_hour_and_the_coordinator(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    default_area: Area,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Written each hour and on each refresh, until the entity is removed."""
    freezer.move_to("2026-12-21T13:59:00+00:00")
    sensor = _sensor(coordinator, default_area)
    sensor.hass = hass
    sensor.entity_id = "sensor.testing_occupancy_forecast"

    with patch.object(sensor, "async_write_ha_state") as write:
        await sensor.async_added_to_hass()
        freezer.move_to("2026-12-21T14:00:01+00:00")
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        assert write.call_count == 1

        # An analysis that relearns refreshes the coordinator.
        coordinator.async_update_listeners()
        assert write.call_count == 2

        sensor._call_on_remove_callbacks()  # noqa: SLF001
        freezer.move_to("2026-12-21T15:00:01+00:00")
        async_fire_time_changed(hass)
        coordinator.async_update_listeners()
        await hass.async_block_till_done()
        assert write.call_count == 2


def test_state_uses_the_sensor_precision(
    coordinator: AreaOccupancyCoordinator, default_area: Area
) -> None:
    """The state is rounded as the other percentage sensors are."""
    _learn(default_area)
    sensor = _sensor(coordinator, default_area)
    probability = sensor.extra_state_attributes["forecast"][0]["probability"]

    entry = coordinator.integration_config.config_entry
    with patch.object(entry, "options", {CONF_SENSOR_PRECISION: 0}):
        assert sensor.native_value == round(probability * 100)


@pytest.mark.usefixtures("london", "services")
@pytest.mark.parametrize(
    ("start", "end", "hours"),
    [
        ("2026-07-01 00:00:00", "2026-07-08 00:00:00", 168),
        # The week the clocks go back holds 169 hours, forward 167.
        ("2026-10-20 00:00:00", "2026-10-27 00:00:00", 169),
        ("2027-03-24 00:00:00", "2027-03-31 00:00:00", 167),
    ],
)
async def test_get_forecast_allows_seven_local_days(
    hass: HomeAssistant, default_area: Area, start: str, end: str, hours: int
) -> None:
    """Exactly seven days on the local calendar is accepted, a minute more isn't."""
    area_id = default_area.config.area_id
    data = {"area_id": area_id, "start": start}

    response = await _call(hass, "get_forecast", data | {"end": end})

    assert len(response["areas"][area_id]["forecast"]) == hours
    with pytest.raises(ServiceValidationError, match="at most 7 days"):
        await _call(
            hass, "get_forecast", data | {"end": end.replace("00:00:00", "00:01:00")}
        )


@pytest.mark.usefixtures("london", "services")
@pytest.mark.parametrize(
    "data",
    [
        {"start": "9999-12-31 12:00:00"},
        {"start": "9999-12-31 22:00:00", "end": "9999-12-31 23:30:00"},
        {"start": "0001-01-01 00:00:00+14:00"},
    ],
)
async def test_get_forecast_rejects_dates_off_the_calendar(
    hass: HomeAssistant, default_area: Area, data: dict[str, str]
) -> None:
    """A time Python can't step past is bad input, not a crash."""
    with pytest.raises(ServiceValidationError, match="out of range"):
        await _call(
            hass, "get_forecast", {"area_id": default_area.config.area_id} | data
        )


@pytest.mark.usefixtures("london", "services")
async def test_get_forecast_default_end_is_24_hours(
    hass: HomeAssistant, default_area: Area
) -> None:
    """With no end, a start within an hour still gives 24 entries."""
    area_id = default_area.config.area_id

    response = await _call(
        hass, "get_forecast", {"area_id": area_id, "start": "2026-07-01 08:30:00"}
    )

    entries = response["areas"][area_id]["forecast"]
    assert len(entries) == 24
    assert entries[0]["start"] == "2026-07-01T08:00:00+01:00"


@pytest.mark.parametrize(
    ("start", "local_times"),
    [
        # 4 October 2026: 02:00 jumps to 02:30.
        ("2026-10-03T13:30:00+00:00", ["00:00", "01:00", "02:30", "03:00", "04:00"]),
        # 4 April 2027: 02:00 falls back to 01:30.
        ("2027-04-03T13:00:00+00:00", ["00:00", "01:00", "01:30", "02:00", "03:00"]),
    ],
)
async def test_half_hour_clock_change_returns_to_the_hour(
    hass: HomeAssistant, default_area: Area, start: str, local_times: list[str]
) -> None:
    """Lord Howe moves its clocks by 30 minutes; later starts stay on :00."""
    await hass.config.async_set_time_zone("Australia/Lord_Howe")
    _learn(default_area)
    begin = datetime.fromisoformat(start)

    entries = hourly_forecast(default_area.prior, begin, begin + 8 * HOUR)

    starts = [datetime.fromisoformat(entry["start"]) for entry in entries]
    assert [f"{s:%H:%M}" for s in starts[:5]] == local_times
    assert {s.minute for s in starts[5:]} == {0}
    assert all(a.timestamp() < b.timestamp() for a, b in itertools.pairwise(starts))
    for when, entry in zip(starts, entries, strict=True):
        expected = default_area.prior.prior_for(when.weekday(), when.hour)
        assert entry["probability"] == round(expected, 4)


@pytest.mark.parametrize(
    "zone",
    ["UTC", "Europe/London", "America/Havana", "America/St_Johns", "Asia/Kathmandu"],
)
async def test_other_zones_step_by_exactly_an_hour(
    hass: HomeAssistant, default_area: Area, zone: str
) -> None:
    """Across a year of clock changes, every entry is an hour after the last."""
    await hass.config.async_set_time_zone(zone)
    start = next_hour(datetime(2026, 1, 1, tzinfo=dt_util.UTC))

    entries = hourly_forecast(default_area.prior, start, start + 8760 * HOUR)

    stamps = [datetime.fromisoformat(e["start"]).timestamp() for e in entries]
    assert len(stamps) == 8760
    assert {b - a for a, b in itertools.pairwise(stamps)} == {3600.0}
