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
from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.forecast_hours import (
    hourly_forecast,
    next_hour,
)
from custom_components.area_occupancy.sensor import ForecastSensor
from custom_components.area_occupancy.service import (
    async_setup_services,
    async_unload_services,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.util import dt as dt_util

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
    hass.data[DOMAIN] = coordinator
    await async_setup_services(hass)
    yield
    async_unload_services(hass)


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
        ({"area_id": "nowhere"}, "No area found"),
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


async def test_sensor_moves_on_at_the_top_of_the_hour(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    default_area: Area,
    freezer: FrozenDateTimeFactory,
) -> None:
    """With nothing else happening, the state is still written each hour."""
    freezer.move_to("2026-12-21T13:59:00+00:00")
    sensor = _sensor(coordinator, default_area)
    sensor.hass = hass
    sensor.entity_id = "sensor.testing_occupancy_forecast"

    with (
        patch.object(sensor, "async_write_ha_state") as write,
        patch("custom_components.area_occupancy.sensor.assign_device_to_ha_area"),
    ):
        await sensor.async_added_to_hass()
        freezer.move_to("2026-12-21T14:00:01+00:00")
        async_fire_time_changed(hass)
        await hass.async_block_till_done()

    write.assert_called_once()
    await sensor.async_will_remove_from_hass()
    for unsubscribe in sensor._on_remove or []:  # noqa: SLF001
        unsubscribe()
