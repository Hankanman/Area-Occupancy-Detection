"""What the recorder really holds of AOD's series, read past AOD's own code."""

from collections.abc import Mapping
from datetime import UTC, datetime

from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.learning.statistics_store import Series
from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import statistics_during_period
from homeassistant.core import HomeAssistant

EPOCH = datetime.fromtimestamp(0, tz=UTC)
# hour -> (state, change in the sum, sum)
SeriesRows = dict[datetime, tuple[float, float, float]]


async def async_series_rows[K](
    hass: HomeAssistant, series: Mapping[K, Series]
) -> dict[K, SeriesRows]:
    """Every row of each series that has any."""
    await async_wait_recording_done(hass)
    keys = {spec.statistic_id: key for key, spec in series.items()}
    result = await get_instance(hass).async_add_executor_job(
        statistics_during_period,
        hass,
        EPOCH,
        None,
        set(keys),
        "hour",
        None,
        {"state", "change", "sum"},
    )
    return {
        keys[statistic_id]: {
            datetime.fromtimestamp(row["start"], tz=UTC): (
                float(row.get("state") or 0.0),
                float(row.get("change") or 0.0),
                float(row.get("sum") or 0.0),
            )
            for row in rows
        }
        for statistic_id, rows in result.items()
    }


async def async_last_series[K](
    hass: HomeAssistant, series: Mapping[K, Series]
) -> tuple[datetime | None, dict[K, float]]:
    """The last hour written to any of the series, and each one's running sum."""
    rows = await async_series_rows(hass, series)
    last = max((max(r) for r in rows.values()), default=None)
    return last, {key: r[max(r)][2] for key, r in rows.items()}
