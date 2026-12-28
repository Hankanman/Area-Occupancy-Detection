"""The areas' and zones' statistics, as the analysis uses them (#500).

Reads each series back, seeds one never counted from the recorder, puts the
sensors' likelihoods in use, and says what has been seeded. Feeding the series
each tick is the coordinator's part.
"""

from __future__ import annotations

from datetime import datetime
import logging
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from .house_context import HOUSE_STATISTICS_KEY
from .learned_state import correlation_strength
from .likelihood_statistics import SensorHours
from .occupancy_statistics import HourlyTotals, HourTotals
from .sensor_statistics import LearnableSensors, learnable_sensors

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


async def async_prepare_prior_statistics(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Ready each area's and zone's prior statistics before the priors.

    Reads the running sums back from the recorder after a restart and,
    the first time, seeds the history so far (#500, #721). Runs after
    the away spans are refreshed, so the seed leaves out away time.
    """
    now = dt_util.utcnow()
    for area_name, area in coordinator.areas.items():

        async def seed(
            at: datetime, name: str = area_name
        ) -> tuple[HourlyTotals, HourTotals]:
            return await coordinator.seed_source().async_prior(name, at)

        try:
            await coordinator.prior_statistics.async_prepare(
                area_name, area.statistics_key, now, seed
            )
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.warning(
                "Could not prepare the prior statistics for area %s: %s",
                area_name,
                err,
            )
            coordinator.analysis.problems.append(
                f"the prior statistics for {area_name}"
            )
    for key, (zone, names) in coordinator.zones.members().items():

        async def zone_seed(
            at: datetime, members: list[str] = names
        ) -> tuple[HourlyTotals, HourTotals]:
            return await coordinator.seed_source().async_zone(members, at)

        try:
            await coordinator.zone_statistics.async_prepare(
                key, coordinator.zones.statistics_key(key), now, zone_seed
            )
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.warning(
                "Could not prepare the zone statistics for %s: %s", key, err
            )
            coordinator.analysis.problems.append(f"the statistics for {zone.name}")
    try:
        await coordinator.household.context.async_prepare(HOUSE_STATISTICS_KEY)
    except (HomeAssistantError, OSError, RuntimeError) as err:
        _LOGGER.warning("Could not prepare the house context statistics: %s", err)
        coordinator.analysis.problems.append("the house statistics")


async def async_apply_sensor_statistics(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Put the statistics' likelihoods in use (#500, #721).

    The first run for an area seeds its history once. An area whose
    statistics aren't ready (the recorder is still starting) keeps the
    likelihoods it has: the last ones learned, restored at startup.
    The correlation multipliers the live calculation uses come from the
    same results (``correlation_strength``).
    """
    now = dt_util.utcnow()
    for area_name, area in coordinator.areas.items():
        sensors = learnable_sensors(area.entities.entities)

        async def seed(
            at: datetime, learn: LearnableSensors, name: str = area_name
        ) -> tuple[dict[datetime, SensorHours], SensorHours]:
            # Only the sensors being seeded: one added later doesn't
            # read the rest of the area.
            return await coordinator.seed_source().async_sensors(
                name, learn.binary, learn.numeric, at
            )

        try:
            await coordinator.sensor_statistics.async_prepare(
                area_name, area.statistics_key, sensors, now, seed
            )
            results = await coordinator.sensor_statistics.async_likelihoods(
                area_name, area.statistics_key, sensors, now
            )
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.warning(
                "Could not use the sensor statistics for area %s; keeping "
                "its last learned likelihoods: %s",
                area_name,
                err,
            )
            coordinator.analysis.problems.append(
                f"the sensor statistics for {area_name}"
            )
            continue
        if results is None:
            continue
        correlations: dict[str, float] = {}
        for entity_id, result in results.items():
            entity = area.entities.entities.get(entity_id)
            if entity is None:
                continue
            is_binary = entity_id in sensors.binary
            if is_binary:
                entity.update_binary_likelihoods(result)
            else:
                entity.update_correlation(result)
            entity.likelihood_source = "statistics"
            strength = correlation_strength(is_binary, result)
            if strength is not None:
                correlations[entity_id] = strength
        coordinator.set_correlations(area_name, correlations)


def halves_seeded(
    coordinator: AreaOccupancyCoordinator, area_name: str
) -> tuple[bool, bool]:
    """Whether an area's prior, and its sensors, have been seeded."""
    prior = coordinator.prior_statistics.series(area_name)
    sensors = coordinator.sensor_statistics.area(area_name)
    return bool(prior and prior.seeded), bool(sensors and sensors.seeded)


def statistics_seeded(coordinator: AreaOccupancyCoordinator) -> bool:
    """Whether every area, zone and the transitions have been seeded."""
    if not coordinator.areas or not coordinator.transitions.shadow.state.seeded:
        return False
    if not all(all(halves_seeded(coordinator, name)) for name in coordinator.areas):
        return False
    for key in coordinator.zones.members():
        zone = coordinator.zone_statistics.series(key)
        if zone is None or not zone.seeded:
            return False
    return True


def nothing_learned(coordinator: AreaOccupancyCoordinator) -> bool:
    """Whether no Store holds what an area learned.

    So for a new install, an upgrade from a release that learned in the
    old database, or a home whose Stores were lost.
    """
    return not coordinator.learned_state.loaded and not any(
        any(halves_seeded(coordinator, name)) for name in coordinator.areas
    )
