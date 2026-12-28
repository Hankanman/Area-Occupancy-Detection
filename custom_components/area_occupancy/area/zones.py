"""The zones over the areas: All Areas and each floor, with their members."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..const import ALL_AREAS_IDENTIFIER
from ..floor_devices import floor_key, floors_of
from ..learning.prior_statistics import zone_statistics_key
from .all_areas import AllAreas, FloorAreas

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


class Zones:
    """A coordinator's zone aggregators."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Initialize with no aggregator built yet."""
        self._coordinator: AreaOccupancyCoordinator = coordinator

        # All Areas aggregator (lazy initialization)
        self._all_areas: AllAreas | None = None

        # Floor-based aggregators keyed by floor ID.
        self._floor_aggregators: dict[str, FloorAreas] = {}

    def all_areas(self) -> AllAreas:
        """Get or create the AllAreas aggregator instance.

        Returns:
            AllAreas instance for aggregating data across all areas
        """
        if self._all_areas is None:
            self._all_areas = AllAreas(self._coordinator)
        return self._all_areas

    def build_floors(self) -> None:
        """Discover floors from configured areas and create FloorAreas aggregators."""
        floors = floors_of(
            self._coordinator.hass,
            [area.config.area_id for area in self._coordinator.areas.values()],
        )
        self._floor_aggregators = {
            floor_id: FloorAreas(self._coordinator, floor_id, floor_name)
            for floor_id, floor_name in floors.items()
        }

        if self._floor_aggregators:
            _LOGGER.debug(
                "Built %d floor aggregator(s): %s",
                len(self._floor_aggregators),
                ", ".join(f.floor_name for f in self._floor_aggregators.values()),
            )

    def floors(self) -> dict[str, FloorAreas]:
        """Return floor-based aggregators keyed by floor_id."""
        return self._floor_aggregators

    def members(self) -> dict[str, tuple[AllAreas | FloorAreas, list[str]]]:
        """Each zone with its member area names, by zone key (#557).

        The key names the zone's statistics and survives renaming it:
        ``all_areas``, or ``floor_<floor id>`` (``floor_devices.floor_key``).
        """
        zones: dict[str, tuple[AllAreas | FloorAreas, list[str]]] = {}
        all_areas = self.all_areas()
        zones[ALL_AREAS_IDENTIFIER] = (
            all_areas,
            [a.area_name for a in all_areas.areas()],
        )
        for floor_id, floor in self._floor_aggregators.items():
            zones[floor_key(floor_id)] = (floor, [a.area_name for a in floor.areas()])
        return {key: zone for key, zone in zones.items() if zone[1]}

    def statistics_key(self, zone_key: str) -> str:
        """The statistics key of a zone's series, clear of every area's."""
        return zone_statistics_key(
            zone_key,
            {area.statistics_key for area in self._coordinator.areas.values()},
        )

    def clear(self) -> None:
        """Drop the aggregators, which refer to the areas."""
        self._all_areas = None
        self._floor_aggregators.clear()
