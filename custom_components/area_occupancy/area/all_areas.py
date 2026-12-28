"""AllAreas and FloorAreas classes for aggregating data across areas.

The AllAreas class provides simple aggregation methods for the "All Areas" device,
which aggregates occupancy data from all individual areas (excluding opted-out areas).

The FloorAreas class provides the same aggregation scoped to a single HA floor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, final, override

from homeassistant.helpers import area_registry as ar
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo

from ..const import (
    ALL_AREAS_IDENTIFIER,
    DEVICE_MANUFACTURER,
    DEVICE_MODEL,
    DEVICE_SW_VERSION,
    DOMAIN,
    MIN_PROBABILITY,
)
from ..floor_devices import floor_key
from ..learning.forecast import forecast_prior
from ..learning.prior import PRIOR_FACTOR

if TYPE_CHECKING:
    from ..area.area import Area
    from ..coordinator import AreaOccupancyCoordinator
    from ..data.types import ZonePriors


def area_device_info(identifier: str, name: str) -> DeviceInfo:
    """Device info for a room, floor or "All Areas" device."""
    return DeviceInfo(
        identifiers={(DOMAIN, identifier)},
        name=name,
        manufacturer=DEVICE_MANUFACTURER,
        model=DEVICE_MODEL,
        sw_version=DEVICE_SW_VERSION,
        entry_type=DeviceEntryType.SERVICE,
    )


def _avg(
    areas: list[Area],
    method: Callable[[Area], float],
    default: float,
    lo: float,
    hi: float,
) -> float:
    """Compute a clamped average of *method* over *areas*.

    Args:
        areas: List of areas to aggregate
        method: Callable that extracts a float from an Area
        default: Value to return when *areas* is empty
        lo: Lower clamp bound
        hi: Upper clamp bound

    Returns:
        Clamped average, or *default* when no areas are present
    """
    if not areas:
        return default
    values = [method(area) for area in areas]
    return max(lo, min(hi, sum(values) / len(values)))


def _max(areas: list[Area], method: Callable[[Area], float], default: float) -> float:
    """The highest *method* value over *areas*, clamped to [MIN_PROBABILITY, 1].

    A zone's occupancy probability is "is anyone in here", which can never be
    lower than the chance for any one of its rooms. An average could be, and
    read lower than an occupied room (#557).

    Args:
        areas: The zone's member areas.
        method: Callable that extracts a probability from an Area.
        default: Value when there are no members.

    Returns:
        The clamped maximum, or *default* without members.
    """
    if not areas:
        return default
    return max(MIN_PROBABILITY, min(1.0, max(method(area) for area in areas)))


def _zone_prior(areas: list[Area], empirical: ZonePriors | None) -> float:
    """A zone's prior: how often anyone is in it at this time of the week.

    From the empirical zone priors (the union of the rooms' occupied
    history, #557) combined exactly as a room's live prior is. Until the
    first analysis has computed them, the highest room prior stands in: a
    lower bound on "anyone", where an average is not.

    Args:
        areas: The zone's member areas.
        empirical: The zone priors from the last analysis, if any.

    Returns:
        The zone prior.
    """
    if empirical is None or not areas:
        return _max(areas, lambda a: a.area_prior(), MIN_PROBABILITY)
    clock = areas[0].prior
    slot = empirical.time_priors.get((clock.day_of_week, clock.time_slot))
    if slot is None:
        return max(MIN_PROBABILITY, min(1.0, empirical.global_prior))
    return forecast_prior(
        empirical.global_prior,
        slot,
        prior_factor=PRIOR_FACTOR,
        weeks=empirical.data_points.get((clock.day_of_week, clock.time_slot), 0),
    )


class _Zone(ABC):
    """What every group of areas shares; a subclass says which areas."""

    #: What people call this zone.
    name: str
    #: Its device identifier.
    identifier: str

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Initialize the aggregator.

        Args:
            coordinator: The coordinator instance managing all areas
        """
        self.coordinator = coordinator
        # Set by the analysis (step 7) from the union of the members'
        # occupied history (#557); None until the first run.
        self.empirical: ZonePriors | None = None

    @abstractmethod
    def areas(self) -> list[Area]:
        """Return the list of areas included in this aggregation."""

    def device_info(self) -> DeviceInfo:
        """Return device info for the zone's device."""
        return area_device_info(self.identifier, self.name)

    def probability(self) -> float:
        """Probability anyone is in the zone: its highest area (#557).

        From each area's latest refresh (``Area.tick_probability``): this
        is only read to show a refresh's result.
        """
        return _max(self.areas(), lambda a: a.tick_probability(), MIN_PROBABILITY)

    def occupied(self) -> bool:
        """Check if ANY area in the zone is occupied (as of its latest refresh)."""
        return any(area.tick_occupied() for area in self.areas())

    def area_prior(self) -> float:
        """Prior that anyone is in the zone (#557)."""
        return _zone_prior(self.areas(), self.empirical)

    def decay(self) -> float:
        """Calculate average decay across the zone's areas."""
        return _avg(self.areas(), lambda a: a.decay(), 1.0, 0.0, 1.0)

    def presence_probability(self) -> float:
        """Calculate average presence probability across the zone's areas."""
        return _avg(
            self.areas(),
            lambda a: a.presence_probability(),
            MIN_PROBABILITY,
            MIN_PROBABILITY,
            1.0,
        )

    def environmental_confidence(self) -> float:
        """Calculate average environmental confidence across the zone's areas."""
        return _avg(self.areas(), lambda a: a.environmental_confidence(), 0.5, 0.0, 1.0)


@final
class AllAreas(_Zone):
    """Aggregates occupancy data from all areas.

    Provides simple aggregation methods for the "All Areas" device:
    - Highest probability across all areas (anyone in any area, #557)
    - OR logic for occupied status (any area occupied = occupied)
    - Prior of anyone being in any area, from their combined history
    - Average decay across all areas

    Areas with ``config.exclude_from_all_areas`` set to ``True`` are excluded.
    """

    name = "All Areas"
    identifier = ALL_AREAS_IDENTIFIER

    @override
    def areas(self) -> list[Area]:
        """Return the areas not excluded from All Areas aggregation."""
        return [
            area
            for area in self.coordinator.areas.values()
            if not area.config.exclude_from_all_areas
        ]


@final
class FloorAreas(_Zone):
    """Aggregates occupancy data for areas on a single floor.

    Provides the same aggregation methods as AllAreas, but scoped to areas
    that belong to a specific Home Assistant floor.

    Changing floors in Home Assistant reloads the entry (``floor_devices``).
    """

    def __init__(
        self,
        coordinator: AreaOccupancyCoordinator,
        floor_id: str,
        floor_name: str,
    ) -> None:
        """Initialize the FloorAreas aggregator.

        Args:
            coordinator: The coordinator instance managing all areas
            floor_id: Home Assistant floor ID
            floor_name: Human-readable floor name
        """
        super().__init__(coordinator)
        self.floor_id = floor_id
        self.floor_name = floor_name
        self.name = floor_name
        self.identifier = floor_key(floor_id)

    @override
    def areas(self) -> list[Area]:
        """Return the list of areas on this floor."""
        area_reg = ar.async_get(self.coordinator.hass)
        result: list[Area] = []
        for area in self.coordinator.areas.values():
            if area.config.area_id:
                area_entry = area_reg.async_get_area(area.config.area_id)
                if area_entry and area_entry.floor_id == self.floor_id:
                    result.append(area)
        return result
