"""What Area Occupancy Detection's entities have in common."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .area import AllAreas, AreaDeviceHandle, FloorAreas
from .const import ALL_AREAS_IDENTIFIER
from .floor_devices import floor_key
from .utils import generate_entity_unique_id

if TYPE_CHECKING:
    from .area import Area
    from .coordinator import AreaOccupancyCoordinator


def areas_to_set_up(
    coordinator: AreaOccupancyCoordinator,
) -> list[tuple[str, str | None]]:
    """``(area_name, subentry_id)`` for each loaded area the platforms set up.

    Registering an area's entities under its subentry is what groups them
    beneath the area on the integration page. Removing subentries back to
    back can leave the coordinator holding an area whose subentry has
    already gone: it read the areas before the removal, and the platforms
    add entities after it. Home Assistant refuses entities for an unknown
    subentry, failing the whole platform's setup (#862), so such an area is
    skipped here; the reload scheduled at the end of setup drops it.
    """
    subentries = coordinator.config_entry.subentries
    found: list[tuple[str, str | None]] = []
    for area_name in coordinator.get_area_names():
        area = coordinator.get_area(area_name)
        subentry_id = area.config.subentry_id if area else None
        if subentry_id and subentry_id not in subentries:
            continue
        found.append((area_name, subentry_id))
    return found


class AreaOccupancyEntity(Entity):
    """An entity on the device of an area, a floor or All Areas."""

    _attr_has_entity_name: bool = True
    _attr_should_poll: bool = False

    #: The unique id is made from this, so it may never change: Home Assistant
    #: would take it for another entity, without its history. Not shown.
    _id_name: str

    def _belongs_to(self, source: AreaDeviceHandle | AllAreas | FloorAreas) -> None:
        """Put the entity on the source's device, with its unique id there."""
        device = source.device_info()
        self._attr_device_info: DeviceInfo | None = device
        self._attr_unique_id: str | None = generate_entity_unique_id(
            source.coordinator.entry_id, device, self._id_name
        )


class AreaOccupancyCoordinatorEntity(
    CoordinatorEntity["AreaOccupancyCoordinator"], AreaOccupancyEntity
):
    """An entity that shows what the coordinator has, for one source.

    Attributes:
        _area_handle: The area it reports on; None for a floor or All Areas.
        _all_areas: The floor or All Areas it reports on; None for an area.
        _area_name: The area's name, ``floor_<id>`` or the All Areas identifier.
    """

    coordinator: AreaOccupancyCoordinator

    def __init__(
        self,
        area_handle: AreaDeviceHandle | None = None,
        all_areas: AllAreas | FloorAreas | None = None,
    ) -> None:
        """Take the source and, from it, the device and the unique id."""
        source = area_handle or all_areas
        if source is None:
            raise ValueError("area_handle or all_areas must be provided")
        super().__init__(source.coordinator)
        self._area_handle: AreaDeviceHandle | None = area_handle
        self._all_areas: AllAreas | FloorAreas | None = all_areas
        self._area_name: str
        if area_handle:
            self._area_name = area_handle.area_name
        elif isinstance(all_areas, FloorAreas):
            self._area_name = floor_key(all_areas.floor_id)
        else:
            self._area_name = ALL_AREAS_IDENTIFIER
        self._belongs_to(source)

    @property
    @override
    def available(self) -> bool:
        """Not once the area it reports on is gone."""
        return super().available and (
            self._area_handle is None or self._get_area() is not None
        )

    def _get_area(self) -> Area | None:
        """The area as it is now; None for a floor, All Areas or a gone area."""
        return self._area_handle.resolve() if self._area_handle else None


def aggregate_sources(
    coordinator: AreaOccupancyCoordinator,
) -> list[AllAreas | FloorAreas]:
    """What has aggregate entities: All Areas, if there is an area, and the floors."""
    all_areas = [coordinator.get_all_areas()] if coordinator.get_area_names() else []
    return [*all_areas, *coordinator.get_floor_aggregators().values()]
