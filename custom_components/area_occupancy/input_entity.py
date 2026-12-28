"""AOD's own binary sensors that are also inputs of their area.

Sleeping (#1135) and Carried devices (#1075): made by AOD and read by it. Both
join their area the same way, so what was learned about them (their fading
evidence) comes through a reload, a restart and a rename (#1208).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import Platform
from homeassistant.core import callback
from homeassistant.helpers import entity_registry as er

from .const import (
    CONF_CARRIED_DEVICES,
    DOMAIN,
    NAME_CARRIED_DEVICES,
    NAME_SLEEP_PRESENCE,
)
from .data.entity_type import InputType
from .entity import AreaOccupancyEntity
from .utils import generate_entity_unique_id

if TYPE_CHECKING:
    from .area import Area, AreaDeviceHandle
    from .coordinator import AreaOccupancyCoordinator


@dataclass(frozen=True)
class AreaInput:
    """What one such sensor is to its area."""

    #: Its unique id is made from this.
    id_name: str
    #: The ``Area`` attribute holding its entity id.
    area_attribute: str
    input_type: InputType


SLEEP_INPUT = AreaInput(NAME_SLEEP_PRESENCE, "sleep_entity_id", InputType.SLEEP)
CARRIED_INPUT = AreaInput(
    NAME_CARRIED_DEVICES, "carried_entity_id", InputType.CARRIED_DEVICES
)


def _join(area: Area, source: AreaInput, entity_id: str) -> None:
    """Make the sensor an input of the area."""
    # The id first: the input is built by looking at it.
    setattr(area, source.area_attribute, entity_id)
    area.entities.register_entity(entity_id, source.input_type)


@callback
def register_known_sensors(coordinator: AreaOccupancyCoordinator) -> None:
    """Make each area's own sensors inputs before what was learned is restored.

    The sensors themselves are only added once the platforms are set up. Only
    those that will be added: an area with people for Sleeping, ticked devices
    for Carried devices.
    """
    entry = coordinator.config_entry
    registry = er.async_get(coordinator.hass)
    for area in coordinator.areas.values():
        sources: list[AreaInput] = []
        area_id = area.config.area_id
        if area_id and coordinator.integration_config.get_people_for_area(area_id):
            sources.append(SLEEP_INPUT)
        if entry.options.get(CONF_CARRIED_DEVICES):
            sources.append(CARRIED_INPUT)
        for source in sources:
            entity_id = registry.async_get_entity_id(
                Platform.BINARY_SENSOR,
                DOMAIN,
                generate_entity_unique_id(
                    entry.entry_id, area.device_info(), source.id_name
                ),
            )
            known = registry.async_get(entity_id) if entity_id else None
            if known is not None and not known.disabled:
                _join(area, source, known.entity_id)


class AreaInputEntity(AreaOccupancyEntity):
    """A sensor AOD makes that is also an input of its area.

    Subclasses extend ``_async_start`` and ``_stop``, never the add and remove
    methods: Home Assistant would take a class that overrides those without
    ``async_entity_id_changed`` of its own as needing to be removed and added
    again on a rename, which drops the input.
    """

    _area_input: AreaInput

    def __init__(self, area_handle: AreaDeviceHandle) -> None:
        """Put the sensor on its area's device."""
        super().__init__()
        if area_handle.resolve() is None:
            raise ValueError(f"Area '{area_handle.area_name}' is not available")
        self._handle: AreaDeviceHandle = area_handle
        self._belongs_to(area_handle)

    def _get_area(self) -> Area | None:
        """Return the current Area backing this sensor."""
        return self._handle.resolve()

    def _is_input_of(self, area: Area, entity_id: str) -> bool:
        return getattr(area, self._area_input.area_attribute) == entity_id

    async def _async_start(self) -> None:
        """Set up what the sensor follows, once it is an input."""

    @callback
    def _stop(self, area: Area | None) -> None:
        """Undo ``_async_start``; ``area`` is the one this is an input of."""
        del area  # For subclasses.

    @override
    async def async_added_to_hass(self) -> None:
        """Become an input of the area."""
        await super().async_added_to_hass()
        if (area := self._get_area()) is not None:
            _join(area, self._area_input, self.entity_id)
            # The sensors AOD listens to may have been listed without this one.
            await self._handle.coordinator.source_entities.async_track_areas()
        await self._async_start()

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Stop being an input of the area, unless AOD is unloading."""
        area = self._get_area()
        if area is not None and not self._is_input_of(area, self.entity_id):
            area = None
        self._stop(area)
        entry = self._handle.coordinator.config_entry
        # Unloading saves what each input learned after this: stay in for it.
        unloading = entry.state is ConfigEntryState.UNLOAD_IN_PROGRESS
        if not unloading and area is not None:
            setattr(area, self._area_input.area_attribute, None)
            area.entities.deregister_entity(self.entity_id)
        await super().async_will_remove_from_hass()

    @callback
    @override
    def async_entity_id_changed(self, old_entity_id: str) -> None:
        """Move this sensor's input in its area after a rename (#614)."""
        super().async_entity_id_changed(old_entity_id)
        area = self._get_area()
        if area is None or not self._is_input_of(area, old_entity_id):
            return
        setattr(area, self._area_input.area_attribute, self.entity_id)
        _ = self.hass.async_create_task(self._follow_rename(old_entity_id))

    async def _follow_rename(self, old_entity_id: str) -> None:
        """Keep what the input learned, as for any renamed sensor."""
        source_entities = self._handle.coordinator.source_entities
        await source_entities.async_rename(old_entity_id, self.entity_id)
        await source_entities.async_track_areas()
