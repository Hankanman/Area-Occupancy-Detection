"""The sensors AOD reads: hearing their changes, and following their renames.

One listener covers every area's sensors, and refreshes the coordinator when
a change matters to an area. Another follows the registry, so a sensor whose
entity id changes keeps its settings and everything learned about it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.core import CALLBACK_TYPE, Event, valid_entity_id
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.event import (
    async_track_entity_registry_updated_event,
    async_track_state_change_event,
)

from .const import DOMAIN
from .data.entity_type import InputType
from .tracker.readings import door_reading

if TYPE_CHECKING:
    from .coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


def _walk_strings(value: object, found: Callable[[str], object]) -> None:
    """Call ``found`` with every string in a config structure, at any depth."""
    if isinstance(value, str):
        _ = found(value)
    elif isinstance(value, Mapping):
        for item in cast("Mapping[object, object]", value).values():
            _walk_strings(item, found)
    elif isinstance(value, list | tuple):
        for item in cast("list[object]", value):
            _walk_strings(item, found)


def _replace_strings(value: Any, old: str, new: str) -> Any:
    """A copy of a config structure with every string equal to ``old`` replaced."""
    if isinstance(value, str):
        return new if value == old else value
    if isinstance(value, Mapping):
        return {
            key: _replace_strings(item, old, new)
            for key, item in cast("Mapping[object, object]", value).items()
        }
    if isinstance(value, list):
        return [
            _replace_strings(item, old, new) for item in cast("list[object]", value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _replace_strings(item, old, new)
            for item in cast("tuple[object, ...]", value)
        )
    return value


class SourceEntities:
    """The sensors one config entry reads."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with nothing listened to."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        self.listeners: dict[str, CALLBACK_TYPE] = {}

    async def async_track_areas(self) -> None:
        """Track state changes for every area's current inputs."""
        await self.async_track(
            sorted(
                {
                    eid
                    for area in self._coordinator.areas.values()
                    for eid in area.entities.entity_ids
                }
            )
        )

    async def async_track(self, entity_ids: list[str]) -> None:
        """Track state changes for a list of entity_ids across all areas."""
        # Clean up existing listeners
        self.stop()

        # Only create listener if we have entities to track
        if entity_ids:

            async def _refresh_on_state_change(event: Any) -> None:
                # An event racing the final save would update after it (#881).
                if self._coordinator.stop_requested:
                    return
                entity_id = cast("str | None", event.data.get("entity_id"))
                if not entity_id:
                    return

                # Find which area(s) this entity belongs to
                affected_areas: list[str] = []
                health_enabled = self._coordinator.integration_config.health_enabled
                for area_name, area in self._coordinator.areas.items():
                    try:
                        entity = area.entities.get_entity(entity_id)
                    except ValueError:
                        # Entity doesn't belong to this area, skip it
                        continue
                    count_button_press = not (
                        entity.type.input_type is InputType.BUTTON
                        and area.probability() >= area.threshold()
                    )
                    was_active = entity.previous_evidence is True
                    changed = entity.has_new_evidence(count_button_press)
                    # AOD's own sleep sensor going from on to unknown (#1157)
                    # ends its evidence as off does. With decay off, nothing
                    # else would refresh the room.
                    if (
                        was_active
                        and entity_id == area.sleep_entity_id
                        and entity.evidence is None
                    ):
                        changed = True
                    # Wasp in Box (#705): a door going open, closed or
                    # unreadable matters to the hold even when its evidence
                    # doesn't change (unavailable -> open is None -> False
                    # for a door whose active state is closed).
                    if (
                        area.config.closed_door_hold
                        and entity.type.input_type is InputType.DOOR
                        and door_reading(event.data.get("old_state"))
                        != door_reading(event.data.get("new_state"))
                    ):
                        changed = True
                    # Take down repairs the change resolved (sensor back
                    # online, no longer stuck) now, not at the next hourly
                    # check. The virtual sensors are never checked.
                    if (
                        health_enabled
                        and entity_id != area.sleep_entity_id
                        and area.health_monitor.entity_changed(entity)
                    ):
                        changed = True
                    if changed:
                        affected_areas.append(area_name)

                # If entity affects any area and setup is complete, refresh
                if affected_areas and self._coordinator.setup_complete:
                    await self._coordinator.async_refresh()

            # Create single listener for all entities (more efficient than per-area listeners)
            listener = async_track_state_change_event(
                self._coordinator.hass, entity_ids, _refresh_on_state_change
            )
            # Store listener (using a single key since we have one listener for all)
            self.listeners["_all"] = listener

        # Follow the source sensors' entity ids: Home Assistant regenerates
        # them when an area or device is renamed, and a user can change one.
        self._coordinator.ground_truth.clear_sensor_kinds()
        self.listeners[f"_kinds_{er.EVENT_ENTITY_REGISTRY_UPDATED}"] = (
            self._coordinator.hass.bus.async_listen(
                er.EVENT_ENTITY_REGISTRY_UPDATED,
                self._coordinator.ground_truth.clear_sensor_kinds,
            )
        )
        self.listeners[f"_kinds_{dr.EVENT_DEVICE_REGISTRY_UPDATED}"] = (
            self._coordinator.hass.bus.async_listen(
                dr.EVENT_DEVICE_REGISTRY_UPDATED,
                self._coordinator.ground_truth.clear_sensor_kinds,
            )
        )
        sources = sorted(set(entity_ids) | self.config_entity_ids())
        if sources:
            self.listeners["_registry"] = async_track_entity_registry_updated_event(
                self._coordinator.hass, sources, self._async_registry_updated
            )

    def stop(self) -> None:
        """Stop listening."""
        for listener in self.listeners.values():
            listener()
        self.listeners.clear()

    def config_entity_ids(self) -> set[str]:
        """Every entity id the entry's config names (areas, people, away)."""
        found: set[str] = set()
        entry = self._coordinator.config_entry
        stores: list[Any] = [entry.data, entry.options]
        stores += [subentry.data for subentry in entry.subentries.values()]
        for store in stores:
            _walk_strings(store, found.add)
        return {value for value in found if valid_entity_id(value)}

    async def _async_registry_updated(
        self, event: Event[er.EventEntityRegistryUpdatedData]
    ) -> None:
        """A source sensor's registry entry changed: follow a new entity id."""
        data = event.data
        if data["action"] != "update" or "old_entity_id" not in data:
            return
        old, new = data["old_entity_id"], data["entity_id"]
        registry_entry = er.async_get(self._coordinator.hass).async_get(new)
        if registry_entry is not None and registry_entry.platform == DOMAIN:
            # AOD's own sensors (the sleep sensor) follow their own renames.
            return
        await self.async_rename(old, new)

    async def async_rename(self, old: str, new: str) -> None:
        """Carry everything AOD knows about a sensor over to its new entity id.

        The recorder moves the sensor's state history itself; AOD moves its
        own statistics (keyed by entity id), its learned and live state, and
        then rewrites the config, whose in-place refresh keeps the re-keyed
        sensor as it is. Without this, a renamed sensor read as unavailable
        until the user re-picked it, and then started learning from scratch.
        """
        _LOGGER.info("Following an entity id change: %s -> %s", old, new)
        for area_name, area in self._coordinator.areas.items():
            if not area.entities.rename_entity(old, new):
                continue
            correlations = self._coordinator.get_cached_correlations(area_name)
            if old in correlations:
                correlations[new] = correlations.pop(old)
            self._coordinator.room_trackers.rename_entity(area_name, old, new)
            self._coordinator.ground_truth.rename_entity(area_name, old, new)
            self._coordinator.fusion.rename_entity(area_name, old, new)
            self._coordinator.door_holds.rename_entity(area_name, old, new)
            area.health_monitor.rename_entity(old, new)
            try:
                await self._coordinator.sensor_statistics.async_rename_entity(
                    area_name, area.statistics_key, old, new
                )
            except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
                _LOGGER.warning(
                    "Could not move the statistics of %s to %s: %s", old, new, err
                )
        self._coordinator.sensor_health_repairs.rename_entity(old, new)
        self._coordinator.learned_state.rename_entity(old, new)
        # The config first: if Home Assistant stops before the Stores are
        # saved, the learned state saved under the old id is still found
        # for the new one by its registry entry (LearnedState.restore).
        self.rewrite_config(old, new)
        await self._coordinator.async_save_stores()

    def rewrite_config(self, old: str, new: str) -> None:
        """Replace an entity id everywhere the entry's config names it."""
        entry = self._coordinator.config_entry
        entries = self._coordinator.hass.config_entries
        for subentry in list(entry.subentries.values()):
            data = _replace_strings(subentry.data, old, new)
            if data != subentry.data:
                _ = entries.async_update_subentry(entry, subentry, data=data)
        data = _replace_strings(entry.data, old, new)
        options = _replace_strings(entry.options, old, new)
        if data != entry.data or options != entry.options:
            _ = entries.async_update_entry(entry, data=data, options=options)
