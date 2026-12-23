"""Binary sensor entities for Area Occupancy Detection."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from datetime import datetime, timedelta
import logging
from typing import TYPE_CHECKING, Any, override

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    STATE_HOME,
    STATE_OFF,
    STATE_ON,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.event import (
    async_track_state_change_event,
    async_track_time_interval,
)
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.helpers.update_coordinator import CoordinatorEntity
from homeassistant.util import dt as dt_util

from .area import AllAreas, AreaDeviceHandle, FloorAreas
from .area_devices import suggest_matching_ids
from .carried_sensor import carried_sensors
from .config_helpers import areas_to_set_up
from .const import (
    ALL_AREAS_IDENTIFIER,
    ATTR_DOOR_STATE,
    ATTR_HELD_SINCE,
    ATTR_MAX_DURATION,
    ATTR_OCCUPIED_SINCE,
    ATTR_PEOPLE_DETAILS,
    ATTR_PEOPLE_SLEEPING,
    ATTR_PERSON_NAME,
    ATTR_PERSON_SLEEPING,
    ATTR_PERSON_STATE,
    ATTR_SLEEP_SENSORS,
    ATTR_SLEEP_THRESHOLD,
    ATTR_VACANT_SINCE,
    NAME_SLEEP_PRESENCE,
    NAME_WASP_IN_BOX,
)
from .data.room_tracker import is_night, parse_time
from .utils import generate_entity_unique_id

if TYPE_CHECKING:
    from .area import Area
    from .coordinator import AreaOccupancyCoordinator
    from .data.config import PersonConfig
    from .data.door_hold import DoorHold

_LOGGER = logging.getLogger(__name__)

NAME_BINARY_SENSOR = "Occupancy Status"

# Door state constants
DOOR_OPEN = STATE_ON
DOOR_CLOSED = STATE_OFF


class Occupancy(
    CoordinatorEntity["AreaOccupancyCoordinator"], RestoreEntity, BinarySensorEntity
):
    """Binary sensor for the occupancy status.

    Home Assistant resets ``last_changed`` of every entity on restart, so
    "occupied for 3 hours" reads "occupied for 2 minutes" afterwards even
    though the area never changed. The sensor keeps its own timestamp of
    the last real transition, restores it when the state survives the
    restart, and exposes it as ``occupied_since`` / ``vacant_since``.

    Attributes:
        _handle: Handle of the area this sensor reports on; None for the
            All Areas and floor aggregates.
        _all_areas: The aggregate (All Areas or a floor) this sensor reports
            on; None for a per-area sensor.
        _area_name: Area name, ``floor_<id>`` or the All Areas identifier.
        _tracked_is_on: State the timestamp refers to; None until the entity
            is added to Home Assistant.
        _state_since: UTC time of the last real transition into
            ``_tracked_is_on``; None until the entity is added.
    """

    def __init__(
        self,
        area_handle: AreaDeviceHandle | None = None,
        all_areas: AllAreas | FloorAreas | None = None,
    ) -> None:
        """Initialize the sensor."""
        source = area_handle or all_areas
        if source is None:
            raise ValueError("area_handle or all_areas is required")
        super().__init__(source.coordinator)
        self._handle = area_handle
        self._all_areas = all_areas
        if area_handle:
            self._area_name = area_handle.area_name
        elif isinstance(all_areas, FloorAreas):
            self._area_name = f"floor_{all_areas.floor_id}"
        else:
            self._area_name = ALL_AREAS_IDENTIFIER
        self._attr_has_entity_name = True
        self._tracked_is_on: bool | None = None
        self._state_since: datetime | None = None

        # Unique ID: use entry_id, device_id, and entity_name
        self._attr_unique_id = generate_entity_unique_id(
            source.coordinator.entry_id,
            source.device_info(),
            NAME_BINARY_SENSOR,
        )
        self._attr_translation_key = "occupancy_status"
        self._attr_device_class = BinarySensorDeviceClass.OCCUPANCY
        # Get device_info directly from Area or AllAreas
        self._attr_device_info = source.device_info()

    async def async_added_to_hass(self) -> None:
        """Handle entity which will be added."""
        await super().async_added_to_hass()
        # Let the coordinator know our entity_id. Only for per-area entities, not aggregates.
        if self._handle is not None and (area := self._get_area()) is not None:
            area.occupancy_entity_id = self.entity_id
        await self._restore_state_since()

    async def _restore_state_since(self) -> None:
        """Take the transition time from before the restart if the state held.

        A state that differs from the stored one is a real transition, so
        its timestamp is now; so is a first start with nothing stored.
        """
        self._tracked_is_on = self.is_on
        self._state_since = dt_util.utcnow()
        last_state = await self.async_get_last_state()
        if last_state is None or last_state.state not in (STATE_ON, STATE_OFF):
            return
        if (last_state.state == STATE_ON) != self._tracked_is_on:
            return
        stored_attribute = (
            ATTR_OCCUPIED_SINCE if self._tracked_is_on else ATTR_VACANT_SINCE
        )
        stored_since = last_state.attributes.get(stored_attribute)
        if stored_since is None:
            return
        parsed_since = dt_util.parse_datetime(str(stored_since))
        if parsed_since is not None:
            self._state_since = dt_util.as_utc(parsed_since)

    @callback
    @override
    def _handle_coordinator_update(self) -> None:
        """Stamp a real transition before the new state is written."""
        current_is_on = self.is_on
        if self._tracked_is_on is not None and current_is_on != self._tracked_is_on:
            self._state_since = dt_util.utcnow()
        self._tracked_is_on = current_is_on
        super()._handle_coordinator_update()

    async def async_will_remove_from_hass(self) -> None:
        """Handle entity which will be removed."""
        # Clear the entity_id from coordinator. Only for per-area entities, not aggregates.
        if (
            self._handle is not None
            and (area := self._get_area()) is not None
            and area.occupancy_entity_id == self.entity_id
        ):
            area.occupancy_entity_id = None
        await super().async_will_remove_from_hass()

    @callback
    @override
    def async_entity_id_changed(self, old_entity_id: str) -> None:
        """Keep the area's record of this sensor's id after a rename (#614)."""
        super().async_entity_id_changed(old_entity_id)
        if (
            self._handle is not None
            and (area := self._get_area()) is not None
            and area.occupancy_entity_id == old_entity_id
        ):
            area.occupancy_entity_id = self.entity_id

    @property
    def icon(self) -> str:
        """Return the icon to use in the frontend."""
        return "mdi:home-account" if self.is_on else "mdi:home-outline"

    @property
    def is_on(self) -> bool:
        """Return true if the area is occupied.

        Returns:
            bool: True if the area is currently occupied based on coordinator data,
                 False if no data is available or area is unoccupied.

        """
        if self._all_areas is not None:
            return self._all_areas.occupied()
        area = self._get_area()
        if area is None:
            return False
        return area.tick_occupied()

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return when the current state began, surviving HA restarts.

        Only the attribute matching the state carries a time; the other is
        None, so templates can read either without checking the state.
        """
        since = self._state_since.isoformat() if self._state_since is not None else None
        occupied = self._tracked_is_on is True
        return {
            ATTR_OCCUPIED_SINCE: since if occupied else None,
            ATTR_VACANT_SINCE: None if occupied else since,
        }

    def _get_area(self) -> Area | None:
        """Resolve the current Area instance for this entity."""
        if self._handle is None:
            return None
        return self._handle.area


class WaspInBoxSensor(
    CoordinatorEntity["AreaOccupancyCoordinator"], BinarySensorEntity
):
    """Wasp in Box: on while the area's closed-door hold is on (#705).

    Once someone is inside with the doors closed, they can't have left until
    a door opens, like a wasp in a box. Since 2026.12.1 the closed-door hold
    (:mod:`.data.door_hold`) is that logic; this sensor reports it under the
    entity Wasp in Box always had (same unique id), so automations using it
    keep working. It is not an input to the area's probability: the hold
    floors the probability directly.
    """

    def __init__(
        self,
        area_handle: AreaDeviceHandle,
        config_entry: ConfigEntry,
    ) -> None:
        """Initialize the sensor.

        Args:
            area_handle: Stable reference to the parent Area.
            config_entry: The config entry (unused; kept for the platform).
        """
        super().__init__(area_handle.coordinator)
        self._attr_has_entity_name = True
        self._attr_translation_key = "wasp_in_box"
        self._attr_device_class = BinarySensorDeviceClass.OCCUPANCY
        self._handle: AreaDeviceHandle = area_handle
        self._area_name: str = area_handle.area_name
        area = area_handle.resolve()
        if area is None:
            raise ValueError(f"Area '{area_handle.area_name}' is not available")
        self._attr_unique_id = generate_entity_unique_id(
            area_handle.coordinator.entry_id,
            area.device_info(),
            NAME_WASP_IN_BOX,
        )
        self._attr_device_info: DeviceInfo | None = area.device_info()

    @property
    def _hold(self) -> DoorHold | None:
        return self.coordinator.door_hold_for(self._area_name)

    @property
    @override
    def is_on(self) -> bool:
        """Whether the area is held."""
        hold = self._hold
        return hold is not None and hold.held

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """When the hold began, the doors' state and the maximum duration."""
        hold = self._hold
        area = self._handle.resolve()
        state = hold.state if hold is not None else None
        doors_open = state.doors_open if state is not None else None
        return {
            ATTR_HELD_SINCE: (
                state.held_since.isoformat()
                if state is not None and state.held_since and hold and hold.held
                else None
            ),
            # "on"/"off" as the Wasp in Box sensor always reported, so
            # automations matching it keep working.
            ATTR_DOOR_STATE: (
                None
                if doors_open is None
                else (DOOR_OPEN if doors_open else DOOR_CLOSED)
            ),
            ATTR_MAX_DURATION: area.config.wasp_in_box.max_duration if area else None,
        }


class SleepPresenceSensor(RestoreEntity, BinarySensorEntity):
    """Sleep Presence binary sensor implementation.

    This sensor detects sleep presence based on HA person entity state
    and phone sleep confidence sensor. When a person is home and their
    sleep confidence exceeds the threshold, the sensor turns ON, feeding
    into the area's occupancy calculation as a SLEEP input type.
    """

    _attr_should_poll = False

    def __init__(
        self,
        area_handle: AreaDeviceHandle,
        config_entry: ConfigEntry,
        people: list[PersonConfig],
    ) -> None:
        """Initialize the sensor."""
        _LOGGER.debug(
            "Initializing SleepPresenceSensor for area: %s with %d people",
            area_handle.area_name,
            len(people),
        )
        super().__init__()

        self._handle: AreaDeviceHandle = area_handle
        self._coordinator = area_handle.coordinator
        self._area_name: str = area_handle.area_name
        self._people = people

        area = area_handle.resolve()
        if area is None:
            raise ValueError(f"Area '{area_handle.area_name}' is not available")

        # Configure entity properties
        self._attr_has_entity_name = True
        self._attr_unique_id = generate_entity_unique_id(
            area_handle.coordinator.entry_id,
            area.device_info(),
            NAME_SLEEP_PRESENCE,
        )
        self._attr_translation_key = "sleeping"
        self._attr_device_class = BinarySensorDeviceClass.OCCUPANCY
        self._attr_icon = "mdi:sleep"
        self._attr_device_info: DeviceInfo | None = area.device_info()
        self._attr_available = True
        self._attr_is_on = False

        # State tracking
        self._state = STATE_OFF
        self._remove_state_listener: Callable[[], None] | None = None

    async def async_added_to_hass(self) -> None:
        """Handle entity which will be added."""
        _LOGGER.debug("SleepPresenceSensor async_added_to_hass for %s", self.unique_id)
        await super().async_added_to_hass()

        # Restore previous state
        if (last_state := await self.async_get_last_state()) is not None:
            self._state = last_state.state
            self._attr_is_on = self._state == STATE_ON

        # Register entity_id with the area and add to EntityManager
        if (area := self._get_area()) is not None:
            area.sleep_entity_id = self.entity_id

            # Add sleep entity to EntityManager so it's tracked for occupancy
            # calculation. EntityManager is created before platform setup, so
            # sleep_entity_id is None at that point — we must register it now.
            area.entities.register_entity(self.entity_id, "sleep")
            _LOGGER.debug("Registered sleep entity %s in EntityManager", self.entity_id)
            # The sensors AOD listens to were listed before this one existed.
            await self._coordinator.async_track_area_entities()

        # Set up state tracking for all person + sleep confidence entities
        self._setup_entity_tracking()
        # Outside the sleep window the room's other evidence decides too
        # (#895), and the window itself opens and closes, so look again on
        # every refresh; write only when the state changes.
        self.async_on_remove(
            self._coordinator.async_add_listener(self._handle_coordinator_update)
        )
        # With decay off and no door hold, nothing may refresh at the window's
        # edge (#961): look once a minute too.
        self.async_on_remove(
            async_track_time_interval(
                self.hass, self._handle_window_tick, timedelta(minutes=1)
            )
        )
        _LOGGER.debug("SleepPresenceSensor setup completed for %s", self.entity_id)

    @callback
    def _handle_window_tick(self, _now: datetime) -> None:
        """The once-a-minute look, for the sleep window's edges."""
        self._handle_coordinator_update()

    @callback
    def _handle_coordinator_update(self) -> None:
        """Re-evaluate on a refresh, writing only on a change."""
        if (STATE_ON if self._evaluate_sleep_state() else STATE_OFF) != self._state:
            self._evaluate_and_update()

    def _setup_entity_tracking(self) -> None:
        """Set up state tracking for person and sleep confidence entities."""
        if self._remove_state_listener is not None:
            self._remove_state_listener()
            self._remove_state_listener = None

        tracked_entities: list[str] = []
        for person in self._people:
            tracked_entities.append(person.person_entity)
            if person.device_tracker:
                tracked_entities.append(person.device_tracker)
            tracked_entities.extend(person.sleep_sensors)

        if not tracked_entities:
            _LOGGER.warning(
                "No entities to track for SleepPresenceSensor in area %s",
                self._area_name,
            )
            return

        self._remove_state_listener = async_track_state_change_event(
            self.hass, tracked_entities, self._handle_state_change
        )

        # Initialize from current states
        self._evaluate_and_update()

    @callback
    def _handle_state_change(self, event: Any) -> None:
        """Handle state changes for tracked entities."""
        self._evaluate_and_update()

    def _person_home_state(self, person: PersonConfig) -> bool | None:
        """Return whether the person is home, or None if presence is unknown.

        Uses the configured device tracker if set, otherwise the person
        entity. A person entity with no device trackers assigned reports
        "unknown" — in that case presence cannot be determined and None is
        returned so sleep detection can rely on the sleep sensors alone.
        """
        entity_id = person.device_tracker or person.person_entity
        state = self.hass.states.get(entity_id)
        if state is None or state.state in (STATE_UNKNOWN, STATE_UNAVAILABLE, ""):
            return None
        return state.state == STATE_HOME

    def _in_sleep_window(self) -> bool:
        """Whether now is in the configured sleep window (always, if none is set)."""
        config = self._coordinator.integration_config
        start, end = config.sleep_start, config.sleep_end
        if parse_time(start) is None or parse_time(end) is None or start == end:
            return True
        return is_night(dt_util.utcnow(), start, end)

    def _evaluate_sleep_state(self) -> bool:
        """Evaluate whether any person is home and sleeping.

        Supports both binary_sensor (on/off) and numeric sensor (threshold comparison).
        Any active sleep sensor means the person is sleeping (OR logic).

        Outside the sleep window, it also needs the room occupied by its
        other presence evidence (#895): a phone left untouched at midday
        isn't someone asleep in an empty room. The room's reading leaves the
        sleep sensor out, which would otherwise hold the room on and itself.
        """
        if not self._sleep_sensors_say_asleep():
            return False
        if self._in_sleep_window():
            return True
        if not self._coordinator.data:
            # Before the first refresh the room tracker hasn't stepped, so
            # its reading isn't the room's yet: keep the restored state.
            return bool(self._attr_is_on)
        area = self._get_area()
        return area is not None and area.occupied_without_sleep(
            held=bool(self._attr_is_on)
        )

    def _sleep_sensors_say_asleep(self) -> bool:
        """Whether any person at home (or of unknown presence) reads asleep."""
        for person in self._people:
            # Skip a person only when they are definitively away. When
            # presence can't be determined (e.g. a person entity with no
            # device trackers reports "unknown"), trust the sleep sensors
            # directly (#464).
            if self._person_home_state(person) is False:
                continue

            for sensor_id in person.sleep_sensors:
                sensor_state = self.hass.states.get(sensor_id)
                if not sensor_state or sensor_state.state in (
                    "unknown",
                    "unavailable",
                    None,
                    "",
                ):
                    continue

                if sensor_id.startswith("binary_sensor."):
                    # Binary sensor: "on" means sleeping
                    if sensor_state.state == STATE_ON:
                        return True
                else:
                    # Numeric sensor: compare against threshold
                    try:
                        confidence = float(sensor_state.state)
                        if confidence >= person.confidence_threshold:
                            return True
                    except ValueError, TypeError:
                        continue
        return False

    def _evaluate_and_update(self) -> None:
        """Evaluate sleep state and update if changed."""
        is_sleeping = self._evaluate_sleep_state()
        new_state = STATE_ON if is_sleeping else STATE_OFF

        if new_state != self._state:
            self._state = new_state
            self._attr_is_on = new_state == STATE_ON
            _LOGGER.debug(
                "Sleep presence changed to %s for area %s",
                new_state,
                self._area_name,
            )
        self.async_write_ha_state()

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the state attributes."""
        people_sleeping: list[str] = []
        person_details: list[dict[str, Any]] = []

        for person in self._people:
            person_state = self.hass.states.get(person.person_entity)

            friendly_name = (
                person_state.attributes.get("friendly_name", person.person_entity)
                if person_state
                else person.person_entity
            )

            # Use device_tracker if configured, otherwise fall back to person entity
            if person.device_tracker:
                home_entity_state = self.hass.states.get(person.device_tracker)
            else:
                home_entity_state = person_state
            # None means presence is unknown; only a definitive "away"
            # blocks sleep detection (#464).
            is_home = self._person_home_state(person)

            # Build per-sensor details
            sensor_details: list[dict[str, Any]] = []
            any_sensor_active = False
            for sensor_id in person.sleep_sensors:
                sensor_state = self.hass.states.get(sensor_id)
                is_binary = sensor_id.startswith("binary_sensor.")
                sensor_value: str | None = sensor_state.state if sensor_state else None
                active = False
                if sensor_state and sensor_state.state not in (
                    "unknown",
                    "unavailable",
                    None,
                    "",
                ):
                    if is_binary:
                        active = sensor_state.state == STATE_ON
                    else:
                        with suppress(ValueError, TypeError):
                            active = (
                                float(sensor_state.state) >= person.confidence_threshold
                            )
                if active:
                    any_sensor_active = True
                sensor_details.append(
                    {
                        "entity_id": sensor_id,
                        "type": "binary" if is_binary else "numeric",
                        "state": sensor_value,
                        "active": active,
                    }
                )

            is_sleeping = is_home is not False and any_sensor_active

            if is_sleeping:
                people_sleeping.append(friendly_name)

            person_details.append(
                {
                    ATTR_PERSON_NAME: friendly_name,
                    ATTR_PERSON_STATE: home_entity_state.state
                    if home_entity_state
                    else "unknown",
                    ATTR_SLEEP_SENSORS: sensor_details,
                    ATTR_SLEEP_THRESHOLD: person.confidence_threshold,
                    ATTR_PERSON_SLEEPING: is_sleeping,
                }
            )

        return {
            ATTR_PEOPLE_SLEEPING: people_sleeping,
            ATTR_PEOPLE_DETAILS: person_details,
        }

    async def async_will_remove_from_hass(self) -> None:
        """Cleanup when entity is removed."""
        _LOGGER.debug("Removing Sleep Presence sensor: %s", self.entity_id)
        if self._remove_state_listener is not None:
            self._remove_state_listener()
            self._remove_state_listener = None

        area = self._get_area()
        if area is not None and area.sleep_entity_id == self.entity_id:
            area.sleep_entity_id = None
            area.entities.deregister_entity(self.entity_id)

        await super().async_will_remove_from_hass()

    @callback
    @override
    def async_entity_id_changed(self, old_entity_id: str) -> None:
        """Move this sensor's input in its area after a rename (#614).

        Without it a renamed sleep sensor stops feeding the area: its input is
        keyed by the old id.
        """
        super().async_entity_id_changed(old_entity_id)
        area = self._get_area()
        if area is None or area.sleep_entity_id != old_entity_id:
            return
        area.entities.deregister_entity(old_entity_id)
        # Set before registering: the "sleep" input factory reads it.
        area.sleep_entity_id = self.entity_id
        area.entities.register_entity(self.entity_id, "sleep")
        self.hass.async_create_task(
            self._handle.coordinator.async_track_area_entities()
        )

    def _get_area(self) -> Area | None:
        """Return the current Area backing this sensor."""
        return self._handle.resolve()


async def async_setup_entry(
    hass: HomeAssistant, config_entry: ConfigEntry, async_add_entities: Any
) -> None:
    """Set up the Area Occupancy Detection binary sensors."""
    coordinator: AreaOccupancyCoordinator = config_entry.runtime_data
    carried = carried_sensors(hass, config_entry, coordinator)

    # Create per-area entities, each under its area's subentry. Aggregate
    # entities ("All Areas", floors) span areas and stay on the entry.
    for area_name, subentry_id in areas_to_set_up(coordinator):
        handle = coordinator.get_area_handle(area_name)
        area = coordinator.get_area(area_name)
        area_entities: list[BinarySensorEntity] = []

        _LOGGER.debug("Creating occupancy sensor for area: %s", area_name)
        area_entities.append(Occupancy(area_handle=handle))

        # Wasp in Box: reports the closed-door hold when it's on (#705).
        if area and area.config.closed_door_hold:
            coordinator.wasp_sensor_areas.add(area_name)
            _LOGGER.debug(
                "Wasp in Box sensor enabled for area %s, creating sensor", area_name
            )
            area_entities.append(
                WaspInBoxSensor(area_handle=handle, config_entry=config_entry)
            )

        # Create Sleep Presence sensor if any people assigned to this area.
        if area and area.config.area_id:
            people_for_area = coordinator.integration_config.get_people_for_area(
                area.config.area_id
            )
            if people_for_area:
                _LOGGER.debug(
                    "Sleep Presence sensor: %d people for area %s, creating sensor",
                    len(people_for_area),
                    area_name,
                )
                area_entities.append(
                    SleepPresenceSensor(
                        area_handle=handle,
                        config_entry=config_entry,
                        people=people_for_area,
                    )
                )

        if sensor := carried.get(area_name):
            area_entities.append(sensor)

        if area and area.config.area_id:
            suggest_matching_ids(hass, config_entry, area.config.area_id, area_entities)

        async_add_entities(
            area_entities,
            update_before_add=False,
            config_subentry_id=subentry_id,
        )

    # Create "All Areas" aggregation occupancy sensor.
    if len(coordinator.get_area_names()) >= 1:
        _LOGGER.debug("Creating All Areas aggregation occupancy sensor")
        async_add_entities(
            [Occupancy(all_areas=coordinator.get_all_areas())],
            update_before_add=False,
        )

    # Create floor-based aggregation occupancy sensors.
    for floor_agg in coordinator.get_floor_aggregators().values():
        _LOGGER.debug(
            "Creating floor aggregation occupancy sensor for %s", floor_agg.floor_name
        )
        async_add_entities(
            [Occupancy(all_areas=floor_agg)],
            update_before_add=False,
        )
