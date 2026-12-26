"""The "Carried devices" binary sensor of each area (#1075).

It follows sleep presence: AOD makes the sensor and registers it as an input
of its area. One monitor follows the ticked devices for the whole home, and
each area's sensor reads from it.

It also names who is probably in an occupied area (#503): the people whose
device settled there. That is read from the same monitor and never goes into
the probability.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
import logging
from typing import TYPE_CHECKING, Any, final, override

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import (
    SIGNAL_CONFIG_ENTRY_CHANGED,
    ConfigEntry,
    ConfigEntryChange,
    ConfigEntryState,
)
from homeassistant.const import (
    ATTR_RESTORED,
    EVENT_STATE_CHANGED,
    STATE_HOME,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    Platform,
)
from homeassistant.core import (
    CALLBACK_TYPE,
    Event,
    EventStateChangedData,
    HomeAssistant,
    State,
    callback,
)
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.event import async_call_later, async_track_state_change_event
from homeassistant.helpers.start import async_at_started
from homeassistant.util import dt as dt_util
from homeassistant.util.hass_dict import HassKey

from .const import (
    ATTR_DEVICES_HERE,
    ATTR_PEOPLE_HERE,
    CARRIED_RETURN_SECONDS,
    CARRIED_SETTLE_SECONDS,
    CONF_CARRIED_DEVICES,
    DOMAIN,
    NAME_CARRIED_DEVICES,
)
from .data.entity_type import InputType
from .entity import AreaOccupancyEntity
from .integrations.bermuda.devices import (
    BERMUDA_PLATFORM,
    area_id_from_state,
    carried_device_candidates,
)
from .utils import generate_entity_unique_id

if TYPE_CHECKING:
    from .area import Area, AreaDeviceHandle
    from .coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

_UNIQUE_ID_SUFFIX = "_" + NAME_CARRIED_DEVICES.lower().replace(" ", "_")


@dataclass
class _Stay:
    """The room a device last settled in."""

    area_id: str
    since: datetime
    left: datetime | None = None


# By device id. Kept when AOD reloads, as saving its settings does.
_STAYS: HassKey[dict[str, _Stay]] = HassKey(f"{DOMAIN}_carried_stays")
# Set while no device can be read, and kept likewise: their return is logged.
_LOST: HassKey[bool] = HassKey(f"{DOMAIN}_carried_lost")


@dataclass
class _Reading:
    """Where one ticked device with a usable "Area" sensor is."""

    area_sensor: str
    area_id: str | None
    returning: bool
    """Its sensor has only just become usable (a restart, Bermuda loading), so
    "not in this room" can't be said of the room it is in until it settles."""
    since: datetime
    """When it arrived there. Once settled, not counting a short absence."""
    people: tuple[str, ...]
    """The people who use one of its trackers."""
    settled: bool = False
    cancel: CALLBACK_TYPE | None = None


def _location(state: State | None) -> tuple[str | None, bool]:
    """What of an "Area" sensor's state matters here."""
    unusable = (
        state is None
        or state.state == STATE_UNAVAILABLE
        or bool(state.attributes.get(ATTR_RESTORED))
    )
    return area_id_from_state(state), unusable


def _person(state: State | None) -> tuple[list[str], bool]:
    """What of a person matters here: their trackers, and whether they're out.

    Out is anywhere but home, a named zone included.
    """
    if state is None:
        return [], False
    trackers: list[str] = state.attributes.get("device_trackers") or []
    return trackers, state.state not in (STATE_HOME, STATE_UNKNOWN, STATE_UNAVAILABLE)


@callback
def _is_person(data: EventStateChangedData) -> bool:
    return data["entity_id"].startswith("person.")


@final
class CarriedDevicesMonitor:
    """Follows the ticked devices from room to room."""

    def __init__(self, hass: HomeAssistant, ticked: frozenset[str]) -> None:
        """Initialize the monitor."""
        self.hass = hass
        self.ticked = ticked
        self.readings: dict[str, _Reading] = {}
        """Only the devices whose "Area" sensor is usable."""
        self._stays = hass.data.setdefault(_STAYS, {})
        self._listeners: list[Callable[[], None]] = []
        self._unsubscribe: list[CALLBACK_TYPE] = []
        self._unsubscribe_states: CALLBACK_TYPE | None = None
        self._sensors: frozenset[str] = frozenset()
        self._entity_ids: set[str] = set()

    @callback
    def start(self) -> None:
        """Read the devices and follow what can change the answer."""
        self._unsubscribe = [
            self.hass.bus.async_listen(
                er.EVENT_ENTITY_REGISTRY_UPDATED, self._entity_registry_updated
            ),
            self.hass.bus.async_listen(
                dr.EVENT_DEVICE_REGISTRY_UPDATED, self._device_registry_updated
            ),
            self.hass.bus.async_listen(
                EVENT_STATE_CHANGED, self._person_changed, event_filter=_is_person
            ),
            async_dispatcher_connect(
                self.hass, SIGNAL_CONFIG_ENTRY_CHANGED, self._config_entry_changed
            ),
            # Nothing is usable while Home Assistant starts; look again after.
            async_at_started(self.hass, self._started),
        ]
        self.read()

    @callback
    def stop(self) -> None:
        """Stop following and cancel every wait."""
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe = []
        if self._unsubscribe_states is not None:
            self._unsubscribe_states()
            self._unsubscribe_states = None
        for device_id in list(self.readings):
            self._leave(device_id)
        self._listeners = []
        self._sensors = frozenset()

    @callback
    def add_listener(self, listener: Callable[[], None]) -> CALLBACK_TYPE:
        """Call ``listener`` when a reading may have changed."""
        self._listeners.append(listener)

        @callback
        def remove() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return remove

    @callback
    def read(self) -> None:
        """Take every ticked device's room from Bermuda."""
        found = {
            d.device_id: d
            for d in carried_device_candidates(self.hass)
            if d.device_id in self.ticked
        }
        entities = er.async_get(self.hass)
        self._entity_ids = {
            entry.entity_id
            for device_id in self.ticked
            for entry in er.async_entries_for_device(entities, device_id, True)
        }
        self._follow(frozenset(d.area_sensor for d in found.values() if d.area_sensor))

        usable = {
            device_id: (device.area_sensor, device.area_id, device.people)
            for device_id, device in found.items()
            if device.status == "present" and device.area_sensor
        }
        # Once for the home, not for each area's sensor. While Home Assistant
        # stops, no device counts as readable, which says nothing about them.
        if self.readings and not usable and not self.hass.is_stopping:
            self.hass.data[_LOST] = True
            _LOGGER.info("None of the carried devices can be read now")
        elif usable and _LOST in self.hass.data:
            del self.hass.data[_LOST]
            _LOGGER.info("The carried devices can be read again")
        for device_id in self.readings.keys() - usable.keys():
            self._leave(device_id)
        now = dt_util.utcnow()
        for device_id, (area_sensor, area_id, people) in usable.items():
            old = self.readings.get(device_id)
            if old is not None and old.area_id == area_id:
                old.area_sensor = area_sensor
                old.people = people
                continue
            if old is not None:
                self._leave(device_id)
            since = now
            # Found already there (a reload): it arrived when its sensor said so.
            # A clock set back mustn't put that in the future.
            if old is None and (state := self.hass.states.get(area_sensor)):
                since = min(state.last_changed, now)
            self.readings[device_id] = reading = _Reading(
                area_sensor, area_id, old is None, since, people
            )
            if area_id is not None:
                self._wait(device_id, reading)
        self._notify()

    @callback
    def whereabouts(self) -> dict[str, str]:
        """The area each person is probably in (#503).

        A device several people share names nobody, and nor does the device of
        someone who is out. With devices in different areas, the one that
        arrived last wins (see ``_settle``); arriving together, the highest
        device id.
        """
        latest: dict[str, tuple[datetime, str, str]] = {}
        for device_id, reading in self.readings.items():
            if not reading.settled or not reading.area_id or len(reading.people) != 1:
                continue
            person = reading.people[0]
            if _person(self.hass.states.get(person))[1]:
                continue
            found = (reading.since, device_id, reading.area_id)
            latest[person] = max(latest.get(person, found), found)
        return {person: area_id for person, (_, _, area_id) in latest.items()}

    def _notify(self) -> None:
        for listener in list(self._listeners):
            listener()

    def _leave(self, device_id: str) -> None:
        """Drop a device's reading: it moved, or can't be placed now."""
        reading = self.readings.pop(device_id)
        if reading.cancel is not None:
            reading.cancel()
        if reading.settled and (stay := self._stays.get(device_id)) is not None:
            stay.left = dt_util.utcnow()

    def _wait(self, device_id: str, reading: _Reading) -> None:
        """Count the device once it has stayed long enough."""
        seconds = float(CARRIED_SETTLE_SECONDS)
        # Found already there (a reload): the time it has been there counts.
        # A move always waits in full.
        if reading.returning:
            seconds -= (dt_util.utcnow() - reading.since).total_seconds()
        if seconds <= 0:
            self._settle(device_id, reading)
            return

        @callback
        def settle(_now: datetime) -> None:
            reading.cancel = None
            if self.readings.get(device_id) is reading:
                self._settle(device_id, reading)
                self._notify()

        reading.cancel = async_call_later(self.hass, seconds, settle)

    def _settle(self, device_id: str, reading: _Reading) -> None:
        """Count the device where it is.

        Soon back in the room it last settled in, it hasn't newly arrived: a
        phone left behind whose signal flickers mustn't outrank a watch worn
        since. After longer it has: it may have been out with its owner.
        """
        reading.settled = True
        if reading.area_id is None:
            return
        stay = self._stays.get(device_id)
        if (
            stay is not None
            and stay.area_id == reading.area_id
            and stay.left is not None
            and (reading.since - stay.left).total_seconds() <= CARRIED_RETURN_SECONDS
        ):
            reading.since = stay.since
        self._stays[device_id] = _Stay(reading.area_id, reading.since)

    def _follow(self, sensors: frozenset[str]) -> None:
        """Listen to the "Area" sensors in use."""
        if sensors == self._sensors:
            return
        if self._unsubscribe_states is not None:
            self._unsubscribe_states()
            self._unsubscribe_states = None
        self._sensors = sensors
        if sensors:
            self._unsubscribe_states = async_track_state_change_event(
                self.hass, sorted(sensors), self._state_changed
            )

    @callback
    def _state_changed(self, event: Event[EventStateChangedData]) -> None:
        # Bermuda's other attributes change often; only the room matters.
        if _location(event.data["old_state"]) != _location(event.data["new_state"]):
            self.read()

    @callback
    def _person_changed(self, event: Event[EventStateChangedData]) -> None:
        old = _person(event.data["old_state"])
        new = _person(event.data["new_state"])
        if old[0] != new[0]:
            self.read()
        elif old[1] != new[1]:
            self._notify()

    @callback
    def _entity_registry_updated(
        self, event: Event[er.EventEntityRegistryUpdatedData]
    ) -> None:
        entity_id = event.data["entity_id"]
        entry = er.async_get(self.hass).async_get(entity_id)
        if (
            entity_id in self._entity_ids
            or event.data.get("old_entity_id") in self._entity_ids
            or (entry is not None and entry.device_id in self.ticked)
        ):
            self.read()

    @callback
    def _device_registry_updated(
        self, event: Event[dr.EventDeviceRegistryUpdatedData]
    ) -> None:
        if event.data["device_id"] in self.ticked:
            self.read()

    @callback
    def _config_entry_changed(
        self, _change: ConfigEntryChange, entry: ConfigEntry
    ) -> None:
        if entry.domain == BERMUDA_PLATFORM:
            self.read()

    @callback
    def _started(self, _hass: HomeAssistant) -> None:
        self.read()


@final
class CarriedDevicesSensor(AreaOccupancyEntity, BinarySensorEntity):
    """On while a device somebody carries is in the area.

    Never ground truth: off or unavailable, it says nothing about the area.
    """

    _id_name: str = NAME_CARRIED_DEVICES
    _attr_translation_key = "carried_devices"
    _attr_device_class = BinarySensorDeviceClass.OCCUPANCY
    # Who was where stays out of the recorder's history.
    _unrecorded_attributes = frozenset({ATTR_PEOPLE_HERE})

    def __init__(
        self, area_handle: AreaDeviceHandle, monitor: CarriedDevicesMonitor
    ) -> None:
        """Initialize the sensor."""
        if area_handle.resolve() is None:
            raise ValueError(f"Area '{area_handle.area_name}' is not available")
        self._handle = area_handle
        self._monitor = monitor
        self._belongs_to(area_handle)
        self._devices_here = 0
        self._people_here: list[str] = []
        self._attr_available = False

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """How many carried devices are here, and whose they probably are."""
        return {
            ATTR_DEVICES_HERE: self._devices_here,
            ATTR_PEOPLE_HERE: self._people_here,
        }

    @override
    async def async_added_to_hass(self) -> None:
        """Become an input of the area."""
        await super().async_added_to_hass()
        coordinator = self._handle.coordinator
        self.async_on_remove(self._monitor.add_listener(self._changed))
        # A settings edit can add a device's sensor to the area by hand.
        self.async_on_remove(coordinator.async_add_listener(self._changed))
        _ = self._update()
        if (area := self._handle.resolve()) is not None:
            area.carried_entity_id = self.entity_id
            area.entities.register_entity(self.entity_id, InputType.CARRIED_DEVICES)
            await coordinator.source_entities.async_track_areas()

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Stop being an input of the area."""
        area = self._handle.resolve()
        entry = self._handle.coordinator.config_entry
        # Unloading saves what each input learned after this: stay in for it.
        unloading = entry.state is ConfigEntryState.UNLOAD_IN_PROGRESS
        if (
            not unloading
            and area is not None
            and area.carried_entity_id == self.entity_id
        ):
            area.carried_entity_id = None
            area.entities.deregister_entity(self.entity_id)
        await super().async_will_remove_from_hass()

    @callback
    @override
    def async_entity_id_changed(self, old_entity_id: str) -> None:
        """Move this sensor's input in its area after a rename (#614)."""
        super().async_entity_id_changed(old_entity_id)
        area = self._handle.resolve()
        if area is None or area.carried_entity_id != old_entity_id:
            return
        area.carried_entity_id = self.entity_id
        _ = self.hass.async_create_task(self._follow_rename(old_entity_id))

    async def _follow_rename(self, old_entity_id: str) -> None:
        """Keep what the input learned, as for any renamed sensor."""
        coordinator = self._handle.coordinator
        await coordinator.source_entities.async_rename(old_entity_id, self.entity_id)
        await coordinator.source_entities.async_track_areas()

    def _update(self) -> bool:
        """Read the monitor; whether anything changed."""
        area = self._handle.resolve()
        if area is None:
            return False
        before = (
            self._attr_available,
            self._attr_is_on,
            self._devices_here,
            self._people_here,
        )
        # Nobody is named in a clear area, whatever phone is lying in it. A
        # device added by hand still names its owner.
        self._people_here = (
            sorted(
                person
                for person, area_id in self._monitor.whereabouts().items()
                if area_id == area.config.area_id
            )
            if area.tick_occupied()
            else []
        )
        by_hand = set(area.config.sensors.custom_binary)
        here = [
            reading
            for reading in self._monitor.readings.values()
            if reading.area_id == area.config.area_id
            and reading.area_sensor not in by_hand
        ]
        self._attr_available = bool(self._monitor.readings)
        self._devices_here = sum(reading.settled for reading in here)
        if self._devices_here:
            self._attr_is_on = True
        elif any(reading.returning for reading in here):
            self._attr_is_on = None
        else:
            self._attr_is_on = False
        return before != (
            self._attr_available,
            self._attr_is_on,
            self._devices_here,
            self._people_here,
        )

    @callback
    def _changed(self) -> None:
        if self._update():
            self.async_write_ha_state()


@callback
def register_known_sensors(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry, areas: Iterable[Area]
) -> None:
    """Make each area's sensor an input before what it learned is restored.

    The sensors themselves are only added once the platforms are set up.
    """
    if not entry.options.get(CONF_CARRIED_DEVICES):
        return
    registry = er.async_get(hass)
    for area in areas:
        entity_id = registry.async_get_entity_id(
            Platform.BINARY_SENSOR,
            DOMAIN,
            generate_entity_unique_id(
                entry.entry_id, area.device_info(), NAME_CARRIED_DEVICES
            ),
        )
        known = registry.async_get(entity_id) if entity_id else None
        if known is None or known.disabled:
            continue
        area.carried_entity_id = known.entity_id
        area.entities.register_entity(known.entity_id, InputType.CARRIED_DEVICES)


def carried_sensors(
    hass: HomeAssistant,
    entry: AreaOccupancyConfigEntry,
    coordinator: AreaOccupancyCoordinator,
) -> dict[str, CarriedDevicesSensor]:
    """Each area's sensor, by area name; none until a device is ticked.

    With none ticked, sensors made before are taken out of the registry.
    """
    ticked: frozenset[str] = frozenset(entry.options.get(CONF_CARRIED_DEVICES) or ())
    if not ticked:
        registry = er.async_get(hass)
        for found in er.async_entries_for_config_entry(registry, entry.entry_id):
            if (
                found.domain == Platform.BINARY_SENSOR
                and found.platform == DOMAIN
                and found.unique_id.endswith(_UNIQUE_ID_SUFFIX)
            ):
                registry.async_remove(found.entity_id)
        return {}
    monitor = CarriedDevicesMonitor(hass, ticked)
    monitor.start()
    entry.async_on_unload(monitor.stop)
    return {
        area_name: CarriedDevicesSensor(coordinator.get_area_handle(area_name), monitor)
        for area_name, area in coordinator.areas.items()
        if area.config.area_id
    }
