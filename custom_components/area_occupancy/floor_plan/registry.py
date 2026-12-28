"""The registries' side of devices on the floor plan (#935).

Reads Home Assistant's device and entity registries for the plan's commands:
what a placement stands for, what could still be placed, and whether a new
one may be. Identifiers, connections (MAC addresses) and serial numbers are
read to work out radios and are not sent as fields of their own. Names,
makers and models are cleaned of the device's own identifiers, connections
and serial number and of anything that looks like an address: best effort,
as a name is free text.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from functools import partial
from itertools import groupby
import re
from typing import Any, Final, final

from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er

from ..const import DOMAIN
from ..geometry import finite
from ..tracker.room_tracker import KIND_PRESENCE
from ..tracker.sensor_kind import sensor_kind
from ..utils import loaded_coordinator
from .device_kind import (
    ENVIRONMENT_CLASSES,
    RADIO_KINDS,
    SENSING_DEFAULTS,
    DeviceFacts,
    suggest_kind,
)
from .links import dicts
from .placements import room_at, text

# The binary sensors tracker.sensor_kind tells a PIR from a presence sensor by.
_SENSING: Final = frozenset({"motion", "occupancy", "presence"})
# What a tap may be told to work (#937): TAP_ACTIONS in the page's
# live-devices.js. Never a lock, cover, valve or alarm.
TAP_DOMAINS: Final = frozenset(
    {"light", "switch", "fan", "input_boolean", "humidifier", "media_player"}
)
# A tap that only opens details.
_TAP_INFO: Final = "info"
_THREAD_KEYS: Final = frozenset(
    {"thread_routing_role", "thread_channel", "thread_network_name"}
)
# Zigbee2MQTT's discovery identifiers: a device's, and its bridge's.
_Z2M_DEVICE: Final = re.compile(r"\Azigbee2mqtt_(bridge_)?0x[0-9a-f]{16}\Z")
# Addresses as names carry them: MAC, IEEE and IPv6, IPv4, and bare hex.
_ADDRESS: Final = re.compile(
    r"(?:[0-9a-f]{0,4}[:]){3,}[0-9a-f]{0,4}"
    r"|(?:[0-9a-f]{2}-){5,}[0-9a-f]{2}"
    r"|(?:\d{1,3}\.){3}\d{1,3}"
    r"|0x[0-9a-f]{12,16}"
    r"|(?<![0-9a-z])[0-9a-f]{12}(?:[0-9a-f]{4})?(?![0-9a-z])",
    re.IGNORECASE,
)


def _ids(device: dr.AnyDeviceEntry) -> set[tuple[str, str]]:
    """A device's identifiers as (domain, value) pairs.

    Home Assistant asks for pairs but doesn't check, and some integrations
    give more parts or fewer (#1094): each part after the domain is a value.
    """
    parts = [[str(part) for part in one] for one in device.identifiers]
    return {(one[0], value) for one in parts for value in one[1:] or [""] if one}


def public_name(name: str | None, *private: str | None) -> str | None:
    """A name or model without these strings or any address, or None."""
    # Home Assistant doesn't check that a device's name is text (#1094).
    name = str(name or "")
    clean = name
    for secret in private:
        if secret and len(secret) >= 4:
            clean = re.sub(re.escape(secret), "", clean, flags=re.IGNORECASE)
    clean = _ADDRESS.sub("", clean)
    if clean != name:
        clean = re.sub(r"[(\[]\s*[)\]]", "", clean)
        clean = " ".join(clean.split()).strip(" -_:,")
    return clean or None


def _sensing(
    hass: HomeAssistant, entities: Iterable[tuple[str, str, str | None]]
) -> str | None:
    """What (entity id, domain, class) sensors say: presence, motion or None."""
    # The coordinator's answer also weighs behaviour (#1055).
    coordinator = loaded_coordinator(hass)
    read = (
        coordinator.ground_truth.sensor_kind
        if coordinator
        else partial(sensor_kind, hass)
    )
    kinds = {
        read(entity_id)[0]
        for entity_id, domain, cls in entities
        if domain == "binary_sensor" and cls in _SENSING
    }
    if not kinds:
        return None
    return "presence" if KIND_PRESENCE in kinds else "motion"


def _entity_kind(
    hass: HomeAssistant, entity_id: str, domain: str, cls: str | None
) -> str:
    """The kind of an entity that has no device."""
    sensing = _sensing(hass, [(entity_id, domain, cls)])
    return suggest_kind(DeviceFacts([(domain, cls)], sensing=sensing))


# A model's link is shown when it names one of these; a fridge's plug or a
# car's charger would only crowd the plan. Lowest first: of one model's links
# to one device, a camera is the one shown, else the first of these.
_MODEL_CLASSES: Final = (
    ("binary_sensor", _SENSING | {"moving"}),
    ("binary_sensor", frozenset({"door", "garage_door", "window", "opening"})),
    ("sensor", ENVIRONMENT_CLASSES),
    ("binary_sensor", frozenset({"vibration", "sound"})),
)
_MODEL_DOMAINS: Final = frozenset({"light", "media_player"})


@final
class Registry:
    """One read of the registries, for one reply."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Note which devices Bluetooth scans from."""
        self.hass = hass
        self.devices = dr.async_get(hass)
        self.entities = er.async_get(hass)
        # A device that is a Bluetooth scanner, and HA's Bluetooth device
        # standing for another integration's (an ESPHome or Shelly proxy).
        self.proxies: set[str] = set()
        self.shadows: dict[str, str] = {}
        for entry in hass.config_entries.async_entries("bluetooth"):
            if entry.disabled_by:
                continue
            remote = "source_config_entry_id" in entry.data
            for device in dr.async_entries_for_config_entry(
                self.devices, entry.entry_id
            ):
                if device.disabled_by:
                    continue
                source_id = device.via_device_id or entry.data.get("source_device_id")
                source = self.devices.async_get(source_id) if source_id else None
                if remote and source is not None:
                    self.shadows[device.id] = source.id
                    self.proxies.add(source.id)
                else:
                    self.proxies.add(device.id)

    def all_devices(self) -> Iterator[dr.AnyDeviceEntry]:
        """Every device and child device."""
        yield from self.devices.devices
        yield from self.devices.child_devices

    def refusal(self, device: dr.AnyDeviceEntry) -> str | None:
        """Why this device can't newly go on the plan, for people."""
        if device.id in self.shadows:
            return "That is Bluetooth's entry for another device; place that one"
        entry = self.hass.config_entries.async_get_entry(device.config_entry_id)
        if (entry is not None and entry.domain == DOMAIN) or any(
            domain == DOMAIN for domain, _ in _ids(device)
        ):
            return "Area Occupancy's own devices aren't things in the home"
        if isinstance(device, dr.DeviceEntry):
            if device.entry_type is dr.DeviceEntryType.SERVICE:
                return "That is a service, not a thing in the home"
            # Zigbee2MQTT lists each of its groups as a device.
            if (device.manufacturer, device.model) == ("Zigbee2MQTT", "Group"):
                return "That is a group, not a thing in the home"
        if device.disabled_by:
            return "That device is disabled"
        return None

    def private(self, device: dr.AnyDeviceEntry) -> tuple[str, ...]:
        """What a device is known by, to keep out of its names.

        A child device's parent's too. Identifiers without a digit are
        words, not serial numbers, and stay.
        """
        found: list[str] = []
        devices = [device]
        if isinstance(device, dr.ChildDeviceEntry):
            if parent := self.devices.async_get(device.parent_device_id):
                devices.append(parent)
        for one in devices:
            found += [value for _, value in _ids(one) if re.search(r"\d", value)]
            if isinstance(one, dr.DeviceEntry):
                found += [str(part) for link in one.connections for part in link[1:]]
                if one.serial_number:
                    found.append(str(one.serial_number))
        return tuple(found)

    def name_of(self, device: dr.AnyDeviceEntry) -> str | None:
        """The device's name, cleaned of what it is known by."""
        return public_name(device.name_by_user or device.name, *self.private(device))

    def receiver_name(self, device_id: str) -> str:
        """What a receiver is called on the page."""
        device = self.devices.async_get(device_id)
        return (device and self.name_of(device)) or "Bluetooth proxy"

    def describe(
        self, device: dr.AnyDeviceEntry, entity_id: str | None = None
    ) -> tuple[str, list[str], str | None]:
        """A device's suggested kind, radios and name (or one entity's)."""
        entries = er.async_entries_for_device(
            self.entities, device.id, include_disabled_entities=True
        )
        radios: set[str] = set()
        coordinator = False
        types: set[str] = set()
        if isinstance(device, dr.DeviceEntry):
            types = {link[0] for link in device.connections if link}
        ids = _ids(device)
        z2m = [m for d, v in ids if d == "mqtt" and (m := _Z2M_DEVICE.match(v))]
        if device.id in self.proxies or device.id in self.shadows:
            radios.add("bluetooth_proxy")
        elif dr.CONNECTION_BLUETOOTH in types:
            radios.add("bluetooth")
        if dr.CONNECTION_ZIGBEE in types or z2m or any(d == "zha" for d, _ in ids):
            radios.add("zigbee")
            # ZHA hangs every device but its coordinator off the coordinator.
            coordinator = any(m.group(1) for m in z2m) or (
                any(d == "zha" for d, _ in ids)
                and isinstance(device, dr.DeviceEntry)
                and device.via_device_id is None
            )
        if any(d == "zwave_js" for d, _ in ids):
            radios.add("zwave")
        if any(
            e.platform == "matter" and e.translation_key in _THREAD_KEYS
            for e in entries
        ):
            radios.add("thread")
        working = [
            (e.entity_id, e.domain, e.device_class or e.original_device_class)
            for e in entries
            if not e.disabled_by
            and not e.entity_category
            and (entity_id is None or e.entity_id == entity_id)
        ]
        facts = DeviceFacts(
            entities=[(domain, cls) for _, domain, cls in working],
            radios=radios,
            zigbee_coordinator=coordinator,
            sensing=_sensing(self.hass, working),
        )
        return suggest_kind(facts), sorted(radios), self.name_of(device)

    def link_rank(self, entity_id: str) -> int | None:
        """How telling a model's link is, lowest most, or None not to show it.

        What AOD draws or reads is shown, and so is anything on a Bluetooth
        receiver, which positions are worked out from.
        """
        entry = self.entities.async_get(entity_id)
        state = self.hass.states.get(entity_id)
        domain = entity_id.split(".", 1)[0]
        if domain == "camera":
            return -1  # over its own motion sensor, which has another view
        cls: object = None
        if entry is not None:
            cls = entry.device_class or entry.original_device_class
        elif state is not None:
            cls = state.attributes.get("device_class")
        for rank, (of, classes) in enumerate(_MODEL_CLASSES):
            # Another integration's attribute: text or nothing.
            if domain == of and isinstance(cls, str) and cls in classes:
                return rank
        on_receiver = entry is not None and (
            entry.device_id in self.proxies or entry.device_id in self.shadows
        )
        if domain in _MODEL_DOMAINS or on_receiver:
            return len(_MODEL_CLASSES)
        return None

    def of_models(self, floors: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Another tool's floors, with its models' links sifted (#1110).

        A model shows one entity of each device it links, the most telling,
        and an entity is shown at the first model that shows it. A model of
        two devices shows both on its spot, the sensor last so it is on top.
        """
        taken: set[str] = set()
        result: list[dict[str, Any]] = []
        for floor in floors:
            kept: list[dict[str, Any]] = []
            for model, links in groupby(
                dicts(floor.get("placements")), lambda item: item.get("from_model")
            ):
                if model is None:
                    kept += links
                    continue
                best: dict[str, tuple[int, str, dict[str, Any]]] = {}
                for item in links:
                    entity_id = text(item.get("entity_id"))
                    if entity_id is None or entity_id in taken:
                        continue
                    rank = self.link_rank(entity_id)
                    if rank is None:
                        if item.get("own_pack") is not True:
                            continue
                        rank = len(_MODEL_CLASSES)
                    entry = self.entities.async_get(entity_id)
                    device = (entry and entry.device_id) or entity_id
                    if device not in best or rank < best[device][0]:
                        best[device] = (rank, entity_id, item)
                for _, entity_id, item in sorted(
                    best.values(), key=lambda found: found[0], reverse=True
                ):
                    taken.add(entity_id)
                    kept.append(item)
            result.append({**floor, "placements": kept})
        return result

    def entity(self, placement: Mapping[str, Any]) -> er.RegistryEntry | None:
        """The placed entity, found by registry id first: it may be renamed."""
        for key in ("entity_uid", "entity_id"):
            if (value := text(placement.get(key))) and (
                entry := self.entities.async_get(value)
            ):
                return entry
        return None


def refreshed(hass: HomeAssistant, building: dict[str, Any]) -> dict[str, Any]:
    """The plan with each placed entity's ids as the registry has them now.

    A renamed entity gets its new id, and an id another entity has taken
    over gets that one's registry id, as Home Assistant follows the id too.
    """
    registry = Registry(hass)

    def fresh(item: Any) -> Any:
        for placement in dicts([item]):
            # A tap's entity by registry id alone: one that has taken over
            # the name is not the one chosen.
            uid = text(placement.get("tap_uid"))
            if uid and (tapped := registry.entities.async_get(uid)):
                item = placement = {**placement, "tap": tapped.entity_id}
            if entry := registry.entity(placement):
                return {
                    **placement,
                    "entity_id": entry.entity_id,
                    "entity_uid": entry.id,
                }
        return item

    floors = [
        {**floor, "placements": [fresh(item) for item in floor["placements"]]}
        for floor in building["floors"]
    ]
    return {**building, "floors": floors}


def resolve_target(
    hass: HomeAssistant, given: dict[str, Any], before: Mapping[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """What a save places, checked against the registries.

    ``before`` is the placement being changed, or empty. Its target is only
    checked when the save changes it, so an orphaned or disabled device can
    still be moved. Returns the fields to save and None, or what's wrong.
    """
    fields = dict(given)
    changed = {
        key
        for key in ("device_id", "entity_id")
        if key in fields and fields[key] != text(before.get(key))
    }
    if not changed:
        return fields, None
    registry = Registry(hass)
    if entity_id := fields.get("entity_id"):
        entry = registry.entities.async_get(entity_id)
        if entry is None and hass.states.get(entity_id) is None:
            return fields, "No such entity"
        if entry is not None:
            entity_id = entry.entity_id
            if entry.platform == DOMAIN:
                return fields, "Area Occupancy's own entities aren't things"
            if entry.disabled_by:
                return fields, "That entity is disabled"
        device_id = entry.device_id if entry else None
        if fields.get("device_id") not in (None, device_id):
            return fields, "That entity isn't on that device"
        fields.update(
            entity_id=entity_id,
            device_id=device_id,
            entity_uid=entry.id if entry else None,
        )
    elif "entity_id" in fields or "device_id" in changed:
        # The whole device from here on.
        fields.update(entity_id=None, entity_uid=None)
        device_id = fields.get("device_id") or text(before.get("device_id"))
    else:
        return fields, None
    if device_id:
        device = registry.devices.async_get(device_id)
        if device is None:
            return fields, "No such device"
        if problem := registry.refusal(device):
            return fields, problem
    return fields, None


def resolve_tap(
    hass: HomeAssistant, fields: dict[str, Any], before: Mapping[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """What a save says a tap does, checked; ``fields`` from resolve_target.

    Absent is automatic, "info" opens details, else one entity of the placed
    device (or the entity placed). A choice doesn't outlive its target: placing
    something else forgets it.
    """
    if "tap" not in fields:
        if any(
            key in fields and fields[key] != text(before.get(key))
            for key in ("device_id", "entity_id")
        ):
            return {**fields, "tap": None, "tap_uid": None}, None
        return fields, None
    tap = fields["tap"]
    fields = {**fields, "tap_uid": None}
    if tap is None or tap == _TAP_INFO:
        return fields, None
    entry = er.async_get(hass).async_get(tap)
    if entry is None and hass.states.get(tap) is None:
        return fields, "No such entity"
    entity_id = entry.entity_id if entry else tap
    if entity_id.split(".", 1)[0] not in TAP_DOMAINS:
        return fields, (
            "A tap only works lights, switches, fans, humidifiers, toggle helpers "
            "and media players"
        )
    if entry is not None:
        if entry.platform == DOMAIN:
            return fields, "Area Occupancy's own entities aren't things"
        if entry.disabled_by:
            return fields, "That entity is disabled"
        if entry.hidden_by:
            return fields, "That entity is hidden"
    device_id = fields.get("device_id", before.get("device_id"))
    if entity_id != fields.get("entity_id", before.get("entity_id")) and not (
        entry and device_id and entry.device_id == device_id
    ):
        return fields, "That entity isn't on this device"
    return {**fields, "tap": entity_id, "tap_uid": entry.id if entry else None}, None


def _tap_of(
    registry: Registry,
    item: Mapping[str, Any],
    device_id: str | None,
    entity_id: str | None,
) -> tuple[str | None, bool]:
    """A placement's tap as the page is told it, and whether its entity is lost.

    One removed, disabled, hidden or moved to another device since opens
    details, never the automatic choice, which could work something else.
    """
    tap = text(item.get("tap"))
    if tap is None or tap == _TAP_INFO:
        return tap, False
    uid = text(item.get("tap_uid"))
    entry = registry.entities.async_get(uid or tap)
    if entry is None:
        exists = registry.hass.states.get(tap) is not None
        usable = not uid and tap == entity_id and exists
        return (tap, False) if usable else (_TAP_INFO, True)
    usable = (
        not entry.disabled_by
        and not entry.hidden_by
        and entry.domain in TAP_DOMAINS
        and (
            entry.entity_id == entity_id
            or (device_id is not None and entry.device_id == device_id)
        )
    )
    return (entry.entity_id, False) if usable else (_TAP_INFO, True)


def _made_of(registry: Registry, device_id: str) -> list[list[str | None]]:
    """Every entity of a device as [domain, device class, category].

    Disabled ones too: the page never gets those, and a tap must not switch
    something beside a disabled lock or cover. The switch that switch_as_x
    hides behind its own entity is left out: that entity says what it is.
    The parent's binary sensors count too: a relay may be split from the
    garage controller that says what it works.
    """
    entries = er.async_entries_for_device(
        registry.entities, device_id, include_disabled_entities=True
    )
    wrapped = any(e.platform == "switch_as_x" for e in entries)
    found = {
        (e.domain, e.device_class or e.original_device_class, e.entity_category)
        for e in entries
        if not (
            wrapped
            and e.domain == "switch"
            and e.hidden_by is er.RegistryEntryHider.INTEGRATION
        )
    }
    device = registry.devices.async_get(device_id)
    parent = getattr(device, "via_device_id", None) or getattr(
        device, "parent_device_id", None
    )
    if parent:
        found |= {
            (e.domain, e.device_class or e.original_device_class, e.entity_category)
            for e in er.async_entries_for_device(
                registry.entities, parent, include_disabled_entities=True
            )
            if e.domain == "binary_sensor"
        }
    return sorted(([*part] for part in found), key=str)


def _main_light(registry: Registry, device_id: str) -> str | None:
    """The light that is the device's main feature, if it has one.

    Home Assistant marks that by an entity with no name of its own.
    """
    found = [
        e.entity_id
        for e in er.async_entries_for_device(registry.entities, device_id)
        if e.domain == "light"
        and e.has_entity_name
        and e.original_name is None
        and not e.hidden_by
        and not e.entity_category
    ]
    return found[0] if len(found) == 1 else None


def _located(
    registry: Registry, floor: Mapping[str, Any]
) -> Iterator[tuple[dict[str, Any], er.RegistryEntry | None, dict[str, Any]]]:
    """Each placement with a position: as kept, its entity, and where it is."""
    for item in dicts(floor.get("placements")):
        x, z = finite(item.get("x")), finite(item.get("z"))
        if x is None or z is None:
            continue
        stored = text(item.get("entity_id"))
        entry = registry.entity(item) if stored is not None else None
        yield (
            item,
            entry,
            {
                "floor_id": floor.get("id"),
                "device_id": entry.device_id if entry else text(item.get("device_id")),
                "entity_id": entry.entity_id if entry else stored,
                "x": x,
                "z": z,
            },
        )


def _floors(
    registry: Registry, building: Mapping[str, Any], source: str
) -> list[dict[str, Any]]:
    """The plan's floors, another tool's with its models' links sifted."""
    floors = dicts(building.get("floors"))
    return floors if source == "aod" else registry.of_models(floors)


def placement_points(
    registry: Registry, building: Mapping[str, Any], *, source: str
) -> list[dict[str, Any]]:
    """``placements_view`` with only what says where each thing is."""
    return [
        point
        for floor in _floors(registry, building, source)
        for _, _, point in _located(registry, floor)
    ]


def placements_view(
    hass: HomeAssistant, building: Mapping[str, Any], *, source: str = "aod"
) -> list[dict[str, Any]]:
    """Every placement as the page and the context model read it.

    ``area_id`` is the area of the room it is in and ``ha_area_id`` the
    one Home Assistant gives the device; either is None when unknown.
    ``fov`` and ``reach`` are the user's, or else assumed for the kind and
    marked. A heading is never assumed. NeonPlan and NextFloor write a
    ``rotation`` of 0 for one nobody turned, so in their plans (``source``)
    that is unknown too.
    """
    external = source != "aod"
    registry = Registry(hass)
    view: list[dict[str, Any]] = []
    repeats: dict[str, int] = {}
    for floor in _floors(registry, building, source):
        rooms = {r["id"]: r for r in dicts(floor.get("rooms"))}
        outlines = {room_id: r["points"] for room_id, r in rooms.items()}
        for item, entry, point in _located(registry, floor):
            x, z = point["x"], point["z"]
            stored_entity = text(item.get("entity_id"))
            of_entity = stored_entity is not None
            entity_id, device_id = point["entity_id"], point["device_id"]
            device = registry.devices.async_get(device_id) if device_id else None
            state = hass.states.get(entity_id) if entity_id else None
            orphaned = entry is None and state is None if of_entity else device is None
            kind: str | None = None
            radios: list[str] = []
            name: str | None = None
            if device is not None:
                kind, radios, name = registry.describe(device, entity_id)
            if orphaned:
                kind = None
            private = registry.private(device) if device else ()
            if entry is not None:
                # As Home Assistant shows it: "Motion" alone names nothing.
                own = (state and state.attributes.get("friendly_name")) or (
                    er.async_get_full_entity_name(hass, entry)
                )
                name = public_name(own, *private) or name
                if device is None:
                    cls = entry.device_class or entry.original_device_class
                    kind = _entity_kind(hass, entry.entity_id, entry.domain, cls)
            elif state is not None:
                name = public_name(state.name, *private)
                cls = state.attributes.get("device_class")
                kind = _entity_kind(hass, state.entity_id, state.domain, cls)
            stored = item.get("kind")
            if isinstance(stored, str) and stored:
                kind = stored
                if stored in RADIO_KINDS:
                    radios = sorted({*radios, stored})
            fov, reach = SENSING_DEFAULTS.get(kind or "", (None, None))
            own_fov, own_reach = finite(item.get("fov")), finite(item.get("reach"))
            rotation = finite(item.get("rotation"))
            if rotation is not None:
                rotation = round(rotation % 360.0, 3) % 360.0
            if external and rotation == 0:
                rotation = None
            # NextFloor's "outside": not of the room it happens to be over.
            outside = item.get("outside") is True
            room = None if outside else rooms.get(room_at(outlines, x, z) or "")
            ha_area = entry.area_id if entry else None
            if ha_area is None and device is not None:
                ha_area = dr.async_get_effective_area_id(hass, device)
            placement_id = text(item.get("id"))
            if placement_id is None and external:
                # Another tool's have none: the floor and entity name one, and a
                # repeat is numbered. Never written back.
                base = f"{source}:{floor.get('id')}:{stored_entity or ''}"
                repeats[base] = repeats.get(base, 0) + 1
                placement_id = base if repeats[base] == 1 else f"{base}#{repeats[base]}"
            # AOD's own plan only: another tool's holds no such choice.
            tap, tap_lost = (
                (None, False)
                if external
                else _tap_of(registry, item, device_id, entity_id)
            )
            view.append(
                {
                    "id": placement_id,
                    "floor_id": floor.get("id"),
                    "device_id": device_id,
                    "entity_id": entity_id,
                    "x": x,
                    "z": z,
                    "y": finite(item.get("y")),
                    "room_id": room["id"] if room else None,
                    "area_id": room.get("area_id") if room else None,
                    "ha_area_id": ha_area,
                    "name": name,
                    "kind": kind,
                    "kind_default": not stored,
                    "radios": radios,
                    "rotation": rotation,
                    "fov": fov if own_fov is None else own_fov,
                    "fov_default": own_fov is None and fov is not None,
                    "reach": reach if own_reach is None else own_reach,
                    "reach_default": own_reach is None and reach is not None,
                    "estimated": item.get("estimated") is True,
                    "made_of": _made_of(registry, device.id) if device else [],
                    "main_light": (
                        _main_light(registry, device.id) if device else None
                    ),
                    "tap": tap,
                    "tap_lost": tap_lost,
                    "orphaned": orphaned,
                    "disabled": bool(
                        (entry and entry.disabled_by) or (device and device.disabled_by)
                    ),
                }
            )
    return view


def unplaced_devices(
    hass: HomeAssistant, building: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The devices that could be placed and aren't, by area then name.

    One with only some entity placed is still listed, naming those.
    """
    registry = Registry(hass)
    placed: set[str] = set()
    parts: dict[str, list[str]] = {}
    for floor in dicts(building.get("floors")):
        for item in dicts(floor.get("placements")):
            entity_id = text(item.get("entity_id"))
            entry = registry.entity(item) if entity_id else None
            device_id = entry.device_id if entry else text(item.get("device_id"))
            if not device_id:
                continue
            device_id = registry.shadows.get(device_id, device_id)
            if entity_id:
                parts.setdefault(device_id, []).append(
                    entry.entity_id if entry else entity_id
                )
            else:
                placed.add(device_id)
    found: list[dict[str, Any]] = []
    for device in registry.all_devices():
        if (
            device.id in placed
            or device.id in registry.shadows
            or registry.refusal(device)
        ):
            continue
        kind, radios, name = registry.describe(device)
        manufacturer = model = None
        if isinstance(device, dr.DeviceEntry):
            private = registry.private(device)
            manufacturer = public_name(device.manufacturer, *private)
            model = public_name(device.model, *private)
        found.append(
            {
                "device_id": device.id,
                "name": name or model,
                "area_id": dr.async_get_effective_area_id(hass, device),
                "kind": kind,
                "radios": radios,
                "manufacturer": manufacturer,
                "model": model,
                "placed_entities": sorted(parts.get(device.id, [])),
            }
        )
    return sorted(
        found, key=lambda d: (d["area_id"] or "", (d["name"] or "").casefold())
    )
