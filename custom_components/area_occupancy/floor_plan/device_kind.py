"""What kind of thing a placed device is, and which radios it has (#935).

Kinds are an open list: these are the ones AOD suggests or offers, and a
stored kind outside them is kept. A guess that could easily be wrong is
"other"; the user can set any kind. The rules are tabled in
docs/docs/technical/floor-plan-format.md.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Final

KINDS: Final = (
    "bluetooth_proxy",
    "thread",
    "zigbee",
    "zwave",
    "wifi_access_point",
    "motion",
    "presence",
    "door",
    "window",
    "camera",
    "media",
    "light",
    "environment",
    "other",
)
# Kinds that say the device is a radio, when the user sets one.
RADIO_KINDS: Final = frozenset(KINDS[:5])
# The assumed field of view (degrees) and range (m) of a kind that senses in
# a direction, used only when the user set none, and marked as assumed.
SENSING_DEFAULTS: Final[dict[str, tuple[float, float]]] = {
    "motion": (110.0, 7.0),
    "presence": (120.0, 6.0),
    "camera": (90.0, 10.0),
}

ENVIRONMENT_CLASSES: Final = frozenset(
    {
        "temperature",
        "humidity",
        "illuminance",
        "carbon_dioxide",
        "pm1",
        "pm25",
        "pm10",
        "volatile_organic_compounds",
        "volatile_organic_compounds_parts",
        "pressure",
        "atmospheric_pressure",
        "aqi",
    }
)
# A door or window sensor does nothing else: one of these means the contact
# belongs to something bigger (an appliance, a thermostat's window detection).
_NOT_A_CONTACT: Final = frozenset(
    {"switch", "fan", "vacuum", "humidifier", "water_heater", "climate"}
    | {"media_player"}
)


@dataclass(frozen=True)
class DeviceFacts:
    """What Home Assistant says about a device, as far as kinds care.

    ``entities`` are the (domain, device class) of its enabled entities
    that aren't diagnostic or configuration. ``sensing`` is what
    tracker.sensor_kind makes of its movement and occupancy sensors: "presence"
    when any of them is, else "motion", and None without one.
    """

    entities: Collection[tuple[str, str | None]] = ()
    radios: Collection[str] = ()
    # A ZHA coordinator or Zigbee2MQTT bridge.
    zigbee_coordinator: bool = False
    sensing: str | None = None


def suggest_kind(facts: DeviceFacts) -> str:
    """The kind a device most likely is, "other" when unsure."""
    domains = {domain for domain, _ in facts.entities}
    # A phone or a car has sensors of every sort and is none of these.
    if "device_tracker" not in domains:
        if kind := _by_entities(domains, set(facts.entities), facts.sensing):
            return kind
    if "bluetooth_proxy" in facts.radios and not domains & {"switch", "cover"}:
        return "bluetooth_proxy"
    return "zigbee" if facts.zigbee_coordinator else "other"


def _by_entities(
    domains: set[str], entities: set[tuple[str, str | None]], sensing: str | None
) -> str | None:
    """The kind the device's own entities show, most telling first."""
    binary = {cls for domain, cls in entities if domain == "binary_sensor"}
    covers = {cls for domain, cls in entities if domain == "cover"}
    if "camera" in domains:
        return "camera"
    if not domains & _NOT_A_CONTACT:
        if binary & {"door", "garage_door"} or covers & {"door", "garage", "gate"}:
            return "door"
        if "window" in binary or "window" in covers:
            return "window"
    # A device's class can't tell a PIR from a radar; sensor_kind can.
    if sensing:
        return sensing
    if "moving" in binary:
        return "motion"
    if "media_player" in domains:
        return "media"
    if "light" in domains:
        return "light"
    if "climate" in domains:
        return "environment"
    if not domains & {"switch", "fan", "cover", "lock", "vacuum"} and any(
        domain == "sensor" and cls in ENVIRONMENT_CLASSES for domain, cls in entities
    ):
        return "environment"
    return None
