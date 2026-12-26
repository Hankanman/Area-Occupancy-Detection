"""An area's sensors, purpose and neighbours, edited from the page (#712).

Reads and writes the same subentry data as the setup flow, through the same
validation, candidate filtering and neighbour mirroring. Admins only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import (
    async_response,
    require_admin,
    websocket_command,  # pyright: ignore[reportUnknownVariableType]
)
from homeassistant.helpers.translation import async_get_translations

from ..config_helpers import (
    apply_purpose_based_decay_default,
    iter_area_subentries,
    normalize_adjacent_areas,
    update_area_in_list,
    validate_area_config,
)
from ..const import (
    CONF_ADJACENT_AREAS,
    CONF_AIR_QUALITY_SENSORS,
    CONF_APPLIANCES,
    CONF_AREA_ID,
    CONF_BUTTON_SENSORS,
    CONF_CO2_SENSORS,
    CONF_CO_SENSORS,
    CONF_COVER_SENSORS,
    CONF_CUSTOM_BINARY_SENSORS,
    CONF_CUSTOM_NUMERIC_SENSORS,
    CONF_DOOR_SENSORS,
    CONF_HUMIDITY_SENSORS,
    CONF_ILLUMINANCE_SENSORS,
    CONF_LOCK_SENSORS,
    CONF_MEDIA_DEVICES,
    CONF_MOTION_SENSORS,
    CONF_PARTIAL_COVERAGE_SENSORS,
    CONF_PM10_SENSORS,
    CONF_PM25_SENSORS,
    CONF_POWER_SENSORS,
    CONF_PRESSURE_SENSORS,
    CONF_PURPOSE,
    CONF_SOUND_PRESSURE_SENSORS,
    CONF_TEMPERATURE_SENSORS,
    CONF_VOC_SENSORS,
    CONF_WHOLE_ROOM_SENSORS,
    CONF_WIFI_CLIENTS_SENSORS,
    CONF_WINDOW_SENSORS,
    DEFAULT_PURPOSE,
    DOMAIN,
)
from ..data.purpose import get_purpose_options
from ..flow.base import async_write_area_rows
from ..flow.choices import get_include_entities
from ..utils import loaded_coordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType

    from ..coordinator import AreaOccupancyConfigEntry

# (config key, label, candidate list of the flow, or the domain and device
# classes its selector filters by).
_FIELDS: tuple[tuple[str, str, str | tuple[str, tuple[str, ...]]], ...] = (
    (CONF_MOTION_SENSORS, "Motion and presence", "motion"),
    (CONF_MEDIA_DEVICES, "Media players", ("media_player", ())),
    (CONF_APPLIANCES, "Appliances", "appliance"),
    (CONF_BUTTON_SENSORS, "Buttons", "button"),
    (CONF_DOOR_SENSORS, "Doors", "door"),
    (CONF_LOCK_SENSORS, "Locks", "lock"),
    (CONF_WINDOW_SENSORS, "Windows", "window"),
    (CONF_COVER_SENSORS, "Covers", "cover"),
    (CONF_ILLUMINANCE_SENSORS, "Illuminance", ("sensor", ("illuminance",))),
    (CONF_HUMIDITY_SENSORS, "Humidity", "humidity"),
    (CONF_TEMPERATURE_SENSORS, "Temperature", "temperature"),
    (CONF_CO2_SENSORS, "CO2", ("sensor", ("carbon_dioxide",))),
    (CONF_CO_SENSORS, "Carbon monoxide", ("sensor", ("carbon_monoxide",))),
    (CONF_SOUND_PRESSURE_SENSORS, "Sound level", ("sensor", ("sound_pressure",))),
    (CONF_PRESSURE_SENSORS, "Pressure", "pressure"),
    (CONF_AIR_QUALITY_SENSORS, "Air quality", "air_quality"),
    (
        CONF_VOC_SENSORS,
        "VOC",
        ("sensor", ("volatile_organic_compounds", "volatile_organic_compounds_parts")),
    ),
    (CONF_PM25_SENSORS, "PM2.5", "pm25"),
    (CONF_PM10_SENSORS, "PM10", "pm10"),
    (CONF_POWER_SENSORS, "Power", ("sensor", ("power", "current"))),
    (CONF_WIFI_CLIENTS_SENSORS, "Wi-Fi clients", "wifi_clients"),
    (CONF_CUSTOM_BINARY_SENSORS, "Custom on/off", "custom_binary"),
    (CONF_CUSTOM_NUMERIC_SENSORS, "Custom numbers", "custom_numeric"),
)
SENSOR_KEYS = tuple(key for key, _, _ in _FIELDS)


def field_candidates(hass: HomeAssistant) -> dict[str, list[str]]:
    """Entities each field may take, as the setup flow's selectors offer them."""
    included = get_include_entities(hass)
    result: dict[str, list[str]] = {}
    for key, _, source in _FIELDS:
        if isinstance(source, str):
            result[key] = sorted(included[source])
            continue
        domain, classes = source
        result[key] = sorted(
            state.entity_id
            for state in hass.states.async_all(domain)
            if not classes or state.attributes.get("device_class") in classes
        )
    return result


def field_labels() -> dict[str, str]:
    """Each sensor field's name for people."""
    return {key: label for key, label, _ in _FIELDS}


def _find_area(
    hass: HomeAssistant, area_id: str
) -> tuple[AreaOccupancyConfigEntry, str, dict[str, Any]] | None:
    """The entry, subentry id and stored data of an area."""
    # The loaded coordinator's entry, as the page's other commands use.
    if (coordinator := loaded_coordinator(hass)) is None:
        return None
    entry = coordinator.config_entry
    for subentry_id, data in iter_area_subentries(entry):
        if data.get(CONF_AREA_ID) == area_id:
            return entry, subentry_id, data
    return None


def area_setup(hass: HomeAssistant, area_id: str) -> dict[str, Any] | None:
    """What the sheet shows for one area, or None if it isn't configured."""
    found = _find_area(hass, area_id)
    if found is None:
        return None
    entry, _, data = found
    candidates = field_candidates(hass)
    titles = {
        other.get(CONF_AREA_ID): entry.subentries[subentry_id].title
        for subentry_id, other in iter_area_subentries(entry)
        if other.get(CONF_AREA_ID) != area_id
    }
    return {
        "purpose": data.get(CONF_PURPOSE) or DEFAULT_PURPOSE,
        "purposes": [
            {"value": option["value"], "label": option["label"]}
            for option in get_purpose_options()
        ],
        "adjacent_areas": normalize_adjacent_areas(data.get(CONF_ADJACENT_AREAS)),
        "neighbours": [
            {"area_id": other_id, "name": name}
            for other_id, name in sorted(titles.items(), key=lambda t: t[1].lower())
        ],
        "fields": [
            {
                "key": key,
                "label": label,
                "selected": list(data.get(key) or []),
                "candidates": candidates[key],
            }
            for key, label, _ in _FIELDS
        ],
    }


def save_area_setup(
    hass: HomeAssistant, area_id: str, changes: dict[str, Any]
) -> dict[str, str]:
    """Apply ``changes`` to one area; returns the flow's errors, if any."""
    found = _find_area(hass, area_id)
    if found is None:
        return {CONF_AREA_ID: "area_not_found"}
    entry, _, data = found

    sensors: dict[str, list[str]] = changes.get("sensors", {})
    candidates = field_candidates(hass)
    for key, entity_ids in sensors.items():
        # An already saved entity may be missing right now: keeping it is fine.
        if set(entity_ids) - set(candidates[key]) - set(data.get(key) or []):
            return {key: "entity_not_allowed"}

    others = {other.get(CONF_AREA_ID) for _, other in iter_area_subentries(entry)}
    saved = set(normalize_adjacent_areas(data.get(CONF_ADJACENT_AREAS)))
    # A room removed since the sheet was opened must not be written back.
    if set(changes.get(CONF_ADJACENT_AREAS, [])) - (others - {area_id}) - saved:
        return {CONF_ADJACENT_AREAS: "area_not_found"}

    config = {**data, **sensors}
    for key in (CONF_PURPOSE, CONF_ADJACENT_AREAS):
        if key in changes:
            config[key] = changes[key]
    if CONF_MOTION_SENSORS in sensors:
        # A removed motion sensor takes its coverage setting with it.
        for key in (CONF_PARTIAL_COVERAGE_SENSORS, CONF_WHOLE_ROOM_SENSORS):
            if key in config:
                config[key] = [
                    e for e in config[key] if e in sensors[CONF_MOTION_SENSORS]
                ]
    apply_purpose_based_decay_default(config, str(config.get(CONF_PURPOSE) or ""))
    if errors := validate_area_config(config):
        return errors

    areas = [other for _, other in iter_area_subentries(entry)]
    async_write_area_rows(hass, entry, update_area_in_list(areas, config, area_id))
    return {}


_SETUP_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/area/setup",
    vol.Required("area_id"): str,
}


@websocket_command(_SETUP_SCHEMA)
@require_admin
@async_response
async def ws_area_setup(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Send one area's sensors, purpose and neighbours."""
    if loaded_coordinator(hass) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    if (result := area_setup(hass, msg["area_id"])) is None:
        connection.send_error(msg["id"], "not_found", "No such area")
        return
    connection.send_result(msg["id"], result)


_SAVE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/area/setup/save",
    vol.Required("area_id"): str,
    vol.Optional(CONF_PURPOSE): vol.In(
        [option["value"] for option in get_purpose_options()]
    ),
    vol.Optional(CONF_ADJACENT_AREAS): [str],
    vol.Optional("sensors"): {vol.In(SENSOR_KEYS): [str]},
}


@websocket_command(_SAVE_SCHEMA)
@require_admin
@async_response
async def ws_area_setup_save(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Save the changed parts of one area."""
    if loaded_coordinator(hass) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    errors = save_area_setup(hass, msg["area_id"], msg)
    if not errors:
        connection.send_result(msg["id"], {})
        return
    translations = await async_get_translations(
        hass, hass.config.language, "config", [DOMAIN]
    )
    message = " ".join(
        translations.get(
            f"component.{DOMAIN}.config.error.{error}",
            "That entity can't be used for this kind of sensor."
            if error == "entity_not_allowed"
            else error,
        )
        for error in errors.values()
    )
    connection.send_error(msg["id"], "invalid_format", message)
