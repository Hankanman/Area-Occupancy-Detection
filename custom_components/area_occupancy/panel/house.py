"""Home-wide settings, people and carried devices, edited from the page (#712).

Writes the same entry options as the options flow, through its schema and
person validation. Admins only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import (
    async_response,
    require_admin,
    websocket_command,  # pyright: ignore[reportUnknownVariableType]
)
from homeassistant.helpers import area_registry as ar, device_registry as dr
from homeassistant.helpers.translation import async_get_translations

from ..config_helpers import validate_person_input
from ..const import (
    AWAY_MODE_ENTITY_DOMAINS,
    CONF_AWAY_MODE_ENTITY,
    CONF_CARRIED_DEVICES,
    CONF_PEOPLE,
    CONF_PERSON_CONFIDENCE_THRESHOLD,
    CONF_PERSON_DEVICE_TRACKER,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PERSON_SLEEP_SENSORS,
    CONF_SLEEP_END,
    CONF_SLEEP_START,
    DEFAULT_SLEEP_CONFIDENCE_THRESHOLD,
    DEFAULT_SLEEP_END,
    DEFAULT_SLEEP_START,
    DOMAIN,
)
from ..flow.schemas import create_global_settings_schema
from ..integrations.bermuda.devices import CarriedDevice, carried_device_candidates
from ..utils import loaded_coordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType


def _person(stored: dict[str, Any]) -> dict[str, Any]:
    """A stored person in the shape the sheet edits (old single sensor too)."""
    sensors = stored.get(CONF_PERSON_SLEEP_SENSORS)
    if sensors is None:
        old = stored.get(CONF_PERSON_SLEEP_SENSOR)
        sensors = [old] if old else []
    return {
        CONF_PERSON_ENTITY: stored.get(CONF_PERSON_ENTITY, ""),
        CONF_PERSON_SLEEP_SENSORS: list(sensors),
        CONF_PERSON_SLEEP_AREA: stored.get(CONF_PERSON_SLEEP_AREA, ""),
        CONF_PERSON_CONFIDENCE_THRESHOLD: stored.get(
            CONF_PERSON_CONFIDENCE_THRESHOLD, DEFAULT_SLEEP_CONFIDENCE_THRESHOLD
        ),
        CONF_PERSON_DEVICE_TRACKER: stored.get(CONF_PERSON_DEVICE_TRACKER, ""),
    }


def carried_rows(
    hass: HomeAssistant, ticked: list[str], candidates: list[CarriedDevice]
) -> list[dict[str, Any]]:
    """The devices to list: Bermuda's, and any ticked one it no longer has."""
    rows: list[dict[str, Any]] = [
        {
            "device_id": device.device_id,
            "name": device.name,
            "area_id": device.area_id or "",
            "people": list(device.people),
            "status": device.status,
        }
        for device in candidates
        if device.status != "missing" or device.device_id in ticked
    ]
    found = {device.device_id for device in candidates}
    registry = dr.async_get(hass)
    for device_id in ticked:
        if device_id in found:
            continue
        device = registry.async_get(device_id)
        rows.append(
            {
                "device_id": device_id,
                "name": (device and (device.name_by_user or device.name)) or "",
                "area_id": "",
                "people": [],
                "status": "missing",
            }
        )
    return rows


def house_setup(hass: HomeAssistant) -> dict[str, Any] | None:
    """What the sheet shows, or None while the integration isn't loaded."""
    if (coordinator := loaded_coordinator(hass)) is None:
        return None
    options = coordinator.config_entry.options
    carried = list(options.get(CONF_CARRIED_DEVICES, []))
    return {
        CONF_SLEEP_START: options.get(CONF_SLEEP_START, DEFAULT_SLEEP_START),
        CONF_SLEEP_END: options.get(CONF_SLEEP_END, DEFAULT_SLEEP_END),
        CONF_AWAY_MODE_ENTITY: options.get(CONF_AWAY_MODE_ENTITY) or "",
        CONF_PEOPLE: [_person(p) for p in options.get(CONF_PEOPLE, [])],
        CONF_CARRIED_DEVICES: carried,
        "devices": carried_rows(hass, carried, carried_device_candidates(hass)),
        "areas": [
            {"value": area.id, "label": area.name}
            for area in sorted(
                ar.async_get(hass).async_list_areas(), key=lambda a: a.name.lower()
            )
        ],
        "candidates": {
            CONF_AWAY_MODE_ENTITY: sorted(
                hass.states.async_entity_ids(list(AWAY_MODE_ENTITY_DOMAINS))
            ),
            CONF_PERSON_ENTITY: sorted(hass.states.async_entity_ids("person")),
            CONF_PERSON_SLEEP_SENSORS: sorted(
                hass.states.async_entity_ids(["sensor", "binary_sensor"])
            ),
            CONF_PERSON_DEVICE_TRACKER: sorted(
                hass.states.async_entity_ids("device_tracker")
            ),
        },
    }


def _people(
    stored: list[dict[str, Any]], submitted: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Validate the edited people; leave untouched ones exactly as stored.

    Raises:
        vol.Invalid: With the options flow's error key.
    """
    unchanged = {p.get(CONF_PERSON_ENTITY): p for p in stored}
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for person in submitted:
        entity = str(person.get(CONF_PERSON_ENTITY) or "")
        if entity in seen:
            raise vol.Invalid("person_already_configured")
        seen.add(entity)
        before = unchanged.get(entity)
        if before is not None and _person(before) == _person(person):
            result.append(before)
        else:
            result.append(validate_person_input(person))
    return result


def save_house_setup(hass: HomeAssistant, changes: dict[str, Any]) -> str | None:
    """Apply ``changes`` to the entry options; returns an error key, if any."""
    if (coordinator := loaded_coordinator(hass)) is None:
        return "not_loaded"
    entry = coordinator.config_entry
    options = dict(entry.options)
    settings = {
        key: changes[key]
        for key in (CONF_SLEEP_START, CONF_SLEEP_END, CONF_AWAY_MODE_ENTITY)
        if key in changes
    }
    if settings:
        away = settings.get(
            CONF_AWAY_MODE_ENTITY, options.get(CONF_AWAY_MODE_ENTITY, "")
        )
        given: dict[str, Any] = {
            k: v for k, v in settings.items() if k != CONF_AWAY_MODE_ENTITY
        }
        if away:
            given[CONF_AWAY_MODE_ENTITY] = away
        try:
            validated = cast(
                "dict[str, Any]", create_global_settings_schema(options)(given)
            )
        except vol.Invalid:
            return "invalid_settings"
        # Only what was asked: the schema also fills in untouched defaults.
        options.update({k: validated[k] for k in given})
        if not away:
            _ = options.pop(CONF_AWAY_MODE_ENTITY, None)

    carried_changed = False
    if CONF_CARRIED_DEVICES in changes:
        # Missing ones are kept: only unticking removes a device.
        ticked = list(dict.fromkeys(changes[CONF_CARRIED_DEVICES]))
        carried_changed = set(ticked) != set(options.get(CONF_CARRIED_DEVICES, []))
        options[CONF_CARRIED_DEVICES] = ticked

    people_changed = CONF_PEOPLE in changes
    if people_changed:
        try:
            options[CONF_PEOPLE] = _people(
                list(options.get(CONF_PEOPLE, [])), changes[CONF_PEOPLE]
            )
        except (vol.Invalid, ValueError, TypeError) as err:
            return str(err)

    _ = hass.config_entries.async_update_entry(entry, options=options)
    if people_changed or carried_changed:
        # The platforms add and remove sleep presence and carried devices sensors.
        hass.config_entries.async_schedule_reload(entry.entry_id)
    return None


# Far more than a home carries; bounds what is written to the entry.
_MAX_CARRIED_DEVICES = 200

_HOUSE_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/house"}


@websocket_command(_HOUSE_SCHEMA)
@require_admin
@async_response
async def ws_house(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Send the home-wide settings, people and carried devices."""
    if (result := house_setup(hass)) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    connection.send_result(msg["id"], result)


_PERSON_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_PERSON_ENTITY): vol.Any("", vol.Match(r"^person\.\w+$")),
        vol.Required(CONF_PERSON_SLEEP_SENSORS): [
            vol.Match(r"^(sensor|binary_sensor)\.\w+$")
        ],
        vol.Required(CONF_PERSON_SLEEP_AREA): str,
        vol.Optional(CONF_PERSON_CONFIDENCE_THRESHOLD): vol.Coerce(int),
        vol.Optional(CONF_PERSON_DEVICE_TRACKER): vol.Any(
            "", vol.Match(r"^device_tracker\.\w+$")
        ),
    }
)
_HOUSE_SAVE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/house/save",
    vol.Optional(CONF_SLEEP_START): str,
    vol.Optional(CONF_SLEEP_END): str,
    vol.Optional(CONF_AWAY_MODE_ENTITY): str,
    vol.Optional(CONF_PEOPLE): [_PERSON_SCHEMA],
    vol.Optional(CONF_CARRIED_DEVICES): vol.All(
        [vol.Match(r"^\w{1,64}$")], vol.Length(max=_MAX_CARRIED_DEVICES)
    ),
}

_MESSAGES = {"invalid_settings": "Check the sleep times and the away mode entity."}


@websocket_command(_HOUSE_SAVE_SCHEMA)
@require_admin
@async_response
async def ws_house_save(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Save the changed home-wide settings."""
    if (error := save_house_setup(hass, msg)) is None:
        connection.send_result(msg["id"], {})
        return
    if error == "not_loaded":  # the page waits for a reload and tries again
        connection.send_error(msg["id"], error, "Area Occupancy is not loaded")
        return
    translations = await async_get_translations(
        hass, hass.config.language, "options", [DOMAIN]
    )
    message = translations.get(
        f"component.{DOMAIN}.options.error.{error}", _MESSAGES.get(error, error)
    )
    connection.send_error(msg["id"], "invalid_format", message)
