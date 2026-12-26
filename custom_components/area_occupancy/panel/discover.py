"""Find areas and sensors worth adding, from Home Assistant's own areas (#712).

Looks at which area each entity or its device is in, and proposes; it writes
nothing until the user accepts a proposal, which goes through the same
validation as the setup flow. Admins only.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import (
    async_response,
    require_admin,
    websocket_command,  # pyright: ignore[reportUnknownVariableType]
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)

from ..config_helpers import (
    apply_purpose_based_decay_default,
    iter_area_subentries,
    validate_area_config,
)
from ..const import (
    CONF_AREA_ID,
    CONF_CLOSED_DOOR_HOLD,
    CONF_MOTION_SENSORS,
    CONF_PURPOSE,
    DEFAULT_PURPOSE,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from ..data.purpose import AreaPurpose, get_purpose_options
from ..health.feedback import own_source
from ..utils import loaded_coordinator
from .setup import SENSOR_KEYS, field_candidates, field_labels

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType

# What a room's name suggests about its purpose; the first match wins.
_PURPOSE_WORDS: tuple[tuple[AreaPurpose, tuple[str, ...]], ...] = (
    (AreaPurpose.BATHROOM, ("bath", "toilet", "wc", "shower", "ensuite", "en suite")),
    (AreaPurpose.FOOD_PREP, ("kitchen",)),
    (AreaPurpose.EATING, ("dining",)),
    (AreaPurpose.SLEEPING, ("bed", "nursery")),
    (AreaPurpose.WORKING, ("office", "study")),
    (AreaPurpose.GARAGE, ("garage",)),
    (AreaPurpose.GARDEN, ("garden", "patio", "terrace", "yard")),
    (AreaPurpose.DRIVEWAY, ("driveway",)),
    (AreaPurpose.PASSAGEWAY, ("hall", "landing", "stair", "corridor", "porch")),
    (AreaPurpose.UTILITY, ("utility", "laundry", "cellar", "basement", "loft")),
    (AreaPurpose.RELAXING, ("lounge", "snug", "cinema")),
    (AreaPurpose.SOCIAL, ("living", "family", "sitting")),
)

# The kinds of sensor that say something about a room by being in it. The
# first kind an entity fits is the one it is offered as. Appliances, buttons,
# power, Wi-Fi and the custom kinds are left to the user: nearly any entity
# fits them, so being in the room says little.
_AUTO_FIELDS = (
    "motion_sensors",
    "media_devices",
    "window_sensors",
    "door_sensors",
    "lock_sensors",
    "cover_sensors",
    "illuminance_sensors",
    "humidity_sensors",
    "temperature_sensors",
    "co2_sensors",
    "co_sensors",
    "sound_pressure_sensors",
    "pressure_sensors",
    "air_quality_sensors",
    "voc_sensors",
    "pm25_sensors",
    "pm10_sensors",
)


def guess_purpose(name: str) -> str:
    """The purpose a room's name suggests, or the default."""
    lowered = name.lower()
    for purpose, words in _PURPOSE_WORDS:
        if any(word in lowered for word in words):
            return purpose.value
    return DEFAULT_PURPOSE


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _entity_areas(hass: HomeAssistant) -> dict[str, str | None]:
    """Each usable entity's Home Assistant area (its own, else its device's)."""
    devices = dr.async_get(hass)
    result: dict[str, str | None] = {}
    for entry in er.async_get(hass).entities.values():
        # Magic Areas' sensors repeat the room's own, and perhaps AOD's (#925).
        if entry.platform in (DOMAIN, "magic_areas") or entry.disabled or entry.hidden:
            continue
        if own_source(hass, entry.entity_id):
            continue
        area_id = entry.area_id
        if area_id is None and entry.device_id:
            device = devices.async_get(entry.device_id)
            area_id = device.area_id if device else None
        result[entry.entity_id] = area_id
    return result


def _best_field(entity_id: str, candidates: dict[str, set[str]]) -> str | None:
    return next((key for key in _AUTO_FIELDS if entity_id in candidates[key]), None)


def discover(hass: HomeAssistant) -> dict[str, Any] | None:
    """Proposals, or None while the integration isn't loaded."""
    if (coordinator := loaded_coordinator(hass)) is None:
        return None
    entry = coordinator.config_entry
    configured: dict[str, dict[str, Any]] = {
        str(data.get(CONF_AREA_ID)): data for _, data in iter_area_subentries(entry)
    }
    candidates = {
        key: set(entities) for key, entities in field_candidates(hass).items()
    }
    labels = field_labels()
    area_names = {area.id: area.name for area in ar.async_get(hass).async_list_areas()}
    in_aod: set[str] = {
        str(entity_id)
        for data in configured.values()
        for key in SENSOR_KEYS
        for entity_id in cast("list[str]", data.get(key) or [])
    }
    placed = _entity_areas(hass)

    found: dict[str, dict[str, list[str]]] = {}
    additions: list[dict[str, str]] = []
    # An unassigned entity is offered to the one configured room its name fits.
    # Rooms whose names reduce to the same word (Living Room, Living-Room) are
    # kept together, so a sensor that fits both is ambiguous. A name with no
    # letters or digits reduces to nothing and matches nothing.
    by_name: dict[str, set[str]] = {}
    for a in configured:
        if a in area_names and (slug := _slug(area_names[a])):
            by_name.setdefault(slug, set()).add(a)
    for entity_id, placed_in in sorted(placed.items()):
        area_id = placed_in
        field = _best_field(entity_id, candidates)
        if field is None or entity_id in in_aod:
            continue
        reason = "in_area"
        if area_id is None:
            state = hass.states.get(entity_id)
            haystack = _slug(
                entity_id.split(".", 1)[1] + " " + (state.name if state else "")
            )
            hits = {
                a
                for slug, ids in by_name.items()
                if f"_{slug}_" in f"_{haystack}_"
                for a in ids
            }
            if len(hits) != 1:
                continue
            area_id, reason = hits.pop(), "name"
        if area_id in configured:
            additions.append(
                {
                    "area_id": area_id,
                    "area_name": area_names.get(area_id, area_id),
                    "field": field,
                    "label": labels[field],
                    "entity_id": entity_id,
                    "reason": reason,
                }
            )
        elif area_id in area_names:
            found.setdefault(area_id, {}).setdefault(field, []).append(entity_id)

    new_areas = [
        {
            "area_id": area_id,
            "name": area_names[area_id],
            "purpose": guess_purpose(area_names[area_id]),
            "sensors": sensors,
        }
        for area_id, sensors in sorted(
            found.items(), key=lambda i: area_names[i[0]].lower()
        )
        if sensors.get(CONF_MOTION_SENSORS)
    ]
    proposed = {str(room["area_id"]) for room in new_areas}
    skipped = sorted(
        name
        for area_id, name in area_names.items()
        if area_id not in configured and area_id not in proposed
    )
    return {"new_areas": new_areas, "additions": additions, "skipped": skipped}


def create_area(
    hass: HomeAssistant, area_id: str, purpose: str, sensors: dict[str, list[str]]
) -> dict[str, str]:
    """Add one area as the setup flow would; returns its errors, if any."""
    if (coordinator := loaded_coordinator(hass)) is None:
        return {CONF_AREA_ID: "area_not_found"}
    entry = coordinator.config_entry
    area = ar.async_get(hass).async_get_area(area_id)
    if area is None:
        return {CONF_AREA_ID: "area_not_found"}
    if any(
        data.get(CONF_AREA_ID) == area_id for _, data in iter_area_subentries(entry)
    ):
        return {CONF_AREA_ID: "area_already_configured"}
    allowed = field_candidates(hass)
    for key, entity_ids in sensors.items():
        if set(entity_ids) - set(allowed[key]):
            return {key: "entity_not_allowed"}
    config: dict[str, Any] = {
        CONF_AREA_ID: area_id,
        CONF_PURPOSE: purpose,
        # The setup form's default: the bathroom is most often one way in.
        CONF_CLOSED_DOOR_HOLD: purpose == AreaPurpose.BATHROOM,
        **sensors,
    }
    apply_purpose_based_decay_default(config, purpose)
    if errors := validate_area_config(config):
        return errors
    _ = hass.config_entries.async_add_subentry(
        entry,
        ConfigSubentry(
            data=MappingProxyType(config),
            subentry_type=SUBENTRY_TYPE_AREA,
            title=area.name,
            unique_id=str(area_id),
        ),
    )
    return {}


_DISCOVER_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/discover"}


@websocket_command(_DISCOVER_SCHEMA)
@require_admin
@async_response
async def ws_discover(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Send what auto setup would add."""
    if (result := discover(hass)) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    connection.send_result(msg["id"], result)


_CREATE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/area/create",
    vol.Required("area_id"): str,
    vol.Required(CONF_PURPOSE): vol.In([o["value"] for o in get_purpose_options()]),
    vol.Required("sensors"): {vol.In(SENSOR_KEYS): [str]},
}


@websocket_command(_CREATE_SCHEMA)
@require_admin
@async_response
async def ws_area_create(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Add one area."""
    if loaded_coordinator(hass) is None:
        # Mid-reload, as after the previous area was added: the page retries.
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    errors = create_area(
        hass,
        msg["area_id"],
        msg[CONF_PURPOSE],
        cast("dict[str, list[str]]", msg["sensors"]),
    )
    if errors:
        connection.send_error(msg["id"], "invalid_format", " ".join(errors.values()))
        return
    connection.send_result(msg["id"], {})
