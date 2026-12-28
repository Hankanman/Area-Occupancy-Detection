"""Whether a sensor only repeats AOD's own answer (#925).

Such a copy comes on when AOD's sensor does and then tells AOD somebody is
there, so each keeps the other on. What a sensor follows can be read for
groups, for helpers made in Home Assistant's settings and for Magic Areas. A
template in YAML, or another integration's own logic, can't be seen into.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import re
from typing import TYPE_CHECKING, Any, cast

from homeassistant.helpers import area_registry as ar, entity_registry as er

from ..const import ALL_AREAS_IDENTIFIER, DOMAIN
from ..floor_devices import floor_key

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

# Attributes in which an entity lists what it is made from: groups of every
# kind, and Magic Areas' presence sensor for a room.
_MEMBER_ATTRIBUTES = ("entity_id", "presence_sensors")

# Helpers whose settings name what they follow. Another integration's settings
# can name an AOD sensor for any reason.
_HELPERS = frozenset(
    {
        "bayesian",
        "derivative",
        "filter",
        "group",
        "history_stats",
        "min_max",
        "statistics",
        "switch_as_x",
        "template",
        "threshold",
        "trend",
    }
)

# The end of the unique id of AOD's sensors that give its answer for a room.
# The others (a threshold, what the phones say) don't come from it.
_ANSWERS = (
    "_occupancy_status",
    "_occupancy_probability",
    "_presence_confidence",
    "_wasp_in_box",
    "_detected_activity",
    "_activity_confidence",
)

# What decides a template helper's state; its availability and actions don't.
_TEMPLATE_STATES = ("state", "value_template")

# Also as ``states.binary_sensor.hall``.
_ENTITY_ID = re.compile(r"\b(?:states\.)?([a-z_]+\.[a-z0-9_]+)\b")


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in cast("Mapping[object, object]", value).values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in cast("list[object]", value):
            yield from _strings(item)


def _named_in(entry: ConfigEntry) -> Iterator[str]:
    """Everything a helper's settings name, templates included."""
    stores: list[Any]
    if entry.domain == "template":
        stores = [entry.options.get(key) for key in _TEMPLATE_STATES]
    else:
        stores = [entry.data, entry.options]
        stores += [subentry.data for subentry in entry.subentries.values()]
    for text in _strings(stores):
        # Some helpers store the registry's own id instead of the entity id.
        yield text
        yield from _ENTITY_ID.findall(text)


def _follows(
    hass: HomeAssistant, registry: er.EntityRegistry, entity_id: str
) -> Iterator[str]:
    """The entities this one is made from, as far as that can be read."""
    entity = registry.async_get(entity_id)
    entry = None
    if entity is not None and entity.config_entry_id is not None:
        entry = hass.config_entries.async_get_entry(entity.config_entry_id)
    if entry is not None and entry.domain == "group" and entry.options.get("all"):
        # On only while every member is, so the room's sensors still end it.
        return
    if state := hass.states.get(entity_id):
        for attribute in _MEMBER_ATTRIBUTES:
            members = state.attributes.get(attribute)
            if isinstance(members, list | tuple | set):
                yield from (m for m in cast("list[Any]", members) if isinstance(m, str))
    if entry is not None and entry.domain in _HELPERS:
        yield from _named_in(entry)


def _answers_for(hass: HomeAssistant, entry: er.RegistryEntry, area_id: str) -> bool:
    """Whether one of AOD's sensors speaks for this room, alone or with others."""
    area = ar.async_get(hass).async_get_area(area_id)
    devices = [area_id, ALL_AREAS_IDENTIFIER]
    if area is not None and area.floor_id:
        devices.append(floor_key(area.floor_id))
    return any(
        entry.unique_id == f"{entry.config_entry_id}_{device}{answer}"
        for device in devices
        for answer in _ANSWERS
    )


def own_source(
    hass: HomeAssistant, entity_id: str, area_id: str | None = None
) -> str | None:
    """The sensor with AOD's answer that this one is or follows, if any.

    With ``area_id``, only an answer that includes that room: another room's
    is no loop. An entity between the two may follow any number of others.
    """
    registry = er.async_get(hass)
    seen = {entity_id}
    ahead = [entity_id]
    while ahead:
        current = ahead.pop()
        if (entry := registry.async_get(current)) and entry.platform == DOMAIN:
            if entry.unique_id.endswith(_ANSWERS) and (
                area_id is None or _answers_for(hass, entry, area_id)
            ):
                return entry.entity_id
            continue
        for found in _follows(hass, registry, current):
            if found not in seen:
                seen.add(found)
                ahead.append(found)
    return None
