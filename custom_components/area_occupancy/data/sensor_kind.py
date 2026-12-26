"""Whether a motion sensor is a PIR or a presence sensor, from what the device is.

A PIR sees movement: it pulses on and goes quiet while someone sits still. A
presence sensor (mmWave radar, a bed or chair pad, a PC "in use") holds on
while someone is there. The room tracker reads the two differently, and the
probability extends a PIR by the motion timeout but releases a presence
sensor at once.

This used to be judged from behaviour (how long the sensor stays on), which
can't tell an mmWave with short zones from a PIR, or a PIR with a long
timeout from an mmWave. Home Assistant's integrations already say what a
device is, in language-independent identifiers, so this reads those
instead, in order:

1. The sensor's own identity, where the integration encodes it: Tuya's
   human presence category (``presence_state``) or PIR (``pir``), and
   Zigbee2MQTT's ``presence`` property.
2. The other entities on the same device: radar settings and readings
   (target distance, fading time, motionless detection, still and moving
   energy...) mean mmWave; a PIR delay (occupied-to-unoccupied delay,
   occupancy timeout) means PIR; a pressure reading means a pad. For a
   sub-device (a child device, or one linked to a main device of the same
   make and model), the main device's entities count too. On a radar, a
   ``motion`` class entity beside an ``occupancy`` or ``presence`` one is
   the radar's movement output, which pulses like a PIR.
3. A table of Zigbee models known to be radar or PIR (``sensor_models``,
   generated from Zigbee2MQTT's device database).
4. The sensor's own name as its integration gives it (not the user's).
5. Its device class: ``motion`` means PIR.
6. Otherwise PIR, except for a sensor with no device (a template or helper)
   whose entity id says it holds while used: presence, occupied, in use,
   bed, chair, desk...

Where all of this says nothing (the last rule), how the sensor behaves
decides (:func:`with_behaviour`, #1055). Anything above it wins.

``device_class`` alone can't separate them: Zigbee2MQTT, ZHA and Tuya all
report mmWave and PIR sensors as ``occupancy``.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.entity import entity_sources

from ..tracker.room_tracker import KIND_PIR, KIND_PRESENCE
from .sensor_models import SENSOR_MODELS

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

#: Radar settings and readings, in any integration's naming.
_RADAR = re.compile(
    r"target_distance|detection_distance|distance_tracking|fading_time"
    r"|presence_sensitivity|presence_timeout|presence_detection_timeout"
    r"|motionless|static_detection|breath|human_motion_state|presence_state"
    r"|large_motion|small_motion|move_sensitivity|radar|mmwave|ld24\d\d"
    r"|(still|moving|move|static)_(human_)?(target|distance|energy)"
    r"|human_(target|distance|energy|detection)|target_count|approach_distance"
    # A multi-target radar's per-target readings (LD2450: "Target 1 Distance").
    r"|target_\d+_(distance|speed|angle|resolution|x|y)(_|$)"
)
#: A PIR's own delay or name.
_PIR = re.compile(
    r"(^|_)pir(_|$)|occupancy_timeout|o_to_u_delay|u_to_o_delay"
    r"|occupied_to_unoccupied|unoccupied_to_occupied|(^|_)detection_delay(_|$)"
)
#: A bed or chair pad's readings. Not "pressure" alone: a multisensor's
#: barometer sits beside many a DIY PIR.
_PAD = re.compile(
    r"(^|_)fsr(_|$)|(^|_)mat(_|$)|mat_(left|right)"
    r"|(^|_)(bed|seat|chair|mattress)_(pressure|presence|occupied|occupancy|sensor)"
)
#: Words in a sensor's name that mean it holds while someone is there.
_OWN_PRESENCE = re.compile(
    r"(^|_)(presence|present|mmwave|radar|human|target|still|occupied|in_use"
    r"|inuse|bed|pad|seat|chair|desk|couch|sofa)(_|$)"
)
#: Binary sensor classes that hold on while someone is there.
_HELD_CLASSES = frozenset({"occupancy", "presence"})
#: Words in a sensor's name that mean it sees movement.
_OWN_PIR = re.compile(r"(^|_)(pir|motion)(_|$)")
#: An entity id's own word for it. Not "motion": people call any kind that.
_SAYS_PIR = re.compile(r"(^|_)pir(_|$)")


#: The two answers that mean nothing says which kind a sensor is.
_NOTHING_SAYS = "nothing on the device says otherwise"
_UNNAMED = "no device, and its name doesn't say presence"


def with_behaviour(found: tuple[str, str], holds: bool) -> tuple[str, str]:
    """``found`` from :func:`classify`, with behaviour deciding what it couldn't.

    Args:
        found: The kind and why.
        holds: Whether the sensor behaves like a presence sensor
            (``ground_truth.holds_like_presence``).
    """
    if holds and found[1] in (_NOTHING_SAYS, _UNNAMED):
        return KIND_PRESENCE, f"{found[1]}, but it often stays on over 30 minutes"
    return found


def _name_kind(name: str) -> str | None:
    """The kind a name says, or None when it says neither or both.

    Both happens when an area or device name carries one word and the
    sensor's own part the other ("Hall presence motion"): that settles
    nothing, so the next rule decides.
    """
    presence = _OWN_PRESENCE.search(name) is not None
    pir = _OWN_PIR.search(name) is not None
    if presence == pir:
        return None
    return KIND_PRESENCE if presence else KIND_PIR


def _norm(value: object) -> str:
    """Lower case, every run of other characters one underscore."""
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


@dataclass(frozen=True)
class SensorFacts:
    """What Home Assistant knows about a motion sensor and its device.

    Attributes:
        has_device: Whether it belongs to a device.
        entity_id: Its entity id (read only for a sensor with no device).
        platform: The integration that provides it.
        unique_id: Its unique id.
        own_name: Its translation key and name as its integration gives them.
        device_class: Its device class, if any.
        manufacturer: The device's manufacturer.
        models: The device's model and model id.
        siblings: Per other entity of the device (and of the device it's a
            part of, for a sub-device), its unique id, translation key and
            integration-given name, normalised.
        held_sibling: Whether another binary sensor on the device (as for
            siblings) has a class that holds while someone is there
            (occupancy or presence), the user's class first.
    """

    has_device: bool
    entity_id: str = ""
    platform: str = ""
    unique_id: str = ""
    own_name: str = ""
    device_class: str | None = None
    manufacturer: str = ""
    models: tuple[str, ...] = ()
    siblings: tuple[str, ...] = ()
    held_sibling: bool = False


def _matched(pattern: re.Pattern[str], siblings: tuple[str, ...]) -> str | None:
    """The words in the first sibling that match, for the diagnostics' why.

    Only the match, never the whole sibling: a unique id can carry a MAC or
    other hardware id, and users paste the why into public issues.
    """
    for sibling in siblings:
        if (found := pattern.search(sibling)) is not None:
            return found.group(0).strip("_")
    return None


def classify(facts: SensorFacts) -> tuple[str, str]:
    """The sensor's kind (PIR or presence) and why, from ``facts``."""
    uid = _norm(facts.unique_id)
    own = _norm(facts.own_name)
    # 1. The sensor's own identity.
    if facts.platform == "tuya":
        if uid.endswith("presence_state"):
            return KIND_PRESENCE, "Tuya human presence sensor"
        if uid.endswith("pir"):
            return KIND_PIR, "Tuya PIR sensor"
    if re.match(r"0x[0-9a-f]{16}_presence(_|$)", uid):
        return KIND_PRESENCE, "Zigbee2MQTT presence property"
    # 2. The device's other entities.
    radar = _matched(_RADAR, facts.siblings)
    pir = _matched(_PIR, facts.siblings)
    if radar is not None:
        # The integration's name first; the unique id only when the name
        # settles nothing (a device id can carry "presence" in it).
        if (_name_kind(own) or _name_kind(uid)) == KIND_PIR:
            # A device with both (a PIR beside an mmWave): this one is the PIR.
            return KIND_PIR, f"the device's PIR entity (beside {radar})"
        if facts.device_class == "motion" and facts.held_sibling:
            # A radar that reports movement and presence as separate
            # entities (#926): the movement one pulses like a PIR. A lone
            # motion entity on a radar stays presence, as it may be the
            # radar's held output under the motion class.
            return KIND_PIR, "movement entity beside the device's occupancy entity"
        return KIND_PRESENCE, f"radar on the same device ({radar})"
    pad = _matched(_PAD, facts.siblings)
    if pad is not None:
        if (_name_kind(own) or _name_kind(uid)) == KIND_PIR:
            # A board with a PIR beside a bed or chair pad: this one is the PIR.
            return KIND_PIR, f"the device's PIR entity (beside {pad})"
        return KIND_PRESENCE, f"pressure pad on the same device ({pad})"
    if pir is not None:
        return KIND_PIR, f"PIR setting on the same device ({pir})"
    # 3. A known Zigbee model.
    for model in facts.models:
        for key in (f"{facts.manufacturer}|{model}", f"*|{model}"):
            kind = SENSOR_MODELS.get(key)
            if kind is not None:
                label = "radar" if kind == "radar" else "PIR"
                return (
                    KIND_PRESENCE if kind == "radar" else KIND_PIR,
                    f"known {label} model ({model})",
                )
    # 4. Its own name (one that says both, or neither, decides nothing).
    named = _name_kind(own)
    if named == KIND_PRESENCE:
        return KIND_PRESENCE, "named as a presence sensor by its integration"
    if named == KIND_PIR:
        return KIND_PIR, "named as a motion sensor by its integration"
    # 5. Device class.
    if facts.device_class == "motion":
        return KIND_PIR, "motion device class"
    if facts.device_class == "presence":
        # Home Assistant's presence class is a radar's or other holding
        # sensor's; PIRs report motion or occupancy.
        return KIND_PRESENCE, "presence device class"
    # 6. A template or helper has no device: its entity id is all there is
    # to go on (a PC "in use", a bed "occupied").
    if not facts.has_device:
        name = _norm(facts.entity_id)
        if _name_kind(name) == KIND_PRESENCE:
            return KIND_PRESENCE, "no device; named as presence or in use"
        if _SAYS_PIR.search(name):
            return KIND_PIR, "no device; named as a PIR"
        return KIND_PIR, _UNNAMED
    return KIND_PIR, _NOTHING_SAYS


def _same_device(devices: dr.DeviceRegistry, device: dr.DeviceEntry) -> str | None:
    """The device ``device`` is a part of, if it's one part of a bigger device.

    An integration can split one physical device into sub-devices linked to
    the main one (ESPHome puts each zone of a multi-zone mmWave in its own
    area this way, #945). The radar's readings then sit on the main device,
    so the zone's own device says nothing about what it is.

    A link means the same physical device only when both belong to the same
    config entry and are the same make and model: a sub-device copies the
    main device's, while a Zigbee sensor is linked to its coordinator, a
    different model whose entities say nothing about the sensor.
    """
    if device.via_device_id is None:
        return None
    via = devices.async_get(device.via_device_id)
    if not isinstance(via, dr.DeviceEntry) or not device.model:
        return None
    if (via.config_entry_id, via.manufacturer, via.model) != (
        device.config_entry_id,
        device.manufacturer,
        device.model,
    ):
        return None
    return via.id


#: Integrations whose motion sensors are worked out from others, or from
#: pictures, so they don't stay on for one set time after the last movement.
_NO_FIXED_TAIL: frozenset[str] = frozenset(
    {
        "area_occupancy",
        "bayesian",
        "frigate",
        "group",
        "magic_areas",
        "nodered",
        "template",
        "threshold",
        "trend",
    }
)


def has_fixed_tail(hass: HomeAssistant, entity_id: str) -> bool:
    """Whether a motion sensor can be trusted to have one clear time (#868).

    A group of a 30 s and a 180 s PIR mostly shows 30 s runs, then stays on
    for 180 s. So anything that combines other entities is left out, as are
    cameras (their events last as long as the camera or recorder decides).
    A sensor no integration provides (set through the API or a script) is
    left out too: nothing says what it is.
    """
    state = hass.states.get(entity_id)
    # A group of any kind lists its members.
    if state is not None and isinstance(
        state.attributes.get("entity_id"), list | tuple | set
    ):
        return False
    entities = er.async_get(hass)
    entry = entities.async_get(entity_id)
    # The source covers sensors with no registry entry (YAML, no unique id).
    source = entity_sources(hass).get(entity_id)
    platforms = {
        entry.platform if entry is not None else None,
        source["domain"] if source is not None else None,
    } - {None}
    if not platforms or platforms & _NO_FIXED_TAIL:
        return False
    if entry is None or entry.device_id is None:
        return True
    return not any(
        other.domain == "camera"
        for other in er.async_entries_for_device(
            entities, entry.device_id, include_disabled_entities=True
        )
    )


def facts_for(hass: HomeAssistant, entity_id: str) -> SensorFacts:
    """Read a sensor's facts from Home Assistant's registries."""
    entities = er.async_get(hass)
    entry = entities.async_get(entity_id)
    state = hass.states.get(entity_id)
    state_class = state.attributes.get("device_class") if state is not None else None
    if entry is None:
        return SensorFacts(
            has_device=False,
            entity_id=entity_id,
            device_class=str(state_class) if state_class else None,
        )
    device_class = entry.device_class or entry.original_device_class or state_class
    own_name = f"{entry.translation_key or ''} {entry.original_name or ''}"
    if entry.device_id is None:
        return SensorFacts(
            has_device=False,
            entity_id=entity_id,
            platform=entry.platform,
            unique_id=entry.unique_id,
            own_name=own_name,
            device_class=str(device_class) if device_class else None,
        )
    devices = dr.async_get(hass)
    found = devices.async_get(entry.device_id)
    device_ids = [entry.device_id]
    # A child device (HA 2026.12+) carries no manufacturer or model of its
    # own: read them from its parent.
    parent_id = getattr(found, "parent_device_id", None)
    if parent_id:
        found = devices.async_get(parent_id)
        device_ids.append(parent_id)
    device = found if isinstance(found, dr.DeviceEntry) else None
    if device is not None and (part_of := _same_device(devices, device)):
        device_ids.append(part_of)
    others = [
        other
        for device_id in device_ids
        for other in er.async_entries_for_device(
            entities, device_id, include_disabled_entities=True
        )
        if other.entity_id != entity_id
    ]
    # What the integration calls them, never the entity ids, which users
    # rename (a "hall_radar_battery" beside a PIR isn't a radar).
    siblings = tuple(
        _norm(
            f"{other.unique_id} {other.translation_key or ''}"
            f" {other.original_name or ''}"
        )
        for other in others
    )
    held_sibling = any(
        other.domain == "binary_sensor"
        and (other.device_class or other.original_device_class) in _HELD_CLASSES
        for other in others
    )
    models = tuple(
        m for m in ((device.model, device.model_id) if device is not None else ()) if m
    )
    return SensorFacts(
        has_device=True,
        platform=entry.platform,
        unique_id=entry.unique_id,
        own_name=own_name,
        device_class=str(device_class) if device_class else None,
        manufacturer=(device.manufacturer or "") if device is not None else "",
        models=models,
        siblings=siblings,
        held_sibling=held_sibling,
    )


def sensor_kind(hass: HomeAssistant, entity_id: str) -> tuple[str, str]:
    """A motion sensor's kind and the reason, from Home Assistant's registries."""
    return classify(facts_for(hass, entity_id))
