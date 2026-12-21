# Finding AOD's Entities for an Area

For cards, floor plans and other integrations that want to show AOD's results for a room. Entity ids can be renamed by the user, so don't build them from the area's name. Look them up through the area's device.

## The device

Each configured area has one device, identified by:

```
("area_occupancy", <Home Assistant area_id>)
```

Two other kinds of device aggregate several areas and stand for no single one:

| Device | Identifier |
| --- | --- |
| All Areas | `("area_occupancy", "all_areas")` |
| A floor | `("area_occupancy", "floor_<floor_id>")` |

!!! note
    Find the device by its identifier, not by the Home Assistant area it is in. AOD puts an area's device in its area once, when the device has none, and the user may move or clear it afterwards. All Areas and floor devices are never put in an area by AOD.

## The entities

On that device, match entities on their domain and translation key, with the platform `area_occupancy`:

| Domain | Translation key | What it is | When it exists |
| --- | --- | --- | --- |
| `binary_sensor` | `occupancy_status` | Occupied or clear | Every area, All Areas and floors |
| `sensor` | `occupancy_probability` | Probability, in % | Every area, All Areas and floors |
| `sensor` | `detected_activity` | The detected activity | Areas only |
| `binary_sensor` | `sleeping` | Whether someone is asleep there | Only areas with people assigned |

Any of them can be missing or disabled, so handle that.

## In Python

```python
from homeassistant.helpers import device_registry as dr, entity_registry as er

entries = hass.config_entries.async_entries("area_occupancy")
device = entries and dr.async_get(hass).async_get_device_by_identifier(
    ("area_occupancy", area_id), entries[0].entry_id
)
found = {
    (entry.domain, entry.translation_key): entry.entity_id
    for entry in (
        er.async_entries_for_device(er.async_get(hass), device.id) if device else []
    )
    if entry.platform == "area_occupancy"
}
probability = found.get(("sensor", "occupancy_probability"))
```

`async_entries_for_device` leaves out disabled entities.

## Over the WebSocket API

`config/device_registry/list` gives each device's `id` and `identifiers`. `config/entity_registry/list` gives each entity's `entity_id`, `device_id`, `platform` and `translation_key`.
