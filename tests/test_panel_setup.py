"""Editing an area's sensors and neighbours from the page (#712)."""

from unittest.mock import patch

from custom_components.area_occupancy.config_helpers import iter_area_subentries
from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel_setup import area_setup, save_area_setup
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er


def _stored(coordinator: AreaOccupancyCoordinator, area_id: str) -> dict:
    entry = coordinator.config_entry
    return next(
        d for _, d in iter_area_subentries(entry) if d.get("area_id") == area_id
    )


def _area_id(coordinator: AreaOccupancyCoordinator) -> str:
    coordinator.hass.data[DOMAIN] = coordinator
    return coordinator.get_area(coordinator.get_area_names()[0]).config.area_id


def _motion(hass: HomeAssistant, name: str) -> str:
    return (
        er.async_get(hass)
        .async_get_or_create(
            "binary_sensor",
            "test",
            name,
            suggested_object_id=name,
            original_device_class="motion",
        )
        .entity_id
    )


def test_setup_lists_the_stored_sensors_and_candidates(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area_id = _area_id(coordinator)
    added = _motion(hass, "spare_motion")
    setup = area_setup(hass, area_id)
    motion = next(f for f in setup["fields"] if f["key"] == "motion_sensors")
    assert motion["selected"] == _stored(coordinator, area_id)["motion_sensors"]
    assert added in motion["candidates"]
    assert area_id not in [n["area_id"] for n in setup["neighbours"]]
    assert area_setup(hass, "nowhere") is None


def test_save_changes_sensors_and_drops_their_coverage(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area_id = _area_id(coordinator)
    added = _motion(hass, "new_motion")
    old = _stored(coordinator, area_id)["motion_sensors"][0]
    with patch(
        "custom_components.area_occupancy.panel_setup.async_write_area_rows"
    ) as write:
        assert not save_area_setup(
            hass, area_id, {"sensors": {"motion_sensors": [old, added]}}
        )
    rows = write.call_args.args[2]
    saved = next(r for r in rows if r.get("area_id") == area_id)
    assert saved["motion_sensors"] == [old, added]


def test_save_applies_the_flows_rules(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area_id = _area_id(coordinator)
    before = dict(_stored(coordinator, area_id))
    assert save_area_setup(hass, area_id, {"sensors": {"motion_sensors": []}}) == {
        "base": "motion_required"
    }
    assert save_area_setup(
        hass, area_id, {"sensors": {"motion_sensors": ["light.not_motion"]}}
    ) == {"motion_sensors": "entity_not_allowed"}
    assert dict(_stored(coordinator, area_id)) == before


def test_save_refuses_a_neighbour_that_is_not_an_area(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area_id = _area_id(coordinator)
    assert save_area_setup(hass, area_id, {"adjacent_areas": ["gone"]}) == {
        "adjacent_areas": "area_not_found"
    }
