"""Finding areas and sensors worth adding, from Home Assistant's areas (#712)."""

from unittest.mock import patch

from custom_components.area_occupancy.config_helpers import iter_area_subentries
from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel_discover import (
    _slug,
    create_area,
    discover,
    guess_purpose,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)


def _entity(
    hass: HomeAssistant,
    domain: str,
    name: str,
    *,
    area: str | None = None,
    device: str | None = None,
    device_class: str | None = None,
) -> str:
    entry = er.async_get(hass).async_get_or_create(
        domain,
        "test",
        name,
        suggested_object_id=name,
        original_device_class=device_class,
        device_id=device,
    )
    if area:
        er.async_get(hass).async_update_entity(entry.entity_id, area_id=area)
    hass.states.async_set(entry.entity_id, "off", {"device_class": device_class})
    return entry.entity_id


def test_purpose_comes_from_the_name() -> None:
    assert guess_purpose("Master Bathroom") == "bathroom"
    assert guess_purpose("Bedroom 2") == "sleeping"
    assert guess_purpose("Upstairs Hall") == "passageway"
    assert guess_purpose("Playroom") == "social"


def test_a_room_with_motion_is_proposed_with_its_sensors(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    study = ar.async_get(hass).async_create("Study")
    other = ar.async_get(hass).async_create("Cellar")
    motion = _entity(
        hass, "binary_sensor", "study_pir", area=study.id, device_class="motion"
    )
    door = _entity(
        hass, "binary_sensor", "study_door", area=study.id, device_class="door"
    )
    _entity(hass, "binary_sensor", "cellar_door", area=other.id, device_class="door")

    found = discover(hass)

    room = next(r for r in found["new_areas"] if r["area_id"] == study.id)
    assert room["purpose"] == "working"
    assert room["sensors"] == {"motion_sensors": [motion], "door_sensors": [door]}
    # A room with nothing that detects people can't be set up.
    assert "Cellar" in found["skipped"]
    assert all(r["area_id"] != other.id for r in found["new_areas"])


def test_a_device_in_the_room_counts(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    area = ar.async_get(hass).async_create("Pantry")
    from pytest_homeassistant.common import MockConfigEntry  # noqa: PLC0415

    entry = MockConfigEntry(domain="test")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("test", "pir")}
    )
    dr.async_get(hass).async_update_device(device.id, area_id=area.id)
    motion = _entity(
        hass, "binary_sensor", "pantry_pir", device=device.id, device_class="motion"
    )
    room = next(r for r in discover(hass)["new_areas"] if r["area_id"] == area.id)
    assert room["sensors"]["motion_sensors"] == [motion]


def test_unassigned_sensors_are_matched_to_a_room_by_name(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    area_id = coordinator.get_area(coordinator.get_area_names()[0]).config.area_id
    name = ar.async_get(hass).async_get_area(area_id).name  # the fixture's room
    loose = _entity(
        hass, "binary_sensor", f"{_slug(name)}_spare_pir", device_class="motion"
    )
    unrelated = _entity(hass, "binary_sensor", "garage_pir", device_class="motion")
    proposals = discover(hass)["additions"]
    assert next(a for a in proposals if a["entity_id"] == loose)["reason"] == "name"
    assert all(a["entity_id"] != unrelated for a in proposals)


def test_a_name_two_rooms_share_matches_nothing(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    area_id = coordinator.get_area(coordinator.get_area_names()[0]).config.area_id
    name = ar.async_get(hass).async_get_area(area_id).name
    sensor = _entity(
        hass, "binary_sensor", f"{_slug(name)}_spare_pir", device_class="motion"
    )
    # Home Assistant allows "Testing" and "Testing-": both reduce to one word.
    twin = ar.async_get(hass).async_create(f"{name}-")
    rows = iter_area_subentries(coordinator.config_entry)
    both = [*rows, ("twin", {**rows[0][1], "area_id": twin.id})]
    with patch(
        "custom_components.area_occupancy.panel_discover.iter_area_subentries",
        return_value=both,
    ):
        assert all(a["entity_id"] != sensor for a in discover(hass)["additions"])


def test_a_room_name_only_matches_whole_words(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    area_id = coordinator.get_area(coordinator.get_area_names()[0]).config.area_id
    ar.async_get(hass).async_update(area_id, name="Den")
    garden = _entity(hass, "binary_sensor", "garden_pir", device_class="motion")
    den = _entity(hass, "binary_sensor", "den_pir", device_class="motion")
    found = {a["entity_id"] for a in discover(hass)["additions"]}
    assert den in found and garden not in found


def test_a_name_with_no_letters_matches_nothing(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    area_id = coordinator.get_area(coordinator.get_area_names()[0]).config.area_id
    ar.async_get(hass).async_update(area_id, name="書斎")
    sensor = _entity(hass, "binary_sensor", "garage_pir", device_class="motion")
    assert all(a["entity_id"] != sensor for a in discover(hass)["additions"])


def test_every_room_without_a_motion_sensor_is_listed_as_skipped(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    ar.async_get(hass).async_create("Empty Loft")
    power = ar.async_get(hass).async_create("Plant Room")
    _entity(hass, "sensor", "plant_power", area=power.id, device_class="power")
    assert {"Empty Loft", "Plant Room"} <= set(discover(hass)["skipped"])


def test_create_area_validates_like_the_flow(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    hass.data[DOMAIN] = coordinator
    study = ar.async_get(hass).async_create("Study")
    motion = _entity(
        hass, "binary_sensor", "study_pir", area=study.id, device_class="motion"
    )
    assert create_area(hass, "nowhere", "social", {"motion_sensors": [motion]}) == {
        "area_id": "area_not_found"
    }
    assert create_area(hass, study.id, "working", {"motion_sensors": []}) == {
        "base": "motion_required"
    }
    assert create_area(hass, study.id, "working", {"motion_sensors": ["light.x"]}) == {
        "motion_sensors": "entity_not_allowed"
    }
    with patch.object(hass.config_entries, "async_add_subentry") as add:
        assert not create_area(hass, study.id, "working", {"motion_sensors": [motion]})
    subentry = add.call_args.args[1]
    assert subentry.title == "Study" and subentry.unique_id == study.id
    assert subentry.data["motion_sensors"] == [motion]
    assert subentry.data["closed_door_hold"] is False
