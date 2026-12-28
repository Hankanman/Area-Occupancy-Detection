"""Finding areas and sensors worth adding, from Home Assistant's areas (#712)."""

from typing import Any
from unittest.mock import patch

from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.config_helpers import iter_area_subentries
from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel.discover import (
    _slug,
    create_area,
    discover,
    guess_purpose,
    ws_area_create,
    ws_discover,
)
from homeassistant.components import websocket_api
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.setup import async_setup_component

from .loaded import load, unload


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
    load(hass, coordinator)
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
    load(hass, coordinator)
    area = ar.async_get(hass).async_create("Pantry")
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


def test_a_child_device_is_in_its_parents_room(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
    area = ar.async_get(hass).async_create("Scullery")
    owner = MockConfigEntry(domain="test")
    owner.add_to_hass(hass)
    devices = dr.async_get(hass)
    parent = devices.async_get_or_create(
        config_entry_id=owner.entry_id, identifiers={("test", "multi")}
    )
    devices.async_update_device(parent.id, area_id=area.id)
    child = devices.async_get_or_create_child(
        config_entry_id=owner.entry_id,
        identifiers={("test", "multi_zone")},
        parent_device_id=parent.id,
    )
    motion = _entity(
        hass, "binary_sensor", "zone_pir", device=child.id, device_class="motion"
    )

    room = next(r for r in discover(hass)["new_areas"] if r["area_id"] == area.id)

    assert room["sensors"]["motion_sensors"] == [motion]


def test_unassigned_sensors_are_matched_to_a_room_by_name(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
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
    load(hass, coordinator)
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
        "custom_components.area_occupancy.panel.discover.iter_area_subentries",
        return_value=both,
    ):
        assert all(a["entity_id"] != sensor for a in discover(hass)["additions"])


def test_a_room_name_only_matches_whole_words(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
    area_id = coordinator.get_area(coordinator.get_area_names()[0]).config.area_id
    ar.async_get(hass).async_update(area_id, name="Den")
    garden = _entity(hass, "binary_sensor", "garden_pir", device_class="motion")
    den = _entity(hass, "binary_sensor", "den_pir", device_class="motion")
    found = {a["entity_id"] for a in discover(hass)["additions"]}
    assert den in found and garden not in found


def test_a_name_with_no_letters_matches_nothing(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
    area_id = coordinator.get_area(coordinator.get_area_names()[0]).config.area_id
    ar.async_get(hass).async_update(area_id, name="書斎")
    sensor = _entity(hass, "binary_sensor", "garage_pir", device_class="motion")
    assert all(a["entity_id"] != sensor for a in discover(hass)["additions"])


def test_every_room_without_a_motion_sensor_is_listed_as_skipped(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
    ar.async_get(hass).async_create("Empty Loft")
    power = ar.async_get(hass).async_create("Plant Room")
    _entity(hass, "sensor", "plant_power", area=power.id, device_class="power")
    assert {"Empty Loft", "Plant Room"} <= set(discover(hass)["skipped"])


def test_create_area_validates_like_the_flow(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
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


async def test_auto_setup_commands_answer_the_page(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """Proposals, adding a room, a refusal, and a retry code while reloading."""
    assert await async_setup_component(hass, "websocket_api", {})
    websocket_api.async_register_command(hass, ws_discover)
    websocket_api.async_register_command(hass, ws_area_create)
    load(hass, coordinator)
    study = ar.async_get(hass).async_create("Study")
    motion = _entity(
        hass, "binary_sensor", "study_pir", area=study.id, device_class="motion"
    )
    client = await hass_ws_client(hass)
    room = {
        "area_id": study.id,
        "purpose": "working",
        "sensors": {"motion_sensors": [motion]},
    }

    async def call(msg_id: int, command: str, **fields: Any) -> dict[str, Any]:
        await client.send_json({"id": msg_id, "type": f"{DOMAIN}/{command}", **fields})
        return await client.receive_json()

    found = (await call(1, "discover"))["result"]
    assert [r["area_id"] for r in found["new_areas"]] == [study.id]

    with patch.object(hass.config_entries, "async_add_subentry") as add:
        assert (await call(2, "area/create", **room))["success"] is True
        assert add.call_args.args[1].unique_id == study.id
        add.reset_mock()
        reply = await call(3, "area/create", **{**room, "area_id": "nowhere"})
        assert reply["error"]["code"] == "invalid_format"
        add.assert_not_called()

    # A room already set up isn't added twice.
    configured = coordinator.get_area(coordinator.get_area_names()[0]).config.area_id
    ar.async_get(hass).async_create("unused")
    with patch(
        "custom_components.area_occupancy.panel.discover.ar.async_get"
    ) as registry:
        registry.return_value.async_get_area.return_value = study
        assert create_area(hass, configured, "social", {}) == {
            "area_id": "area_already_configured"
        }

    unload(hass)
    assert discover(hass) is None
    assert create_area(hass, study.id, "working", {}) == {"area_id": "area_not_found"}
    assert (await call(4, "discover"))["error"]["code"] == "not_loaded"
    reply = await call(5, "area/create", **room)
    assert reply["error"]["code"] == "not_loaded"
