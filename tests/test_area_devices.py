"""Area devices go in their Home Assistant area, once (#966).

Also what that must not break: AOD reads sensors by area, and area-wide
actions reach an area's devices.
"""

from __future__ import annotations

from typing import Any

import pytest
from pytest_homeassistant.common import MockConfigEntry, MockEntityPlatform

from custom_components.area_occupancy import binary_sensor, number, sensor
from custom_components.area_occupancy.area_devices import async_place_area_devices
from custom_components.area_occupancy.const import (
    ALL_AREAS_IDENTIFIER,
    CONF_AREA_ID,
    CONF_CARRIED_DEVICES,
    CONF_CLOSED_DOOR_HOLD,
    CONF_DOOR_SENSORS,
    CONF_MOTION_SENSORS,
    CONF_PEOPLE,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSORS,
    CONF_PURPOSE,
    CONF_VERSION,
    CONF_VERSION_MINOR,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.flow.choices import get_include_entities
from custom_components.area_occupancy.panel.discover import discover
from custom_components.area_occupancy.panel.setup import field_candidates
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
    floor_registry as fr,
)
from homeassistant.helpers.target import (
    TargetSelection,
    async_extract_referenced_entity_ids,
)

from .loaded import load


@pytest.fixture
def floor_id(hass: HomeAssistant, setup_area_registry: dict[str, str]) -> str:
    """A floor holding both rooms, so there is a floor device too."""
    floor = fr.async_get(hass).async_create("Ground")
    for name in ("Living Room", "Kitchen"):
        ar.async_get(hass).async_update(
            setup_area_registry[name], floor_id=floor.floor_id
        )
    return floor.floor_id


@pytest.fixture
def entry(
    hass: HomeAssistant, setup_area_registry: dict[str, str], floor_id: str
) -> MockConfigEntry:
    """Two rooms with every kind of entity AOD makes, sleep and hold included."""
    living = setup_area_registry["Living Room"]
    mock_entry = MockConfigEntry(
        domain=DOMAIN,
        title="Area Occupancy Detection",
        entry_id="device_area_entry",
        version=CONF_VERSION,
        minor_version=CONF_VERSION_MINOR,
        data={},
        options={
            CONF_CARRIED_DEVICES: ["phone"],
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.alex",
                    CONF_PERSON_SLEEP_SENSORS: ["sensor.alex_sleep_confidence"],
                    CONF_PERSON_SLEEP_AREA: living,
                }
            ],
        },
        subentries_data=[
            ConfigSubentryData(
                data={
                    CONF_AREA_ID: setup_area_registry[name],
                    CONF_PURPOSE: "social",
                    CONF_MOTION_SENSORS: [f"binary_sensor.{key}_motion"],
                    CONF_DOOR_SENSORS: [f"binary_sensor.{key}_door"],
                    CONF_CLOSED_DOOR_HOLD: True,
                },
                subentry_type=SUBENTRY_TYPE_AREA,
                title=name,
                unique_id=setup_area_registry[name],
            )
            for name, key in (("Living Room", "living"), ("Kitchen", "kitchen"))
        ],
    )
    mock_entry.add_to_hass(hass)
    return mock_entry


async def _add_platforms(
    hass: HomeAssistant, entry: MockConfigEntry, *modules: Any
) -> None:
    for module in modules:
        platform = MockEntityPlatform(
            hass,
            domain=module.__name__.rsplit(".", 1)[1],
            platform_name=DOMAIN,
            platform=module,
        )
        await platform.platform_data.async_load_translations()
        assert await platform.async_setup_entry(entry)
    await hass.async_block_till_done()


async def _start(
    hass: HomeAssistant, entry: MockConfigEntry
) -> AreaOccupancyCoordinator:
    coordinator = AreaOccupancyCoordinator(hass, entry)
    await coordinator.setup()
    entry.runtime_data = coordinator
    load(hass, coordinator)
    return coordinator


@pytest.fixture
async def running(
    hass: HomeAssistant, entry: MockConfigEntry
) -> AreaOccupancyCoordinator:
    """The integration's real entities and devices, before any placing."""
    coordinator = await _start(hass, entry)
    await _add_platforms(hass, entry, binary_sensor, number, sensor)
    return coordinator


def _device(hass: HomeAssistant, entry: MockConfigEntry, key: str) -> Any:
    return dr.async_get(hass).async_get_device_by_identifier(
        (DOMAIN, key), entry.entry_id
    )


def _own_entities(hass: HomeAssistant) -> list[er.RegistryEntry]:
    return [e for e in er.async_get(hass).entities.values() if e.platform == DOMAIN]


async def test_area_devices_are_placed_and_aggregates_are_not(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
    floor_id: str,
) -> None:
    """Each room's device gets its area; All Areas and the floor get none."""
    kitchen = setup_area_registry["Kitchen"]
    assert _device(hass, entry, kitchen).area_id is None

    await async_place_area_devices(hass, entry, running)

    for area_id in (kitchen, setup_area_registry["Living Room"]):
        assert _device(hass, entry, area_id).area_id == area_id
    assert _device(hass, entry, ALL_AREAS_IDENTIFIER).area_id is None
    assert _device(hass, entry, f"floor_{floor_id}").area_id is None
    # Placed after the entities, so no id says the room twice.
    ids = {e.entity_id for e in _own_entities(hass)}
    assert "sensor.kitchen_occupancy_probability" in ids
    assert not [i for i in ids if "kitchen_kitchen" in i]


async def test_a_users_area_is_kept(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
) -> None:
    """A device the user put elsewhere stays there, now and later."""
    kitchen, living = (setup_area_registry[n] for n in ("Kitchen", "Living Room"))
    device = _device(hass, entry, kitchen)
    dr.async_get(hass).async_update_device(device.id, area_id=living)

    await async_place_area_devices(hass, entry, running)
    assert _device(hass, entry, kitchen).area_id == living

    # Cleared afterwards: it had its area once, so it stays cleared.
    dr.async_get(hass).async_update_device(device.id, area_id=None)
    await async_place_area_devices(hass, entry, running)
    assert _device(hass, entry, kitchen).area_id is None


async def test_a_cleared_area_is_not_given_again(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
    hass_storage: dict[str, Any],
) -> None:
    """The next start leaves a device the user took out of its area."""
    kitchen = setup_area_registry["Kitchen"]
    await async_place_area_devices(hass, entry, running)
    device = _device(hass, entry, kitchen)
    assert (
        device.id
        in hass_storage[f"{DOMAIN}.device_areas.{entry.entry_id}"]["data"]["devices"]
    )
    dr.async_get(hass).async_update_device(device.id, area_id=None)

    await async_place_area_devices(hass, entry, running)

    assert _device(hass, entry, kitchen).area_id is None


async def test_deleted_ha_area_does_nothing(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
) -> None:
    """No area is made or assigned for one Home Assistant no longer has."""
    kitchen = setup_area_registry["Kitchen"]
    registry = ar.async_get(hass)
    registry.async_delete(kitchen)
    count = len(list(registry.async_list_areas()))

    await async_place_area_devices(hass, entry, running)

    assert _device(hass, entry, kitchen).area_id is None
    assert len(list(registry.async_list_areas())) == count


async def test_a_recreated_ha_area_gets_its_device_back(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
) -> None:
    """Deleted and made again under the same id before AOD reloads."""
    kitchen = setup_area_registry["Kitchen"]
    await async_place_area_devices(hass, entry, running)
    registry = ar.async_get(hass)
    registry.async_delete(kitchen)
    assert _device(hass, entry, kitchen).area_id is None
    assert registry.async_create("Kitchen").id == kitchen

    await async_place_area_devices(hass, entry, running)

    assert _device(hass, entry, kitchen).area_id == kitchen


@pytest.mark.parametrize("missing", [sensor, binary_sensor])
async def test_a_device_waits_for_its_main_entities(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    setup_area_registry: dict[str, str],
    hass_storage: dict[str, Any],
    missing: Any,
) -> None:
    """A platform that failed on the first setup doesn't get doubled ids."""
    kitchen = setup_area_registry["Kitchen"]
    coordinator = await _start(hass, entry)
    others = [m for m in (binary_sensor, number, sensor) if m is not missing]
    await _add_platforms(hass, entry, *others)

    await async_place_area_devices(hass, entry, coordinator)

    assert _device(hass, entry, kitchen).area_id is None
    assert f"{DOMAIN}.device_areas.{entry.entry_id}" not in hass_storage

    await _add_platforms(hass, entry, missing)
    await async_place_area_devices(hass, entry, coordinator)

    assert _device(hass, entry, kitchen).area_id == kitchen
    ids = {e.entity_id for e in _own_entities(hass)}
    assert {
        "binary_sensor.kitchen_occupancy_status",
        "sensor.kitchen_occupancy_probability",
    } <= ids


async def test_disabled_main_entities_still_count(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
) -> None:
    """A user who disabled them still gets the device placed."""
    registry = er.async_get(hass)
    for found in _own_entities(hass):
        registry.async_update_entity(
            found.entity_id, disabled_by=er.RegistryEntryDisabler.USER
        )

    await async_place_area_devices(hass, entry, running)

    kitchen = setup_area_registry["Kitchen"]
    assert _device(hass, entry, kitchen).area_id == kitchen


@pytest.mark.parametrize(
    "stored",
    [{"foo": 1}, {"device_ids": None}, {"devices": None}, ["x"], []],
)
async def test_a_store_of_the_wrong_shape_is_replaced(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
    hass_storage: dict[str, Any],
    stored: Any,
) -> None:
    """Read as empty and written over, rather than raising on every start."""
    key = f"{DOMAIN}.device_areas.{entry.entry_id}"
    hass_storage[key] = {"version": 1, "minor_version": 1, "key": key, "data": stored}

    await async_place_area_devices(hass, entry, running)

    kitchen = setup_area_registry["Kitchen"]
    assert _device(hass, entry, kitchen).area_id == kitchen
    assert _device(hass, entry, kitchen).id in hass_storage[key]["data"]["devices"]


async def test_nothing_to_place_is_left_alone(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
    hass_storage: dict[str, Any],
) -> None:
    """An area with no Home Assistant area, or no device yet, is skipped."""
    kitchen = setup_area_registry["Kitchen"]
    dr.async_get(hass).async_remove_device(_device(hass, entry, kitchen).id)
    running.areas["Living Room"].config.area_id = None

    await async_place_area_devices(hass, entry, running)

    assert f"{DOMAIN}.device_areas.{entry.entry_id}" not in hass_storage
    living = setup_area_registry["Living Room"]
    assert _device(hass, entry, living).area_id is None


async def test_a_removed_devices_mark_is_dropped(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
    hass_storage: dict[str, Any],
) -> None:
    """Removing an area forgets its device, so the Store doesn't grow."""
    await async_place_area_devices(hass, entry, running)
    device = _device(hass, entry, setup_area_registry["Kitchen"])
    dr.async_get(hass).async_remove_device(device.id)

    await async_place_area_devices(hass, entry, running)

    stored = hass_storage[f"{DOMAIN}.device_areas.{entry.entry_id}"]["data"]
    assert device.id not in stored["devices"]
    assert len(stored["devices"]) == 1


async def test_unique_ids_are_a_promise(
    hass: HomeAssistant,
    setup_area_registry: dict[str, str],
    floor_id: str,
    running: AreaOccupancyCoordinator,
) -> None:
    """Every entity's unique id, written out (#923).

    Other integrations store these, and Home Assistant hangs a user's entity
    settings and history on them. docs/docs/technical/for-integrations.md
    promises they never change, so don't edit a line here to make this pass.
    They're built from the NAME_* constants: rewording one changes an id. A new
    entity adds a line.
    """
    zone = {
        "binary_sensor": {"occupancy_status"},
        "sensor": {
            "decay_status",
            "environmental_confidence",
            "occupancy_probability",
            "presence_confidence",
            "prior_probability",
        },
    }
    room = {
        "binary_sensor": {"carried_devices", "occupancy_status", "wasp_in_box"},
        "number": {"occupancy_threshold"},
        "sensor": zone["sensor"]
        | {
            "accuracy",
            "activity_confidence",
            "detected_activity",
            "evidence",
            "occupancy_forecast",
            "sensor_health",
        },
    }
    living, kitchen = (setup_area_registry[n] for n in ("Living Room", "Kitchen"))
    expected = {
        (domain, f"device_area_entry_{key}_{suffix}")
        for key, made in (
            (living, room),
            (kitchen, room),
            ("all_areas", zone),
            (f"floor_{floor_id}", zone),
        )
        for domain, suffixes in made.items()
        for suffix in suffixes
    } | {("binary_sensor", f"device_area_entry_{living}_sleeping")}

    assert {(e.domain, e.unique_id) for e in _own_entities(hass)} == expected


async def test_own_entities_are_never_offered_as_inputs(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
) -> None:
    """With AOD's devices in the rooms, no picker or proposal offers them."""
    await async_place_area_devices(hass, entry, running)
    own = {e.entity_id for e in _own_entities(hass)}
    keys = {e.translation_key for e in _own_entities(hass)}
    made = {"carried_devices", "occupancy_status", "sleeping", "wasp_in_box"}
    assert made | {"threshold"} <= keys

    offered = {i for found in get_include_entities(hass).values() for i in found}
    offered |= {i for found in field_candidates(hass).values() for i in found}
    assert not own & offered

    # Discovery, for a configured room and then for one not yet set up.
    proposals = discover(hass)
    assert proposals is not None
    assert not own & {a["entity_id"] for a in proposals["additions"]}
    hass.config_entries.async_remove_subentry(
        entry,
        next(k for k, s in entry.subentries.items() if s.title == "Kitchen"),
    )
    proposals = discover(hass)
    assert proposals is not None
    assert not proposals["new_areas"], "AOD's own occupancy sensor proposed a room"
    assert not own & {a["entity_id"] for a in proposals["additions"]}


async def test_an_area_wide_action_reaches_nothing_controllable(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    setup_area_registry: dict[str, str],
) -> None:
    """Acting on a room touches only read-only AOD entities.

    The threshold number is the one entity that can be set; Home Assistant
    leaves config entities out of area targets.
    """
    await async_place_area_devices(hass, entry, running)

    selected = async_extract_referenced_entity_ids(
        hass, TargetSelection({"area_id": setup_area_registry["Kitchen"]})
    )

    reached = selected.referenced | selected.indirectly_referenced
    assert "binary_sensor.kitchen_occupancy_status" in reached
    assert {i.split(".")[0] for i in reached} <= {"binary_sensor", "sensor"}


@pytest.mark.parametrize(
    ("main", "forecast"),
    [
        pytest.param(
            "kitchen_occupancy_probability",
            "sensor.kitchen_occupancy_forecast",
            id="as the others",
        ),
        pytest.param(
            "kitchen_kitchen_occupancy_probability",
            "sensor.kitchen_kitchen_occupancy_forecast",
            id="the others repeat the room",
        ),
        pytest.param(
            "cooking_chance",
            "sensor.kitchen_kitchen_occupancy_forecast",
            id="the user's own id",
        ),
    ],
)
async def test_a_later_entity_is_named_as_the_others(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    running: AreaOccupancyCoordinator,
    main: str,
    forecast: str,
) -> None:
    """The forecast sensor comes to a home whose devices are placed (#1065)."""
    registry = er.async_get(hass)
    await async_place_area_devices(hass, entry, running)
    late = registry.async_get("sensor.kitchen_occupancy_forecast")
    assert late is not None
    if main != "kitchen_occupancy_probability":
        _ = registry.async_update_entity(
            "sensor.kitchen_occupancy_probability", new_entity_id=f"sensor.{main}"
        )
    registry.async_remove(late.entity_id)
    # As in a home that never had it: a removed entity gets its old id back.
    registry.deleted_entities.clear()
    others = {e.entity_id for e in _own_entities(hass)}

    await _add_platforms(hass, entry, sensor)

    assert registry.async_get_entity_id("sensor", DOMAIN, late.unique_id) == forecast
    assert {e.entity_id for e in _own_entities(hass)} == others | {forecast}
