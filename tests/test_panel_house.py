"""Editing people and home settings from the page (#712)."""

from typing import Any
from unittest.mock import patch

from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel.house import (
    house_setup,
    save_house_setup,
    ws_house,
    ws_house_save,
)
from homeassistant.components import websocket_api
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.setup import async_setup_component

from .loaded import load, unload
from .test_data_bermuda import add_device

PERSON = {
    "person_entity": "person.sam",
    "sleep_sensors": ["binary_sensor.sam_asleep"],
    "sleep_area_id": "bedroom",
    "confidence_threshold": 75,
    "device_tracker": "",
}


def _save(hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, options, changes):
    load(hass, coordinator)
    coordinator.config_entry.options = options
    with (
        patch.object(hass.config_entries, "async_update_entry") as update,
        patch.object(hass.config_entries, "async_schedule_reload") as reload,
    ):
        error = save_house_setup(hass, changes)
    saved = update.call_args.kwargs["options"] if update.called else None
    return error, saved, reload.called


def test_settings_change_only_what_was_sent(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    options = {"away_mode_entity": "input_boolean.away", "health_enabled": False}
    error, saved, reloaded = _save(
        hass, coordinator, options, {"sleep_start": "22:30:00"}
    )
    assert error is None and not reloaded
    assert saved == {**options, "sleep_start": "22:30:00"}
    _, saved, _ = _save(hass, coordinator, options, {"away_mode_entity": ""})
    assert saved == {"health_enabled": False}
    assert house_setup(hass) is not None


def test_people_are_validated_and_untouched_ones_kept(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    # Saved before sensors were a list: must survive an unrelated edit as is.
    old = {
        "person_entity": "person.alex",
        "sleep_confidence_sensor": "sensor.alex_sleep",
        "sleep_area_id": "bedroom",
    }
    shown = {
        "person_entity": "person.alex",
        "sleep_sensors": ["sensor.alex_sleep"],
        "sleep_area_id": "bedroom",
        "confidence_threshold": 75,
        "device_tracker": "",
    }
    error, saved, reloaded = _save(
        hass, coordinator, {"people": [old]}, {"people": [shown, PERSON]}
    )
    assert error is None and reloaded
    assert saved["people"][0] == old
    assert saved["people"][1]["person_entity"] == "person.sam"

    # Someone with no sleep sensor can be added too (#1253).
    error, saved, _ = _save(
        hass, coordinator, {}, {"people": [{**PERSON, "sleep_sensors": []}]}
    )
    assert error is None and saved["people"][0]["sleep_sensors"] == []

    for bad, key in (
        ([PERSON, PERSON], "person_already_configured"),
        ([{**PERSON, "sleep_area_id": ""}], "sleep_area_required"),
    ):
        error, saved, _ = _save(hass, coordinator, {}, {"people": bad})
        assert error == key and saved is None


def test_carried_devices_are_listed_saved_and_kept_while_missing(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone")
    # Gone from Bermuda but still in the registry, and gone altogether.
    old = MockConfigEntry(domain="bermuda")
    old.add_to_hass(hass)
    spare = dr.async_get(hass).async_get_or_create(
        config_entry_id=old.entry_id,
        identifiers={("bermuda", "bb")},
        name="Spare tag",
    )
    # Removed from Bermuda's list: kept in the registries, without a state.
    removed, sensor, _ = add_device(hass, "cc", "Old watch")
    hass.states.async_remove(sensor)
    load(hass, coordinator)
    coordinator.config_entry.options = {"carried_devices": [spare.id, "gone"]}
    setup = house_setup(hass)
    assert setup is not None
    assert setup["carried_devices"] == [spare.id, "gone"]
    assert [(d["name"], d["area_id"], d["status"]) for d in setup["devices"]] == [
        ("Phone", "kitchen", "present"),
        ("Spare tag", "", "missing"),
        ("", "", "missing"),
    ]
    coordinator.config_entry.options = {"carried_devices": [removed.id]}
    setup = house_setup(hass)
    assert setup is not None
    assert [(d["name"], d["status"]) for d in setup["devices"]] == [
        ("Old watch", "missing"),
        ("Phone", "present"),
    ]

    error, saved, reloaded = _save(
        hass,
        coordinator,
        {"carried_devices": ["gone"], "health_enabled": False},
        {"carried_devices": ["gone", phone.id, phone.id]},
    )
    # The platforms add and remove the Carried devices sensors.
    assert error is None and reloaded
    assert saved == {"carried_devices": ["gone", phone.id], "health_enabled": False}

    # The same ticks in another order: nothing to reload for.
    _, _, reloaded = _save(
        hass,
        coordinator,
        {"carried_devices": ["gone", phone.id]},
        {"carried_devices": [phone.id, "gone"]},
    )
    assert not reloaded

    # A save that says nothing about them leaves them alone.
    _, saved, _ = _save(
        hass,
        coordinator,
        {"carried_devices": ["gone"]},
        {"sleep_start": "22:00:00"},
    )
    assert saved is not None and saved["carried_devices"] == ["gone"]


async def test_carried_devices_command_is_strict_and_for_admins(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_admin_user: Any,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    websocket_api.async_register_command(hass, ws_house_save)
    load(hass, coordinator)
    client = await hass_ws_client(hass)
    with patch.object(hass.config_entries, "async_update_entry") as update:
        refused = ("abc", [1], [""], ["a b"], [["a"]], ["a" * 65], ["a"] * 201)
        for msg_id, bad in enumerate(refused, start=1):
            await client.send_json(
                {"id": msg_id, "type": f"{DOMAIN}/house/save", "carried_devices": bad}
            )
            assert (await client.receive_json())["error"]["code"] == "invalid_format"
        hass_admin_user.groups = []
        await client.send_json(
            {"id": 20, "type": f"{DOMAIN}/house/save", "carried_devices": []}
        )
        assert (await client.receive_json())["error"]["code"] == "unauthorized"
    assert not update.called


async def test_house_commands_answer_the_page(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """The sheet's data, a save, and errors in words the reader can act on."""
    assert await async_setup_component(hass, "websocket_api", {})
    websocket_api.async_register_command(hass, ws_house)
    websocket_api.async_register_command(hass, ws_house_save)
    load(hass, coordinator)
    coordinator.config_entry.options = {}
    client = await hass_ws_client(hass)

    async def call(msg_id: int, command: str, **fields: Any) -> dict[str, Any]:
        await client.send_json({"id": msg_id, "type": f"{DOMAIN}/{command}", **fields})
        return await client.receive_json()

    assert (await call(1, "house"))["result"]["people"] == []
    with patch.object(hass.config_entries, "async_update_entry") as update:
        reply = await call(2, "house/save", sleep_start="22:30:00")
        assert reply["success"] is True
        assert update.call_args.kwargs["options"] == {"sleep_start": "22:30:00"}
        update.reset_mock()

        reply = await call(3, "house/save", sleep_start="bedtime")
        assert reply["error"] == {
            "code": "invalid_format",
            "message": "Check the sleep times and the away mode entity.",
        }
        reply = await call(4, "house/save", people=[PERSON, PERSON])
        assert reply["error"]["code"] == "invalid_format"
        # The options flow's own sentence, not its key.
        assert " " in reply["error"]["message"]
        update.assert_not_called()

    unload(hass)
    assert house_setup(hass) is None
    assert (await call(5, "house"))["error"]["code"] == "not_loaded"


async def test_a_save_during_a_reload_says_to_try_again(
    hass: HomeAssistant, hass_ws_client: Any
) -> None:
    """The page waits on this code; any other is shown as a failure (#1186)."""
    assert await async_setup_component(hass, "websocket_api", {})
    websocket_api.async_register_command(hass, ws_house_save)
    unload(hass)
    client = await hass_ws_client(hass)
    await client.send_json({"id": 1, "type": f"{DOMAIN}/house/save", "people": []})
    assert (await client.receive_json())["error"]["code"] == "not_loaded"


def test_the_whole_home_model_is_a_switch(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """Off unless turned on, and changed without a reload (#1235)."""
    error, saved, reloaded = _save(hass, coordinator, {}, {"whole_home_model": True})
    assert error is None and not reloaded
    assert saved == {"whole_home_model": True}
    setup = house_setup(hass)
    assert setup is not None
    assert setup["whole_home_model"] is False
    coordinator.config_entry.options = saved
    setup = house_setup(hass)
    assert setup is not None
    assert setup["whole_home_model"] is True
