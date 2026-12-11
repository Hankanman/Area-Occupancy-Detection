"""Editing people and home settings from the page (#712)."""

from unittest.mock import patch

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel_house import house_setup, save_house_setup
from homeassistant.core import HomeAssistant

PERSON = {
    "person_entity": "person.sam",
    "sleep_sensors": ["binary_sensor.sam_asleep"],
    "sleep_area_id": "bedroom",
    "confidence_threshold": 75,
    "device_tracker": "",
}


def _save(hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, options, changes):
    hass.data[DOMAIN] = coordinator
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

    for bad, key in (
        ([PERSON, PERSON], "person_already_configured"),
        ([{**PERSON, "sleep_sensors": []}], "sleep_sensor_required"),
    ):
        error, saved, _ = _save(hass, coordinator, {}, {"people": bad})
        assert error == key and saved is None
