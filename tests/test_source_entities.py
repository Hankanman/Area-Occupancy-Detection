"""Following the sensors an entry reads: their changes and their renames."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er

DOOR = "binary_sensor.door_sensor"


def _set_up(coordinator: AreaOccupancyCoordinator) -> Any:
    """As after a finished set-up, when changes start to refresh."""
    return patch.object(
        type(coordinator),
        "setup_complete",
        new_callable=PropertyMock,
        return_value=True,
    )


@pytest.mark.parametrize("hold", [True, False])
async def test_a_door_going_unreadable_matters_only_to_wasp_in_box(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, hold: bool
) -> None:
    """The door's evidence doesn't change, but the hold has to hear of it."""
    area = next(iter(coordinator.areas.values()))
    hass.states.async_set(DOOR, "off")
    with (
        _set_up(coordinator),
        patch.object(area.config, "closed_door_hold", hold),
        patch.object(
            type(coordinator.integration_config),
            "health_enabled",
            new_callable=PropertyMock,
            return_value=False,
        ),
        patch.object(
            area.entities.get_entity(DOOR), "has_new_evidence", return_value=False
        ),
        patch.object(coordinator, "async_refresh", AsyncMock()) as refresh,
    ):
        await coordinator.source_entities.async_track([DOOR])
        hass.states.async_set(DOOR, "unavailable")
        await hass.async_block_till_done()
    coordinator.source_entities.stop()

    assert refresh.await_count == int(hold)


@pytest.mark.parametrize(
    ("states", "refreshes"),
    [
        (("on", "unknown"), 1),
        (("on", "off"), 1),
        (("off", "unknown"), 0),
        (("on", "unknown", "off"), 1),
        (("on", "unknown", "on"), 2),
    ],
)
async def test_the_sleep_sensor_going_unknown_refreshes_as_off_does(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    states: tuple[str, ...],
    refreshes: int,
) -> None:
    """With decay off nothing else would let go of the room (#1157)."""
    sleeping = "binary_sensor.room_sleeping"
    area = next(iter(coordinator.areas.values()))
    area.sleep_entity_id = sleeping
    hass.states.async_set(sleeping, states[0])
    area.entities.register_entity(sleeping, "sleep")
    area.entities.get_entity(sleeping).has_new_evidence()
    with (
        _set_up(coordinator),
        patch.object(coordinator, "async_refresh", AsyncMock()) as refresh,
    ):
        await coordinator.source_entities.async_track([sleeping])
        for state in states[1:]:
            hass.states.async_set(sleeping, state)
            await hass.async_block_till_done()
    coordinator.source_entities.stop()

    assert refresh.await_count == refreshes


async def test_a_change_during_shutdown_is_ignored(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """An update racing the final save would come after it (#881)."""
    area = next(iter(coordinator.areas.values()))
    hass.states.async_set(DOOR, "off")
    with (
        _set_up(coordinator),
        patch.object(
            area.entities.get_entity(DOOR), "has_new_evidence", return_value=True
        ) as evidence,
        patch.object(coordinator, "async_refresh", AsyncMock()) as refresh,
    ):
        await coordinator.source_entities.async_track([DOOR])
        with patch.object(
            type(coordinator),
            "stop_requested",
            new_callable=PropertyMock,
            return_value=True,
        ):
            hass.states.async_set(DOOR, "on")
            await hass.async_block_till_done()
    coordinator.source_entities.stop()

    evidence.assert_not_called()
    refresh.assert_not_awaited()


async def test_a_registry_rename_is_followed_into_the_config(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """The area reads the new id, and so does everything the entry stores."""
    registry = er.async_get(hass)
    old = registry.async_get_or_create(
        "binary_sensor", "test", "hall_pir", suggested_object_id="hall_pir"
    ).entity_id
    area = next(iter(coordinator.areas.values()))
    area.entities.register_entity(old, "motion")
    entry = coordinator.config_entry
    entry.options = {"watched": [old, "binary_sensor.other"]}

    with (
        patch.object(hass.config_entries, "async_update_subentry"),
        patch.object(hass.config_entries, "async_update_entry") as update,
        patch.object(coordinator, "async_save_stores", AsyncMock()) as save,
    ):
        await coordinator.source_entities.async_track([old])
        registry.async_update_entity(old, new_entity_id="binary_sensor.landing_pir")
        await hass.async_block_till_done()
    coordinator.source_entities.stop()

    assert "binary_sensor.landing_pir" in area.entities.entity_ids
    assert old not in area.entities.entity_ids
    assert update.call_args.kwargs["options"] == {
        "watched": ["binary_sensor.landing_pir", "binary_sensor.other"]
    }
    save.assert_awaited_once()


async def test_aods_own_sensors_follow_their_own_renames(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """The sleep sensor is renamed by its entity, not as a source."""
    registry = er.async_get(hass)
    old = registry.async_get_or_create("binary_sensor", DOMAIN, "sleep").entity_id
    with patch.object(
        coordinator.source_entities, "async_rename", AsyncMock()
    ) as rename:
        await coordinator.source_entities.async_track([old])
        registry.async_update_entity(old, new_entity_id="binary_sensor.asleep")
        await hass.async_block_till_done()
    coordinator.source_entities.stop()

    rename.assert_not_awaited()


@pytest.mark.parametrize("error", [HomeAssistantError, OSError])
async def test_statistics_that_cant_move_dont_stop_the_rename(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    caplog: pytest.LogCaptureFixture,
    error: type[Exception],
) -> None:
    """The sensor is renamed, the config rewritten and the Stores saved."""
    area = next(iter(coordinator.areas.values()))
    old: Any = next(iter(area.entities.entity_ids))
    with (
        patch.object(
            coordinator.sensor_statistics,
            "async_rename_entity",
            AsyncMock(side_effect=error("busy")),
        ),
        patch.object(coordinator.source_entities, "rewrite_config") as rewrite,
        patch.object(coordinator, "async_save_stores", AsyncMock()) as save,
    ):
        await coordinator.source_entities.async_rename(old, "binary_sensor.renamed")

    assert f"Could not move the statistics of {old}" in caplog.text
    assert "binary_sensor.renamed" in area.entities.entity_ids
    rewrite.assert_called_once_with(old, "binary_sensor.renamed")
    save.assert_awaited_once()


@pytest.mark.parametrize("held", [True, False])
async def test_a_press_in_a_room_held_occupied_is_ignored(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, held: bool
) -> None:
    """A room tracker holds a room on well below its threshold (#1208)."""
    area = next(iter(coordinator.areas.values()))
    button = "input_button.exit"
    entity = Mock()
    entity.type.input_type = InputType.BUTTON
    entity.has_new_evidence.return_value = False
    trackers = coordinator.room_trackers
    trackers.latch[area.area_name] = held
    with (
        _set_up(coordinator),
        patch.object(area.entities, "get_entity", return_value=entity),
        patch.object(
            type(coordinator.integration_config),
            "health_enabled",
            new_callable=PropertyMock,
            return_value=False,
        ),
        patch.object(area, "probability", return_value=0.2),
        patch.object(area, "room_tracker", return_value=Mock()),
        patch.object(trackers, "on_threshold", return_value=0.5),
        patch.object(trackers, "clear_threshold", return_value=0.03),
    ):
        await coordinator.source_entities.async_track([button])
        hass.states.async_set(button, "2026-01-01T00:00:00+00:00")
        await hass.async_block_till_done()
    coordinator.source_entities.stop()

    entity.has_new_evidence.assert_called_once_with(not held)
