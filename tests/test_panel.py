"""Tests for the Occupancy page: its registration and its data (#712)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel import (
    PANEL_COMPONENT,
    PANEL_TITLE,
    PANEL_URL_PATH,
    area_overview,
    async_register_panel,
    async_unregister_panel,
    overview,
)
from homeassistant.components import frontend
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

OVERVIEW_KEYS = {
    "area_name",
    "area_id",
    "purpose",
    "probability",
    "threshold",
    "occupied",
    "prior",
    "decay",
    "held",
    "occupancy_entity_id",
    "drivers",
}


def test_area_overview_lists_what_drives_the_area(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    entities = list(area.entities.entities.values())
    assert len(entities) >= 2
    on, fading = entities[0], entities[1]
    with (
        patch(
            "custom_components.area_occupancy.panel.evidence_value",
            side_effect=lambda e: 1.0 if e is on else (0.4 if e is fading else 0.0),
        ),
    ):
        data = area_overview(hass, area)

    assert set(data) == OVERVIEW_KEYS
    assert data["area_name"] == area.area_name
    assert 0.0 <= data["probability"] <= 1.0
    assert [d["entity_id"] for d in data["drivers"]] == [on.entity_id, fading.entity_id]
    assert data["drivers"][0]["decaying"] is False
    assert data["drivers"][1]["decaying"] is True
    assert data["drivers"][1]["evidence"] == 0.4


def test_overview_covers_every_area(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    data = overview(hass, coordinator)
    assert [a["area_name"] for a in data["areas"]] == list(coordinator.areas)


async def test_overview_subscription_sends_now_and_on_refresh(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    hass.data[DOMAIN] = coordinator
    with (
        patch.object(
            hass.http, "async_register_static_paths", AsyncMock(), create=True
        ),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)

    await client.send_json({"id": 1, "type": f"{DOMAIN}/overview"})
    result = await client.receive_json()
    assert result["success"] is True
    first = await client.receive_json()
    assert first["type"] == "event"
    assert [a["area_name"] for a in first["event"]["areas"]] == list(coordinator.areas)

    coordinator.async_update_listeners()
    second = await client.receive_json()
    assert second["type"] == "event"
    assert second["event"]["areas"]


async def test_overview_without_the_integration_is_an_error(
    hass: HomeAssistant, hass_ws_client: Any
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    hass.data.pop(DOMAIN, None)
    with (
        patch.object(
            hass.http, "async_register_static_paths", AsyncMock(), create=True
        ),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    await client.send_json({"id": 1, "type": f"{DOMAIN}/overview"})
    result = await client.receive_json()
    assert result["success"] is False
    assert result["error"]["code"] == "not_loaded"


async def test_register_adds_the_sidebar_page(hass: HomeAssistant) -> None:
    register = AsyncMock()
    static = AsyncMock()
    with (
        patch.object(hass, "http", Mock(async_register_static_paths=static)),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            register,
        ),
    ):
        await async_register_panel(hass)

    static.assert_awaited_once()
    kwargs = register.await_args.kwargs
    assert kwargs["frontend_url_path"] == PANEL_URL_PATH
    assert kwargs["webcomponent_name"] == PANEL_COMPONENT
    assert kwargs["sidebar_title"] == PANEL_TITLE
    assert kwargs["require_admin"] is False
    assert (
        "/area_occupancy/frontend/panel/area-occupancy-panel.js?v="
        in (kwargs["module_url"])
    )


async def test_a_missing_page_is_skipped(hass: HomeAssistant) -> None:
    register = AsyncMock()
    with (
        patch(
            "custom_components.area_occupancy.panel.Path.is_file", return_value=False
        ),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            register,
        ),
    ):
        await async_register_panel(hass)
    register.assert_not_awaited()


def test_unregister_removes_only_a_registered_page(hass: HomeAssistant) -> None:
    with patch.object(frontend, "async_remove_panel") as remove:
        async_unregister_panel(hass)
        remove.assert_not_called()
        hass.data.setdefault(frontend.DATA_PANELS, {})[PANEL_URL_PATH] = Mock()
        async_unregister_panel(hass)
        remove.assert_called_once_with(hass, PANEL_URL_PATH)
