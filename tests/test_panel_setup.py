"""Editing an area's sensors and neighbours from the page (#712)."""

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from custom_components.area_occupancy.config_helpers import iter_area_subentries
from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel.page import async_register_panel
from custom_components.area_occupancy.panel.setup import area_setup, save_area_setup
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component

from .conftest import make_area_subentries
from .loaded import load, unload


async def _client(hass: HomeAssistant, hass_ws_client: Any) -> Any:
    """A websocket client on the registered page."""
    assert await async_setup_component(hass, "websocket_api", {})
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    return await hass_ws_client(hass)


def _stored(coordinator: AreaOccupancyCoordinator, area_id: str) -> dict:
    entry = coordinator.config_entry
    return next(
        d for _, d in iter_area_subentries(entry) if d.get("area_id") == area_id
    )


def _area_id(coordinator: AreaOccupancyCoordinator) -> str:
    load(coordinator.hass, coordinator)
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
        "custom_components.area_occupancy.panel.setup.async_write_area_rows"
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


async def test_setup_commands_answer_the_page(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """The sheet's data, a save, and errors in words the reader can act on."""
    area_id = _area_id(coordinator)
    client = await _client(hass, hass_ws_client)

    async def call(msg_id: int, command: str, **fields: Any) -> dict[str, Any]:
        await client.send_json(
            {"id": msg_id, "type": f"{DOMAIN}/area/{command}", **fields}
        )
        return await client.receive_json()

    reply = await call(1, "setup", area_id=area_id)
    assert reply["result"]["purpose"]
    assert (await call(2, "setup", area_id="nowhere"))["error"]["code"] == "not_found"

    with patch(
        "custom_components.area_occupancy.panel.setup.async_write_area_rows"
    ) as write:
        reply = await call(3, "setup/save", area_id=area_id, purpose="working")
        assert reply["success"] is True
        rows = write.call_args.args[2]
        saved = next(r for r in rows if r.get("area_id") == area_id)
        assert saved["purpose"] == "working"
        write.reset_mock()

        reply = await call(
            4, "setup/save", area_id=area_id, sensors={"motion_sensors": []}
        )
        assert reply["error"]["message"] == "At least one motion sensor is required."
        reply = await call(
            5,
            "setup/save",
            area_id=area_id,
            sensors={"motion_sensors": ["light.not_motion"]},
        )
        assert reply["error"]["code"] == "invalid_format"
        assert "can't be used" in reply["error"]["message"]
        write.assert_not_called()

    unload(hass)
    assert (await call(6, "setup", area_id=area_id))["error"]["code"] == "not_loaded"
    reply = await call(7, "setup/save", area_id=area_id)
    assert reply["error"]["code"] == "not_loaded"
    assert area_setup(hass, area_id) is None
    assert save_area_setup(hass, area_id, {}) == {"area_id": "area_not_found"}


def test_removing_a_motion_sensor_removes_its_coverage_setting(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area_id = _area_id(coordinator)
    kept, dropped = _motion(hass, "kept"), _motion(hass, "dropped")
    stored = _stored(coordinator, area_id)
    coordinator.config_entry.subentries = make_area_subentries(
        [
            {
                **stored,
                "motion_sensors": [kept, dropped],
                "partial_coverage_sensors": [dropped],
                "whole_room_sensors": [kept],
            }
        ],
        hass,
    )

    with patch(
        "custom_components.area_occupancy.panel.setup.async_write_area_rows"
    ) as write:
        assert not save_area_setup(
            hass, area_id, {"sensors": {"motion_sensors": [kept]}}
        )

    saved = next(r for r in write.call_args.args[2] if r.get("area_id") == area_id)
    assert saved["partial_coverage_sensors"] == []
    assert saved["whole_room_sensors"] == [kept]
