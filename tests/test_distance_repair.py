"""The repair for Bermuda's distance sensors being off (#1146)."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy import async_remove_entry, repairs
from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.integrations.bermuda import distance_repair
from custom_components.area_occupancy.integrations.bermuda.distance_repair import (
    DISTANCE_ISSUE,
    async_check_distances,
    async_watch_distances,
    distance_problem,
)
from custom_components.area_occupancy.integrations.external_plan import NEXTFLOOR
from custom_components.area_occupancy.learning.analysis import run_full_analysis
from custom_components.area_occupancy.panel.page import health
from custom_components.area_occupancy.repairs import (
    DistanceSensorsFlow,
    async_create_fix_flow,
)
from homeassistant.components.repairs import ConfirmRepairFlow, repairs_flow_manager
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    entity_registry as er,
    issue_registry as ir,
)
from homeassistant.setup import async_setup_component

from .loaded import load, unload
from .test_data_bermuda import add_device
from .test_panel_bermuda import _plan
from .test_panel_external_plan import _write, set_up, storage  # noqa: F401 (pytest fixtures)
from .test_panel_receivers import _proxy

OFF = er.RegistryEntryDisabler
SENSORS = [f"sensor.distance_{n}" for n in range(3)]


@pytest.fixture
def home(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    storage: Path,  # noqa: F811
) -> Any:
    """Three proxies on one floor, a ticked watch and its sensors, all off."""
    area_id = ar.async_get(hass).async_create("Hall").id
    proxies = [
        _proxy(hass, f"Proxy {n}", f"aa:bb:cc:11:22:{n}0")[0].id for n in range(3)
    ]
    watch, _, _ = add_device(hass, "w", "Sam's watch", area=area_id)

    def sensor(n: int) -> None:
        _ = er.async_get(hass).async_get_or_create(
            "sensor",
            "bermuda",
            f"w_aa:bb:cc:11:22:{n}0_range",
            device_id=watch.id,
            disabled_by=OFF.INTEGRATION,
            suggested_object_id=f"distance_{n}",
        )

    for n in range(3):
        sensor(n)
    (bermuda,) = hass.config_entries.async_entries("bermuda")
    set_up(hass, NEXTFLOOR)

    def place(count: int) -> None:
        _write(storage, NEXTFLOOR, _plan([area_id], proxies[:count]))

    def fourth() -> None:
        proxies.append(_proxy(hass, "Proxy 3", "aa:bb:cc:11:22:30")[0].id)
        sensor(3)
        place(4)

    place(3)
    load(hass, coordinator)
    coordinator.config_entry.options = {"carried_devices": [watch.id]}
    return type(
        "Home",
        (),
        {
            "place": staticmethod(place),
            "fourth": staticmethod(fourth),
            "bermuda": bermuda,
        },
    )


def _issue(hass: HomeAssistant) -> ir.IssueEntry | None:
    return ir.async_get(hass).async_get_issue(DOMAIN, DISTANCE_ISSUE)


def _disabled(hass: HomeAssistant) -> list[er.RegistryEntryDisabler | None]:
    registry = er.async_get(hass)
    return [registry.async_get(s).disabled_by for s in SENSORS]  # type: ignore[union-attr]


async def test_it_is_raised_and_names_the_device(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any
) -> None:
    await async_check_distances(hass, coordinator)
    issue = _issue(hass)
    assert issue is not None
    assert issue.is_fixable
    assert issue.translation_placeholders == {"devices": "Sam's watch", "count": "3"}
    assert distance_problem(hass) == issue.translation_placeholders
    # A check changes nothing.
    assert _disabled(hass) == [OFF.INTEGRATION] * 3

    ir.async_ignore_issue(hass, DOMAIN, DISTANCE_ISSUE, True)
    assert distance_problem(hass) is None


@pytest.mark.parametrize(
    "why", ["not ticked", "too few placed", "off by hand", "checks off", "not running"]
)
async def test_it_goes_when_they_would_add_nothing_or_are_not_wanted(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any, why: str
) -> None:
    await async_check_distances(hass, coordinator)
    assert _issue(hass) is not None
    if why == "not ticked":
        coordinator.config_entry.options = {}
    elif why == "too few placed":
        home.place(2)
    elif why == "off by hand":
        for sensor in SENSORS:
            _ = er.async_get(hass).async_update_entity(sensor, disabled_by=OFF.USER)
    elif why == "checks off":
        coordinator.config_entry.options |= {"health_enabled": False}
    else:
        await hass.config_entries.async_remove(home.bermuda.entry_id)
    await async_check_distances(hass, coordinator)
    assert _issue(hass) is None


@pytest.mark.parametrize("raised", [True, False])
async def test_while_bermuda_cannot_say_what_was_said_stands(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    home: Any,
    raised: bool,
) -> None:
    if raised:
        await async_check_distances(hass, coordinator)
    home.bermuda.mock_state(hass, ConfigEntryState.SETUP_RETRY)
    await async_check_distances(hass, coordinator)
    assert (_issue(hass) is not None) is raised


async def _open_fix(hass: HomeAssistant) -> Any:
    """Open the repair as Home Assistant's Repairs page does."""
    assert await async_setup_component(hass, "repairs", {})
    manager = repairs_flow_manager(hass)
    with patch.object(
        hass.data["repairs"].platforms,
        "async_get_platform",
        AsyncMock(return_value=repairs),
    ):
        menu = await manager.async_init(DOMAIN, context={"issue_id": DISTANCE_ISSUE})
    return manager, menu


async def test_home_assistant_turns_them_on(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any
) -> None:
    await async_check_distances(hass, coordinator)
    manager, menu = await _open_fix(hass)
    assert menu["menu_options"] == ["turn_on", "ignore"]
    assert menu["description_placeholders"] == {"devices": "Sam's watch", "count": "3"}
    # Opening it changes nothing.
    assert _disabled(hass) == [OFF.INTEGRATION] * 3

    done = await manager.async_configure(menu["flow_id"], {"next_step_id": "turn_on"})
    assert done["type"] == "create_entry"
    assert _disabled(hass) == [None] * 3
    assert _issue(hass) is None


async def test_it_can_be_ignored_and_stays_so(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any
) -> None:
    await async_check_distances(hass, coordinator)
    manager, menu = await _open_fix(hass)
    done = await manager.async_configure(menu["flow_id"], {"next_step_id": "ignore"})
    assert done["reason"] == "ignored"
    assert _disabled(hass) == [OFF.INTEGRATION] * 3

    # Bermuda reloads: for a moment only the restored state is there.
    area = hass.states.get("sensor.bermuda_w") or next(
        s for s in hass.states.async_all("sensor") if "area_id" in s.attributes
    )
    hass.states.async_set(area.entity_id, "unavailable", {"restored": True})
    await async_check_distances(hass, coordinator)
    hass.states.async_set(area.entity_id, area.state, area.attributes)
    await async_check_distances(hass, coordinator)
    issue = _issue(hass)
    assert issue is not None
    assert issue.dismissed_version


async def test_one_off_by_hand_is_left_and_the_rest_only_offered_if_enough(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any
) -> None:
    """Two of three can't give a position; with a fourth proxy, three can."""
    _ = er.async_get(hass).async_update_entity(SENSORS[0], disabled_by=OFF.USER)
    await async_check_distances(hass, coordinator)
    assert _issue(hass) is None

    home.fourth()
    await async_check_distances(hass, coordinator)
    issue = _issue(hass)
    assert issue is not None
    assert issue.translation_placeholders["count"] == "3"
    manager, menu = await _open_fix(hass)
    _ = await manager.async_configure(menu["flow_id"], {"next_step_id": "turn_on"})
    assert _disabled(hass) == [OFF.USER, None, None]


async def test_the_flow_stops_while_area_occupancy_is_not_loaded(
    hass: HomeAssistant, home: Any
) -> None:
    flow = await async_create_fix_flow(hass, DISTANCE_ISSUE, None)
    assert isinstance(flow, DistanceSensorsFlow)
    flow.hass = hass
    unload(hass)
    assert (await flow.async_step_turn_on())["reason"] == "not_loaded"
    other = await async_create_fix_flow(hass, "something_else", None)
    assert isinstance(other, ConfirmRepairFlow)


async def test_it_looks_at_once_and_when_a_setting_changes(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any
) -> None:
    listeners: list[Any] = []
    entry = Mock(
        async_on_unload=Mock(),
        add_update_listener=Mock(side_effect=listeners.append),
    )
    with patch.object(distance_repair, "_SETTLE_SECONDS", 0):
        async_watch_distances(hass, entry, coordinator)
    await asyncio.sleep(0.05)
    await hass.async_block_till_done()
    assert _issue(hass) is not None

    coordinator.config_entry.options |= {"health_enabled": False}
    await listeners[0](hass, entry)
    await asyncio.sleep(0.05)
    await hass.async_block_till_done()
    assert _issue(hass) is None
    # The last thing to undo is the check itself.
    entry.async_on_unload.call_args[0][0]()


async def test_it_goes_as_soon_as_they_are_turned_on(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any
) -> None:
    await async_check_distances(hass, coordinator)
    with patch.object(distance_repair, "_SETTLE_SECONDS", 0):
        async_watch_distances(hass, coordinator.config_entry, coordinator)
    await asyncio.sleep(0.05)
    await hass.async_block_till_done()
    # The first look found them off still.
    assert _issue(hass) is not None
    registry = er.async_get(hass)
    for sensor in SENSORS:
        _ = registry.async_update_entity(sensor, disabled_by=None)
    await hass.async_block_till_done(wait_background_tasks=True)
    await asyncio.sleep(0.05)
    await hass.async_block_till_done()
    assert _issue(hass) is None


async def test_the_hourly_analysis_checks_and_the_health_tab_is_told(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    home: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    assert health(hass, coordinator)["distances"] is None
    with (
        patch.object(coordinator, "async_refresh", AsyncMock()),
        patch.object(coordinator.transitions, "async_seed", AsyncMock()),
    ):
        await run_full_analysis(coordinator)
    assert "10/10 steps succeeded" in caplog.text
    assert _issue(hass) is not None
    assert health(hass, coordinator)["distances"] == {
        "devices": "Sam's watch",
        "count": "3",
    }


async def test_removing_area_occupancy_takes_it_away(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, home: Any
) -> None:
    await async_check_distances(hass, coordinator)
    await async_remove_entry(hass, coordinator.config_entry)
    assert _issue(hass) is None


async def test_a_check_that_fails_does_not_run_the_analysis_again(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    home: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        patch.object(coordinator, "async_refresh", AsyncMock()),
        patch.object(coordinator.transitions, "async_seed", AsyncMock()),
        patch.object(distance_repair, "bermuda_setup", side_effect=ValueError),
    ):
        # A failed step would raise.
        await run_full_analysis(coordinator)
    assert "Could not check Bermuda's distance sensors" in caplog.text
