"""Tests for the Occupancy page: its registration and its data (#712)."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.activity.detection import (
    ActivityId,
    DetectedActivity,
)
from custom_components.area_occupancy.activity.tags import tag_store
from custom_components.area_occupancy.const import (
    DOMAIN,
    FLOOR_PLAN_STORE_KEY,
    SIGNAL_LOADED,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import AnalysisStatus, InputType
from custom_components.area_occupancy.floor_plan.building import rect_is_valid
from custom_components.area_occupancy.floor_plan.store import floor_plan_store
from custom_components.area_occupancy.health.monitor import HealthIssue, HealthIssueType
from custom_components.area_occupancy.integrations.external_plan import NEONPLAN
from custom_components.area_occupancy.learning.metrics import AccuracyTally
from custom_components.area_occupancy.panel.floor_plan import floor_plan
from custom_components.area_occupancy.panel.floor_plan_image import FloorPlanImageView
from custom_components.area_occupancy.panel.page import (
    PANEL_COMPONENT,
    PANEL_TITLE,
    PANEL_URL_PATH,
    PanelFilesView,
    _probability_entity_id,
    area_accuracy,
    area_detail,
    area_health,
    area_overview,
    async_register_panel,
    async_unregister_panel,
    home,
    overview,
    ws_overview,
)
from custom_components.area_occupancy.tracker import (
    fit as rt_fit,
    model as rt_model,
    room_tracker as rt,
    thresholds as rt_thresholds,
)
from custom_components.area_occupancy.whole_home.live import WholeHome
from homeassistant.components import frontend
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.loader import async_get_integration
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

from .loaded import load, unload

OVERVIEW_KEYS = {
    "area_name",
    "carried_entity_id",
    "area_id",
    "purpose",
    "probability",
    "threshold",
    "occupied",
    "prior",
    "prior_learned",
    "decay",
    "held",
    "occupancy_entity_id",
    "drivers",
    "method",
    "tracker",
    "activity",
    "whole_home",
}


def test_area_overview_carries_the_detected_activity(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """A clear area has no activity; an occupied one gives its id and confidence."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    clear = DetectedActivity(ActivityId.UNOCCUPIED, 0.9)
    with patch.object(area, "detected_activity", return_value=clear):
        assert area_overview(hass, area)["activity"] is None

    showering = DetectedActivity(ActivityId.SHOWERING, 0.77123)
    with patch.object(area, "detected_activity", return_value=showering):
        assert area_overview(hass, area)["activity"] == {
            "id": "showering",
            "confidence": 0.771,
        }


def test_area_overview_says_whether_this_hour_is_learned(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """The page says what's usual only for an hour with data behind it."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    area.prior.publish_time_priors({})
    assert area_overview(hass, area)["prior_learned"] is False

    slot = (area.prior.day_of_week, area.prior.time_slot)
    other = (slot[0], (slot[1] + 1) % 24)
    area.prior.publish_time_priors({other: (0.4, 1)})
    assert area_overview(hass, area)["prior_learned"] is False

    area.prior.publish_time_priors({slot: (0.4, 1)})
    assert area_overview(hass, area)["prior_learned"] is True


def test_area_overview_lists_what_drives_the_area(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    entities = list(area.entities.entities.values())
    assert len(entities) >= 2
    on, fading = entities[0], entities[1]
    with (
        patch(
            "custom_components.area_occupancy.panel.page.evidence_value",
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


def test_tracker_status_reads_the_room_tracker(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    name = coordinator.get_area_names()[0]
    area = coordinator.get_area(name)
    # No tracker yet: decay, no status.
    coordinator.room_trackers.trackers.pop(name, None)
    data = area_overview(hass, area)
    assert data["method"] == "decay"
    assert data["tracker"] is None

    tracker = rt.RoomTracker()
    tracker.configure(
        ["binary_sensor.motion"], [rt_model.KIND_PIR], rt_model.GROUP_OTHER
    )
    tracker.state.engaged = True
    coordinator.room_trackers.trackers[name] = tracker
    with (
        patch.object(area, "room_tracker", return_value=tracker),
        patch.object(area, "tick_occupied", return_value=True),
        patch.object(area, "tick_probability", return_value=0.4),
    ):
        data = area_overview(hass, area)
    assert data["method"] == "tracker"
    status = data["tracker"]
    assert status["in_use"] is True
    assert status["clear_threshold"] == rt_thresholds.CLEAR_DEFAULT
    # Occupied at 40%, under the switch-on level: held by the clear level.
    assert status["on_threshold"] > 0.4
    assert status["holding"] is True


async def test_page_modules_are_revalidated_on_each_load(
    hass: HomeAssistant, hass_client_no_auth: Any
) -> None:
    """An upgrade can't pair the new entry module with a stale sibling."""
    assert await async_setup_component(hass, "http", {})
    with patch(
        "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
        AsyncMock(),
    ):
        await async_register_panel(hass)
    client = await hass_client_no_auth()
    base = f"/{DOMAIN}/frontend/panel/1.2.3"

    reply = await client.get(f"{base}/floor-layout.js")
    assert reply.status == 200
    assert reply.headers["Cache-Control"] == "no-cache"
    assert reply.headers["Content-Type"].startswith("text/javascript")
    assert "export function layoutHome" in await reply.text()
    # Unchanged since: the browser keeps its copy, no body sent.
    again = await client.get(
        f"{base}/floor-layout.js",
        headers={"If-None-Match": reply.headers["ETag"]},
    )
    assert again.status == 304

    # Only the page's modules: not its notes, nothing outside the folder.
    # (Home Assistant's own filter turns away the "..": 400 before the view.)
    for name in ("STYLE_GUIDE.md", "demo.html", "..%2Fpanel.py", "nope.js"):
        assert (await client.get(f"{base}/{name}")).status in (400, 404), name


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
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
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

    # A saved floor plan is told at once (#937).
    assert second["event"]["plan_revision"] == 0
    await floor_plan_store(hass).async_save({"floors": []})
    third = await client.receive_json(timeout=5)
    assert third["event"]["plan_revision"] == 1


async def test_overview_without_the_integration_is_an_error(
    hass: HomeAssistant, hass_ws_client: Any
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    unload(hass)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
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
    view = Mock()
    with (
        patch.object(hass, "http", Mock(register_view=view)),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            register,
        ),
    ):
        await async_register_panel(hass)

    files, pictures = (call.args[0] for call in view.call_args_list)
    assert isinstance(files, PanelFilesView)
    assert pictures is FloorPlanImageView
    kwargs = register.await_args.kwargs
    assert kwargs["frontend_url_path"] == PANEL_URL_PATH
    assert kwargs["webcomponent_name"] == PANEL_COMPONENT
    assert kwargs["sidebar_title"] == PANEL_TITLE
    assert kwargs["require_admin"] is False
    # The version is a folder, so the entry's relative imports carry it (#845).
    version = (await async_get_integration(hass, DOMAIN)).version
    assert kwargs["module_url"] == (
        f"/{DOMAIN}/frontend/panel/{version}/area-occupancy-panel.js"
    )


@pytest.mark.parametrize("installed", [{}, {"bermuda": Mock()}])
async def test_the_page_is_told_whether_bermuda_is_installed(
    hass: HomeAssistant, installed: dict[str, Mock]
) -> None:
    register = AsyncMock()
    with (
        patch.object(hass, "http", Mock()),
        patch(
            "custom_components.area_occupancy.panel.page.async_get_custom_components",
            AsyncMock(return_value=installed),
        ),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            register,
        ),
    ):
        await async_register_panel(hass)
    assert register.await_args.kwargs["config"] == {"bermuda": bool(installed)}


async def test_a_missing_page_is_skipped(hass: HomeAssistant) -> None:
    register = AsyncMock()
    with (
        patch(
            "custom_components.area_occupancy.panel.page.Path.is_file",
            return_value=False,
        ),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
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


async def test_overview_follows_the_coordinator_through_a_reload(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """A reload makes a new coordinator; an open page keeps getting updates."""
    load(hass, coordinator)
    connection = Mock(subscriptions={})
    old_remove, new_remove = Mock(), Mock()
    with patch.object(coordinator, "async_add_listener", return_value=old_remove):
        ws_overview(hass, connection, {"id": 1})
    reloaded = Mock(async_add_listener=Mock(return_value=new_remove))
    load(hass, reloaded)
    with patch(
        "custom_components.area_occupancy.panel.page.overview",
        return_value={"areas": []},
    ):
        async_dispatcher_send(hass, SIGNAL_LOADED)
        await hass.async_block_till_done()
    old_remove.assert_called_once()
    reloaded.async_add_listener.assert_called_once()
    connection.subscriptions[1]()
    new_remove.assert_called_once()


def test_area_detail_has_the_week_sensors_and_neighbours(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    data = area_detail(hass, area)

    assert set(data) >= OVERVIEW_KEYS
    weekly = data["weekly"]
    assert len(weekly["slots"]) == 7 * 24
    assert weekly["current_slot"] in weekly["slots"]
    assert {s["entity_id"] for s in data["sensors"]} == set(area.entities.entities)
    sensor = data["sensors"][0]
    for key in (
        "weight",
        "prob_given_true",
        "prob_given_false",
        "analysis_error",
        "available",
        "gaussian",
        "active_states",
        "active_range",
    ):
        assert key in sensor
    # The timeline shades a sensor by exactly one of the two.
    for s in data["sensors"]:
        assert (s["active_states"] is None) != (s["active_range"] is None)
    assert "decay_modifier" not in data["adjacency"]
    # House-wide context (#690): no counted day yet, so the odds are unchanged.
    assert data["context"]["odds"] == 1.0


def test_probability_sensor_is_found_beside_the_occupancy_sensor(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    mock_config_entry: MockConfigEntry,
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    mock_config_entry.add_to_hass(hass)
    registry = er.async_get(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=mock_config_entry.entry_id,
        identifiers={(DOMAIN, "panel-test")},
    )
    occupancy = registry.async_get_or_create(
        "binary_sensor", DOMAIN, "panel-occ", device_id=device.id
    )
    registry.async_get_or_create(
        "sensor", DOMAIN, "panel-other", device_id=device.id, translation_key="evidence"
    )
    probability = registry.async_get_or_create(
        "sensor",
        DOMAIN,
        "panel-prob",
        device_id=device.id,
        translation_key="occupancy_probability",
    )

    area.occupancy_entity_id = None
    assert _probability_entity_id(hass, area) is None
    area.occupancy_entity_id = occupancy.entity_id
    assert _probability_entity_id(hass, area) == probability.entity_id


def test_home_finds_the_all_areas_entities_and_lists_its_areas(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    # The All Areas device is looked up within the coordinator's own entry.
    MockConfigEntry(domain=DOMAIN, entry_id=coordinator.entry_id).add_to_hass(hass)
    # Nothing registered yet: no entities, but every included area listed.
    data = home(hass, coordinator)
    assert data["probability_entity_id"] is None
    assert data["occupancy_entity_id"] is None
    assert [a["area_name"] for a in data["areas"]] == [
        a.area_name for a in coordinator.zones.all_areas().areas()
    ]
    assert all(0.0 <= a["threshold"] <= 1.0 for a in data["areas"])

    # The All Areas device belongs to the coordinator's own entry.
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=coordinator.entry_id,
        identifiers=coordinator.zones.all_areas().device_info().identifiers,
    )
    registry = er.async_get(hass)
    probability = registry.async_get_or_create(
        "sensor",
        DOMAIN,
        "home-prob",
        device_id=device.id,
        translation_key="occupancy_probability",
    )
    occupancy = registry.async_get_or_create(
        "binary_sensor",
        DOMAIN,
        "home-occ",
        device_id=device.id,
        translation_key="occupancy_status",
    )
    data = home(hass, coordinator)
    assert data["probability_entity_id"] == probability.entity_id
    assert data["occupancy_entity_id"] == occupancy.entity_id


async def test_home_command(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    await client.send_json({"id": 1, "type": f"{DOMAIN}/home"})
    reply = await client.receive_json()
    assert reply["success"] is True
    assert {"probability_entity_id", "occupancy_entity_id", "areas"} <= set(
        reply["result"]
    )


async def test_area_command(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    name = coordinator.get_area_names()[0]

    await client.send_json({"id": 1, "type": f"{DOMAIN}/area", "area_name": name})
    reply = await client.receive_json()
    assert reply["success"] is True
    assert reply["result"]["area_name"] == name
    assert "probability_entity_id" in reply["result"]
    # The drill-down sections: the diagnostics' own snapshot of the area.
    details = reply["result"]["details"]
    assert details["area_name"] == name
    assert "current" in details
    assert "tracker_detail" in reply["result"]

    await client.send_json({"id": 2, "type": f"{DOMAIN}/area", "area_name": "Nope"})
    reply = await client.receive_json()
    assert reply["success"] is False
    assert reply["error"]["code"] == "not_found"


async def test_area_command_keeps_the_details_to_admins(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_admin_user: Any,
) -> None:
    """The diagnostics snapshot is admin-only in HA, so it is here too."""
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    hass_admin_user.groups = []  # the test client's user, no longer an admin
    client = await hass_ws_client(hass)
    name = coordinator.get_area_names()[0]

    await client.send_json({"id": 1, "type": f"{DOMAIN}/area", "area_name": name})
    reply = await client.receive_json()
    assert reply["success"] is True
    assert "details" not in reply["result"]
    assert "tracker_detail" in reply["result"]


def test_area_accuracy_pools_the_month_and_lists_each_day(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    name = coordinator.get_area_names()[0]
    area = coordinator.areas[name]
    today = dt_util.now().date()
    old = (today - timedelta(days=40)).isoformat()
    recent = (today - timedelta(days=1)).isoformat()
    # An hour each of right-on, right-off, occupied-while-empty and missed.
    tally = AccuracyTally(
        samples=400, true_on=3600, true_off=3600, false_on=1800, false_off=600
    )
    tally.bin_weight[0] = 4200.0  # off decisions: true_off + false_off
    tally.bin_hit[0] = 600.0
    tally.bin_count[0] = 200
    tally.bin_weight[9] = 5400.0  # on decisions: true_on + false_on
    tally.bin_prob[9] = 0.95 * 5400
    tally.bin_hit[9] = 3600.0
    tally.bin_count[9] = 200
    coordinator.accuracy.add_tallies(
        name,
        {old: AccuracyTally.from_dict(tally.to_dict()), recent: tally},
        dt_util.utcnow(),
    )

    data = area_accuracy(area)

    month = data["last_month"]
    # The 40-day-old day is outside the month: only one day pooled.
    assert month["days"] == 1
    assert month["false_on_seconds"] == 1800.0
    assert month["false_off_seconds"] == 600.0
    # 1800 of 5400 empty seconds, 600 of 4200 occupied seconds.
    assert month["false_on_rate"] == pytest.approx(1800 / 5400)
    assert month["false_off_rate"] == pytest.approx(600 / 4200)
    assert month["agreement"] == pytest.approx(7200 / 9600)
    assert [d["date"] for d in data["days"]] == [old, recent]
    assert data["days"][1]["scored_seconds"] == 9600.0
    assert data["days"][1]["right_all_day"] is False
    # Only bins 0 and 9 are populated, so every edge from 0.1 to 0.9 splits
    # them the same way: the suggestion (the lowest, 0.1) only ties the
    # current threshold, and isn't offered as better (#824 review).
    assert month["suggested_threshold"] == pytest.approx(0.1)
    assert month["suggestion_improves"] is False


def test_area_accuracy_offers_a_threshold_that_is_strictly_better(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """A populated bin between the suggestion and the current threshold.

    Bin 0: 6000 s, all empty. Bin 3: 3000 s, all occupied. Bin 7: 3000 s,
    all occupied. At the current 0.5, bin 3 is decided "off" while occupied
    (false_off 3000 of 6000 occupied -> cost 0.5); at 0.1 nothing is wrong
    (cost 0), so the suggestion strictly improves.
    """
    name = coordinator.get_area_names()[0]
    area = coordinator.areas[name]
    area.config.threshold = 0.5
    recent = (dt_util.now().date() - timedelta(days=1)).isoformat()
    tally = AccuracyTally(samples=400, true_on=6000, true_off=6000)
    for index, weight, hit in (
        (0, 6000.0, 0.0),
        (3, 3000.0, 3000.0),
        (7, 3000.0, 3000.0),
    ):
        tally.bin_weight[index] = weight
        tally.bin_hit[index] = hit
        tally.bin_count[index] = 100
        tally.bin_prob[index] = (index + 0.5) / 10 * weight
    coordinator.accuracy.add_tallies(name, {recent: tally}, dt_util.utcnow())

    month = area_accuracy(area)["last_month"]

    assert month["suggested_threshold"] == pytest.approx(0.1)
    assert month["suggestion_improves"] is True

    # Not one the Health tab would warn about (#1117)...
    with patch(
        "custom_components.area_occupancy.panel.page.warnable_peak_prior",
        return_value=(0.1, "Monday"),
    ):
        assert area_accuracy(area)["last_month"]["suggestion_improves"] is False
    # ...and none on the room tracker, which has a lower level to clear at.
    with patch.object(area, "room_tracker", return_value=Mock()):
        month = area_accuracy(area)["last_month"]
    assert month["suggested_threshold"] is None
    assert month["suggestion_improves"] is False


def test_area_accuracy_doesnt_offer_a_fix_for_a_threshold_inside_a_bin(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """CodeRabbit on #826: a current 55% inside the occupied bin [0.5, 0.6).

    Every tick there could have been decided right, so 0.1 (also cost 0)
    is no improvement and isn't offered.
    """
    name = coordinator.get_area_names()[0]
    area = coordinator.areas[name]
    area.config.threshold = 0.55
    recent = (dt_util.now().date() - timedelta(days=1)).isoformat()
    tally = AccuracyTally(samples=400, true_on=4000, true_off=4000)
    for index, weight, hit in ((0, 4000.0, 0.0), (5, 4000.0, 4000.0)):
        tally.bin_weight[index] = weight
        tally.bin_hit[index] = hit
        tally.bin_count[index] = 200
        tally.bin_prob[index] = (index + 0.5) / 10 * weight
    coordinator.accuracy.add_tallies(name, {recent: tally}, dt_util.utcnow())

    month = area_accuracy(area)["last_month"]

    assert month["suggestion_improves"] is False


def test_area_accuracy_counts_only_days_with_scored_time(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """CodeRabbit on #826: a fading-only day has a tally but nothing scored."""
    name = coordinator.get_area_names()[0]
    area = coordinator.areas[name]
    today = dt_util.now().date()
    scored = (today - timedelta(days=2)).isoformat()
    fading_only = (today - timedelta(days=1)).isoformat()
    coordinator.accuracy.add_tallies(
        name,
        {
            scored: AccuracyTally(samples=10, true_on=600, true_off=600),
            fading_only: AccuracyTally(samples=10),
        },
        dt_util.utcnow(),
    )

    data = area_accuracy(area)

    assert data["last_month"]["days"] == 1
    # The fading-only day stays in the history.
    assert [d["date"] for d in data["days"]] == [scored, fading_only]


def test_a_few_seconds_wrong_is_not_right_all_day(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    name = coordinator.get_area_names()[0]
    area = coordinator.areas[name]
    today = dt_util.now().date()
    clean = (today - timedelta(days=2)).isoformat()
    slip = (today - timedelta(days=1)).isoformat()
    coordinator.accuracy.add_tallies(
        name,
        {
            clean: AccuracyTally(samples=10, true_on=600, true_off=600),
            # 12 seconds occupied while empty: 0.2 minutes once rounded.
            slip: AccuracyTally(samples=10, true_on=600, true_off=588, false_on=12),
        },
        dt_util.utcnow(),
    )

    days = {d["date"]: d for d in area_accuracy(area)["days"]}

    assert days[clean]["right_all_day"] is True
    assert days[slip]["right_all_day"] is False
    assert days[slip]["false_on_seconds"] == 12.0


def test_part_of_a_second_wrong_survives_to_the_page(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    name = coordinator.get_area_names()[0]
    day = (dt_util.now().date() - timedelta(days=1)).isoformat()
    # Two state-change ticks 20 ms apart can score this little.
    coordinator.accuracy.add_tallies(
        name,
        {day: AccuracyTally(samples=5, true_on=300, true_off=299.98, false_on=0.02)},
        dt_util.utcnow(),
    )

    (entry,) = [
        d for d in area_accuracy(coordinator.areas[name])["days"] if d["date"] == day
    ]

    # Exact, so the label, the chart and the day flag agree it was wrong.
    assert entry["false_on_seconds"] == 0.02
    assert entry["right_all_day"] is False


def test_area_health_lists_issues_and_learning(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area = coordinator.areas[coordinator.get_area_names()[0]]
    entity_id = next(iter(area.entities.entities))
    issue = HealthIssue(
        entity_id=entity_id,
        issue_type=HealthIssueType.UNAVAILABLE,
        input_type=area.entities.entities[entity_id].type.input_type,
        since=dt_util.utcnow() - timedelta(hours=5),
        duration_hours=5.04,
        details="Sensor has been unavailable for 5h",
    )
    pipeline = HealthIssue(
        entity_id=None,
        issue_type=HealthIssueType.SLOW_ANALYSIS,
        input_type=None,
        since=dt_util.utcnow(),
        duration_hours=0.0,
        details="Last analysis cycle took 200.0s",
    )
    with patch.object(
        type(area.health_monitor),
        "issues",
        new_callable=PropertyMock,
        return_value=[issue, pipeline],
    ):
        data = area_health(hass, area)

    assert [i["issue_type"] for i in data["issues"]] == ["unavailable", "slow_analysis"]
    assert data["issues"][0]["entity_id"] == entity_id
    assert data["issues"][0]["duration_hours"] == 5.0
    assert data["issues"][1]["entity_id"] is None
    assert data["issues"][1]["suggested_threshold"] is None
    # What the page's "Use N%" needs to call set_area_option (#824).
    assert data["area_id"] == area.config.area_id
    assert data["threshold"] == pytest.approx(area.threshold(), abs=1e-4)
    learning = data["learning"]
    assert learning["prior_source"] in {"none", "database", "statistics"}
    # Motion and sleep sensors are the ground truth, and covers and buttons
    # are never learned, so none of them counts as learnable (#1202).
    assert learning["learnable"] == sum(
        1
        for e in area.entities.entities.values()
        if e.type.input_type.value not in {"motion", "sleep", "cover", "button"}
    )


def test_area_health_counts_a_sensor_learned_by_either_route(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """Statistics or an analysis both count as learned (#824).

    "0 of 12 (11 from statistics)" read as a contradiction: a sensor with
    statistics-backed likelihoods but no database analysis is learned.
    """
    area = coordinator.areas[coordinator.get_area_names()[0]]
    learnable = [
        e
        for e in area.entities.entities.values()
        if e.analysis_error != AnalysisStatus.MOTION_EXCLUDED
    ]
    assert len(learnable) >= 2
    for e in learnable:
        e.likelihood_source = "none"
        e.analysis_error = AnalysisStatus.NOT_ANALYZED
    learnable[0].likelihood_source = "statistics"
    learnable[1].analysis_error = AnalysisStatus.ANALYZED

    learning = area_health(hass, area)["learning"]

    assert learning["learned"] == 2
    assert learning["from_statistics"] == 1


@pytest.mark.parametrize("kind", [InputType.COVER, InputType.BUTTON])
def test_area_health_leaves_out_sensors_that_are_never_learned(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, kind: InputType
) -> None:
    """A room with a blind could never show "7 of 7" (#1202)."""
    area = coordinator.areas[coordinator.get_area_names()[0]]
    before = area_health(hass, area)["learning"]["learnable"]
    learnable = next(
        e
        for e in area.entities.entities.values()
        if e.type.input_type is InputType.APPLIANCE
    )

    learnable.type.input_type = kind

    assert area_health(hass, area)["learning"]["learnable"] == before - 1


@pytest.mark.parametrize(
    ("analysis_error", "learned"),
    [
        (None, 1),
        # The analysis ran and found it doesn't follow occupancy.
        ("no_correlation", 1),
        ("no_active_intervals", 0),
        ("too_few_samples", 0),
    ],
)
def test_area_health_does_not_call_a_sensor_on_its_defaults_learned(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    analysis_error: str | None,
    learned: int,
) -> None:
    """The statistics mark every sensor they looked at, learned or not (#1202)."""
    area = coordinator.areas[coordinator.get_area_names()[0]]
    learnable = [
        e
        for e in area.entities.entities.values()
        if e.analysis_error != AnalysisStatus.MOTION_EXCLUDED
    ]
    for e in learnable:
        e.likelihood_source = "none"
        e.analysis_error = AnalysisStatus.NOT_ANALYZED
    learnable[0].likelihood_source = "statistics"
    learnable[0].analysis_error = analysis_error

    assert area_health(hass, area)["learning"]["learned"] == learned


async def test_accuracy_and_health_commands(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    names = list(coordinator.areas)

    await client.send_json({"id": 1, "type": f"{DOMAIN}/accuracy"})
    reply = await client.receive_json()
    assert reply["success"] is True
    assert reply["result"]["today"] == dt_util.now().date().isoformat()
    assert [a["area_name"] for a in reply["result"]["areas"]] == names

    await client.send_json({"id": 2, "type": f"{DOMAIN}/health"})
    reply = await client.receive_json()
    assert reply["success"] is True
    assert reply["result"]["enabled"] is coordinator.integration_config.health_enabled
    assert [a["area_name"] for a in reply["result"]["areas"]] == names

    unload(hass)
    await client.send_json({"id": 3, "type": f"{DOMAIN}/health"})
    reply = await client.receive_json()
    assert reply["error"]["code"] == "not_loaded"


# --- Floor plan ---


def test_floor_plan_keeps_neighbours_that_are_aod_areas(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    names = coordinator.get_area_names()
    area = coordinator.areas[names[0]]
    other = next(
        (coordinator.areas[n] for n in names[1:]),
        None,
    )
    kept = [other.config.area_id] if other is not None else []
    area.config.adjacent_areas = [*kept, "not_an_aod_area"]
    plan = floor_plan(hass, coordinator, {"gone": [0, 0, 300, 300]})
    mine = next(a for a in plan["areas"] if a["area_id"] == area.config.area_id)
    # An edge to a room the plan doesn't draw is dropped (a real one stays),
    # and so is a saved rectangle for an area that no longer exists.
    assert mine["neighbours"] == kept
    assert mine["purpose"] == str(area.config.purpose)
    assert plan["rooms"] == {}
    assert plan["measured"] == []
    assert plan["floors"] == []


def test_only_whole_rectangles_the_editor_can_hold_are_valid() -> None:
    assert rect_is_valid([0, 0, 420, 380])
    for rect in (
        "x",
        [1, 2],
        [-1, 0, 100, 100],
        ["1", 2, 100, 100],
        [True, 0, 100, 100],
        [0, 0, 0, 100],
        [0, 0, 100, 20001],
    ):
        assert not rect_is_valid(rect), rect


async def test_floor_plan_save_round_trip(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_admin_user: Any,
) -> None:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id

    await client.send_json(
        {
            "id": 1,
            "type": f"{DOMAIN}/floor_plan/save",
            "rooms": {area_id: [120, 0, 420, 380]},
            # A room with no rectangle can't be measured: dropped.
            "measured": [area_id, "no_such_room"],
        }
    )
    assert (await client.receive_json())["success"] is True
    await client.send_json({"id": 2, "type": f"{DOMAIN}/floor_plan"})
    reply = await client.receive_json()
    assert reply["result"]["rooms"] == {area_id: [120, 0, 420, 380]}
    assert reply["result"]["measured"] == [area_id]

    # Beyond 200 m, or not a rectangle: refused, nothing stored.
    # A zero-depth room fails the whole save rather than losing its place.
    for msg_id, rect in ((3, [0, 0, 100, 20001]), (4, [0, 0]), (5, [0, 0, 100, 0])):
        await client.send_json(
            {
                "id": msg_id,
                "type": f"{DOMAIN}/floor_plan/save",
                "rooms": {area_id: rect},
            }
        )
        assert (await client.receive_json())["success"] is False
    await client.send_json({"id": 6, "type": f"{DOMAIN}/floor_plan"})
    assert (await client.receive_json())["result"]["rooms"] == {
        area_id: [120, 0, 420, 380]
    }

    # The Store holds the building (#929): the room in metres, on the
    # area's floor, with the home's location kept out of the reply.
    await client.send_json({"id": 8, "type": f"{DOMAIN}/floor_plan"})
    building = (await client.receive_json())["result"]["building"]
    (room,) = [r for f in building["floors"] for r in f["rooms"]]
    assert room["area_id"] == area_id
    assert room["points"] == [[1.2, 0.0], [5.4, 0.0], [5.4, 3.8], [1.2, 3.8]]
    assert room["measured"] is True
    assert "geo" not in building

    # Mid-reload a save fails rather than reporting one it couldn't make.
    loaded = unload(hass)
    await client.send_json({"id": 10, "type": f"{DOMAIN}/floor_plan/save", "rooms": {}})
    reply = await client.receive_json()
    assert reply["error"]["code"] == "not_loaded"
    load(hass, loaded)

    # Only admins move rooms: it is everyone's plan.
    hass_admin_user.groups = []
    await client.send_json({"id": 11, "type": f"{DOMAIN}/floor_plan/save", "rooms": {}})
    reply = await client.receive_json()
    assert reply["success"] is False
    assert reply["error"]["code"] == "unauthorized"


async def test_floor_plan_save_outline(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_admin_user: Any,
) -> None:
    """#931: a room of any outline, checked by the server before it's kept."""
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    tee = [[0, 0], [7, 0], [7, 2], [5, 2], [5, 6], [2, 6], [2, 2], [0, 2]]

    await client.send_json(
        {
            "id": 1,
            "type": f"{DOMAIN}/floor_plan/save_outline",
            "area_id": area_id,
            "points": tee,
            "measured": True,
        }
    )
    reply = await client.receive_json()
    assert reply["success"] is True
    await client.send_json({"id": 2, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    (room,) = [r for f in result["building"]["floors"] for r in f["rooms"]]
    assert (room["area_id"], room["measured"]) == (area_id, True)
    assert room["points"] == [[float(x), float(z)] for x, z in tee]
    assert result["rooms"] == {}  # a T isn't the rectangle editor's

    # Refused, with the reason, and nothing changed.
    bad = (
        (3, area_id, [[0, 0], [4, 3], [4, 0], [0, 3]], "cross"),
        (4, area_id, [[0, 0], [5000, 0], [0, 3]], ""),
        (5, "no_such_area", tee, ""),
    )
    for msg_id, target, points, problem in bad:
        await client.send_json(
            {
                "id": msg_id,
                "type": f"{DOMAIN}/floor_plan/save_outline",
                "area_id": target,
                "points": points,
            }
        )
        reply = await client.receive_json()
        assert reply["success"] is False
        assert problem in reply["error"]["message"]
    await client.send_json({"id": 6, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    (room,) = [r for f in result["building"]["floors"] for r in f["rooms"]]
    assert room["points"] == [[float(x), float(z)] for x, z in tee]

    # Only admins: it is everyone's plan.
    hass_admin_user.groups = []
    await client.send_json(
        {
            "id": 7,
            "type": f"{DOMAIN}/floor_plan/save_outline",
            "area_id": area_id,
            "points": tee,
        }
    )
    assert (await client.receive_json())["error"]["code"] == "unauthorized"


async def test_floor_plan_openings_are_saved_and_deleted(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_admin_user: Any,
) -> None:
    """#933: a door on a room's wall, checked by the server before it's kept."""
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    msg_id = 0

    async def send(command: str, **fields: Any) -> dict[str, Any]:
        nonlocal msg_id
        msg_id += 1
        await client.send_json(
            {"id": msg_id, "type": f"{DOMAIN}/floor_plan{command}", **fields}
        )
        return await client.receive_json()

    square = [[0, 0], [4, 0], [4, 4], [0, 4]]
    assert (await send("/save_outline", area_id=area_id, points=square))["success"]
    building = (await send(""))["result"]["building"]
    room_id = building["floors"][0]["rooms"][0]["id"]
    door = {
        "room_id": room_id,
        "edge": 0,
        "offset": 2,
        "width": 0.8,
        "type": "door",
        "hinge": "right",
        "contact": "binary_sensor.front_door",
    }
    saved = (await send("/save_opening", opening=door))["result"]["opening"]
    building = (await send(""))["result"]["building"]
    (shown,) = building["floors"][0]["openings"]
    assert shown == {**door, "id": saved["id"]}

    # Only what changes need be sent.
    reply = await send(
        "/save_opening", opening={"id": saved["id"], "contact": "cover.front_door"}
    )
    assert reply["result"]["opening"] == {**saved, "contact": "cover.front_door"}

    for change, problem in (
        ({"offset": 2.1}, "It overlaps a door"),
        ({"type": "hatch"}, ""),
        ({"contact": "light.lamp"}, ""),
        ({"offset": "nan"}, ""),
    ):
        reply = await send("/save_opening", opening={**door, **change})
        assert reply["success"] is False
        assert problem in reply["error"]["message"]

    # Only admins: it is everyone's plan.
    groups, hass_admin_user.groups = hass_admin_user.groups, []
    for command, fields in (
        ("/save_opening", {"opening": door}),
        ("/delete_opening", {"opening_id": saved["id"]}),
    ):
        assert (await send(command, **fields))["error"]["code"] == "unauthorized"
    hass_admin_user.groups = groups

    assert (await send("/delete_opening", opening_id=saved["id"]))["success"]
    reply = await send("/delete_opening", opening_id=saved["id"])
    assert reply["error"]["code"] == "not_found"
    building = (await send(""))["result"]["building"]
    assert building["floors"][0]["openings"] == []


async def test_a_version_1_plan_on_disk_loads_as_a_building(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_storage: dict[str, Any],
) -> None:
    """A plan saved on 2026.12.x opens unchanged after the upgrade (#929)."""
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    hass_storage[FLOOR_PLAN_STORE_KEY] = {
        "version": 1,
        "minor_version": 1,
        "key": FLOOR_PLAN_STORE_KEY,
        "data": {"rooms": {area_id: [120, 35, 420, 380]}, "measured": [area_id]},
    }
    hass.config.location_name = "Our House"
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)

    await client.send_json({"id": 1, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    # The page's editor sees exactly the rectangle it saved.
    assert result["rooms"] == {area_id: [120, 35, 420, 380]}
    assert result["measured"] == [area_id]
    (floor,) = result["building"]["floors"]
    # The test area is on no HA floor: it stands on the home's floor.
    assert (floor["id"], floor["name"], floor["elevation"]) == (
        "aod-home",
        "Our House",
        0.0,
    )
    assert floor["rooms"][0]["points"] == [
        [1.2, 0.35],
        [5.4, 0.35],
        [5.4, 4.15],
        [1.2, 4.15],
    ]


def test_area_detail_carries_the_stored_settings(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """The settings sheet edits what is stored, not the running values (#712)."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    settings = area_detail(hass, area)["settings"]
    stored = coordinator.config_entry.subentries[area.config.subentry_id].data
    assert settings["threshold"] == stored.get("threshold", 50.0)
    assert settings["decay_half_life"] == stored.get("decay_half_life", 0)
    assert settings["purpose_half_life"] > 0
    assert settings["limits"] == {"threshold": [1, 100], "half_life": [10, 3600]}


async def test_neonplans_plan_is_the_source_live_and_read_only(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    tmp_path: Path,
) -> None:
    """NeonPlan's plan is drawn, never copied or written (#965)."""
    from tests.test_data_external_plan import neonplan_store, set_up  # noqa: PLC0415

    set_up(hass)

    hass.config.config_dir = str(tmp_path)
    storage = tmp_path / ".storage"
    storage.mkdir(exist_ok=True)
    neon_file = storage / NEONPLAN.store_key
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id

    # No NeonPlan: AOD's own plan, which the editor can save.
    await client.send_json({"id": 1, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    assert result["source"] == "aod"
    assert "neonplan_reason" not in result
    await client.send_json(
        {
            "id": 2,
            "type": f"{DOMAIN}/floor_plan/save",
            "rooms": {area_id: [0, 0, 300, 300]},
        }
    )
    assert (await client.receive_json())["success"] is True

    # NeonPlan draws a plan: it is the source.
    store = neonplan_store()
    store["data"]["building"]["geo"] = {"lat": 51.5, "lon": -0.12}
    store["data"]["building"]["surroundings"] = {"lat": 51.5, "lon": -0.12}
    raw = json.dumps(store).encode()
    _ = neon_file.write_bytes(raw)
    await client.send_json({"id": 3, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    assert (result["source"], result["revision"]) == ("neonplan", 42)
    assert [f["id"] for f in result["building"]["floors"]] == ["ground", "first"]
    # Only what drawing needs: never the home's location, wherever it sits.
    assert set(result["building"]) == {"version", "floors", "settings"}
    assert "51.5" not in json.dumps(result["building"])
    # The rectangle editor has nothing of NeonPlan's to hold.
    assert result["rooms"] == {}

    # ... and AOD won't save over it.
    await client.send_json(
        {
            "id": 4,
            "type": f"{DOMAIN}/floor_plan/save",
            "rooms": {area_id: [0, 0, 100, 100]},
        }
    )
    reply = await client.receive_json()
    assert reply["error"]["code"] == "read_only"
    assert neon_file.read_bytes() == raw
    await client.send_json(
        {
            "id": 5,
            "type": f"{DOMAIN}/floor_plan/save_outline",
            "area_id": area_id,
            "points": [[0, 0], [3, 0], [3, 3], [0, 3]],
        }
    )
    reply = await client.receive_json()
    assert reply["error"]["code"] == "read_only"
    assert neon_file.read_bytes() == raw

    # An edit in NeonPlan shows on the next fetch.
    store["data"]["revision"] = 43
    store["data"]["building"]["floors"].pop()
    _ = neon_file.write_bytes(json.dumps(store).encode())
    stat = neon_file.stat()
    os.utime(neon_file, (stat.st_atime, stat.st_mtime + 5))
    await client.send_json({"id": 6, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    assert (result["revision"], len(result["building"]["floors"])) == (43, 1)

    # A file it can't use: AOD's own plan, and why.
    _ = neon_file.write_bytes(b"{not json")
    os.utime(neon_file, (stat.st_atime, stat.st_mtime + 10))
    await client.send_json({"id": 7, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    assert (result["source"], result["neonplan_reason"]) == ("aod", "malformed")

    # JSON null is a file it can't use, not a missing one.
    _ = neon_file.write_bytes(b"null")
    os.utime(neon_file, (stat.st_atime, stat.st_mtime + 15))
    await client.send_json({"id": 8, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    assert result["neonplan_reason"] == "malformed"
    assert result["rooms"] == {area_id: [0, 0, 300, 300]}


async def test_neighbour_suggestions_from_neonplans_doors(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    tmp_path: Path,
) -> None:
    """A door between two areas that aren't neighbours is suggested (#934)."""
    hass.config.config_dir = str(tmp_path)
    storage = tmp_path / ".storage"
    storage.mkdir(exist_ok=True)
    neon_file = storage / NEONPLAN.store_key
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    from tests.conftest import create_test_area  # noqa: PLC0415
    from tests.test_data_external_plan import set_up  # noqa: PLC0415

    set_up(hass)

    first = coordinator.areas[coordinator.get_area_names()[0]].config
    second = create_test_area(coordinator, area_name="Plan Hall").config
    first.adjacent_areas, second.adjacent_areas = [], []
    a, b = first.area_id, second.area_id
    assert a and b
    # Two rooms with a 0.1 m wall between them, and a door through it.
    store = {
        "version": 1,
        "minor_version": 2,
        "key": NEONPLAN.store_key,
        "data": {
            "revision": 1,
            "building": {
                "version": 1,
                "floors": [
                    {
                        "id": "ground",
                        "name": "Ground",
                        "rooms": [
                            {
                                "id": "r1",
                                "area_id": a,
                                "points": [[0, 0], [4, 0], [4, 3], [0, 3]],
                            },
                            {
                                "id": "r2",
                                "area_id": b,
                                "points": [[4.1, 0], [8, 0], [8, 3], [4.1, 3]],
                            },
                        ],
                        "openings": [
                            {
                                "id": "d1",
                                "room_id": "r1",
                                "edge": 1,
                                "offset": 1.5,
                                "width": 0.8,
                                "type": "door",
                            }
                        ],
                    }
                ],
            },
        },
    }
    raw = json.dumps(store).encode()
    _ = neon_file.write_bytes(raw)
    await client.send_json({"id": 1, "type": f"{DOMAIN}/floor_plan"})
    result = (await client.receive_json())["result"]
    [suggestion] = result["neighbour_suggestions"]
    assert suggestion["kind"] == "add"
    assert suggestion["areas"] == sorted([a, b])
    assert suggestion["openings"] == ["d1"]

    # Dismissed, it isn't offered again; NeonPlan's file is untouched.
    await client.send_json(
        {
            "id": 2,
            "type": f"{DOMAIN}/floor_plan/dismiss_suggestion",
            "key": suggestion["key"],
        }
    )
    assert (await client.receive_json())["result"]["dismissed"] == [suggestion["key"]]
    await client.send_json({"id": 3, "type": f"{DOMAIN}/floor_plan"})
    assert (await client.receive_json())["result"]["neighbour_suggestions"] == []
    assert neon_file.read_bytes() == raw

    # Only a suggestion's key is accepted.
    await client.send_json(
        {
            "id": 4,
            "type": f"{DOMAIN}/floor_plan/dismiss_suggestion",
            "key": "drop table",
        }
    )
    assert (await client.receive_json())["error"]["code"] == "invalid_format"


# --- Commands: error answers and the harder paths (#1157) ---


async def _page_client(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> Any:
    """A websocket client on the registered page."""
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    return await hass_ws_client(hass)


async def test_commands_say_when_the_integration_isnt_loaded(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """The page retries on this code, as during a reload."""
    client = await _page_client(hass, coordinator, hass_ws_client)
    unload(hass)
    area = {"area_id": "lounge"}
    commands: list[tuple[str, dict[str, Any]]] = [
        ("area", {"area_name": "Lounge"}),
        ("home", {}),
        ("accuracy", {}),
        ("tags", area),
        (
            "tags/save",
            {**area, "start": dt_util.utcnow().isoformat(), "occupied": True},
        ),
        ("tags/delete", {**area, "tag_id": "a"}),
        ("prompts", area),
        ("prompts/summary", {}),
    ]
    for msg_id, (command, fields) in enumerate(commands, start=1):
        await client.send_json({"id": msg_id, "type": f"{DOMAIN}/{command}", **fields})
        reply = await client.receive_json()
        assert reply["error"]["code"] == "not_loaded", command


async def test_a_failing_overview_keeps_the_subscription(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """The page is told what failed, and hears again on the next refresh."""
    client = await _page_client(hass, coordinator, hass_ws_client)
    with patch(
        "custom_components.area_occupancy.panel.page.overview",
        side_effect=RuntimeError("boom"),
    ):
        await client.send_json({"id": 1, "type": f"{DOMAIN}/overview"})
        assert (await client.receive_json())["success"] is True
        event = (await client.receive_json())["event"]
    assert event["areas"] == []
    assert event["error"] == "boom"
    assert "plan_revision" in event

    # A load signal for the coordinator already followed adds no second listener.
    async_dispatcher_send(hass, SIGNAL_LOADED)
    await hass.async_block_till_done()
    coordinator.async_update_listeners()
    event = (await client.receive_json())["event"]
    assert [a["area_name"] for a in event["areas"]] == list(coordinator.areas)
    await client.send_json({"id": 2, "type": "ping"})
    assert (await client.receive_json())["type"] == "pong"


async def test_accuracy_is_scored_against_the_households_tags(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """One area's recorder failing leaves the others' scores (#888)."""
    client = await _page_client(hass, coordinator, hass_ws_client)
    areas = list(coordinator.areas.values())
    area = areas[0]
    area.occupancy_entity_id = "binary_sensor.scored_occupancy"
    now = dt_util.utcnow()
    store = tag_store(hass)
    await store.async_save(
        area.config.area_id,
        start=now - timedelta(hours=2),
        end=now - timedelta(hours=1),
        occupied=True,
    )
    recorded = {
        area.occupancy_entity_id: [
            State(
                area.occupancy_entity_id,
                "on",
                last_changed=now - timedelta(hours=3),
            ),
            State(
                area.occupancy_entity_id,
                "off",
                last_changed=now - timedelta(minutes=90),
            ),
        ]
    }
    recorder = Mock(async_add_executor_job=hass.async_add_executor_job)
    with (
        patch(
            "custom_components.area_occupancy.activity.recorded.get_instance",
            return_value=recorder,
        ),
        patch(
            "custom_components.area_occupancy.activity.recorded.history.state_changes_during_period",
            return_value=recorded,
        ),
    ):
        await client.send_json({"id": 1, "type": f"{DOMAIN}/accuracy"})
        rows = (await client.receive_json())["result"]["areas"]
    score = rows[0]["checked_by_you"]
    assert score["tags"] == 1
    assert score["agreement"] == pytest.approx(0.5)
    # No occupancy entity yet: nothing to score, which is not an error.
    assert [r["checked_by_you"] for r in rows[1:]] == [None] * (len(areas) - 1)

    with patch(
        "custom_components.area_occupancy.activity.recorded.get_instance",
        side_effect=RuntimeError("no recorder"),
    ):
        await client.send_json({"id": 2, "type": f"{DOMAIN}/accuracy"})
        reply = await client.receive_json()
    assert reply["success"] is True
    assert reply["result"]["areas"][0]["checked_by_you"] is None

    # Without tags there is nothing to score.
    await store.async_delete(
        area.config.area_id, (await store.async_list(area.config.area_id))[0].tag_id
    )
    await client.send_json({"id": 3, "type": f"{DOMAIN}/accuracy"})
    rows = (await client.receive_json())["result"]["areas"]
    assert rows[0]["checked_by_you"] is None


async def test_suggestions_from_a_compact_history(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """The recorder's short rows count, and an unreadable confidence is left out."""
    client = await _page_client(hass, coordinator, hass_ws_client)
    area = next(iter(coordinator.areas.values()))
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={(DOMAIN, "compact")}
    )
    registry = er.async_get(hass)
    occupancy, activity, confidence = (
        registry.async_get_or_create(
            domain,
            DOMAIN,
            key,
            device_id=device.id,
            config_entry=entry,
            translation_key=key,
        ).entity_id
        for domain, key in (
            ("binary_sensor", "occupancy_status"),
            ("sensor", "detected_activity"),
            ("sensor", "activity_confidence"),
        )
    )
    start = dt_util.utcnow() - timedelta(hours=3)

    def row(state: str, minutes: int) -> dict[str, str]:
        when = start + timedelta(minutes=minutes)
        return {"state": state, "last_changed": when.isoformat()}

    history_by_id = {
        occupancy: [row("on", 0), row("off", 60)],
        activity: [row("watching_tv", 0), row("unoccupied", 60)],
        confidence: [row("unavailable", 0), row("55", 30)],
    }
    recorder = Mock(async_add_executor_job=hass.async_add_executor_job)

    async def suggestions(msg_id: int, begin: Any, hours: int) -> list[Any]:
        await client.send_json(
            {
                "id": msg_id,
                "type": f"{DOMAIN}/tags",
                "area_id": area.config.area_id,
                "start": begin.isoformat(),
                "end": (begin + timedelta(hours=hours)).isoformat(),
                "suggest": True,
            }
        )
        reply = await client.receive_json()
        assert reply["success"] is True, reply
        return reply["result"]["suggestions"]

    with (
        patch(
            "custom_components.area_occupancy.activity.recorded.get_instance",
            return_value=recorder,
        ),
        patch(
            "custom_components.area_occupancy.activity.recorded.history.get_significant_states",
            return_value=history_by_id,
        ) as read,
    ):
        # Nothing to read before the area has its occupancy sensor.
        area.occupancy_entity_id = None
        assert await suggestions(1, start, 2) == []
        area.occupancy_entity_id = occupancy
        # Nor for a period that hasn't started.
        assert await suggestions(2, dt_util.utcnow() + timedelta(hours=1), 1) == []
        read.assert_not_called()

        found = await suggestions(3, start, 2)
    # 55% for the half hour that could be read, not dragged down by the rest.
    assert [(s["occupied"], s["confidence"]) for s in found] == [
        (True, 0.55),
        (False, None),
    ]


def test_area_detail_copes_with_what_isnt_there_yet(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """No stored settings, no device and a zero weight leave their fields empty."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    orphan = er.async_get(hass).async_get_or_create("binary_sensor", DOMAIN, "orphan")
    area.occupancy_entity_id = orphan.entity_id
    assert _probability_entity_id(hass, area) is None

    entity = next(iter(area.entities.entities.values()))
    entity.learned_fusion = (0.5, 100)
    with (
        patch.object(area.config, "subentry_id", "gone"),
        patch.object(
            type(entity), "configured_weight", new_callable=PropertyMock
        ) as weight,
    ):
        weight.return_value = 0.0
        data = area_detail(hass, area)
    assert data["settings"] is None
    sensor = next(s for s in data["sensors"] if s["entity_id"] == entity.entity_id)
    assert sensor["learned_weight"] is None


async def test_area_command_sends_the_room_trackers_card(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    client = await _page_client(hass, coordinator, hass_ws_client)
    name = coordinator.get_area_names()[0]
    tracker = rt.RoomTracker()
    tracker.configure(
        ["binary_sensor.motion"], [rt_model.KIND_PIR], rt_model.GROUP_OTHER
    )
    tracker.state.stuck_days = 3
    coordinator.room_trackers.trackers[name] = tracker

    await client.send_json({"id": 1, "type": f"{DOMAIN}/area", "area_name": name})
    detail = (await client.receive_json())["result"]["tracker_detail"]

    assert detail["channels"] == {"binary_sensor.motion": rt_model.KIND_PIR}
    assert detail["stuck_days"] == 3
    assert detail["stuck_share"] == rt_fit.STUCK_SHARE
    assert detail["clear_threshold"] == rt_thresholds.CLEAR_DEFAULT


def test_the_overview_says_when_the_whole_home_model_decides(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """Its levels replace the area's own, and it says how it stands (#1235)."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    assert area_overview(hass, area)["whole_home"] is None
    assert overview(hass, coordinator)["whole_home"] == "off"
    coordinator.data = {
        area.area_name: {"probability": 0.02, "occupied": True, "whole_home": True}
    }
    with patch.object(WholeHome, "deciding", True):
        shown = area_overview(hass, area)
    assert shown["method"] == "whole_home"
    assert shown["whole_home"] == {
        "on_threshold": 0.5,
        "clear_threshold": 0.05,
        "holding": True,
        "moving": False,
    }
    with (
        patch.object(WholeHome, "deciding", True),
        patch.object(WholeHome, "moving", return_value=True),
    ):
        assert area_overview(hass, area)["whole_home"]["moving"]
