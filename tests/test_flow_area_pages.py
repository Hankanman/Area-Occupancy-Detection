"""The area pages: their errors, their spokes and what they store (#1157)."""

from __future__ import annotations

from typing import Any

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.config_flow import AreaOccupancyConfigFlow
from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_PURPOSE,
)
from custom_components.area_occupancy.flow.subentry import AreaSubentryFlowHandler
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from .flow_setup import (  # noqa: F401
    EVERY_GROUP,
    add_entity,
    area,
    area_pick,
    area_submit,
    coordinator,
    ensure_config_entries_have_state,
    home,
    mock_data_update_coordinator_debouncer,
    mock_frame_helper,
    mock_realistic_config_entry,
    mock_track_point_in_time_globally,
    open_area,
    pick,
    set_up,
    start_area_flow,
    stored,
    submit,
    suggested,
)


@pytest.mark.parametrize(
    ("area_id", "error"),
    [("", "area_required"), ("attic", "area_not_found")],
)
async def test_a_bad_area_is_refused_then_a_good_one_is_added(
    home: HomeAssistant,  # noqa: F811
    area_id: str,
    error: str,
) -> None:
    """The first page keeps the user until the room exists."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry)
    result = await area_submit(home, result, {CONF_AREA_ID: area_id})
    assert result["step_id"] == "area_basics"
    assert result["errors"] == {CONF_AREA_ID: error}

    result = await area_submit(home, result, {CONF_AREA_ID: "kitchen"})
    result = await area_submit(
        home, result, {CONF_MOTION_SENSORS: ["binary_sensor.kitchen_motion"]}
    )
    result = await area_submit(home, result, EVERY_GROUP)
    result = await area_submit(home, result, {"wasp_in_box": {}})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Kitchen"
    assert result["unique_id"] == "kitchen"
    assert stored(entry)["kitchen"][CONF_AREA_ID] == "kitchen"


async def test_each_page_refuses_bad_values_and_stores_the_corrected_ones(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Likelihoods the wrong way round, then a half-life below the minimum."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry)
    result = await area_submit(home, result, {CONF_AREA_ID: "kitchen"})

    motion = {
        CONF_MOTION_SENSORS: ["binary_sensor.kitchen_motion"],
        "motion_prob_given_true": 0.2,
        "motion_prob_given_false": 0.5,
    }
    result = await area_submit(home, result, motion)
    assert result["step_id"] == "area_motion"
    assert result["errors"] == {"base": "prob_true_must_exceed_false"}
    result = await area_submit(home, result, {**motion, "motion_prob_given_true": 0.9})
    result = await area_submit(home, result, EVERY_GROUP)

    half_life = {"hours": 0, "minutes": 0, "seconds": 5}
    result = await area_submit(
        home,
        result,
        {"threshold": 65, "decay_half_life": half_life, "wasp_in_box": {}},
    )
    assert result["step_id"] == "area_behavior"
    assert result["errors"] == {"decay_half_life": "invalid_decay_half_life"}
    assert suggested(result)["threshold"] == 65
    assert "kitchen" not in stored(entry)

    result = await area_submit(
        home,
        result,
        {
            "threshold": 65,
            "decay_half_life": {**half_life, "seconds": 30},
            "wasp_in_box": {},
        },
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    saved = stored(entry)["kitchen"]
    assert saved["decay_half_life"] == 30
    assert saved["threshold"] == 65
    assert saved["motion_prob_given_true"] == 0.9


async def test_an_area_saved_without_motion_is_refused_until_it_has_some(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """A single page can't save an area that is invalid elsewhere."""
    entry = await set_up(home, area("office", motion_sensors=[]))
    result = await start_area_flow(home, entry, "office")
    result = await area_pick(home, result, "edit_basics")
    result = await area_submit(home, result, {CONF_PURPOSE: "working"})
    assert result["step_id"] == "area_basics"
    assert result["errors"] == {"base": "motion_required"}
    assert stored(entry)["office"][CONF_PURPOSE] == "social"

    result = await start_area_flow(home, entry, "office")
    result = await area_pick(home, result, "edit_motion")
    result = await area_submit(
        home, result, {CONF_MOTION_SENSORS: ["binary_sensor.office_motion"]}
    )
    assert result["step_id"] == "area_action"
    assert stored(entry)["office"][CONF_MOTION_SENSORS] == [
        "binary_sensor.office_motion"
    ]


async def test_reconfiguring_every_page_updates_the_subentry(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The full edit ends the flow as a successful reconfigure."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry, "office")
    result = await area_pick(home, result, "edit_area")
    result = await area_submit(home, result, {CONF_PURPOSE: "working"})
    result = await area_submit(home, result, suggested(result))
    result = await area_submit(home, result, EVERY_GROUP)
    result = await area_submit(home, result, {"threshold": 40, "wasp_in_box": {}})

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    saved = stored(entry)["office"]
    assert (saved[CONF_PURPOSE], saved["threshold"]) == ("working", 40)


GROUPS: list[tuple[str, dict[str, Any]]] = [
    (
        "windows_and_doors",
        {
            "door_sensors": ["binary_sensor.office_door"],
            "door_active_state": "closed",
            "weight_door": 0.4,
            "lock_sensors": ["lock.office"],
            "lock_active_state": "locked",
            "weight_lock": 0.2,
            "window_sensors": ["binary_sensor.office_window"],
            "window_active_state": "open",
            "weight_window": 0.3,
            "cover_sensors": ["cover.office_blind"],
            "cover_active_states": ["opening"],
            "weight_cover": 0.5,
        },
    ),
    (
        "media",
        {
            "media_devices": ["media_player.office_tv"],
            "media_active_states": ["playing"],
            "weight_media": 0.6,
        },
    ),
    (
        "appliances",
        {
            "appliances": ["switch.office_kettle"],
            "appliance_active_states": ["on"],
            "weight_appliance": 0.35,
            "button_sensors": ["button.office_bell"],
            "button_pulse_duration": {"hours": 0, "minutes": 1, "seconds": 30},
            "weight_button": 0.45,
        },
    ),
    (
        "environmental",
        {
            "illuminance_sensors": ["sensor.office_illuminance"],
            "humidity_sensors": ["sensor.office_humidity"],
            "temperature_sensors": ["sensor.office_temperature"],
            "co2_sensors": ["sensor.office_co2"],
            "co_sensors": ["sensor.office_co"],
            "sound_pressure_sensors": ["sensor.office_sound"],
            "pressure_sensors": ["sensor.office_pressure"],
            "air_quality_sensors": ["sensor.office_aqi"],
            "voc_sensors": ["sensor.office_voc"],
            "pm25_sensors": ["sensor.office_pm25"],
            "pm10_sensors": ["sensor.office_pm10"],
            "weight_environmental": 0.15,
        },
    ),
    (
        "power",
        {"power_sensors": ["sensor.office_power"], "weight_power": 0.25},
    ),
    (
        "wifi_clients",
        {
            "wifi_clients_sensors": ["sensor.office_clients"],
            "weight_wifi_clients": 0.55,
        },
    ),
]

SENSORS: dict[str, str | None] = {
    "binary_sensor.office_door": "door",
    "binary_sensor.office_window": "window",
    "lock.office": None,
    "cover.office_blind": "blind",
    "media_player.office_tv": None,
    "switch.office_kettle": None,
    "button.office_bell": None,
    "sensor.office_illuminance": "illuminance",
    "sensor.office_humidity": "humidity",
    "sensor.office_temperature": "temperature",
    "sensor.office_co2": "carbon_dioxide",
    "sensor.office_co": "carbon_monoxide",
    "sensor.office_sound": "sound_pressure",
    "sensor.office_pressure": "pressure",
    "sensor.office_aqi": "aqi",
    "sensor.office_voc": "volatile_organic_compounds",
    "sensor.office_pm25": "pm25",
    "sensor.office_pm10": "pm10",
    "sensor.office_power": "power",
    "sensor.office_clients": None,
}


async def _open_group(hass: HomeAssistant, entry: MockConfigEntry, group: str) -> Any:
    result = await start_area_flow(hass, entry, "office")
    result = await area_pick(hass, result, "edit_sensors")
    assert result["step_id"] == "area_sensors_menu"
    result = await area_pick(hass, result, f"edit_sensors_{group}")
    assert result["step_id"] == "area_sensors"
    return result


@pytest.mark.parametrize(("group", "values"), GROUPS, ids=[g for g, _ in GROUPS])
async def test_a_sensor_group_is_stored_and_shown_again(
    home: HomeAssistant,  # noqa: F811
    group: str,
    values: dict[str, Any],
) -> None:
    """Saving returns to the groups; reopening shows what was chosen."""
    for entity_id, device_class in SENSORS.items():
        add_entity(home, entity_id, "1", device_class)
    entry = await set_up(home, area("office"))

    result = await _open_group(home, entry, group)
    # A picker with its own list must offer what is about to be chosen.
    ((_, page),) = result["data_schema"].schema.items()
    for marker, selector in page.schema.schema.items():
        offered = selector.config.get("include_entities")
        if offered is not None:
            assert set(values.get(str(marker), [])) <= set(offered), str(marker)
    result = await area_submit(home, result, {group: values})
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "area_sensors_menu"

    expected = dict(values)
    if "button_pulse_duration" in expected:
        expected["button_pulse_duration"] = 90
    assert stored(entry)["office"] == area("office", **expected)

    result = await _open_group(home, entry, group)
    shown = suggested(result)
    if "button_pulse_duration" in expected:
        assert shown.pop("button_pulse_duration")["minutes"] == 1
        expected.pop("button_pulse_duration")
    assert shown == expected


async def test_the_closed_door_hold_is_stored_and_shown_again(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The behaviour page fills in its collapsed section from the area."""
    entry = await set_up(home, area("office"))
    result = await start_area_flow(home, entry, "office")
    result = await area_pick(home, result, "edit_behavior")
    duration = {"days": 0, "hours": 1, "minutes": 0, "seconds": 0}
    result = await area_submit(
        home,
        result,
        {
            "min_prior_override": 0.2,
            "wasp_in_box": {
                "closed_door_hold": True,
                "wasp_max_duration": duration,
            },
        },
    )
    assert result["step_id"] == "area_action"
    saved = stored(entry)["office"]
    assert saved["closed_door_hold"] is True
    assert saved["wasp_max_duration"] == 3600

    result = await area_pick(home, result, "edit_behavior")
    shown = suggested(result)
    assert shown["closed_door_hold"] is True
    assert shown["wasp_max_duration"] == duration
    assert shown["min_prior_override"] == 0.2


async def test_the_options_dialog_saves_one_group_and_closes(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The same spoke, from Configure."""
    add_entity(home, "media_player.office_tv", "off")
    entry = await set_up(home, area("office"))
    result = await pick(home, await open_area(home, entry, "office"), "edit_sensors")
    result = await pick(home, result, "edit_sensors_media")
    result = await submit(
        home, result, {"media": {"media_devices": ["media_player.office_tv"]}}
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert stored(entry)["office"]["media_devices"] == ["media_player.office_tv"]


async def test_a_new_area_with_a_broken_neighbour_is_still_added(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """A stored area without an id isn't offered as a neighbour."""
    broken = {CONF_MOTION_SENSORS: ["binary_sensor.lounge_motion"]}
    entry = await set_up(home, broken, area("office"))
    result = await start_area_flow(home, entry)
    adjacent = next(
        selector
        for marker, selector in result["data_schema"].schema.items()
        if marker == "adjacent_areas"
    )
    assert [option["value"] for option in adjacent.config["options"]] == ["office"]


@pytest.mark.parametrize(
    "step", ["async_step_area_sensors", "async_step_area_behavior"]
)
async def test_a_page_with_an_empty_draft_is_blank(
    home: HomeAssistant,  # noqa: F811
    step: str,
) -> None:
    """The wizard always has an area by now, so the page is called directly."""
    flow = AreaOccupancyConfigFlow()
    flow.hass = home
    flow.context = {"source": "user"}

    result = await getattr(flow, step)()
    assert result["type"] is FlowResultType.FORM
    assert suggested(result) == {}


async def test_the_whole_sensors_page_can_be_opened_as_one_spoke(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """No menu offers this any more, so it is called directly."""
    flow = AreaOccupancyConfigFlow()
    flow.hass = home
    flow.context = {"source": "user"}

    result = await flow._start_section_edit("sensors")  # noqa: SLF001
    assert result.get("step_id") == "area_sensors"
    assert result.get("last_step") is True


async def test_a_room_that_cannot_be_named_is_titled_with_its_id(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Every flow checks the room before titling it, so this is direct."""
    flow = AreaSubentryFlowHandler()
    flow.hass = home
    assert flow._area_title("attic") == "attic"  # noqa: SLF001
    assert flow._area_title("office") == "Office"  # noqa: SLF001
