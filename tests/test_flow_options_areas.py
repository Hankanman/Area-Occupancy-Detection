"""Managing areas from the options dialog, on a set-up integration (#1157)."""

from __future__ import annotations

import pytest

from custom_components.area_occupancy.const import (
    CONF_ADJACENT_AREAS,
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_OPTION_PREFIX_AREA,
    CONF_PURPOSE,
)
from custom_components.area_occupancy.flow.options import AreaOccupancyOptionsFlow
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import area_registry as ar

from .flow_setup import (  # noqa: F401
    EVERY_GROUP,
    area,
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
    start_options,
    stored,
    subentry_id,
    submit,
    suggested,
)


def _choices(result: dict) -> list[str]:
    """The values a single-picker form offers."""
    (selector,) = result["data_schema"].schema.values()
    return [option["value"] for option in selector.config["options"]]


async def test_adding_an_area_creates_its_subentry_and_links_the_neighbour(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The wizard runs from the dialog and both rooms end up adjacent."""
    entry = await set_up(home, area("office"), area("lounge"))
    result = await pick(home, await start_options(home, entry), "add_area")
    assert result["step_id"] == "area_basics"
    result = await submit(
        home, result, {CONF_AREA_ID: "kitchen", CONF_ADJACENT_AREAS: ["office"]}
    )
    result = await submit(
        home, result, {CONF_MOTION_SENSORS: ["binary_sensor.kitchen_motion"]}
    )
    result = await submit(
        home,
        result,
        EVERY_GROUP,
    )
    result = await submit(home, result, {"wasp_in_box": {}})

    assert result["type"] is FlowResultType.CREATE_ENTRY
    areas = stored(entry)
    assert set(areas) == {"office", "lounge", "kitchen"}
    assert areas["kitchen"][CONF_MOTION_SENSORS] == ["binary_sensor.kitchen_motion"]
    assert areas["kitchen"][CONF_ADJACENT_AREAS] == ["office"]
    assert areas["office"] == area("office", adjacent_areas=["kitchen"])
    assert areas["lounge"] == area("lounge")
    assert entry.options == {}


async def test_the_full_edit_walks_every_page_of_the_area(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Editing starts from the stored values and saves over them."""
    entry = await set_up(home, area("office", purpose="working"))
    result = await pick(home, await open_area(home, entry, "office"), "edit_area")
    assert result["step_id"] == "area_basics"
    assert result["description_placeholders"] == {
        "mode": "Editing",
        "area_name": "Office",
    }
    assert suggested(result)[CONF_PURPOSE] == "working"
    result = await submit(home, result, {CONF_PURPOSE: "relaxing"})
    result = await submit(home, result, suggested(result))
    assert result["step_id"] == "area_sensors"
    result = await submit(
        home,
        result,
        EVERY_GROUP,
    )
    result = await submit(home, result, {"threshold": 70, "wasp_in_box": {}})

    assert result["type"] is FlowResultType.CREATE_ENTRY
    saved = stored(entry)["office"]
    assert saved[CONF_PURPOSE] == "relaxing"
    assert saved["threshold"] == 70
    assert saved[CONF_MOTION_SENSORS] == ["binary_sensor.office_motion"]


async def test_removing_an_area_takes_it_out_of_its_neighbours(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The subentry goes, and no adjacency is left pointing at it."""
    entry = await set_up(
        home,
        area("office", adjacent_areas=["kitchen"]),
        area("kitchen", adjacent_areas=["office"]),
        area("lounge"),
    )
    result = await open_area(home, entry, "kitchen")
    result = await pick(home, result, "remove_area_confirm")
    assert result["step_id"] == "remove_area"
    result = await pick(home, result, "confirm_remove_area")

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert stored(entry) == {"office": area("office"), "lounge": area("lounge")}
    assert sorted(entry.runtime_data.areas) == ["Lounge", "Office"]


async def test_the_only_area_cannot_be_removed(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The dialog closes with a reason and keeps the area."""
    entry = await set_up(home, area("office"))
    result = await open_area(home, entry, "office")
    result = await pick(home, result, "remove_area_confirm")
    result = await pick(home, result, "confirm_remove_area")

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "cannot_remove_last_area"
    assert stored(entry) == {"office": area("office")}


@pytest.mark.parametrize(
    "steps",
    [
        ["remove_area_confirm", "cancel_remove_area"],
        ["cancel_area_action"],
    ],
    ids=["from_the_confirmation", "from_the_area_menu"],
)
async def test_cancelling_returns_to_the_first_menu_and_changes_nothing(
    home: HomeAssistant,  # noqa: F811
    steps: list[str],
) -> None:
    """Both ways out lead back to the start of the dialog."""
    entry = await set_up(home, area("office"), area("kitchen"))
    result = await open_area(home, entry, "office")
    for step in steps:
        result = await pick(home, result, step)

    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "init"
    assert stored(entry) == {"office": area("office"), "kitchen": area("kitchen")}


async def test_an_area_removed_while_listed_is_reported_and_another_can_be_picked(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The list is stale by the time it is submitted."""
    entry = await set_up(home, area("office"), area("kitchen"))
    result = await pick(home, await start_options(home, entry), "manage_areas")
    assert _choices(result) == [
        f"{CONF_OPTION_PREFIX_AREA}office",
        f"{CONF_OPTION_PREFIX_AREA}kitchen",
    ]
    home.config_entries.async_remove_subentry(entry, subentry_id(entry, "kitchen"))
    await home.async_block_till_done()

    result = await submit(
        home, result, {"selected_option": f"{CONF_OPTION_PREFIX_AREA}kitchen"}
    )
    assert result["step_id"] == "manage_areas"
    assert result["errors"] == {"base": "area_not_found"}
    assert _choices(result) == [f"{CONF_OPTION_PREFIX_AREA}office"]

    result = await submit(
        home, result, {"selected_option": f"{CONF_OPTION_PREFIX_AREA}office"}
    )
    assert result["step_id"] == "area_action"
    assert result["description_placeholders"]["area_name"] == "Office"


async def test_a_deleted_room_is_listed_so_it_can_be_removed(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """By its ID (#1185). A stored area without one is left out."""
    broken = {CONF_MOTION_SENSORS: ["binary_sensor.office_motion"]}
    entry = await set_up(home, broken, area("office"), area("kitchen"))
    ar.async_get(home).async_delete("kitchen")
    await home.async_block_till_done()

    result = await pick(home, await start_options(home, entry), "manage_areas")
    assert _choices(result) == [
        f"{CONF_OPTION_PREFIX_AREA}office",
        f"{CONF_OPTION_PREFIX_AREA}kitchen",
    ]
    result = await submit(
        home, result, {"selected_option": f"{CONF_OPTION_PREFIX_AREA}kitchen"}
    )
    assert result["step_id"] == "area_action"
    result = await pick(home, result, "remove_area_confirm")
    await pick(home, result, "confirm_remove_area")
    assert "kitchen" not in stored(entry)
    assert "office" in stored(entry)


@pytest.mark.parametrize(
    "steps",
    [
        ("edit_basics",),
        ("edit_motion",),
        ("edit_behavior",),
        ("edit_sensors",),
        ("edit_sensors", "edit_sensors_media"),
    ],
)
async def test_a_deleted_room_is_named_by_its_id_on_every_edit_page(
    home: HomeAssistant,  # noqa: F811
    steps: tuple[str, ...],
) -> None:
    """Never "New Area", which reads as if another area were being added (#1185)."""
    entry = await set_up(home, area("office"), area("kitchen"))
    ar.async_get(home).async_delete("kitchen")
    await home.async_block_till_done()

    result = await open_area(home, entry, "kitchen")
    for step in steps:
        result = await pick(home, result, step)

    assert result["description_placeholders"]["area_name"] == "kitchen"


async def test_an_area_removed_during_a_learning_reset_is_not_reset(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Confirming for an area that has gone closes the dialog with a reason."""
    entry = await set_up(home, area("office"), area("kitchen"))
    result = await open_area(home, entry, "kitchen")
    result = await pick(home, result, "reset_learning_confirm")
    home.config_entries.async_remove_subentry(entry, subentry_id(entry, "kitchen"))
    await home.async_block_till_done()

    result = await pick(home, result, "confirm_reset_learning")
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reset_learning_failed"


async def test_cancelling_a_reset_of_a_removed_area_returns_to_the_first_menu(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """There is no area menu left to go back to."""
    entry = await set_up(home, area("office"), area("kitchen"))
    result = await open_area(home, entry, "kitchen")
    result = await pick(home, result, "reset_learning_confirm")
    home.config_entries.async_remove_subentry(entry, subentry_id(entry, "kitchen"))
    await home.async_block_till_done()

    result = await pick(home, result, "cancel_reset_learning")
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "init"


@pytest.mark.parametrize(
    "step",
    [
        "async_step_area_action",
        "async_step_remove_area",
        "async_step_confirm_remove_area",
        "async_step_reset_learning",
        "async_step_confirm_reset_learning",
        "async_step_cancel_reset_learning",
        "async_step_area_sensors_menu",
    ],
)
async def test_a_step_with_no_area_chosen_returns_to_the_first_menu(
    home: HomeAssistant,  # noqa: F811
    step: str,
) -> None:
    """No menu leads to these without an area, so they are called directly."""
    entry = await set_up(home, area("office"))
    flow = AreaOccupancyOptionsFlow()
    flow.hass = home
    flow.handler = entry.entry_id

    result = await getattr(flow, step)()
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "init"
