"""People for sleep tracking, managed from the options dialog (#1157)."""

from __future__ import annotations

from typing import Any

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import (
    CONF_PEOPLE,
    CONF_PERSON_CONFIDENCE_THRESHOLD,
    CONF_PERSON_DEVICE_TRACKER,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PERSON_SLEEP_SENSORS,
)
from custom_components.area_occupancy.flow.options import AreaOccupancyOptionsFlow
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from .flow_setup import (  # noqa: F401
    area,
    coordinator,
    ensure_config_entries_have_state,
    home,
    mock_data_update_coordinator_debouncer,
    mock_frame_helper,
    mock_realistic_config_entry,
    mock_track_point_in_time_globally,
    pick,
    set_up,
    start_options,
    submit,
    suggested,
)

ALEX: dict[str, Any] = {
    CONF_PERSON_ENTITY: "person.alex",
    CONF_PERSON_SLEEP_SENSORS: ["sensor.alex_sleep"],
    CONF_PERSON_SLEEP_AREA: "office",
    CONF_PERSON_CONFIDENCE_THRESHOLD: 75,
}
SAM: dict[str, Any] = {
    CONF_PERSON_ENTITY: "person.sam",
    CONF_PERSON_SLEEP_SENSORS: ["binary_sensor.sam_sleep"],
    CONF_PERSON_SLEEP_AREA: "kitchen",
    CONF_PERSON_CONFIDENCE_THRESHOLD: 60,
}


async def _set_up_people(
    hass: HomeAssistant, *people: dict[str, Any]
) -> MockConfigEntry:
    hass.states.async_set("person.alex", "home", {"friendly_name": "Alex"})
    return await set_up(
        hass, area("office"), options={CONF_PEOPLE: [dict(p) for p in people]}
    )


async def _people_list(hass: HomeAssistant, entry: MockConfigEntry) -> Any:
    result = await pick(hass, await start_options(hass, entry), "manage_people")
    assert result["step_id"] == "manage_people"
    return result


async def _open_person(hass: HomeAssistant, entry: MockConfigEntry, index: int) -> Any:
    result = await _people_list(hass, entry)
    result = await submit(hass, result, {"selected_option": f"person_{index}"})
    assert result["step_id"] == "person_action"
    return result


def _labels(result: Any) -> list[str]:
    (selector,) = result["data_schema"].schema.values()
    return [option["label"] for option in selector.config["options"]]


async def test_the_list_names_each_person_and_where_they_sleep(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """Names fall back to the ids when nothing better is known."""
    entry = await _set_up_people(home, ALEX, {**SAM, CONF_PERSON_SLEEP_AREA: "attic"})
    assert _labels(await _people_list(home, entry)) == [
        "Alex → Office (threshold: 75%)",
        "person.sam → attic (threshold: 60%)",
        "Add Person",
    ]


@pytest.mark.parametrize(
    ("missing", "error"),
    [
        ({CONF_PERSON_SLEEP_AREA: ""}, "sleep_area_required"),
        ({CONF_PERSON_ENTITY: "person.alex"}, "person_already_configured"),
    ],
    ids=["no_area", "already_configured"],
)
async def test_a_refused_person_can_be_corrected_and_is_stored(
    home: HomeAssistant,  # noqa: F811
    missing: dict[str, Any],
    error: str,
) -> None:
    """The error keeps what was typed; correcting it adds the person."""
    entry = await _set_up_people(home, ALEX)
    result = await _people_list(home, entry)
    result = await submit(home, result, {"selected_option": "add_person"})
    assert result["step_id"] == "person_config"

    result = await submit(home, result, {**SAM, **missing})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "person_config"
    assert result["errors"] == {"base": error}
    assert suggested(result) == {**SAM, **missing}
    assert entry.options[CONF_PEOPLE] == [ALEX]

    tracker = {CONF_PERSON_DEVICE_TRACKER: "device_tracker.sam_phone"}
    result = await submit(home, result, {**SAM, **tracker})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options == {CONF_PEOPLE: [ALEX, {**SAM, **tracker}]}


async def test_editing_a_person_saved_with_one_sensor_rewrites_them_as_a_list(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The form is filled in from the old key, and only that person changes."""
    old = {**SAM, CONF_PERSON_SLEEP_SENSOR: "binary_sensor.sam_sleep"}
    del old[CONF_PERSON_SLEEP_SENSORS]
    entry = await _set_up_people(home, ALEX, old)

    result = await pick(home, await _open_person(home, entry, 1), "edit_person")
    assert suggested(result) == SAM
    result = await submit(home, result, {**SAM, CONF_PERSON_CONFIDENCE_THRESHOLD: 80})

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options[CONF_PEOPLE] == [
        ALEX,
        {**SAM, CONF_PERSON_CONFIDENCE_THRESHOLD: 80},
    ]


async def test_removing_a_person_keeps_the_others(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The confirmation names the person before they go."""
    entry = await _set_up_people(home, ALEX, SAM)
    result = await pick(
        home, await _open_person(home, entry, 0), "remove_person_confirm"
    )
    assert result["step_id"] == "remove_person"
    assert result["description_placeholders"] == {"person_name": "Alex"}

    result = await pick(home, result, "confirm_remove_person")
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options == {CONF_PEOPLE: [SAM]}


@pytest.mark.parametrize(
    "steps",
    [
        ["remove_person_confirm", "cancel_remove_person"],
        ["cancel_person_action"],
    ],
    ids=["from_the_confirmation", "from_the_person_menu"],
)
async def test_cancelling_keeps_the_person(
    home: HomeAssistant,  # noqa: F811
    steps: list[str],
) -> None:
    """Both ways out lead back to the start of the dialog."""
    entry = await _set_up_people(home, ALEX)
    result = await _open_person(home, entry, 0)
    for step in steps:
        result = await pick(home, result, step)

    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "init"
    assert entry.options[CONF_PEOPLE] == [ALEX]


def _drop_everyone(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    """Another dialog removes the people while this one is open."""
    hass.config_entries.async_update_entry(entry, options={CONF_PEOPLE: []})


async def test_choosing_a_person_who_has_gone_is_refused(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """The list is redrawn with an error, and adding still works."""
    entry = await _set_up_people(home, ALEX)
    result = await _people_list(home, entry)
    _drop_everyone(home, entry)

    result = await submit(home, result, {"selected_option": "person_0"})
    assert result["step_id"] == "manage_people"
    assert result["errors"] == {"base": "invalid_selection"}
    assert _labels(result) == ["Add Person"]

    result = await submit(home, result, {"selected_option": "add_person"})
    result = await submit(home, result, SAM)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options[CONF_PEOPLE] == [SAM]


@pytest.mark.parametrize(
    ("before", "choice"),
    [
        ([], "remove_person_confirm"),
        (["remove_person_confirm"], "confirm_remove_person"),
    ],
    ids=["before_confirming", "while_confirming"],
)
async def test_a_person_who_has_gone_cannot_be_removed_twice(
    home: HomeAssistant,  # noqa: F811
    before: list[str],
    choice: str,
) -> None:
    """The dialog goes back to the start and writes nothing."""
    entry = await _set_up_people(home, ALEX)
    result = await _open_person(home, entry, 0)
    for step in before:
        result = await pick(home, result, step)
    _drop_everyone(home, entry)

    result = await pick(home, result, choice)
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "init"
    assert entry.options == {CONF_PEOPLE: []}


@pytest.mark.parametrize(
    "step", ["async_step_person_action", "async_step_manage_people"]
)
async def test_a_choice_the_form_cannot_send_is_refused(
    home: HomeAssistant,  # noqa: F811
    step: str,
) -> None:
    """The picker only offers valid values, so these are called directly."""
    entry = await _set_up_people(home, ALEX)
    flow = AreaOccupancyOptionsFlow()
    flow.hass = home
    flow.handler = entry.entry_id

    if step == "async_step_person_action":
        result = await flow.async_step_person_action()
        assert result.get("step_id") == "init"
    else:
        result = await flow.async_step_manage_people({"selected_option": "person_x"})
        assert result.get("errors") == {"base": "invalid_selection"}


async def test_someone_without_a_sleep_sensor_can_be_added(
    home: HomeAssistant,  # noqa: F811
) -> None:
    """They say where they sleep, but the room gets no Sleeping sensor."""
    entry = await _set_up_people(home)
    result = await _people_list(home, entry)
    result = await submit(home, result, {"selected_option": "add_person"})
    given = {k: v for k, v in ALEX.items() if k != CONF_PERSON_SLEEP_SENSORS}
    result = await submit(home, result, given)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await home.async_block_till_done(wait_background_tasks=True)

    config = entry.runtime_data.integration_config
    [person] = config.people
    assert (person.person_entity, person.sleep_sensors) == ("person.alex", [])
    assert config.get_people_for_area(person.sleep_area_id) == []
    assert not [e for e in home.states.async_entity_ids() if e.endswith("_sleeping")]
    assert _labels(await _people_list(home, entry))[0] == (
        "Alex → Office (no sleep sensor)"
    )
