"""No entity may give the recorder a new attribute row on every tick (#894)."""

from datetime import timedelta
import json

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed

from custom_components.area_occupancy.const import CONF_VERSION, DOMAIN
from custom_components.area_occupancy.sensor import AreaOccupancySensorBase
from homeassistant.components.recorder import Recorder
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import (
    area_registry as ar,
    entity_registry as er,
    floor_registry as fr,
)

LOUNGE_MOTION = "binary_sensor.lounge_motion"
LOUNGE_DOOR = "binary_sensor.lounge_door"
HALL_MOTION = "binary_sensor.hall_motion"

# Ten minutes of 10 s ticks. A list or figure that moves every tick gives
# dozens of distinct recorded values; nothing else here reaches this many.
TICKS = 60
MOST_ATTRIBUTE_ROWS = 14


# The recorder must be set up before ``hass``; these conftest fixtures are
# autouse and would set it up first. The last two would stop the real
# integration's refreshes and tick.
@pytest.fixture(autouse=True)
def coordinator() -> None:
    """Not needed: the integration is set up for real."""


@pytest.fixture(autouse=True)
def ensure_config_entries_have_state() -> None:
    """Not needed: the integration is set up for real."""


@pytest.fixture(autouse=True)
def mock_frame_helper() -> None:
    """Not needed: the integration is set up for real."""


@pytest.fixture(autouse=True)
def mock_data_update_coordinator_debouncer() -> None:
    """The real debouncer."""


@pytest.fixture(autouse=True)
def mock_track_point_in_time_globally() -> None:
    """The real decay tick."""


def _recorded(state: State) -> str:
    """The attributes the recorder keeps of a state, as it works them out."""
    unrecorded = (state.state_info or {}).get("unrecorded_attributes", frozenset())
    return json.dumps(
        {k: v for k, v in state.attributes.items() if k not in unrecorded},
        sort_keys=True,
        default=str,
    )


async def test_no_attribute_row_per_tick(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    enable_custom_integrations: None,
    freezer: FrozenDateTimeFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    freezer.move_to("2026-12-22 14:00:05+00:00")
    # Every entity, the disabled-by-default ones included.
    monkeypatch.setattr(
        AreaOccupancySensorBase,
        "entity_registry_enabled_default",
        property(lambda self: True),
    )
    floor = fr.async_get(hass).async_create("Ground")
    subentries: list[ConfigSubentryData] = []
    for name, data in (
        (
            "Lounge",
            {
                "motion_sensors": [LOUNGE_MOTION],
                "door_sensors": [LOUNGE_DOOR],
                "closed_door_hold": True,
            },
        ),
        ("Hall", {"motion_sensors": [HALL_MOTION]}),
    ):
        area = ar.async_get(hass).async_create(name, floor_id=floor.floor_id)
        subentries.append(
            ConfigSubentryData(
                data={"area_id": area.id, "purpose": "social", **data},
                subentry_type="area",
                title=name,
                unique_id=area.id,
            )
        )
    for entity_id in (LOUNGE_MOTION, LOUNGE_DOOR, HALL_MOTION):
        hass.states.async_set(entity_id, "off")
    entry = MockConfigEntry(
        domain=DOMAIN, version=CONF_VERSION, data={}, subentries_data=subentries
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    # A busy house nudging both priors (#690), each on its own rhythm.
    tick = 0
    monkeypatch.setattr(
        entry.runtime_data.household.context,
        "factor_for",
        lambda name: 0.1 * (tick // 2 % 5 if name == "Hall" else tick // 3 % 4),
    )
    entity_ids = [
        e.entity_id
        for e in er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
    ]
    rows: dict[str, set[str]] = {entity_id: set() for entity_id in entity_ids}
    listed: set[str] = set()

    for tick in range(TICKS):
        # Motion for two minutes, then decay.
        state = "on" if tick < 12 else "off"
        hass.states.async_set(LOUNGE_MOTION, state)
        hass.states.async_set(HALL_MOTION, state)
        await hass.async_block_till_done()
        freezer.tick(timedelta(seconds=10))
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        for entity_id in entity_ids:
            if (current := hass.states.get(entity_id)) is None:
                continue
            rows[entity_id].add(_recorded(current))
            listed.update(
                key for key in ("decaying", "areas") if current.attributes.get(key)
            )

    # The lists are still on the live entities, and every entity was seen.
    assert listed == {"decaying", "areas"}
    assert all(rows.values()), [e for e, seen in rows.items() if not seen]
    assert {
        e: len(seen) for e, seen in rows.items() if len(seen) > MOST_ATTRIBUTE_ROWS
    } == {}
    assert await hass.config_entries.async_unload(entry.entry_id)
