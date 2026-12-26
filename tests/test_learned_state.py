"""Saved learned state: renames and what comes back from the Store."""

from __future__ import annotations

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.learning.learned_state import (
    LearnedState,
    restore_entity,
)
from homeassistant.core import HomeAssistant

OLD, NEW = "sensor.old_temperature", "sensor.new_temperature"


def test_a_rename_moves_the_saved_state_to_the_new_id(hass: HomeAssistant) -> None:
    """So a restart before the next save still finds what was learned."""
    state = LearnedState(hass, "entry")
    state.areas = {
        "office": {
            "entities": {OLD: {"prob_given_true": 0.7}},
            "correlations": {OLD: 0.4},
            "registry_ids": {OLD: "abc"},
            "entity_ids": [OLD, "binary_sensor.motion"],
        }
    }

    state.rename_entity(OLD, NEW)

    saved = state.areas["office"]
    assert saved["entities"] == {NEW: {"prob_given_true": 0.7}}
    assert saved["correlations"] == {NEW: 0.4}
    assert saved["registry_ids"] == {NEW: "abc"}
    assert saved["entity_ids"] == ["binary_sensor.motion", NEW]


def test_learned_curves_come_back_only_when_whole(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Four finite numbers make the curves; anything less clears them."""
    area = next(iter(coordinator.areas.values()))
    entity = next(
        e
        for e in area.entities.entities.values()
        if e.type.input_type == InputType.TEMPERATURE
    )

    restore_entity(entity, {"gaussian": [21.0, 1.0, 18.0, 2.0]})
    assert entity.learned_gaussian_params is not None
    assert entity.learned_gaussian_params.mean_occupied == 21.0
    assert entity.learned_gaussian_params.std_unoccupied == 2.0

    restore_entity(entity, {"gaussian": [21.0, 1.0, None, 2.0]})
    assert entity.learned_gaussian_params is None
