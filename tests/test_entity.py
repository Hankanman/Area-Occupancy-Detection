"""The base every entity shares, and the names its unique ids are made from."""

from __future__ import annotations

from collections.abc import Iterator

from custom_components.area_occupancy import (  # noqa: F401 - defines the classes
    binary_sensor,
    carried_sensor,
    number,
    sensor,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.entity import AreaOccupancyEntity
from custom_components.area_occupancy.sensor import PriorsSensor


def _entity_classes(base: type = AreaOccupancyEntity) -> Iterator[type]:
    for cls in base.__subclasses__():
        yield cls
        yield from _entity_classes(cls)


def test_the_names_in_unique_ids_never_change() -> None:
    """A changed one is another entity to Home Assistant, without its history.

    Add a line for a new entity. Never edit one, whatever the entity is called.
    """
    bases = {
        "AreaInputEntity",
        "AreaOccupancyCoordinatorEntity",
        "AreaOccupancySensorBase",
    }
    # Each class needs a name of its own: an inherited one is another's id.
    found = {
        cls.__name__: vars(cls).get("_id_name")
        for cls in _entity_classes()
        if cls.__name__ not in bases
    }
    assert found == {
        "AccuracySensor": "Accuracy",
        "ActivityConfidenceSensor": "Activity Confidence",
        "CarriedDevicesSensor": "Carried devices",
        "DecaySensor": "Decay Status",
        "DetectedActivitySensor": "Detected Activity",
        "EnvironmentalConfidenceSensor": "Environmental Confidence",
        "EvidenceSensor": "Evidence",
        "ForecastSensor": "Occupancy Forecast",
        "Occupancy": "Occupancy Status",
        "PresenceProbabilitySensor": "Presence Confidence",
        "PriorsSensor": "Prior Probability",
        "ProbabilitySensor": "Occupancy Probability",
        "SensorHealthSensor": "Sensor Health",
        "SleepPresenceSensor": "Sleeping",
        "Threshold": "Occupancy Threshold",
        "WaspInBoxSensor": "Wasp in Box",
    }


def test_the_unique_id_is_the_entry_the_area_and_the_name(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    name = coordinator.get_area_names()[0]
    area = coordinator.get_area(name)
    assert area is not None
    handle = coordinator.get_area_handle(name)
    assert PriorsSensor(area_handle=handle).unique_id == (
        f"{coordinator.entry_id}_{area.config.area_id}_prior_probability"
    )
    assert PriorsSensor(all_areas=coordinator.zones.all_areas()).unique_id == (
        f"{coordinator.entry_id}_all_areas_prior_probability"
    )
