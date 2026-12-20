"""Removing area subentries back to back while the entry reloads (#862).

Removing a subentry reloads the entry. Removing a second one while that
reload runs leaves the coordinator holding an area whose subentry has gone:
the coordinator read the areas before the removal, and the platforms add
entities after it. Home Assistant refuses entities for an unknown subentry
(``entity_platform.async_add_entities``), so the platform setup fails with
"Can't add entities to unknown subentry", until the catch-up reload at the
end of ``async_setup_entry`` loads the areas again.
"""

from __future__ import annotations

from typing import Any

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy import binary_sensor, number, sensor
from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_PURPOSE,
    CONF_THRESHOLD,
    CONF_VERSION,
    CONF_VERSION_MINOR,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError


def _strict_add(entry: MockConfigEntry, added: list[tuple[Any, str | None]]) -> Any:
    """An ``async_add_entities`` that checks the subentry as HA does."""

    def add(
        entities: Any,
        update_before_add: bool = False,
        *,
        config_subentry_id: str | None = None,
    ) -> None:
        if config_subentry_id and config_subentry_id not in entry.subentries:
            raise HomeAssistantError(
                f"Can't add entities to unknown subentry {config_subentry_id} "
                f"of config entry {entry.entry_id}"
            )
        added.extend((entity, config_subentry_id) for entity in entities)

    return add


@pytest.fixture
def two_area_entry(
    hass: HomeAssistant, setup_area_registry: dict[str, str]
) -> MockConfigEntry:
    """A real entry with two area subentries: Living Room and Kitchen."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Area Occupancy Detection",
        unique_id="race_unique_id",
        entry_id="race_entry_id",
        version=CONF_VERSION,
        minor_version=CONF_VERSION_MINOR,
        data={},
        options={},
        subentries_data=[
            ConfigSubentryData(
                data={
                    CONF_AREA_ID: setup_area_registry[name],
                    CONF_PURPOSE: "social",
                    CONF_MOTION_SENSORS: [f"binary_sensor.{key}_motion"],
                    CONF_THRESHOLD: 60.0,
                },
                subentry_type=SUBENTRY_TYPE_AREA,
                title=name,
                unique_id=setup_area_registry[name],
            )
            for name, key in (("Living Room", "living"), ("Kitchen", "kitchen"))
        ],
    )
    entry.add_to_hass(hass)
    return entry


@pytest.mark.parametrize("platform", [binary_sensor, sensor, number])
async def test_platform_skips_an_area_whose_subentry_was_removed(
    hass: HomeAssistant, two_area_entry: MockConfigEntry, platform: Any
) -> None:
    """A subentry removed after the coordinator read the areas is skipped.

    The other area's entities are still added, and the catch-up reload
    (tested in test_init) drops the stale area afterwards.
    """
    coordinator = AreaOccupancyCoordinator(hass, two_area_entry)
    await coordinator.setup()
    assert len(coordinator.get_area_names()) == 2
    two_area_entry.runtime_data = coordinator

    # The second removal lands after the coordinator was built.
    kitchen = next(
        sid for sid, sub in two_area_entry.subentries.items() if sub.title == "Kitchen"
    )
    object.__setattr__(
        two_area_entry,
        "subentries",
        {sid: s for sid, s in two_area_entry.subentries.items() if sid != kitchen},
    )

    added: list[tuple[Any, str | None]] = []
    await platform.async_setup_entry(
        hass, two_area_entry, _strict_add(two_area_entry, added)
    )

    living = next(iter(two_area_entry.subentries))
    per_area = [
        (e, sub)
        for e, sub in added
        if e._area_name in ("Living Room", "Kitchen")  # noqa: SLF001
    ]
    assert per_area, "the remaining area's entities should still be added"
    # Nothing for the removed area, and the remaining area's entities under
    # its own subentry; aggregates (All Areas, floors) stay on the entry.
    assert all(e._area_name == "Living Room" for e, _ in per_area)  # noqa: SLF001
    assert all(sub == living for _, sub in per_area)
    aggregates = [sub for e, sub in added if (e, sub) not in per_area]
    if platform is not number:  # number adds per-area entities only
        assert aggregates, "the All Areas entities should still be added"
    assert all(sub is None for sub in aggregates)
