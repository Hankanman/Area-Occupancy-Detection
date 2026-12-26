"""Sensors that only repeat AOD's own answer (#925)."""

from __future__ import annotations

from typing import Any

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.entity import Entity
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.health.feedback import own_source
from custom_components.area_occupancy.health.monitor import (
    HealthIssueType,
    HealthMonitor,
)
from custom_components.area_occupancy.panel.discover import _entity_areas
from homeassistant.const import STATE_ON
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    entity_registry as er,
    floor_registry as fr,
    issue_registry as ir,
)
from homeassistant.util import dt as dt_util


@pytest.fixture
def aod(hass: HomeAssistant) -> MockConfigEntry:
    """The entry AOD's own entities belong to."""
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    return entry


def _own(
    hass: HomeAssistant, aod: MockConfigEntry, device: str, answer: str, domain: str
) -> str:
    return (
        er.async_get(hass)
        .async_get_or_create(
            domain, DOMAIN, f"{aod.entry_id}_{device}_{answer}", config_entry=aod
        )
        .entity_id
    )


def _helper(hass: HomeAssistant, domain: str, options: dict[str, Any]) -> str:
    entry = MockConfigEntry(domain=domain, options=options)
    entry.add_to_hass(hass)
    return (
        er.async_get(hass)
        .async_get_or_create(
            "binary_sensor", domain, entry.entry_id, config_entry=entry
        )
        .entity_id
    )


def test_only_the_rooms_own_answer_is_a_loop(
    hass: HomeAssistant, aod: MockConfigEntry
) -> None:
    floor = fr.async_get(hass).async_create("Ground")
    study = ar.async_get(hass).async_create("Study", floor_id=floor.floor_id)

    def loop(device: str, answer: str, domain: str = "binary_sensor") -> bool:
        own = _own(hass, aod, device, answer, domain)
        return own_source(hass, own, study.id) == own

    assert loop(study.id, "occupancy_status")
    assert loop(study.id, "occupancy_probability", "sensor")
    assert loop("all_areas", "occupancy_status")
    assert loop(study.id, "detected_activity", "sensor")
    assert loop(f"floor_{floor.floor_id}", "occupancy_status")
    assert not loop("kitchen", "occupancy_status")
    assert not loop("floor_upstairs", "occupancy_status")
    assert not loop(study.id, "occupancy_threshold", "number")
    assert not loop(study.id, "carried_devices")


@pytest.mark.parametrize("attribute", ["entity_id", "presence_sensors"])
def test_a_copy_is_found_through_others(
    hass: HomeAssistant, aod: MockConfigEntry, attribute: str
) -> None:
    own = _own(hass, aod, "study", "occupancy_status", "binary_sensor")
    # The two groups name each other, which must not go round for ever.
    hass.states.async_set(
        "binary_sensor.inner", "on", {attribute: ["binary_sensor.outer", own]}
    )
    hass.states.async_set(
        "binary_sensor.outer", "on", {"entity_id": ["light.x", "binary_sensor.inner"]}
    )
    assert own_source(hass, "binary_sensor.outer", "study") == own
    assert own_source(hass, "light.x", "study") is None
    # Nor when the ring holds nothing of AOD's.
    hass.states.async_set("light.a", "on", {"entity_id": ["light.b"]})
    hass.states.async_set("light.b", "on", {"entity_id": ["light.a"]})
    assert own_source(hass, "light.a", "study") is None


def test_helpers_are_read_and_other_integrations_are_not(
    hass: HomeAssistant, aod: MockConfigEntry
) -> None:
    own = _own(hass, aod, "study", "occupancy_status", "binary_sensor")
    template = {"state": f"{{{{ is_state('{own}', 'on') }}}}"}
    assert own_source(hass, _helper(hass, "template", template), "study") == own
    by_id = er.async_get(hass).async_get(own)
    assert by_id is not None
    trend = _helper(hass, "trend", {"entity_id": by_id.id})
    assert own_source(hass, trend, "study") == own
    assert own_source(hass, _helper(hass, "test", template), "study") is None
    unrelated = {"state": "{{ is_state('binary_sensor.door', 'on') }}"}
    assert own_source(hass, _helper(hass, "template", unrelated), "study") is None


def test_only_what_can_keep_a_helper_on_counts(
    hass: HomeAssistant, aod: MockConfigEntry
) -> None:
    own = _own(hass, aod, "study", "occupancy_status", "binary_sensor")

    def follows(domain: str, options: dict[str, Any]) -> bool:
        return own_source(hass, _helper(hass, domain, options), "study") == own

    pir = "{{ is_state('binary_sensor.pir', 'on') }}"
    assert not follows(
        "template", {"state": pir, "availability": f"{{{{ has_value('{own}') }}}}"}
    )
    assert not follows("template", {"state": pir, "turn_on": [{"entity_id": own}]})
    assert follows("template", {"state": f"{{{{ states.{own}.state == 'on' }}}}"})
    members = {"entities": [own, "binary_sensor.pir"]}
    assert follows("group", {**members, "all": False})
    assert not follows("group", {**members, "all": True})


def _motion(entity_id: str, state: str = STATE_ON) -> Entity:
    return Entity(
        entity_id=entity_id,
        type=EntityType(input_type=InputType.MOTION, weight=0.5, active_states=["on"]),
        prob_given_true=0.9,
        prob_given_false=0.1,
        decay=Decay(half_life=300),
        state_provider=lambda _: type("S", (), {"state": state})(),
        last_updated=dt_util.utcnow(),
        previous_evidence=True,
    )


async def test_a_copy_is_a_repair_until_it_stops_following(
    hass: HomeAssistant, aod: MockConfigEntry
) -> None:
    own = _own(hass, aod, "study", "occupancy_status", "binary_sensor")
    copy = "binary_sensor.area_study"
    hass.states.async_set(copy, "on", {"presence_sensors": [own]})
    monitor = HealthMonitor("Study", "study", hass)
    # Another room following the study's sensor is no loop.
    elsewhere = HealthMonitor("Kitchen", "kitchen", hass)
    assert elsewhere.check_health({copy: _motion(copy)}) == []

    issues = monitor.check_health({copy: _motion(copy)})

    assert [i.issue_type for i in issues] == [HealthIssueType.FEEDBACK_LOOP]
    assert own in issues[0].details
    repair = next(iter(ir.async_get(hass).issues.values()))
    assert repair.translation_key == "sensor_health_feedback_loop"
    assert repair.translation_placeholders is not None
    assert repair.translation_placeholders["source"] == own

    # Offline it doesn't say what it follows, but the finding stands.
    hass.states.async_set(copy, "unavailable")
    assert monitor.check_health({copy: _motion(copy, "unavailable")}) == issues

    hass.states.async_set(copy, "on", {"presence_sensors": ["binary_sensor.pir"]})
    assert monitor.check_health({copy: _motion(copy)}) == []
    assert not ir.async_get(hass).issues


def test_copies_are_not_proposed(hass: HomeAssistant, aod: MockConfigEntry) -> None:
    own = _own(hass, aod, "study", "occupancy_status", "binary_sensor")
    copy = _helper(hass, "group", {"entities": [own]})
    plain = _helper(hass, "group", {"entities": ["binary_sensor.pir"]})
    magic = _helper(hass, "magic_areas", {})
    # Following a setting of AOD's is not following its answer.
    threshold = _own(hass, aod, "study", "occupancy_threshold", "number")
    setting = _helper(hass, "threshold", {"entity_id": threshold})
    offered = _entity_areas(hass)
    assert {plain, setting} <= offered.keys()
    assert not {own, copy, magic} & offered.keys()
