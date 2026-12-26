"""``quality_scale.yaml`` covers every rule, and the manifest claims no more.

The rules are Home Assistant's, as of December 2026. When it adds one, add it
here and say where we stand in the YAML file.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from custom_components.area_occupancy import number
from homeassistant.util.yaml import load_yaml_dict

COMPONENT = Path(__file__).parent.parent / "custom_components" / "area_occupancy"
PLATFORMS = ("binary_sensor", "number", "sensor")

TIERS = {
    "bronze": {
        "action-setup",
        "appropriate-polling",
        "brands",
        "common-modules",
        "config-flow",
        "config-flow-test-coverage",
        "dependency-transparency",
        "docs-actions",
        "docs-conditions",
        "docs-high-level-description",
        "docs-installation-instructions",
        "docs-removal-instructions",
        "docs-triggers",
        "entity-event-setup",
        "entity-unique-id",
        "has-entity-name",
        "runtime-data",
        "test-before-configure",
        "test-before-setup",
        "unique-config-entry",
    },
    "silver": {
        "action-exceptions",
        "config-entry-unloading",
        "docs-configuration-parameters",
        "docs-installation-parameters",
        "entity-unavailable",
        "integration-owner",
        "log-when-unavailable",
        "parallel-updates",
        "reauthentication-flow",
        "test-coverage",
    },
    "gold": {
        "devices",
        "diagnostics",
        "discovery",
        "discovery-update-info",
        "docs-data-update",
        "docs-examples",
        "docs-known-limitations",
        "docs-supported-devices",
        "docs-supported-functions",
        "docs-troubleshooting",
        "docs-use-cases",
        "dynamic-devices",
        "entity-category",
        "entity-device-class",
        "entity-disabled-by-default",
        "entity-translations",
        "exception-translations",
        "icon-translations",
        "reconfiguration-flow",
        "repair-issues",
        "stale-devices",
    },
    "platinum": {"async-dependency", "inject-websession", "strict-typing"},
}


def _claimed(tier: str | None) -> set[str]:
    """The rules a tier needs: its own and those of the tiers below."""
    if tier is None:
        return set()
    names = list(TIERS)
    return set().union(*(TIERS[n] for n in names[: names.index(tier) + 1]))


def _rules() -> dict:
    return load_yaml_dict(str(COMPONENT / "quality_scale.yaml"))["rules"]


def test_every_rule_has_a_status() -> None:
    """None missing, none made up, and a reason for any that isn't done."""
    rules = _rules()
    assert set(rules) == _claimed("platinum")
    for name, rule in rules.items():
        if rule != "done":
            assert rule["status"] in ("done", "todo", "exempt"), name
            assert rule["comment"], name


def test_the_manifest_claims_no_more_than_is_done() -> None:
    """A tier needs every rule up to it done, or exempt."""
    tier = json.loads((COMPONENT / "manifest.json").read_text()).get("quality_scale")
    todo = {
        name
        for name, rule in _rules().items()
        if rule != "done" and rule["status"] == "todo"
    }
    assert not _claimed(tier) & todo


@pytest.mark.parametrize("platform", PLATFORMS)
def test_platforms_say_how_many_updates_run_at_once(platform: str) -> None:
    """The parallel-updates rule."""
    tree = ast.parse((COMPONENT / f"{platform}.py").read_text())
    names = {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "PARALLEL_UPDATES" in names


def test_thresholds_are_saved_one_at_a_time() -> None:
    """Each saves the configuration, so two at once could lose one."""
    assert number.PARALLEL_UPDATES == 1


def test_icons_are_in_the_icons_file() -> None:
    """The icon-translations rule: each entity and action, and none in code."""
    icons = json.loads((COMPONENT / "icons.json").read_text())
    strings = json.loads((COMPONENT / "strings.json").read_text())
    for platform, entities in strings["entity"].items():
        assert set(icons["entity"][platform]) == set(entities)
    assert set(icons["services"]) == set(strings["services"])
    # The ones that say something: each follows its entity's state.
    occupancy = icons["entity"]["binary_sensor"]["occupancy_status"]
    assert occupancy["default"] == "mdi:home-outline"
    assert occupancy["state"] == {"on": "mdi:home-account"}
    health = icons["entity"]["sensor"]["sensor_health"]
    assert health["range"] == {"0": "mdi:heart-pulse", "1": "mdi:alert-circle"}
    accuracy = icons["entity"]["sensor"]["accuracy"]
    assert accuracy["state"] == {"unknown": "mdi:school-outline"}
    for platform in (*PLATFORMS, "carried_sensor"):
        source = (COMPONENT / f"{platform}.py").read_text()
        assert "_attr_icon" not in source
        assert "def icon(" not in source
