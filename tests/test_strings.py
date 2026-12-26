"""The user-facing strings match what the flows actually render.

Home Assistant silently falls back to the raw config key when a section,
field or error has no string, so a gap here is invisible in tests and only
shows up as ``custom_binary_sensors`` where a label should be. These checks
walk the real flow constants rather than a copy of them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from custom_components.area_occupancy.flow.schemas import (
    SENSOR_GROUPS,
    create_global_settings_schema,
)

COMPONENT = (
    Path(__file__).resolve().parent.parent / "custom_components" / "area_occupancy"
)
STRINGS = COMPONENT / "strings.json"
TRANSLATIONS = COMPONENT / "translations/en.json"

# Every flow scope that renders the sectioned sensors step. The subentry
# flow is the one users reach from the integration page, so a gap there is
# the most visible of the three.
SENSOR_STEP_SCOPES: tuple[tuple[str, ...], ...] = (
    ("config", "step", "area_sensors"),
    ("options", "step", "area_sensors"),
    ("config_subentries", "area", "step", "area_sensors"),
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dig(data: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    for key in path:
        data = data[key]
    return data


def _flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for key, value in data.items():
            out.update(_flatten(value, f"{prefix}.{key}"))
        return out
    return {prefix: data}


class TestSensorSections:
    """Each sensor group needs a section string in every flow that shows it."""

    @pytest.mark.parametrize("scope", SENSOR_STEP_SCOPES)
    def test_every_group_has_a_section(self, scope: tuple[str, ...]) -> None:
        sections = _dig(_load(STRINGS), scope)["sections"]
        assert set(SENSOR_GROUPS) <= set(sections), (
            f"{'.'.join(scope)} is missing sections for "
            f"{sorted(set(SENSOR_GROUPS) - set(sections))}"
        )

    @pytest.mark.parametrize("scope", SENSOR_STEP_SCOPES)
    def test_every_section_is_a_real_group(self, scope: tuple[str, ...]) -> None:
        sections = _dig(_load(STRINGS), scope)["sections"]
        assert set(sections) <= set(SENSOR_GROUPS), (
            f"{'.'.join(scope)} has sections for groups the flow never "
            f"renders: {sorted(set(sections) - set(SENSOR_GROUPS))}"
        )

    @pytest.mark.parametrize("scope", SENSOR_STEP_SCOPES)
    def test_every_field_is_labelled(self, scope: tuple[str, ...]) -> None:
        for name, section in _dig(_load(STRINGS), scope)["sections"].items():
            assert section.get("name"), f"{'.'.join(scope)}.{name} has no name"
            assert section.get("data"), f"{'.'.join(scope)}.{name} has no labels"


class TestGlobalSettings:
    """Each field of the global settings form is labelled and described."""

    def test_every_field_has_a_label_and_a_description(self) -> None:
        step = _dig(_load(STRINGS), ("options", "step", "global_settings"))
        fields = {str(key) for key in create_global_settings_schema({}).schema}
        assert fields <= set(step["data"]), (
            f"global_settings has no label for {sorted(fields - set(step['data']))}"
        )
        assert fields <= set(step["data_description"]), (
            "global_settings has no description for "
            f"{sorted(fields - set(step['data_description']))}"
        )


def _undescribed(data: Any, path: str = "") -> list[str]:
    if not isinstance(data, dict):
        return []
    found = [
        f"{path}.{field}"
        for field in data.get("data", {})
        if not data.get("data_description", {}).get(field)
    ]
    for key, value in data.items():
        if key not in ("data", "data_description"):
            found += _undescribed(value, f"{path}.{key}")
    return found


@pytest.mark.parametrize("language", ["de", "en", "fr", "nl", "tr"])
class TestEveryLanguage:
    """Every language has every string, and every field says what it's for."""

    def test_nothing_missing(self, language: str) -> None:
        translated = _load(COMPONENT / f"translations/{language}.json")
        assert set(_flatten(translated)) == set(_flatten(_load(STRINGS)))

    def test_every_field_is_described(self, language: str) -> None:
        translated = _load(COMPONENT / f"translations/{language}.json")
        flows = ("config", "options", "config_subentries")
        assert not _undescribed({flow: translated[flow] for flow in flows})


class TestTranslationsMatchStrings:
    """``translations/en.json`` is generated from ``strings.json``."""

    def test_identical(self) -> None:
        assert _flatten(_load(STRINGS)) == _flatten(_load(TRANSLATIONS)), (
            "translations/en.json has drifted from strings.json"
        )
