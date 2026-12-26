"""Tests for the kind suggested for a placed device (#935)."""

from __future__ import annotations

import pytest

from custom_components.area_occupancy.floor_plan.device_kind import (
    SENSING_DEFAULTS,
    DeviceFacts,
    suggest_kind,
)


@pytest.mark.parametrize(
    ("entities", "radios", "sensing", "kind"),
    [
        ([("camera", None), ("light", None)], [], None, "camera"),
        ([("binary_sensor", "door")], [], None, "door"),
        ([("cover", "garage")], [], None, "door"),
        ([("binary_sensor", "window")], [], None, "window"),
        ([("binary_sensor", "window"), ("climate", None)], [], None, "environment"),
        ([("binary_sensor", "door"), ("switch", None)], [], None, "other"),
        ([("binary_sensor", "opening")], [], None, "other"),
        ([("binary_sensor", "occupancy")], [], "motion", "motion"),
        ([("binary_sensor", "motion"), ("light", None)], [], "motion", "motion"),
        ([("binary_sensor", "motion")], [], "presence", "presence"),
        ([("binary_sensor", "moving")], [], None, "motion"),
        ([("media_player", None)], [], None, "media"),
        ([("light", None), ("sensor", "power")], [], None, "light"),
        ([("sensor", "temperature")], [], None, "environment"),
        ([("sensor", "temperature"), ("switch", None)], [], None, "other"),
        ([("sensor", "pressure"), ("device_tracker", None)], [], "presence", "other"),
        ([], ["bluetooth_proxy"], None, "bluetooth_proxy"),
        ([("switch", None)], ["bluetooth_proxy"], None, "other"),
        ([], ["zwave"], None, "other"),
    ],
)
def test_suggested_kinds(
    entities: list[tuple[str, str | None]],
    radios: list[str],
    sensing: str | None,
    kind: str,
) -> None:
    assert suggest_kind(DeviceFacts(entities, radios, sensing=sensing)) == kind


def test_assumed_cones() -> None:
    """The field of view (degrees) and range (m) #938 assumes by kind."""
    assert SENSING_DEFAULTS == {
        "motion": (110, 7),
        "presence": (120, 6),
        "camera": (90, 10),
    }
