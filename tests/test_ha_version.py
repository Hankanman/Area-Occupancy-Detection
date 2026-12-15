"""Tests for the supported-Home Assistant check (_ha_version.py)."""

import pytest

from custom_components.area_occupancy._ha_version import ensure_supported
from custom_components.area_occupancy.const import MIN_HA_VERSION


@pytest.mark.parametrize("version", ["2026.10.4", "2026.9.0", "2025.12.1"])
def test_older_home_assistant_is_refused_with_a_clear_message(version: str) -> None:
    with pytest.raises(ImportError, match=f"needs Home Assistant {MIN_HA_VERSION}"):
        ensure_supported(version)


@pytest.mark.parametrize("version", [MIN_HA_VERSION, "2026.11.3", "2026.12.0b1"])
def test_supported_home_assistant_loads(version: str) -> None:
    ensure_supported(version)
