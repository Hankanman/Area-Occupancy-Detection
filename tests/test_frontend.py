"""Tests for the bundled time-priors Lovelace card registration (issue #559)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import AsyncMock, Mock, patch

import pytest

import custom_components.area_occupancy as aod_init
from custom_components.area_occupancy import async_setup
from custom_components.area_occupancy.const import (
    DOMAIN,
    FRONTEND_DIR,
    FRONTEND_REGISTERED_KEY,
    FRONTEND_URL_BASE,
    ICONS_FILENAME,
    TIME_PRIORS_CARD_FILENAME,
)
from custom_components.area_occupancy.panel import PANEL_ICON
from homeassistant.core import HomeAssistant

COMPONENT_DIR = Path(aod_init.__file__).parent
CARD_URL = f"{FRONTEND_URL_BASE}/{TIME_PRIORS_CARD_FILENAME}"
ICONS_URL = f"{FRONTEND_URL_BASE}/{ICONS_FILENAME}"


@pytest.fixture
def frontend_mocks(hass: HomeAssistant):
    """Stub the http/frontend APIs async_setup talks to."""
    hass.http = Mock()
    hass.http.async_register_static_paths = AsyncMock()
    integration = Mock(version="2026.9.99")
    with (
        patch.object(aod_init, "add_extra_js_url") as add_js,
        patch.object(
            aod_init, "async_get_integration", AsyncMock(return_value=integration)
        ),
    ):
        yield hass.http.async_register_static_paths, add_js


async def test_registers_static_path_for_bundled_card(
    hass: HomeAssistant, frontend_mocks
) -> None:
    """The static path points at the card file shipped inside the integration."""
    register, _ = frontend_mocks

    assert await async_setup(hass, {}) is True

    register.assert_awaited_once()
    (configs,) = register.await_args.args
    by_url = {config.url_path: config for config in configs}
    assert set(by_url) == {CARD_URL, ICONS_URL}
    config = by_url[CARD_URL]
    assert Path(config.path) == COMPONENT_DIR / FRONTEND_DIR / TIME_PRIORS_CARD_FILENAME
    assert all(config.cache_headers is True for config in configs)


async def test_registers_icon_set_for_the_sidebar(
    hass: HomeAssistant, frontend_mocks
) -> None:
    """The `aod` icon set is served and loaded next to the card (#860)."""
    register, _ = frontend_mocks

    assert await async_setup(hass, {}) is True

    (configs,) = register.await_args.args
    config = next(c for c in configs if c.url_path == ICONS_URL)
    assert Path(config.path) == COMPONENT_DIR / FRONTEND_DIR / ICONS_FILENAME


async def test_registers_versioned_js_urls_once(
    hass: HomeAssistant, frontend_mocks
) -> None:
    """Each extra module URL carries the integration version and is added once."""
    register, add_js = frontend_mocks

    assert await async_setup(hass, {}) is True
    assert await async_setup(hass, {}) is True

    assert [call.args for call in add_js.call_args_list] == [
        (hass, f"{CARD_URL}?v=2026.9.99"),
        (hass, f"{ICONS_URL}?v=2026.9.99"),
    ]
    register.assert_awaited_once()
    assert hass.data[FRONTEND_REGISTERED_KEY] is True


async def test_missing_card_file_warns_and_setup_continues(
    hass: HomeAssistant, frontend_mocks, caplog: pytest.LogCaptureFixture
) -> None:
    """A missing card file is logged and skipped; the icon set still loads."""
    register, add_js = frontend_mocks

    with (
        patch.object(aod_init, "TIME_PRIORS_CARD_FILENAME", "does-not-exist.js"),
        caplog.at_level(logging.WARNING, logger=aod_init.__name__),
    ):
        assert await async_setup(hass, {}) is True

    (configs,) = register.await_args.args
    assert [config.url_path for config in configs] == [ICONS_URL]
    add_js.assert_called_once_with(hass, f"{ICONS_URL}?v=2026.9.99")
    assert "Time-priors card not found" in caplog.text


async def test_missing_files_register_nothing(
    hass: HomeAssistant, frontend_mocks, caplog: pytest.LogCaptureFixture
) -> None:
    """With nothing to serve, setup still succeeds and nothing is registered."""
    register, add_js = frontend_mocks

    with (
        patch.object(aod_init, "TIME_PRIORS_CARD_FILENAME", "does-not-exist.js"),
        patch.object(aod_init, "ICONS_FILENAME", "does-not-exist-either.js"),
        caplog.at_level(logging.WARNING, logger=aod_init.__name__),
    ):
        assert await async_setup(hass, {}) is True

    register.assert_not_awaited()
    add_js.assert_not_called()
    assert FRONTEND_REGISTERED_KEY not in hass.data
    assert "Icon set not found" in caplog.text


def test_icon_set_ships_and_matches_the_panel() -> None:
    """The icon the sidebar asks for is the one the script registers."""
    source = (COMPONENT_DIR / FRONTEND_DIR / ICONS_FILENAME).read_text(encoding="utf-8")
    prefix, name = PANEL_ICON.split(":")
    assert f"window.customIconsets.{prefix} = " in source
    assert re.search(rf"^  {name}:$", source, re.MULTILINE)


def test_card_ships_inside_integration() -> None:
    """The card lives in the integration package so the release zip carries it."""
    card = COMPONENT_DIR / FRONTEND_DIR / TIME_PRIORS_CARD_FILENAME
    assert card.is_file()
    source = card.read_text(encoding="utf-8")
    # A second load (old manual /local resource + bundled URL) must not throw.
    assert "if (customElements.get(CARD_TAG)) return;" in source
    # Loaded as an extra module the card can define itself before the
    # frontend patches CustomElementRegistry, which hides that definition from
    # Lovelace ("Configuration error"); it registers again after the patch.
    assert 'customElements.whenDefined("home-assistant").then(registerCard)' in source


MONDAY_FIRST = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Both weekly heatmaps label their rows from the same kind of DAYS initialiser.
HEATMAP_SOURCES = [
    pytest.param(Path(FRONTEND_DIR) / TIME_PRIORS_CARD_FILENAME, id="time-priors-card"),
    pytest.param(Path(FRONTEND_DIR) / "panel" / "area-occupancy-panel.js", id="panel"),
]


def _days_block(relative_path: Path) -> str:
    """Return a heatmap's DAYS initialiser, which builds its row labels."""
    source = (COMPONENT_DIR / relative_path).read_text(encoding="utf-8")
    match = re.search(
        r"^const DAYS = \(\(\) => \{.*?^\}\)\(\);$", source, re.DOTALL | re.MULTILINE
    )
    assert match, f"DAYS initialiser not found in {relative_path}"
    return match.group(0)


@pytest.mark.parametrize("relative_path", HEATMAP_SOURCES)
def test_weekday_labels_are_formatted_in_utc(relative_path: Path) -> None:
    """The label dates are midnight UTC, so the formatter must use UTC too.

    Formatted in the browser's timezone, midnight Monday UTC is Sunday evening
    anywhere west of UTC, and every row is labelled one day early.
    """
    assert 'timeZone: "UTC"' in _days_block(relative_path)


@pytest.mark.parametrize("relative_path", HEATMAP_SOURCES)
@pytest.mark.parametrize(
    "browser_tz",
    ["America/Chicago", "Pacific/Honolulu", "UTC", "Europe/London", "Asia/Tokyo"],
)
def test_weekday_labels_match_the_data_in_every_timezone(
    relative_path: Path, browser_tz: str
) -> None:
    """Row 0 holds Monday's slots (AOD day 0), so it must be labelled Monday.

    The labels are run through the file's own DAYS initialiser in Node with
    the browser timezone set, then compared with AOD's Monday-first days.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    # Node has a global navigator only from v21; the browser always has one.
    script = (
        "if (typeof navigator === 'undefined') {"
        " globalThis.navigator = { language: 'en-US' }; }\n"
        f"{_days_block(relative_path)}\nprocess.stdout.write(JSON.stringify(DAYS));"
    )
    result = subprocess.run(
        [node, "-e", script],
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "TZ": browser_tz,
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
        },
        timeout=30,
    )
    assert json.loads(result.stdout) == MONDAY_FIRST


def test_manifest_declares_http_and_frontend() -> None:
    """Serving the card needs http and frontend set up before the integration."""
    manifest = json.loads((COMPONENT_DIR / "manifest.json").read_text())
    assert manifest["domain"] == DOMAIN
    assert {"http", "frontend"} <= set(manifest["dependencies"])


def test_floor_plan_layout() -> None:
    """The floor plan's layout rules (tests/frontend/*.test.mjs, in Node).

    Neighbours share a wall for a door, each floor's house is solid and the
    same outline as the others, the garden is behind and the driveway in
    front, stairs are above stairs, and saved rooms (centimetres) are drawn
    as saved.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    # The panel's modules are plain ES modules with no package.json; Node
    # detects that from their syntax only since 22.7.
    version = subprocess.run(
        [node, "--version"], capture_output=True, text=True, check=False
    ).stdout.strip()
    major, minor = (int(p) for p in version.lstrip("v").split(".")[:2])
    if (major, minor) < (22, 7):
        pytest.skip(f"node {version} is too old (22.7 or later)")
    tests = Path(__file__).parent / "frontend"
    result = subprocess.run(
        [node, "--test", *sorted(str(p) for p in tests.glob("*.test.mjs"))],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
