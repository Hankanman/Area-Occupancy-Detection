"""Tests for __init__.py module."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy import (
    _async_entry_updated,
    async_remove_entry,
    async_setup_entry,
    async_unload_entry,
)
from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_PURPOSE,
    CONF_VERSION,
    DB_NAME,
    DOMAIN as DOMAIN_CONST,
    PLATFORMS,
    RETIRED_STORES,
    ROOM_TRACKER_STORE_KEY_PREFIX,
    ROOM_TRACKER_STORE_VERSION,
    SEED_DB_NAME,
    SENSOR_HEALTH_IGNORE_STORE_KEY,
    SENSOR_HEALTH_IGNORE_STORE_VERSION,
    WASP_IN_BOX_DEPRECATION_ISSUE,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.purpose import AreaPurpose
from custom_components.area_occupancy.errors import not_ready
from custom_components.area_occupancy.tracker.room_tracker import GROUP_SLEEPING
from custom_components.area_occupancy.utils import loaded_coordinator
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.storage import Store
from tests.conftest import make_area_subentries
from tests.loaded import load


class TestAsyncSetupEntry:
    """Test async_setup_entry function."""

    @pytest.mark.parametrize(
        ("failure_type", "exception_message"),
        [
            ("coordinator_init", "Init failed"),
            ("refresh", "Refresh failed"),
            ("migration", "Migration failed"),
        ],
    )
    async def test_async_setup_entry_failures(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        failure_type: str,
        exception_message: str,
    ) -> None:
        """Test various setup failure scenarios."""
        if failure_type == "coordinator_init":
            with (
                patch(
                    "custom_components.area_occupancy.AreaOccupancyCoordinator",
                    side_effect=Exception(exception_message),
                ),
                pytest.raises(ConfigEntryNotReady),
            ):
                await async_setup_entry(hass, mock_config_entry)

        elif failure_type == "refresh":
            with patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator"
            ) as mock_coordinator_class:
                mock_coordinator = Mock()
                mock_coordinator.async_config_entry_first_refresh = AsyncMock(
                    side_effect=Exception(exception_message)
                )
                # Mock get_area_names to return a list (needed for logging at end of setup)
                mock_coordinator.get_area_names = Mock(return_value=["Test Area"])
                mock_coordinator_class.return_value = mock_coordinator

                with pytest.raises(ConfigEntryNotReady):
                    await async_setup_entry(hass, mock_config_entry)

        elif failure_type == "migration":
            object.__setattr__(mock_config_entry, "version", CONF_VERSION - 1)
            with (
                patch(
                    "custom_components.area_occupancy.__init__.async_migrate_entry",
                    side_effect=Exception(exception_message),
                ),
                pytest.raises(ConfigEntryNotReady),
            ):
                await async_setup_entry(hass, mock_config_entry)

    async def test_setup_reads_the_tracker_defaults_off_the_event_loop(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """The defaults file is read in the executor, before the first refresh."""
        order: list[str] = []
        thread_names: list[str] = []

        def preload() -> None:
            order.append("preload")
            thread_names.append(threading.current_thread().name)

        async def refresh() -> None:
            order.append("refresh")
            raise RuntimeError("stop after the first refresh")

        with (
            patch("custom_components.area_occupancy.preload_defaults", new=preload),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator"
            ) as mock_coordinator_class,
        ):
            mock_coordinator = Mock()
            mock_coordinator.async_config_entry_first_refresh = refresh
            mock_coordinator_class.return_value = mock_coordinator
            with pytest.raises(ConfigEntryNotReady):
                await async_setup_entry(hass, mock_config_entry)

        assert order == ["preload", "refresh"]
        assert thread_names != [threading.main_thread().name]

    async def test_async_setup_entry_success(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test successful setup flow; no database is created (#721)."""
        # A repair left by 2026.11.1's Wasp in Box deprecation (#705).
        ir.async_create_issue(
            hass,
            DOMAIN_CONST,
            WASP_IN_BOX_DEPRECATION_ISSUE,
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=WASP_IN_BOX_DEPRECATION_ISSUE,
        )

        # Use real coordinator to test actual initialization
        coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        # Mock get_area_names to return a list
        coordinator.get_area_names = Mock(return_value=["Test Area"])

        # Mock update listener addition
        mock_add_listener = Mock()

        with (
            patch.object(
                coordinator, "async_config_entry_first_refresh", new=AsyncMock()
            ),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ) as mock_coord,
            patch.object(
                hass.config_entries, "async_forward_entry_setups", new=AsyncMock()
            ) as mock_forward_setups,
            patch.object(mock_config_entry, "async_on_unload", new=mock_add_listener),
        ):
            result = await async_setup_entry(hass, mock_config_entry)

        assert result is True
        mock_coord.assert_called_once_with(hass, mock_config_entry)
        # Wasp in Box became an upgrade, so the old repair is cleared.
        assert (
            ir.async_get(hass).async_get_issue(
                DOMAIN_CONST, WASP_IN_BOX_DEPRECATION_ISSUE
            )
            is None
        )

        # Learning runs on statistics and Stores: the coordinator has no
        # database of its own.
        assert not hasattr(coordinator, "db")

        # Verify platforms were set up
        mock_forward_setups.assert_awaited_once_with(mock_config_entry, PLATFORMS)

        # The update listener, and the watches on Bermuda's sensors (#1146)
        # and on Home Assistant's floors (#1177).
        assert mock_add_listener.call_count == 7
        mock_add_listener.call_args[0][0]()

        # The entry carries the coordinator
        assert mock_config_entry.runtime_data is coordinator

    async def _setup_with_forward(
        self, hass: HomeAssistant, entry: Mock, forward_side_effect: Any = None
    ) -> Mock:
        """Run async_setup_entry and return the patched schedule_reload."""
        coordinator = AreaOccupancyCoordinator(hass, entry)
        with (
            patch.object(
                coordinator, "async_config_entry_first_refresh", new=AsyncMock()
            ),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ),
            patch.object(
                hass.config_entries,
                "async_forward_entry_setups",
                new=AsyncMock(side_effect=forward_side_effect),
            ),
            patch.object(entry, "async_on_unload", new=Mock()),
            patch.object(
                hass.config_entries, "async_schedule_reload", new=Mock()
            ) as schedule_reload,
        ):
            assert await async_setup_entry(hass, entry) is True
        return schedule_reload

    @pytest.mark.parametrize("error", [None, OSError("disk full")])
    async def test_area_devices_are_placed_after_the_platforms(
        self, hass: HomeAssistant, mock_config_entry: Mock, error: Exception | None
    ) -> None:
        """Devices go in their areas once they exist; a failure isn't fatal."""
        order: list[str] = []

        async def forward(*_args: Any) -> None:
            order.append("platforms")

        async def place(*_args: Any) -> None:
            order.append("placed")
            if error:
                raise error

        with patch(
            "custom_components.area_occupancy.async_place_area_devices", new=place
        ):
            await self._setup_with_forward(hass, mock_config_entry, forward)

        assert order == ["platforms", "placed"]

    async def test_area_added_during_setup_schedules_a_reload(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """An area subentry added mid-setup is picked up, not dropped.

        The areas are read when the coordinator is created and the update
        listener only exists at the end of setup, so an area added in between
        was neither loaded nor seen, and stayed without entities.
        """

        async def add_area_mid_setup(*_args: Any) -> None:
            object.__setattr__(
                mock_config_entry,
                "subentries",
                {
                    **mock_config_entry.subentries,
                    **make_area_subentries([{CONF_AREA_ID: "late_area"}]),
                },
            )

        schedule_reload = await self._setup_with_forward(
            hass, mock_config_entry, add_area_mid_setup
        )

        schedule_reload.assert_called_once_with(mock_config_entry.entry_id)

    async def test_no_reload_when_areas_are_unchanged(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        schedule_reload = await self._setup_with_forward(hass, mock_config_entry)

        schedule_reload.assert_not_called()

    async def test_async_setup_entry_migration_updates_version(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test that entry version is updated after successful migration."""
        # Set entry to an old version to trigger migration
        old_version = CONF_VERSION - 1
        object.__setattr__(mock_config_entry, "version", old_version)

        # Use real coordinator to test actual initialization
        coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        # Mock get_area_names to return a list
        coordinator.get_area_names = Mock(return_value=["Test Area"])

        # Mock async_update_entry to verify it's called
        mock_update_entry = Mock()

        with (
            patch.object(
                coordinator, "async_config_entry_first_refresh", new=AsyncMock()
            ),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ),
            patch.object(
                hass.config_entries, "async_forward_entry_setups", new=AsyncMock()
            ),
            patch.object(
                hass.config_entries,
                "async_update_entry",
                new=mock_update_entry,
            ),
            patch(
                "custom_components.area_occupancy.async_migrate_entry",
                new=AsyncMock(return_value=True),
            ),
        ):
            result = await async_setup_entry(hass, mock_config_entry)

        assert result is True
        # Verify async_update_entry was called with the correct version
        mock_update_entry.assert_called_once_with(
            mock_config_entry, version=CONF_VERSION
        )

    async def test_async_setup_entry_deleted_entry(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test early return when entry is marked for deletion."""
        # Mark entry as deleted
        object.__setattr__(mock_config_entry, "data", {"deleted": True})

        result = await async_setup_entry(hass, mock_config_entry)

        assert result is False
        # Verify coordinator was not created
        assert loaded_coordinator(hass) is None

    async def test_async_setup_entry_migration_consolidation(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test migration that consolidates entries (returns False)."""
        # Set entry to an old version to trigger migration
        old_version = CONF_VERSION - 1
        object.__setattr__(mock_config_entry, "version", old_version)
        # Start with empty data
        object.__setattr__(mock_config_entry, "data", {})

        # Simulate migration marking entry as deleted (consolidation scenario)
        async def mark_deleted(*args, **kwargs):
            object.__setattr__(mock_config_entry, "data", {"deleted": True})
            return False

        with patch(
            "custom_components.area_occupancy.async_migrate_entry",
            new=AsyncMock(side_effect=mark_deleted),
        ):
            result = await async_setup_entry(hass, mock_config_entry)

        assert result is False
        # Verify coordinator was not created
        assert loaded_coordinator(hass) is None

    async def test_async_setup_entry_coordinator_reuse(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test coordinator reuse scenario (migration case)."""
        # Set up existing coordinator
        existing_coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        existing_coordinator.get_area_names = Mock(return_value=["Test Area"])
        load(hass, existing_coordinator)

        # Create a new entry that should reuse the existing coordinator
        new_entry = Mock()
        new_entry.entry_id = "new_entry_id"
        new_entry.version = CONF_VERSION
        new_entry.data = {}
        new_entry.options = {}
        # The reused coordinator's areas come from the same configuration.
        new_entry.subentries = mock_config_entry.subentries
        new_entry.runtime_data = None

        with (
            patch.object(
                hass.config_entries, "async_forward_entry_setups", new=AsyncMock()
            ) as mock_forward_setups,
            patch.object(new_entry, "async_on_unload", new=Mock()),
        ):
            result = await async_setup_entry(hass, new_entry)

        assert result is True
        # Verify existing coordinator was reused
        # Verify platforms were set up
        mock_forward_setups.assert_awaited_once_with(new_entry, PLATFORMS)
        # Verify runtime_data was set
        assert new_entry.runtime_data == existing_coordinator

    @pytest.mark.parametrize(
        ("outcome", "key"),
        [
            # A migration that says it failed, and one that says to try later.
            ({"return_value": False}, "migration_incomplete"),
            ({"side_effect": not_ready("setup_failed", error="x")}, "setup_failed"),
        ],
    )
    async def test_a_migration_that_doesnt_finish_retries_later(
        self, hass: HomeAssistant, outcome: dict[str, Any], key: str
    ) -> None:
        """The entry keeps its version, so the migration runs again."""
        entry = MockConfigEntry(domain=DOMAIN_CONST, version=CONF_VERSION - 1)
        entry.add_to_hass(hass)

        with (
            patch(
                "custom_components.area_occupancy.async_migrate_entry",
                new=AsyncMock(**outcome),
            ),
            pytest.raises(ConfigEntryNotReady) as err,
        ):
            await async_setup_entry(hass, entry)

        assert err.value.translation_key == key
        assert entry.version == CONF_VERSION - 1
        assert loaded_coordinator(hass) is None


class TestAsyncUnloadEntry:
    """Test async_unload_entry function."""

    def _setup_coordinator_mock(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> Mock:
        """Set up coordinator mock with common configuration."""
        mock_coordinator = Mock()
        mock_coordinator.async_shutdown = AsyncMock()
        mock_config_entry.runtime_data = mock_coordinator
        return mock_coordinator

    @pytest.mark.parametrize(
        ("other_entries", "other_shares", "expect_shutdown"),
        [
            # Last entry scenario - coordinator should be shut down
            ([], False, True),
            # Another entry uses the same coordinator: it should NOT be
            (["other_entry_id"], True, False),
            # Another entry that never loaded doesn't keep it running
            (["other_entry_id"], False, True),
        ],
    )
    async def test_async_unload_entry_success(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        other_entries: list[str],
        other_shares: bool,
        expect_shutdown: bool,
    ) -> None:
        """Test successful unload with different entry scenarios."""
        mock_coordinator = self._setup_coordinator_mock(hass, mock_config_entry)
        hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)

        # Set up async_entries mock
        if other_entries:
            # Create mock entries for other entries
            mock_other_entries = []
            for entry_id in other_entries:
                other_entry = Mock()
                other_entry.entry_id = entry_id
                other_entry.runtime_data = mock_coordinator if other_shares else None
                mock_other_entries.append(other_entry)
            # Include current entry in the list (realistic behavior)
            hass.config_entries.async_entries = Mock(
                return_value=[mock_config_entry, *mock_other_entries]
            )
        else:
            # No other entries
            hass.config_entries.async_entries = Mock(return_value=[])

        result = await async_unload_entry(hass, mock_config_entry)

        assert result is True
        hass.config_entries.async_unload_platforms.assert_called_once()

        if expect_shutdown:
            # Coordinator should be shut down when it's the last entry
            mock_coordinator.async_shutdown.assert_called_once()
        else:
            # Coordinator should NOT be shut down when other entries exist
            mock_coordinator.async_shutdown.assert_not_called()

        # A stopped coordinator can't be found through its entry
        assert not hasattr(mock_config_entry, "runtime_data")

    async def test_async_unload_entry_platform_unload_failure(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test unload when platform unload fails."""
        self._setup_coordinator_mock(hass, mock_config_entry)
        hass.config_entries.async_unload_platforms = AsyncMock(return_value=False)
        # Mock async_entries for consistency
        hass.config_entries.async_entries = Mock(return_value=[])

        result = await async_unload_entry(hass, mock_config_entry)

        assert result is False
        # Do not expect async_shutdown to be called if unload_ok is False

    async def test_async_unload_entry_no_coordinator(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test unload when coordinator doesn't exist."""
        # Mock async_unload_platforms since hass is now a real instance
        hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
        # Mock async_entries to return empty list (no other entries)
        hass.config_entries.async_entries = Mock(return_value=[])

        result = await async_unload_entry(hass, mock_config_entry)

        assert result is True
        hass.config_entries.async_unload_platforms.assert_called_once()


class TestEntryUpdated:
    """Test _async_entry_updated function."""

    def _setup_coordinator_mock(
        self, hass: HomeAssistant, mock_config_entry: Mock, area_ids: list[str]
    ) -> Mock:
        """Set up coordinator mock with areas matching the given area IDs."""
        mock_coordinator = Mock()
        mock_coordinator.async_request_refresh = AsyncMock()
        mock_coordinator.source_entities.async_track = AsyncMock()
        mock_coordinator.transitions.async_load_snapshot = AsyncMock()
        mock_config_entry.runtime_data = mock_coordinator

        # Build areas dict with mock Area objects
        areas = {}
        for aid in area_ids:
            mock_area = Mock()
            mock_area.config.area_id = aid
            mock_area.config.update_from_entry = Mock()
            mock_area.entities.cleanup = AsyncMock()
            mock_area.entities.refresh_from_config = Mock()
            mock_area.entities.entity_ids = [f"binary_sensor.{aid}_motion"]
            mock_area.config.closed_door_hold = False
            areas[f"Area {aid}"] = mock_area
        mock_coordinator.areas = areas
        mock_coordinator.wasp_sensor_areas = set()

        return mock_coordinator

    async def test_saved_settings_recheck_the_thresholds_first(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Before anything is awaited: the page asks again right away (#1117)."""
        coordinator = self._setup_coordinator_mock(hass, mock_config_entry, ["a"])
        mock_config_entry.subentries = {
            "s": Mock(subentry_type="area", data={"area_id": "a"})
        }
        monitor = coordinator.areas["Area a"].health_monitor
        coordinator.source_entities.async_track.side_effect = lambda _ids: (
            monitor.recheck_threshold.assert_called_once()
        )

        await _async_entry_updated(hass, mock_config_entry)

        coordinator.source_entities.async_track.assert_awaited_once()

    async def test_a_new_purpose_applies_without_a_reload(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        mock_realistic_config_entry: Mock,
    ) -> None:
        """Everything that reads the purpose follows the saved setting (#1208)."""
        entry = mock_realistic_config_entry
        entry.runtime_data = coordinator
        area = coordinator.get_area()
        assert area.purpose.purpose == AreaPurpose.SOCIAL
        monitor = area.health_monitor  # built under the old purpose
        coordinator.wasp_sensor_areas = {
            name for name, a in coordinator.areas.items() if a.config.closed_door_hold
        }
        (subentry,) = entry.subentries.values()
        entry.subentries = make_area_subentries(
            [{**subentry.data, CONF_PURPOSE: "sleeping"}], hass
        )

        with (
            patch.object(coordinator.source_entities, "async_track", new=AsyncMock()),
            patch.object(coordinator, "async_request_refresh", new=AsyncMock()),
        ):
            await _async_entry_updated(hass, entry)

        assert area.purpose.purpose == AreaPurpose.SLEEPING
        assert area.health_monitor is monitor
        assert monitor._purpose == AreaPurpose.SLEEPING  # noqa: SLF001
        assert coordinator.room_trackers.inputs(area.area_name, area)[2] == (
            GROUP_SLEEPING
        )

    async def test_no_coordinator_returns_early(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test early return when coordinator doesn't exist."""
        mock_config_entry.runtime_data = None

        # Should return without error
        await _async_entry_updated(hass, mock_config_entry)

    @pytest.mark.parametrize(
        ("hold_on", "sensor_exists", "reloads"),
        [(True, False, True), (False, True, True), (True, True, False)],
        ids=["turned-on", "turned-off", "unchanged"],
    )
    async def test_wasp_in_box_toggle_reloads_for_its_sensor(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        hold_on: bool,
        sensor_exists: bool,
        reloads: bool,
    ) -> None:
        """Turning Wasp in Box on or off adds or removes its sensor (#705)."""
        area_data = {CONF_AREA_ID: "test_area"}
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(
            mock_config_entry, "subentries", make_area_subentries([area_data])
        )
        object.__setattr__(mock_config_entry, "options", {})
        mock_coordinator = self._setup_coordinator_mock(
            hass, mock_config_entry, area_ids=["test_area"]
        )
        mock_coordinator.areas["Area test_area"].config.closed_door_hold = hold_on
        mock_coordinator.wasp_sensor_areas = (
            {"Area test_area"} if sensor_exists else set()
        )

        with patch.object(
            hass.config_entries, "async_reload", new=AsyncMock()
        ) as mock_reload:
            await _async_entry_updated(hass, mock_config_entry)

        assert mock_reload.await_count == (1 if reloads else 0)

    async def test_settings_change_lightweight_update(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test settings-only change triggers lightweight update, not reload."""
        # Config entry has one area; coordinator also has one area (same IDs)
        area_data = {CONF_AREA_ID: "test_area"}
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(
            mock_config_entry, "subentries", make_area_subentries([area_data])
        )
        object.__setattr__(mock_config_entry, "options", {})

        mock_coordinator = self._setup_coordinator_mock(
            hass, mock_config_entry, area_ids=["test_area"]
        )

        with patch.object(
            hass.config_entries, "async_reload", new=AsyncMock()
        ) as mock_reload:
            await _async_entry_updated(hass, mock_config_entry)

        # Should NOT reload
        mock_reload.assert_not_called()
        # Should update each area's config and refresh its entities in place,
        # never discard them (that reset learned likelihoods and decay).
        for area in mock_coordinator.areas.values():
            area.config.update_from_entry.assert_called_once_with(mock_config_entry)
            area.entities.refresh_from_config.assert_called_once_with()
            area.entities.cleanup.assert_not_awaited()
        # New sensors are reconciled with their live state, then heard.
        mock_coordinator._reconcile_entity_state.assert_called_once_with()  # noqa: SLF001
        mock_coordinator.source_entities.async_track.assert_awaited_once_with(
            ["binary_sensor.test_area_motion"]
        )
        mock_coordinator.async_request_refresh.assert_called_once()

    async def test_one_area_that_fails_to_update_leaves_the_others_alone(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The failure is logged by name, and the page still refreshes."""
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(
            mock_config_entry,
            "subentries",
            make_area_subentries([{CONF_AREA_ID: "hall"}, {CONF_AREA_ID: "study"}]),
        )
        coordinator = self._setup_coordinator_mock(
            hass, mock_config_entry, area_ids=["hall", "study"]
        )
        hall, study = coordinator.areas.values()
        hall.config.update_from_entry.side_effect = ValueError("bad value")

        await _async_entry_updated(hass, mock_config_entry)

        assert "Failed to update config for area Area hall" in caplog.text
        study.entities.refresh_from_config.assert_called_once_with()
        coordinator.async_request_refresh.assert_called_once()

    async def test_area_added_triggers_reload(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test adding an area triggers a full reload."""
        # Config entry has two areas; coordinator only has one (new area added)
        area_data_1 = {CONF_AREA_ID: "area_1"}
        area_data_2 = {CONF_AREA_ID: "area_2"}
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(mock_config_entry, "options", {})
        object.__setattr__(
            mock_config_entry,
            "subentries",
            make_area_subentries([area_data_1, area_data_2]),
        )

        self._setup_coordinator_mock(hass, mock_config_entry, area_ids=["area_1"])

        with patch.object(
            hass.config_entries, "async_reload", new=AsyncMock()
        ) as mock_reload:
            await _async_entry_updated(hass, mock_config_entry)

        # Should reload because area structure changed
        mock_reload.assert_called_once_with(mock_config_entry.entry_id)

    async def test_area_removed_triggers_reload(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test removing an area triggers a full reload."""
        # Config entry has one area; coordinator has two (area removed)
        area_data = {CONF_AREA_ID: "area_1"}
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(
            mock_config_entry, "subentries", make_area_subentries([area_data])
        )
        object.__setattr__(mock_config_entry, "options", {})

        self._setup_coordinator_mock(
            hass, mock_config_entry, area_ids=["area_1", "area_2"]
        )

        with patch.object(
            hass.config_entries, "async_reload", new=AsyncMock()
        ) as mock_reload:
            await _async_entry_updated(hass, mock_config_entry)

        mock_reload.assert_called_once_with(mock_config_entry.entry_id)

    async def test_area_removed_deletes_only_its_pipeline_repairs(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """A removed area's repairs go before the reload; the others stay (#683)."""
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(
            mock_config_entry,
            "subentries",
            make_area_subentries([{CONF_AREA_ID: "area_1"}]),
        )
        object.__setattr__(mock_config_entry, "options", {})
        self._setup_coordinator_mock(
            hass, mock_config_entry, area_ids=["area_1", "area_2"]
        )
        for area_id in ("area_1", "area_2"):
            ir.async_create_issue(
                hass,
                DOMAIN_CONST,
                f"pipeline_health_{area_id}_prior_above_threshold",
                is_fixable=False,
                severity=ir.IssueSeverity.WARNING,
                translation_key="pipeline_health_prior_above_threshold",
            )

        with patch.object(hass.config_entries, "async_reload", new=AsyncMock()):
            await _async_entry_updated(hass, mock_config_entry)

        registry = ir.async_get(hass)
        assert (
            registry.async_get_issue(
                DOMAIN_CONST, "pipeline_health_area_2_prior_above_threshold"
            )
            is None
        )
        assert (
            registry.async_get_issue(
                DOMAIN_CONST, "pipeline_health_area_1_prior_above_threshold"
            )
            is not None
        )


def _path_exists(path: Path) -> bool:
    """Sync wrapper around Path.exists for use in async tests.

    The flake8-async rule ASYNC240 flags direct use of pathlib methods in
    async functions; funnelling through a plain function keeps the rule
    happy without changing the semantics of the check.
    """
    return path.exists()


def _write_bytes(path: Path, content: bytes) -> None:
    """Sync wrapper around Path.write_bytes for async tests (see _path_exists)."""
    path.write_bytes(content)


def _read_bytes(path: Path) -> bytes:
    """Sync wrapper around Path.read_bytes for async tests (see _path_exists)."""
    return path.read_bytes()


class TestAsyncRemoveEntry:
    """Tests for async_remove_entry function."""

    @pytest.fixture
    def isolated_db(self, tmp_path: Path, hass: HomeAssistant) -> Path:
        """Route hass's .storage to a temporary directory."""
        storage_dir = tmp_path / ".storage"
        storage_dir.mkdir(exist_ok=True)
        db_path = storage_dir / DB_NAME
        # Redirect hass.config.config_dir so old_database_path finds tmp_path
        object.__setattr__(hass.config, "config_dir", str(tmp_path))
        return db_path

    async def test_drops_the_file_and_its_seed_copy_when_last_entry(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
    ) -> None:
        """Uninstalling (the last entry) removes the old database file."""
        _write_bytes(isolated_db, b"SQLite format 3")

        # What SQLite's WAL mode leaves behind, and AOD's own backup.
        sidecar_paths = [
            isolated_db.with_name(isolated_db.name + suffix)
            for suffix in ("-wal", "-shm", "-journal", ".backup")
        ]
        # A throwaway seed copy left by an interrupted upgrade goes too.
        sidecar_paths.append(isolated_db.with_name(SEED_DB_NAME))
        for path in sidecar_paths:
            path.write_bytes(b"sidecar")
            assert _path_exists(path)

        # Configure entry to reference those two areas
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(mock_config_entry, "options", {})
        object.__setattr__(
            mock_config_entry,
            "subentries",
            make_area_subentries(
                [{CONF_AREA_ID: "kitchen_id"}, {CONF_AREA_ID: "living_id"}]
            ),
        )

        # Simulate no other entries remain (this is the last one)
        hass.config_entries.async_entries = Mock(return_value=[mock_config_entry])

        ignore_store: Store[list[str]] = Store(
            hass, SENSOR_HEALTH_IGNORE_STORE_VERSION, SENSOR_HEALTH_IGNORE_STORE_KEY
        )
        await ignore_store.async_save(
            ["sensor_health_binary_sensor.shared_stuck_active"]
        )
        repair_id = "sensor_health_binary_sensor.shared_unavailable"
        ir.async_create_issue(
            hass,
            DOMAIN_CONST,
            repair_id,
            is_fixable=False,
            severity=ir.IssueSeverity.ERROR,
            translation_key="sensor_health_unavailable",
        )

        await async_remove_entry(hass, mock_config_entry)

        assert await ignore_store.async_load() is None
        assert ir.async_get(hass).async_get_issue(DOMAIN_CONST, repair_id) is None
        assert not _path_exists(isolated_db), (
            "DB file should be removed when the last entry is removed"
        )
        for path in sidecar_paths:
            assert not _path_exists(path), (
                f"Sidecar file should be removed when DB is dropped: {path.name}"
            )

    async def test_leaves_the_file_untouched_when_other_entries_remain(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
    ) -> None:
        """Other entries remain: the old database isn't touched at all (#721).

        Nor is its backup: the files' bytes are unchanged.
        """
        other_entry_id = "other_entry_id"
        backup = isolated_db.with_name(f"{DB_NAME}.backup")
        _write_bytes(isolated_db, b"SQLite format 3")
        _write_bytes(backup, b"backup")

        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(mock_config_entry, "options", {})
        object.__setattr__(
            mock_config_entry,
            "subentries",
            make_area_subentries([{CONF_AREA_ID: "kitchen_id"}]),
        )

        # Simulate another entry exists for the domain
        other_entry = Mock()
        other_entry.entry_id = other_entry_id
        hass.config_entries.async_entries = Mock(
            return_value=[mock_config_entry, other_entry]
        )
        before = _read_bytes(isolated_db)

        await async_remove_entry(hass, mock_config_entry)

        assert _path_exists(isolated_db)
        assert _read_bytes(isolated_db) == before
        assert _read_bytes(backup) == b"backup"

    async def test_removes_retired_stores_and_room_tracker(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
    ) -> None:
        """Removal clears the room tracker Store and its retired predecessors.

        An entry removed before it ever started on 2026.12.1 still has
        them on disk; HA's storage files survive unless deleted explicitly.
        """
        entry_id = mock_config_entry.entry_id
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(mock_config_entry, "subentries", make_area_subentries([]))
        object.__setattr__(mock_config_entry, "options", {})
        hass.config_entries.async_entries = Mock(return_value=[mock_config_entry])

        stores = {
            *RETIRED_STORES,
            (ROOM_TRACKER_STORE_VERSION, ROOM_TRACKER_STORE_KEY_PREFIX),
            (1, f"{DOMAIN_CONST}.device_areas"),
            (1, f"{DOMAIN_CONST}.sojourn"),
            (1, f"{DOMAIN_CONST}.sojourn_learner"),
            (1, f"{DOMAIN_CONST}.continuity"),
            (1, f"{DOMAIN_CONST}.shower_shadow"),
        }
        for version, prefix in stores:
            store_key = f"{prefix}.{entry_id}"
            await Store(hass, version, store_key).async_save({"Kitchen": {"k": 1}})
            # A fresh Store instance avoids Store's own load-result cache.
            assert await Store(hass, version, store_key).async_load() is not None

        await async_remove_entry(hass, mock_config_entry)

        for version, prefix in stores:
            store = Store(hass, version, f"{prefix}.{entry_id}")
            assert await store.async_load() is None, prefix

    async def test_never_raises_even_when_db_missing(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        tmp_path: Path,
    ) -> None:
        """async_remove_entry is idempotent and swallows missing-DB errors."""
        # No .storage dir and no DB file — path resolves but doesn't exist
        object.__setattr__(hass.config, "config_dir", str(tmp_path))
        object.__setattr__(
            mock_config_entry,
            "data",
            {},
        )
        object.__setattr__(mock_config_entry, "options", {})
        hass.config_entries.async_entries = Mock(return_value=[mock_config_entry])

        # Should not raise
        await async_remove_entry(hass, mock_config_entry)

    async def test_a_database_file_that_cant_be_deleted_is_reported(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Removal finishes, and the log names what was left behind."""
        await hass.async_add_executor_job(
            isolated_db.mkdir
        )  # a directory can't be unlinked
        hass.config_entries.async_entries = Mock(return_value=[])

        await async_remove_entry(hass, mock_config_entry)

        assert "Failed to remove a database file" in caplog.text
        assert DB_NAME in caplog.text

    async def test_each_failure_is_reported_and_the_rest_still_goes(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A store, the statistics and the old database each fail alone."""
        hass.config_entries.async_entries = Mock(return_value=[])
        package = "custom_components.area_occupancy"
        with (
            patch(f"{package}.Store.async_remove", side_effect=OSError("read-only")),
            patch(f"{package}.SensorHealthRepairs.async_remove"),
            patch(
                f"{package}.async_delete_entry_statistics",
                side_effect=RuntimeError("no recorder"),
            ) as statistics,
            patch(
                f"{package}._delete_old_database", side_effect=OSError("locked")
            ) as database,
        ):
            await async_remove_entry(hass, mock_config_entry)

        statistics.assert_called_once()
        database.assert_called_once()
        assert "Failed to remove room tracker storage" in caplog.text
        assert "Failed to remove statistics" in caplog.text
        assert "Failed to remove database file" in caplog.text

    async def test_an_unforeseen_failure_never_stops_the_removal(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Home Assistant removes the entry whatever happens here."""
        hass.config_entries.async_entries = Mock(return_value=[])
        with patch(
            "custom_components.area_occupancy.SensorHealthRepairs.async_remove",
            side_effect=RuntimeError("boom"),
        ):
            await async_remove_entry(hass, mock_config_entry)
        assert "Unexpected error during async_remove_entry" in caplog.text
