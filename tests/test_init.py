"""Tests for __init__.py module."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from custom_components.area_occupancy import (
    _async_entry_updated,
    _purge_entry_database_data,
    async_remove_entry,
    async_setup_entry,
    async_unload_entry,
)
from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_VERSION,
    DB_NAME,
    DOMAIN as DOMAIN_CONST,
    ONLINE_PRIOR_STORE_KEY_PREFIX,
    ONLINE_PRIOR_STORE_VERSION,
    PLATFORMS,
    SENSOR_HEALTH_IGNORE_STORE_KEY,
    SENSOR_HEALTH_IGNORE_STORE_VERSION,
    WASP_IN_BOX_DEPRECATION_ISSUE,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.db import Base
from custom_components.area_occupancy.db.schema import Areas, Entities
from custom_components.area_occupancy.service import async_setup_services
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.storage import Store
from tests.conftest import make_area_subentries


class TestAsyncSetupEntry:
    """Test async_setup_entry function."""

    @staticmethod
    def _ensure_domain_not_in_hass_data(hass: HomeAssistant) -> None:
        """Ensure DOMAIN is not in hass.data."""
        if DOMAIN_CONST in hass.data:
            del hass.data[DOMAIN_CONST]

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
        self._ensure_domain_not_in_hass_data(hass)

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

    async def test_async_setup_entry_success(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test successful setup flow with real database initialization."""
        self._ensure_domain_not_in_hass_data(hass)
        # A repair left by 2026.11.1's Wasp in Box deprecation (#705).
        ir.async_create_issue(
            hass,
            DOMAIN_CONST,
            WASP_IN_BOX_DEPRECATION_ISSUE,
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=WASP_IN_BOX_DEPRECATION_ISSUE,
        )

        # Use real coordinator to test actual database initialization
        coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        # Mock get_area_names to return a list
        coordinator.get_area_names = Mock(return_value=["Test Area"])

        # Mock update listener addition
        mock_add_listener = Mock()

        with (
            patch.object(
                coordinator, "async_config_entry_first_refresh", new=AsyncMock()
            ),
            patch.object(
                coordinator, "async_init_database", new=AsyncMock()
            ) as mock_init_db,
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ) as mock_coord,
            patch(
                "custom_components.area_occupancy.async_setup_services", AsyncMock()
            ) as mock_services,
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

        # Verify database initialization was called
        mock_init_db.assert_awaited_once()

        # Verify database initialization was called and completed successfully
        # Since we're in test environment with AREA_OCCUPANCY_AUTO_INIT_DB=1,
        # the database should already be initialized in the coordinator's __init__
        assert coordinator.db is not None

        # Verify the database file exists and is accessible
        assert coordinator.db.db_path is not None

        # Verify coordinator is stored in hass.data[DOMAIN]
        assert hass.data[DOMAIN_CONST] == coordinator
        assert coordinator.db.db_path.exists()

        # Verify we can create a session without errors (indicates tables exist)
        try:
            with coordinator.db.get_session() as session:
                # Simple query to verify database is functional
                result = session.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table' LIMIT 1")
                )
                tables = result.fetchall()
                # Should have at least one table (areas, entities, etc.)
                assert len(tables) > 0
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"Database initialization failed - cannot query database: {e}")

        # Verify services setup was called
        mock_services.assert_awaited_once()

        # Verify platforms were set up
        mock_forward_setups.assert_awaited_once_with(mock_config_entry, PLATFORMS)

        # Verify update listener was added
        mock_add_listener.assert_called_once()

        # Verify coordinator is stored in hass.data[DOMAIN]
        assert hass.data[DOMAIN_CONST] == coordinator

    async def _setup_with_forward(
        self, hass: HomeAssistant, entry: Mock, forward_side_effect: Any = None
    ) -> Mock:
        """Run async_setup_entry and return the patched schedule_reload."""
        self._ensure_domain_not_in_hass_data(hass)
        coordinator = AreaOccupancyCoordinator(hass, entry)
        with (
            patch.object(
                coordinator, "async_config_entry_first_refresh", new=AsyncMock()
            ),
            patch.object(coordinator, "async_init_database", new=AsyncMock()),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ),
            patch("custom_components.area_occupancy.async_setup_services", AsyncMock()),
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
        self._ensure_domain_not_in_hass_data(hass)

        # Set entry to an old version to trigger migration
        old_version = CONF_VERSION - 1
        object.__setattr__(mock_config_entry, "version", old_version)

        # Use real coordinator to test actual database initialization
        coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        # Mock get_area_names to return a list
        coordinator.get_area_names = Mock(return_value=["Test Area"])

        # Mock async_update_entry to verify it's called
        mock_update_entry = Mock()

        with (
            patch.object(
                coordinator, "async_config_entry_first_refresh", new=AsyncMock()
            ),
            patch.object(coordinator, "async_init_database", new=AsyncMock()),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ),
            patch("custom_components.area_occupancy.async_setup_services", AsyncMock()),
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
        self._ensure_domain_not_in_hass_data(hass)

        # Mark entry as deleted
        object.__setattr__(mock_config_entry, "data", {"deleted": True})

        result = await async_setup_entry(hass, mock_config_entry)

        assert result is False
        # Verify coordinator was not created
        assert DOMAIN_CONST not in hass.data

    async def test_async_setup_entry_migration_consolidation(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test migration that consolidates entries (returns False)."""
        self._ensure_domain_not_in_hass_data(hass)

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
        assert DOMAIN_CONST not in hass.data

    async def test_async_setup_entry_coordinator_reuse(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test coordinator reuse scenario (migration case)."""
        # Set up existing coordinator
        existing_coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        existing_coordinator.get_area_names = Mock(return_value=["Test Area"])
        hass.data[DOMAIN_CONST] = existing_coordinator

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
            patch(
                "custom_components.area_occupancy.async_setup_services", AsyncMock()
            ) as mock_services,
            patch.object(
                hass.config_entries, "async_forward_entry_setups", new=AsyncMock()
            ) as mock_forward_setups,
            patch.object(new_entry, "async_on_unload", new=Mock()),
        ):
            result = await async_setup_entry(hass, new_entry)

        assert result is True
        # Verify existing coordinator was reused
        assert hass.data[DOMAIN_CONST] == existing_coordinator
        # Verify services setup was called (idempotent check)
        mock_services.assert_awaited_once()
        # Verify platforms were set up
        mock_forward_setups.assert_awaited_once_with(new_entry, PLATFORMS)
        # Verify runtime_data was set
        assert new_entry.runtime_data == existing_coordinator

    async def test_async_setup_entry_database_init_failure(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test database initialization failure."""
        self._ensure_domain_not_in_hass_data(hass)

        # Use real coordinator
        coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        coordinator.get_area_names = Mock(return_value=["Test Area"])

        with (
            patch.object(
                coordinator,
                "async_init_database",
                new=AsyncMock(side_effect=Exception("DB init failed")),
            ),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ),
            pytest.raises(ConfigEntryNotReady),
        ):
            await async_setup_entry(hass, mock_config_entry)

    async def test_async_setup_entry_services_idempotency(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test that services setup only happens once (idempotent)."""
        self._ensure_domain_not_in_hass_data(hass)

        # Set up services flag to simulate services already set up
        if "_services_setup" not in hass.data:
            hass.data["_services_setup"] = {}
        hass.data["_services_setup"][DOMAIN_CONST] = True

        # Use real coordinator
        coordinator = AreaOccupancyCoordinator(hass, mock_config_entry)
        coordinator.get_area_names = Mock(return_value=["Test Area"])

        with (
            patch.object(
                coordinator, "async_config_entry_first_refresh", new=AsyncMock()
            ),
            patch.object(coordinator, "async_init_database", new=AsyncMock()),
            patch(
                "custom_components.area_occupancy.AreaOccupancyCoordinator",
                return_value=coordinator,
            ),
            patch(
                "custom_components.area_occupancy.async_setup_services", AsyncMock()
            ) as mock_services,
            patch.object(
                hass.config_entries, "async_forward_entry_setups", new=AsyncMock()
            ),
            patch.object(mock_config_entry, "async_on_unload", new=Mock()),
        ):
            result = await async_setup_entry(hass, mock_config_entry)

        assert result is True
        # Verify services setup was NOT called (already set up)
        mock_services.assert_not_awaited()


class TestAsyncUnloadEntry:
    """Test async_unload_entry function."""

    @staticmethod
    def _ensure_domain_not_in_hass_data(hass: HomeAssistant) -> None:
        """Ensure DOMAIN is not in hass.data."""
        if DOMAIN_CONST in hass.data:
            del hass.data[DOMAIN_CONST]

    def _setup_coordinator_mock(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> Mock:
        """Set up coordinator mock with common configuration."""
        mock_coordinator = Mock()
        mock_coordinator.async_shutdown = AsyncMock()
        mock_config_entry.runtime_data = mock_coordinator
        return mock_coordinator

    @pytest.mark.parametrize(
        ("other_entries", "expect_shutdown", "has_services_flag"),
        [
            # Last entry scenario - coordinator should be shut down
            ([], True, True),
            # Multiple entries scenario - coordinator should NOT be shut down
            (["other_entry_id"], False, False),
        ],
    )
    async def test_async_unload_entry_success(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        other_entries: list[str],
        expect_shutdown: bool,
        has_services_flag: bool,
    ) -> None:
        """Test successful unload with different entry scenarios."""
        mock_coordinator = self._setup_coordinator_mock(hass, mock_config_entry)
        hass.data[DOMAIN_CONST] = mock_coordinator
        hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)

        # Set up async_entries mock
        if other_entries:
            # Create mock entries for other entries
            mock_other_entries = []
            for entry_id in other_entries:
                other_entry = Mock()
                other_entry.entry_id = entry_id
                mock_other_entries.append(other_entry)
            # Include current entry in the list (realistic behavior)
            hass.config_entries.async_entries = Mock(
                return_value=[mock_config_entry, *mock_other_entries]
            )
        else:
            # No other entries
            hass.config_entries.async_entries = Mock(return_value=[])

        # Set up services flag if needed
        if has_services_flag:
            if "_services_setup" not in hass.data:
                hass.data["_services_setup"] = {}
            hass.data["_services_setup"][DOMAIN_CONST] = True

        result = await async_unload_entry(hass, mock_config_entry)

        assert result is True
        hass.config_entries.async_unload_platforms.assert_called_once()

        if expect_shutdown:
            # Coordinator should be shut down when it's the last entry
            mock_coordinator.async_shutdown.assert_called_once()
            assert DOMAIN_CONST not in hass.data
            if has_services_flag:
                assert DOMAIN_CONST not in hass.data.get("_services_setup", {})
                assert "_services_setup" in hass.data
        else:
            # Coordinator should NOT be shut down when other entries exist
            mock_coordinator.async_shutdown.assert_not_called()
            assert hass.data[DOMAIN_CONST] == mock_coordinator

        # Verify runtime_data was cleared in both cases
        assert mock_config_entry.runtime_data is None

    async def test_async_unload_entry_removes_services_on_last_entry(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Unloading the last entry unregisters the domain services."""
        await async_setup_services(hass)
        assert hass.services.has_service(DOMAIN_CONST, "run_analysis")

        mock_coordinator = self._setup_coordinator_mock(hass, mock_config_entry)
        hass.data[DOMAIN_CONST] = mock_coordinator
        hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
        hass.config_entries.async_entries = Mock(return_value=[])

        result = await async_unload_entry(hass, mock_config_entry)

        assert result is True
        for service in ("run_analysis", "export_config", "purge_area_history"):
            assert not hass.services.has_service(DOMAIN_CONST, service)

    async def test_async_unload_entry_platform_unload_failure(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test unload when platform unload fails."""
        mock_coordinator = self._setup_coordinator_mock(hass, mock_config_entry)
        # Coordinator is now stored directly in hass.data[DOMAIN], not as a dict
        hass.data[DOMAIN_CONST] = mock_coordinator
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
        self._ensure_domain_not_in_hass_data(hass)
        # Mock async_unload_platforms since hass is now a real instance
        hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
        # Mock async_entries to return empty list (no other entries)
        hass.config_entries.async_entries = Mock(return_value=[])

        result = await async_unload_entry(hass, mock_config_entry)

        assert result is True
        hass.config_entries.async_unload_platforms.assert_called_once()


class TestEntryUpdated:
    """Test _async_entry_updated function."""

    @staticmethod
    def _ensure_domain_not_in_hass_data(hass: HomeAssistant) -> None:
        """Ensure DOMAIN is not in hass.data."""
        if DOMAIN_CONST in hass.data:
            del hass.data[DOMAIN_CONST]

    def _setup_coordinator_mock(
        self, hass: HomeAssistant, mock_config_entry: Mock, area_ids: list[str]
    ) -> Mock:
        """Set up coordinator mock with areas matching the given area IDs."""
        mock_coordinator = Mock()
        mock_coordinator.async_request_refresh = AsyncMock()
        mock_coordinator.track_entity_state_changes = AsyncMock()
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

    async def test_no_coordinator_returns_early(
        self, hass: HomeAssistant, mock_config_entry: Mock
    ) -> None:
        """Test early return when coordinator doesn't exist."""
        self._ensure_domain_not_in_hass_data(hass)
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
        hass.data[DOMAIN_CONST] = mock_coordinator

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
        hass.data[DOMAIN_CONST] = mock_coordinator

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
        mock_coordinator.track_entity_state_changes.assert_awaited_once_with(
            ["binary_sensor.test_area_motion"]
        )
        mock_coordinator.async_request_refresh.assert_called_once()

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

        mock_coordinator = self._setup_coordinator_mock(
            hass, mock_config_entry, area_ids=["area_1"]
        )
        hass.data[DOMAIN_CONST] = mock_coordinator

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

        mock_coordinator = self._setup_coordinator_mock(
            hass, mock_config_entry, area_ids=["area_1", "area_2"]
        )
        hass.data[DOMAIN_CONST] = mock_coordinator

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
        hass.data[DOMAIN_CONST] = self._setup_coordinator_mock(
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


def _seed_test_db(db_path: Path, areas: list[tuple[str, str, str]]) -> None:
    """Create a SQLite DB file and seed it with Areas + Entities for testing.

    Each tuple is (area_name, area_id, entry_id).
    """
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()
        try:
            for area_name, area_id, entry_id in areas:
                session.add(
                    Areas(
                        entry_id=entry_id,
                        area_name=area_name,
                        area_id=area_id,
                        purpose="social",
                        threshold=0.5,
                    )
                )
                session.add(
                    Entities(
                        entry_id=entry_id,
                        area_name=area_name,
                        entity_id=f"binary_sensor.{area_name.lower()}_motion",
                        entity_type="motion",
                    )
                )
            session.commit()
        finally:
            session.close()
    finally:
        engine.dispose()


class TestAsyncRemoveEntry:
    """Tests for async_remove_entry function."""

    @pytest.fixture
    def isolated_db(self, tmp_path: Path, hass: HomeAssistant) -> Path:
        """Route hass's .storage to a temporary directory."""
        storage_dir = tmp_path / ".storage"
        storage_dir.mkdir(exist_ok=True)
        db_path = storage_dir / DB_NAME
        # Redirect hass.config.config_dir so _resolve_db_path finds tmp_path
        object.__setattr__(hass.config, "config_dir", str(tmp_path))
        return db_path

    async def test_removes_rows_and_drops_file_when_last_entry(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
    ) -> None:
        """Last entry removal deletes rows AND removes the DB file itself."""
        entry_id = mock_config_entry.entry_id
        _seed_test_db(
            isolated_db,
            [
                ("Kitchen", "kitchen_id", entry_id),
                ("LivingRoom", "living_id", entry_id),
            ],
        )
        assert _path_exists(isolated_db)

        # Simulate SQLite sidecar files that WAL-mode leaves behind.
        sidecar_paths = [
            isolated_db.with_name(isolated_db.name + suffix)
            for suffix in ("-wal", "-shm", "-journal")
        ]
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

    async def test_removes_rows_but_keeps_file_when_other_entries_remain(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
    ) -> None:
        """Other entries remain: rows for this entry's areas are deleted but file stays."""
        entry_id = mock_config_entry.entry_id
        other_entry_id = "other_entry_id"
        _seed_test_db(
            isolated_db,
            [
                ("Kitchen", "kitchen_id", entry_id),
                ("Bedroom", "bedroom_id", other_entry_id),
            ],
        )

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

        await async_remove_entry(hass, mock_config_entry)

        # DB file must remain because another entry still uses it
        assert _path_exists(isolated_db)

        # Kitchen rows should be gone; Bedroom rows should remain
        engine = create_engine(f"sqlite:///{isolated_db}")
        try:
            SessionLocal = sessionmaker(bind=engine)
            session = SessionLocal()
            try:
                remaining_area_names = sorted(
                    row[0] for row in session.query(Areas.area_name).all()
                )
                assert remaining_area_names == ["Bedroom"]
            finally:
                session.close()
        finally:
            engine.dispose()

    async def test_removes_online_prior_store(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        isolated_db: Path,
    ) -> None:
        """Removal deletes the shadow-mode online-prior Store file (#500).

        Regression test: DB purging above doesn't touch HA's storage helper
        files, so without explicit cleanup a stale online-prior Store would
        survive entry removal forever.
        """
        entry_id = mock_config_entry.entry_id
        object.__setattr__(mock_config_entry, "data", {})
        object.__setattr__(mock_config_entry, "subentries", make_area_subentries([]))
        object.__setattr__(mock_config_entry, "options", {})
        hass.config_entries.async_entries = Mock(return_value=[mock_config_entry])

        store_key = f"{ONLINE_PRIOR_STORE_KEY_PREFIX}.{entry_id}"
        store: Store[dict[str, dict]] = Store(
            hass, ONLINE_PRIOR_STORE_VERSION, store_key
        )
        await store.async_save({"Kitchen": {"occupied_seconds": 10.0}})
        # A fresh Store instance avoids Store's own load-result cache, so this
        # actually re-reads the backing (mocked) storage rather than the
        # in-memory value from the async_save above.
        assert (
            await Store(hass, ONLINE_PRIOR_STORE_VERSION, store_key).async_load()
            is not None
        )

        await async_remove_entry(hass, mock_config_entry)

        assert (
            await Store(hass, ONLINE_PRIOR_STORE_VERSION, store_key).async_load()
            is None
        )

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

    def test_purge_entry_database_data_offline(self, tmp_path: Path) -> None:
        """_purge_entry_database_data works without a running coordinator."""
        db_path = tmp_path / DB_NAME
        _seed_test_db(
            db_path,
            [
                ("Kitchen", "kitchen_id", "entry_a"),
                ("LivingRoom", "living_id", "entry_a"),
                ("Bedroom", "bedroom_id", "entry_b"),
            ],
        )

        stats = _purge_entry_database_data(
            db_path, ["Kitchen", "LivingRoom"], "entry_a"
        )

        assert stats["areas_attempted"] == 2
        assert stats["areas_deleted"] >= 1
        # Confirm only Bedroom remains
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            SessionLocal = sessionmaker(bind=engine)
            session = SessionLocal()
            try:
                remaining = sorted(
                    row[0] for row in session.query(Areas.area_name).all()
                )
                assert remaining == ["Bedroom"]
            finally:
                session.close()
        finally:
            engine.dispose()
