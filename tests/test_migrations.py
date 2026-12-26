"""Tests for migrations.py module."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_AREAS,
    CONF_CLOSED_DOOR_HOLD,
    CONF_MOTION_SENSORS,
    CONF_MOTION_TIMEOUT,
    CONF_PEOPLE,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PERSON_SLEEP_SENSORS,
    CONF_THRESHOLD,
    CONF_VERSION,
    CONF_VERSION_MINOR,
    CONF_WASP_ENABLED,
    CONF_WASP_MAX_DURATION,
    DOMAIN,
    MIN_HA_VERSION,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.migrations import (
    _cleanup_registry_devices_and_entities,
    _find_area_by_normalized_name,
    _find_or_create_area,
    _fuzzy_match_area,
    _migrate_areas_to_subentries,
    _migrate_sleep_sensor_to_list,
    _migrate_wasp_into_hold,
    _normalize_area_name,
    async_migrate_entry,
    async_rescue_stranded_areas,
)
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)


# Shared fixtures for common mock patterns
@pytest.fixture
def mock_update_entry():
    """Fixture that returns a mock update function and tracks calls."""
    update_calls = []

    def mock_update(entry, **kwargs):
        update_calls.append((entry, kwargs))
        if "data" in kwargs:
            entry.data = kwargs["data"]
        if "version" in kwargs:
            entry.version = kwargs["version"]

    mock_update.calls = update_calls
    return mock_update


@pytest.fixture
def mock_remove_entry():
    """Fixture that returns a mock remove function and tracks calls."""
    remove_calls = []

    async def mock_remove(entry_id):
        remove_calls.append(entry_id)
        return True

    mock_remove.calls = remove_calls
    return mock_remove


def create_mock_entry_v12(
    entry_id: str = "test_entry",
    area_id: str = "test_area",
    title: str | None = None,
    unique_id: str | None = None,
    options: dict | None = None,
) -> Mock:
    """Create a mock config entry at version 12."""
    entry = Mock(spec=ConfigEntry)
    entry.version = 12
    entry.minor_version = 0
    entry.entry_id = entry_id
    entry.state = ConfigEntryState.LOADED
    entry.data = {
        CONF_AREA_ID: area_id,
        CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
    }
    entry.options = options or {}
    entry.title = title or area_id.title()
    entry.unique_id = unique_id or area_id

    return entry


@pytest.fixture
def stub_step_up():
    """Stand in for the version steps run after consolidation.

    These tests use bare Mock entries, which can't hold subentries. The real
    steps after a consolidation are covered by TestLegacyEntriesReachCurrent.
    """
    with patch(
        "custom_components.area_occupancy.migrations._step_up_to_current"
    ) as stub:
        yield stub


@pytest.mark.usefixtures("stub_step_up")
class TestAsyncMigrateEntry:
    """Test async_migrate_entry function."""

    @pytest.fixture
    def mock_config_entry_v1_0(self, mock_config_entry: Mock) -> Mock:
        """Create a mock config entry at version 1.0."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 1
        entry.minor_version = 0
        entry.entry_id = mock_config_entry.entry_id
        entry.state = ConfigEntryState.LOADED
        entry.data = {CONF_MOTION_SENSORS: ["binary_sensor.motion1"]}
        entry.options = {}
        return entry

    @pytest.fixture
    def mock_config_entry_current(self, mock_config_entry: Mock) -> Mock:
        """Create a mock config entry at current version."""
        entry = Mock(spec=ConfigEntry)
        entry.version = CONF_VERSION
        entry.minor_version = CONF_VERSION_MINOR
        entry.entry_id = mock_config_entry.entry_id
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        return entry

    async def test_async_migrate_entry_v1_0_to_current(
        self,
        hass: HomeAssistant,
        mock_config_entry_v1_0: Mock,
        setup_area_registry: dict[str, str],
    ) -> None:
        """Test migration from version 1.0 to current."""
        area_reg = ar.async_get(hass)

        # Need CONF_AREA_ID for migration - use area name that will be created
        area_name = "Migration Test Area"
        mock_config_entry_v1_0.data[CONF_AREA_ID] = area_name
        mock_config_entry_v1_0.title = area_name
        mock_config_entry_v1_0.unique_id = "migration_test_area"

        # Mock hass.config_entries.async_entries to return the entry
        hass.config_entries.async_entries = Mock(return_value=[mock_config_entry_v1_0])

        # Mock async_update_entry
        update_calls = []

        def mock_update(entry, **kwargs):
            update_calls.append((entry, kwargs))
            if "data" in kwargs:
                entry.data = kwargs["data"]
            if "version" in kwargs:
                entry.version = kwargs["version"]

        hass.config_entries.async_update_entry = Mock(side_effect=mock_update)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(1, 2),
        ):
            result = await async_migrate_entry(hass, mock_config_entry_v1_0)
            assert result is True

        # Consolidation sets version=CONF_VERSION with CONF_AREAS
        assert update_calls[0][1]["version"] == 13
        assert CONF_AREAS in update_calls[0][1]["data"]
        areas_list = update_calls[0][1]["data"][CONF_AREAS]
        assert len(areas_list) == 1

        # Verify area was created/found in registry
        area_data = areas_list[0]
        created_area = area_reg.async_get_area(area_data[CONF_AREA_ID])
        assert created_area is not None
        assert created_area.name == area_name

    async def test_async_migrate_entry_already_current(
        self, hass: HomeAssistant, mock_config_entry_current: Mock
    ) -> None:
        """Test migration when already at current version."""
        result = await async_migrate_entry(hass, mock_config_entry_current)
        assert result is True

    async def test_async_migrate_entry_future_version(
        self, hass: HomeAssistant
    ) -> None:
        """Test migration from future version."""
        mock_entry = Mock(spec=ConfigEntry)
        mock_entry.version = CONF_VERSION + 1
        mock_entry.minor_version = 0
        mock_entry.entry_id = "test_entry_id"
        mock_entry.state = ConfigEntryState.LOADED
        mock_entry.data = {}
        mock_entry.options = {}

        result = await async_migrate_entry(hass, mock_entry)
        assert result is True

    async def test_async_migrate_entry_refuses_old_home_assistant(
        self, hass: HomeAssistant, mock_config_entry_v1_0: Mock
    ) -> None:
        """On a too-old Home Assistant nothing is migrated or written (#623)."""
        hass.config_entries.async_update_entry = Mock()
        with patch(
            "custom_components.area_occupancy.migrations.HA_VERSION", "2026.2.3"
        ):
            result = await async_migrate_entry(hass, mock_config_entry_v1_0)

        assert result is False
        hass.config_entries.async_update_entry.assert_not_called()

    def test_min_ha_version_matches_hacs_json(self) -> None:
        """The migration's minimum is the one HACS is told about."""
        hacs = json.loads((Path(__file__).parents[1] / "hacs.json").read_text())
        assert hacs["homeassistant"] == MIN_HA_VERSION


@pytest.mark.usefixtures("stub_step_up")
class TestAsyncMigrateEntryAdditional:
    """Additional tests for async_migrate_entry function."""

    @pytest.mark.parametrize("version", [12, 13])
    async def test_the_old_database_is_never_deleted(
        self, hass: HomeAssistant, tmp_path: Path, version: int
    ) -> None:
        """Not even for entries whose schema it predates (#721)."""
        hass.config.config_dir = str(tmp_path)
        storage_dir = tmp_path / ".storage"
        storage_dir.mkdir(exist_ok=True)
        files = [
            storage_dir / f"area_occupancy.db{suffix}"
            for suffix in ("", "-wal", "-shm", ".backup")
        ]
        for file in files:
            file.write_bytes(b"SQLite format 3")

        entry = Mock(spec=ConfigEntry)
        entry.version = version
        entry.minor_version = 0
        entry.entry_id = "test_entry_id"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_AREA_ID: "test_area",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = "Test Area"
        entry.unique_id = "test_area"

        # Mock hass.config_entries.async_entries
        hass.config_entries.async_entries = Mock(return_value=[entry])

        # Mock async_update_entry
        def mock_update(entry, **kwargs):
            if "data" in kwargs:
                entry.data = kwargs["data"]
            if "version" in kwargs:
                entry.version = kwargs["version"]

        hass.config_entries.async_update_entry = Mock(side_effect=mock_update)

        result = await async_migrate_entry(hass, entry)
        assert result is True
        assert all(file.exists() for file in files)


@pytest.mark.usefixtures("stub_step_up")
class TestMultipleEntriesMigration:
    """Test migration of multiple config entries."""

    @pytest.fixture
    def mock_entry_1(self) -> Mock:
        """Create first mock config entry with old format."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_1"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_AREA_ID: "living_room",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
            CONF_THRESHOLD: 50.0,
        }
        entry.options = {}
        entry.title = "Living Room"
        entry.unique_id = "living_room"

        return entry

    @pytest.fixture
    def mock_entry_2(self) -> Mock:
        """Create second mock config entry with old format."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_2"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_AREA_ID: "kitchen",
            CONF_MOTION_SENSORS: ["binary_sensor.motion2"],
            CONF_THRESHOLD: 60.0,
        }
        entry.options = {}
        entry.title = "Kitchen"
        entry.unique_id = "kitchen"

        return entry

    async def test_migrate_multiple_entries(
        self,
        hass: HomeAssistant,
        mock_entry_1: Mock,
        mock_entry_2: Mock,
    ) -> None:
        """Test migrating multiple old entries into one entry."""
        # Mock hass.config_entries.async_entries to return both entries
        hass.config_entries.async_entries = Mock(
            return_value=[mock_entry_1, mock_entry_2]
        )

        # Mock async_update_entry to capture updates
        update_calls = []

        def mock_update(entry, **kwargs):
            update_calls.append((entry, kwargs))
            # Update the entry object
            if "data" in kwargs:
                entry.data = kwargs["data"]
            if "version" in kwargs:
                entry.version = kwargs["version"]

        hass.config_entries.async_update_entry = Mock(side_effect=mock_update)

        # Mock async_remove to track removals and handle UnknownEntry gracefully
        remove_calls = []

        async def mock_remove(entry_id):
            remove_calls.append(entry_id)
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(2, 3),  # 2 devices, 3 entities removed
        ):
            # Migrate the first entry
            result = await async_migrate_entry(hass, mock_entry_1)

            # Migration should succeed
            assert result is True

        # Updates: consolidation with CONF_AREAS, loser marked deleted
        assert len(update_calls) == 2

        # Get all calls for target entry (mock_entry_1)
        target_calls = [call for call in update_calls if call[0] == mock_entry_1]
        assert len(target_calls) == 1

        # Target call: consolidation with CONF_AREAS at CONF_VERSION
        _, consolidation_kwargs = target_calls[0]
        assert consolidation_kwargs["version"] == 13
        assert CONF_AREAS in consolidation_kwargs["data"]
        assert len(consolidation_kwargs["data"][CONF_AREAS]) == 2

        # Verify area configs were preserved
        areas = consolidation_kwargs["data"][CONF_AREAS]
        area_ids = [area[CONF_AREA_ID] for area in areas]
        assert "living_room" in area_ids
        assert "kitchen" in area_ids

        # Check loser entry update
        loser_update = next(call for call in update_calls if call[0] == mock_entry_2)
        _, loser_kwargs = loser_update
        assert loser_kwargs["version"] == CONF_VERSION
        assert loser_kwargs["data"].get("deleted") is True

        # Should remove the second entry
        assert len(remove_calls) == 1
        assert remove_calls[0] == "entry_2"

    async def test_migrate_single_entry(
        self,
        hass: HomeAssistant,
        mock_entry_1: Mock,
        setup_area_registry: dict[str, str],
        mock_update_entry,
    ) -> None:
        """Test migrating a single old entry to new format."""
        area_reg = ar.async_get(hass)

        # Mock hass.config_entries.async_entries to return only one entry
        hass.config_entries.async_entries = Mock(return_value=[mock_entry_1])

        # Use shared mock_update_entry fixture
        hass.config_entries.async_update_entry = Mock(side_effect=mock_update_entry)
        update_calls = mock_update_entry.calls

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(1, 2),  # 1 device, 2 entities removed
        ):
            # Migrate the entry
            result = await async_migrate_entry(hass, mock_entry_1)

            # Migration should succeed
            assert result is True

        # One update: consolidation with CONF_AREAS at CONF_VERSION
        assert len(update_calls) == 1

        # Consolidation with CONF_AREAS
        updated_entry, consolidation_kwargs = update_calls[0]
        assert updated_entry == mock_entry_1
        assert consolidation_kwargs["version"] == 13
        assert CONF_AREAS in consolidation_kwargs["data"]
        assert len(consolidation_kwargs["data"][CONF_AREAS]) == 1

        # Verify area config was preserved and area was created/found
        area = consolidation_kwargs["data"][CONF_AREAS][0]
        area_id = area[CONF_AREA_ID]
        created_area = area_reg.async_get_area(area_id)
        assert created_area is not None
        normalized_name = (
            created_area.name.lower().replace(" ", "").replace("_", "").replace("-", "")
        )
        assert normalized_name == "livingroom" or created_area.name == "Living Room"
        assert area[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]

    async def test_migrate_entry_with_options(
        self,
        hass: HomeAssistant,
        setup_area_registry: dict[str, str],
        mock_update_entry,
    ) -> None:
        """Test that options are merged into data during migration."""
        area_reg = ar.async_get(hass)

        entry = create_mock_entry_v12(
            entry_id="entry_with_options",
            area_id="Options Test Area",
            title="Options Test Area",
            unique_id="options_test_area",
            options={CONF_THRESHOLD: 70.0},
        )

        hass.config_entries.async_entries = Mock(return_value=[entry])
        hass.config_entries.async_update_entry = Mock(side_effect=mock_update_entry)
        update_calls = mock_update_entry.calls

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(1, 2),  # 1 device, 2 entities removed
        ):
            result = await async_migrate_entry(hass, entry)
            assert result is True

        # Consolidation with CONF_AREAS at CONF_VERSION
        assert len(update_calls) == 1
        assert update_calls[0][1]["version"] == 13
        area = update_calls[0][1]["data"][CONF_AREAS][0]
        area_id = area[CONF_AREA_ID]
        # Verify area exists in registry
        created_area = area_reg.async_get_area(area_id)
        assert created_area is not None
        assert area[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]
        assert area[CONF_THRESHOLD] == 70.0  # From options

    async def test_migrate_entry_missing_area_id_uses_title(
        self,
        hass: HomeAssistant,
        setup_area_registry: dict[str, str],
        mock_update_entry,
    ) -> None:
        """Test migration when CONF_AREA_ID is missing but title exists."""
        area_reg = ar.async_get(hass)

        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_no_area_id"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = "My Area"
        entry.unique_id = "my_area"

        hass.config_entries.async_entries = Mock(return_value=[entry])
        hass.config_entries.async_update_entry = Mock(side_effect=mock_update_entry)
        update_calls = mock_update_entry.calls

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(1, 2),  # 1 device, 2 entities removed
        ):
            result = await async_migrate_entry(hass, entry)
            assert result is True

        # Single consolidation call with CONF_AREAS at CONF_VERSION
        assert len(update_calls) == 1
        assert update_calls[0][1]["version"] == 13
        area = update_calls[0][1]["data"][CONF_AREAS][0]
        area_id = area[CONF_AREA_ID]
        # Verify area was created/found in registry
        created_area = area_reg.async_get_area(area_id)
        assert created_area is not None
        assert area_id is not None

    async def test_migrate_entry_missing_area_id_no_fallback(
        self, hass: HomeAssistant
    ) -> None:
        """Test migration fails when CONF_AREA_ID is missing and no fallback."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_no_area_id"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = None
        entry.unique_id = None

        hass.config_entries.async_entries = Mock(return_value=[entry])

        result = await async_migrate_entry(hass, entry)
        assert result is False  # Should fail

    async def test_migrate_multiple_entries_with_unconvertible_entry(
        self,
        hass: HomeAssistant,
        mock_entry_1: Mock,
    ) -> None:
        """Test that an unconvertible entry prevents migration and leaves entries intact."""
        # Create an unconvertible entry (missing CONF_AREA_ID and no fallback)
        unconvertible_entry = Mock(spec=ConfigEntry)
        unconvertible_entry.version = 12
        unconvertible_entry.minor_version = 0
        unconvertible_entry.entry_id = "entry_unconvertible"
        unconvertible_entry.state = ConfigEntryState.LOADED
        unconvertible_entry.data = {
            CONF_MOTION_SENSORS: ["binary_sensor.motion2"],
        }
        unconvertible_entry.options = {}
        unconvertible_entry.title = None
        unconvertible_entry.unique_id = None

        # Mock hass.config_entries.async_entries to return both entries
        hass.config_entries.async_entries = Mock(
            return_value=[mock_entry_1, unconvertible_entry]
        )

        # Track update calls
        update_calls = []

        def mock_update(entry, **kwargs):
            update_calls.append((entry, kwargs))
            if "data" in kwargs:
                entry.data = kwargs["data"]
            if "version" in kwargs:
                entry.version = kwargs["version"]

        hass.config_entries.async_update_entry = Mock(side_effect=mock_update)

        # Track remove calls
        remove_calls = []

        async def mock_remove(entry_id):
            remove_calls.append(entry_id)
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(2, 3),  # 2 devices, 3 entities removed
        ):
            # Attempt migration - should succeed now as it handles partial failures
            result = await async_migrate_entry(hass, mock_entry_1)

            # Migration should succeed (valid entry migrated, invalid removed)
            assert result is True

        # Updates: consolidation with CONF_AREAS, invalid marked deleted
        assert len(update_calls) == 2

        # Get target entry calls (mock_entry_1)
        target_calls = [call for call in update_calls if call[0] == mock_entry_1]
        assert len(target_calls) == 1

        # Target call: consolidation with CONF_AREAS at CONF_VERSION
        _, consolidation_kwargs = target_calls[0]
        assert consolidation_kwargs["version"] == 13
        assert CONF_AREAS in consolidation_kwargs["data"]
        assert len(consolidation_kwargs["data"][CONF_AREAS]) == 1
        assert (
            consolidation_kwargs["data"][CONF_AREAS][0][CONF_AREA_ID] == "living_room"
        )

        # Check invalid entry update (marked as deleted)
        invalid_update = next(
            call for call in update_calls if call[0] == unconvertible_entry
        )
        entry, kwargs = invalid_update
        assert entry == unconvertible_entry
        assert kwargs["version"] == CONF_VERSION
        assert kwargs["data"].get("deleted") is True

        # Verify invalid entry was removed
        assert len(remove_calls) == 1
        assert remove_calls[0] == "entry_unconvertible"


@pytest.mark.usefixtures("stub_step_up")
class TestRegistryCleanup:
    """Test registry cleanup during migration."""

    async def test_cleanup_registry_devices_and_entities(
        self, hass: HomeAssistant
    ) -> None:
        """Test that devices and entities are removed from registries."""
        device_registry = dr.async_get(hass)
        entity_registry = er.async_get(hass)

        # Create mock entities and devices for test entries
        entry_id_1 = "entry_1"
        entry_id_2 = "entry_2"

        # Create mock entity entries using Mock objects
        entity_1 = Mock()
        entity_1.entity_id = "binary_sensor.area_1_occupancy"
        entity_1.config_entry_id = entry_id_1

        entity_2 = Mock()
        entity_2.entity_id = "binary_sensor.area_2_occupancy"
        entity_2.config_entry_id = entry_id_2

        # Add entities to registry
        entity_registry.entities = {
            entity_1.entity_id: entity_1,
            entity_2.entity_id: entity_2,
        }

        # Track remove calls
        remove_calls = []
        entity_registry.async_remove = Mock(side_effect=remove_calls.append)

        # Create mock device entries using Mock objects
        device_1 = Mock()
        device_1.id = "device_1"
        device_1.config_entries = {entry_id_1}

        device_2 = Mock()
        device_2.id = "device_2"
        device_2.config_entries = {entry_id_2}

        mock_devices = [device_1, device_2]

        # Track device remove calls
        device_remove_calls = []
        device_registry.async_remove_device = Mock(
            side_effect=device_remove_calls.append
        )

        # Call cleanup
        with patch(
            "custom_components.area_occupancy.migrations.dr.async_entries_for_config_entry",
            side_effect=lambda _reg, eid: [
                d for d in mock_devices if eid in d.config_entries
            ],
        ):
            (
                devices_removed,
                entities_removed,
            ) = await _cleanup_registry_devices_and_entities(
                hass, [entry_id_1, entry_id_2]
            )

        # Verify entities were removed
        assert entities_removed == 2
        assert len(remove_calls) == 2
        assert entity_1.entity_id in remove_calls
        assert entity_2.entity_id in remove_calls

        # Verify devices were removed
        assert devices_removed == 2
        assert len(device_remove_calls) == 2
        assert device_1.id in device_remove_calls
        assert device_2.id in device_remove_calls

    async def test_cleanup_registry_handles_missing_entities(
        self, hass: HomeAssistant
    ) -> None:
        """Test that cleanup handles missing entities gracefully."""
        device_registry = dr.async_get(hass)
        entity_registry = er.async_get(hass)

        entry_id = "entry_1"

        # Mock entity registry with no entities
        entity_registry.entities = {}
        entity_registry.async_remove = Mock()

        # Mock device registry with no devices
        device_registry.async_remove_device = Mock()

        # Call cleanup - should not raise
        with patch(
            "custom_components.area_occupancy.migrations.dr.async_entries_for_config_entry",
            return_value=[],
        ):
            (
                devices_removed,
                entities_removed,
            ) = await _cleanup_registry_devices_and_entities(hass, [entry_id])

        # Verify no errors and counts are zero
        assert devices_removed == 0
        assert entities_removed == 0

    async def test_migrate_calls_registry_cleanup(
        self,
        hass: HomeAssistant,
    ) -> None:
        """Test that migration calls registry cleanup."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_1"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_AREA_ID: "area_1",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = "Area 1"
        entry.unique_id = "area_1"

        hass.config_entries.async_entries = Mock(return_value=[entry])

        update_calls = []

        def mock_update(entry, **kwargs):
            update_calls.append((entry, kwargs))
            if "data" in kwargs:
                entry.data = kwargs["data"]
            if "version" in kwargs:
                entry.version = kwargs["version"]

        hass.config_entries.async_update_entry = Mock(side_effect=mock_update)

        # Mock registry cleanup to verify it's called
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(2, 3),  # 2 devices, 3 entities removed
        ) as mock_cleanup:
            result = await async_migrate_entry(hass, entry)

            # Migration should succeed
            assert result is True

            # Registry cleanup should be called with all entry IDs
            mock_cleanup.assert_called_once()
            call_args = mock_cleanup.call_args
            assert call_args[0][1] == [entry.entry_id]  # Check entry_ids argument


class TestAreaMatchingHelpers:
    """Test area matching helper functions."""

    @pytest.mark.parametrize(
        ("input_name", "expected"),
        [
            # Basic normalization
            ("Living Room", "livingroom"),
            ("living_room", "livingroom"),
            ("living-room", "livingroom"),
            ("LIVING ROOM", "livingroom"),
            # Edge cases
            ("", ""),
            ("   ", ""),
            ("Test Area 123", "testarea123"),
            # Multiple spaces/underscores/hyphens
            ("Living  Room", "livingroom"),
            ("living__room", "livingroom"),
            ("living--room", "livingroom"),
        ],
    )
    def test_normalize_area_name(self, input_name: str, expected: str) -> None:
        """Test area name normalization."""
        assert _normalize_area_name(input_name) == expected

    @pytest.mark.parametrize(
        ("search_name", "expected_area_name"),
        [
            ("Living Room", "Living Room"),
            ("living_room", "Living Room"),
            ("LIVING-ROOM", "Living Room"),
            ("KITCHEN", "Kitchen"),
            ("Non Existent", None),
        ],
    )
    def test_find_area_by_normalized_name(
        self,
        hass: HomeAssistant,
        setup_area_registry: dict[str, str],
        search_name: str,
        expected_area_name: str | None,
    ) -> None:
        """Test finding area by normalized name."""
        area_reg = ar.async_get(hass)
        found_id = _find_area_by_normalized_name(area_reg, search_name)
        if expected_area_name:
            expected_id = setup_area_registry[expected_area_name]
            assert found_id == expected_id
        else:
            assert found_id is None

    def test_fuzzy_match_area(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """Test fuzzy area matching."""
        area_reg = ar.async_get(hass)

        # Use existing areas from setup_area_registry fixture
        living_room_id = setup_area_registry["Living Room"]

        # Create one new area for testing
        master_bedroom = area_reg.async_create("Master Bedroom")

        # Test high similarity match
        found_id = _fuzzy_match_area(area_reg, "Living Room", threshold=0.8)
        assert found_id == living_room_id

        found_id = _fuzzy_match_area(area_reg, "LivingRm", threshold=0.7)
        assert found_id == living_room_id

        # Test with lower threshold
        found_id = _fuzzy_match_area(area_reg, "Living", threshold=0.5)
        assert found_id == living_room_id

        # Test no match below threshold
        found_id = _fuzzy_match_area(area_reg, "Completely Different", threshold=0.8)
        assert found_id is None

        # Test exact match
        found_id = _fuzzy_match_area(area_reg, "Master Bedroom", threshold=0.8)
        assert found_id == master_bedroom.id

        # Test case insensitive
        found_id = _fuzzy_match_area(area_reg, "MASTER BEDROOM", threshold=0.8)
        assert found_id == master_bedroom.id

    def test_find_or_create_area_exact_id_match(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """Test finding area by exact ID match."""
        area_reg = ar.async_get(hass)
        # Use existing area ID from setup_area_registry
        living_room_id = setup_area_registry["Living Room"]
        # Should find by exact ID
        found_id = _find_or_create_area(area_reg, living_room_id)
        assert found_id == living_room_id

    @pytest.mark.parametrize(
        ("search_value", "expected_area_name"),
        [
            ("Living Room", "Living Room"),
            ("living_room", "Living Room"),
            ("Living-Room", "Living Room"),
            ("Kitchen", "Kitchen"),
            ("Kitchn", "Kitchen"),  # Fuzzy match
        ],
    )
    def test_find_or_create_area_matching(
        self,
        hass: HomeAssistant,
        setup_area_registry: dict[str, str],
        search_value: str,
        expected_area_name: str,
    ) -> None:
        """Test finding area with various matching strategies."""
        area_reg = ar.async_get(hass)
        expected_id = setup_area_registry[expected_area_name]

        found_id = _find_or_create_area(area_reg, search_value)
        assert found_id == expected_id

    def test_find_or_create_area_creates_new(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """Test creating new area when no match found."""
        area_reg = ar.async_get(hass)

        # Count existing areas
        initial_count = len(area_reg.areas)

        # Should create new area
        new_area_id = _find_or_create_area(area_reg, "Brand New Area")

        # Verify area was created
        assert new_area_id is not None
        assert len(area_reg.areas) == initial_count + 1

        # Verify area exists
        created_area = area_reg.async_get_area(new_area_id)
        assert created_area is not None
        assert created_area.name == "Brand New Area"


@pytest.mark.usefixtures("stub_step_up")
class TestMigrationEdgeCases:
    """Test migration edge cases and error scenarios."""

    async def test_migrate_entry_deleted_during_migration(
        self, hass: HomeAssistant
    ) -> None:
        """Test entry marked deleted during lock wait."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_deleted"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_AREA_ID: "test_area",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = "Test Area"
        entry.unique_id = "test_area"

        # Mock entry to be marked deleted
        entry.data["deleted"] = True

        # Mock hass.config_entries.async_entries
        hass.config_entries.async_entries = Mock(return_value=[entry])

        result = await async_migrate_entry(hass, entry)
        assert result is False

    async def test_migrate_entry_disappears_during_migration(
        self, hass: HomeAssistant
    ) -> None:
        """Test entry removed from registry during migration."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_disappears"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_AREA_ID: "test_area",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = "Test Area"
        entry.unique_id = "test_area"

        # Mock hass.config_entries.async_entries to simulate entry disappearing
        # First call returns the entry (early check), second call (inside _migrate) returns empty
        call_count = 0

        def mock_entries(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call (early check): return entry
                return [entry]
            # Subsequent calls (inside _migrate): entry disappeared
            return []

        hass.config_entries.async_entries = Mock(side_effect=mock_entries)

        # Mock async_remove
        async def mock_remove(entry_id):
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(0, 0),
        ):
            result = await async_migrate_entry(hass, entry)
            # Should return False when entry disappears during migration
            assert result is False

    async def test_migrate_filters_invalid_areas(
        self,
        hass: HomeAssistant,
        setup_area_registry: dict[str, str],
    ) -> None:
        """Test that invalid area IDs are filtered out during migration."""
        # Use existing area from setup_area_registry for valid area
        living_room_id = setup_area_registry["Living Room"]

        entry1 = Mock(spec=ConfigEntry)
        entry1.version = 12
        entry1.minor_version = 0
        entry1.entry_id = "entry_1"
        entry1.state = ConfigEntryState.LOADED
        entry1.data = {
            CONF_AREA_ID: living_room_id,  # Valid area ID
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry1.options = {}
        entry1.title = "Living Room"
        entry1.unique_id = "living_room"

        entry2 = Mock(spec=ConfigEntry)
        entry2.version = 12
        entry2.minor_version = 0
        entry2.entry_id = "entry_2"
        entry2.state = ConfigEntryState.LOADED
        entry2.data = {
            CONF_AREA_ID: "invalid_area_id_that_does_not_exist",  # Invalid area ID (non-existent UUID-like ID)
            CONF_MOTION_SENSORS: ["binary_sensor.motion2"],
        }
        entry2.options = {}
        entry2.title = "Invalid Area"
        entry2.unique_id = "invalid_area"

        hass.config_entries.async_entries = Mock(return_value=[entry1, entry2])

        update_calls = []

        def mock_update(entry, **kwargs):
            update_calls.append((entry, kwargs))
            if "data" in kwargs:
                entry.data = kwargs["data"]
            if "version" in kwargs:
                entry.version = kwargs["version"]

        hass.config_entries.async_update_entry = Mock(side_effect=mock_update)

        # Mock async_remove to handle UnknownEntry gracefully
        async def mock_remove(entry_id):
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(1, 2),
        ):
            result = await async_migrate_entry(hass, entry1)
            assert result is True

        # Should have updated target entry with only valid area
        # Note: Invalid area IDs will be converted to area configs via _find_or_create_area
        # which creates new areas, so they become valid. The filtering happens based on
        # whether the area exists in the registry after conversion.
        assert len(update_calls) >= 1
        target_update = next(call for call in update_calls if call[0] == entry1)
        _, target_kwargs = target_update
        assert CONF_AREAS in target_kwargs["data"]
        areas = target_kwargs["data"][CONF_AREAS]
        # Should have at least one area (the valid one)
        assert len(areas) >= 1
        # Verify the valid area is present
        area_ids = [area[CONF_AREA_ID] for area in areas]
        assert living_room_id in area_ids

    async def test_migrate_entry_no_valid_areas_after_filtering(
        self, hass: HomeAssistant
    ) -> None:
        """Test migration fails when all areas are filtered out as invalid."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_no_valid"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            CONF_AREA_ID: "invalid_area_id_that_does_not_exist",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = "Invalid Area"
        entry.unique_id = "invalid_area"

        hass.config_entries.async_entries = Mock(return_value=[entry])

        update_calls = []
        hass.config_entries.async_update_entry = Mock(
            side_effect=lambda e, **kw: update_calls.append((e, kw))
        )

        # Mock area registry to return None for async_get_area after area creation
        # This simulates a scenario where the area was created but then doesn't exist
        # when we try to filter it (e.g., area was deleted between creation and filtering)
        def mock_async_get_area(area_id):
            # Return None to simulate area doesn't exist (filtered out)
            return None

        def mock_async_get_area_by_name(name):
            return None

        # Create a mock area entry for async_create
        mock_created_area = Mock()
        mock_created_area.id = "created_but_invalid"
        mock_created_area.name = "Invalid Area"

        # Mock registry cleanup
        with (
            patch(
                "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
                return_value=(0, 0),
            ),
            patch(
                "custom_components.area_occupancy.migrations.ar.async_get"
            ) as mock_ar_get,
        ):
            # Create a mock area registry
            mock_area_reg = Mock()
            mock_area_reg.async_get_area = Mock(side_effect=mock_async_get_area)
            mock_area_reg.async_get_area_by_name = Mock(
                side_effect=mock_async_get_area_by_name
            )
            mock_area_reg.async_create = Mock(return_value=mock_created_area)
            mock_area_reg.areas = {}  # Empty areas dict for normalized/fuzzy matching
            mock_ar_get.return_value = mock_area_reg

            result = await async_migrate_entry(hass, entry)
            assert result is False

        # Should not have updated entry
        assert len(update_calls) == 0

    async def test_migrate_entry_no_area_configs_after_conversion(
        self, hass: HomeAssistant
    ) -> None:
        """Test migration fails when _combine_config_entries returns empty list."""
        entry = Mock(spec=ConfigEntry)
        entry.version = 12
        entry.minor_version = 0
        entry.entry_id = "entry_no_configs"
        entry.state = ConfigEntryState.LOADED
        entry.data = {
            # Missing CONF_AREA_ID and no fallback
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry.options = {}
        entry.title = None
        entry.unique_id = None

        hass.config_entries.async_entries = Mock(return_value=[entry])

        update_calls = []
        hass.config_entries.async_update_entry = Mock(
            side_effect=lambda e, **kw: update_calls.append((e, kw))
        )

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(0, 0),
        ):
            result = await async_migrate_entry(hass, entry)
            assert result is False

        # Should not have updated entry
        assert len(update_calls) == 0


@pytest.mark.usefixtures("stub_step_up")
class TestConcurrentMigration:
    """Test concurrent migration behavior."""

    async def test_migration_already_completed_by_another_entry(
        self, hass: HomeAssistant
    ) -> None:
        """Test early exit when migration already completed by another entry."""
        entry1 = Mock(spec=ConfigEntry)
        entry1.version = 12
        entry1.minor_version = 0
        entry1.entry_id = "entry_1"
        entry1.state = ConfigEntryState.LOADED
        entry1.data = {
            CONF_AREA_ID: "area_1",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry1.options = {}
        entry1.title = "Area 1"
        entry1.unique_id = "area_1"

        # Entry already migrated (at current version)
        entry2 = Mock(spec=ConfigEntry)
        entry2.version = CONF_VERSION
        entry2.minor_version = CONF_VERSION_MINOR
        entry2.entry_id = "entry_2"
        entry2.state = ConfigEntryState.LOADED
        entry2.data = {CONF_AREAS: []}
        entry2.options = {}

        # Mock hass.config_entries.async_entries to return migrated entry
        # This simulates the scenario where migration was already completed
        hass.config_entries.async_entries = Mock(return_value=[entry2])

        update_calls = []
        hass.config_entries.async_update_entry = Mock(
            side_effect=lambda e, **kw: update_calls.append((e, kw))
        )

        # Mock async_remove
        async def mock_remove(entry_id):
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(0, 0),
        ):
            result = await async_migrate_entry(hass, entry1)
            # Should succeed (early exit, no migration needed)
            assert result is True

        # Should not have updated entry (already migrated)
        assert len(update_calls) == 0

    async def test_concurrent_migration_lock_prevents_duplicate_migrations(
        self,
        hass: HomeAssistant,
    ) -> None:
        """Test that lock prevents concurrent migrations from running simultaneously."""
        entry1 = Mock(spec=ConfigEntry)
        entry1.version = 12
        entry1.minor_version = 0
        entry1.entry_id = "entry_1"
        entry1.state = ConfigEntryState.LOADED
        entry1.data = {
            CONF_AREA_ID: "area_1",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
        }
        entry1.options = {}
        entry1.title = "Area 1"
        entry1.unique_id = "area_1"

        entry2 = Mock(spec=ConfigEntry)
        entry2.version = 12
        entry2.minor_version = 0
        entry2.entry_id = "entry_2"
        entry2.state = ConfigEntryState.LOADED
        entry2.data = {
            CONF_AREA_ID: "area_2",
            CONF_MOTION_SENSORS: ["binary_sensor.motion2"],
        }
        entry2.options = {}
        entry2.title = "Area 2"
        entry2.unique_id = "area_2"

        # Mock entries to return both old entries
        hass.config_entries.async_entries = Mock(return_value=[entry1, entry2])

        update_calls = []

        def mock_update(entry, **kwargs):
            update_calls.append((entry, kwargs))
            if "data" in kwargs:
                entry.data = kwargs["data"]
            if "version" in kwargs:
                entry.version = kwargs["version"]

        hass.config_entries.async_update_entry = Mock(side_effect=mock_update)

        # Mock async_remove
        async def mock_remove(entry_id):
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(2, 3),
        ):
            # Start two migrations concurrently
            task1 = asyncio.create_task(async_migrate_entry(hass, entry1))
            task2 = asyncio.create_task(async_migrate_entry(hass, entry2))

            # Wait for both to complete
            results = await asyncio.gather(task1, task2)

            # One should succeed (target entry), one should fail (consolidated entry)
            assert results[0] is True or results[1] is True
            # Both should complete (not hang due to deadlock)
            assert len(results) == 2

        # Should have updated entries (target + marked deleted)
        assert len(update_calls) >= 1


@pytest.mark.usefixtures("stub_step_up")
class TestErrorHandling:
    """Test error handling in migration."""

    async def test_migrate_entry_exception_handling(self, hass: HomeAssistant) -> None:
        """Test exception handling in _migrate() function."""
        entry = create_mock_entry_v12(
            entry_id="entry_exception",
            area_id="area_1",
            title="Area 1",
            unique_id="area_1",
        )

        # Mock hass.config_entries.async_entries to raise exception inside _migrate()
        # First call succeeds (early check), second call (inside _migrate) raises exception
        call_count = 0

        def mock_entries(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # First call (early check): return entry
                return [entry]
            # Subsequent calls (inside _migrate): raise exception
            raise RuntimeError("Test exception")

        hass.config_entries.async_entries = Mock(side_effect=mock_entries)

        # Mock async_remove
        async def mock_remove(entry_id):
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(0, 0),
        ):
            result = await async_migrate_entry(hass, entry)
            # Should return False on exception
            assert result is False

    async def test_migrate_entry_update_entry_exception(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """Test handling of exception during entry update."""
        # Use existing area from setup_area_registry
        living_room_id = setup_area_registry["Living Room"]

        entry = create_mock_entry_v12(
            entry_id="entry_update_exception",
            area_id=living_room_id,
            title="Living Room",
            unique_id="living_room",
        )

        hass.config_entries.async_entries = Mock(return_value=[entry])

        # Mock async_update_entry to raise exception
        hass.config_entries.async_update_entry = Mock(
            side_effect=RuntimeError("Update failed")
        )

        # Mock async_remove
        async def mock_remove(entry_id):
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock registry cleanup
        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(0, 0),
        ):
            result = await async_migrate_entry(hass, entry)
            # Should return False on exception
            assert result is False

    async def test_migrate_entry_area_registry_exception(
        self, hass: HomeAssistant
    ) -> None:
        """Test handling of exception when accessing area registry."""
        entry = create_mock_entry_v12(
            entry_id="entry_area_registry_exception",
            area_id="area_1",
            title="Area 1",
            unique_id="area_1",
        )

        hass.config_entries.async_entries = Mock(return_value=[entry])

        # Mock async_remove
        async def mock_remove(entry_id):
            return True

        hass.config_entries.async_remove = Mock(side_effect=mock_remove)

        # Mock area registry to raise exception
        with patch(
            "custom_components.area_occupancy.migrations.ar.async_get",
            side_effect=RuntimeError("Area registry error"),
        ):
            result = await async_migrate_entry(hass, entry)
            # Should return False on exception
            assert result is False


class TestMigrateSleepSensorToList:
    """Test _migrate_sleep_sensor_to_list function."""

    def test_converts_old_single_sensor_to_list(self) -> None:
        """Test migration converts old single sensor key to list."""
        data = {
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.alice",
                    CONF_PERSON_SLEEP_SENSOR: "sensor.phone_sleep",
                    CONF_PERSON_SLEEP_AREA: "bedroom",
                }
            ]
        }

        result = _migrate_sleep_sensor_to_list(data)

        assert result is True
        person = data[CONF_PEOPLE][0]
        assert person[CONF_PERSON_SLEEP_SENSORS] == ["sensor.phone_sleep"]
        assert CONF_PERSON_SLEEP_SENSOR not in person

    def test_skips_already_migrated(self) -> None:
        """Test migration is idempotent when sleep_sensors already present."""
        data = {
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.alice",
                    CONF_PERSON_SLEEP_SENSORS: ["sensor.phone_sleep"],
                    CONF_PERSON_SLEEP_AREA: "bedroom",
                }
            ]
        }

        result = _migrate_sleep_sensor_to_list(data)

        assert result is False
        assert data[CONF_PEOPLE][0][CONF_PERSON_SLEEP_SENSORS] == ["sensor.phone_sleep"]

    def test_handles_no_people(self) -> None:
        """Test migration handles missing people config."""
        data: dict = {}

        result = _migrate_sleep_sensor_to_list(data)

        assert result is False

    def test_handles_missing_old_sensor_key(self) -> None:
        """Test migration handles person without old sensor key."""
        data = {
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.alice",
                    CONF_PERSON_SLEEP_AREA: "bedroom",
                }
            ]
        }

        result = _migrate_sleep_sensor_to_list(data)

        assert result is True
        assert data[CONF_PEOPLE][0][CONF_PERSON_SLEEP_SENSORS] == []

    def test_handles_multiple_people(self) -> None:
        """Test migration converts all people."""
        data = {
            CONF_PEOPLE: [
                {
                    CONF_PERSON_ENTITY: "person.alice",
                    CONF_PERSON_SLEEP_SENSOR: "sensor.alice_sleep",
                    CONF_PERSON_SLEEP_AREA: "bedroom",
                },
                {
                    CONF_PERSON_ENTITY: "person.bob",
                    CONF_PERSON_SLEEP_SENSOR: "sensor.bob_sleep",
                    CONF_PERSON_SLEEP_AREA: "bedroom",
                },
            ]
        }

        result = _migrate_sleep_sensor_to_list(data)

        assert result is True
        assert data[CONF_PEOPLE][0][CONF_PERSON_SLEEP_SENSORS] == ["sensor.alice_sleep"]
        assert data[CONF_PEOPLE][1][CONF_PERSON_SLEEP_SENSORS] == ["sensor.bob_sleep"]


class TestMigrateAreasToSubentries:
    """v18 -> v19 moves each area from the CONF_AREAS list into a subentry."""

    def _entry(self, hass: HomeAssistant, areas, *, in_options: bool = False):
        """A v18 entry holding its areas in the legacy list."""
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="Area Occupancy Detection",
            version=18,
            data={} if in_options else {CONF_AREAS: areas},
            options={CONF_AREAS: areas} if in_options else {},
        )
        entry.add_to_hass(hass)
        return entry

    def _areas(self, entry) -> dict[str, dict]:
        """Area data by title for the entry's area subentries."""
        return {
            subentry.title: dict(subentry.data)
            for subentry in entry.subentries.values()
            if subentry.subentry_type == SUBENTRY_TYPE_AREA
        }

    async def test_each_area_becomes_a_subentry(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        living_room = setup_area_registry["Living Room"]
        kitchen = setup_area_registry["Kitchen"]
        entry = self._entry(
            hass,
            [
                {CONF_AREA_ID: living_room, CONF_THRESHOLD: 60},
                {CONF_AREA_ID: kitchen, CONF_THRESHOLD: 40},
            ],
        )

        _migrate_areas_to_subentries(hass, entry)

        areas = self._areas(entry)
        assert set(areas) == {"Living Room", "Kitchen"}
        assert areas["Living Room"][CONF_THRESHOLD] == 60
        assert areas["Kitchen"][CONF_THRESHOLD] == 40
        # Titles come from the HA area registry; unique_id is the area id.
        by_unique_id = {
            subentry.unique_id: subentry.title for subentry in entry.subentries.values()
        }
        assert by_unique_id == {living_room: "Living Room", kitchen: "Kitchen"}
        # The legacy key is gone once every area has moved.
        assert CONF_AREAS not in entry.data
        assert CONF_AREAS not in entry.options

    async def test_areas_stored_in_options_also_migrate(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        living_room = setup_area_registry["Living Room"]
        entry = self._entry(hass, [{CONF_AREA_ID: living_room}], in_options=True)

        _migrate_areas_to_subentries(hass, entry)

        assert set(self._areas(entry)) == {"Living Room"}
        assert CONF_AREAS not in entry.options

    async def test_running_twice_is_a_no_op(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        entry = self._entry(hass, [{CONF_AREA_ID: setup_area_registry["Living Room"]}])

        _migrate_areas_to_subentries(hass, entry)
        first = dict(entry.subentries)
        _migrate_areas_to_subentries(hass, entry)

        assert entry.subentries == first

    async def test_unknown_area_id_still_migrates_using_the_id_as_title(
        self, hass: HomeAssistant
    ) -> None:
        # A deleted HA area must not block the upgrade; the row is preserved
        # so the orphan cleanup can deal with it after setup.
        entry = self._entry(hass, [{CONF_AREA_ID: "deleted_area"}])

        _migrate_areas_to_subentries(hass, entry)

        assert set(self._areas(entry)) == {"deleted_area"}

    async def test_malformed_rows_are_skipped(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        living_room = setup_area_registry["Living Room"]
        entry = self._entry(hass, ["not-a-dict", {}, {CONF_AREA_ID: living_room}])

        _migrate_areas_to_subentries(hass, entry)

        assert set(self._areas(entry)) == {"Living Room"}

    async def test_non_list_areas_key_is_ignored(self, hass: HomeAssistant) -> None:
        entry = self._entry(hass, [])
        hass.config_entries.async_update_entry(entry, data={CONF_AREAS: "nonsense"})

        _migrate_areas_to_subentries(hass, entry)

        assert self._areas(entry) == {}

    async def test_existing_device_and_entities_are_relinked(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        living_room = setup_area_registry["Living Room"]
        entry = self._entry(hass, [{CONF_AREA_ID: living_room}])

        dev_reg = dr.async_get(hass)
        device = dev_reg.async_get_or_create(
            config_entry_id=entry.entry_id,
            identifiers={(DOMAIN, living_room)},
            name="Living Room",
        )
        ent_reg = er.async_get(hass)
        entity = ent_reg.async_get_or_create(
            "sensor",
            DOMAIN,
            "living_room_probability",
            config_entry=entry,
            device_id=device.id,
        )
        assert device.config_subentry_id is None
        assert entity.config_subentry_id is None

        _migrate_areas_to_subentries(hass, entry)

        subentry_id = next(iter(entry.subentries))
        moved = dev_reg.async_get_device_by_identifier(
            (DOMAIN, living_room), entry.entry_id
        )
        assert moved is not None
        assert moved.config_subentry_id == subentry_id
        assert ent_reg.async_get(entity.entity_id).config_subentry_id == subentry_id

    async def test_migrate_entry_bumps_version_to_19(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        entry = self._entry(hass, [{CONF_AREA_ID: setup_area_registry["Living Room"]}])

        assert await async_migrate_entry(hass, entry) is True

        assert entry.version == CONF_VERSION
        assert set(self._areas(entry)) == {"Living Room"}


class TestMigrateMotionTimeoutDefault:
    """v19 -> v20: areas still at the old 300 s default move to 90 s (#604).

    The setting never reached learning before, so a stored 300 was the old
    default, not a tuned value; any other value is left alone.
    """

    async def test_only_the_old_default_moves(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="Area Occupancy Detection",
            version=18,
            data={
                CONF_AREAS: [
                    {
                        CONF_AREA_ID: setup_area_registry["Living Room"],
                        CONF_MOTION_TIMEOUT: 300,
                    },
                    {
                        CONF_AREA_ID: setup_area_registry["Kitchen"],
                        CONF_MOTION_TIMEOUT: 120,
                    },
                    {CONF_AREA_ID: setup_area_registry["Testing"]},
                ]
            },
        )
        entry.add_to_hass(hass)
        _migrate_areas_to_subentries(hass, entry)
        hass.config_entries.async_update_entry(entry, version=19)

        assert await async_migrate_entry(hass, entry)

        assert entry.version == CONF_VERSION
        timeouts = {
            subentry.title: subentry.data.get(CONF_MOTION_TIMEOUT)
            for subentry in entry.subentries.values()
            if subentry.subentry_type == SUBENTRY_TYPE_AREA
        }
        assert timeouts == {"Living Room": 90, "Kitchen": 120, "Testing": None}


class TestMigrateWaspIntoHold:
    """v20 -> v21, Wasp in Box 2.0 (#705): the hold is the one switch."""

    RETIRED = {
        "wasp_motion_timeout": 300,
        "wasp_weight": 0.8,
        "wasp_verification_delay": 0,
    }

    @staticmethod
    def _entry(
        hass: HomeAssistant, setup_area_registry: dict[str, str], area: dict
    ) -> MockConfigEntry:
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="Area Occupancy Detection",
            version=18,
            data={
                CONF_AREAS: [{CONF_AREA_ID: setup_area_registry["Living Room"], **area}]
            },
        )
        entry.add_to_hass(hass)
        _migrate_areas_to_subentries(hass, entry)
        hass.config_entries.async_update_entry(entry, version=20)
        return entry

    @staticmethod
    def _area_data(entry: MockConfigEntry) -> dict:
        (subentry,) = [
            s
            for s in entry.subentries.values()
            if s.subentry_type == SUBENTRY_TYPE_AREA
        ]
        return dict(subentry.data)

    @pytest.mark.parametrize(
        ("stored", "expected"),
        [
            ({CONF_WASP_ENABLED: True}, True),
            ({CONF_WASP_ENABLED: False}, False),
            ({}, False),
            ({CONF_WASP_ENABLED: True, CONF_CLOSED_DOOR_HOLD: False}, False),
            ({CONF_WASP_ENABLED: True, CONF_CLOSED_DOOR_HOLD: True}, True),
            ({CONF_WASP_ENABLED: False, CONF_CLOSED_DOOR_HOLD: True}, True),
            ({CONF_WASP_ENABLED: False, CONF_CLOSED_DOOR_HOLD: False}, False),
            ({CONF_CLOSED_DOOR_HOLD: True}, True),
        ],
    )
    async def test_every_combination(
        self,
        hass: HomeAssistant,
        setup_area_registry: dict[str, str],
        stored: dict,
        expected: bool,
    ) -> None:
        entry = self._entry(
            hass,
            setup_area_registry,
            {**stored, **self.RETIRED, CONF_MOTION_TIMEOUT: 90},
        )

        assert await async_migrate_entry(hass, entry)

        assert entry.version == CONF_VERSION
        data = self._area_data(entry)
        assert data[CONF_CLOSED_DOOR_HOLD] is expected
        assert CONF_WASP_ENABLED not in data
        assert not set(self.RETIRED) & set(data)
        # Everything else is left as it was.
        assert data[CONF_MOTION_TIMEOUT] == 90

    @pytest.mark.parametrize("duration", [0, 600, 3600])
    async def test_max_duration_carries_over(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str], duration: int
    ) -> None:
        entry = self._entry(
            hass,
            setup_area_registry,
            {CONF_WASP_ENABLED: True, CONF_WASP_MAX_DURATION: duration},
        )
        assert await async_migrate_entry(hass, entry)
        assert self._area_data(entry)[CONF_WASP_MAX_DURATION] == duration

    async def test_running_it_twice_changes_nothing(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        entry = self._entry(
            hass, setup_area_registry, {CONF_WASP_ENABLED: True, **self.RETIRED}
        )
        _migrate_wasp_into_hold(hass, entry)
        once = self._area_data(entry)
        _migrate_wasp_into_hold(hass, entry)
        assert self._area_data(entry) == once


class TestLegacyEntriesReachCurrent:
    """Old entries step all the way up and keep their areas (#878)."""

    @staticmethod
    def _area_titles(entry: MockConfigEntry) -> set[str]:
        return {
            subentry.title
            for subentry in entry.subentries.values()
            if subentry.subentry_type == SUBENTRY_TYPE_AREA
        }

    async def test_a_v15_entry_moves_its_areas_into_subentries(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """2025.12.2 and 2025.12.3 stored v15, which no step used to match."""
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="Area Occupancy Detection",
            version=15,
            data={
                CONF_AREAS: [
                    {
                        CONF_AREA_ID: setup_area_registry["Living Room"],
                        CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                    },
                    {
                        CONF_AREA_ID: setup_area_registry["Kitchen"],
                        CONF_MOTION_SENSORS: ["binary_sensor.motion2"],
                    },
                ]
            },
        )
        entry.add_to_hass(hass)

        assert await async_migrate_entry(hass, entry) is True

        assert entry.version == CONF_VERSION
        assert self._area_titles(entry) == {"Living Room", "Kitchen"}

    async def test_a_single_area_entry_from_before_v13_keeps_its_area(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """The consolidation used to stamp v21 and skip the subentry move."""
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="Living Room",
            version=12,
            unique_id="living_room",
            data={
                CONF_AREA_ID: setup_area_registry["Living Room"],
                CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                CONF_THRESHOLD: 50.0,
            },
        )
        entry.add_to_hass(hass)

        with patch(
            "custom_components.area_occupancy.migrations._cleanup_registry_devices_and_entities",
            return_value=(0, 0),
        ):
            assert await async_migrate_entry(hass, entry) is True

        assert entry.version == CONF_VERSION
        assert self._area_titles(entry) == {"Living Room"}

    async def test_an_entry_already_stamped_current_gets_its_areas_back(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """Someone who upgraded before the fix has v21 with the legacy list."""
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="Area Occupancy Detection",
            version=CONF_VERSION,
            data={
                CONF_AREAS: [
                    {
                        CONF_AREA_ID: setup_area_registry["Living Room"],
                        CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                    }
                ]
            },
        )
        entry.add_to_hass(hass)

        assert async_rescue_stranded_areas(hass, entry) is True

        assert self._area_titles(entry) == {"Living Room"}
        assert CONF_AREAS not in entry.data
        # A second run finds nothing left to do.
        assert async_rescue_stranded_areas(hass, entry) is False

    async def test_a_healthy_entry_is_left_alone(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        entry = MockConfigEntry(
            domain=DOMAIN, title="Area Occupancy Detection", version=CONF_VERSION
        )
        entry.add_to_hass(hass)

        assert async_rescue_stranded_areas(hass, entry) is False

    async def test_the_rescue_keeps_a_chosen_timeout_on_existing_areas(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """Only restored areas move from the old 300 s default."""
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="Area Occupancy Detection",
            version=CONF_VERSION,
            data={
                CONF_AREAS: [
                    {
                        CONF_AREA_ID: setup_area_registry["Living Room"],
                        CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                        CONF_MOTION_TIMEOUT: 300,
                    }
                ]
            },
            subentries_data=[
                {
                    "data": {
                        CONF_AREA_ID: setup_area_registry["Kitchen"],
                        CONF_MOTION_TIMEOUT: 300,
                    },
                    "subentry_type": SUBENTRY_TYPE_AREA,
                    "title": "Kitchen",
                    "unique_id": setup_area_registry["Kitchen"],
                }
            ],
        )
        entry.add_to_hass(hass)

        assert async_rescue_stranded_areas(hass, entry) is True

        timeouts = {
            s.title: s.data.get(CONF_MOTION_TIMEOUT)
            for s in entry.subentries.values()
            if s.subentry_type == SUBENTRY_TYPE_AREA
        }
        assert timeouts["Kitchen"] == 300
        assert timeouts["Living Room"] != 300


class TestOldSettingsAreCleanedUp:
    """Version steps tidy what old releases stored and keep the rest."""

    async def test_energy_sensors_go_and_other_settings_stay(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """v15: Wh sensors and their weight were never usable as power."""
        entry = MockConfigEntry(
            domain=DOMAIN,
            version=15,
            data={
                CONF_AREAS: [
                    {
                        CONF_AREA_ID: setup_area_registry["Living Room"],
                        CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                        CONF_THRESHOLD: 63.0,
                        "energy_sensors": ["sensor.tv_energy"],
                        "weight_energy": 0.4,
                    }
                ]
            },
        )
        entry.add_to_hass(hass)

        assert await async_migrate_entry(hass, entry) is True

        (subentry,) = entry.subentries.values()
        assert "energy_sensors" not in subentry.data
        assert "weight_energy" not in subentry.data
        assert subentry.data[CONF_THRESHOLD] == 63.0
        assert subentry.data[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]

    async def test_sleep_sensors_become_lists_in_data_and_options(
        self, hass: HomeAssistant
    ) -> None:
        """v16: each person's one sleep sensor becomes a list, wherever stored."""

        def person(name: str) -> dict:
            return {
                CONF_PERSON_ENTITY: f"person.{name}",
                CONF_PERSON_SLEEP_SENSOR: f"binary_sensor.{name}_asleep",
                CONF_PERSON_SLEEP_AREA: "bedroom",
            }

        entry = MockConfigEntry(
            domain=DOMAIN,
            version=16,
            data={CONF_PEOPLE: [person("sam")]},
            # A broken row is left as it is rather than failing the upgrade.
            options={CONF_PEOPLE: ["broken", person("alex")], "sleep_start": "22:00"},
        )
        entry.add_to_hass(hass)

        assert await async_migrate_entry(hass, entry) is True

        assert entry.version == CONF_VERSION
        [sam] = entry.data[CONF_PEOPLE]
        assert sam[CONF_PERSON_SLEEP_SENSORS] == ["binary_sensor.sam_asleep"]
        broken, alex = entry.options[CONF_PEOPLE]
        assert broken == "broken"
        assert alex[CONF_PERSON_SLEEP_SENSORS] == ["binary_sensor.alex_asleep"]
        assert alex[CONF_PERSON_SLEEP_AREA] == "bedroom"
        assert entry.options["sleep_start"] == "22:00"

    async def test_subentries_other_than_areas_are_left_alone(
        self, hass: HomeAssistant
    ) -> None:
        """The timeout and Wasp in Box steps only touch area subentries."""
        stored = {CONF_MOTION_TIMEOUT: 300, CONF_WASP_ENABLED: True}
        entry = MockConfigEntry(
            domain=DOMAIN,
            version=19,
            subentries_data=[
                {
                    "data": stored,
                    "subentry_type": "other",
                    "title": "Other",
                    "unique_id": "other",
                }
            ],
        )
        entry.add_to_hass(hass)

        assert await async_migrate_entry(hass, entry) is True

        (subentry,) = entry.subentries.values()
        assert dict(subentry.data) == stored

    async def test_the_areas_list_stays_until_every_area_has_moved(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """A move that didn't happen leaves the old list to retry from."""
        areas = [{CONF_AREA_ID: setup_area_registry["Living Room"]}]
        entry = MockConfigEntry(domain=DOMAIN, version=18, data={CONF_AREAS: areas})
        entry.add_to_hass(hass)

        with patch.object(hass.config_entries, "async_add_subentry"):
            _migrate_areas_to_subentries(hass, entry)

        assert entry.data[CONF_AREAS] == areas


class TestConsolidationFailures:
    """Several old single-area entries, and what goes wrong on the way."""

    @staticmethod
    def _old_entries(
        hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> list[MockConfigEntry]:
        entries = [
            MockConfigEntry(
                domain=DOMAIN,
                entry_id=entry_id,
                title=name,
                version=12,
                data={
                    CONF_AREA_ID: setup_area_registry[name],
                    CONF_MOTION_SENSORS: [f"binary_sensor.{entry_id}"],
                },
            )
            for entry_id, name in (("a_first", "Living Room"), ("b_second", "Kitchen"))
        ]
        for entry in entries:
            entry.add_to_hass(hass)
        return entries

    async def test_an_entry_merged_into_another_stops_its_setup(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        """The second entry's area moves to the first, and it is removed."""
        first, second = self._old_entries(hass, setup_area_registry)

        assert await async_migrate_entry(hass, second) is False
        await hass.async_block_till_done()

        assert hass.config_entries.async_entries(DOMAIN) == [first]
        assert {s.title for s in first.subentries.values()} == {
            "Living Room",
            "Kitchen",
        }

    async def test_an_old_entry_that_cant_be_removed_is_reported(
        self,
        hass: HomeAssistant,
        setup_area_registry: dict[str, str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The survivor still migrates; the leftover is logged and marked."""
        first, second = self._old_entries(hass, setup_area_registry)

        with patch.object(
            hass.config_entries, "async_remove", side_effect=OSError("disk full")
        ):
            assert await async_migrate_entry(hass, first) is True
            await hass.async_block_till_done()

        assert "Failed to remove old entry b_second: disk full" in caplog.text
        assert first.version == CONF_VERSION
        # Marked so that its own setup stops instead of migrating again.
        assert dict(second.data) == {"deleted": True}

    @pytest.mark.parametrize(
        ("registry", "method", "expected"),
        [
            # Two entities on two devices; the first removal of one kind fails.
            ("entity", "async_remove", (2, 1)),
            ("device", "async_remove_device", (1, 2)),
        ],
    )
    async def test_cleanup_carries_on_past_a_removal_that_fails(
        self,
        hass: HomeAssistant,
        caplog: pytest.LogCaptureFixture,
        registry: str,
        method: str,
        expected: tuple[int, int],
    ) -> None:
        """One stubborn entity or device doesn't keep the others."""
        entry = MockConfigEntry(domain=DOMAIN, entry_id="old")
        entry.add_to_hass(hass)
        devices = dr.async_get(hass)
        entities = er.async_get(hass)
        for name in ("one", "two"):
            device = devices.async_get_or_create(
                config_entry_id="old", identifiers={(DOMAIN, name)}
            )
            entities.async_get_or_create(
                "sensor", DOMAIN, name, config_entry=entry, device_id=device.id
            )
        target = entities if registry == "entity" else devices
        real = getattr(target, method)
        calls: list[str] = []

        def fail_once(item_id: str) -> None:
            calls.append(item_id)
            if len(calls) == 1:
                raise KeyError(item_id)
            real(item_id)

        with patch.object(target, method, side_effect=fail_once):
            removed = await _cleanup_registry_devices_and_entities(hass, ["old"])

        assert removed == expected
        assert f"Failed to remove {registry}" in caplog.text
