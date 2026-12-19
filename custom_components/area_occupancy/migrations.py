"""Migration handlers for Area Occupancy Detection."""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from difflib import SequenceMatcher
import logging
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from awesomeversion import AwesomeVersion

from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import __version__ as HA_VERSION
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)

from .const import (
    CONF_AREA_ID,
    CONF_AREAS,
    CONF_CLOSED_DOOR_HOLD,
    CONF_MOTION_TIMEOUT,
    CONF_PEOPLE,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PERSON_SLEEP_SENSORS,
    CONF_VERSION,
    CONF_WASP_ENABLED,
    DEFAULT_MOTION_TIMEOUT,
    DOMAIN,
    LEGACY_DEFAULT_MOTION_TIMEOUT,
    MIN_HA_VERSION,
    RETIRED_WASP_KEYS,
    SUBENTRY_TYPE_AREA,
)
from .db import DB_NAME

_LOGGER = logging.getLogger(__name__)

# Module-level lock to prevent concurrent migrations
_migration_lock = asyncio.Lock()


# ============================================================================
# Database Migrations
# ============================================================================


async def async_reset_database_if_needed(hass: HomeAssistant, version: int) -> None:
    """Delete database file for schema migration if needed.

    Args:
        hass: Home Assistant instance
        version: Version number from the config entry
    """
    storage_dir = Path(hass.config.config_dir) / ".storage"
    db_path = storage_dir / DB_NAME

    def _delete_database_file() -> None:
        """Blocking helper: delete database file if entry version requires migration."""
        # Check if entry version requires database reset
        # Version 13 introduced breaking changes requiring DB reset
        if version >= 14:
            _LOGGER.debug(
                "Config entry version %d is current, no database migration needed",
                version,
            )
            return

        # Version is older than 13, migration is needed
        if not db_path.exists():
            _LOGGER.debug(
                "Database file does not exist for version %d migration, "
                "will be created with new schema",
                version,
            )
            return

        # Re-check existence to handle race conditions
        # The asyncio.Lock (_migration_lock) already serializes access within the process
        if not db_path.exists():
            _LOGGER.debug(
                "Database file already deleted by another process, skipping deletion"
            )
            return

        _LOGGER.info(
            "Config entry version %d is older than current version %d. "
            "Deleting database file to allow recreation with new schema.",
            version,
            CONF_VERSION,
        )

        # Delete database file and associated WAL files
        try:
            db_path.unlink()
            _LOGGER.debug("Deleted database file: %s", db_path)
        except FileNotFoundError:
            # Handled by exists check, but safe to catch just in case
            pass
        except OSError as e:
            _LOGGER.warning(
                "Failed to delete database file %s: %s", db_path, e, exc_info=True
            )

        # Delete WAL and shared memory files if they exist
        wal_path = storage_dir / (DB_NAME + "-wal")
        shm_path = storage_dir / (DB_NAME + "-shm")
        for path in [wal_path, shm_path]:
            if path.exists():
                try:
                    path.unlink()
                    _LOGGER.debug("Deleted database file: %s", path)
                except OSError as e:
                    _LOGGER.debug("Failed to delete %s: %s", path, e, exc_info=True)

    await hass.async_add_executor_job(_delete_database_file)


# ============================================================================
# Registry Cleanup
# ============================================================================


async def _cleanup_registry_devices_and_entities(
    hass: HomeAssistant, entry_ids: list[str]
) -> tuple[int, int]:
    """Remove all devices and entities from registries for given config entries.

    This function removes all devices and entities associated with the given
    config entry IDs. This is needed during migration because unique IDs have
    changed, and old devices/entities would become orphaned.

    Args:
        hass: Home Assistant instance
        entry_ids: List of config entry IDs to clean up

    Returns:
        Tuple of (devices_removed, entities_removed) counts
    """
    device_registry = dr.async_get(hass)
    entity_registry = er.async_get(hass)

    devices_removed = 0
    entities_removed = 0

    # Remove all entities for each config entry
    for entry_id in entry_ids:
        # Find and remove all entities with matching config_entry_id
        entities_to_remove = []
        for entity_id, entity_entry in entity_registry.entities.items():
            if entity_entry.config_entry_id == entry_id:
                entities_to_remove.append(entity_id)

        for entity_id in entities_to_remove:
            try:
                entity_registry.async_remove(entity_id)
                entities_removed += 1
                _LOGGER.debug(
                    "Removed entity %s from registry (config_entry: %s)",
                    entity_id,
                    entry_id,
                )
            except (ValueError, KeyError, AttributeError) as err:
                _LOGGER.warning(
                    "Failed to remove entity %s from registry: %s", entity_id, err
                )

        # Find and remove all devices with matching config_entry_id
        devices_to_remove = [
            device.id
            for device in dr.async_entries_for_config_entry(device_registry, entry_id)
        ]

        for device_id in devices_to_remove:
            try:
                device_registry.async_remove_device(device_id)
                devices_removed += 1
                _LOGGER.debug(
                    "Removed device %s from registry (config_entry: %s)",
                    device_id,
                    entry_id,
                )
            except (ValueError, KeyError, AttributeError) as err:
                _LOGGER.warning(
                    "Failed to remove device %s from registry: %s", device_id, err
                )

    if devices_removed > 0 or entities_removed > 0:
        _LOGGER.info(
            "Registry cleanup completed: removed %d device(s) and %d entity(ies) "
            "for %d config entry(ies)",
            devices_removed,
            entities_removed,
            len(entry_ids),
        )

    return devices_removed, entities_removed


# ============================================================================
# Area Matching Helpers
# ============================================================================


def _normalize_area_name(name: str) -> str:
    """Normalize area name for comparison.

    Converts to lowercase and removes spaces, underscores, hyphens.

    Args:
        name: Area name to normalize

    Returns:
        Normalized area name
    """
    if not name:
        return ""
    return name.lower().replace(" ", "").replace("_", "").replace("-", "")


def _find_area_by_normalized_name(
    area_reg: ar.AreaRegistry, target_name: str
) -> str | None:
    """Find area ID by normalized name matching.

    Args:
        area_reg: Home Assistant area registry
        target_name: Area name to find

    Returns:
        Area ID if found, None otherwise
    """
    normalized_target = _normalize_area_name(target_name)
    for area_id, area in area_reg.areas.items():
        if _normalize_area_name(area.name) == normalized_target:
            return area_id
    return None


def _fuzzy_match_area(
    area_reg: ar.AreaRegistry, target_name: str, threshold: float = 0.8
) -> str | None:
    """Find area using fuzzy string matching.

    Uses simple ratio-based matching with difflib.SequenceMatcher.
    Returns area ID if similarity >= threshold, None otherwise.

    Args:
        area_reg: Home Assistant area registry
        target_name: Area name to find
        threshold: Minimum similarity ratio (0.0-1.0) to consider a match

    Returns:
        Area ID if match found above threshold, None otherwise
    """
    normalized_target = _normalize_area_name(target_name)
    best_match = None
    best_ratio = 0.0

    for area_id, area in area_reg.areas.items():
        normalized_area = _normalize_area_name(area.name)
        ratio = SequenceMatcher(None, normalized_target, normalized_area).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_match = area_id

    if best_ratio >= threshold:
        return best_match
    return None


def _find_or_create_area(area_reg: ar.AreaRegistry, area_name: str) -> str:
    """Find existing area or create new one.

    Tries matching methods in order:
    1. Exact match by ID
    2. Exact match by name
    3. Normalized name matching
    4. Fuzzy matching
    5. Create new area

    Args:
        area_reg: Home Assistant area registry
        area_name: Area name to find or create

    Returns:
        Area ID (existing or newly created)
    """
    # Try exact ID match first
    area_entry = area_reg.async_get_area(area_name)
    if area_entry:
        _LOGGER.debug(
            "Found area '%s' using exact ID match for '%s'",
            area_entry.name,
            area_name,
        )
        return area_entry.id

    # Try exact name match
    area_entry = area_reg.async_get_area_by_name(area_name)
    if area_entry:
        _LOGGER.info(
            "Found area '%s' using exact name match for '%s'",
            area_entry.name,
            area_name,
        )
        return area_entry.id

    # Try normalized matching
    area_id = _find_area_by_normalized_name(area_reg, area_name)
    if area_id:
        matched_area = area_reg.async_get_area(area_id)
        _LOGGER.info(
            "Found area '%s' using normalized matching for '%s'",
            matched_area.name if matched_area else area_id,
            area_name,
        )
        return area_id

    # Try fuzzy matching
    area_id = _fuzzy_match_area(area_reg, area_name)
    if area_id:
        matched_area = area_reg.async_get_area(area_id)
        matched_name = matched_area.name if matched_area else area_id
        _LOGGER.info(
            "Found area '%s' using fuzzy matching for '%s'",
            matched_name,
            area_name,
        )
        return area_id

    # Create new area
    _LOGGER.info(
        "No matching area found for '%s', creating new area in Home Assistant",
        area_name,
    )
    created_area = area_reg.async_create(area_name)
    return created_area.id


# ============================================================================
# Config Data Migrations
# ============================================================================

CONF_ENERGY_SENSORS = "energy_sensors"
CONF_WEIGHT_ENERGY = "weight_energy"


def _migrate_energy_to_power(data: dict[str, Any]) -> bool:
    """Remove energy_sensors and weight_energy from config data (they were incorrectly configured).

    Args:
        data: Config entry data dictionary

    Returns:
        True if migration was performed, False otherwise
    """
    migrated = False
    areas = data.get(CONF_AREAS, [])

    for area_config in areas:
        area_name = area_config.get(CONF_AREA_ID, "unknown")
        area_migrated = False

        if CONF_ENERGY_SENSORS in area_config:
            # Pop energy_sensors (they were incorrectly configured as Wh/kWh)
            # Users will need to reconfigure with power sensors (W/kW)
            energy_sensors = area_config.pop(CONF_ENERGY_SENSORS)
            _LOGGER.info(
                "Removed incorrectly configured energy_sensors from area '%s' (%d sensor(s)). "
                "Please reconfigure with power sensors (W/kW) instead of energy sensors (Wh/kWh)",
                area_name,
                len(energy_sensors) if isinstance(energy_sensors, list) else 0,
            )
            area_migrated = True

        if CONF_WEIGHT_ENERGY in area_config:
            # Pop weight_energy (it was incorrectly configured for energy sensors)
            # Users will need to reconfigure with weight_power for power sensors
            weight_energy = area_config.pop(CONF_WEIGHT_ENERGY)
            _LOGGER.info(
                "Removed incorrectly configured weight_energy from area '%s' (value: %s). "
                "Please reconfigure with weight_power for power sensors",
                area_name,
                weight_energy,
            )
            area_migrated = True

        if area_migrated:
            migrated = True

    return migrated


def _migrate_sleep_sensor_to_list(data: dict[str, Any]) -> bool:
    """Convert sleep_confidence_sensor (string) to sleep_sensors (list) for each person.

    Args:
        data: Config entry data or options dictionary

    Returns:
        True if migration was performed, False otherwise
    """
    migrated = False
    people = data.get(CONF_PEOPLE, [])

    for person in people:
        if not isinstance(person, dict):
            continue
        if CONF_PERSON_SLEEP_SENSORS in person:
            # Already migrated
            continue
        old_sensor = person.pop(CONF_PERSON_SLEEP_SENSOR, None)
        if old_sensor:
            person[CONF_PERSON_SLEEP_SENSORS] = [old_sensor]
            _LOGGER.info(
                "Migrated sleep sensor '%s' to sleep_sensors list",
                old_sensor,
            )
            migrated = True
        else:
            person[CONF_PERSON_SLEEP_SENSORS] = []
            migrated = True

    return migrated


# ============================================================================
# Entry Migration (Main Entry Point)
# ============================================================================


def _convert_entry_to_area_config(
    entry: ConfigEntry, hass: HomeAssistant
) -> dict[str, Any] | None:
    """Convert old single-area config entry to new area config dict format.

    Args:
        entry: Config entry with old format (single area config in data)
        hass: Home Assistant instance for area registry validation

    Returns:
        Dictionary representing an area config in the new format, or None if area ID is invalid
    """
    # Merge data and options (Home Assistant pattern)
    merged = dict(entry.data)
    if entry.options:
        merged.update(entry.options)

    # Get area ID (with fallback to title/unique_id)
    area_id = merged.get(CONF_AREA_ID)
    if not area_id:
        # Try to use entry title or unique_id as fallback
        area_id = getattr(entry, "title", None) or getattr(entry, "unique_id", None)
        if area_id:
            _LOGGER.warning(
                "Entry %s missing CONF_AREA_ID, using title/unique_id: %s",
                entry.entry_id,
                area_id,
            )
            merged[CONF_AREA_ID] = area_id

    if not area_id:
        _LOGGER.error(
            "Entry %s missing CONF_AREA_ID and no fallback available",
            entry.entry_id,
        )
        return None

    # LOG: Starting area processing
    _LOGGER.info(
        "Processing area '%s' from entry %s",
        area_id,
        entry.entry_id,
    )

    # Find or create area in Home Assistant
    area_reg = ar.async_get(hass)
    matched_area_id = _find_or_create_area(area_reg, area_id)

    # LOG: Result
    matched_area = area_reg.async_get_area(matched_area_id)
    if matched_area:
        _LOGGER.info(
            "Area '%s' from entry %s -> matched/created area '%s' (ID: %s)",
            area_id,
            entry.entry_id,
            matched_area.name,
            matched_area_id,
        )

    # Update merged config with matched/created area ID
    merged[CONF_AREA_ID] = matched_area_id

    # Return merged dict as area config (preserve all keys)
    return merged


def _combine_config_entries(
    entries: list[ConfigEntry], hass: HomeAssistant
) -> list[dict[str, Any]]:
    """Combine multiple old config entries into list of area config dicts.

    Args:
        entries: List of config entries with old format (version < 13)
        hass: Home Assistant instance for area registry validation

    Returns:
        List of area config dictionaries in new format (invalid areas are filtered out)
    """
    area_configs: list[dict[str, Any]] = []

    for entry in entries:
        area_config = _convert_entry_to_area_config(entry, hass)
        if area_config is not None:
            area_configs.append(area_config)

    return area_configs


@callback
def _migrate_areas_to_subentries(
    hass: HomeAssistant, config_entry: ConfigEntry
) -> None:
    """Move each area from the CONF_AREAS list into its own config subentry.

    Areas are keyed by their Home Assistant ``area_id``, which is also the
    subentry's ``unique_id``, so the resulting ``Area`` objects keep the same
    names and the learned history in SQLite -- which is keyed by area name --
    is untouched.

    Existing devices are re-linked to their new subentry here rather than
    left for the entity platforms, so the integration page shows each device
    under its area immediately after the upgrade instead of after the first
    entity refresh.

    Idempotent: an area that already has a subentry is skipped, and the
    legacy key is only stripped once every area has one.
    """
    merged = dict(config_entry.data)
    merged.update(config_entry.options)
    areas = merged.get(CONF_AREAS) or []
    if not isinstance(areas, list):
        _LOGGER.warning(
            "CONF_AREAS has unexpected type %s during subentry migration, ignoring",
            type(areas).__name__,
        )
        areas = []

    existing = {
        subentry.unique_id
        for subentry in config_entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_AREA
    }
    area_reg = ar.async_get(hass)
    dev_reg = dr.async_get(hass)

    for area_data in areas:
        if not isinstance(area_data, dict):
            _LOGGER.warning("Skipping malformed area during migration: %s", area_data)
            continue
        area_id = area_data.get(CONF_AREA_ID)
        if not area_id or area_id in existing:
            continue

        area_entry = area_reg.async_get_area(area_id)
        title = area_entry.name if area_entry else str(area_id)
        subentry = ConfigSubentry(
            data=MappingProxyType(dict(area_data)),
            subentry_type=SUBENTRY_TYPE_AREA,
            title=title,
            unique_id=str(area_id),
        )
        hass.config_entries.async_add_subentry(config_entry, subentry)
        existing.add(str(area_id))

        # Re-home the area's existing device and entities under the new
        # subentry. Two details are load-bearing:
        #   * ``add_config_subentry_id`` only arms a deferred move, so the
        #     explicit "new"/update forms are what actually re-link them.
        #   * the entities must move first. Moving the device drops every
        #     entity that does not already belong to the target subentry, so
        #     doing the device first would delete them along with whatever
        #     the user had customised on them.
        device = dev_reg.async_get_device_by_identifier(
            (DOMAIN, str(area_id)), config_entry.entry_id
        )
        if device is not None:
            ent_reg = er.async_get(hass)
            for entity in er.async_entries_for_device(
                ent_reg, device.id, include_disabled_entities=True
            ):
                if entity.config_entry_id == config_entry.entry_id:
                    ent_reg.async_update_entity(
                        entity.entity_id, config_subentry_id=subentry.subentry_id
                    )
            dev_reg.async_update_device(
                device.id, new_config_subentry_id=subentry.subentry_id
            )

        _LOGGER.info(
            "Migrated area '%s' (%s) to subentry %s",
            title,
            area_id,
            subentry.subentry_id,
        )

    # Only drop the legacy key once every area survived the move, so a
    # partial failure leaves something to retry from.
    migrated = {
        subentry.unique_id
        for subentry in config_entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_TYPE_AREA
    }
    wanted = {
        str(area.get(CONF_AREA_ID))
        for area in areas
        if isinstance(area, dict) and area.get(CONF_AREA_ID)
    }
    if wanted - migrated:
        _LOGGER.warning(
            "Not clearing the legacy areas list: %s still have no subentry",
            sorted(wanted - migrated),
        )
        return

    new_data = {k: v for k, v in config_entry.data.items() if k != CONF_AREAS}
    new_options = {k: v for k, v in config_entry.options.items() if k != CONF_AREAS}
    if new_data != dict(config_entry.data) or new_options != dict(config_entry.options):
        hass.config_entries.async_update_entry(
            config_entry, data=new_data, options=new_options
        )


def _migrate_motion_timeout_default(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    skip: Collection[str] = (),
) -> None:
    """Move area motion timeouts still at the old 300 s default to 90 s.

    Args:
        hass: Home Assistant.
        config_entry: The entry.
        skip: Subentry ids to leave alone: areas set up since v20, where a
            300 s timeout is the user's choice.
    """
    for subentry in list(config_entry.subentries.values()):
        if subentry.subentry_type != SUBENTRY_TYPE_AREA:
            continue
        if subentry.subentry_id in skip:
            continue
        if subentry.data.get(CONF_MOTION_TIMEOUT) != LEGACY_DEFAULT_MOTION_TIMEOUT:
            continue
        hass.config_entries.async_update_subentry(
            config_entry,
            subentry,
            data={**subentry.data, CONF_MOTION_TIMEOUT: DEFAULT_MOTION_TIMEOUT},
        )


def _migrate_wasp_into_hold(hass: HomeAssistant, config_entry: ConfigEntry) -> None:
    """Wasp in Box 2.0 (#705): the closed-door hold becomes Wasp in Box.

    ``closed_door_hold`` is the one switch from now on, shown as Wasp in
    Box. An area that never set it takes ``wasp_enabled``'s value, as the
    loader already did; an area that set it keeps its choice. The old
    sensor's own settings go: ``wasp_weight`` (the hold is a floor, not a
    weighted input), ``wasp_motion_timeout`` (the area's motion timeout is
    used) and ``wasp_verification_delay``. ``wasp_max_duration`` stays: the
    hold already reads it. Running it twice changes nothing.
    """
    for subentry in list(config_entry.subentries.values()):
        if subentry.subentry_type != SUBENTRY_TYPE_AREA:
            continue
        data = dict(subentry.data)
        if CONF_CLOSED_DOOR_HOLD not in data:
            data[CONF_CLOSED_DOOR_HOLD] = bool(data.get(CONF_WASP_ENABLED, False))
        elif data.get(CONF_WASP_ENABLED) and not data[CONF_CLOSED_DOOR_HOLD]:
            # They kept the old sensor but turned the hold off: their choice
            # stands, so this area no longer has Wasp in Box. Say so.
            _LOGGER.warning(
                "Area '%s' had Wasp in Box on with the closed-door hold turned "
                "off. Wasp in Box is now the closed-door hold, so it is off "
                "for this area; turn Wasp in Box on in the area's settings to "
                "keep the room occupied while its door stays closed",
                subentry.title,
            )
        for key in (CONF_WASP_ENABLED, *RETIRED_WASP_KEYS):
            data.pop(key, None)
        if data != dict(subentry.data):
            _ = hass.config_entries.async_update_subentry(
                config_entry, subentry, data=data
            )


def async_rescue_stranded_areas(hass: HomeAssistant, config_entry: ConfigEntry) -> bool:
    """Move areas left in the legacy list of a current entry into subentries.

    Before #878 a v15 entry, or one consolidated from before v13, was stamped
    with the current version without moving its areas into subentries. Its
    areas stayed in ``CONF_AREAS``, which nothing reads, so they vanished.
    Run the skipped steps once for such an entry. A healthy entry has no
    ``CONF_AREAS`` key, so this does nothing for it.

    Returns:
        True if areas were rescued.
    """
    merged = dict(config_entry.data)
    merged.update(config_entry.options)
    areas = merged.get(CONF_AREAS)
    if not isinstance(areas, list) or not areas:
        return False
    count = len(cast("list[object]", areas))

    _LOGGER.warning(
        "Entry %s holds %d area(s) that an earlier upgrade left out (#878); "
        "restoring them",
        config_entry.entry_id,
        count,
    )
    data = dict(config_entry.data)
    options = dict(config_entry.options)
    for store in (data, options):
        _ = _migrate_energy_to_power(store)
        _ = _migrate_sleep_sensor_to_list(store)
    _update_entry(
        hass, config_entry, version=config_entry.version, data=data, options=options
    )
    # Areas added since the upgrade are already current: only the restored
    # ones still carry the old timeout default.
    existing = set(config_entry.subentries)
    _migrate_areas_to_subentries(hass, config_entry)
    _migrate_motion_timeout_default(hass, config_entry, skip=existing)
    _migrate_wasp_into_hold(hass, config_entry)
    return True


def _update_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    *,
    version: int,
    data: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
) -> None:
    """Update an entry's version, and its data and options when given."""
    entries = hass.config_entries
    if data is None and options is None:
        _ = entries.async_update_entry(config_entry, version=version)  # pyright: ignore[reportUnknownMemberType]
    elif options is None:
        _ = entries.async_update_entry(config_entry, data=data, version=version)  # pyright: ignore[reportUnknownMemberType]
    else:
        _ = entries.async_update_entry(  # pyright: ignore[reportUnknownMemberType]
            config_entry,
            data=data or dict(config_entry.data),
            options=options,
            version=version,
        )


def _step_up_to_current(hass: HomeAssistant, config_entry: ConfigEntry) -> None:
    """Run each version step from the entry's version up to CONF_VERSION.

    Works for any entry at v13 or later, including one the legacy
    consolidation has just written, so no step is skipped (#878).
    """
    # Handle v15 migration: energy_sensors -> power_sensors.
    # This runs for entries from v13 to v15 (2025.12.2 and 2025.12.3 stored
    # v15, which no step matched before #878).
    # Always bump version to 16 to prevent re-consolidation, even if no fields were removed.
    if 13 <= config_entry.version <= 15:
        entry_data = dict(config_entry.data)
        _ = _migrate_energy_to_power(entry_data)  # Clean up misconfigured fields
        _update_entry(
            hass,
            config_entry,
            data=entry_data,
            version=16,
        )

    # Handle v16→v17 migration: sleep_confidence_sensor (str) → sleep_sensors (list)
    if config_entry.version == 16:
        migrated = False
        entry_data = dict(config_entry.data)
        entry_options = dict(config_entry.options)

        if _migrate_sleep_sensor_to_list(entry_data):
            migrated = True
        if _migrate_sleep_sensor_to_list(entry_options):
            migrated = True

        if migrated:
            _LOGGER.info(
                "Migrated entry %s from v16 to v17: sleep_confidence_sensor → sleep_sensors",
                config_entry.entry_id,
            )
        _update_entry(
            hass,
            config_entry,
            data=entry_data,
            options=entry_options,
            version=17,
        )

    # Handle v17→v18 migration: add exclude_from_all_areas (defaults to False).
    # No data changes needed — missing key handled by AreaConfig._load_config().
    if config_entry.version == 17:
        _update_entry(
            hass,
            config_entry,
            version=18,
        )
        _LOGGER.debug(
            "Bumped entry %s from v17 to v18 (exclude_from_all_areas support)",
            config_entry.entry_id,
        )

    # Note: adjacent_areas (introduced by feat/adjacent-areas) does NOT
    # bump CONF_VERSION. Historically a bump also wiped the SQLite
    # database, because _ensure_schema_up_to_date compared its stamp
    # against CONF_VERSION. That is no longer true -- the stamp is
    # DB_SCHEMA_VERSION now -- but adjacent_areas remains additive and
    # needs no migration either way.

    if config_entry.version == 18:
        _migrate_areas_to_subentries(hass, config_entry)
        _update_entry(hass, config_entry, version=19)
        _LOGGER.debug(
            "Migrated entry %s from v18 to v19 (areas as config subentries)",
            config_entry.entry_id,
        )

    # v19 -> v20: the motion timeout finally reaches learning, for PIR
    # sensors (#604), and the default drops from 300 s to 90 s. Until
    # now the setting did nothing, so a stored 300 was the old default
    # rather than a value anyone tuned: move exactly that to the new
    # default and leave every other value alone.
    if config_entry.version == 19:
        _migrate_motion_timeout_default(hass, config_entry)
        _update_entry(hass, config_entry, version=20)
        _LOGGER.debug(
            "Migrated entry %s from v19 to v20 (motion timeout default)",
            config_entry.entry_id,
        )

    if config_entry.version == 20:
        _migrate_wasp_into_hold(hass, config_entry)
        _update_entry(hass, config_entry, version=21)
        _LOGGER.debug(
            "Migrated entry %s from v20 to v21 (Wasp in Box 2.0)",
            config_entry.entry_id,
        )


async def async_migrate_entry(hass: HomeAssistant, config_entry: ConfigEntry) -> bool:  # noqa: C901
    """Migrate old entry to the new version.

    This migration combines multiple old config entries (each representing one area)
    into a single config entry with CONF_AREAS list format.

    Uses asyncio.Lock to prevent concurrent migrations within the single process.

    Args:
        hass: Home Assistant instance
        config_entry: The config entry being migrated

    Returns:
        True if migration succeeded, False otherwise
    """
    # On an older Home Assistant the migration fails part way, after it has
    # already rewritten some entries (#623). Refuse before touching anything,
    # so updating Home Assistant and restarting lets it run cleanly.
    if config_entry.version < CONF_VERSION and AwesomeVersion(
        HA_VERSION
    ) < AwesomeVersion(MIN_HA_VERSION):
        _LOGGER.error(
            "Area Occupancy Detection needs Home Assistant %s or newer, this is "
            "%s. Your configuration has not been changed: update Home "
            "Assistant and restart to finish the upgrade",
            MIN_HA_VERSION,
            HA_VERSION,
        )
        return False

    # Acquire async lock to prevent concurrent migration attempts
    async with _migration_lock:
        # Handle v13 breaking change: reset database if needed for older versions
        # Moved inside lock to serialize DB deletion across concurrent setup attempts
        await async_reset_database_if_needed(hass, config_entry.version)

        _step_up_to_current(hass, config_entry)

        # If entry is already at current version or higher, no migration needed
        if config_entry.version >= CONF_VERSION:
            # Check if we were deleted while waiting for lock
            if config_entry.data.get("deleted"):
                _LOGGER.info(
                    "Entry %s was marked deleted while waiting for lock, stopping setup",
                    config_entry.entry_id,
                )
                return False

            _LOGGER.debug(
                "Entry %s already at version %d, no migration needed",
                config_entry.entry_id,
                config_entry.version,
            )
            return True
        # EARLY CHECK: Before even starting executor, check if migration is done
        # This prevents multiple executors from starting concurrently
        # Only consolidate entries with version < 13 (true legacy single-area format)
        # Entries at v13+ already have multi-area structure and should not be re-consolidated
        all_entries = hass.config_entries.async_entries(DOMAIN)
        old_entries = [entry for entry in all_entries if entry.version < 13]

        if not old_entries:
            _LOGGER.debug(
                "Migration already completed by another entry, skipping entry %s",
                config_entry.entry_id,
            )
            return True

        # Check if this specific entry was already migrated
        current_entry = next(
            (e for e in all_entries if e.entry_id == config_entry.entry_id), None
        )
        if current_entry and current_entry.version >= CONF_VERSION:
            _LOGGER.debug("Entry %s already migrated, skipping", config_entry.entry_id)
            return True

        # Track entry IDs that need cleanup (set by migration function)
        cleanup_entry_ids: list[str] = []
        entries_to_remove: list[str] = []

        async def _migrate() -> bool:
            """Perform migration logic (async)."""
            try:
                # Refresh registry entries
                all_entries = hass.config_entries.async_entries(DOMAIN)

                # Check status of CURRENT entry
                current_entry = next(
                    (e for e in all_entries if e.entry_id == config_entry.entry_id),
                    None,
                )

                # If entry is gone or marked deleted, stop immediately
                if not current_entry:
                    _LOGGER.info(
                        "Entry %s not found in registry, stopping setup",
                        config_entry.entry_id,
                    )
                    return False

                if current_entry.data.get("deleted"):
                    _LOGGER.info(
                        "Entry %s is marked deleted, stopping setup",
                        config_entry.entry_id,
                    )
                    return False

                # Identify all entries needing migration
                # Only consolidate entries with version < 13 (true legacy single-area format)
                # Entries at v13+ already have multi-area structure and should not be re-consolidated
                old_entries = [entry for entry in all_entries if entry.version < 13]

                if not old_entries:
                    # Check for any "deleted" entries that need removal
                    # (This happens if another process did the migration but couldn't remove them)
                    for entry in all_entries:
                        if entry.data.get("deleted"):
                            _LOGGER.debug(
                                "Found pending deleted entry %s, adding to cleanup",
                                entry.entry_id,
                            )
                            entries_to_remove.append(entry.entry_id)
                            cleanup_entry_ids.append(entry.entry_id)

                    # No migration needed. Since we passed the "deleted" check above,
                    # we are a valid, surviving entry (or already migrated).
                    _LOGGER.debug("No entries requiring migration found")
                    return True

                # Deterministic target selection: Sort by entry_id and pick first
                old_entries.sort(key=lambda e: e.entry_id)
                target_entry = old_entries[0]

                _LOGGER.info(
                    "Migrating %d entries. Target entry: %s",
                    len(old_entries),
                    target_entry.entry_id,
                )

                # Consolidate all areas into one list
                area_configs = _combine_config_entries(old_entries, hass)

                if not area_configs:
                    _LOGGER.error(
                        "Failed to convert any entries to area configs. Migration aborted."
                    )
                    return False

                # Filter invalid areas
                area_reg = ar.async_get(hass)
                valid_areas = []
                for area_config in area_configs:
                    area_id = area_config.get(CONF_AREA_ID)
                    if area_id and area_reg.async_get_area(area_id):
                        valid_areas.append(area_config)
                    else:
                        _LOGGER.warning("Removing invalid area ID '%s'", area_id)

                if not valid_areas:
                    _LOGGER.error("No valid areas found after migration. Aborting.")
                    return False

                # Update TARGET entry with consolidated areas
                # Written at v13, the first multi-area version, then stepped
                # up like any other entry. Stamping CONF_VERSION here skipped
                # the move into subentries, so every area vanished (#878).
                new_data = {CONF_AREAS: valid_areas}
                hass.config_entries.async_update_entry(
                    target_entry,
                    data=new_data,
                    version=13,
                )
                _step_up_to_current(hass, target_entry)

                _LOGGER.info(
                    "Successfully updated target entry %s with %d areas",
                    target_entry.entry_id,
                    len(valid_areas),
                )

                # Handle entries to remove (everyone except target)
                for entry in old_entries:
                    if entry.entry_id != target_entry.entry_id:
                        # Update to v13 + deleted to prevent them from running migration again
                        hass.config_entries.async_update_entry(
                            entry,
                            data={"deleted": True},
                            version=CONF_VERSION,
                        )
                        entries_to_remove.append(entry.entry_id)
                        cleanup_entry_ids.append(entry.entry_id)

                    # Also add to cleanup to ensure device registry is cleaned for all old entries
                    # (Target entry also needs its old device cleaned up/replaced)
                    if entry.entry_id == target_entry.entry_id:
                        cleanup_entry_ids.append(entry.entry_id)

                # If WE are the target, return True (continue setup).
                # If we are one of the removed ones, return False (stop setup).
                if config_entry.entry_id == target_entry.entry_id:
                    return True

                _LOGGER.info(
                    "Current entry %s was consolidated into %s. Stopping setup.",
                    config_entry.entry_id,
                    target_entry.entry_id,
                )
                return False  # noqa: TRY300

            except KeyError, ValueError, TypeError, OSError, RuntimeError:
                _LOGGER.exception("Unexpected error during migration")
                return False

        # Perform migration (in async loop, protected by lock)
        migration_result = await _migrate()

        # After successful migration, perform cleanup (safe in async loop)
        if cleanup_entry_ids:
            # Use set to remove duplicates if any
            unique_cleanup_ids = list(set(cleanup_entry_ids))
            _LOGGER.info(
                "Cleaning up devices and entities from registries for %d config entry(ies)",
                len(unique_cleanup_ids),
            )
            (
                devices_removed,
                entities_removed,
            ) = await _cleanup_registry_devices_and_entities(hass, unique_cleanup_ids)
            if devices_removed > 0 or entities_removed > 0:
                _LOGGER.info(
                    "Registry cleanup: removed %d device(s) and %d entity(ies). "
                    "They will be recreated with new unique IDs during setup.",
                    devices_removed,
                    entities_removed,
                )

    # REMOVAL MUST BE OUTSIDE LOCK TO PREVENT DEADLOCK
    # We run removals as background tasks to avoid blocking the surviving entry's setup
    # if the old entries are currently busy/locked.

    async def _remove_entry_safe(entry_id: str) -> None:
        """Remove entry safely in background."""
        _LOGGER.info("Removing old config entry %s (background task)", entry_id)
        try:
            await hass.config_entries.async_remove(entry_id)
        except (OSError, KeyError, ValueError) as err:
            _LOGGER.error("Failed to remove old entry %s: %s", entry_id, err)

    # Ensure we remove the current entry LAST
    entries_to_remove.sort(key=lambda eid: eid == config_entry.entry_id)

    for entry_id in entries_to_remove:
        hass.async_create_task(_remove_entry_safe(entry_id))

    if entries_to_remove:
        _LOGGER.info(
            "Migration completed: %d entry(ies) scheduled for removal",
            len(entries_to_remove),
        )

    return migration_result
