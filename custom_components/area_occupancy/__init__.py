"""The Area Occupancy Detection integration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from homeassistant.components.frontend import add_extra_js_url
from homeassistant.components.http import StaticPathConfig
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers import (
    config_validation as cv,
    device_registry as dr,
    issue_registry as ir,
)
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.storage import Store
from homeassistant.helpers.typing import ConfigType
from homeassistant.loader import async_get_integration

# Imported first: refuses to load on a Home Assistant older than the minimum.
from ._ha_version import ensure_supported as ensure_supported
from .area_devices import async_place_area_devices
from .config_helpers import iter_area_subentries
from .const import (
    ACCURACY_STORE_KEY_PREFIX,
    ACCURACY_STORE_VERSION,
    AWAY_STORE_KEY_PREFIX,
    AWAY_STORE_VERSION,
    CONF_AREA_ID,
    CONF_VERSION,
    DEVICE_AREA_STORE_KEY_PREFIX,
    DEVICE_AREA_STORE_VERSION,
    DOMAIN,
    DOOR_HOLD_STORE_KEY_PREFIX,
    DOOR_HOLD_STORE_VERSION,
    FRONTEND_DIR,
    FRONTEND_REGISTERED_KEY,
    FRONTEND_URL_BASE,
    FUSION_STORE_KEY_PREFIX,
    FUSION_STORE_VERSION,
    GROUND_TRUTH_STORE_KEY_PREFIX,
    GROUND_TRUTH_STORE_VERSION,
    ICONS_FILENAME,
    PLATFORMS,
    RETIRED_STORES,
    ROOM_TRACKER_STORE_KEY_PREFIX,
    ROOM_TRACKER_STORE_VERSION,
    SIGNAL_LOADED,
    TIME_PRIORS_CARD_FILENAME,
    TRANSITION_SHADOW_STORE_KEY_PREFIX,
    TRANSITION_SHADOW_STORE_VERSION,
    WASP_IN_BOX_DEPRECATION_ISSUE,
)
from .coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator
from .health.monitor import SensorHealthRepairs, delete_pipeline_repairs
from .integrations.bermuda.distance_repair import DISTANCE_ISSUE, async_watch_distances
from .learning.analysis import recheck_thresholds
from .learning.house_context import (
    STORE_KEY_PREFIX as HOUSE_CONTEXT_STORE_KEY_PREFIX,
    STORE_VERSION as HOUSE_CONTEXT_STORE_VERSION,
)
from .learning.learned_state import (
    STORE_KEY_PREFIX as LEARNED_STATE_STORE_KEY_PREFIX,
    STORE_VERSION as LEARNED_STATE_STORE_VERSION,
)
from .learning.old_database import delete_files, old_database_files, seed_copy_files
from .learning.prior_statistics import (
    STORE_KEY_PREFIX as PRIOR_STATISTICS_STORE_KEY_PREFIX,
    STORE_VERSION as PRIOR_STATISTICS_STORE_VERSION,
    ZONE_STORE_KEY_PREFIX,
)
from .learning.removal import (
    STORE_KEY_PREFIX as REMOVED_STORE_KEY_PREFIX,
    STORE_VERSION as REMOVED_STORE_VERSION,
    async_delete_entry_statistics,
)
from .learning.sensor_statistics import (
    STORE_KEY_PREFIX as SENSOR_STATISTICS_STORE_KEY_PREFIX,
    STORE_VERSION as SENSOR_STATISTICS_STORE_VERSION,
)
from .migrations import async_migrate_entry, async_rescue_stranded_areas
from .panel.page import async_register_panel, async_unregister_panel
from .service import async_setup_services, async_unload_services
from .tracker.room_tracker import preload_defaults
from .utils import loaded_coordinator

_LOGGER = logging.getLogger(__name__)

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)


def _validate_migration_result(migration_result: bool, entry_id: str) -> None:
    """Validate migration result and raise if migration failed.

    Args:
        migration_result: Result of the migration operation
        entry_id: Config entry ID for error logging

    Raises:
        ConfigEntryNotReady: If migration failed
    """
    if not migration_result:
        _LOGGER.error("Migration failed for entry %s", entry_id)
        raise ConfigEntryNotReady("Migration failed")


async def async_setup_entry(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
) -> bool:
    """Set up Area Occupancy Detection from a config entry (fast startup mode).

    NOTE: The historical analysis is deferred to a background task to ensure HA startup completes quickly.

    With single-instance architecture, there should only be one config entry.
    A single global coordinator manages all areas.
    """
    _LOGGER.debug("Starting async_setup_entry for entry %s", entry.entry_id)

    # Check if entry is marked for deletion (handled by concurrent migration)
    if entry.data.get("deleted"):
        _LOGGER.info("Entry %s is marked for deletion, skipping setup", entry.entry_id)
        return False

    # Migration check - only migrate if version is explicitly set and less than current
    if entry.version is not None and entry.version != CONF_VERSION:
        if entry.version < CONF_VERSION:
            # This is a real old entry that needs migration
            _LOGGER.info(
                "Migrating Area Occupancy entry from version %s to %s",
                entry.version,
                CONF_VERSION,
            )
            try:
                migration_result = await async_migrate_entry(hass, entry)

                # If migration returned False, check if it's because the entry was deleted
                # (consolidated into another entry). In that case, we stop setup cleanly.
                if not migration_result:
                    if entry.data.get("deleted"):
                        _LOGGER.info(
                            "Entry %s was consolidated during migration, stopping setup",
                            entry.entry_id,
                        )
                        return False

                    # Real failure
                    _validate_migration_result(migration_result, entry.entry_id)

                # Update entry version after successful migration
                hass.config_entries.async_update_entry(entry, version=CONF_VERSION)
                _LOGGER.info(
                    "Migration completed successfully for entry %s", entry.entry_id
                )
            except ConfigEntryNotReady:
                raise
            except Exception as err:
                _LOGGER.error(
                    "Migration threw exception for entry %s: %s", entry.entry_id, err
                )
                raise ConfigEntryNotReady(
                    f"Migration failed with exception: {err}"
                ) from err
    elif entry.version is None or entry.version == 0:
        # Fresh entry - just set the version without migration
        _LOGGER.debug(
            "Setting version %d for fresh entry %s", CONF_VERSION, entry.entry_id
        )
        hass.config_entries.async_update_entry(entry, version=CONF_VERSION)

    # An entry an older release stamped current without moving its areas
    # into subentries (#878) gets them back here.
    _ = async_rescue_stranded_areas(hass, entry)

    # Get or create global coordinator (single-instance architecture)
    # Check if coordinator already exists (shouldn't happen in normal operation,
    # but supports migration scenarios where multiple entries might temporarily exist)
    coordinator = loaded_coordinator(hass)
    if coordinator is None:
        # Create and setup coordinator (fast path - no blocking operations)
        _LOGGER.info(
            "Creating global Area Occupancy coordinator for entry %s", entry.entry_id
        )
        try:
            coordinator = AreaOccupancyCoordinator(hass, entry)
        except Exception as err:
            _LOGGER.error("Failed to create coordinator: %s", err)
            raise ConfigEntryNotReady(f"Failed to create coordinator: {err}") from err

        # The room tracker's shipped defaults are a file; read it off the loop.
        await hass.async_add_executor_job(preload_defaults)

        # Use modern coordinator setup pattern
        try:
            await coordinator.async_config_entry_first_refresh()
        except Exception as err:
            _LOGGER.error("Failed to setup coordinator: %s", err)
            raise ConfigEntryNotReady(f"Failed to setup coordinator: {err}") from err
    else:
        # Coordinator already exists - reuse it (migration scenario)
        _LOGGER.info("Reusing existing global coordinator for entry %s", entry.entry_id)

    # Where everything else finds it (utils.loaded_coordinator)
    entry.runtime_data = coordinator

    # Setup platforms
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # Each new area device goes in its Home Assistant area (#966). Never a
    # reason to fail the setup.
    try:
        await async_place_area_devices(hass, entry, coordinator)
    except Exception:
        _LOGGER.exception("Could not put the area devices in their areas")

    # Setup services (idempotent - only needs to run once)
    if DOMAIN not in hass.data.get("_services_setup", {}):
        await async_setup_services(hass)
        if "_services_setup" not in hass.data:
            hass.data["_services_setup"] = {}
        hass.data["_services_setup"][DOMAIN] = True

    # The Occupancy page in the sidebar (#712); a companion, so a failure
    # here is logged and never fails the setup.
    try:
        await async_register_panel(hass)
    except Exception:
        _LOGGER.exception("Could not add the Occupancy page to the sidebar")

    # Add update listener
    entry.async_on_unload(entry.add_update_listener(_async_entry_updated))

    async_watch_distances(hass, entry, coordinator)

    # The areas were read when the coordinator was created, several awaits
    # ago, and the listener only exists from here on. An area subentry added
    # in between (e.g. areas created back to back, each add reloading the
    # entry) was neither loaded nor seen by a listener, so it stayed without
    # entities until a manual reload. Catch up now.
    configured, loaded = _configured_and_loaded_area_ids(entry, coordinator)
    if configured != loaded:
        _LOGGER.info(
            "Area subentries changed during setup (configured=%s, loaded=%s), "
            "scheduling a reload",
            configured,
            loaded,
        )
        hass.config_entries.async_schedule_reload(entry.entry_id)

    # 2026.11.1 announced Wasp in Box's removal; it became an upgrade
    # instead (#705), so clear any repair left from then.
    ir.async_delete_issue(hass, DOMAIN, WASP_IN_BOX_DEPRECATION_ISSUE)

    # Log setup completion
    area_count = len(coordinator.get_area_names())
    _LOGGER.info(
        "Area Occupancy setup complete for entry %s with %d area(s)",
        entry.entry_id,
        area_count,
    )
    async_dispatcher_send(hass, SIGNAL_LOADED)
    return True


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up the Area Occupancy Detection integration."""
    _LOGGER.debug("Starting async_setup for %s", DOMAIN)
    await _async_register_frontend(hass)
    return True


async def _async_register_frontend(hass: HomeAssistant) -> None:
    """Serve the bundled time-priors card and load it on every dashboard.

    Runs from the component-level ``async_setup`` so it happens once per Home
    Assistant start, not once per config entry. The card is served with long
    cache headers under a URL that carries the integration version, so each
    release is a new cache key and browsers always load the card that shipped
    with the installed integration. A missing card file is logged and skipped:
    the card is a companion, it must never stop the integration from loading.
    """
    if hass.data.get(FRONTEND_REGISTERED_KEY):
        return

    found: list[tuple[str, str]] = []
    for filename, missing in (
        (
            TIME_PRIORS_CARD_FILENAME,
            "Time-priors card not found at %s; the card will not be available",
        ),
        (
            ICONS_FILENAME,
            "Icon set not found at %s; the sidebar entry will have no icon",
        ),
    ):
        path = Path(__file__).parent / FRONTEND_DIR / filename
        if await hass.async_add_executor_job(path.is_file):
            found.append((filename, str(path)))
        else:
            _LOGGER.warning(missing, path)
    if not found:
        return

    await hass.http.async_register_static_paths(
        [
            StaticPathConfig(
                f"{FRONTEND_URL_BASE}/{filename}", path, cache_headers=True
            )
            for filename, path in found
        ]
    )
    integration = await async_get_integration(hass, DOMAIN)
    for filename, _ in found:
        url_path = f"{FRONTEND_URL_BASE}/{filename}"
        add_extra_js_url(hass, f"{url_path}?v={integration.version}")
        _LOGGER.debug(
            "Registered %s at %s (v%s)", filename, url_path, integration.version
        )
    hass.data[FRONTEND_REGISTERED_KEY] = True


def _delete_old_database(hass: HomeAssistant) -> None:
    """Delete the old SQLite database, its backup and any seed copy (blocking).

    Only when the last entry is removed (the integration is uninstalled):
    while AOD is installed the old file is left untouched (#721).
    """
    deleted, errors = delete_files([*old_database_files(hass), *seed_copy_files(hass)])
    for file in deleted:
        _LOGGER.info("Removed Area Occupancy database file: %s", file)
    for err in errors:
        _LOGGER.error("Failed to remove a database file: %s", err)


def _delete_entry_pipeline_repairs(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
) -> None:
    """Delete the entry's pipeline repairs, which an unload keeps (#683)."""
    for _, data in iter_area_subentries(entry):
        if data.get(CONF_AREA_ID):
            delete_pipeline_repairs(hass, str(data[CONF_AREA_ID]))


#: The per-entry HA Stores removed with an entry: (label, version, key prefix).
_ENTRY_STORES: tuple[tuple[str, int, str], ...] = (
    # Retired in 2026.12.1, but still on disk for an entry that hasn't
    # started since.
    *(("retired", version, prefix) for version, prefix in RETIRED_STORES),
    ("accuracy-history", ACCURACY_STORE_VERSION, ACCURACY_STORE_KEY_PREFIX),
    (
        "live transition",
        TRANSITION_SHADOW_STORE_VERSION,
        TRANSITION_SHADOW_STORE_KEY_PREFIX,
    ),
    ("ground-truth", GROUND_TRUTH_STORE_VERSION, GROUND_TRUTH_STORE_KEY_PREFIX),
    ("room tracker", ROOM_TRACKER_STORE_VERSION, ROOM_TRACKER_STORE_KEY_PREFIX),
    ("closed-door hold", DOOR_HOLD_STORE_VERSION, DOOR_HOLD_STORE_KEY_PREFIX),
    ("device areas", DEVICE_AREA_STORE_VERSION, DEVICE_AREA_STORE_KEY_PREFIX),
    ("away prior", AWAY_STORE_VERSION, AWAY_STORE_KEY_PREFIX),
    ("learned-fusion", FUSION_STORE_VERSION, FUSION_STORE_KEY_PREFIX),
    ("learned state", LEARNED_STATE_STORE_VERSION, LEARNED_STATE_STORE_KEY_PREFIX),
    ("zone statistics", PRIOR_STATISTICS_STORE_VERSION, ZONE_STORE_KEY_PREFIX),
    ("house context", HOUSE_CONTEXT_STORE_VERSION, HOUSE_CONTEXT_STORE_KEY_PREFIX),
    (
        "prior statistics",
        PRIOR_STATISTICS_STORE_VERSION,
        PRIOR_STATISTICS_STORE_KEY_PREFIX,
    ),
    (
        "sensor statistics",
        SENSOR_STATISTICS_STORE_VERSION,
        SENSOR_STATISTICS_STORE_KEY_PREFIX,
    ),
    ("removed areas", REMOVED_STORE_VERSION, REMOVED_STORE_KEY_PREFIX),
)


async def async_remove_entry(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
) -> None:
    """Handle removal of a config entry and clean up learned history.

    Deletes the entry's Stores and long-term statistics. When this is the
    last config entry for the domain (AOD is being uninstalled), the old
    SQLite database and its backup are removed too, so a fresh install starts with a
    clean slate; until then it is never touched.

    Idempotent and never raises: failures are logged but must not prevent
    Home Assistant from completing the entry removal.
    """
    if not hass.config_entries.async_entries(DOMAIN):
        async_unregister_panel(hass)
    ir.async_delete_issue(hass, DOMAIN, WASP_IN_BOX_DEPRECATION_ISSUE)
    ir.async_delete_issue(hass, DOMAIN, DISTANCE_ISSUE)
    _delete_entry_pipeline_repairs(hass, entry)
    _LOGGER.info(
        "Removing Area Occupancy config entry %s (cleaning up learned history)",
        entry.entry_id,
    )

    try:
        other_entries = [
            e
            for e in hass.config_entries.async_entries(DOMAIN)
            if e.entry_id != entry.entry_id
        ]

        # Drop the learned state kept in HA Stores: it's keyed by entry_id,
        # so a stale one would otherwise survive removal forever.
        for label, version, prefix in _ENTRY_STORES:
            try:
                await Store(hass, version, f"{prefix}.{entry.entry_id}").async_remove()
            except Exception:
                _LOGGER.exception(
                    "Failed to remove %s storage during entry removal %s",
                    label,
                    entry.entry_id,
                )

        # On its own guard, so a recorder failure can't stop the rest.
        try:
            await async_delete_entry_statistics(hass, entry)
        except Exception:
            _LOGGER.exception(
                "Failed to remove statistics during entry removal %s", entry.entry_id
            )

        # When no other entries remain, delete the old database too so a
        # re-install starts clean.
        if not other_entries:
            await SensorHealthRepairs(hass).async_remove()
            try:
                await hass.async_add_executor_job(_delete_old_database, hass)
            except Exception:
                _LOGGER.exception(
                    "Failed to remove database file during entry removal %s",
                    entry.entry_id,
                )
    except Exception:
        # Final safety net — entry removal must never raise.
        _LOGGER.exception(
            "Unexpected error during async_remove_entry for %s", entry.entry_id
        )


async def async_reload_entry(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
) -> None:
    """Reload entry when configuration is changed."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
) -> bool:
    """Unload a config entry."""
    _LOGGER.debug("Unloading Area Occupancy config entry %s", entry.entry_id)

    # Unload all platforms
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)

    if unload_ok:
        other_entries = [
            e
            for e in hass.config_entries.async_entries(DOMAIN)
            if e.entry_id != entry.entry_id
        ]
        coordinator: AreaOccupancyCoordinator | None = getattr(
            entry, "runtime_data", None
        )
        # Entries that existed before the areas shared one can share it still.
        if coordinator is not None and not any(
            getattr(e, "runtime_data", None) is coordinator for e in other_entries
        ):
            _LOGGER.debug("Shutting down the coordinator")
            await coordinator.async_shutdown()

        if not other_entries:
            # Remove services and clean up the setup flag
            async_unload_services(hass)
            # A reload unloads too: taking the page away then would throw
            # whoever is on it back to their dashboard. Only a disabled
            # entry loses it here; a deleted one in async_remove_entry.
            if entry.disabled_by is not None:
                async_unregister_panel(hass)
            if (
                "_services_setup" in hass.data
                and DOMAIN in hass.data["_services_setup"]
            ):
                del hass.data["_services_setup"][DOMAIN]

        # Home Assistant clears this too, but only once every unload callback
        # has run: until then the page would find a stopped coordinator.
        if hasattr(entry, "runtime_data"):
            del entry.runtime_data

    return unload_ok


def _configured_and_loaded_area_ids(
    entry: ConfigEntry, coordinator: Any
) -> tuple[set[str], set[str]]:
    """Area ids the entry's subentries configure, and the ones actually loaded.

    Args:
        entry: The config entry.
        coordinator: The running coordinator.

    Returns:
        ``(configured, loaded)``; they differ when the area structure changed.
    """
    configured = {
        str(data[CONF_AREA_ID])
        for _, data in iter_area_subentries(entry)
        if data.get(CONF_AREA_ID)
    }
    loaded = {
        str(area.config.area_id)
        for area in coordinator.areas.values()
        if area.config.area_id
    }
    return configured, loaded


async def _async_entry_updated(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry
) -> None:
    """Handle config entry update.

    Detects whether the area structure changed (add/remove) or just settings
    changed (threshold, weights).  Structural changes require a full reload
    to create/destroy entity platform entries; setting changes are handled
    with a lightweight in-place update.
    """
    coordinator = getattr(entry, "runtime_data", None)
    if coordinator is None:
        _LOGGER.warning("Coordinator not found when updating entry %s", entry.entry_id)
        return

    config_area_ids, current_area_ids = _configured_and_loaded_area_ids(
        entry, coordinator
    )

    if config_area_ids != current_area_ids:
        # Area structure changed — full reload needed for entity platform setup
        _LOGGER.info(
            "Area structure changed (configured=%s, loaded=%s), reloading integration",
            config_area_ids,
            current_area_ids,
        )

        # Remove devices for deleted areas before reload
        removed_area_ids = current_area_ids - config_area_ids
        if removed_area_ids:
            dev_reg = dr.async_get(hass)
            for area_id in removed_area_ids:
                # The reload unloads with removed=False, which keeps repairs,
                # and nothing loads this area again to clear them.
                delete_pipeline_repairs(hass, area_id)
                device = dev_reg.async_get_device_by_identifier(
                    (DOMAIN, area_id), entry.entry_id
                )
                if device:
                    _LOGGER.info("Removing device for deleted area: %s", area_id)
                    dev_reg.async_remove_device(device.id)

        await hass.config_entries.async_reload(entry.entry_id)
    else:
        # Settings-only change (threshold, weights, etc.) — lightweight update.
        _LOGGER.debug("Config entry settings updated, refreshing area configs")
        for area_name, area in coordinator.areas.items():
            try:
                area.config.update_from_entry(entry)
                area.entities.refresh_from_config()
            except Exception:
                _LOGGER.exception("Failed to update config for area %s", area_name)
        # Before the first await, so that the page, which asks again once the
        # setting is saved, no longer gets a warning it has just dealt with.
        recheck_thresholds(coordinator)
        # Wasp in Box turned on or off: its sensor is added or removed by
        # the platform, so reload (#705). Duration-only edits stay here.
        wanted = {
            name
            for name, area in coordinator.areas.items()
            if area.config.closed_door_hold
        }
        if wanted != coordinator.wasp_sensor_areas:
            _LOGGER.info(
                "Wasp in Box turned on or off, reloading to update its sensors"
            )
            _ = await hass.config_entries.async_reload(entry.entry_id)
            return
        # A newly added sensor starts with no recorded evidence: reconcile it
        # with its live state so its first change is a real transition (an
        # active sensor that goes quiet then decays instead of dropping).
        coordinator._reconcile_entity_state()  # noqa: SLF001
        # A sensor added to an existing area needs a state listener too;
        # without one it only counted when something else refreshed.
        await coordinator.source_entities.async_track(
            sorted(
                {
                    entity_id
                    for area in coordinator.areas.values()
                    for entity_id in area.entities.entity_ids
                }
            )
        )
        # Neighbours may have changed; the tracker reads this snapshot.
        await coordinator.transitions.async_load_snapshot()
        await coordinator.async_request_refresh()
