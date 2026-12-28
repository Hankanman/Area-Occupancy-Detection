"""The SQLite file AOD learned in before 2026.12, left where it is (#721).

Nothing here opens it. A home that starts again beside one is told why. AOD
can't tell a file whose history was carried over to the statistics from one
whose never was, so it is only deleted when the integration is removed. A
throwaway copy that 2026.12's upgrade made beside it, left behind by a crash,
is deleted at the next start.
"""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError

from ..const import DB_NAME, SEED_DB_NAME
from .removal import async_statistic_ids

_LOGGER = logging.getLogger(__name__)

# The file itself, what SQLite keeps beside it, and AOD's own backup of it.
_SUFFIXES = ("", "-wal", "-shm", "-journal", ".backup")


def old_database_path(hass: HomeAssistant) -> Path:
    """Where the old database is, if this home ever had one."""
    return Path(hass.config.config_dir) / ".storage" / DB_NAME


def old_database_files(hass: HomeAssistant) -> list[Path]:
    """The old database and everything that may be beside it."""
    path = old_database_path(hass)
    return [path.with_name(path.name + suffix) for suffix in _SUFFIXES]


def seed_copy_files(hass: HomeAssistant) -> list[Path]:
    """The upgrade's throwaway copy and everything that may be beside it."""
    path = old_database_path(hass)
    return [path.with_name(SEED_DB_NAME + suffix) for suffix in _SUFFIXES]


def delete_files(files: list[Path]) -> tuple[list[Path], list[OSError]]:
    """Delete those of ``files`` that exist (blocking).

    Returns:
        The files deleted, and an error for each that couldn't be.
    """
    deleted: list[Path] = []
    errors: list[OSError] = []
    for file in files:
        try:
            file.unlink()
        except FileNotFoundError:
            continue
        except OSError as err:
            errors.append(err)
        else:
            deleted.append(file)
    return deleted, errors


async def async_delete_seed_copies(hass: HomeAssistant) -> None:
    """Delete a copy of the old database that 2026.12's upgrade left (#721)."""
    _, errors = await hass.async_add_executor_job(delete_files, seed_copy_files(hass))
    for err in errors:
        _LOGGER.warning("Could not delete a leftover seed database: %s", err)


async def async_explain_old_database(hass: HomeAssistant) -> None:
    """Say why learning starts again beside an old database.

    For a home that skipped 2026.12, the only release that read it. A
    home with statistics didn't, and learns on from them without its
    Stores; if they can't be read, nothing is said.
    """
    path = old_database_path(hass)
    if not await hass.async_add_executor_job(path.is_file):
        return
    try:
        # One small read, and no wait: this is part of the start.
        if await async_statistic_ids(hass, settle=False):
            return
    except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
        _LOGGER.debug("Could not look for earlier statistics: %s", err)
        return
    _LOGGER.warning(
        "This version can't read what Area Occupancy Detection learned "
        "before 2026.12, kept in %s. Learning starts again from the "
        "history in Home Assistant's recorder; your areas and settings "
        "are unchanged, and the file is left as it is. To keep the old "
        "learning instead, restore a backup made before this update, "
        "install 2026.12.3, leave it running for a few hours, then "
        "update again",
        path,
    )
