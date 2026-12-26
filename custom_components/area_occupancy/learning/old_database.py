"""The SQLite file AOD learned in before 2026.12, left where it is (#721).

Nothing here opens it. AOD can't tell a file whose history was carried over
to the statistics from one whose never was, so it is only deleted when the
integration is removed. A throwaway copy that 2026.12's upgrade made beside
it, left behind by a crash, is deleted at the next start.
"""

from __future__ import annotations

from pathlib import Path

from homeassistant.core import HomeAssistant

from ..const import DB_NAME, SEED_DB_NAME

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
