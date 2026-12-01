"""Refuse to load on a Home Assistant older than the supported minimum.

Imported first by the package so it runs before anything that needs a newer
Home Assistant (``probatio``, for one, is new in 2026.11). Without it an
older install fails with a bare ImportError from deep inside the package;
with it the log says what to do. The Marketplace and HACS also enforce
``hacs.json``'s minimum, but a manual install doesn't.
"""

from __future__ import annotations

from awesomeversion import AwesomeVersion

from homeassistant.const import __version__ as HA_VERSION

from .const import MIN_HA_VERSION


def ensure_supported(version: str) -> None:
    """Raise if ``version`` is older than the supported minimum.

    Raises:
        ImportError: Home Assistant shows it as the reason the integration
            couldn't be loaded.
    """
    if AwesomeVersion(version) < AwesomeVersion(MIN_HA_VERSION):
        msg = (
            f"Area Occupancy Detection needs Home Assistant {MIN_HA_VERSION} "
            f"or newer, this is {version}. Update Home Assistant and restart."
        )
        raise ImportError(msg)


ensure_supported(HA_VERSION)
