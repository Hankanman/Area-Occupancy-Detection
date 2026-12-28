"""Config flow for Area Occupancy Detection integration.

This module handles the configuration flow for the Area Occupancy Detection integration.
It provides both initial configuration and options update capabilities, with comprehensive
validation of all inputs to ensure a valid configuration.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, final, override

from homeassistant.config_entries import (
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryData,
    ConfigSubentryFlow,
)
from homeassistant.core import callback
from homeassistant.data_entry_flow import AbortFlow

from .config_helpers import remove_area_from_list, update_area_in_list
from .const import (
    CONF_ACTION_ADD_AREA,
    CONF_AREA_ID,
    CONF_VERSION,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from .flow.base import AreaListSteps
from .flow.options import AreaOccupancyOptionsFlow
from .flow.subentry import AreaSubentryFlowHandler

if TYPE_CHECKING:
    from .coordinator import AreaOccupancyConfigEntry

_LOGGER = logging.getLogger(__name__)


@final
class AreaOccupancyConfigFlow(ConfigFlow, AreaListSteps, domain=DOMAIN):
    """Handle a config flow for Area Occupancy Detection.

    This class handles the initial configuration flow when the integration is first set up.
    It provides a multi-step configuration process with comprehensive validation.
    """

    VERSION = CONF_VERSION

    def __init__(self) -> None:
        """Initialize config flow.

        Sets up the initial empty data dictionary that will store configuration
        as it is built through the flow.
        """
        self._data: dict[str, Any] = {}
        self._areas: list[
            dict[str, Any]
        ] = []  # Store areas being configured during initial setup
        self._reset_wizard_state()

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Get areas list for duplicate checking."""
        return self._areas

    async def _on_area_config_complete(
        self, config: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle wizard completion: update areas list and return to menu."""
        self._areas = update_area_in_list(self._areas, config, self._area_being_edited)
        self._reset_wizard_state()
        return await self.async_step_user()

    @override
    async def _async_root_step(self) -> ConfigFlowResult:
        """Return to the set-up menu."""
        return await self.async_step_user()

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: AreaOccupancyConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Areas are configured as subentries of the single entry."""
        return {SUBENTRY_TYPE_AREA: AreaSubentryFlowHandler}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step - show area selection form or auto-start first area."""
        # Check if a config entry already exists (e.g., user clicked "Add device" button)
        # In single-instance architecture, only one config entry should exist;
        # areas are added as subentries with the entry's "Add an area" button.
        existing_entries = [
            entry
            for entry in self.hass.config_entries.async_entries(DOMAIN)
            if entry.source != "ignore"
        ]
        if existing_entries and user_input is None:
            # Config entry already exists - point to "Add an area" (#582)
            return self.async_abort(reason="already_configured")

        # If no areas exist yet, automatically start configuring the first area
        # This provides a smoother user experience - users don't need to click "Add New Area" first
        if not self._areas and user_input is None:
            self._area_being_edited = None
            return await self.async_step_area_config()

        # Hybrid approach: Static menu for main actions if areas exist
        # "Finish Setup" maps to async_step_finish_setup
        menu_options = [CONF_ACTION_ADD_AREA]
        if self._areas:
            menu_options.append("manage_areas")
            menu_options.append("finish_setup")

        return self.async_show_menu(
            step_id="user",
            menu_options=menu_options,
        )

    async def async_step_add_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Add a new area."""
        self._area_being_edited = None
        return await self.async_step_area_config(user_input)

    async def async_step_finish_setup(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Finish setup and create the config entry."""
        if not self._areas:
            return await self.async_step_user()

        try:
            # Validate all areas before creating entry
            for area in self._areas:
                area_errors = self._validate_config(area, self.hass)
                if area_errors:
                    # The menu can't show an error, the list of areas can (#1185).
                    return self._show_areas({"base": next(iter(area_errors.values()))})

            # Store in new multi-area format
            # Use a fixed title for the integration entry
            await self.async_set_unique_id(DOMAIN)
            self._abort_if_unique_id_configured()

            # Each area becomes a config subentry so the integration page
            # lists them natively with their own reconfigure and delete.
            return self.async_create_entry(
                title="Area Occupancy Detection",
                data={},
                subentries=[
                    ConfigSubentryData(
                        data=area,
                        subentry_type=SUBENTRY_TYPE_AREA,
                        title=self._area_title(area.get(CONF_AREA_ID, "")),
                        unique_id=str(area.get(CONF_AREA_ID)),
                    )
                    for area in self._areas
                ],
            )
        except AbortFlow:
            raise
        except Exception:
            _LOGGER.exception("Unexpected error creating entry")
            return self._show_areas({"base": "unknown"})

    async def async_step_area_config(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initialize the area config wizard."""
        return await self._start_wizard()

    async def async_step_confirm_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute area removal."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_user()

        updated_areas = remove_area_from_list(self._areas, area_id)
        if not updated_areas:
            return self.async_abort(reason="cannot_remove_last_area")

        self._areas = updated_areas
        self._area_to_remove = None
        return await self.async_step_user()

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: AreaOccupancyConfigEntry,
    ) -> AreaOccupancyOptionsFlow:
        """Get the options flow."""
        return AreaOccupancyOptionsFlow()
