"""Config flow for Area Occupancy Detection integration.

This module handles the configuration flow for the Area Occupancy Detection integration.
It provides both initial configuration and options update capabilities, with comprehensive
validation of all inputs to ensure a valid configuration.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import probatio as vol

from homeassistant.config_entries import (
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryData,
    ConfigSubentryFlow,
)
from homeassistant.core import callback
from homeassistant.data_entry_flow import AbortFlow
from homeassistant.exceptions import HomeAssistantError

from .config_helpers import find_area_by_id, remove_area_from_list, update_area_in_list
from .const import (
    CONF_ACTION_ADD_AREA,
    CONF_AREA_ID,
    CONF_OPTION_PREFIX_AREA,
    CONF_VERSION,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from .flow.base import AREA_EDIT_SPOKES, BaseOccupancyFlow
from .flow.descriptions import (
    build_area_description_placeholders,
    create_area_selector_schema,
    find_area_by_sanitized_id,
)
from .flow.options import AreaOccupancyOptionsFlow
from .flow.subentry import AreaSubentryFlowHandler

if TYPE_CHECKING:
    from .coordinator import AreaOccupancyConfigEntry

_LOGGER = logging.getLogger(__name__)


class AreaOccupancyConfigFlow(ConfigFlow, BaseOccupancyFlow, domain=DOMAIN):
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
        self._area_being_edited: str | None = None  # Store area ID (not name)
        self._area_to_remove: str | None = None  # Store area ID (not name)
        self._area_config_draft: dict[str, Any] = {}
        self._area_edit_section: str | None = None
        self._sensor_group_being_edited: str | None = None

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Get areas list for duplicate checking."""
        return self._areas

    async def _on_area_config_complete(
        self, config: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle wizard completion: update areas list and return to menu."""
        self._areas = update_area_in_list(self._areas, config, self._area_being_edited)
        self._area_being_edited = None
        self._area_config_draft = {}
        self._area_edit_section = None
        self._sensor_group_being_edited = None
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

    async def async_step_manage_areas(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show list of areas to manage during initial setup."""
        errors: dict[str, str] = {}

        if user_input is not None:
            selected_option = user_input.get("selected_option", "")
            if selected_option.startswith(CONF_OPTION_PREFIX_AREA):
                # User selected an area - extract area ID and go to action step
                sanitized_id = selected_option.replace(CONF_OPTION_PREFIX_AREA, "", 1)
                # Find the actual area by matching sanitized IDs
                area = find_area_by_sanitized_id(self._areas, sanitized_id)
                if area:
                    self._area_being_edited = area.get(CONF_AREA_ID)
                    return await self.async_step_area_action()
                # If we couldn't find the area, show error
                errors["base"] = "Selected area could not be found"

        return self.async_show_form(
            step_id="manage_areas",
            data_schema=create_area_selector_schema(self._areas, hass=self.hass),
            errors=errors,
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
        errors: dict[str, str] = {}

        if not self._areas:
            errors["base"] = (
                "At least one area must be configured before finishing setup"
            )
            return await self.async_step_user()

        try:
            # Validate all areas before creating entry
            for area in self._areas:
                area_errors = self._validate_config(area, self.hass)
                if area_errors:
                    # Surface the first error found
                    errors.update(area_errors)
                    return await self.async_step_user()

            # Store in new multi-area format
            # Use a fixed title for the integration entry
            await self.async_set_unique_id(DOMAIN)
            try:
                self._abort_if_unique_id_configured()
            except AbortFlow as err:
                if err.reason == "already_configured":
                    # Guide user to use Options Flow instead
                    raise AbortFlow(
                        "already_configured",
                        description_placeholders={
                            "title": "Area Occupancy Detection",
                            "hint": "To add more areas, please use the Options Flow from Settings > Devices & Services > Area Occupancy Detection > Configure.",
                        },
                    ) from err
                raise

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
        except HomeAssistantError as err:
            _LOGGER.error("Validation error: %s", err)
            errors["base"] = str(err)
        except vol.Invalid as err:
            _LOGGER.error("Validation error: %s", err)
            errors["base"] = str(err)
        except Exception:
            _LOGGER.exception("Unexpected error creating entry")
            errors["base"] = "unknown"

        return await self.async_step_user()

    async def async_step_area_config(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initialize the area config wizard."""
        self._init_area_wizard()
        return await self.async_step_area_basics()

    async def async_step_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle action selection for a specific area via menu."""
        area_id = self._area_being_edited
        if not area_id:
            return await self.async_step_user()

        area_config = find_area_by_id(self._areas, area_id)
        if not area_config:
            return await self.async_step_user()

        description_placeholders = build_area_description_placeholders(
            area_config, area_id, self.hass
        )

        return self.async_show_menu(
            step_id="area_action",
            menu_options=[
                *AREA_EDIT_SPOKES,
                "edit_area",
                "remove_area_confirm",
                "cancel_area_action",
            ],
            description_placeholders=description_placeholders,
        )

    async def async_step_edit_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Edit the selected area."""
        self._prepare_area_action_edit()
        return await self.async_step_area_config()

    async def async_step_remove_area_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate area removal."""
        self._prepare_area_action_remove()
        return await self.async_step_remove_area()

    async def async_step_cancel_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area action and return to main menu."""
        self._prepare_area_action_cancel()
        return await self.async_step_user()

    async def async_step_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm removal of an area during initial setup via menu."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_user()

        return self.async_show_menu(
            step_id="remove_area",
            menu_options=["confirm_remove_area", "cancel_remove_area"],
        )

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

    async def async_step_cancel_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area removal."""
        self._area_to_remove = None
        return await self.async_step_user()

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: AreaOccupancyConfigEntry,
    ) -> AreaOccupancyOptionsFlow:
        """Get the options flow."""
        return AreaOccupancyOptionsFlow()
