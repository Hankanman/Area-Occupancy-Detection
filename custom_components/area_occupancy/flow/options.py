"""The options flow: areas, people and home-wide settings."""

from __future__ import annotations

import contextlib
import logging
from typing import Any, cast

import probatio as vol

from homeassistant.config_entries import ConfigFlowResult, OptionsFlow
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.selector import (
    AreaSelector,
    AreaSelectorConfig,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)

from ..config_helpers import (
    find_area_by_id,
    iter_area_subentries,
    remove_area_from_list,
    validate_person_input,
)
from ..const import (
    CONF_ACTION_ADD_AREA,
    CONF_ACTION_GLOBAL_SETTINGS,
    CONF_ACTION_MANAGE_PEOPLE,
    CONF_AREA_ID,
    CONF_AWAY_MODE_ENTITY,
    CONF_HEALTH_ENABLED,
    CONF_OPTION_PREFIX_AREA,
    CONF_PEOPLE,
    CONF_PERSON_CONFIDENCE_THRESHOLD,
    CONF_PERSON_DEVICE_TRACKER,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PERSON_SLEEP_SENSORS,
    CONF_SENSOR_PRECISION,
    CONF_SLEEP_END,
    CONF_SLEEP_START,
    DEFAULT_HEALTH_ENABLED,
    DEFAULT_SENSOR_PRECISION,
    DEFAULT_SLEEP_CONFIDENCE_THRESHOLD,
    DEFAULT_SLEEP_END,
    DEFAULT_SLEEP_START,
)
from . import preview
from .base import AREA_EDIT_SPOKES, BaseOccupancyFlow, handle_step_error
from .descriptions import (
    build_area_description_placeholders,
    create_area_selector_schema,
    find_area_by_sanitized_id,
    resolve_area_id_to_name,
)
from .schemas import create_global_settings_schema

_LOGGER = logging.getLogger(__name__)


class AreaOccupancyOptionsFlow(OptionsFlow, BaseOccupancyFlow):
    """Handle options flow for global settings, area management, and people management."""

    def __init__(self) -> None:
        """Initialize options flow."""
        super().__init__()
        self._area_being_edited: str | None = None
        self._area_to_remove: str | None = None
        self._area_to_reset: str | None = None  # area_id pending learning reset
        self._area_config_draft: dict[str, Any] = {}
        self._area_edit_section: str | None = None
        self._sensor_group_being_edited: str | None = None
        self._person_being_edited: int | None = None  # Index into people list
        self._person_to_remove: int | None = None  # Index into people list for removal

    @staticmethod
    async def async_setup_preview(hass: HomeAssistant) -> None:
        """Register the preview websocket command on first use."""
        await preview.async_setup_preview(hass)

    def _preview_component(self) -> str | None:
        """Show the live estimate next to the sensor and behaviour forms."""
        return preview.PREVIEW_COMPONENT

    def _publish_preview_context(self) -> None:
        """Hand the draft to the preview handler under this flow's id."""
        flow_id = getattr(self, "flow_id", None)
        if not flow_id or not self.hass:
            return
        preview.register_preview_context(
            self.hass,
            flow_id,
            self.config_entry.entry_id,
            self._area_config_draft.get(CONF_AREA_ID) or self._area_being_edited,
            self._area_config_draft,
        )

    @callback
    def async_remove(self) -> None:
        """Drop the preview context when the flow ends."""
        flow_id = getattr(self, "flow_id", None)
        if flow_id and self.hass:
            preview.unregister_preview_context(self.hass, flow_id)

    def _get_areas_from_config(self) -> list[dict[str, Any]]:
        """Get each configured area's data from its config subentry."""
        return [data for _, data in iter_area_subentries(self.config_entry)]

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Get areas list for duplicate checking."""
        return self._get_areas_from_config()

    async def _on_area_config_complete(
        self, config: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle wizard completion: write the area to its config subentry.

        The _async_entry_updated listener sees the structural change and
        reloads the integration so entity platforms are rebuilt.
        """
        self._persist_area_subentry(self.config_entry, config, self._area_being_edited)
        self._reset_wizard_state()
        return self.async_create_entry(title="", data=dict(self.config_entry.options))

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show options menu."""
        return self.async_show_menu(
            step_id="init",
            menu_options=[
                CONF_ACTION_ADD_AREA,
                "manage_areas",
                CONF_ACTION_GLOBAL_SETTINGS,
                CONF_ACTION_MANAGE_PEOPLE,
            ],
        )

    async def async_step_add_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Add a new area via the wizard."""
        self._area_being_edited = None
        self._area_config_draft = {}
        self._init_area_wizard()
        return await self.async_step_area_basics()

    async def async_step_manage_areas(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show list of areas to manage."""
        errors: dict[str, str] = {}
        areas = self._get_areas_from_config()

        if user_input is not None:
            selected_option = user_input.get("selected_option", "")
            if selected_option.startswith(CONF_OPTION_PREFIX_AREA):
                sanitized_id = selected_option.replace(CONF_OPTION_PREFIX_AREA, "", 1)
                area = find_area_by_sanitized_id(areas, sanitized_id)
                if area:
                    self._area_being_edited = area.get(CONF_AREA_ID)
                    return await self.async_step_area_action()
                errors["base"] = "Selected area could not be found"

        return self.async_show_form(
            step_id="manage_areas",
            data_schema=create_area_selector_schema(areas, hass=self.hass),
            errors=errors,
        )

    async def async_step_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle action selection for a specific area via menu."""
        area_id = self._area_being_edited
        if not area_id:
            return await self.async_step_init()

        areas = self._get_areas_from_config()
        area_config = find_area_by_id(areas, area_id)
        if not area_config:
            return await self.async_step_init()

        description_placeholders = build_area_description_placeholders(
            area_config, area_id, self.hass
        )

        return self.async_show_menu(
            step_id="area_action",
            menu_options=[
                *AREA_EDIT_SPOKES,
                "edit_area",
                "reset_learning_confirm",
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
        self._init_area_wizard()
        return await self.async_step_area_basics()

    async def async_step_remove_area_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate area removal."""
        self._prepare_area_action_remove()
        return await self.async_step_remove_area()

    async def async_step_reset_learning_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate learning reset for the area being edited."""
        self._area_to_reset = self._area_being_edited
        return await self.async_step_reset_learning()

    async def async_step_cancel_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area action and return to main menu."""
        self._prepare_area_action_cancel()
        return await self.async_step_init()

    async def async_step_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm removal of an area via menu."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_init()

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
            return await self.async_step_init()

        areas = self._get_areas_from_config()
        surviving = remove_area_from_list(areas, area_id)
        if not surviving:
            return self.async_abort(reason="cannot_remove_last_area")

        # Strip the removed area from its neighbours before dropping it, so
        # no adjacency reference is left dangling.
        by_area_id = {
            data.get(CONF_AREA_ID): data for data in surviving if data.get(CONF_AREA_ID)
        }
        for subentry_id, existing in iter_area_subentries(self.config_entry):
            existing_area_id = existing.get(CONF_AREA_ID)
            if existing_area_id == area_id:
                self.hass.config_entries.async_remove_subentry(
                    self.config_entry, subentry_id
                )
                continue
            new_data = by_area_id.get(existing_area_id)
            if new_data is not None and new_data != existing:
                self.hass.config_entries.async_update_subentry(
                    self.config_entry,
                    self.config_entry.subentries[subentry_id],
                    data=new_data,
                )

        self._area_to_remove = None
        return self.async_create_entry(title="", data=dict(self.config_entry.options))

    async def async_step_cancel_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area removal."""
        self._area_to_remove = None
        return await self.async_step_init()

    async def async_step_reset_learning(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Yes/no menu confirming learning reset for the selected area."""
        if not self._area_to_reset:
            return await self.async_step_init()

        return self.async_show_menu(
            step_id="reset_learning",
            menu_options=["confirm_reset_learning", "cancel_reset_learning"],
        )

    async def async_step_confirm_reset_learning(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute the per-area learning reset.

        Wipes the area's learned history (intervals, priors, correlations,
        cache) without removing the area from the configuration. Returns to
        the area_action menu so the user can continue editing.
        """
        # Lazy import to avoid pulling service.py into the config-flow load path.
        from ..service import (  # noqa: PLC0415
            _find_area_by_area_id,  # pyright: ignore[reportPrivateUsage]
            async_purge_area_data,
        )

        area_id = self._area_to_reset
        if not area_id:
            return await self.async_step_init()

        coordinator = getattr(self.config_entry, "runtime_data", None)
        if coordinator is None:
            _LOGGER.warning(
                "Reset learning aborted for area_id '%s': coordinator not loaded",
                area_id,
            )
            self._area_to_reset = None
            return self.async_abort(reason="reset_learning_failed")

        area_name, area = _find_area_by_area_id(coordinator, area_id)
        if area_name is None or area is None:
            _LOGGER.warning(
                "Reset learning aborted: no configured area found for area_id '%s'",
                area_id,
            )
            self._area_to_reset = None
            return self.async_abort(reason="reset_learning_failed")

        _LOGGER.info(
            "Resetting learned history for area '%s' (area_id=%s) via options flow",
            area_name,
            area_id,
        )

        try:
            await async_purge_area_data(self.hass, coordinator, area_name, area)
        except HomeAssistantError:
            _LOGGER.exception(
                "Reset learning failed for area '%s' (area_id=%s)", area_name, area_id
            )
            self._area_to_reset = None
            return self.async_abort(reason="reset_learning_failed")

        self._area_to_reset = None
        # Stay scoped to the same area so the user lands back in its menu.
        self._area_being_edited = area_id
        return await self.async_step_area_action()

    async def async_step_cancel_reset_learning(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel the learning reset and return to the area_action menu."""
        area_id = self._area_to_reset
        self._area_to_reset = None
        if area_id:
            self._area_being_edited = area_id
            return await self.async_step_area_action()
        return await self.async_step_init()

    async def async_step_global_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage global settings."""
        if user_input is not None:
            # Validate and coerce using the schema
            schema = create_global_settings_schema(self.config_entry.options)
            validated = cast("dict[str, Any]", schema(user_input))

            # Update the config entry options directly
            new_options = dict(self.config_entry.options)
            new_options.update(validated)
            # A cleared optional field is left out of the input, and update()
            # cannot remove a key, so the old value would come back.
            if CONF_AWAY_MODE_ENTITY not in validated:
                new_options.pop(CONF_AWAY_MODE_ENTITY, None)

            return self.async_create_entry(title="", data=new_options)

        # Get current values
        defaults = {
            CONF_SLEEP_START: self.config_entry.options.get(
                CONF_SLEEP_START, DEFAULT_SLEEP_START
            ),
            CONF_SLEEP_END: self.config_entry.options.get(
                CONF_SLEEP_END, DEFAULT_SLEEP_END
            ),
            CONF_HEALTH_ENABLED: self.config_entry.options.get(
                CONF_HEALTH_ENABLED, DEFAULT_HEALTH_ENABLED
            ),
            CONF_SENSOR_PRECISION: self.config_entry.options.get(
                CONF_SENSOR_PRECISION, DEFAULT_SENSOR_PRECISION
            ),
            CONF_AWAY_MODE_ENTITY: self.config_entry.options.get(CONF_AWAY_MODE_ENTITY),
        }

        return self.async_show_form(
            step_id="global_settings",
            data_schema=create_global_settings_schema(defaults),
        )

    def _get_person_display_name(self, person_entity: str) -> str:
        """Get friendly display name for a person entity."""
        person_state = self.hass.states.get(person_entity)
        return (
            person_state.attributes.get("friendly_name", person_entity)
            if person_state
            else person_entity
        )

    async def async_step_manage_people(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage configured people for sleep tracking."""
        errors: dict[str, str] = {}
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )

        if user_input is not None:
            selected = user_input.get("selected_option", "")
            if selected == "add_person":
                self._person_being_edited = None
                return await self.async_step_person_config()
            if selected.startswith("person_"):
                try:
                    idx = int(selected.replace("person_", ""))
                except ValueError, TypeError:
                    idx = -1
                if 0 <= idx < len(people):
                    self._person_being_edited = idx
                    return await self.async_step_person_action()
                errors["base"] = "invalid_selection"

        # Build options list - one entry per person
        options: list[SelectOptionDict] = []
        for i, person in enumerate(people):
            person_entity = person.get(CONF_PERSON_ENTITY, "unknown")
            sleep_area = person.get(CONF_PERSON_SLEEP_AREA, "unknown")

            area_name = sleep_area
            with contextlib.suppress(ValueError):
                area_name = resolve_area_id_to_name(self.hass, sleep_area)

            person_name = self._get_person_display_name(person_entity)
            threshold = person.get(
                CONF_PERSON_CONFIDENCE_THRESHOLD, DEFAULT_SLEEP_CONFIDENCE_THRESHOLD
            )
            options.append(
                {
                    "value": f"person_{i}",
                    "label": f"{person_name} → {area_name} (threshold: {threshold}%)",
                }
            )

        options.append({"value": "add_person", "label": "Add Person"})

        schema = vol.Schema(
            {
                vol.Required("selected_option"): SelectSelector(
                    SelectSelectorConfig(
                        options=options,
                        mode=SelectSelectorMode.LIST,
                    )
                )
            }
        )

        return self.async_show_form(
            step_id="manage_people",
            data_schema=schema,
            errors=errors,
        )

    async def async_step_person_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show action menu for a selected person."""
        idx = self._person_being_edited
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )
        if idx is None or not (0 <= idx < len(people)):
            return await self.async_step_init()

        person = people[idx]
        person_name = self._get_person_display_name(
            person.get(CONF_PERSON_ENTITY, "unknown")
        )

        return self.async_show_menu(
            step_id="person_action",
            menu_options=[
                "edit_person",
                "remove_person_confirm",
                "cancel_person_action",
            ],
            description_placeholders={"person_name": person_name},
        )

    async def async_step_edit_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Edit the selected person."""
        return await self.async_step_person_config()

    async def async_step_remove_person_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate person removal."""
        self._person_to_remove = self._person_being_edited
        self._person_being_edited = None
        return await self.async_step_remove_person()

    async def async_step_cancel_person_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel person action and return to main menu."""
        self._person_being_edited = None
        return await self.async_step_init()

    async def async_step_remove_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm removal of a person via menu."""
        idx = self._person_to_remove
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )
        if idx is None or not (0 <= idx < len(people)):
            return await self.async_step_init()

        person = people[idx]
        person_name = self._get_person_display_name(
            person.get(CONF_PERSON_ENTITY, "unknown")
        )

        return self.async_show_menu(
            step_id="remove_person",
            menu_options=["confirm_remove_person", "cancel_remove_person"],
            description_placeholders={"person_name": person_name},
        )

    async def async_step_confirm_remove_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute person removal."""
        idx = self._person_to_remove
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )
        if idx is None or not (0 <= idx < len(people)):
            return await self.async_step_init()

        updated_people = [p for i, p in enumerate(people) if i != idx]
        config_data = dict(self.config_entry.options)
        config_data[CONF_PEOPLE] = updated_people
        result = self.async_create_entry(title="", data=config_data)
        self.hass.async_create_task(
            self.hass.config_entries.async_reload(self.config_entry.entry_id)
        )
        self._person_to_remove = None
        return result

    async def async_step_cancel_remove_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel person removal."""
        self._person_to_remove = None
        return await self.async_step_init()

    async def async_step_person_config(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Configure a person for sleep tracking."""
        errors: dict[str, str] = {}
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )

        # Get defaults for editing
        defaults: dict[str, Any] = {}
        idx = getattr(self, "_person_being_edited", None)
        if idx is not None and 0 <= idx < len(people):
            defaults = dict(people[idx])
            # Migrate old single-sensor key to list for form population
            if (
                CONF_PERSON_SLEEP_SENSORS not in defaults
                and CONF_PERSON_SLEEP_SENSOR in defaults
            ):
                old_val = defaults.pop(CONF_PERSON_SLEEP_SENSOR)
                defaults[CONF_PERSON_SLEEP_SENSORS] = [old_val] if old_val else []

        if user_input is not None:
            # Check for duplicate person entity before validation
            new_entity = user_input.get(CONF_PERSON_ENTITY, "")
            duplicate = any(
                existing.get(CONF_PERSON_ENTITY) == new_entity
                for i, existing in enumerate(people)
                if i != idx
            )
            if duplicate:
                errors["base"] = "person_already_configured"

            if not errors:
                try:
                    person_data = validate_person_input(user_input)

                    # Update or add person
                    updated_people = list(people)
                    if idx is not None and 0 <= idx < len(updated_people):
                        updated_people[idx] = person_data
                    else:
                        updated_people.append(person_data)

                    config_data = dict(self.config_entry.options)
                    config_data[CONF_PEOPLE] = updated_people
                    result = self.async_create_entry(title="", data=config_data)
                    # Trigger integration reload to update sleep presence sensors
                    self.hass.async_create_task(
                        self.hass.config_entries.async_reload(
                            self.config_entry.entry_id
                        )
                    )

                except (vol.Invalid, ValueError, TypeError) as err:
                    errors["base"] = handle_step_error(err)
                else:
                    return result

        base_schema = vol.Schema(
            {
                vol.Required(CONF_PERSON_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="person")
                ),
                vol.Required(CONF_PERSON_SLEEP_SENSORS): EntitySelector(
                    EntitySelectorConfig(
                        domain=["sensor", "binary_sensor"], multiple=True
                    )
                ),
                vol.Required(CONF_PERSON_SLEEP_AREA): AreaSelector(
                    AreaSelectorConfig()
                ),
                vol.Optional(
                    CONF_PERSON_CONFIDENCE_THRESHOLD,
                    default=DEFAULT_SLEEP_CONFIDENCE_THRESHOLD,
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=1,
                        max=100,
                        step=5,
                        mode=NumberSelectorMode.SLIDER,
                    )
                ),
                vol.Optional(CONF_PERSON_DEVICE_TRACKER): EntitySelector(
                    EntitySelectorConfig(domain="device_tracker")
                ),
            }
        )

        # Use suggested values for edit mode
        suggested = user_input if user_input is not None else defaults
        if suggested:
            data_schema = self.add_suggested_values_to_schema(base_schema, suggested)
        else:
            data_schema = base_schema

        return self.async_show_form(
            step_id="person_config",
            data_schema=data_schema,
            errors=errors,
        )
