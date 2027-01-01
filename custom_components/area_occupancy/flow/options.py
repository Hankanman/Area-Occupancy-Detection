"""The options flow: areas, people and home-wide settings."""

from __future__ import annotations

import logging
from typing import Any, cast, final, override

import probatio as vol

from homeassistant.config_entries import ConfigFlowResult, OptionsFlow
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
    CONF_PEOPLE,
    CONF_PERSON_CONFIDENCE_THRESHOLD,
    CONF_PERSON_DEVICE_TRACKER,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PERSON_SLEEP_SENSORS,
    DEFAULT_SLEEP_CONFIDENCE_THRESHOLD,
)
from .base import AreaListSteps, async_write_area_rows, handle_step_error
from .descriptions import area_display_name
from .preview import PreviewFlowMixin
from .schemas import create_global_settings_schema

_LOGGER = logging.getLogger(__name__)


@final
class AreaOccupancyOptionsFlow(PreviewFlowMixin, OptionsFlow, AreaListSteps):
    """Handle options flow for global settings, area management, and people management."""

    def __init__(self) -> None:
        """Initialize options flow."""
        super().__init__()
        self._reset_wizard_state()
        self._area_to_reset: str | None = None  # area_id pending learning reset
        self._person_being_edited: int | None = None  # Index into people list
        self._person_to_remove: int | None = None  # Index into people list for removal

    _area_menu_extras: tuple[str, ...] = ("reset_learning_confirm",)

    def _preview_entry_id(self) -> str:
        return self.config_entry.entry_id

    @override
    async def _async_root_step(self) -> ConfigFlowResult:
        """Return to the options menu."""
        return await self.async_step_init()

    def _get_areas_from_config(self) -> list[dict[str, Any]]:
        """Get each configured area's data from its config subentry."""
        return [data for _, data in iter_area_subentries(self.config_entry)]

    @override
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
        return await self._start_wizard()

    async def async_step_reset_learning_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate learning reset for the area being edited."""
        self._area_to_reset = self._area_being_edited
        return await self.async_step_reset_learning()

    async def async_step_confirm_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute area removal."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_init()

        surviving = remove_area_from_list(self._get_wizard_areas(), area_id)
        if not surviving:
            return self.async_abort(reason="cannot_remove_last_area")

        for subentry_id, existing in iter_area_subentries(self.config_entry):
            if existing.get(CONF_AREA_ID) == area_id:
                self.hass.config_entries.async_remove_subentry(
                    self.config_entry, subentry_id
                )
        # Its neighbours lose it too, so no adjacency reference is left dangling.
        async_write_area_rows(self.hass, self.config_entry, surviving)

        self._area_to_remove = None
        return self.async_create_entry(title="", data=dict(self.config_entry.options))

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

        Wipes what was learned about the area without removing it from the
        configuration. Returns to the area_action menu so the user can
        continue editing.
        """
        # Lazy import to avoid pulling service.py into the config-flow load path.
        from ..service import async_purge_area_data  # noqa: PLC0415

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

        area = coordinator.area_by_id(area_id)
        if area is None:
            _LOGGER.warning(
                "Reset learning aborted: no configured area found for area_id '%s'",
                area_id,
            )
            self._area_to_reset = None
            return self.async_abort(reason="reset_learning_failed")

        area_name = area.area_name
        _LOGGER.info(
            "Resetting learned history for area '%s' (area_id=%s) via options flow",
            area_name,
            area_id,
        )

        try:
            _ = await async_purge_area_data(coordinator, area_name, area)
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

        return self.async_show_form(
            step_id="global_settings",
            data_schema=create_global_settings_schema(self.config_entry.options),
        )

    def _save_people(self, people: list[dict[str, Any]]) -> ConfigFlowResult:
        """Store the people and reload, which rebuilds the Sleeping sensors."""
        options = {**self.config_entry.options, CONF_PEOPLE: people}
        result = self.async_create_entry(title="", data=options)
        _ = self.hass.async_create_task(
            self.hass.config_entries.async_reload(self.config_entry.entry_id)
        )
        return result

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

            area_name = area_display_name(self.hass, sleep_area)

            person_name = self._get_person_display_name(person_entity)
            threshold = person.get(
                CONF_PERSON_CONFIDENCE_THRESHOLD, DEFAULT_SLEEP_CONFIDENCE_THRESHOLD
            )
            # Older entries hold their one sensor under the old key.
            has_sensor = person.get(CONF_PERSON_SLEEP_SENSORS) or person.get(
                CONF_PERSON_SLEEP_SENSOR
            )
            detail = f"threshold: {threshold}%" if has_sensor else "no sleep sensor"
            options.append(
                {
                    "value": f"person_{i}",
                    "label": f"{person_name} → {area_name} ({detail})",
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
        self._person_to_remove = None
        return self._save_people(updated_people)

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

                except (vol.Invalid, ValueError, TypeError) as err:
                    errors["base"] = handle_step_error(err)
                else:
                    return self._save_people(updated_people)

        base_schema = vol.Schema(
            {
                vol.Required(CONF_PERSON_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="person")
                ),
                vol.Optional(CONF_PERSON_SLEEP_SENSORS): EntitySelector(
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
        return self.async_show_form(
            step_id="person_config",
            data_schema=self.add_suggested_values_to_schema(base_schema, suggested),
            errors=errors,
        )
