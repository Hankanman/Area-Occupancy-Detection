"""The area wizard's steps, shared by every settings flow."""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, override

import probatio as vol

from homeassistant.config_entries import ConfigFlowResult, ConfigSubentry
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.selector import SelectOptionDict

from ..config_helpers import (
    apply_purpose_based_decay_default,
    coverage_error,
    find_area_by_id,
    find_area_subentry_id,
    flatten_sectioned_input,
    iter_area_subentries,
    update_area_in_list,
    validate_area_config,
    validate_sensor_states,
)
from ..const import (
    CONF_ADJACENT_AREAS,
    CONF_AREA_ID,
    CONF_DECAY_ENABLED,
    CONF_DECAY_HALF_LIFE,
    CONF_EXCLUDE_FROM_ALL_AREAS,
    CONF_MIN_PRIOR_OVERRIDE,
    CONF_MOTION_PROB_GIVEN_FALSE,
    CONF_MOTION_PROB_GIVEN_TRUE,
    CONF_MOTION_SENSORS,
    CONF_MOTION_TIMEOUT,
    CONF_OPTION_PREFIX_AREA,
    CONF_PARTIAL_COVERAGE_SENSORS,
    CONF_PURPOSE,
    CONF_THRESHOLD,
    CONF_WEIGHT_MOTION,
    CONF_WHOLE_ROOM_SENSORS,
    DEFAULT_MOTION_PROB_GIVEN_FALSE,
    DEFAULT_MOTION_PROB_GIVEN_TRUE,
    SUBENTRY_TYPE_AREA,
)
from .descriptions import (
    area_display_name,
    build_area_description_placeholders,
    create_area_selector_schema,
    resolve_area_id_to_name,
)
from .schemas import (
    SENSOR_GROUPS,
    create_basics_step_schema,
    create_behavior_step_schema,
    create_motion_step_schema,
    create_sensors_step_schema,
    draft_to_suggested,
    nest_config_for_sections,
)

_LOGGER = logging.getLogger(__name__)


# Menu options of the ``area_action`` hub that open one wizard page as a
# standalone edit form (see ``BaseOccupancyFlow._start_section_edit``).
AREA_EDIT_SPOKES: tuple[str, ...] = (
    "edit_basics",
    "edit_motion",
    "edit_sensors",
    "edit_behavior",
)


def handle_step_error(err: Exception) -> str:
    """Handle step errors and convert to user-friendly error message.

    Args:
        err: Exception that occurred during step processing

    Returns:
        Error message string for display to user
    """
    if isinstance(err, (HomeAssistantError, vol.Invalid)):
        _LOGGER.error("Validation error: %s", err)
        return str(err)
    # ValueError, KeyError, TypeError
    _LOGGER.error("Unexpected error: %s", err)
    return "unknown"


if TYPE_CHECKING:
    from collections.abc import Callable

    from ..coordinator import AreaOccupancyConfigEntry

    class _FlowBase:
        """What the mixin below uses from Home Assistant's flow classes.

        The mixin is only ever combined with the config flow, the options flow
        or the subentry flow, which provide these. They are declared here, for
        the type checker only. The three flows have different result types, so
        the results are ``Any`` and the arguments aren't checked inside the
        mixin; Home Assistant's own signatures apply at run time. At run time
        this base is ``object``.
        """

        hass: HomeAssistant
        add_suggested_values_to_schema: Callable[..., vol.Schema]
        async_show_form: Callable[..., Any]
        async_show_menu: Callable[..., Any]

else:
    _FlowBase = object


@callback
def async_write_area_rows(
    hass: HomeAssistant, entry: AreaOccupancyConfigEntry, areas: list[dict[str, Any]]
) -> None:
    """Write each changed area's data back to its own subentry."""
    by_area_id = {
        data.get(CONF_AREA_ID): data for data in areas if data.get(CONF_AREA_ID)
    }
    for subentry_id, existing in iter_area_subentries(entry):
        new_data = by_area_id.get(existing.get(CONF_AREA_ID))
        if new_data is None or new_data == existing:
            continue
        _ = hass.config_entries.async_update_subentry(
            entry, entry.subentries[subentry_id], data=new_data
        )


class BaseOccupancyFlow(_FlowBase):
    """Base class for config and options flow.

    This class provides shared validation logic used by both the config flow
    and options flow. It ensures consistent validation across both flows.
    """

    # The area being added or edited, and how far that has got. Each flow
    # starts them off with ``_reset_wizard_state``.
    _area_being_edited: str | None
    _area_to_remove: str | None = None
    _area_config_draft: dict[str, Any]
    _area_edit_section: str | None
    _sensor_group_being_edited: str | None

    if TYPE_CHECKING:

        async def async_step_area_action(
            self, user_input: dict[str, Any] | None = None
        ) -> Any:
            """The hub menu, defined by the flows that use this mixin."""

    def _validate_duplicate_area_id(
        self,
        flattened_input: dict[str, Any],
        areas: list[dict[str, Any]],
        area_id_being_edited: str | None = None,
    ) -> dict[str, str]:
        """Validate that area ID is not a duplicate.

        Args:
            flattened_input: The flattened input configuration
            areas: List of existing area configurations
            area_id_being_edited: Optional area ID being edited (to exclude from duplicate check)

        Returns:
            Dictionary mapping field keys to error translation keys
        """
        errors: dict[str, str] = {}
        area_id = flattened_input.get(CONF_AREA_ID, "")
        if area_id:
            for area in areas:
                existing_area_id = area.get(CONF_AREA_ID)
                if existing_area_id == area_id and (
                    not area_id_being_edited or existing_area_id != area_id_being_edited
                ):
                    errors[CONF_AREA_ID] = "area_already_configured"
                    break
        return errors

    def _validate_config(
        self, data: dict[str, Any], hass: HomeAssistant | None = None
    ) -> dict[str, str]:
        """Validate a flat area configuration and return per-field errors.

        Every hass-free rule lives in ``config_helpers.validate_area_config``
        so other writers (entities, services) validate identically. This
        wrapper adds the one check that needs the registry: the selected
        Home Assistant area must exist.

        Args:
            data: Flat (un-sectioned) area configuration
            hass: Home Assistant instance (for validating the area id)

        Returns:
            Mapping of field key (or ``"base"``) to ``strings.json`` error key.
            Empty when validation passed.
        """
        errors = validate_area_config(data)
        area_id = data.get(CONF_AREA_ID, "")
        if area_id and hass and CONF_AREA_ID not in errors:
            try:
                resolve_area_id_to_name(hass, area_id)
            except ValueError:
                # At the top: no page that saves has the area's field (#1185).
                errors["base"] = "area_deleted"
        return errors

    def _prepare_area_action_edit(self) -> None:
        """Prepare state for editing an area."""
        self._area_to_remove = None

    def _prepare_area_action_remove(self) -> None:
        """Prepare state for removing an area."""
        area_id = self._area_being_edited
        self._area_to_remove = area_id
        self._area_being_edited = None

    def _prepare_area_action_cancel(self) -> None:
        """Prepare state for cancelling area action."""
        self._area_to_remove = None
        self._area_being_edited = None

    # ── Multi-step area config wizard ────────────────────────────────

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Get the list of areas for duplicate checking. Overridden by subclasses."""
        raise NotImplementedError

    async def _on_area_config_complete(
        self, config: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle completion of the area config wizard. Overridden by subclasses."""
        raise NotImplementedError

    def _build_adjacent_area_options(self) -> list[SelectOptionDict]:
        """Build the multi-select options for the adjacency field.

        Returns options for every area configured in this entry except the
        one currently being edited (you can't be adjacent to yourself).
        Labels resolve to the HA area registry name when possible, falling
        back to the raw area_id.
        """
        options: list[SelectOptionDict] = []
        seen: set[str] = set()
        editing_area_id = self._area_being_edited
        for area in self._get_wizard_areas():
            other_area_id = area.get(CONF_AREA_ID)
            # Defensive: malformed persisted data could leave a non-string
            # value here. Comparison still works but downstream
            # ``resolve_area_id_to_name`` and ``SelectOptionDict`` both
            # expect str — skip rather than crash later.
            if not isinstance(other_area_id, str) or not other_area_id:
                continue
            if other_area_id == editing_area_id or other_area_id in seen:
                continue
            seen.add(other_area_id)
            label = area_display_name(self.hass, other_area_id)
            options.append(SelectOptionDict(value=other_area_id, label=label))
        options.sort(key=lambda opt: opt["label"].lower())
        return options

    def _init_area_wizard(self) -> None:
        """Initialize the area config wizard draft (full linear wizard mode)."""
        self._area_edit_section = None
        self._sensor_group_being_edited = None
        if self._area_being_edited:
            areas = self._get_wizard_areas()
            area = find_area_by_id(areas, self._area_being_edited)
            self._area_config_draft = area.copy() if area else {}
        else:
            self._area_config_draft = {}

    async def _start_wizard(self) -> ConfigFlowResult:
        """Walk every wizard page, from the first."""
        self._init_area_wizard()
        return await self.async_step_area_basics()

    def _get_wizard_placeholders(self) -> dict[str, str]:
        """Get description placeholders showing the area being configured."""
        area_id = self._area_config_draft.get(CONF_AREA_ID, "")
        area_name = area_display_name(self.hass, area_id) if area_id else "New Area"
        return {"area_name": area_name}

    # ── Persisting an area ───────────────────────────────────────────

    def _persist_area_subentry(
        self,
        entry: AreaOccupancyConfigEntry,
        config: dict[str, Any],
        area_id_being_edited: str | None,
        *,
        create_missing: bool = True,
    ) -> None:
        """Create or update the area's subentry and mirror adjacency.

        Adjacency is mutual but edited per area, so saving one area rewrites
        its neighbours' rows too. The mirror runs over the flat list of every
        area's data -- the same pure transform the list format used -- and
        each changed row is written back to its own subentry.
        """
        areas = [data for _, data in iter_area_subentries(entry)]
        updated = update_area_in_list(areas, config, area_id_being_edited)
        async_write_area_rows(self.hass, entry, updated)
        target_area_id = config.get(CONF_AREA_ID)
        by_area_id = {data.get(CONF_AREA_ID): data for data in updated}

        if (
            create_missing
            and target_area_id
            and find_area_subentry_id(entry, target_area_id) is None
        ):
            self.hass.config_entries.async_add_subentry(
                entry,
                ConfigSubentry(
                    data=MappingProxyType(by_area_id[target_area_id]),
                    subentry_type=SUBENTRY_TYPE_AREA,
                    title=self._area_title(target_area_id),
                    unique_id=str(target_area_id),
                ),
            )

    def _area_title(self, area_id: str) -> str:
        """Human-readable subentry title for an area id."""
        return area_display_name(self.hass, area_id)

    def _reset_wizard_state(self) -> None:
        """Clear the per-edit wizard state after a save."""
        self._area_being_edited = None
        self._area_config_draft = {}
        self._area_edit_section = None
        self._sensor_group_being_edited = None

    # ── Live preview (options flow only) ─────────────────────────────

    def _preview_component(self) -> str | None:
        """Name of the frontend preview to show next to sensor/behaviour forms.

        ``None`` disables the preview. The options flow overrides this: a
        preview needs a loaded area to read live evidence from, which the
        initial config flow does not have yet.
        """
        return None

    def _publish_preview_context(self) -> None:
        """Expose the draft to the preview websocket handler (options flow)."""

    # ── Hub-and-spoke editing of an existing area ────────────────────
    #
    # The linear wizard is the right shape for *adding* an area. For
    # *editing* one, each wizard page is reachable directly from the
    # ``area_action`` menu as a spoke that saves on submit. The wizard step
    # handlers stay shared; ``_area_edit_section`` tells them to finish
    # instead of advancing.

    @property
    def _editing_single_section(self) -> bool:
        return self._area_edit_section is not None

    async def _start_section_edit(self, section: str) -> ConfigFlowResult:
        """Open one wizard page as a standalone edit form."""
        self._prepare_area_action_edit()
        self._init_area_wizard()
        self._area_edit_section = section
        if section == "basics":
            return await self.async_step_area_basics()
        if section == "motion":
            return await self.async_step_area_motion()
        return await self.async_step_area_behavior()

    async def _complete_section_edit(
        self, updates: dict[str, Any]
    ) -> tuple[dict[str, str], ConfigFlowResult | None]:
        """Merge a single-section edit into the draft, validate, and save.

        Returns ``(errors, result)``: on validation failure ``errors`` is
        non-empty and ``result`` is ``None`` so the caller can re-render its
        form; on success ``result`` is the completed flow result.
        """
        candidate = {**self._area_config_draft, **updates}
        apply_purpose_based_decay_default(candidate, candidate.get(CONF_PURPOSE))
        errors = self._validate_config(candidate, self.hass)
        if errors:
            return errors, None
        self._area_config_draft = candidate
        return {}, await self._on_area_config_complete(candidate)

    async def async_step_edit_basics(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: edit purpose and adjacency only."""
        return await self._start_section_edit("basics")

    async def async_step_edit_motion(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: edit motion sensors only."""
        return await self._start_section_edit("motion")

    async def async_step_edit_behavior(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: edit threshold, decay and wasp-in-box only."""
        return await self._start_section_edit("behavior")

    async def async_step_edit_sensors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke hub: pick which additional-sensor group to edit."""
        self._prepare_area_action_edit()
        return await self.async_step_area_sensors_menu()

    async def async_step_area_sensors_menu(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Menu of additional-sensor groups for the area being edited."""
        area_id = self._area_being_edited
        area_config = find_area_by_id(self._get_wizard_areas(), area_id or "")
        if not area_id or area_config is None:
            back: ConfigFlowResult = await self.async_step_area_action()
            return back
        menu: ConfigFlowResult = self.async_show_menu(
            step_id="area_sensors_menu",
            menu_options=[f"edit_sensors_{group}" for group in SENSOR_GROUPS]
            + ["cancel_sensors_menu"],
            description_placeholders=build_area_description_placeholders(
                area_config, area_id, self.hass
            ),
        )
        return menu

    async def _start_sensor_group_edit(self, group: str) -> ConfigFlowResult:
        """Open one additional-sensor group as a standalone edit form."""
        self._prepare_area_action_edit()
        self._init_area_wizard()
        self._area_edit_section = "sensors"
        self._sensor_group_being_edited = group
        return await self.async_step_area_sensors()

    async def async_step_edit_sensors_windows_and_doors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: doors, windows, locks and covers."""
        return await self._start_sensor_group_edit("windows_and_doors")

    async def async_step_edit_sensors_media(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: media players."""
        return await self._start_sensor_group_edit("media")

    async def async_step_edit_sensors_appliances(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: appliances."""
        return await self._start_sensor_group_edit("appliances")

    async def async_step_edit_sensors_environmental(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: environmental sensors."""
        return await self._start_sensor_group_edit("environmental")

    async def async_step_edit_sensors_power(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: power sensors."""
        return await self._start_sensor_group_edit("power")

    async def async_step_edit_sensors_wifi_clients(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: Wi-Fi client-count sensors."""
        return await self._start_sensor_group_edit("wifi_clients")

    async def async_step_edit_sensors_custom(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: custom sensor rows."""
        return await self._start_sensor_group_edit("custom")

    async def async_step_cancel_sensors_menu(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Back from the sensor-group menu to the area menu."""
        menu: ConfigFlowResult = await self.async_step_area_action()
        return menu

    async def async_step_area_basics(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 1: Area selection and purpose."""
        errors: dict[str, str] = {}

        if user_input is not None:
            # Read-only area selector doesn't submit a value when editing,
            # so fill it in from the draft
            if self._area_being_edited and CONF_AREA_ID not in user_input:
                user_input[CONF_AREA_ID] = self._area_config_draft.get(
                    CONF_AREA_ID, self._area_being_edited
                )
            area_id = user_input.get(CONF_AREA_ID, "")
            if not area_id:
                errors[CONF_AREA_ID] = "area_required"
            elif self.hass:
                try:
                    resolve_area_id_to_name(self.hass, area_id)
                except ValueError:
                    if self._area_being_edited:
                        errors["base"] = "area_deleted"
                    else:
                        errors[CONF_AREA_ID] = "area_not_found"

            if not errors:
                areas = self._get_wizard_areas()
                errors.update(
                    self._validate_duplicate_area_id(
                        user_input, areas, self._area_being_edited
                    )
                )

            if not errors:
                if self._editing_single_section:
                    errors, result = await self._complete_section_edit(user_input)
                    if result is not None:
                        return result
                else:
                    self._area_config_draft.update(user_input)
                    return await self.async_step_area_motion()

        adjacent_options = self._build_adjacent_area_options()
        schema_dict = create_basics_step_schema(
            is_editing=self._area_being_edited is not None,
            adjacent_options=adjacent_options,
            current=self._area_config_draft if self._area_being_edited else None,
        )
        base_schema = vol.Schema(schema_dict)

        # Apply suggested values from draft or user_input (for error re-display)
        suggested = (
            user_input
            if user_input is not None
            else draft_to_suggested(
                self._area_config_draft,
                {CONF_AREA_ID, CONF_PURPOSE, CONF_ADJACENT_AREAS},
            )
        )
        data_schema = self.add_suggested_values_to_schema(base_schema, suggested)

        # Build description placeholders
        if self._area_being_edited and self._area_config_draft.get(CONF_AREA_ID):
            area_name = area_display_name(
                self.hass, self._area_config_draft[CONF_AREA_ID]
            )
            placeholders = {"mode": "Editing", "area_name": area_name}
        else:
            placeholders = {"mode": "Adding", "area_name": "New Area"}

        form: ConfigFlowResult = self.async_show_form(
            step_id="area_basics",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=placeholders,
            last_step=self._editing_single_section,
        )
        return form

    async def async_step_area_motion(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 2: Motion sensor configuration."""
        errors: dict[str, str] = {}

        if user_input is not None:
            flattened = flatten_sectioned_input(user_input)

            if not flattened.get(CONF_MOTION_SENSORS):
                errors["base"] = "motion_required"

            prob_true = flattened.get(
                CONF_MOTION_PROB_GIVEN_TRUE, DEFAULT_MOTION_PROB_GIVEN_TRUE
            )
            prob_false = flattened.get(
                CONF_MOTION_PROB_GIVEN_FALSE, DEFAULT_MOTION_PROB_GIVEN_FALSE
            )
            if prob_true <= prob_false:
                errors["base"] = "prob_true_must_exceed_false"

            if (coverage := coverage_error(flattened)) == "coverage_not_motion":
                # On the list that is wrong: at the top it reads as if the
                # motion sensors were refused (#1057).
                motion = set(flattened.get(CONF_MOTION_SENSORS) or [])
                for key in (CONF_PARTIAL_COVERAGE_SENSORS, CONF_WHOLE_ROOM_SENSORS):
                    if set(flattened.get(key) or []) - motion:
                        errors[key] = coverage
            elif coverage:
                errors["base"] = coverage

            if not errors:
                if self._editing_single_section:
                    errors, result = await self._complete_section_edit(flattened)
                    if result is not None:
                        return result
                else:
                    self._area_config_draft.update(flattened)
                    return await self.async_step_area_sensors()

        schema_dict = create_motion_step_schema(self.hass)
        base_schema = vol.Schema(schema_dict)

        # Suggested values
        motion_keys = {
            CONF_MOTION_SENSORS,
            CONF_PARTIAL_COVERAGE_SENSORS,
            CONF_WHOLE_ROOM_SENSORS,
            CONF_WEIGHT_MOTION,
            CONF_MOTION_TIMEOUT,
            CONF_MOTION_PROB_GIVEN_TRUE,
            CONF_MOTION_PROB_GIVEN_FALSE,
        }
        suggested = (
            user_input
            if user_input is not None
            else draft_to_suggested(self._area_config_draft, motion_keys)
        )
        data_schema = self.add_suggested_values_to_schema(base_schema, suggested)

        self._publish_preview_context()
        form: ConfigFlowResult = self.async_show_form(
            step_id="area_motion",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=self._get_wizard_placeholders(),
            preview=self._preview_component(),
            last_step=self._editing_single_section,
        )
        return form

    async def async_step_area_sensors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 3: Additional sensor configuration (sections)."""
        errors: dict[str, str] = {}

        if user_input is not None:
            flattened = flatten_sectioned_input(user_input)

            # Validate here, while the fields are on screen: a sensor-state
            # error raised on a later step has no field to show against.
            errors.update(
                validate_sensor_states({**self._area_config_draft, **flattened})
            )

            if not errors:
                if self._editing_single_section:
                    errors, result = await self._complete_section_edit(flattened)
                    if result is not None:
                        return result
                else:
                    self._area_config_draft.update(flattened)
                    return await self.async_step_area_behavior()

        groups: tuple[str, ...] = (
            (self._sensor_group_being_edited,)
            if self._sensor_group_being_edited
            else SENSOR_GROUPS
        )
        schema_dict = create_sensors_step_schema(self.hass, groups=groups)
        base_schema = vol.Schema(schema_dict)

        # For edit mode with sections, need nested suggested values
        if user_input is not None:
            suggested = user_input
        else:
            nested = nest_config_for_sections(self._area_config_draft)
            suggested = {k: v for k, v in nested.items() if k in groups}
        data_schema = self.add_suggested_values_to_schema(base_schema, suggested)

        self._publish_preview_context()
        form: ConfigFlowResult = self.async_show_form(
            step_id="area_sensors",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=self._get_wizard_placeholders(),
            preview=self._preview_component(),
            last_step=self._editing_single_section,
        )
        return form

    async def async_step_area_behavior(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 4: Behavior parameters (threshold, decay, wasp)."""
        errors: dict[str, str] = {}

        if user_input is not None:
            flattened = flatten_sectioned_input(user_input)

            # Validate on a copy to avoid corrupting the draft on failure
            candidate = {**self._area_config_draft, **flattened}

            # Auto-set decay half-life based on purpose
            selected_purpose = candidate.get(CONF_PURPOSE)
            apply_purpose_based_decay_default(candidate, selected_purpose)

            # Run full validation on the complete candidate
            validation_errors = self._validate_config(candidate, self.hass)

            if not validation_errors:
                self._area_config_draft.update(candidate)
                return await self._on_area_config_complete(self._area_config_draft)

            errors.update(validation_errors)

        schema_dict = create_behavior_step_schema(self._area_config_draft)
        base_schema = vol.Schema(schema_dict)

        # Suggested values - top-level behavior + nested wasp section
        behavior_keys = {
            CONF_THRESHOLD,
            CONF_DECAY_ENABLED,
            CONF_DECAY_HALF_LIFE,
            CONF_MIN_PRIOR_OVERRIDE,
            CONF_EXCLUDE_FROM_ALL_AREAS,
        }
        if user_input is not None:
            suggested = user_input
        else:
            suggested = draft_to_suggested(self._area_config_draft, behavior_keys)
            # Build nested wasp section suggested values
            nested = nest_config_for_sections(self._area_config_draft)
            if "wasp_in_box" in nested:
                suggested["wasp_in_box"] = nested["wasp_in_box"]
        data_schema = self.add_suggested_values_to_schema(base_schema, suggested)

        self._publish_preview_context()
        form: ConfigFlowResult = self.async_show_form(
            step_id="area_behavior",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=self._get_wizard_placeholders(),
            preview=self._preview_component(),
            last_step=True,
        )
        return form


class AreaListSteps(BaseOccupancyFlow):
    """The list of areas and each one's menu: the config and options flows.

    An area's own (subentry) flow has no list; Home Assistant draws it.
    """

    _area_being_edited: str | None
    _area_to_remove: str | None = None

    #: Menu options a flow adds to an area's menu, before removing it.
    _area_menu_extras: tuple[str, ...] = ()

    async def _async_root_step(self) -> ConfigFlowResult:
        """The flow's top menu. Overridden by subclasses."""
        raise NotImplementedError

    def _show_areas(self, errors: dict[str, str]) -> ConfigFlowResult:
        """The areas there are, with what's wrong if anything is."""
        form: ConfigFlowResult = self.async_show_form(
            step_id="manage_areas",
            data_schema=create_area_selector_schema(
                self._get_wizard_areas(), hass=self.hass
            ),
            errors=errors,
        )
        return form

    async def async_step_manage_areas(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show list of areas to manage."""
        errors: dict[str, str] = {}

        if user_input is not None:
            selected_option = user_input.get("selected_option", "")
            if selected_option.startswith(CONF_OPTION_PREFIX_AREA):
                area_id = selected_option.removeprefix(CONF_OPTION_PREFIX_AREA)
                if find_area_by_id(self._get_wizard_areas(), area_id):
                    self._area_being_edited = area_id
                    return await self.async_step_area_action()
                errors["base"] = "area_not_found"

        return self._show_areas(errors)

    @override
    async def async_step_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle action selection for a specific area via menu."""
        area_id = self._area_being_edited
        if not area_id:
            return await self._async_root_step()

        area_config = find_area_by_id(self._get_wizard_areas(), area_id)
        if not area_config:
            return await self._async_root_step()

        menu: ConfigFlowResult = self.async_show_menu(
            step_id="area_action",
            menu_options=[
                *AREA_EDIT_SPOKES,
                "edit_area",
                *self._area_menu_extras,
                "remove_area_confirm",
                "cancel_area_action",
            ],
            description_placeholders=build_area_description_placeholders(
                area_config, area_id, self.hass
            ),
        )
        return menu

    async def async_step_edit_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Edit the selected area."""
        del user_input  # A menu choice: there is nothing to read.
        self._prepare_area_action_edit()
        return await self._start_wizard()

    async def async_step_remove_area_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate area removal."""
        del user_input  # A menu choice: there is nothing to read.
        self._prepare_area_action_remove()
        return await self.async_step_remove_area()

    async def async_step_cancel_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area action and return to main menu."""
        del user_input  # A menu choice: there is nothing to read.
        self._prepare_area_action_cancel()
        return await self._async_root_step()

    async def async_step_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm removal of an area via menu."""
        del user_input  # A menu choice: there is nothing to read.
        if not self._area_to_remove:
            return await self._async_root_step()

        menu: ConfigFlowResult = self.async_show_menu(
            step_id="remove_area",
            menu_options=["confirm_remove_area", "cancel_remove_area"],
        )
        return menu

    async def async_step_cancel_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area removal."""
        del user_input  # A menu choice: there is nothing to read.
        self._area_to_remove = None
        return await self._async_root_step()
