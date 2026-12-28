"""Adding or reconfiguring one area from the integration's page."""

from __future__ import annotations

from typing import Any, cast, final, override

from homeassistant.config_entries import ConfigSubentryFlow, SubentryFlowResult

from ..config_helpers import iter_area_subentries
from ..const import CONF_AREA_ID
from .base import AREA_EDIT_SPOKES, BaseOccupancyFlow
from .descriptions import build_area_description_placeholders
from .preview import PreviewFlowMixin


@final
class AreaSubentryFlowHandler(PreviewFlowMixin, ConfigSubentryFlow, BaseOccupancyFlow):
    """Add or reconfigure one area as a config subentry.

    This is the native path: Home Assistant renders every area on the
    integration page with its own "Add", "Reconfigure" and "Delete", so the
    integration no longer hand-rolls an area list. The wizard and the
    hub-and-spoke edit steps are the same ones the options flow uses -- only
    where the result is written differs.
    """

    def __init__(self) -> None:
        """Initialize the subentry flow."""
        super().__init__()
        self._reset_wizard_state()

    def _preview_entry_id(self) -> str:
        return self._get_entry().entry_id

    @override
    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Every configured area, for duplicate and adjacency checks."""
        return [data for _, data in iter_area_subentries(self._get_entry())]

    # The subentry flow ends with a subentry result, the other flows with a
    # config flow result, and the shared base method is typed for the latter.
    async def _on_area_config_complete(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        self, config: dict[str, Any]
    ) -> SubentryFlowResult:
        """Write the area, mirroring adjacency onto its neighbours."""
        entry = self._get_entry()
        editing = self._area_being_edited
        section = self._area_edit_section
        sensor_group = self._sensor_group_being_edited
        # Writes the neighbours, and this area's row if it has one. A new area
        # is added by the create call below, which is what ends the flow.
        self._persist_area_subentry(entry, config, editing, create_missing=False)
        area_id = str(config.get(CONF_AREA_ID) or "")
        title = self._area_title(area_id)
        self._reset_wizard_state()

        if editing and section is not None:
            # A single-page spoke: save now, then go back to the menu so the
            # user can edit another page without the dialog closing. Saving
            # here means closing the dialog later (e.g. Android Back) loses
            # nothing.
            _ = self.hass.config_entries.async_update_subentry(
                entry, self._get_reconfigure_subentry(), data=config, title=title
            )
            if sensor_group is not None:
                self._area_being_edited = editing
                return cast(
                    "SubentryFlowResult",
                    cast("object", await self.async_step_area_sensors_menu()),
                )
            return await self.async_step_area_action()

        if editing:
            return self.async_update_and_abort(
                entry,
                self._get_reconfigure_subentry(),
                data=config,
                title=title,
            )
        return self.async_create_entry(title=title, data=config, unique_id=area_id)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add an area: the full linear wizard."""
        self._area_being_edited = None
        # The shared wizard steps are typed with the config flow's result,
        # but under this flow they return its own.
        return cast("SubentryFlowResult", cast("object", await self._start_wizard()))

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure an area: the hub menu of per-page spokes."""
        return await self.async_step_area_action()

    async def async_step_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """The hub menu itself.

        A menu's ``step_id`` must have a matching step handler, because the
        flow manager re-enters it when the user picks an option, so this is a
        real step rather than something ``async_step_reconfigure`` renders
        inline.
        """
        subentry = self._get_reconfigure_subentry()
        area_data = dict(subentry.data)
        area_id = area_data.get(CONF_AREA_ID)
        if not area_id:
            return self.async_abort(reason="area_required")

        self._area_being_edited = str(area_id)
        return self.async_show_menu(
            step_id="area_action",
            menu_options=[*AREA_EDIT_SPOKES, "edit_area", "finish_reconfigure"],
            description_placeholders=build_area_description_placeholders(
                area_data, str(area_id), self.hass
            ),
        )

    async def async_step_finish_reconfigure(
        self, _user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Close the hub. Each spoke has already saved its own page."""
        return self.async_abort(reason="reconfigure_successful")

    async def async_step_edit_area(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Walk every wizard page in order."""
        self._prepare_area_action_edit()
        return cast("SubentryFlowResult", cast("object", await self._start_wizard()))
