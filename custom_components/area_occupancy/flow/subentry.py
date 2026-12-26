"""Adding or reconfiguring one area from the integration's page."""

from __future__ import annotations

from typing import Any, cast

from homeassistant.config_entries import ConfigSubentryFlow, SubentryFlowResult
from homeassistant.core import HomeAssistant, callback

from ..config_helpers import iter_area_subentries
from ..const import CONF_AREA_ID
from . import preview
from .base import AREA_EDIT_SPOKES, BaseOccupancyFlow
from .descriptions import build_area_description_placeholders


class AreaSubentryFlowHandler(ConfigSubentryFlow, BaseOccupancyFlow):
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
        self._area_being_edited: str | None = None
        self._area_to_remove: str | None = None
        self._area_config_draft: dict[str, Any] = {}
        self._area_edit_section: str | None = None
        self._sensor_group_being_edited: str | None = None

    @staticmethod
    async def async_setup_preview(hass: HomeAssistant) -> None:
        """Register the preview websocket command on first use.

        Home Assistant calls this once per flow *class* that shows a form
        with a preview, so the subentry flow needs its own copy: without it
        the forms below advertise a preview the frontend then cannot
        subscribe to, and the preview panel reads "Unknown command" unless
        the options flow happened to register it earlier in the same run.
        """
        await preview.async_setup_preview(hass)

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
        # Neighbours are written here; this area's own row is written by the
        # create/update call below, which is what ends the flow.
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

    def _preview_component(self) -> str | None:
        """Show the live estimate on this flow's forms too.

        Reconfiguring an existing area is the main edit path now, so it gets
        the same preview the options flow has. A brand-new area has nothing
        loaded to preview, and the handler reports that itself.
        """
        return preview.PREVIEW_COMPONENT

    def _publish_preview_context(self) -> None:
        """Hand the draft to the preview handler under this flow's id."""
        flow_id = getattr(self, "flow_id", None)
        if not flow_id or not self.hass:
            return
        preview.register_preview_context(
            self.hass,
            flow_id,
            self._get_entry().entry_id,
            self._area_config_draft.get(CONF_AREA_ID) or self._area_being_edited,
            self._area_config_draft,
        )

    @callback
    def async_remove(self) -> None:
        """Drop the preview context when the flow ends."""
        flow_id = getattr(self, "flow_id", None)
        if flow_id and self.hass:
            preview.unregister_preview_context(self.hass, flow_id)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add an area: the full linear wizard."""
        self._area_being_edited = None
        self._init_area_wizard()
        # The shared wizard steps are typed with the config flow's result,
        # but under this flow they return its own.
        return cast(
            "SubentryFlowResult", cast("object", await self.async_step_area_basics())
        )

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
        self._init_area_wizard()
        return cast(
            "SubentryFlowResult", cast("object", await self.async_step_area_basics())
        )
