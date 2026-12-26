"""The repairs Home Assistant can put right from its Repairs page."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.components.repairs import (
    ConfirmRepairFlow,
    RepairsFlow,
    RepairsFlowResult,
)
from homeassistant.helpers import issue_registry as ir

from .const import DOMAIN
from .integrations.bermuda.distance_repair import (
    DISTANCE_ISSUE,
    async_turn_on_distances,
)
from .utils import loaded_coordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


class DistanceSensorsFlow(RepairsFlow):
    """Turn on Bermuda's distance sensors, or ignore that they are off (#1146).

    Home Assistant offers no Ignore of its own for a repair it can put right.
    """

    async def async_step_init(
        self,
        user_input: dict[str, str] | None = None,  # pyright: ignore[reportUnusedParameter]
    ) -> RepairsFlowResult:
        """Ask which."""
        issue = ir.async_get(self.hass).async_get_issue(DOMAIN, DISTANCE_ISSUE)
        return self.async_show_menu(
            step_id="init",
            menu_options=["turn_on", "ignore"],
            description_placeholders=issue.translation_placeholders if issue else None,
        )

    async def async_step_turn_on(
        self,
        user_input: dict[str, str] | None = None,  # pyright: ignore[reportUnusedParameter]
    ) -> RepairsFlowResult:
        """Turn on whichever are still off by default."""
        if (coordinator := loaded_coordinator(self.hass)) is None:
            return self.async_abort(reason="not_loaded")
        _ = await async_turn_on_distances(self.hass, coordinator)
        return self.async_create_entry(data={})

    async def async_step_ignore(
        self,
        user_input: dict[str, str] | None = None,  # pyright: ignore[reportUnusedParameter]
    ) -> RepairsFlowResult:
        """Leave them off and say no more of it."""
        ir.async_ignore_issue(self.hass, DOMAIN, DISTANCE_ISSUE, True)
        return self.async_abort(reason="ignored")


async def async_create_fix_flow(
    hass: HomeAssistant,  # pyright: ignore[reportUnusedParameter]
    issue_id: str,
    data: dict[str, str | int | float | None] | None,  # pyright: ignore[reportUnusedParameter]
) -> RepairsFlow:
    """The flow that puts this repair right."""
    if issue_id == DISTANCE_ISSUE:
        return DistanceSensorsFlow()
    return ConfirmRepairFlow()
