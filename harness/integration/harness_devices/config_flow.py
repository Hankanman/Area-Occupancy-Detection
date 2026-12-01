"""Config flow: none to speak of; the harness writes the entry itself."""

from __future__ import annotations

from typing import Any

from homeassistant.config_entries import ConfigFlow, ConfigFlowResult

from . import DOMAIN


class HarnessDevicesFlow(ConfigFlow, domain=DOMAIN):
    """Home Assistant needs a flow for an integration with entries; this one refuses."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Refuse: the harness builds this entry from the profile."""
        return self.async_abort(reason="harness_only")
