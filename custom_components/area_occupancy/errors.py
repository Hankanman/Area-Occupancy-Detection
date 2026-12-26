"""Area Occupancy Detection's errors, in the reader's language.

Each has a message under ``exceptions`` in ``strings.json``. Home Assistant
shows it translated, and gives it in English as the error's text.
"""

from __future__ import annotations

from homeassistant.exceptions import (
    ConfigEntryNotReady,
    HomeAssistantError,
    ServiceValidationError,
)

from .const import DOMAIN


def failed(key: str, **placeholders: object) -> HomeAssistantError:
    """Something went wrong while doing what was asked."""
    return HomeAssistantError(
        translation_domain=DOMAIN,
        translation_key=key,
        translation_placeholders={k: str(v) for k, v in placeholders.items()},
    )


def invalid(key: str, **placeholders: object) -> ServiceValidationError:
    """What was asked can't be done: the caller has to ask differently."""
    return ServiceValidationError(
        translation_domain=DOMAIN,
        translation_key=key,
        translation_placeholders={k: str(v) for k, v in placeholders.items()},
    )


def not_ready(key: str, **placeholders: object) -> ConfigEntryNotReady:
    """The entry can't be set up now; Home Assistant tries again later."""
    return ConfigEntryNotReady(
        translation_domain=DOMAIN,
        translation_key=key,
        translation_placeholders={k: str(v) for k, v in placeholders.items()},
    )


def not_ready_after(err: BaseException) -> ConfigEntryNotReady:
    """Setting up failed on this error: its own message when it is one of ours."""
    if isinstance(err, HomeAssistantError) and err.translation_domain == DOMAIN:
        return not_ready(
            str(err.translation_key), **(err.translation_placeholders or {})
        )
    return not_ready("setup_failed", error=reason(err))


def reason(err: BaseException) -> str:
    """What an error says, or its type when it says nothing."""
    return str(err) or type(err).__name__
