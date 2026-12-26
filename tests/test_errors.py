"""Every error has a message, in every language, with the values it needs."""

from __future__ import annotations

import ast
from collections.abc import Iterator
import json
from pathlib import Path
from string import Formatter

import pytest

from custom_components.area_occupancy.errors import failed, not_ready_after, reason
from custom_components.area_occupancy.floor_plan.api import UnknownFloor
from homeassistant.exceptions import HomeAssistantError

COMPONENT = Path(__file__).parent.parent / "custom_components" / "area_occupancy"
LANGUAGES = ("de", "en", "fr", "nl", "tr")

#: Home Assistant's errors: a text given to one of these can't be translated.
PLAIN = {
    "ConfigEntryError",
    "ConfigEntryNotReady",
    "HomeAssistantError",
    "PlatformNotReady",
    "ServiceValidationError",
    "UpdateFailed",
}


def _messages(path: str) -> dict[str, str]:
    data = json.loads((COMPONENT / path).read_text(encoding="utf-8"))
    return {key: item["message"] for key, item in data["exceptions"].items()}


def _values(message: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(message) if name}


def _nodes() -> Iterator[tuple[str, ast.AST]]:
    for path in COMPONENT.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            line = getattr(node, "lineno", 0)
            yield f"{path.relative_to(COMPONENT)}:{line}", node


def _name(node: ast.AST | None) -> str:
    """The last part of a name: ``HomeAssistantError`` of ``ha.HomeAssistantError``."""
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _calls() -> Iterator[tuple[str, str, ast.Call]]:
    for where, node in _nodes():
        if isinstance(node, ast.Call) and (name := _name(node.func)):
            yield where, name, node


def _raised() -> Iterator[tuple[str, str, set[str]]]:
    """Where, the key and the values of each error made in the code."""
    for where, name, call in _calls():
        if where.startswith("errors.py:") and not (
            call.args and isinstance(call.args[0], ast.Constant)
        ):
            continue  # a helper passing on the key it was given
        values = {str(keyword.arg) for keyword in call.keywords}
        if name in ("failed", "invalid", "not_ready"):
            key = call.args[0]
            assert isinstance(key, ast.Constant), f"{where}: write the key out"
            yield where, str(key.value), values
        elif name == "TagError":
            key = call.args[1]
            assert isinstance(key, ast.Constant), f"{where}: write the key out"
            yield where, f"tag_{key.value}", values


def test_every_error_has_its_message() -> None:
    messages = _messages("strings.json")
    raised = list(_raised())
    assert len(raised) > 30
    for where, key, values in raised:
        assert key in messages, f"{where}: no message for {key}"
        assert values == _values(messages[key]), f"{where}: {key}"
    # UnknownFloor names its own.
    assert set(messages) - {key for _, key, _ in raised} == {"unknown_floor"}
    assert str(UnknownFloor("attic", "Ground")) == (
        "There is no floor attic on the plan. Its floors are: Ground"
    )


@pytest.mark.parametrize("language", LANGUAGES)
def test_each_language_uses_the_same_values(language: str) -> None:
    english = _messages("strings.json")
    for key, message in _messages(f"translations/{language}.json").items():
        assert _values(message) == _values(english[key]), key


def test_no_error_is_in_english_only() -> None:
    plain = [
        where
        for where, name, call in _calls()
        if name in PLAIN and not any(k.arg == "translation_key" for k in call.keywords)
    ]
    # ``raise HomeAssistantError`` without a call says nothing at all.
    bare = [
        where
        for where, node in _nodes()
        if isinstance(node, ast.Raise) and _name(node.exc) in PLAIN
    ]
    assert plain + bare == []


def test_the_reason_is_never_empty() -> None:
    assert reason(OSError("disk full")) == "disk full"
    assert reason(TimeoutError()) == "TimeoutError"
    assert reason(failed("no_areas")) == "No areas are configured"
    assert isinstance(failed("no_areas"), HomeAssistantError)


def test_our_own_error_keeps_its_message_when_setting_up_fails() -> None:
    assert str(not_ready_after(failed("no_areas"))) == "No areas are configured"
    assert str(not_ready_after(OSError("disk full"))) == "Setting up failed: disk full"
