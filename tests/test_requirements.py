"""The manifest lists every package AOD imports that Home Assistant may lack (#1191)."""

import ast
from importlib import metadata
import json
from pathlib import Path
import re
import sys

from homeassistant.components import recorder

INTEGRATION = Path(__file__).parents[1] / "custom_components" / "area_occupancy"


def _names(requirements: list[str]) -> set[str]:
    """The package names in a list of requirements, as they are imported."""
    return {
        re.split(r"[^A-Za-z0-9_.-]", requirement)[0].lower().replace("-", "_")
        for requirement in requirements
    }


def _requirements(manifest: Path) -> set[str]:
    return _names(json.loads(manifest.read_text())["requirements"])


def _optional(tree: ast.Module) -> set[ast.AST]:
    """The imports a module can do without: tried, with ``ImportError`` caught."""
    return {
        node
        for attempt in ast.walk(tree)
        if isinstance(attempt, ast.Try)
        and any(
            isinstance(handler.type, ast.Name) and handler.type.id == "ImportError"
            for handler in attempt.handlers
        )
        for statement in attempt.body
        for node in ast.walk(statement)
    }


def _imported() -> set[str]:
    """The top-level packages AOD's modules can't do without, its own aside."""
    found: set[str] = set()
    for path in INTEGRATION.rglob("*.py"):
        tree = ast.parse(path.read_text())
        optional = _optional(tree)
        for node in ast.walk(tree):
            if node in optional:
                continue
            if isinstance(node, ast.Import):
                found |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                found.add(node.module.split(".")[0])
    return found


def test_every_imported_package_is_a_requirement() -> None:
    """What neither Python, Home Assistant nor the recorder brings is listed."""
    provided = (
        set(sys.stdlib_module_names)
        | {"homeassistant"}
        | _names(metadata.requires("homeassistant") or [])
        | _requirements(Path(recorder.__file__).parent / "manifest.json")
    )
    missing = _imported() - provided
    assert missing == _requirements(INTEGRATION / "manifest.json")
