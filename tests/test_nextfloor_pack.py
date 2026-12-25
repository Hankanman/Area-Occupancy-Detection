"""The NextFloor sensor pack in ``extras/nextfloor``.

The limits below are NextFloor's ``nfpack`` format as we understand it from its
documentation; they are our own checks, not its validator.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
from types import ModuleType
from typing import Any

import pytest

EXTRAS = Path(__file__).parents[1] / "extras" / "nextfloor"
ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,39}$")
PALETTE = {
    "body",
    "fabric",
    "cushion",
    "wood",
    "white",
    "metal",
    "dark",
    "glass",
    "plant",
    "pot",
    "accent",
}
# What NextFloor draws at least, and the smallest its editor lets a user type.
MIN_FOOTPRINT = 0.05
# Room for the rounding of metres into fractions.
SLACK = 0.001


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "nextfloor_build_pack", EXTRAS / "build_pack.py"
    )
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATOR = _load_generator()
PACK: dict[str, Any] = json.loads(
    (EXTRAS / "aod.sensors.json").read_text(encoding="utf-8")
)
ITEMS = [pytest.param(item, id=item["id"]) for item in PACK["items"]]


def test_file_is_what_the_generator_writes() -> None:
    """Editing a model without rebuilding the file fails here."""
    assert (EXTRAS / "aod.sensors.json").read_text(
        encoding="utf-8"
    ) == GENERATOR.pack_text()


def test_pack_header() -> None:
    """The pack is one NextFloor accepts and won't mistake for its own."""
    assert PACK["format"] == "nfpack"
    assert PACK["version"] == 1
    assert PACK["id"] == "aod.sensors"
    assert ID.match(PACK["id"])
    assert not PACK["id"].startswith("nextfloor.")
    assert PACK["name"] == "Occupancy sensors"
    assert PACK["publisher"] == "Area Occupancy Detection"
    assert PACK["release"] == 2
    assert len(PACK["description"]) <= 400
    assert 1 <= len(PACK["items"]) <= 200
    assert len((EXTRAS / "aod.sensors.json").read_text(encoding="utf-8")) <= 1_000_000
    ids = [item["id"] for item in PACK["items"]]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("item", ITEMS)
def test_item_is_within_limits(item: dict[str, Any]) -> None:
    """Names, size, placing and part counts."""
    assert ID.match(item["id"])
    assert set(item["name"]) == {"en", "de"}
    assert all(1 <= len(name) <= 80 for name in item["name"].values())
    width, depth, height = item["size"]
    assert MIN_FOOTPRINT <= width <= 10
    assert MIN_FOOTPRINT <= depth <= 10
    assert 0.01 <= height <= 10
    assert item["mount"] in {"floor", "surface", "wall", "ceiling"}
    assert 0 <= item.get("wall_y", 1.0) <= 3
    assert 1 <= len(item["parts"]) <= 60
    assert 1 <= len(item["symbol"]) <= 40


@pytest.mark.parametrize("item", ITEMS)
def test_parts_are_valid_and_inside_the_item(item: dict[str, Any]) -> None:
    """Every part is a known shape inside the item's own box."""
    for part in item["parts"]:
        assert part["shape"] in {"box", "cyl", "sweep"}
        assert part["color"] in PALETTE
        for key in ("w", "d", "h"):
            assert 0.001 <= part[key] <= 1, (key, part)
        assert 0 <= part["y"] <= 1
        assert part["y"] + part["h"] <= 1 + SLACK, part
        # A turned part's extent isn't along the item's axes.
        if "rot" not in part:
            assert abs(part["x"]) + part["w"] / 2 <= 0.5 + SLACK, part
            assert abs(part["z"]) + part["d"] / 2 <= 0.5 + SLACK, part
        # NextFloor draws a cylinder lying along z inside out.
        assert part.get("axis") != "z", part
        if part["shape"] == "sweep":
            assert 2 <= len(part["stations"]) <= 48
            assert 1.5 <= part["exp"] <= 8
            assert 6 <= part["n"] <= 32
            for z, bottom, top, width in part["stations"]:
                assert -0.5 <= z <= 0.5
                assert 0 <= bottom < top <= 1
                assert 0.001 <= width <= 1


@pytest.mark.parametrize("item", ITEMS)
def test_symbol_is_within_limits(item: dict[str, Any]) -> None:
    """The plan symbol uses only the three shapes, in range."""
    for shape in item["symbol"]:
        if shape["shape"] == "circle":
            assert 0.001 <= shape["r"] <= 1
            keys = ("x", "z")
        elif shape["shape"] == "rect":
            assert 0.001 <= shape["w"] <= 1
            assert 0.001 <= shape["d"] <= 1
            keys = ("x", "z")
        else:
            assert shape["shape"] == "line"
            keys = ("x1", "z1", "x2", "z2")
        assert all(-0.5 <= shape[key] <= 0.5 for key in keys), shape


@pytest.mark.parametrize("item", ITEMS)
def test_state_from_is_the_only_device_link(item: dict[str, Any]) -> None:
    """No model is electric, so none asks for a device before "State from".

    NextFloor's device field on an electric item leaves out binary sensors, so
    a proxy's connectivity can't be picked there. Only electric items light
    their glow parts, so there are none of those either.
    """
    assert "electric" not in item
    assert not any("glow" in part for part in item["parts"])
