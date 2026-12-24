"""Models linked to an entity, read from another tool's plan (#1110).

Every plan here is made up.
"""

from __future__ import annotations

from typing import Any

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.data.external_plan import (
    NEONPLAN,
    NEXTFLOOR,
    parse_plan,
)
from custom_components.area_occupancy.panel_devices import placements_view
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er

SQUARE = [[0, 0], [8, 0], [8, 8], [0, 8]]


def model(entity: object, **fields: Any) -> dict[str, Any]:
    """A small wall sensor's model."""
    return {
        "id": "m",
        "type": "pack:demo:motion_wall",
        "x": 1,
        "z": 2,
        "w": 0.1,
        "d": 0.05,
        "h": 0.1,
        "rotation": 90,
        "entity": entity,
        **fields,
    }


def store(*floors: dict[str, Any]) -> dict[str, Any]:
    """A tool's file holding these floors over one with a room."""
    ground = {
        "id": "g",
        "elevation": 0,
        "rooms": [{"id": "r", "name": "Den", "area_id": "den", "points": SQUARE}],
    }
    given = list(floors) or [{}]
    building = {"version": 1, "floors": [{**ground, **given[0]}, *given[1:]]}
    return {"version": 1, "data": {"revision": 1, "building": building}}


def placements(raw: dict[str, Any], tool: Any = NEXTFLOOR) -> list[dict[str, Any]]:
    """The placements read from a file, floor by floor."""
    building = parse_plan(raw, tool).building
    assert building is not None
    return [p for floor in building["floors"] for p in floor["placements"]]


@pytest.mark.parametrize("tool", [NEXTFLOOR, NEONPLAN])
def test_linked_model_is_a_placement(tool: Any) -> None:
    """Position, own height and heading come from the model."""
    raw = store({"furniture": [model("binary_sensor.hall", mount_y=2.2)]})
    assert placements(raw, tool) == [
        {
            "entity_id": "binary_sensor.hall",
            "x": 1.0,
            "z": 2.0,
            "y": 2.2,
            "rotation": 90.0,
            "from_model": True,
        }
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"entity": None},
        {"entity": "none"},
        {"entity": ""},
        {"entity": 7},
        {"entity": ["light.a"]},
        {"entity": "not an id"},
        {"x": None},
        {"z": "left"},
        {"x": float("nan")},
    ],
)
def test_unreadable_models_are_skipped(fields: dict[str, Any]) -> None:
    """Only an explicit link at a real place counts, and nothing raises."""
    raw = store({"furniture": [{**model("light.a"), **fields}, "junk", None]})
    assert placements(raw) == []


@pytest.mark.parametrize("furniture", [None, "x", 4, {"a": 1}])
def test_odd_furniture_lists(furniture: object) -> None:
    """A furniture field that is no list reads as none."""
    assert placements(store({"furniture": furniture})) == []


@pytest.mark.parametrize(
    "fields",
    [
        {"w": 1.8, "d": 2.0, "type": "bed"},
        {"type": "pack:demo:presence_ceiling"},
        {"type": None},
        {"w": None},
        {"d": -1},
        {"rotation": "north"},
    ],
)
def test_no_heading(fields: dict[str, Any]) -> None:
    """Furniture's turn, and a ceiling disc's, aim nothing."""
    raw = store({"furniture": [{**model("binary_sensor.a"), **fields}]})
    assert placements(raw)[0]["rotation"] is None


@pytest.mark.parametrize("height", [None, -1, 99, "high", True])
def test_no_height(height: object) -> None:
    """Without a believable height of its own it is unknown."""
    raw = store({"furniture": [model("light.a", mount_y=height)]})
    assert placements(raw)[0]["y"] is None


def test_a_placement_wins_and_the_first_model_does() -> None:
    """One entity, one place: across floors too."""
    upper = {
        "id": "up",
        "elevation": 3,
        "rooms": [],
        "placements": [{"entity_id": "light.pinned", "x": 5, "z": 5}],
        "furniture": [model("light.two", x=7)],
    }
    ground = {
        "furniture": [
            model("light.pinned"),
            model("light.two", x=3),
            model("light.two", x=4),
        ]
    }
    read = placements(store(ground, upper))
    assert [(p["entity_id"], p["x"]) for p in read] == [
        ("light.two", 3.0),
        ("light.pinned", 5),
    ]


def test_models_on_a_layer_go_to_its_floor() -> None:
    """A layer without rooms hands its models down, raised to the floor."""
    layer = {
        "id": "extras",
        "elevation": 1,
        "layer": True,
        "ha_floor": "ground",
        "rooms": [],
        "furniture": [model("light.a", mount_y=0.5)],
    }
    read = placements(store({"ha_floor": "ground"}, layer))
    assert [(p["entity_id"], p["y"]) for p in read] == [("light.a", 1.5)]


def test_only_useful_links_are_shown(hass: HomeAssistant) -> None:
    """A home full of linked models shows its sensors, lights and players."""
    registry = er.async_get(hass)

    def add(domain: str, name: str, cls: str | None = None) -> str:
        return registry.async_get_or_create(
            domain,
            "demo",
            name,
            suggested_object_id=name,
            original_device_class=cls,
        ).entity_id

    shown = [
        add("binary_sensor", "hall", "motion"),
        add("sensor", "lux", "illuminance"),
        add("media_player", "tv"),
        *(add("light", f"lamp{n}") for n in range(30)),
    ]
    hidden = [
        add("sensor", "fridge_power", "power"),
        add("switch", "washer"),
        add("binary_sensor", "charger", "plug"),
        "binary_sensor.gone",
        "vacuum.robot",
    ]
    raw = store({"furniture": [model(entity) for entity in [*shown, *hidden]]})
    building = parse_plan(raw, NEXTFLOOR).building
    assert building is not None
    view = placements_view(hass, building, source="nextfloor")
    assert [p["entity_id"] for p in view] == shown
    assert view[0]["rotation"] == 90.0
    assert view[0]["fov_default"]


def test_a_pin_is_shown_whatever_it_is(hass: HomeAssistant) -> None:
    """The filter is for models only: a device placed is the user's word."""
    raw = store({"placements": [{"entity_id": "switch.washer", "x": 1, "z": 1}]})
    building = parse_plan(raw, NEXTFLOOR).building
    assert building is not None
    assert len(placements_view(hass, building, source="nextfloor")) == 1


def test_a_model_on_a_bluetooth_receiver_is_shown(hass: HomeAssistant) -> None:
    """Whatever the entity: positions are worked out from the receiver."""
    proxy = MockConfigEntry(domain="bluetooth")
    proxy.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=proxy.entry_id, identifiers={("bluetooth", "proxy")}
    )
    entity_id = (
        er.async_get(hass)
        .async_get_or_create("sensor", "demo", "uptime", device_id=device.id)
        .entity_id
    )
    raw = store({"furniture": [model(entity_id)]})
    building = parse_plan(raw, NEXTFLOOR).building
    assert building is not None
    view = placements_view(hass, building, source="nextfloor")
    assert [p["device_id"] for p in view] == [device.id]
