"""Models linked to an entity, read from another tool's plan (#1110).

Every plan here is made up.
"""

from __future__ import annotations

from typing import Any

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.floor_plan.registry import placements_view
from custom_components.area_occupancy.integrations.external_plan import (
    NEONPLAN,
    NEXTFLOOR,
    parse_plan,
)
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


def shown(hass: HomeAssistant, *models: dict[str, Any]) -> list[dict[str, Any]]:
    """What the page is told of a ground floor holding these models."""
    building = parse_plan(store({"furniture": list(models)}), NEXTFLOOR).building
    assert building is not None
    return placements_view(hass, building, source="nextfloor")


def add(
    hass: HomeAssistant,
    domain: str,
    name: str,
    cls: str | None = None,
    device_id: str | None = None,
) -> str:
    """Register an entity, and say its id."""
    return (
        er.async_get(hass)
        .async_get_or_create(
            domain,
            "demo",
            name,
            suggested_object_id=name,
            original_device_class=cls,
            device_id=device_id,
        )
        .entity_id
    )


def device(hass: HomeAssistant, name: str) -> str:
    """Register a device, and say its id."""
    entry = MockConfigEntry(domain="demo")
    entry.add_to_hass(hass)
    return (
        dr.async_get(hass)
        .async_get_or_create(
            config_entry_id=entry.entry_id, identifiers={("demo", name)}
        )
        .id
    )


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
            "from_model": 1,
            "own_pack": False,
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


def test_a_placement_wins_and_the_first_model_does(hass: HomeAssistant) -> None:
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
    building = parse_plan(store(ground, upper), NEXTFLOOR).building
    assert building is not None
    view = placements_view(hass, building, source="nextfloor")
    assert [(p["entity_id"], p["x"]) for p in view] == [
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
    wanted = [
        add(hass, "binary_sensor", "hall", "motion"),
        add(hass, "sensor", "lux", "illuminance"),
        add(hass, "media_player", "tv"),
        *(add(hass, "light", f"lamp{n}") for n in range(30)),
    ]
    crowd = [
        add(hass, "sensor", "fridge_power", "power"),
        add(hass, "switch", "washer"),
        add(hass, "binary_sensor", "charger", "plug"),
        "binary_sensor.gone",
        "vacuum.robot",
    ]
    view = shown(hass, *(model(entity) for entity in [*wanted, *crowd]))
    assert [p["entity_id"] for p in view] == wanted
    assert view[0]["rotation"] == 90.0
    assert view[0]["fov_default"]


@pytest.mark.parametrize(
    ("item", "size", "field", "domain", "cls", "heading"),
    [
        ("motion_wall", (0.1, 0.075), "state_entity", "binary_sensor", "motion", 90.0),
        (
            "motion_corner",
            (0.11, 0.085),
            "state_entity",
            "binary_sensor",
            "motion",
            90.0,
        ),
        (
            "motion_ceiling",
            (0.12, 0.12),
            "state_entity",
            "binary_sensor",
            "motion",
            None,
        ),
        (
            "presence_wall",
            (0.11, 0.05),
            "state_entity",
            "binary_sensor",
            "occupancy",
            90.0,
        ),
        (
            "presence_shelf",
            (0.1, 0.08),
            "state_entity",
            "binary_sensor",
            "occupancy",
            90.0,
        ),
        ("contact", (0.09, 0.05), "state_entity", "binary_sensor", "door", 90.0),
        (
            "pressure_bed",
            (0.9, 0.4),
            "state_entity",
            "binary_sensor",
            "occupancy",
            None,
        ),
        (
            "pressure_seat",
            (0.38, 0.42),
            "state_entity",
            "binary_sensor",
            "occupancy",
            None,
        ),
        ("vibration", (0.09, 0.09), "state_entity", "binary_sensor", "vibration", 90.0),
        (
            "temperature_humidity",
            (0.09, 0.05),
            "temp_entity",
            "sensor",
            "temperature",
            90.0,
        ),
        ("light_level", (0.09, 0.055), "state_entity", "sensor", "illuminance", 90.0),
        (
            "ble_proxy_plug",
            (0.09, 0.07),
            "state_entity",
            "binary_sensor",
            "connectivity",
            90.0,
        ),
        ("ble_proxy_shelf", (0.11, 0.07), "entity", "switch", None, 90.0),
        ("hub", (0.14, 0.134), "state_entity", "binary_sensor", "connectivity", 90.0),
    ],
)
def test_aods_own_pack(
    hass: HomeAssistant,
    item: str,
    size: tuple[float, float],
    field: str,
    domain: str,
    cls: str | None,
    heading: float | None,
) -> None:
    """Every item of the pack (#1111), linked as its README says."""
    entity_id = add(hass, domain, item, cls)
    linked = model(None, type=f"pack:aod.sensors:{item}", w=size[0], d=size[1])
    (placed,) = shown(hass, {**linked, field: entity_id})
    assert (placed["entity_id"], placed["rotation"]) == (entity_id, heading)


@pytest.mark.parametrize("item", ["bed", "sofa"])
def test_occupied_furniture(hass: HomeAssistant, item: str) -> None:
    """A bed's or a sofa's sensors show, and its turn aims nothing."""
    left = add(hass, "binary_sensor", "left", "occupancy")
    right = add(hass, "binary_sensor", "right", "occupancy")
    view = shown(
        hass,
        model(None, type=item, w=1.8, d=2.0, state_entity=left, state_entity2=right),
    )
    assert {p["entity_id"] for p in view} == {left, right}
    assert [p["rotation"] for p in view] == [None, None]


def test_an_appliances_thermometers_are_not_the_rooms(hass: HomeAssistant) -> None:
    """A fridge, a freezer or a printer warms or cools only itself."""
    fridge = add(hass, "sensor", "fridge", "temperature")
    freezer = add(hass, "sensor", "freezer", "temperature")
    big = model(None, w=0.6, d=0.65, temp_entity=fridge, temp_entity2=freezer)
    assert shown(hass, big) == []
    # Never the second, however small the model.
    assert shown(hass, model(None, temp_entity2=freezer)) == []


@pytest.mark.parametrize(
    ("best", "other"),
    [
        (("binary_sensor", "motion"), ("sensor", "temperature")),
        (("binary_sensor", "presence"), ("binary_sensor", "door")),
        (("binary_sensor", "window"), ("sensor", "temperature")),
        (("sensor", "temperature"), ("binary_sensor", "vibration")),
    ],
)
def test_one_per_device(
    hass: HomeAssistant, best: tuple[str, str], other: tuple[str, str]
) -> None:
    """A multisensor is one pin: the most telling of its links."""
    both = device(hass, "multi")
    first = add(hass, best[0], "best", best[1], both)
    second = add(hass, other[0], "other", other[1], both)
    for fields in (
        {"state_entity": first, "temp_entity": second},
        {"state_entity": second, "temp_entity": first},
    ):
        view = shown(hass, model(None, **fields))
        assert [p["entity_id"] for p in view] == [first]


def test_a_camera_stays_a_camera(hass: HomeAssistant) -> None:
    """Its own motion sensor doesn't take its place, and its coverage with it."""
    doorbell = device(hass, "doorbell")
    camera = add(hass, "camera", "view", device_id=doorbell)
    motion = add(hass, "binary_sensor", "pir", "motion", doorbell)
    view = shown(hass, model(camera, state_entity=motion))
    assert [(p["entity_id"], p["kind"]) for p in view] == [(camera, "camera")]


def test_two_devices_on_one_model(hass: HomeAssistant) -> None:
    """Both show on its spot, the sensor last so it is on top."""
    light = add(hass, "light", "lamp", device_id=device(hass, "lamp"))
    motion = add(hass, "binary_sensor", "pir", "motion", device(hass, "pir"))
    view = shown(hass, model(light, state_entity=motion))
    assert [p["entity_id"] for p in view] == [light, motion]


def test_what_one_model_drops_another_may_show(hass: HomeAssistant) -> None:
    """A link passed over leaves the entity for its own model."""
    both = device(hass, "multi")
    motion = add(hass, "binary_sensor", "pir", "motion", both)
    degrees = add(hass, "sensor", "temp", "temperature", both)
    view = shown(
        hass,
        model(None, state_entity=motion, temp_entity=degrees),
        model(None, temp_entity=degrees, x=5),
    )
    assert [(p["entity_id"], p["x"]) for p in view] == [(motion, 1.0), (degrees, 5.0)]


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
    assert [(p["device_id"], p["kind"]) for p in view] == [
        (device.id, "bluetooth_proxy")
    ]
