# A script on its own, not part of a package.
# ruff: noqa: INP001
"""Build the "Occupancy sensors" furniture pack for NextFloor.

Run ``python3 extras/nextfloor/build_pack.py`` after changing a model, and
commit the JSON it writes next to this file.

The models are described here in metres and written as the fractions of the
item's size that NextFloor's ``nfpack`` format wants. ``x`` is measured from
the middle, ``z`` from the middle with the front at ``+z``, ``y`` from the
bottom.
"""

from __future__ import annotations

from itertools import pairwise
import json
from pathlib import Path
from typing import Any

PACK_FILE = Path(__file__).with_name("aod.sensors.json")

Size = tuple[float, float, float]
Part = dict[str, Any]


def _f(value: float) -> float:
    """A fraction, rounded so the file stays readable."""
    return round(value, 4) + 0.0


def box(
    x: float,
    z: float,
    y: float,
    w: float,
    d: float,
    h: float,
    color: str,
    **extra: Any,
) -> Part:
    """A box: centre ``x``/``z``, bottom ``y``, extent ``w``/``d``/``h``."""
    return {
        "shape": "box",
        "x": x,
        "z": z,
        "y": y,
        "w": w,
        "d": d,
        "h": h,
        "color": color,
        **extra,
    }


def post(
    x: float, z: float, y: float, dia: float, h: float, color: str, **extra: Any
) -> Part:
    """An upright cylinder."""
    return box(x, z, y, dia, dia, h, color, **extra) | {"shape": "cyl"}


def pill(
    z: float,
    y: float,
    w: float,
    d: float,
    h: float,
    color: str,
    *,
    exp: float = 4.0,
    **extra: Any,
) -> Part:
    """A rounded body: the same rounded cross-section from back to front."""
    return box(0.0, z, y, w, d, h, color, **extra) | {
        "shape": "sweep",
        "exp": exp,
        "n": 24,
        # [z, bottom, top, width]; made relative to the item in _scale
        "stations": [[z - d / 2, y, y + h, w], [z + d / 2, y, y + h, w]],
    }


def disc(
    x: float, z: float, y: float, dia: float, depth: float, color: str, **extra: Any
) -> Part:
    """A round face looking forward.

    A round sweep: NextFloor draws a cylinder lying along z inside out.
    """
    part = pill(z, y, dia, depth, dia, color, exp=2.0, **extra)
    part["x"] = x
    return part


def _scale(part: Part, size: Size) -> Part:
    """A part in metres as fractions of the item's size."""
    width, depth, height = size
    out = dict(part)
    for key, total in (("x", width), ("w", width), ("z", depth), ("d", depth)):
        out[key] = _f(out[key] / total)
    for key in ("y", "h"):
        out[key] = _f(out[key] / height)
    if "stations" in out:
        out["stations"] = [
            [_f(z / depth), _f(y0 / height), _f(y1 / height), _f(w / width)]
            for z, y0, y1, w in out["stations"]
        ]
    return out


def rect(x: float, z: float, w: float, d: float, *, fill: bool = False) -> Part:
    """A plan symbol rectangle (fractions of the footprint)."""
    return {"shape": "rect", "x": x, "z": z, "w": w, "d": d, "fill": fill}


def ring(x: float, z: float, r: float) -> Part:
    """A plan symbol circle; ``r`` is a fraction of the smaller side."""
    return {"shape": "circle", "x": x, "z": z, "r": r}


def path(*points: tuple[float, float]) -> list[Part]:
    """Plan symbol lines through the points."""
    return [
        {"shape": "line", "x1": x1, "z1": z1, "x2": x2, "z2": z2}
        for (x1, z1), (x2, z2) in pairwise(points)
    ]


def item(
    item_id: str,
    en: str,
    de: str,
    size: Size,
    parts: list[Part],
    symbol: list[Part],
    *,
    mount: str,
    wall_y: float | None = None,
    electric: bool = False,
) -> dict[str, Any]:
    """One furniture item."""
    out: dict[str, Any] = {
        "id": item_id,
        "name": {"de": de, "en": en},
        "size": list(size),
        "mount": mount,
    }
    if wall_y is not None:
        out["wall_y"] = wall_y
    if electric:
        out["electric"] = True
    out["parts"] = [_scale(part, size) for part in parts]
    out["symbol"] = symbol
    return out


# A view that widens towards the front, for the sensors that face one way.
_WEDGE = path((-0.5, 0.5), (0.0, -0.15), (0.5, 0.5))


def motion_wall() -> dict[str, Any]:
    """A passive infrared sensor with a curved lens under a status light."""
    return item(
        "motion_wall",
        "Motion sensor (wall)",
        "Bewegungsmelder (Wand)",
        (0.1, 0.075, 0.13),
        [
            pill(-0.0125, 0.0, 0.1, 0.05, 0.13, "white", edges=True),
            box(0.0, 0.015, 0.014, 0.08, 0.012, 0.062, "dark"),
            {
                **box(0.0, 0.018, 0.02, 0.07, 0.039, 0.05, "glass"),
                "shape": "cyl",
                "axis": "x",
            },
            box(0.0, 0.0135, 0.045, 0.072, 0.046, 0.002, "white"),
            disc(0.0, 0.0145, 0.096, 0.014, 0.006, "accent", edges="faint"),
        ],
        [rect(0.0, -0.325, 1.0, 0.35, fill=True), *_WEDGE],
        mount="wall",
        wall_y=2.15,
    )


def motion_corner() -> dict[str, Any]:
    """A sensor whose back is a right angle, to sit in the corner of a room."""
    width, depth = 0.11, 0.085
    back = -depth / 2
    body = {
        **box(0.0, -0.005, 0.0, width, 0.075, 0.13, "white", edges=True),
        "shape": "sweep",
        "exp": 8.0,
        "n": 24,
        # Twice as wide as it is deep from the back point: a 90 degree corner.
        "stations": [
            [back, 0.0, 0.13, 0.002],
            [back + width / 2, 0.0, 0.13, width],
            [0.0325, 0.0, 0.13, width],
        ],
    }
    return item(
        "motion_corner",
        "Motion sensor (corner)",
        "Bewegungsmelder (Ecke)",
        (width, depth, 0.13),
        [
            body,
            box(0.0, 0.0325, 0.014, 0.085, 0.006, 0.062, "dark"),
            {
                **box(0.0, 0.0305, 0.02, 0.075, 0.024, 0.05, "glass"),
                "shape": "cyl",
                "axis": "x",
            },
            box(0.0, 0.0327, 0.045, 0.077, 0.0196, 0.002, "white"),
            disc(0.0, 0.033, 0.096, 0.014, 0.006, "accent", edges="faint"),
        ],
        [
            *path((-0.5, 0.15), (0.0, -0.5), (0.5, 0.15)),
            *path((-0.5, 0.15), (-0.5, 0.25), (0.5, 0.25), (0.5, 0.15)),
            *path((-0.4, 0.5), (0.0, -0.05), (0.4, 0.5)),
        ],
        mount="wall",
        wall_y=2.15,
    )


def motion_ceiling() -> dict[str, Any]:
    """A round sensor with a domed lens, looking down."""
    return item(
        "motion_ceiling",
        "Motion sensor (ceiling)",
        "Bewegungsmelder (Decke)",
        (0.12, 0.12, 0.06),
        [
            post(0.0, 0.0, 0.04, 0.12, 0.02, "white", edges=True),
            post(0.0, 0.0, 0.03, 0.095, 0.01, "white", edges="faint"),
            post(0.0, 0.0, 0.026, 0.07, 0.004, "accent"),
            post(0.0, 0.0, 0.016, 0.062, 0.01, "glass", edges="faint"),
            post(0.0, 0.0, 0.007, 0.048, 0.009, "glass"),
            post(0.0, 0.0, 0.0, 0.028, 0.007, "glass", edges="faint"),
        ],
        [ring(0.0, 0.0, 0.5), ring(0.0, 0.0, 0.25)],
        mount="ceiling",
    )


def presence_wall() -> dict[str, Any]:
    """A flat square radar sensor: a dark window in a light frame."""
    return item(
        "presence_wall",
        "Presence sensor mmWave (wall)",
        "Präsenzmelder mmWave (Wand)",
        (0.11, 0.05, 0.11),
        [
            box(0.0, -0.015, 0.03, 0.05, 0.02, 0.05, "metal"),
            pill(0.005, 0.0, 0.11, 0.028, 0.11, "white", exp=6.0, edges=True),
            box(0.0, 0.021, 0.014, 0.082, 0.004, 0.082, "dark", edges="faint"),
            # Three bars that widen upwards: the radar sending.
            box(0.0, 0.024, 0.033, 0.02, 0.002, 0.007, "accent"),
            box(0.0, 0.024, 0.049, 0.038, 0.002, 0.007, "accent"),
            box(0.0, 0.024, 0.065, 0.056, 0.002, 0.007, "accent"),
        ],
        [
            rect(0.0, -0.35, 0.8, 0.3, fill=True),
            *path((-0.25, -0.05), (0.0, 0.05), (0.25, -0.05)),
            *path((-0.38, 0.15), (0.0, 0.3), (0.38, 0.15)),
            *path((-0.5, 0.35), (0.0, 0.5), (0.5, 0.35)),
        ],
        mount="wall",
        wall_y=1.5,
    )


def presence_shelf() -> dict[str, Any]:
    """A radar sensor on a stalk and foot, for a shelf or a sideboard."""
    return item(
        "presence_shelf",
        "Presence sensor mmWave (shelf)",
        "Präsenzmelder mmWave (Regal)",
        (0.1, 0.08, 0.12),
        [
            post(0.0, 0.0, 0.0, 0.075, 0.01, "white", edges=True),
            post(0.0, -0.005, 0.01, 0.014, 0.038, "metal"),
            pill(0.0, 0.045, 0.1, 0.035, 0.075, "white", exp=5.0, edges=True),
            box(0.0, 0.0185, 0.054, 0.082, 0.003, 0.057, "dark", edges="faint"),
            box(0.0, 0.0205, 0.064, 0.018, 0.001, 0.006, "accent"),
            box(0.0, 0.0205, 0.078, 0.036, 0.001, 0.006, "accent"),
            box(0.0, 0.0205, 0.092, 0.054, 0.001, 0.006, "accent"),
        ],
        [
            ring(0.0, -0.22, 0.26),
            *path((-0.3, 0.12), (0.0, 0.26), (0.3, 0.12)),
            *path((-0.5, 0.35), (0.0, 0.5), (0.5, 0.35)),
        ],
        mount="surface",
    )


def contact() -> dict[str, Any]:
    """The two parts of a door or window contact, with their marks facing."""
    return item(
        "contact",
        "Door and window contact",
        "Tür-/Fensterkontakt",
        (0.09, 0.05, 0.12),
        [
            box(-0.019, -0.002, 0.0, 0.048, 0.046, 0.12, "white", edges=True),
            box(0.0305, 0.0, 0.03, 0.029, 0.042, 0.075, "white", edges=True),
            box(0.001, 0.0205, 0.06, 0.008, 0.007, 0.016, "accent"),
            box(0.02, 0.0175, 0.06, 0.008, 0.007, 0.016, "accent"),
            disc(-0.019, 0.022, 0.095, 0.012, 0.004, "dark"),
        ],
        [
            rect(-0.21, 0.0, 0.54, 1.0, fill=True),
            rect(0.34, 0.0, 0.32, 0.8),
        ],
        mount="wall",
        wall_y=1.85,
    )


def proxy_plug() -> dict[str, Any]:
    """A Bluetooth proxy that sits in a wall socket."""
    return item(
        "ble_proxy_plug",
        "Bluetooth proxy (plug-in)",
        "Bluetooth-Proxy (Steckdose)",
        (0.09, 0.07, 0.09),
        [
            pill(-0.0275, 0.005, 0.08, 0.015, 0.08, "metal", exp=2.0),
            pill(0.005, 0.0, 0.09, 0.05, 0.09, "white", edges=True),
            # Rings around a light: it is listening.
            disc(0.0, 0.0303, 0.015, 0.06, 0.0026, "accent", edges="faint"),
            disc(0.0, 0.031, 0.022, 0.046, 0.004, "white"),
            disc(0.0, 0.0317, 0.03, 0.03, 0.0054, "accent", edges="faint"),
            disc(0.0, 0.0323, 0.037, 0.016, 0.0054, "white", glow=True),
        ],
        [
            rect(0.0, -0.2, 1.0, 0.6, fill=True),
            ring(0.0, 0.1, 0.16),
            ring(0.0, 0.1, 0.34),
        ],
        mount="wall",
        wall_y=0.3,
        electric=True,
    )


def proxy_shelf() -> dict[str, Any]:
    """A Bluetooth proxy board in a small case with a stub aerial."""
    return item(
        "ble_proxy_shelf",
        "Bluetooth proxy (shelf)",
        "Bluetooth-Proxy (Regal)",
        (0.11, 0.07, 0.12),
        [
            box(0.0, -0.002, 0.0, 0.11, 0.066, 0.032, "white", edges=True),
            post(0.037, -0.018, 0.032, 0.018, 0.012, "metal"),
            post(0.037, -0.018, 0.044, 0.011, 0.076, "dark", edges="faint"),
            box(-0.018, 0.005, 0.032, 0.045, 0.035, 0.003, "dark", edges="faint"),
            box(-0.025, 0.032, 0.012, 0.028, 0.002, 0.008, "accent", glow=True),
        ],
        [
            rect(0.0, 0.0, 1.0, 1.0),
            ring(0.34, -0.25, 0.13),
            ring(0.34, -0.25, 0.25),
        ],
        mount="surface",
        electric=True,
    )


def temperature_humidity() -> dict[str, Any]:
    """A square sensor with a reading window above its air slots."""
    slots = [
        box(0.0, 0.0175, y, 0.06, 0.002, 0.005, "dark") for y in (0.012, 0.024, 0.036)
    ]
    return item(
        "temperature_humidity",
        "Temperature and humidity sensor",
        "Temperatur- und Feuchtesensor",
        (0.09, 0.05, 0.1),
        [
            pill(-0.004, 0.0, 0.09, 0.042, 0.1, "white", exp=6.0, edges=True),
            box(0.0, 0.0175, 0.05, 0.066, 0.002, 0.038, "dark", edges="faint"),
            box(-0.012, 0.019, 0.059, 0.026, 0.001, 0.02, "accent"),
            box(0.018, 0.019, 0.059, 0.016, 0.001, 0.009, "accent"),
            *slots,
        ],
        [
            rect(0.0, 0.0, 1.0, 1.0),
            ring(0.0, 0.15, 0.22),
            *path((0.0, -0.4), (0.0, -0.07)),
        ],
        mount="wall",
        wall_y=1.4,
    )


def light_level() -> dict[str, Any]:
    """A round puck with a clear dome that takes in the light."""
    return item(
        "light_level",
        "Light level sensor",
        "Helligkeitssensor",
        (0.09, 0.055, 0.09),
        [
            disc(0.0, -0.0125, 0.0, 0.09, 0.03, "white", edges=True),
            disc(0.0, 0.004, 0.016, 0.058, 0.003, "accent"),
            disc(0.0, 0.01, 0.022, 0.046, 0.009, "glass", edges="faint"),
            disc(0.0, 0.0185, 0.029, 0.032, 0.008, "glass"),
            disc(0.0, 0.025, 0.037, 0.016, 0.005, "glass", edges="faint"),
        ],
        [
            rect(0.0, -0.25, 1.0, 0.5, fill=True),
            *path((0.0, 0.05), (0.0, 0.5)),
            *path((-0.2, 0.05), (-0.45, 0.4)),
            *path((0.2, 0.05), (0.45, 0.4)),
        ],
        mount="wall",
        wall_y=1.6,
    )


def bed_sensor() -> dict[str, Any]:
    """A long pressure mat with its cable box, lying across a bed."""
    cells = [
        box(x, 0.0, 0.012, 0.19, 0.3, 0.004, "cushion", edges=True)
        for x in (-0.3, -0.075, 0.15)
    ]
    return item(
        "pressure_bed",
        "Pressure sensor mat (bed)",
        "Drucksensormatte (Bett)",
        (0.9, 0.4, 0.035),
        [
            box(-0.06, 0.0, 0.0, 0.78, 0.4, 0.012, "fabric", edges=True),
            *cells,
            box(0.355, 0.0, 0.004, 0.05, 0.012, 0.008, "dark"),
            box(0.415, 0.0, 0.0, 0.07, 0.1, 0.033, "white", edges=True),
            box(0.415, 0.025, 0.033, 0.03, 0.02, 0.002, "accent"),
        ],
        [
            rect(-0.067, 0.0, 0.866, 1.0),
            rect(-0.333, 0.0, 0.21, 0.75, fill=True),
            rect(-0.083, 0.0, 0.21, 0.75, fill=True),
            rect(0.167, 0.0, 0.21, 0.75, fill=True),
            rect(0.461, 0.0, 0.078, 0.25, fill=True),
        ],
        # "wall" is how a pack item sits at a set height: on top of the bed.
        mount="wall",
        wall_y=0.58,
    )


def seat_sensor() -> dict[str, Any]:
    """A round pressure pad for a chair or a sofa seat, with a cable."""
    return item(
        "pressure_seat",
        "Pressure sensor pad (seat)",
        "Drucksensorkissen (Sitz)",
        (0.38, 0.42, 0.035),
        [
            post(0.0, 0.02, 0.0, 0.38, 0.018, "fabric", edges=True),
            post(0.0, 0.02, 0.018, 0.27, 0.008, "cushion", edges=True),
            post(0.0, 0.02, 0.026, 0.13, 0.004, "accent", edges="faint"),
            box(0.0, -0.18, 0.004, 0.016, 0.03, 0.008, "dark"),
            box(0.0, -0.195, 0.0, 0.07, 0.03, 0.035, "white", edges=True),
        ],
        [
            ring(0.0, 0.047, 0.5),
            ring(0.0, 0.047, 0.34),
            rect(0.0, -0.464, 0.19, 0.072, fill=True),
        ],
        mount="wall",
        wall_y=0.48,
    )


def vibration() -> dict[str, Any]:
    """A small block with ripples on top, stuck to what it listens to."""
    return item(
        "vibration",
        "Vibration sensor",
        "Vibrationssensor",
        (0.09, 0.09, 0.04),
        [
            box(0.0, 0.0, 0.0, 0.09, 0.09, 0.028, "white", edges=True),
            post(0.0, 0.0, 0.028, 0.076, 0.004, "accent", edges="faint"),
            post(0.0, 0.0, 0.028, 0.058, 0.006, "white"),
            post(0.0, 0.0, 0.028, 0.04, 0.008, "accent", edges="faint"),
            post(0.0, 0.0, 0.028, 0.022, 0.012, "white", edges="faint"),
        ],
        [
            rect(0.0, 0.0, 1.0, 1.0),
            *path(
                (-0.4, 0.0),
                (-0.25, -0.25),
                (-0.08, 0.25),
                (0.08, -0.25),
                (0.25, 0.25),
                (0.4, 0.0),
            ),
        ],
        mount="surface",
    )


def hub() -> dict[str, Any]:
    """A flat hub with two aerials and a row of status lights."""
    lights = [
        box(x, 0.066, 0.014, 0.012, 0.002, 0.009, "accent", glow=True)
        for x in (-0.03, 0.0, 0.03)
    ]
    aerials = [
        post(x, -0.052, 0.035, 0.013, 0.105, "dark", edges="faint")
        for x in (-0.058, 0.058)
    ]
    return item(
        "hub",
        "Smart home hub (Zigbee, Thread, Z-Wave)",
        "Smart-Home-Zentrale (Zigbee, Thread, Z-Wave)",
        (0.14, 0.134, 0.14),
        [
            box(0.0, 0.0, 0.0, 0.14, 0.13, 0.035, "white", edges=True),
            *aerials,
            # A small mesh of three nodes on the lid.
            post(-0.028, 0.02, 0.035, 0.022, 0.003, "accent"),
            post(0.028, 0.02, 0.035, 0.022, 0.003, "accent"),
            post(0.0, -0.022, 0.035, 0.022, 0.003, "accent"),
            box(0.0, 0.02, 0.035, 0.056, 0.005, 0.002, "dark"),
            box(-0.014, -0.001, 0.035, 0.005, 0.05, 0.002, "dark", rot=34.0),
            box(0.014, -0.001, 0.035, 0.005, 0.05, 0.002, "dark", rot=-34.0),
            *lights,
        ],
        [
            rect(0.0, 0.0, 1.0, 1.0),
            ring(-0.2, 0.15, 0.09),
            ring(0.2, 0.15, 0.09),
            ring(0.0, -0.18, 0.09),
            *path((-0.2, 0.15), (0.2, 0.15), (0.0, -0.18), (-0.2, 0.15)),
        ],
        mount="surface",
        electric=True,
    )


def build_pack() -> dict[str, Any]:
    """The whole pack."""
    return {
        "format": "nfpack",
        "version": 1,
        "id": "aod.sensors",
        "name": "Occupancy sensors",
        "publisher": "Area Occupancy Detection",
        "release": 1,
        "description": (
            "Motion, presence, contact, pressure, climate, light and vibration "
            "sensors, Bluetooth proxies and a hub, for placing on your plan."
        ),
        "items": [
            motion_wall(),
            motion_corner(),
            motion_ceiling(),
            presence_wall(),
            presence_shelf(),
            contact(),
            proxy_plug(),
            proxy_shelf(),
            temperature_humidity(),
            light_level(),
            bed_sensor(),
            seat_sensor(),
            vibration(),
            hub(),
        ],
    }


def pack_text() -> str:
    """The pack as the text of its file."""
    return json.dumps(build_pack(), ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    _ = PACK_FILE.write_text(pack_text(), encoding="utf-8")
