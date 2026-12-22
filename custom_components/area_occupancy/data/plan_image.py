"""A picture of the real plan under a floor (#941): what the plan keeps of it.

The picture itself is a file in Home Assistant's local media library. A
floor's ``plan_image`` holds only its ``media_content_id`` and how it lies:

- ``x``, ``z``: where its top-left corner is, in the plan's metres;
- ``scale``: metres to one of its pixels;
- ``rotation``: degrees clockwise about that corner;
- ``opacity``: 0.05 to 1;
- ``hidden``: ``true``, or absent.

Nothing here touches disk or Home Assistant.
"""

from __future__ import annotations

import math
import re
from typing import Any, Final, cast

IMAGE_KEY: Final = "plan_image"
# Where AOD's pictures go, inside a media folder.
IMAGE_FOLDER: Final = "area_occupancy/floor_plans"
# The page shrinks a picture to 4096 px a side before sending it, which is a
# few MB at most. This is room to spare, and under HA's 16 MB request limit.
MAX_IMAGE_BYTES: Final = 10 * 1024 * 1024
# A pixel between 0.01 mm and 1 m of the home.
MIN_SCALE: Final = 1e-5
MAX_SCALE: Final = 1.0
MIN_OPACITY: Final = 0.05
DEFAULT_OPACITY: Final = 0.5
_LOCAL_PREFIX: Final = "media-source://media_source/"
# A file AOD uploaded: its folder and a random name of its own.
_OWNED: Final = re.compile(
    rf"{_LOCAL_PREFIX}([^/]+)/{IMAGE_FOLDER}/(plan-[0-9a-f]{{32}}\.(?:png|jpg|webp))"
)


def image_extension(data: bytes) -> str | None:
    """The extension for a PNG, JPEG or WebP, judged by its first bytes.

    None for anything else. SVG is refused this way: it can hold scripts.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def media_id(dir_id: str, name: str) -> str:
    """The media_content_id of a picture in a media folder."""
    return f"{_LOCAL_PREFIX}{dir_id}/{IMAGE_FOLDER}/{name}"


def owned_file(media_content_id: str) -> tuple[str, str] | None:
    """The media folder and file name of a picture AOD uploaded, else None."""
    found = _OWNED.fullmatch(media_content_id)
    return (found[1], found[2]) if found else None


def _number(value: object, low: float, high: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:  # an int past float's range
        return None
    if not (math.isfinite(number) and low <= number <= high):
        return None
    return number


def clean_image(raw: object) -> dict[str, Any] | None:
    """A floor's picture as AOD keeps it, or None when it can't be drawn."""
    if not isinstance(raw, dict):
        return None
    image = cast("dict[str, object]", raw)
    content_id = image.get("media_content_id")
    x = _number(image.get("x"), -1000, 1000)
    z = _number(image.get("z"), -1000, 1000)
    scale = _number(image.get("scale"), MIN_SCALE, MAX_SCALE)
    if not isinstance(content_id, str) or not content_id.startswith(_LOCAL_PREFIX):
        return None
    if x is None or z is None or scale is None:
        return None
    rotation = _number(image.get("rotation", 0), -math.inf, math.inf) or 0.0
    opacity = _number(image.get("opacity"), MIN_OPACITY, 1)
    cleaned: dict[str, Any] = {
        "media_content_id": content_id,
        "x": round(x, 3) + 0.0,
        "z": round(z, 3) + 0.0,
        # Far finer than a millimetre across any picture.
        "scale": round(scale, 9),
        "rotation": round(rotation % 360.0, 3) % 360.0,
        "opacity": DEFAULT_OPACITY if opacity is None else round(opacity, 2),
    }
    if image.get("hidden") is True:
        cleaned["hidden"] = True
    return cleaned


def find_floor(building: dict[str, Any], floor_id: str) -> dict[str, Any] | None:
    """The plan's floor with this id."""
    return next((f for f in building.get("floors", []) if f["id"] == floor_id), None)


def pictures_by_floor(building: dict[str, Any]) -> dict[str, Any]:
    """Each floor's picture, for the floors that have one."""
    return {
        floor["id"]: floor[IMAGE_KEY]
        for floor in building.get("floors", [])
        if IMAGE_KEY in floor
    }


def pictures_in(building: dict[str, Any]) -> set[str]:
    """Every picture a floor of the plan uses."""
    return {p["media_content_id"] for p in pictures_by_floor(building).values()}


def with_pictures(page: dict[str, Any], building: dict[str, Any]) -> None:
    """Add each floor's picture to the plan as the page gets it (admins).

    ``owned`` says whether removing it deletes the file.
    """
    for floor in page.get("floors", []):
        stored = find_floor(building, floor["id"])
        if stored is not None and IMAGE_KEY in stored:
            image = stored[IMAGE_KEY]
            owned = owned_file(image["media_content_id"]) is not None
            floor[IMAGE_KEY] = {**image, "owned": owned}
