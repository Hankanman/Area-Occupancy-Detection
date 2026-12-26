"""Tests for what the plan keeps of a floor's picture (#941)."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.area_occupancy.floor_plan.building import (
    clean_building,
    for_page,
    remove_room,
)
from custom_components.area_occupancy.floor_plan.image import (
    clean_image,
    image_extension,
    media_id,
    owned_file,
    with_pictures,
)

NAME = "plan-" + "0" * 32 + ".png"
CONTENT_ID = media_id("local", NAME)
IMAGE = {"media_content_id": CONTENT_ID, "x": 1.0, "z": 2.0, "scale": 0.01}


@pytest.mark.parametrize(
    ("data", "extension"),
    [
        (b"\x89PNG\r\n\x1a\n....", "png"),
        (b"\xff\xd8\xff\xe0....", "jpg"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "webp"),
        # A RIFF that isn't a picture, an SVG, a GIF, HTML and nothing.
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", None),
        (b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg">', None),
        (b"<svg onload=alert(1)>", None),
        (b"GIF89a....", None),
        (b"<!DOCTYPE html>", None),
        (b"", None),
    ],
)
def test_a_picture_is_judged_by_its_bytes(data: bytes, extension: str | None) -> None:
    assert image_extension(data) == extension


@pytest.mark.parametrize(
    ("content_id", "owned"),
    [
        (CONTENT_ID, ("local", NAME)),
        (media_id("recordings", NAME), ("recordings", NAME)),
        # A file someone else put in AOD's folder, one elsewhere, and a way out.
        (media_id("local", "my house.png"), None),
        (f"media-source://media_source/local/photos/{NAME}", None),
        (media_id("local", f"../{NAME}"), None),
        (media_id("local", NAME) + "/x", None),
        ("media-source://camera/camera.front", None),
    ],
)
def test_only_aods_own_uploads_are_its_to_delete(
    content_id: str, owned: tuple[str, str] | None
) -> None:
    assert owned_file(content_id) == owned


def test_a_picture_is_cleaned_without_inventing_a_place() -> None:
    assert clean_image(IMAGE) == {**IMAGE, "rotation": 0.0, "opacity": 0.5}
    turned = clean_image({**IMAGE, "rotation": -5, "opacity": 0.8, "hidden": True})
    assert turned is not None
    assert (turned["rotation"], turned["opacity"], turned["hidden"]) == (355, 0.8, True)
    assert "hidden" not in (clean_image({**IMAGE, "hidden": "yes"}) or {})
    for broken in (
        None,
        {**IMAGE, "media_content_id": "/local/plan.png"},
        {**IMAGE, "scale": 0},
        {**IMAGE, "scale": float("nan")},
        {**IMAGE, "x": True},
        {**IMAGE, "z": 1e9},
        {k: v for k, v in IMAGE.items() if k != "scale"},
    ):
        assert clean_image(broken) is None


def _building(image: Any) -> dict[str, Any]:
    room = {"id": "a", "name": "A", "points": [[0, 0], [1, 0], [1, 1]]}
    floor = {"id": "g", "rooms": [room], "plan_image": image}
    return clean_building({"floors": [floor]})


def test_a_floor_keeps_its_picture_and_drops_a_broken_one() -> None:
    assert _building(IMAGE)["floors"][0]["plan_image"]["x"] == 1.0
    assert "plan_image" not in _building({"x": 1})["floors"][0]
    # The last room going leaves the floor, so the picture can be traced again.
    removed = remove_room(_building(IMAGE), "a", set())
    assert removed is not None
    assert removed[0]["floors"][0]["plan_image"]["media_content_id"] == CONTENT_ID


def test_the_page_gets_a_picture_only_when_asked_for() -> None:
    building = _building(IMAGE)
    page = for_page(building)
    assert "plan_image" not in page["floors"][0]
    with_pictures(page, building)
    assert page["floors"][0]["plan_image"]["owned"] is True
    assert "owned" not in building["floors"][0]["plan_image"]


def test_a_number_too_big_for_a_float_drops_only_the_picture() -> None:
    for field in ("x", "z", "scale", "rotation", "opacity"):
        cleaned = _building({**IMAGE, field: 10**400})
        assert cleaned["floors"][0]["rooms"], field
