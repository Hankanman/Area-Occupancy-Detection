"""Tests for uploading, placing and removing a floor's picture (#941)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.neonplan import NEONPLAN_STORE_KEY
from custom_components.area_occupancy.panel import async_register_panel
from custom_components.area_occupancy.panel_floor_plan_image import FloorPlanImageView
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.setup import async_setup_component

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64
SQUARE = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
PLACE = {"x": "1.5", "z": "2", "scale": "0.01"}


@pytest.fixture
async def plan(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_client: Any,
    tmp_path: Path,
) -> tuple[Callable[..., Awaitable[dict[str, Any]]], Any, str, Path]:
    """A plan with one room, and ways to talk to it: (ws, http, floor, media)."""
    hass.config.config_dir = str(tmp_path)
    media = tmp_path / "media"
    hass.config.media_dirs = {"local": str(media)}
    assert await async_setup_component(hass, "websocket_api", {})
    assert await async_setup_component(hass, "http", {})
    hass.data[DOMAIN] = coordinator
    with (
        patch.object(hass.http, "register_view", Mock()),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    hass.http.register_view(FloorPlanImageView)
    client = await hass_ws_client(hass)

    async def call(command: str = "", **more: Any) -> dict[str, Any]:
        await client.send_json_auto_id(
            {"type": f"{DOMAIN}/floor_plan{command}", **more}
        )
        return await client.receive_json()

    area = ar.async_get(hass).async_create("Hallway").id
    assert (await call("/save_outline", area_id=area, points=SQUARE))["success"]
    floor = (await call())["result"]["building"]["floors"][0]["id"]
    return call, await hass_client(), floor, media


async def _upload(http: Any, floor: str, data: bytes, **query: str) -> tuple[int, Any]:
    reply = await http.post(
        f"/api/{DOMAIN}/floor_plan/image",
        params={"floor_id": floor, **PLACE, **query},
        data=data,
    )
    # A refusal of who's asking is plain text.
    body = await reply.json() if reply.status != 401 else None
    return reply.status, body


def _files(media: Path) -> list[str]:
    return sorted(p.name for p in media.rglob("*") if p.is_file())


async def test_a_picture_is_uploaded_placed_replaced_and_removed(plan: Any) -> None:
    call, http, floor, media = plan
    status, body = await _upload(http, floor, PNG)
    assert status == 200
    first = body["plan_image"]
    name = first["media_content_id"].rsplit("/", 1)[1]
    assert first["media_content_id"] == (
        f"media-source://media_source/local/area_occupancy/floor_plans/{name}"
    )
    assert (first["x"], first["z"], first["scale"]) == (1.5, 2.0, 0.01)
    assert (media / "area_occupancy/floor_plans" / name).read_bytes() == PNG

    def stored(reply: dict[str, Any]) -> Any:
        return reply["result"]["building"]["floors"][0].get("plan_image")

    assert stored(await call()) == {**first, "owned": True}

    reply = await call("/set_image", floor_id=floor, rotation=-4, opacity=0.3)
    assert reply["success"]
    reply = await call("/set_image", floor_id=floor, hidden=True, scale=0.02)
    assert reply["success"]
    assert stored(await call()) == {
        **first,
        "owned": True,
        "rotation": 356.0,
        "opacity": 0.3,
        "scale": 0.02,
        "hidden": True,
    }

    # Replacing keeps how faint it is, starts afresh otherwise, leaves no orphan.
    status, body = await _upload(http, floor, JPEG)
    second = body["plan_image"]
    assert second["media_content_id"].endswith(".jpg")
    assert (second["opacity"], second["rotation"]) == (0.3, 0.0)
    assert "hidden" not in second
    assert _files(media) == [second["media_content_id"].rsplit("/", 1)[1]]

    reply = await call("/remove_image", floor_id=floor)
    assert reply["result"] == {"deleted": True}
    assert _files(media) == []
    assert stored(await call()) is None
    for command in ("/remove_image", "/set_image"):
        assert (await call(command, floor_id=floor))["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    ("data", "query", "status"),
    [
        (b"<svg onload=alert(1)></svg>", {}, 415),
        (b"GIF89a", {}, 415),
        (b"", {}, 415),
        (PNG, {"scale": "0"}, 400),
        (PNG, {"x": "nan"}, 400),
        (PNG, {"floor_id": "no such floor"}, 404),
    ],
)
async def test_a_refused_upload_writes_nothing(
    plan: Any, data: bytes, query: dict[str, str], status: int
) -> None:
    _, http, floor, media = plan
    assert (await _upload(http, floor, data, **query))[0] == status
    assert _files(media) == []


async def test_an_upload_over_the_cap_is_refused(plan: Any) -> None:
    _, http, floor, media = plan
    with patch(
        "custom_components.area_occupancy.panel_floor_plan_image.MAX_IMAGE_BYTES", 32
    ):
        assert (await _upload(http, floor, PNG))[0] == 413
    assert _files(media) == []


async def test_only_admins_upload_and_see_pictures(
    plan: Any, hass_admin_user: Any
) -> None:
    call, http, floor, media = plan
    assert (await _upload(http, floor, PNG))[0] == 200
    hass_admin_user.groups = []
    reply = await call()
    assert "plan_image" not in reply["result"]["building"]["floors"][0]
    assert (await _upload(http, floor, PNG))[0] == 401
    for command in ("/remove_image", "/set_image"):
        reply = await call(command, floor_id=floor)
        assert reply["error"]["code"] == "unauthorized"
    assert len(_files(media)) == 1


async def test_nothing_is_written_outside_the_media_folder(
    plan: Any, tmp_path: Path
) -> None:
    _, http, floor, media = plan
    outside = tmp_path / "outside"
    outside.mkdir()
    media.mkdir()
    (media / "area_occupancy").symlink_to(outside)
    assert (await _upload(http, floor, PNG))[0] == 500
    assert list(outside.iterdir()) == []


async def test_another_media_dir_name_is_used_and_none_is_said(
    hass: HomeAssistant, plan: Any, tmp_path: Path
) -> None:
    _, http, floor, _ = plan
    hass.config.media_dirs = {"recordings": str(tmp_path / "rec")}
    status, body = await _upload(http, floor, PNG)
    assert status == 200
    assert body["plan_image"]["media_content_id"].startswith(
        "media-source://media_source/recordings/"
    )
    hass.config.media_dirs = {}
    assert (await _upload(http, floor, PNG))[0] == 409


async def test_a_file_aod_didnt_upload_is_never_deleted(
    hass: HomeAssistant, plan: Any, hass_storage: dict[str, Any]
) -> None:
    call, http, floor, media = plan
    assert (await _upload(http, floor, PNG))[0] == 200
    folder = media / "area_occupancy/floor_plans"
    (folder / "house.png").write_bytes(PNG)
    # A plan pointed at someone's own file, by hand.
    store = hass_storage["area_occupancy.floor_plan"]["data"]
    mine = next(f for f in store["floors"] if f["id"] == floor)["plan_image"]
    mine["media_content_id"] = mine["media_content_id"].rsplit("/", 1)[0] + "/house.png"
    reply = await call("/remove_image", floor_id=floor)
    assert reply["result"] == {"deleted": False}
    assert "house.png" in _files(media)


async def test_a_file_two_floors_use_stays_until_both_let_go(
    plan: Any, hass_storage: dict[str, Any]
) -> None:
    call, http, floor, media = plan
    assert (await _upload(http, floor, PNG))[0] == 200
    floors = hass_storage["area_occupancy.floor_plan"]["data"]["floors"]
    floors.append({**floors[0], "id": "copy", "rooms": []})
    reply = await call("/remove_image", floor_id=floor)
    assert reply["result"] == {"deleted": False}
    assert len(_files(media)) == 1
    reply = await call("/remove_image", floor_id="copy")
    assert reply["result"] == {"deleted": True}
    assert _files(media) == []


async def test_neonplans_plan_takes_no_pictures(plan: Any, tmp_path: Path) -> None:
    call, http, floor, media = plan
    path = tmp_path / ".storage" / NEONPLAN_STORE_KEY
    path.parent.mkdir(exist_ok=True)
    room = {"id": "r", "name": "R", "points": SQUARE}
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "data": {
                    "building": {
                        "version": 1,
                        "floors": [{"id": floor, "rooms": [room]}],
                    }
                },
            }
        )
    )
    assert (await _upload(http, floor, PNG))[0] == 409
    for command in ("/remove_image", "/set_image"):
        assert (await call(command, floor_id=floor))["error"]["code"] == "read_only"
    assert _files(media) == []
