"""Tests for uploading, placing and removing a floor's picture (#941)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import errno
import json
from pathlib import Path
import threading
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.integrations.external_plan import NEONPLAN
from custom_components.area_occupancy.panel.floor_plan import plan_change
from custom_components.area_occupancy.panel.floor_plan_image import (
    FloorPlanImageView,
    _unlink,
    _write,
)
from custom_components.area_occupancy.panel.page import async_register_panel
from homeassistant.const import EVENT_HOMEASSISTANT_FINAL_WRITE
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import area_registry as ar, floor_registry as fr
from homeassistant.helpers.storage import Store
from homeassistant.setup import async_setup_component
from homeassistant.util.file import WriteError
from tests.test_data_external_plan import set_up

from .loaded import load, unload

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
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock()),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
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
        "custom_components.area_occupancy.panel.floor_plan_image.MAX_IMAGE_BYTES", 32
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


async def test_neonplans_plan_takes_no_pictures(
    hass: HomeAssistant, plan: Any, tmp_path: Path
) -> None:
    call, http, floor, media = plan
    set_up(hass)
    path = tmp_path / ".storage" / NEONPLAN.store_key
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


MODULE = "custom_components.area_occupancy.panel.floor_plan_image"


async def _fail_write(self: Any, data: Any) -> None:
    raise WriteError("disk full")


def _stored(hass_storage: dict[str, Any]) -> Any:
    return hass_storage["area_occupancy.floor_plan"]["data"]["floors"][0].get(
        "plan_image"
    )


async def test_a_plan_that_didnt_save_keeps_its_picture_file(
    plan: Any, hass_storage: dict[str, Any]
) -> None:
    call, http, floor, media = plan
    _, body = await _upload(http, floor, PNG)
    first = body["plan_image"]["media_content_id"]
    name = first.rsplit("/", 1)[1]
    # HA's Store logs a failed write and returns: nothing raises.
    with patch.object(Store, "_async_write_data", _fail_write):
        assert (await _upload(http, floor, JPEG))[0] == 500
        assert _files(media) == [name]
        for command in ("/remove_image", "/set_image"):
            reply = await call(
                command,
                floor_id=floor,
                **({"opacity": 0.3} if command == "/set_image" else {}),
            )
            assert reply["error"]["code"] == "save_failed"
    assert _files(media) == [name]
    assert _stored(hass_storage)["media_content_id"] == first


@pytest.mark.parametrize("wanted", ["upstairs", "aod-home"])
async def test_a_floor_with_no_room_takes_a_picture(
    hass: HomeAssistant, plan: Any, wanted: str
) -> None:
    call, http, _, media = plan
    if wanted == "upstairs":
        wanted = fr.async_get(hass).async_create("Upstairs", level=1).floor_id
    else:
        # The one room is on no floor: take it off first, so there's no home floor.
        room = (await call())["result"]["building"]["floors"][0]["rooms"][0]["id"]
        assert (await call("/delete_room", room_id=room))["success"]
    status, _ = await _upload(http, wanted, PNG)
    assert status == 200
    floors = (await call())["result"]["building"]["floors"]
    made = next(f for f in floors if f["id"] == wanted)
    assert made["rooms"] == []
    assert made["plan_image"]["owned"] is True
    # Taking the picture off leaves nothing to keep the floor for.
    assert (await call("/remove_image", floor_id=wanted))["result"]["deleted"]
    floors = (await call())["result"]["building"]["floors"]
    assert wanted not in [f["id"] for f in floors]
    assert _files(media) == []


async def test_the_public_document_has_no_picture(plan: Any) -> None:
    call, http, floor, _ = plan
    assert (await _upload(http, floor, PNG))[0] == 200
    document = (await call("/get"))["result"]
    text = json.dumps(document)
    assert "plan_image" not in text
    assert "media-source" not in text


async def test_a_half_written_picture_is_removed(plan: Any) -> None:
    _, http, floor, media = plan
    real = Path.open

    def opener(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real(self, mode, *args, **kwargs)
        if mode == "xb":
            write = handle.write

            def full(data: bytes) -> int:
                write(data[:10])
                raise OSError(errno.ENOSPC, "No space left on device")

            handle.write = full
        return handle

    with patch.object(Path, "open", opener):
        assert (await _upload(http, floor, PNG))[0] == 500
    assert _files(media) == []


async def test_a_client_that_goes_away_leaves_no_orphan(plan: Any) -> None:
    call, http, floor, media = plan
    started, release = threading.Event(), threading.Event()
    real = Path.mkdir

    def slow(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name == "floor_plans":
            started.set()
            release.wait(5)
        real(self, *args, **kwargs)

    with patch.object(Path, "mkdir", slow):
        task = asyncio.create_task(_upload(http, floor, PNG))
        async with asyncio.timeout(5):
            while not started.is_set():
                await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.2)
        release.set()
        await asyncio.sleep(0.5)
    image = (await call())["result"]["building"]["floors"][0].get("plan_image")
    # Whichever way it ends, file and plan agree.
    assert _files(media) == (
        [image["media_content_id"].rsplit("/", 1)[1]] if image else []
    )


async def test_values_are_refused_or_taken_as_they_are_meant(plan: Any) -> None:
    call, http, floor, _ = plan
    assert (await _upload(http, floor, PNG))[0] == 200
    reply = await call("/set_image", floor_id=floor, rotation=3600090)
    assert reply["result"]["plan_image"]["rotation"] == 90.0
    for field in ("x", "z", "scale", "rotation", "opacity"):
        reply = await call("/set_image", floor_id=floor, **{field: True})
        assert not reply["success"], field


async def test_an_upload_is_refused_before_it_has_all_arrived(plan: Any) -> None:
    _, http, floor, media = plan
    never = asyncio.Event()

    async def endless() -> Any:
        yield PNG
        await never.wait()

    with patch(f"{MODULE}.MAX_IMAGE_BYTES", 32):
        async with asyncio.timeout(5):
            reply = await http.post(
                f"/api/{DOMAIN}/floor_plan/image",
                params={"floor_id": floor, **PLACE},
                data=endless(),
            )
    assert reply.status == 413
    never.set()
    assert _files(media) == []


def test_only_a_plain_file_inside_the_media_folder_is_deleted(tmp_path: Path) -> None:
    base = tmp_path / "media"
    folder = base / "area_occupancy/floor_plans"
    folder.mkdir(parents=True)
    (folder / "kept.png").write_bytes(PNG)
    (folder / "link.png").symlink_to(folder / "kept.png")
    assert _unlink(base, "link.png") is False
    assert (folder / "link.png").is_symlink()

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "theirs.png").write_bytes(PNG)
    (folder / "kept.png").unlink()
    (folder / "link.png").unlink()
    folder.rmdir()
    folder.symlink_to(outside)
    assert _unlink(base, "theirs.png") is False
    assert (outside / "theirs.png").exists()


async def test_changes_to_the_plan_take_turns(hass: HomeAssistant, plan: Any) -> None:
    order: list[str] = []

    async def change(name: str, wait: float) -> None:
        async with plan_change(hass):
            order.append(f"{name} in")
            await asyncio.sleep(wait)
            order.append(f"{name} out")

    await asyncio.gather(change("a", 0.05), change("b", 0))
    assert order == ["a in", "a out", "b in", "b out"]


async def test_uploading_needs_signing_in(plan: Any, hass_client_no_auth: Any) -> None:
    _, _, floor, media = plan
    anonymous = await hass_client_no_auth()
    assert (await _upload(anonymous, floor, PNG))[0] == 401
    assert _files(media) == []


async def test_nothing_is_taken_while_not_loaded(
    hass: HomeAssistant, plan: Any
) -> None:
    _, http, floor, media = plan
    unload(hass)
    assert (await _upload(http, floor, PNG))[0] == 503
    assert _files(media) == []


async def test_the_cap_itself_is_allowed_and_local_is_preferred(
    hass: HomeAssistant, plan: Any, tmp_path: Path
) -> None:
    _, http, floor, media = plan
    hass.config.media_dirs = {"recordings": str(tmp_path / "rec"), "local": str(media)}
    with patch(f"{MODULE}.MAX_IMAGE_BYTES", len(PNG)):
        status, body = await _upload(http, floor, PNG)
    assert status == 200
    assert body["plan_image"]["media_content_id"].startswith(
        "media-source://media_source/local/"
    )


async def test_the_view_is_registered_once(hass: HomeAssistant, plan: Any) -> None:
    with (
        patch.object(hass.http, "register_view", Mock()) as register,
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    register.assert_not_called()


async def test_nothing_is_deleted_while_home_assistant_stops(
    hass: HomeAssistant, plan: Any, hass_storage: dict[str, Any]
) -> None:
    call, http, floor, media = plan
    assert (await _upload(http, floor, PNG))[0] == 200
    running = hass.state
    hass.set_state(CoreState.stopping)
    try:
        # The plan is only written as HA finishes: until then the file stays.
        reply = await call("/remove_image", floor_id=floor)
        assert reply["error"]["code"] == "save_failed"
        # An upload already under way when HA starts to stop.
        hass.set_state(running)

        def stop_while_writing(base: Path, name: str, data: bytes) -> None:
            _write(base, name, data)
            hass.set_state(CoreState.stopping)

        with patch(f"{MODULE}._write", stop_while_writing):
            assert (await _upload(http, floor, JPEG))[0] == 500
        assert len(_files(media)) == 1
        # Nothing was left for the last write to save.
        hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
        await hass.async_block_till_done()
        assert _stored(hass_storage)["media_content_id"].endswith(".png")
    finally:
        hass.set_state(running)


async def test_a_change_to_a_replaced_picture_is_refused(plan: Any) -> None:
    call, http, floor, media = plan
    _, body = await _upload(http, floor, PNG)
    old = body["plan_image"]["media_content_id"]
    _, body = await _upload(http, floor, JPEG)
    new = body["plan_image"]["media_content_id"]
    for command, fields in (("/set_image", {"x": 3}), ("/remove_image", {})):
        reply = await call(command, floor_id=floor, media_content_id=old, **fields)
        assert reply["error"]["code"] == "replaced"
    image = (await call())["result"]["building"]["floors"][0]["plan_image"]
    assert (image["media_content_id"], image["x"]) == (new, 1.5)
    assert len(_files(media)) == 1
    reply = await call("/set_image", floor_id=floor, media_content_id=new, x=3)
    assert reply["result"]["plan_image"]["x"] == 3.0
