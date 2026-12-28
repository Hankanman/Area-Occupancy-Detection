"""The pictures under the floor plan (#941): upload, place and remove.

A picture is kept in Home Assistant's local media library, so only signed-in
users can fetch it, and the plan keeps its ``media_content_id``. Uploads come
through a view of AOD's own rather than media_source's: that one trusts the
client's content type, writes over a file of the same name, and would take an
SVG. Here the bytes decide the type, and every file gets a name of its own, so
AOD can tell which files are its to delete.
"""

from __future__ import annotations

import asyncio
from http import HTTPStatus
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast
from uuid import uuid4

from aiohttp import web
import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.http import KEY_HASS, HomeAssistantView, require_admin

# Typed upstream with probatio's ``All`` left generic (see panel/page.py).
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import HomeAssistant
from homeassistant.helpers.typing import VolDictType

from ..const import DOMAIN
from ..floor_plan.building import drop_if_empty
from ..floor_plan.image import (
    IMAGE_FOLDER,
    IMAGE_KEY,
    MAX_IMAGE_BYTES,
    MAX_SCALE,
    MIN_OPACITY,
    MIN_SCALE,
    clean_image,
    find_floor,
    image_extension,
    media_id,
    owned_file,
    pictures_in,
)
from ..floor_plan.store import (
    external_refusal,
    picture_floor,
    plan_change,
    save_pictures,
)
from ..utils import loaded_coordinator
from .floor_plan import NUMBER

if TYPE_CHECKING:
    from collections.abc import Mapping

_LOGGER = logging.getLogger(__name__)

_NO_PICTURE: Final = "That floor has no picture"
_REPLACED: Final = "Someone else has replaced this picture. Try again on the new one."
_NOT_SAVED: Final = "Couldn't save the floor plan; nothing was changed"

_COORD = vol.All(NUMBER, vol.Range(min=-1000, max=1000))
_SCALE = vol.All(NUMBER, vol.Range(min=MIN_SCALE, max=MAX_SCALE))
_PLACE: Final = vol.Schema(
    {
        vol.Required("floor_id"): str,
        vol.Required("x"): _COORD,
        vol.Required("z"): _COORD,
        vol.Required("scale"): _SCALE,
    }
)


def _inside(base: Path, path: Path) -> bool:
    """Whether a path, links followed, stays inside the media folder."""
    return path.resolve().is_relative_to(base.resolve())


def _write(base: Path, name: str, data: bytes) -> None:
    """Write a new picture into the media folder, and nowhere else (executor)."""
    folder = base / IMAGE_FOLDER
    # Checked before making it: a link on the way could lead outside.
    if not _inside(base, folder):
        raise ValueError("The picture folder leads outside the media folder")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    file = path.open("xb")
    try:
        # Closing flushes, so a full disk can show there too.
        with file:
            _ = file.write(data)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def _unlink(base: Path, name: str) -> bool:
    """Delete one of AOD's pictures; False if it couldn't (executor)."""
    path = base / IMAGE_FOLDER / name
    try:
        if path.is_symlink() or not path.is_file() or not _inside(base, path):
            return False
        path.unlink()
    except OSError as err:
        _LOGGER.warning("Could not delete %s: %s", path, err)
        return False
    return True


async def _delete_unused(
    hass: HomeAssistant, building: dict[str, Any], content_id: str
) -> bool:
    """Delete a picture's file, if AOD uploaded it and no floor uses it."""
    owned = owned_file(content_id)
    if owned is None or content_id in pictures_in(building):
        return False
    dir_id, name = owned
    base = hass.config.media_dirs.get(dir_id)
    if base is None:
        return False
    return await hass.async_add_executor_job(_unlink, Path(base), name)


class FloorPlanImageView(HomeAssistantView):
    """Take a picture for a floor: its bytes as the request's body (admins).

    The query says which floor and where to lay it (``floor_id``, ``x``, ``z``,
    ``scale``). It is written to the media library and put on the floor in one
    step, so no upload is left unused; the picture it replaces is deleted.
    """

    url: str = f"/api/{DOMAIN}/floor_plan/image"
    name: str = f"api:{DOMAIN}:floor_plan:image"

    @require_admin
    async def post(self, request: web.Request) -> web.Response:
        """Handle an upload."""
        hass = request.app[KEY_HASS]
        if loaded_coordinator(hass) is None:
            return self.json_message(
                "Area Occupancy is not loaded", HTTPStatus.SERVICE_UNAVAILABLE
            )
        if refusal := await external_refusal(hass):
            return self.json_message(refusal, HTTPStatus.CONFLICT)
        try:
            place = cast("Mapping[str, Any]", _PLACE(dict(request.query)))
        except vol.Invalid as err:
            return self.json_message(f"Bad request: {err}", HTTPStatus.BAD_REQUEST)

        # Counted as it arrives: nothing past the cap is held.
        data = bytearray()
        async for chunk in request.content.iter_chunked(65536):
            data += chunk
            if len(data) > MAX_IMAGE_BYTES:
                return self.json_message(
                    f"The picture is over {MAX_IMAGE_BYTES // 1024 // 1024} MB",
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
        extension = image_extension(bytes(data))
        if extension is None:
            return self.json_message(
                "Only PNG, JPEG and WebP pictures can be used",
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            )
        dirs = hass.config.media_dirs
        dir_id = "local" if "local" in dirs else next(iter(dirs), None)
        if dir_id is None:
            return self.json_message(
                "Home Assistant has no media folder (media_dirs)", HTTPStatus.CONFLICT
            )

        # Shielded: a client that goes away now mustn't leave a file that
        # the plan doesn't name, or the old one behind.
        status, body = await asyncio.shield(
            hass.async_create_task(
                _keep_picture(hass, place, bytes(data), dir_id, extension)
            )
        )
        if status is not HTTPStatus.OK:
            return self.json_message(body, status)
        return self.json({IMAGE_KEY: body})


async def _keep_picture(
    hass: HomeAssistant,
    place: Mapping[str, Any],
    data: bytes,
    dir_id: str,
    extension: str,
) -> tuple[HTTPStatus, Any]:
    """Write a picture, put it on its floor and delete the one it replaces.

    Returns the status, with the picture as kept or what went wrong.
    """
    name = f"plan-{uuid4().hex}.{extension}"
    base = Path(hass.config.media_dirs[dir_id])
    async with plan_change(hass) as building:
        floor = picture_floor(hass, building, place["floor_id"])
        if floor is None:
            return HTTPStatus.NOT_FOUND, "No such floor"
        before: dict[str, Any] = floor.get(IMAGE_KEY, {})
        image = clean_image(
            {
                "media_content_id": media_id(dir_id, name),
                "x": place["x"],
                "z": place["z"],
                "scale": place["scale"],
                "opacity": before.get("opacity"),
            }
        )
        try:
            await hass.async_add_executor_job(_write, base, name, data)
        except (OSError, ValueError) as err:
            _LOGGER.warning("Could not save a floor plan picture: %s", err)
            return (
                HTTPStatus.INTERNAL_SERVER_ERROR,
                f"Couldn't write to the media folder: {err}",
            )
        floor[IMAGE_KEY] = image
        saved = False
        try:
            saved = await save_pictures(hass, building)
        finally:
            if not saved:
                _ = await hass.async_add_executor_job(_unlink, base, name)
        if not saved:
            return HTTPStatus.INTERNAL_SERVER_ERROR, _NOT_SAVED
        if before:
            _ = await _delete_unused(hass, building, before["media_content_id"])
    return HTTPStatus.OK, image


def _replaced(floor: dict[str, Any] | None, msg: Mapping[str, Any]) -> bool:
    """Whether the floor's picture is no longer the one a change was made on."""
    wanted = msg.get("media_content_id")
    if wanted is None or floor is None or IMAGE_KEY not in floor:
        return False
    return bool(floor[IMAGE_KEY]["media_content_id"] != wanted)


_SET_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/set_image",
    vol.Required("floor_id"): str,
    # Each left as it was when not given.
    vol.Optional("x"): _COORD,
    vol.Optional("z"): _COORD,
    vol.Optional("scale"): _SCALE,
    # Any number of turns, kept as the angle it comes to.
    vol.Optional("rotation"): vol.All(NUMBER, lambda degrees: degrees % 360),
    vol.Optional("opacity"): vol.All(NUMBER, vol.Range(min=MIN_OPACITY, max=1)),
    vol.Optional("hidden"): bool,
    # The picture the change was made on: refused if it's been replaced.
    vol.Optional("media_content_id"): str,
}


@websocket_command(_SET_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_set_image(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Move, scale, turn, fade or hide a floor's picture."""
    if refusal := await external_refusal(hass):
        connection.send_error(msg["id"], "read_only", refusal)
        return
    fields = {
        k: v
        for k, v in msg.items()
        if k not in ("id", "type", "floor_id", "media_content_id")
    }
    image = None
    saved = True
    async with plan_change(hass) as building:
        floor = find_floor(building, msg["floor_id"])
        if _replaced(floor, msg):
            connection.send_error(msg["id"], "replaced", _REPLACED)
            return
        if floor is not None and IMAGE_KEY in floor:
            image = clean_image({**floor[IMAGE_KEY], **fields})
            floor[IMAGE_KEY] = image
            saved = await save_pictures(hass, building)
    if not saved:
        connection.send_error(msg["id"], "save_failed", _NOT_SAVED)
        return
    if image is None:
        connection.send_error(msg["id"], "not_found", _NO_PICTURE)
        return
    connection.send_result(msg["id"], {IMAGE_KEY: image})


_REMOVE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/remove_image",
    vol.Required("floor_id"): str,
    vol.Optional("media_content_id"): str,
}


@websocket_command(_REMOVE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_remove_image(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Take a floor's picture off the plan, and delete the file if AOD's.

    The reply's ``deleted`` says whether the file went.
    """
    if refusal := await external_refusal(hass):
        connection.send_error(msg["id"], "read_only", refusal)
        return
    image = None
    deleted = False
    saved = True
    async with plan_change(hass) as building:
        floor = find_floor(building, msg["floor_id"])
        if _replaced(floor, msg):
            connection.send_error(msg["id"], "replaced", _REPLACED)
            return
        if floor is not None and IMAGE_KEY in floor:
            image = floor.pop(IMAGE_KEY)
            drop_if_empty(building, floor)
            saved = await save_pictures(hass, building)
            if saved:
                deleted = await _delete_unused(
                    hass, building, image["media_content_id"]
                )
    if not saved:
        connection.send_error(msg["id"], "save_failed", _NOT_SAVED)
        return
    if image is None:
        connection.send_error(msg["id"], "not_found", _NO_PICTURE)
        return
    connection.send_result(msg["id"], {"deleted": deleted})


# Registered by panel/page.py with the rest of the page's commands.
IMAGE_COMMANDS: Final = (ws_floor_plan_set_image, ws_floor_plan_remove_image)
