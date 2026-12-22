"""The pictures under the floor plan (#941): upload, place and remove.

A picture is kept in Home Assistant's local media library, so only signed-in
users can fetch it, and the plan keeps its ``media_content_id``. Uploads come
through a view of AOD's own rather than media_source's: that one trusts the
client's content type, writes over a file of the same name, and would take an
SVG. Here the bytes decide the type, and every file gets a name of its own, so
AOD can tell which files are its to delete.
"""

from __future__ import annotations

from http import HTTPStatus
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast
from uuid import uuid4

from aiohttp import web
import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.http import KEY_HASS, HomeAssistantView, require_admin

# Typed upstream with probatio's ``All`` left generic (see panel.py).
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import HomeAssistant
from homeassistant.helpers.typing import VolDictType

from .const import DOMAIN
from .data.plan_image import (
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
from .panel_floor_plan import finite, neonplan_is_source, plan_change, save_building

if TYPE_CHECKING:
    from collections.abc import Mapping

_LOGGER = logging.getLogger(__name__)

_NEONPLAN: Final = "The floor plan comes from NeonPlan 3D"
_NO_PICTURE: Final = "That floor has no picture"

_COORD = vol.All(vol.Coerce(float), finite, vol.Range(min=-1000, max=1000))
_SCALE = vol.All(vol.Coerce(float), finite, vol.Range(min=MIN_SCALE, max=MAX_SCALE))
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
    with (folder / name).open("xb") as file:
        _ = file.write(data)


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
        if hass.data.get(DOMAIN) is None:
            return self.json_message(
                "Area Occupancy is not loaded", HTTPStatus.SERVICE_UNAVAILABLE
            )
        if await neonplan_is_source(hass):
            return self.json_message(_NEONPLAN, HTTPStatus.CONFLICT)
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

        name = f"plan-{uuid4().hex}.{extension}"
        async with plan_change(hass) as building:
            floor = find_floor(building, place["floor_id"])
            if floor is None:
                return self.json_message("No such floor", HTTPStatus.NOT_FOUND)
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
                await hass.async_add_executor_job(
                    _write, Path(dirs[dir_id]), name, bytes(data)
                )
            except (OSError, ValueError) as err:
                _LOGGER.warning("Could not save a floor plan picture: %s", err)
                return self.json_message(
                    f"Couldn't write to the media folder: {err}",
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            floor[IMAGE_KEY] = image
            try:
                await save_building(hass, building)
            except Exception:
                _ = await hass.async_add_executor_job(_unlink, Path(dirs[dir_id]), name)
                raise
            if before:
                _ = await _delete_unused(hass, building, before["media_content_id"])
        return self.json({IMAGE_KEY: image})


_SET_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/set_image",
    vol.Required("floor_id"): str,
    # Each left as it was when not given.
    vol.Optional("x"): _COORD,
    vol.Optional("z"): _COORD,
    vol.Optional("scale"): _SCALE,
    vol.Optional("rotation"): vol.All(vol.Coerce(float), finite),
    vol.Optional("opacity"): vol.All(
        vol.Coerce(float), finite, vol.Range(min=MIN_OPACITY, max=1)
    ),
    vol.Optional("hidden"): bool,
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
    if await neonplan_is_source(hass):
        connection.send_error(msg["id"], "read_only", _NEONPLAN)
        return
    fields = {k: v for k, v in msg.items() if k not in ("id", "type", "floor_id")}
    image = None
    async with plan_change(hass) as building:
        floor = find_floor(building, msg["floor_id"])
        if floor is not None and IMAGE_KEY in floor:
            image = clean_image({**floor[IMAGE_KEY], **fields})
            floor[IMAGE_KEY] = image
            await save_building(hass, building)
    if image is None:
        connection.send_error(msg["id"], "not_found", _NO_PICTURE)
        return
    connection.send_result(msg["id"], {IMAGE_KEY: image})


_REMOVE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/remove_image",
    vol.Required("floor_id"): str,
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
    if await neonplan_is_source(hass):
        connection.send_error(msg["id"], "read_only", _NEONPLAN)
        return
    image = None
    deleted = False
    async with plan_change(hass) as building:
        floor = find_floor(building, msg["floor_id"])
        if floor is not None and IMAGE_KEY in floor:
            image = floor.pop(IMAGE_KEY)
            await save_building(hass, building)
            deleted = await _delete_unused(hass, building, image["media_content_id"])
    if image is None:
        connection.send_error(msg["id"], "not_found", _NO_PICTURE)
        return
    connection.send_result(msg["id"], {"deleted": deleted})


# Registered by panel.py with the rest of the page's commands.
IMAGE_COMMANDS: Final = (ws_floor_plan_set_image, ws_floor_plan_remove_image)
