"""Tags (#773): the household's account of a period in an area."""

from __future__ import annotations

from datetime import timedelta
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.activity.tags import (
    ACTIVITIES,
    MAX_TAGS_PER_AREA,
    OVERLAP_COMBINE,
    SOURCE_ACCEPTED,
    SOURCE_CORRECTED,
    SOURCE_MANUAL,
    Tag,
    TagError,
    TagStore,
    activities_for,
    score_tags_by_source,
)
from custom_components.area_occupancy.const import DOMAIN, TAGS_STORE_KEY
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.purpose import AreaPurpose
from custom_components.area_occupancy.panel.page import async_register_panel
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

from .loaded import load

AREA = "lounge"


def _ago(**kwargs: float) -> Any:
    return dt_util.utcnow() - timedelta(**kwargs)


class TestActivities:
    def test_every_purpose_gets_suggestions_and_other_is_last(self) -> None:
        for purpose in AreaPurpose:
            items = activities_for(str(purpose))
            assert [i["id"] for i in items][-1] == "other"
            assert len(items) == len(ACTIVITIES)
            suggested = [i["id"] for i in items if i["suggested"]]
            assert len(suggested) >= 4, purpose
            # Suggestions come first.
            flags = [i["suggested"] for i in items[:-1]]
            assert flags == sorted(flags, reverse=True)

    def test_activities_are_shared_across_purposes(self) -> None:
        # A guest asleep in the lounge; a barbecue in the garden.
        assert AreaPurpose.SOCIAL in ACTIVITIES["sleeping"]
        assert AreaPurpose.GARDEN in ACTIVITIES["barbecue"]
        shared = [a for a, p in ACTIVITIES.items() if len(p) > 1]
        assert len(shared) > len(ACTIVITIES) * 0.8

    def test_an_unknown_purpose_still_lists_everything(self) -> None:
        items = activities_for("not_a_purpose")
        assert len(items) == len(ACTIVITIES)
        assert [i["id"] for i in items if i["suggested"]] == ["other"]


class TestTagStore:
    async def test_save_list_round_trip_survives_a_reload(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        tag = await store.async_save(
            AREA,
            start=_ago(hours=2),
            end=_ago(hours=1),
            occupied=True,
            activities=["watching_tv", "guests", "guests"],
            note="  film night ",
        )
        assert tag.activities == ["watching_tv", "guests"]
        assert tag.note == "film night"
        again = TagStore(hass)
        listed = await again.async_list(AREA)
        assert [t.as_dict() for t in listed] == [tag.as_dict()]
        assert await again.async_list("elsewhere") == []

    @pytest.mark.parametrize(
        ("kwargs", "code"),
        [
            ({"activities": ["juggling"]}, "invalid_activity"),
            ({"start": _ago(hours=1), "end": _ago(hours=2)}, "invalid_period"),
            ({"start": _ago(days=9), "end": _ago(hours=1)}, "invalid_period"),
            ({"start": _ago(minutes=-30), "end": None}, "invalid_period"),
            ({"note": "x" * 501}, "invalid_note"),
            ({"tag_id": "missing"}, "not_found"),
        ],
    )
    async def test_tags_that_cant_be_kept_are_refused(
        self, hass: HomeAssistant, kwargs: dict[str, Any], code: str
    ) -> None:
        args: dict[str, Any] = {
            "start": _ago(hours=2),
            "end": _ago(hours=1),
            "occupied": True,
        }
        args.update(kwargs)
        store = TagStore(hass)
        with pytest.raises(TagError) as err:
            await store.async_save(AREA, **args)
        assert err.value.code == code
        assert await store.async_list(AREA) == []

    async def test_tags_in_one_area_dont_overlap(self, hass: HomeAssistant) -> None:
        store = TagStore(hass)
        await store.async_save(
            AREA, start=_ago(hours=3), end=_ago(hours=1), occupied=True
        )
        with pytest.raises(TagError) as err:
            await store.async_save(
                AREA, start=_ago(hours=2), end=_ago(minutes=30), occupied=False
            )
        assert err.value.code == "overlap"
        # Touching ends, another area, and a moment outside are all fine.
        first = (await store.async_list(AREA))[0]
        await store.async_save(
            AREA, start=first.end, end=_ago(minutes=30), occupied=False
        )
        await store.async_save(
            "hall", start=_ago(hours=2), end=_ago(hours=1), occupied=True
        )
        moment = _ago(hours=5)
        await store.async_save(AREA, start=moment, end=moment, occupied=True)
        assert len(await store.async_list(AREA)) == 3

    async def test_editing_a_tag_keeps_its_id_and_creation(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        tag = await store.async_save(
            AREA, start=_ago(hours=2), end=_ago(hours=1), occupied=True
        )
        edited = await store.async_save(
            AREA,
            tag_id=tag.tag_id,
            start=_ago(hours=2),
            end=_ago(minutes=30),
            occupied=False,
            activities=["cleaning"],
        )
        assert edited.tag_id == tag.tag_id
        assert edited.created == tag.created
        listed = await store.async_list(AREA)
        assert len(listed) == 1
        assert listed[0].occupied is False

    async def test_the_next_tag_ends_an_open_one(self, hass: HomeAssistant) -> None:
        store = TagStore(hass)
        bedtime = await store.async_save(
            AREA, start=_ago(hours=8), end=None, occupied=True, activities=["sleeping"]
        )
        morning = _ago(minutes=5)
        await store.async_save(AREA, start=morning, end=None, occupied=True)
        tags = await store.async_list(AREA)
        assert tags[0].tag_id == bedtime.tag_id
        assert tags[0].end == morning
        assert tags[1].end is None

    async def test_end_closes_the_open_tag(self, hass: HomeAssistant) -> None:
        store = TagStore(hass)
        assert await store.async_end(AREA) is None
        await store.async_save(AREA, start=_ago(hours=1), end=None, occupied=True)
        ended = await store.async_end(AREA, _ago(minutes=10))
        assert ended is not None
        assert ended.end is not None
        assert ended.end <= dt_util.utcnow()

    async def test_listing_a_window(self, hass: HomeAssistant) -> None:
        store = TagStore(hass)
        await store.async_save(
            AREA, start=_ago(hours=30), end=_ago(hours=29), occupied=True
        )
        recent = await store.async_save(
            AREA, start=_ago(hours=2), end=_ago(hours=1), occupied=True
        )
        listed = await store.async_list(AREA, start=_ago(hours=24))
        assert [t.tag_id for t in listed] == [recent.tag_id]

    async def test_delete(self, hass: HomeAssistant) -> None:
        store = TagStore(hass)
        tag = await store.async_save(
            AREA, start=_ago(hours=2), end=_ago(hours=1), occupied=True
        )
        assert await store.async_delete(AREA, "nope") is False
        assert await store.async_delete(AREA, tag.tag_id) is True
        assert await store.async_list(AREA) == []

    async def test_the_oldest_are_dropped_past_the_bound(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        start = _ago(days=6)
        for i in range(MAX_TAGS_PER_AREA + 2):
            moment = start + timedelta(minutes=i)
            await store.async_save(AREA, start=moment, end=moment, occupied=True)
        tags = await store.async_list(AREA)
        assert len(tags) == MAX_TAGS_PER_AREA
        assert tags[0].start == start + timedelta(minutes=2)

    async def test_malformed_stored_tags_are_dropped(
        self, hass: HomeAssistant, hass_storage: dict[str, Any]
    ) -> None:
        good = Tag("a", _ago(hours=2), _ago(hours=1), True).as_dict()
        hass_storage[TAGS_STORE_KEY] = {
            "version": 1,
            "key": TAGS_STORE_KEY,
            "data": {
                "areas": {
                    AREA: [
                        good,
                        {"id": "b"},
                        {**good, "id": "c", "end": _ago(hours=3).isoformat()},
                        {**good, "id": "d", "activities": ["juggling", "cooking"]},
                        "junk",
                    ],
                    "bad": "junk",
                }
            },
        }
        tags = await TagStore(hass).async_list(AREA)
        assert [t.tag_id for t in tags] == ["a", "d"]
        assert tags[1].activities == ["cooking"]


class TestOverlap:
    """Saving over other tags: replace them, or combine with them (#788)."""

    @staticmethod
    def _spans(tags: list[Tag]) -> list[tuple[float, float, bool, list[str]]]:
        """Each tag as (hours ago it started, hours ago it ended, occupied, activities)."""
        now = dt_util.utcnow()

        def ago(t: Any) -> float:
            return round((now - t).total_seconds() / 3600, 2)

        return [(ago(t.start), ago(t.end), t.occupied, t.activities) for t in tags]

    async def test_replace_splits_trims_and_removes_what_it_covers(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        # 10-6 h ago (contains the new tag), 5-3.5 h (trimmed at its end),
        # 3.5-3 (covered), a moment at 3.5 (touching both), 3-1 (trimmed at
        # its start). Shared edges are one instant each.
        t35, t3 = _ago(hours=3.5), _ago(hours=3)
        await store.async_save(
            AREA,
            start=_ago(hours=10),
            end=_ago(hours=6),
            occupied=True,
            activities=["reading"],
            note="kept",
        )
        await store.async_save(AREA, start=_ago(hours=5), end=t35, occupied=True)
        await store.async_save(AREA, start=t35, end=t3, occupied=False)
        await store.async_save(AREA, start=t35, end=t35, occupied=True)
        await store.async_save(AREA, start=t3, end=_ago(hours=1), occupied=True)
        await store.async_save(
            AREA,
            start=_ago(hours=9),
            end=_ago(hours=8),
            occupied=False,
            overlap="replace",
        )
        await store.async_save(
            AREA,
            start=_ago(hours=4),
            end=_ago(hours=2),
            occupied=False,
            activities=["cleaning"],
            overlap="replace",
        )
        tags = await store.async_list(AREA)
        assert self._spans(tags) == [
            (10.0, 9.0, True, ["reading"]),
            (9.0, 8.0, False, []),
            (8.0, 6.0, True, ["reading"]),
            (5.0, 4.0, True, []),
            (4.0, 2.0, False, ["cleaning"]),
            (2.0, 1.0, True, []),
        ]
        # Both halves of the split tag keep its note.
        assert [t.note for t in tags if t.activities == ["reading"]] == ["kept", "kept"]

    async def test_combine_shares_the_overlap_and_keeps_the_rest(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        await store.async_save(
            AREA,
            start=_ago(hours=4),
            end=_ago(hours=2),
            occupied=True,
            activities=["cooking"],
        )
        saved = await store.async_save(
            AREA,
            start=_ago(hours=3),
            end=_ago(hours=1),
            occupied=True,
            activities=["listening_to_music"],
            overlap="combine",
        )
        tags = await store.async_list(AREA)
        assert self._spans(tags) == [
            (4.0, 3.0, True, ["cooking"]),
            (3.0, 2.0, True, ["cooking", "listening_to_music"]),
            (2.0, 1.0, True, ["listening_to_music"]),
        ]
        # The new tag's own piece is what comes back.
        assert saved.tag_id == tags[2].tag_id

    async def test_combining_across_a_hairline_gap_leaves_no_sliver(
        self, hass: HomeAssistant
    ) -> None:
        # The page snaps a start to the millisecond after a tag's end.
        store = TagStore(hass)
        edge = _ago(hours=2)
        await store.async_save(AREA, start=_ago(hours=3), end=edge, occupied=True)
        await store.async_save(
            AREA,
            start=edge + timedelta(microseconds=700),
            end=_ago(hours=1),
            occupied=True,
        )
        await store.async_save(
            AREA,
            start=_ago(hours=2.5),
            end=_ago(hours=1.5),
            occupied=True,
            activities=["reading"],
            overlap="combine",
        )
        assert self._spans(await store.async_list(AREA)) == [
            (3.0, 2.5, True, []),
            (2.5, 2.0, True, ["reading"]),
            (2.0, 1.5, True, ["reading"]),
            (1.5, 1.0, True, []),
        ]

    async def test_combining_into_an_accepted_suggestion_corrects_it(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        start, end = _ago(hours=4), _ago(hours=2)
        await store.async_save(
            AREA,
            start=start,
            end=end,
            occupied=True,
            activities=["cooking"],
            source=SOURCE_ACCEPTED,
        )
        await store.async_save(
            AREA,
            start=start,
            end=end,
            occupied=True,
            activities=["listening_to_music"],
            overlap="combine",
        )
        (tag,) = await store.async_list(AREA)
        assert tag.activities == ["cooking", "listening_to_music"]
        assert tag.source == SOURCE_CORRECTED

    async def test_combine_carries_a_moment_inside_into_the_new_tag(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        moment = _ago(hours=2)
        await store.async_save(
            AREA, start=moment, end=moment, occupied=True, activities=["guests"]
        )
        await store.async_save(
            AREA,
            start=_ago(hours=3),
            end=_ago(hours=1),
            occupied=True,
            activities=["socialising"],
            overlap="combine",
        )
        assert self._spans(await store.async_list(AREA)) == [
            (3.0, 1.0, True, ["socialising", "guests"])
        ]

    @pytest.mark.parametrize(
        ("existing", "new"),
        [
            # Occupied and clear over one stretch contradict each other.
            ({"occupied": True}, {"start": 3, "end": 1, "occupied": False}),
            # A moment can't be combined with a period.
            ({"occupied": True}, {"start": 2.5, "end": 2.5, "occupied": True}),
        ],
    )
    async def test_combine_refuses_what_cant_be_combined(
        self, hass: HomeAssistant, existing: dict[str, Any], new: dict[str, Any]
    ) -> None:
        store = TagStore(hass)
        await store.async_save(AREA, start=_ago(hours=4), end=_ago(hours=2), **existing)
        now = dt_util.utcnow()
        with pytest.raises(TagError) as err:
            await store.async_save(
                AREA,
                start=now - timedelta(hours=new["start"]),
                end=now - timedelta(hours=new["end"]),
                occupied=new["occupied"],
                overlap="combine",
            )
        assert err.value.code == "overlap_state"
        assert self._spans(await store.async_list(AREA)) == [(4.0, 2.0, True, [])]

    async def test_an_open_tag_in_the_way_is_still_refused(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        await store.async_save(AREA, start=_ago(hours=2), end=None, occupied=True)
        earlier = await store.async_save(
            AREA, start=_ago(hours=5), end=_ago(hours=4), occupied=False
        )
        for mode in ("replace", "combine"):
            with pytest.raises(TagError) as err:
                await store.async_save(
                    AREA,
                    start=_ago(hours=3),
                    end=_ago(hours=1),
                    occupied=True,
                    overlap=mode,
                )
            assert err.value.code == "overlap"
        # Nothing changed: the open tag is still open, the earlier one intact.
        tags = await store.async_list(AREA)
        assert [(t.tag_id == earlier.tag_id, t.end is None) for t in tags] == [
            (True, False),
            (False, True),
        ]

    async def test_editing_a_tag_over_its_neighbour_replaces_that_part(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        first = await store.async_save(
            AREA, start=_ago(hours=4), end=_ago(hours=3), occupied=True
        )
        await store.async_save(
            AREA, start=_ago(hours=3), end=_ago(hours=1), occupied=False
        )
        edited = await store.async_save(
            AREA,
            tag_id=first.tag_id,
            start=_ago(hours=4),
            end=_ago(hours=2),
            occupied=True,
            overlap="replace",
        )
        assert edited.tag_id == first.tag_id
        assert self._spans(await store.async_list(AREA)) == [
            (4.0, 2.0, True, []),
            (2.0, 1.0, False, []),
        ]

    async def test_combine_keeps_both_notes_and_returns_a_stored_tag(
        self, hass: HomeAssistant
    ) -> None:
        """#828 review: the new tag's note was lost where they overlapped."""
        store = TagStore(hass)
        await store.async_save(
            AREA, start=_ago(hours=4), end=_ago(hours=1), occupied=True, note="old"
        )
        saved = await store.async_save(
            AREA,
            start=_ago(hours=3),
            end=_ago(hours=2),
            occupied=True,
            activities=["reading"],
            note="new",
            overlap="combine",
        )
        tags = await store.async_list(AREA)
        assert [(t.note, t.activities) for t in tags] == [
            ("old", []),
            ("old · new", ["reading"]),
            ("old", []),
        ]
        # Wholly inside: the save stands for the shared stretch, which is stored.
        assert saved.tag_id in {t.tag_id for t in tags}
        assert saved.note == "old · new"

    async def test_editing_a_tag_into_another_by_combining_keeps_what_it_said(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        await store.async_save(
            AREA, start=_ago(hours=6), end=_ago(hours=1), occupied=True
        )
        mine = await store.async_save(
            AREA,
            start=_ago(hours=9),
            end=_ago(hours=8),
            occupied=True,
            activities=["cooking"],
            note="mine",
        )
        saved = await store.async_save(
            AREA,
            tag_id=mine.tag_id,
            start=_ago(hours=3),
            end=_ago(hours=2),
            occupied=True,
            activities=["cooking"],
            note="mine",
            overlap="combine",
        )
        tags = await store.async_list(AREA)
        assert saved.tag_id in {t.tag_id for t in tags}
        assert [(t.note, t.activities) for t in tags] == [
            ("", []),
            ("mine", ["cooking"]),
            ("", []),
        ]

    async def test_combine_carries_a_moments_note_and_activities_everywhere(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        moment = _ago(hours=2.5)
        await store.async_save(
            AREA, start=_ago(hours=5), end=_ago(hours=4), occupied=True
        )
        await store.async_save(
            AREA,
            start=moment,
            end=moment,
            occupied=True,
            activities=["guests"],
            note="grandma arrived",
        )
        await store.async_save(
            AREA,
            start=_ago(hours=4.5),
            end=_ago(hours=1),
            occupied=True,
            activities=["socialising"],
            overlap="combine",
        )
        tags = await store.async_list(AREA)
        # The shared stretch (before the moment in the loop) gets it as well.
        assert [(t.note, t.activities) for t in tags] == [
            ("", []),
            ("grandma arrived", ["socialising", "guests"]),
            ("grandma arrived", ["socialising", "guests"]),
        ]

    async def test_combine_refuses_rather_than_dropping_activities(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        many = list(ACTIVITIES)[:8]
        await store.async_save(
            AREA, start=_ago(hours=4), end=_ago(hours=2), occupied=True, activities=many
        )
        with pytest.raises(TagError) as err:
            await store.async_save(
                AREA,
                start=_ago(hours=3),
                end=_ago(hours=1),
                occupied=True,
                activities=list(ACTIVITIES)[8:12],
                overlap="combine",
            )
        assert err.value.code == "overlap_state"

    async def test_combining_across_a_hairline_overlap_leaves_no_sliver(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        edge = _ago(hours=2)
        await store.async_save(AREA, start=_ago(hours=3), end=edge, occupied=True)
        await store.async_save(
            AREA,
            start=edge - timedelta(microseconds=500),
            end=_ago(hours=1),
            occupied=True,
            overlap="combine",
        )
        durations = [
            (t.end - t.start).total_seconds() for t in await store.async_list(AREA)
        ]
        assert min(durations) >= 1

    async def test_an_unknown_mode_is_refused(self, hass: HomeAssistant) -> None:
        with pytest.raises(TagError) as err:
            await TagStore(hass).async_save(
                AREA,
                start=_ago(hours=2),
                end=_ago(hours=1),
                occupied=True,
                overlap="merge",
            )
        assert err.value.code == "invalid_overlap"


async def _client(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, hass_ws_client: Any
) -> Any:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    return await hass_ws_client(hass)


async def test_websocket_tags_round_trip(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_admin_user: Any,
) -> None:
    client = await _client(hass, coordinator, hass_ws_client)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    # Every logged-in user may tag: it is their household.
    hass_admin_user.groups = []

    await client.send_json(
        {
            "id": 1,
            "type": f"{DOMAIN}/tags/save",
            "area_id": area_id,
            "start": _ago(hours=2).isoformat(),
            "end": _ago(hours=1).isoformat(),
            "occupied": True,
            "activities": ["reading"],
        }
    )
    saved = await client.receive_json()
    assert saved["success"] is True, saved
    tag_id = saved["result"]["id"]

    await client.send_json({"id": 2, "type": f"{DOMAIN}/tags", "area_id": area_id})
    listed = (await client.receive_json())["result"]
    assert [t["id"] for t in listed["tags"]] == [tag_id]
    assert listed["activities"][-1] == {"id": "other", "suggested": True}

    # An overlap is refused with its own code.
    await client.send_json(
        {
            "id": 3,
            "type": f"{DOMAIN}/tags/save",
            "area_id": area_id,
            "start": _ago(minutes=90).isoformat(),
            "end": _ago(minutes=30).isoformat(),
            "occupied": False,
        }
    )
    assert (await client.receive_json())["error"]["code"] == "overlap"

    # Asked to, it replaces the part it covers (#788).
    await client.send_json(
        {
            "id": 4,
            "type": f"{DOMAIN}/tags/save",
            "area_id": area_id,
            "start": _ago(minutes=90).isoformat(),
            "end": _ago(minutes=30).isoformat(),
            "occupied": False,
            "overlap": "replace",
        }
    )
    replaced = await client.receive_json()
    assert replaced["success"] is True, replaced
    await client.send_json({"id": 5, "type": f"{DOMAIN}/tags", "area_id": area_id})
    listed = (await client.receive_json())["result"]["tags"]
    # The trimmed tag keeps its id.
    assert [(t["id"] == tag_id, t["occupied"]) for t in listed] == [
        (True, True),
        (False, False),
    ]
    await client.send_json(
        {
            "id": 6,
            "type": f"{DOMAIN}/tags/delete",
            "area_id": area_id,
            "tag_id": replaced["result"]["id"],
        }
    )
    assert (await client.receive_json())["success"] is True

    await client.send_json(
        {"id": 9, "type": f"{DOMAIN}/tags/delete", "area_id": area_id, "tag_id": tag_id}
    )
    assert (await client.receive_json())["success"] is True
    await client.send_json(
        {
            "id": 10,
            "type": f"{DOMAIN}/tags/delete",
            "area_id": area_id,
            "tag_id": tag_id,
        }
    )
    assert (await client.receive_json())["error"]["code"] == "not_found"


async def test_websocket_tags_suggest_from_history(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """With suggest, the reply carries suggestions from the recorder (#788)."""
    from homeassistant.core import State  # noqa: PLC0415
    from homeassistant.helpers import device_registry as dr, entity_registry as er  # noqa: PLC0415

    client = await _client(hass, coordinator, hass_ws_client)
    area = coordinator.areas[coordinator.get_area_names()[0]]
    from pytest_homeassistant.common import MockConfigEntry  # noqa: PLC0415

    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={(DOMAIN, "suggest-test")}
    )
    reg = er.async_get(hass)
    occ = reg.async_get_or_create(
        "binary_sensor", DOMAIN, "occ-s", device_id=device.id, config_entry=entry
    )
    act = reg.async_get_or_create(
        "sensor",
        DOMAIN,
        "act-s",
        device_id=device.id,
        config_entry=entry,
        translation_key="detected_activity",
    )
    area.occupancy_entity_id = occ.entity_id
    start, end = _ago(hours=3), _ago(hours=1)
    history_by_id = {
        occ.entity_id: [
            State(occ.entity_id, "on", last_changed=start),
            State(occ.entity_id, "off", last_changed=start + timedelta(hours=1)),
        ],
        act.entity_id: [State(act.entity_id, "watching_tv", last_changed=start)],
    }
    recorder = Mock()
    recorder.async_add_executor_job = hass.async_add_executor_job
    with (
        patch(
            "custom_components.area_occupancy.activity.recorded.get_instance",
            return_value=recorder,
        ),
        patch(
            "custom_components.area_occupancy.activity.recorded.history.get_significant_states",
            return_value=history_by_id,
        ),
    ):
        await client.send_json(
            {
                "id": 1,
                "type": f"{DOMAIN}/tags",
                "area_id": area.config.area_id,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "suggest": True,
            }
        )
        reply = await client.receive_json()
    assert reply["success"] is True, reply
    suggestions = reply["result"]["suggestions"]
    assert [(s["occupied"], s["activities"]) for s in suggestions] == [
        (True, ["watching_tv"]),
        (False, []),
    ]


async def test_websocket_prompts_pick_unsure_moments_from_the_last_day(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """Prompts are the day's suggestions worth asking about, minus tagged ones (#788)."""
    from pytest_homeassistant.common import MockConfigEntry  # noqa: PLC0415

    from homeassistant.core import State  # noqa: PLC0415
    from homeassistant.helpers import device_registry as dr, entity_registry as er  # noqa: PLC0415

    client = await _client(hass, coordinator, hass_ws_client)
    area = coordinator.areas[coordinator.get_area_names()[0]]
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={(DOMAIN, "prompt-test")}
    )
    reg = er.async_get(hass)
    occ = reg.async_get_or_create(
        "binary_sensor", DOMAIN, "occ-p", device_id=device.id, config_entry=entry
    )
    area.occupancy_entity_id = occ.entity_id
    start = _ago(hours=5)
    # Occupied with no activity named for an hour (worth a "what was this?"),
    # then clear for an hour.
    history_by_id = {
        occ.entity_id: [
            State(occ.entity_id, "on", last_changed=start),
            State(occ.entity_id, "off", last_changed=start + timedelta(hours=1)),
            State(occ.entity_id, "on", last_changed=start + timedelta(hours=2)),
            State(occ.entity_id, "off", last_changed=start + timedelta(hours=3)),
        ]
    }
    recorder = Mock()
    recorder.async_add_executor_job = hass.async_add_executor_job
    with (
        patch(
            "custom_components.area_occupancy.activity.recorded.get_instance",
            return_value=recorder,
        ),
        patch(
            "custom_components.area_occupancy.activity.recorded.history.get_significant_states",
            return_value=history_by_id,
        ),
    ):
        await client.send_json(
            {"id": 1, "type": f"{DOMAIN}/prompts", "area_id": area.config.area_id}
        )
        reply = await client.receive_json()
        assert reply["success"] is True, reply
        prompts = reply["result"]["prompts"]
        # The two occupied hours (0.6) come before the clear ones (0.3).
        assert [(p["occupied"], p["worth"]) for p in prompts[:2]] == [
            (True, 0.6),
            (True, 0.6),
        ]
        assert reply["result"]["activities"]

        # Tag the first occupied hour: it stops being asked about.
        await client.send_json(
            {
                "id": 2,
                "type": f"{DOMAIN}/tags/save",
                "area_id": area.config.area_id,
                "start": start.isoformat(),
                "end": (start + timedelta(hours=1)).isoformat(),
                "occupied": True,
                "source": "accepted",
            }
        )
        assert (await client.receive_json())["success"] is True
        await client.send_json(
            {"id": 3, "type": f"{DOMAIN}/prompts", "area_id": area.config.area_id}
        )
        after = (await client.receive_json())["result"]["prompts"]
    assert len(after) == len(prompts) - 1
    assert all(p["start"] != start.isoformat() for p in after)


async def test_websocket_tags_need_an_aod_area(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, hass_ws_client: Any
) -> None:
    client = await _client(hass, coordinator, hass_ws_client)
    await client.send_json({"id": 1, "type": f"{DOMAIN}/tags", "area_id": "nowhere"})
    assert (await client.receive_json())["error"]["code"] == "not_found"


async def test_services_tag_and_end(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    from custom_components.area_occupancy.service import async_setup_services  # noqa: PLC0415

    load(hass, coordinator)
    await async_setup_services(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id

    with patch(
        "custom_components.area_occupancy.service.get_coordinator",
        return_value=coordinator,
    ):
        tag = await hass.services.async_call(
            DOMAIN,
            "tag_area",
            {"area_id": area_id, "occupied": True, "activities": "sleeping"},
            blocking=True,
            return_response=True,
        )
        assert tag is not None
        assert tag["end"] is None
        assert tag["activities"] == ["sleeping"]

        ended = await hass.services.async_call(
            DOMAIN,
            "end_area_tag",
            {"area_id": area_id},
            blocking=True,
            return_response=True,
        )
        assert ended is not None
        assert ended["ended"]["end"] is not None

        with pytest.raises(ServiceValidationError):
            await hass.services.async_call(
                DOMAIN,
                "tag_area",
                {"area_id": "nowhere", "occupied": True},
                blocking=True,
            )


def _prompt(
    hours_ago: float, minutes: float, worth: float, **extra: Any
) -> dict[str, Any]:
    start = dt_util.utcnow() - timedelta(hours=hours_ago)
    return {
        "start": start.isoformat(),
        "end": (start + timedelta(minutes=minutes)).isoformat(),
        "occupied": True,
        "activities": [],
        "confidence": None,
        "worth": worth,
        **extra,
    }


async def test_service_get_prompts_ranks_across_areas_with_a_message(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """get_prompts (#788): the best few across areas, each with a line to send."""
    from custom_components.area_occupancy.service import async_setup_services  # noqa: PLC0415

    load(hass, coordinator)
    await async_setup_services(hass)
    areas = [a for a in coordinator.areas.values() if a.config.area_id]
    first = areas[0]
    by_area = {
        a.area_name: (
            [
                _prompt(3, 20, 0.6),
                _prompt(2, 30, 0.7, activities=["cooking"], confidence=0.3),
            ]
            if a is first
            else [_prompt(1, 10, 0.3, occupied=False)]
        )
        for a in areas
    }

    async def fake(
        _hass: HomeAssistant, area: Any, limit: int = 5
    ) -> list[dict[str, Any]]:
        return by_area[area.area_name]

    with (
        patch("custom_components.area_occupancy.service.async_area_prompts", fake),
        patch(
            "custom_components.area_occupancy.service.get_coordinator",
            return_value=coordinator,
        ),
    ):
        result = await hass.services.async_call(
            DOMAIN, "get_prompts", {}, blocking=True, return_response=True
        )
        assert result is not None
        prompts = cast("list[dict[str, Any]]", result["prompts"])
        # Two by default, best first.
        assert [p["worth"] for p in prompts] == [0.7, 0.6]
        assert prompts[0]["area_name"] == first.area_name
        assert prompts[0]["message"].endswith("was it cooking? (AOD was 30% sure)")
        assert prompts[1]["message"].endswith(
            "someone was there; what were they doing?"
        )

        if len(areas) > 1:
            other = areas[1]
            only = await hass.services.async_call(
                DOMAIN,
                "get_prompts",
                {"area_id": other.config.area_id, "limit": 5},
                blocking=True,
                return_response=True,
            )
            assert only is not None
            assert [
                p["message"].endswith("was it really empty?") for p in only["prompts"]
            ] == [True]

        with pytest.raises(ServiceValidationError):
            await hass.services.async_call(
                DOMAIN,
                "get_prompts",
                {"area_id": "nowhere"},
                blocking=True,
                return_response=True,
            )


async def test_websocket_prompt_summary_counts_each_area(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """prompts/summary (#788): how many each area has, for the overview."""
    client = await _client(hass, coordinator, hass_ws_client)
    areas = [a for a in coordinator.areas.values() if a.config.area_id]
    first = areas[0]

    async def fake(
        _hass: HomeAssistant, area: Any, limit: int | None = 5
    ) -> list[dict[str, Any]]:
        moments = [_prompt(h, 10, 0.6) for h in range(1, 8)] if area is first else []
        return moments[:limit]

    with patch("custom_components.area_occupancy.panel.page.async_area_prompts", fake):
        await client.send_json({"id": 1, "type": f"{DOMAIN}/prompts/summary"})
        reply = await client.receive_json()
    assert reply["success"] is True, reply
    # Every eligible moment counts, not just the five the list shows; areas
    # with nothing to check are left out.
    assert reply["result"]["areas"] == [
        {"area_id": first.config.area_id, "area_name": first.area_name, "count": 7}
    ]


class TestTagStoreReview:
    """#781 review: stored booleans, the first load, bounds, limits, open tags."""

    async def test_a_stored_occupied_string_is_dropped(
        self, hass: HomeAssistant, hass_storage: dict[str, Any]
    ) -> None:
        bad = Tag("a", _ago(hours=2), _ago(hours=1), False).as_dict()
        bad["occupied"] = "false"
        hass_storage[TAGS_STORE_KEY] = {
            "version": 1,
            "key": TAGS_STORE_KEY,
            "data": {"areas": {AREA: [bad]}},
        }
        assert await TagStore(hass).async_list(AREA) == []

    async def test_a_listing_racing_the_first_save_keeps_the_tag(
        self, hass: HomeAssistant
    ) -> None:
        import asyncio  # noqa: PLC0415

        store = TagStore(hass)
        saved, _ = await asyncio.gather(
            store.async_save(
                AREA, start=_ago(hours=2), end=_ago(hours=1), occupied=True
            ),
            store.async_list(AREA),
        )
        assert [t.tag_id for t in await store.async_list(AREA)] == [saved.tag_id]

    async def test_naive_bounds_are_local_time(self, hass: HomeAssistant) -> None:
        store = TagStore(hass)
        await store.async_save(
            AREA, start=_ago(hours=2), end=_ago(hours=1), occupied=True
        )
        naive = dt_util.as_local(_ago(hours=3)).replace(tzinfo=None)
        assert len(await store.async_list(AREA, start=naive)) == 1

    async def test_closing_an_old_open_tag_keeps_it_within_a_week(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        old = await store.async_save(AREA, start=_ago(days=6), end=None, occupied=True)
        old.start = _ago(days=9)  # left open for nine days
        ended = await store.async_end(AREA)
        assert ended is not None
        assert ended.end is not None
        assert ended.end - ended.start == timedelta(days=7)

    async def test_an_open_tag_cant_start_before_a_later_tag(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        await store.async_save(
            AREA, start=_ago(minutes=20), end=_ago(minutes=10), occupied=True
        )
        with pytest.raises(TagError) as err:
            await store.async_save(
                AREA, start=_ago(minutes=30), end=None, occupied=True
            )
        assert err.value.code == "overlap"
        # After it, it's fine.
        await store.async_save(AREA, start=_ago(minutes=10), end=None, occupied=False)


async def test_a_tag_cant_start_at_or_before_an_open_tag(hass: HomeAssistant) -> None:
    """#781 review: an open tag starting later can't be overlapped by a closed one."""
    store = TagStore(hass)
    soon = dt_util.utcnow() + timedelta(minutes=2)
    await store.async_save(AREA, start=soon, end=None, occupied=True)
    with pytest.raises(TagError) as err:
        await store.async_save(
            AREA, start=soon, end=soon + timedelta(minutes=2), occupied=False
        )
    assert err.value.code == "overlap"


async def test_earlier_history_can_be_tagged_before_an_open_tag(
    hass: HomeAssistant,
) -> None:
    """#781 review: a period ending at or before an open tag's start is fine."""
    store = TagStore(hass)
    now = dt_util.utcnow()
    _ago = lambda **kw: now - timedelta(**kw)  # noqa: E731  one clock reading
    await store.async_save(AREA, start=_ago(hours=1), end=None, occupied=True)
    await store.async_save(AREA, start=_ago(hours=3), end=_ago(hours=2), occupied=False)
    await store.async_save(AREA, start=_ago(hours=2), end=_ago(hours=1), occupied=True)
    with pytest.raises(TagError):
        await store.async_save(
            AREA, start=_ago(hours=4), end=_ago(minutes=30), occupied=False
        )
    assert len(await store.async_list(AREA)) == 3


async def test_ending_an_open_tag_checks_for_overlap(hass: HomeAssistant) -> None:
    """#781 review: ending at the start can't land on a moment already there."""
    store = TagStore(hass)
    start = _ago(hours=1)
    await store.async_save(AREA, start=start, end=None, occupied=True)
    await store.async_save(AREA, start=start, end=start, occupied=False)
    with pytest.raises(TagError) as err:
        await store.async_end(AREA, start)
    assert err.value.code == "overlap"
    # Ending later is fine.
    ended = await store.async_end(AREA, _ago(minutes=30))
    assert ended is not None


class TestScoreTags:
    """Checked by you (#773): AOD's own state against the tags."""

    def test_periods_are_scored_by_time_and_moments_by_instant(self) -> None:
        from custom_components.area_occupancy.activity.tags import score_tags  # noqa: PLC0415

        t0 = _ago(hours=10)
        at = lambda minutes: t0 + timedelta(minutes=minutes)  # noqa: E731
        # AOD: off, on at 10, off at 70, unknown 100-110, off after.
        states = [
            (at(0), False),
            (at(10), True),
            (at(70), False),
            (at(100), None),
            (at(110), False),
        ]
        tags = [
            Tag("a", at(0), at(60), True),  # occupied: 10 min missed, 50 right
            Tag("b", at(60), at(120), False),  # clear: 10 wrong, 40 right, 10 unknown
            Tag("c", at(30), at(30), True),  # a moment AOD had right
            Tag("d", at(105), at(105), False),  # a moment while unknown: unscored
        ]
        score = score_tags(tags, states, _ago(hours=1))
        assert score is not None
        assert score["tags"] == 3
        assert score["agreed_seconds"] == 90 * 60
        assert score["false_off_seconds"] == 10 * 60
        assert score["false_on_seconds"] == 10 * 60
        assert score["agreement"] == round(90 / 110, 4)
        assert (score["moments"], score["moments_agreed"]) == (1, 1)

    def test_nothing_scorable_is_none(self) -> None:
        from custom_components.area_occupancy.activity.tags import score_tags  # noqa: PLC0415

        assert score_tags([], [], _ago(hours=1)) is None
        tag = Tag("a", _ago(hours=2), _ago(hours=1), True)
        assert score_tags([tag], [(_ago(hours=3), None)], dt_util.utcnow()) is None


class TestTagSource:
    """Where each tag came from (#788)."""

    async def test_new_tags_are_manual_and_a_source_survives_a_reload(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        manual = await store.async_save(
            AREA, start=_ago(hours=4), end=_ago(hours=3), occupied=True
        )
        accepted = await store.async_save(
            AREA,
            start=_ago(hours=3),
            end=_ago(hours=2),
            occupied=True,
            activities=["watching_tv"],
            source=SOURCE_ACCEPTED,
        )
        assert manual.source == SOURCE_MANUAL
        assert accepted.as_dict()["source"] == SOURCE_ACCEPTED
        await hass.async_block_till_done()
        reloaded = await TagStore(hass).async_list(AREA)
        assert [t.source for t in reloaded] == [SOURCE_MANUAL, SOURCE_ACCEPTED]

    def test_tags_stored_before_788_read_as_manual(self) -> None:
        raw = {"id": "a", "start": _ago(hours=2), "end": _ago(hours=1)}
        old = Tag.from_dict({**raw, "occupied": True})
        odd = Tag.from_dict({**raw, "occupied": True, "source": "robot"})
        assert old is not None and old.source == SOURCE_MANUAL
        assert odd is not None and odd.source == SOURCE_MANUAL

    async def test_an_unknown_source_is_refused(self, hass: HomeAssistant) -> None:
        with pytest.raises(TagError) as err:
            await TagStore(hass).async_save(
                AREA, start=_ago(hours=2), end=None, occupied=True, source="robot"
            )
        assert err.value.code == "invalid_source"

    async def test_changing_an_accepted_suggestion_makes_it_corrected(
        self, hass: HomeAssistant
    ) -> None:
        store = TagStore(hass)
        start = _ago(hours=3).replace(microsecond=123456)
        end = _ago(hours=2).replace(microsecond=654321)
        tag = await store.async_save(
            AREA,
            start=start,
            end=end,
            occupied=True,
            activities=["watching_tv"],
            source=SOURCE_ACCEPTED,
        )
        # Only the note changed, times back at the page's millisecond
        # precision: still what AOD said.
        noted = await store.async_save(
            AREA,
            tag_id=tag.tag_id,
            start=start.replace(microsecond=123000),
            end=end.replace(microsecond=654000),
            occupied=True,
            activities=["watching_tv"],
            note="film night",
        )
        assert noted.source == SOURCE_ACCEPTED
        fixed = await store.async_save(
            AREA,
            tag_id=tag.tag_id,
            start=start,
            end=end,
            occupied=True,
            activities=["gaming"],
        )
        assert fixed.source == SOURCE_CORRECTED
        # A manual tag edited stays manual.
        manual = await store.async_save(
            AREA, start=_ago(hours=6), end=_ago(hours=5), occupied=True
        )
        edited = await store.async_save(
            AREA,
            tag_id=manual.tag_id,
            start=_ago(hours=6),
            end=_ago(hours=4, minutes=30),
            occupied=False,
        )
        assert edited.source == SOURCE_MANUAL

    def test_accepted_tags_are_scored_apart(self) -> None:
        t0 = _ago(hours=10)
        at = lambda minutes: t0 + timedelta(minutes=minutes)  # noqa: E731
        states = [(at(0), True), (at(60), False)]
        tags = [
            Tag("m", at(0), at(30), True),  # manual, right: 30 min
            Tag("c", at(30), at(90), True, source=SOURCE_CORRECTED),  # 30 right, 30 off
            Tag("a", at(90), at(120), False, source=SOURCE_ACCEPTED),  # 30 right
        ]
        score = score_tags_by_source(tags, states, _ago(hours=1))
        assert score is not None
        assert score["tags"] == 2
        assert score["agreed_seconds"] == 60 * 60
        assert score["false_off_seconds"] == 30 * 60
        assert score["accepted"]["tags"] == 1
        assert score["accepted"]["agreed_seconds"] == 30 * 60

    def test_only_accepted_tags_still_scores_them(self) -> None:
        t0 = _ago(hours=10)
        tag = Tag("a", t0, t0 + timedelta(hours=1), False, source=SOURCE_ACCEPTED)
        score = score_tags_by_source([tag], [(t0, False)], _ago(hours=1))
        assert score is not None
        assert score["tags"] == 0
        assert score["agreement"] is None
        assert score["accepted"]["agreement"] == 1.0
        assert score_tags_by_source([], [], _ago(hours=1)) is None


async def test_a_tag_older_than_a_full_area_is_refused(hass: HomeAssistant) -> None:
    """At the cap, a backfilled tag that would be dropped is refused (#887)."""
    store = TagStore(hass)
    start = _ago(days=6)
    with patch("custom_components.area_occupancy.activity.tags.MAX_TAGS_PER_AREA", 3):
        for i in range(3):
            moment = start + timedelta(minutes=10 + i)
            await store.async_save(AREA, start=moment, end=moment, occupied=True)
        with pytest.raises(TagError) as err:
            await store.async_save(AREA, start=start, end=start, occupied=False)
        assert err.value.code == "full"
        tags = await store.async_list(AREA)
    assert len(tags) == 3
    assert all(t.start > start for t in tags)


async def test_accepted_suggestions_go_before_the_households_own_tags(
    hass: HomeAssistant,
) -> None:
    """At the cap, accepting suggestions never pushes out a hand-made tag (#1066)."""
    store = TagStore(hass)
    start = _ago(days=6)
    with patch("custom_components.area_occupancy.activity.tags.MAX_TAGS_PER_AREA", 3):
        for i, source in enumerate(("manual", "accepted", "accepted", "accepted")):
            moment = start + timedelta(minutes=i)
            await store.async_save(
                AREA, start=moment, end=moment, occupied=True, source=source
            )
        tags = await store.async_list(AREA)
        assert [t.start for t in tags] == [
            start + timedelta(minutes=i) for i in (0, 2, 3)
        ]
        # With only hand-made tags left to drop, the oldest goes, as before.
        for i in range(4, 7):
            moment = start + timedelta(minutes=i)
            await store.async_save(AREA, start=moment, end=moment, occupied=True)
        tags = await store.async_list(AREA)
    assert [t.start for t in tags] == [start + timedelta(minutes=i) for i in (4, 5, 6)]


async def test_a_combine_inside_an_old_tag_at_the_cap_is_refused(
    hass: HomeAssistant,
) -> None:
    """The shared stretch of a split old tag would be dropped: refuse it (#887)."""
    store = TagStore(hass)
    base = _ago(days=5)
    act = next(iter(ACTIVITIES))
    with patch("custom_components.area_occupancy.activity.tags.MAX_TAGS_PER_AREA", 3):
        await store.async_save(
            AREA, start=base, end=base + timedelta(hours=1), occupied=True
        )
        for i in range(2):
            moment = base + timedelta(hours=3 + i)
            await store.async_save(
                AREA, start=moment, end=moment + timedelta(minutes=30), occupied=True
            )
        with pytest.raises(TagError) as err:
            await store.async_save(
                AREA,
                start=base + timedelta(minutes=20),
                end=base + timedelta(minutes=40),
                occupied=True,
                activities=[act],
                overlap=OVERLAP_COMBINE,
            )
        assert err.value.code == "full"
        tags = await store.async_list(AREA)
    assert len(tags) == 3
    assert not any(act in t.activities for t in tags)


async def test_a_combine_spanning_an_old_tag_at_the_cap_is_refused(
    hass: HomeAssistant,
) -> None:
    """The shared stretch would be dropped though a new piece survives."""
    store = TagStore(hass)
    base = _ago(days=5)
    act = next(iter(ACTIVITIES))
    with patch("custom_components.area_occupancy.activity.tags.MAX_TAGS_PER_AREA", 3):
        await store.async_save(
            AREA, start=base, end=base + timedelta(hours=1), occupied=True
        )
        for i in range(2):
            moment = base + timedelta(hours=3 + i)
            await store.async_save(AREA, start=moment, end=moment, occupied=True)
        with pytest.raises(TagError) as err:
            await store.async_save(
                AREA,
                start=base + timedelta(minutes=20),
                end=base + timedelta(hours=2),
                occupied=True,
                activities=[act],
                overlap=OVERLAP_COMBINE,
            )
        assert err.value.code == "full"


async def test_one_failing_area_leaves_the_prompt_summary_working(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """One area's recorder read failing leaves that area out (#888)."""
    client = await _client(hass, coordinator, hass_ws_client)
    areas = [a for a in coordinator.areas.values() if a.config.area_id]
    first = areas[0]

    async def fake(
        _hass: HomeAssistant, area: Any, limit: int | None = 5
    ) -> list[dict[str, Any]]:
        if area is not first:
            raise RuntimeError("recorder down")
        return [_prompt(h, 10, 0.6) for h in range(1, 4)]

    broken = Mock(area_name="Broken", config=Mock(area_id="broken"))
    with (
        patch("custom_components.area_occupancy.panel.page.async_area_prompts", fake),
        patch(
            "custom_components.area_occupancy.panel.page.tagged_areas",
            return_value=[broken, first],
        ),
    ):
        await client.send_json({"id": 1, "type": f"{DOMAIN}/prompts/summary"})
        reply = await client.receive_json()
    assert reply["success"] is True, reply
    assert reply["result"]["areas"] == [
        {"area_id": first.config.area_id, "area_name": first.area_name, "count": 3}
    ]


async def test_one_failing_area_leaves_accuracy_working(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> None:
    """checked_by_you failing for an area gives None there, not an error (#888)."""
    client = await _client(hass, coordinator, hass_ws_client)

    async def fake(_hass: HomeAssistant, _area: Any) -> dict[str, Any] | None:
        raise RuntimeError("recorder down")

    with patch("custom_components.area_occupancy.panel.page.checked_by_you", fake):
        await client.send_json({"id": 1, "type": f"{DOMAIN}/accuracy"})
        reply = await client.receive_json()
    assert reply["success"] is True, reply
    assert reply["result"]["areas"]
    assert all(a["checked_by_you"] is None for a in reply["result"]["areas"])


async def test_service_get_prompts_for_one_area_asks_about_empty_time(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    from custom_components.area_occupancy.service import async_setup_services  # noqa: PLC0415

    load(hass, coordinator)
    await async_setup_services(hass)
    area = coordinator.areas[coordinator.get_area_names()[0]]
    asked: list[str] = []

    async def fake(_hass: HomeAssistant, one: Any) -> list[dict[str, Any]]:
        asked.append(one.area_name)
        return [_prompt(3, 30, 0.3, occupied=False)]

    with patch("custom_components.area_occupancy.service.async_area_prompts", fake):
        reply = await hass.services.async_call(
            DOMAIN,
            "get_prompts",
            {"area_id": area.config.area_id},
            blocking=True,
            return_response=True,
        )

    assert asked == [area.area_name]
    [prompt] = reply["prompts"]
    assert prompt["message"].endswith(": was it really empty?")
    assert prompt["message"].startswith(f"{area.area_name}, ")
