"""Each step of a Bermuda setup: done, to do or blocked (#1109)."""

from typing import Any

import pytest

from custom_components.area_occupancy.integrations.bermuda.setup_steps import (
    bermuda_steps,
)

PROXY = {
    "area_id": "hall",
    "known_from": ["bermuda", "bluetooth"],
    "on_plan": True,
    "floor_id": "eg",
    "problem": None,
}
OFF_PLAN = {**PROXY, "on_plan": False, "floor_id": None}
UPSTAIRS = {**PROXY, "floor_id": "og"}
SCANNER = {**PROXY, "known_from": ["bluetooth"]}
WATCH = {"status": "present", "ticked": True}
ON = {"found": 3, "off": []}
FINISHED: dict[str, Any] = {
    "bermuda": "ready",
    "receivers": [PROXY] * 3,
    "devices": [WATCH],
    "plan": "aod",
    "distances": [ON],
    "positions_possible": True,
}
ORDER = ("bermuda", "receivers", "devices", "people", "placement", "distances", "walk")


@pytest.mark.parametrize(
    ("changed", "statuses"),
    [
        ({}, "done done done done done done open"),
        # Nothing at all yet: only Bermuda and the proxies can be started on.
        (
            {
                "bermuda": "not_installed",
                "receivers": [],
                "devices": [],
                "plan": "none",
                "distances": [],
                "positions_possible": False,
            },
            "todo todo blocked blocked blocked blocked blocked",
        ),
        (
            {"receivers": [], "devices": []},
            "done todo blocked blocked blocked blocked blocked",
        ),
        ({"devices": []}, "done done todo blocked done blocked blocked"),
        # A device Bermuda no longer has was not chosen.
        (
            {"devices": [{"status": "missing", "ticked": True}]},
            "done done todo blocked done blocked blocked",
        ),
        (
            {"devices": [{"status": "present", "ticked": False}]},
            "done done done todo done blocked blocked",
        ),
        # Bermuda down: nothing read from it can be worked on.
        ({"bermuda": "failed"}, "todo done blocked blocked done blocked blocked"),
        ({"plan": "none"}, "done done done done blocked done open"),
        # A spare left unplaced doesn't hold up a floor that has its three.
        ({"receivers": [PROXY] * 3 + [OFF_PLAN]}, "done done done done done done open"),
        (
            {"receivers": [PROXY] * 2 + [OFF_PLAN]},
            "done done done done todo done open",
        ),
        # A scanner Bermuda doesn't name can't help with a position.
        (
            {"receivers": [PROXY] * 2 + [SCANNER]},
            "done done done done todo done open",
        ),
        # Two floors of two are no floor's three.
        (
            {"receivers": [PROXY] * 2 + [UPSTAIRS] * 2},
            "done done done done todo done open",
        ),
        (
            {"receivers": [PROXY] * 3 + [{**PROXY, "problem": "Drawn in the Study"}]},
            "done done done done todo done open",
        ),
        # No area is the receivers step's trouble, not the placement's.
        (
            {
                "receivers": [PROXY] * 3
                + [{**PROXY, "area_id": None, "problem": "It has no area"}]
            },
            "done todo done done done done open",
        ),
        # A walk reads the "Area" sensor, and a proxy's area names a room.
        (
            {"devices": [{"status": "sensor_off", "ticked": True}]},
            "done done done done done done blocked",
        ),
        (
            {"receivers": [{**PROXY, "area_id": None}] * 3},
            "done todo done done done done blocked",
        ),
        ({"positions_possible": False}, "done done done done done blocked open"),
        (
            {"distances": [ON, {"found": 3, "off": [{}]}]},
            "done done done done done todo open",
        ),
        (
            {"distances": [{"found": 2, "off": []}]},
            "done done done done done todo open",
        ),
    ],
)
def test_steps(changed: dict[str, Any], statuses: str) -> None:
    steps = bermuda_steps(**{**FINISHED, **changed})
    assert steps == dict(zip(ORDER, statuses.split(), strict=True))
