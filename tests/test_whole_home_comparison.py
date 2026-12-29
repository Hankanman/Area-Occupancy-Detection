"""Tests for how the whole-home model and today's maths are compared."""

from __future__ import annotations

from datetime import timedelta

from custom_components.area_occupancy.whole_home.comparison import Comparison
from homeassistant.util import dt as dt_util

NOW = dt_util.utcnow()


def _says(occupied: bool) -> dict[str, dict[str, bool]]:
    return {"Kitchen": {"occupied": occupied}}


def test_time_goes_to_what_was_said_when_it_passed() -> None:
    """Each stretch counts for the answers it began with."""
    compared = Comparison()
    assert compared.since is None
    answers = [(False, False), (True, False), (True, True), (False, True)]
    for minute in range(16):
        model, usual = answers[minute // 4]
        compared.add(_says(model), _says(usual), NOW + timedelta(minutes=3 * minute))
    assert compared.since == NOW
    assert compared.rooms["Kitchen"].as_dict() == {
        "both_clear_hours": 0.2,
        "only_model_occupied_hours": 0.2,
        "both_occupied_hours": 0.2,
        "only_usual_occupied_hours": 0.15,
        "model_turned_on": 1,
        "usual_turned_on": 1,
    }


def test_a_pause_or_a_clock_put_back_counts_for_nothing() -> None:
    """Only time that was watched is compared."""
    compared = Comparison()
    for at in (NOW, NOW + timedelta(hours=8), NOW + timedelta(hours=7)):
        compared.add(_says(True), _says(False), at)
    assert compared.rooms["Kitchen"].as_dict()["only_model_occupied_hours"] == 0
