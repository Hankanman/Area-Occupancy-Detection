"""Sojourn's survival curve driving live decay: identical to today until it learns."""

from datetime import UTC, datetime, timedelta

from freezegun import freeze_time
import pytest

from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.sojourn import SojournShadow

T0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def test_nothing_learned_is_the_exponential() -> None:
    survival = SojournShadow().survival_function(baseline_half_life=450.0)
    assert survival(0.0) == 1.0
    assert survival(450.0) == pytest.approx(0.5)
    assert survival(900.0) == pytest.approx(0.25)


def test_decay_along_the_baseline_matches_todays_factor() -> None:
    """A PIR with a 90 s timeout and a 450 s half-life, both ways.

    Today: 1.0 until 90 s, then 0.5 ** ((t - 90) / 450). Along the curve:
    S(t) / S(90) = 0.5 ** (t / 450) / 0.5 ** (90 / 450), the same.
    """
    survival = SojournShadow().survival_function(baseline_half_life=450.0)
    with freeze_time(T0):
        today = Decay(half_life=450.0)
        today.start_decay(delay=90)
        learned = Decay(half_life=450.0)
        learned.survival = survival
        learned.start_decay(delay=90)
    for seconds in (60, 90, 300, 540, 1200):
        with freeze_time(T0 + timedelta(seconds=seconds)):
            assert learned.decay_factor == pytest.approx(today.decay_factor), seconds
