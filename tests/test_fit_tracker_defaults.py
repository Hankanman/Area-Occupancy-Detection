"""Tests for scoring the room tracker against harness truth."""

import numpy as np
import pytest

from scripts.fit_tracker_defaults import _decide, _grade


def test_decision_requires_detection_before_holding() -> None:
    """Intermediate beliefs hold a detected visit without starting one."""
    probabilities = np.array([0.2, 0.5, 0.2, 0.03, 0.029, 0.2, 0.8])

    assert _decide(probabilities, on=0.5, clear=0.03).tolist() == [0, 1, 1, 1, 0, 0, 1]


def test_grade_excludes_detection_delay_short_dropouts_and_uncovered_time() -> None:
    """Only a minute without detection after the first hit counts as a clear."""
    truth = np.array([1] * 20 + [0, 0, 0], dtype=np.int8)
    prediction = np.array(
        [0] * 6 + [1, 1] + [0] * 5 + [1] + [0] * 6 + [1, 1, 1], dtype=np.int8
    )
    covered = np.array([1] * 22 + [0], dtype=np.int8)

    accuracy, recall, phantom_hours, clears = _grade(prediction, truth, covered)

    assert accuracy == pytest.approx(3 / 22)
    assert recall == pytest.approx(3 / 20)
    assert phantom_hours == pytest.approx(20 / 3600)
    assert clears == 1
