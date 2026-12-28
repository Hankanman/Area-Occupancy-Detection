"""Tests for sensor health monitoring."""
# ruff: noqa: SLF001

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, Mock, patch

from freezegun.api import FrozenDateTimeFactory
import pytest

from custom_components.area_occupancy.const import CONF_HEALTH_ENABLED, DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.entity import Entity
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.data.purpose import AreaPurpose
from custom_components.area_occupancy.health.monitor import (
    STUCK_ACTIVE_THRESHOLDS,
    HealthIssue,
    HealthIssueType,
    HealthMonitor,
    SensorHealthRepairs,
    _format_duration_human,
    _issue_id,
    delete_pipeline_repairs,
    stuck_active_threshold,
    suggested_threshold,
)
from custom_components.area_occupancy.learning.analysis import (
    _peak_learned_prior,
    _run_sensor_health_check,
    recheck_thresholds,
    warnable_peak_prior,
)
from custom_components.area_occupancy.utils import evidence_value, sigmoid_probability
from homeassistant.const import STATE_OFF, STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant
from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util
from tests.conftest import create_test_area


def _make_entity(
    entity_id: str,
    input_type: InputType,
    *,
    state: str | None = "off",
    last_updated: datetime | None = None,
    naive_last_updated: bool = False,
    evidence: bool | None = False,
) -> Entity:
    """Create a minimal Entity for health testing.

    When ``naive_last_updated`` is True, the supplied ``last_updated`` is
    stripped of tzinfo before being passed to the constructor. This mirrors
    the SQLite DB-restore path, where ``DateTime(timezone=True)`` columns
    return naive values; ``Entity.__post_init__`` is expected to normalize.
    """
    if last_updated is None:
        last_updated = dt_util.utcnow()
    if naive_last_updated:
        last_updated = last_updated.replace(tzinfo=None)

    entity_type = EntityType(
        input_type=input_type,
        weight=0.5,
        active_states=[STATE_ON],
    )
    return Entity(
        entity_id=entity_id,
        type=entity_type,
        prob_given_true=0.9,
        prob_given_false=0.1,
        decay=Decay(half_life=300),
        state_provider=lambda eid: Mock(state=state) if state is not None else None,
        last_updated=last_updated,
        previous_evidence=evidence,
    )


@pytest.fixture
def mock_hass() -> Generator[Mock]:
    """Create a mock Home Assistant instance with no person entities."""
    hass = Mock()
    hass.states.async_all.return_value = []
    with (
        patch("custom_components.area_occupancy.health.monitor.Store"),
        # It reads registries, which this mock has none of (test_data_feedback).
        patch(
            "custom_components.area_occupancy.health.monitor.own_source",
            return_value=None,
        ),
    ):
        yield hass


@pytest.fixture
def monitor(mock_hass: Mock) -> HealthMonitor:
    """Create a HealthMonitor for testing."""
    return HealthMonitor("test_area", "test_area_id", mock_hass)


# --- Stuck Active Tests ---


class TestStuckActive:
    """Tests for stuck active sensor detection."""

    def test_motion_stuck_active_above_threshold(self, monitor: HealthMonitor) -> None:
        """Motion sensor stuck 'on' for 9h should trigger stuck_active (threshold 8h)."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=9),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_ACTIVE
        assert issues[0].entity_id == "binary_sensor.motion_1"
        assert issues[0].input_type == InputType.MOTION

    def test_motion_stuck_active_below_threshold(self, monitor: HealthMonitor) -> None:
        """Motion sensor stuck 'on' for 4h should NOT trigger (below 8h threshold)."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=4),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert len(issues) == 0

    def test_door_stuck_active_below_threshold(self, monitor: HealthMonitor) -> None:
        """Door sensor open for 24h should NOT trigger (threshold is 48h)."""
        entity = _make_entity(
            "binary_sensor.door_1",
            InputType.DOOR,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=24),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"door_1": entity})

        assert len(issues) == 0

    def test_door_stuck_active_above_threshold(self, monitor: HealthMonitor) -> None:
        """Door sensor open for 50h should trigger (threshold is 48h)."""
        entity = _make_entity(
            "binary_sensor.door_1",
            InputType.DOOR,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=50),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"door_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_ACTIVE

    def test_lock_stuck_active_below_threshold(self, monitor: HealthMonitor) -> None:
        """Lock sensor active (unlocked) for 24h should NOT trigger (threshold is 48h)."""
        entity = _make_entity(
            "lock.front_door",
            InputType.LOCK,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=24),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"lock_1": entity})

        assert len(issues) == 0

    def test_lock_stuck_active_above_threshold(self, monitor: HealthMonitor) -> None:
        """Lock sensor active (unlocked) for 50h should trigger (threshold is 48h)."""
        entity = _make_entity(
            "lock.front_door",
            InputType.LOCK,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=50),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"lock_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_ACTIVE


# --- Stuck Inactive Tests ---


class TestStuckInactive:
    """Tests for stuck inactive sensor detection."""

    def test_motion_inactive_above_threshold(self, monitor: HealthMonitor) -> None:
        """Motion sensor inactive for 8 days should trigger stuck_inactive."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=8),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_INACTIVE

    def test_door_inactive_3_days_no_issue(self, monitor: HealthMonitor) -> None:
        """Door sensor closed for 3 days should NOT trigger (threshold is 14 days)."""
        entity = _make_entity(
            "binary_sensor.door_1",
            InputType.DOOR,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=3),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"door_1": entity})

        assert len(issues) == 0

    def test_appliance_inactive_above_threshold(self, monitor: HealthMonitor) -> None:
        """Appliance inactive for 30 days should trigger (threshold is 28 days)."""
        entity = _make_entity(
            "binary_sensor.oven",
            InputType.APPLIANCE,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=30),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"oven": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_INACTIVE


# --- Unavailable Tests ---


class TestUnavailable:
    """Tests for unavailable sensor detection."""

    def test_unavailable_above_threshold(self, monitor: HealthMonitor) -> None:
        """Entity unavailable for 2h should trigger unavailable issue."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,  # unavailable
            last_updated=dt_util.utcnow() - timedelta(hours=2),
            evidence=None,
        )
        # Simulate the monitor having first seen this entity unavailable 2h
        # ago. ``_check_unavailable`` measures duration from the in-memory
        # mark, not ``entity.last_updated`` — that's the whole point of the
        # startup-race fix. See ``test_unavailable_first_seen_starts_clock``
        # below for the cold-start path.
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=2
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.UNAVAILABLE

    def test_unavailable_below_threshold(self, monitor: HealthMonitor) -> None:
        """Entity unavailable for 30min should NOT trigger (below 1h threshold)."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(minutes=30),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            minutes=30
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert len(issues) == 0

    def test_unavailable_environmental_detected(self, monitor: HealthMonitor) -> None:
        """Environmental sensor unavailable should still be detected."""
        entity = _make_entity(
            "sensor.temperature_1",
            InputType.TEMPERATURE,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=3),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=3
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"temp_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.UNAVAILABLE

    def test_unavailable_first_seen_starts_clock(self, monitor: HealthMonitor) -> None:
        """A freshly-unavailable entity must NOT fire on first observation.

        Regression test for the startup race in issue #455: source
        integrations (Zigbee2MQTT, ESPHome) sometimes load *after* the
        first analysis cycle. ``entity.last_updated`` is persisted from
        the previous session and would be ancient — feeding it into the
        duration calc instantly tripped the 1h threshold, producing a
        flood of false-positive ``sensor_health_unavailable`` repairs.
        """
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(days=14),
            evidence=None,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        # The 14-day-old ``last_updated`` may legitimately produce a
        # ``never_triggered`` issue — that path is unrelated to the
        # startup race. The regression we're guarding here is specifically
        # that ``UNAVAILABLE`` does not fire on first observation.
        assert HealthIssueType.UNAVAILABLE not in {i.issue_type for i in issues}
        assert entity.entity_id in monitor._unavailable_since

    def test_unknown_is_not_offline(self, monitor: HealthMonitor) -> None:
        """``unknown`` is a reachable device with no reading yet.

        Many devices come back from an outage reading ``unknown`` until
        their first report; counting that as offline kept the repair open.
        """
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=STATE_UNKNOWN,
            evidence=None,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert issues == []
        assert entity.entity_id not in monitor._unavailable_since

    def test_unavailable_clock_resets_on_recovery(self, monitor: HealthMonitor) -> None:
        """Recovery clears the in-memory mark so the next outage starts fresh."""
        entity_id = "binary_sensor.motion_1"
        # Seed an old unavailability mark.
        monitor._unavailable_since[entity_id] = dt_util.utcnow() - timedelta(hours=10)

        entity_ok = _make_entity(
            entity_id,
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": entity_ok})

        assert entity_id not in monitor._unavailable_since

    def test_unavailable_clock_pruned_when_entity_vanishes(
        self, monitor: HealthMonitor
    ) -> None:
        """An entity removed from the area drops out of the outage map.

        Otherwise, if the same ``entity_id`` is later re-added (config
        edit, or the same sensor reclassified as no-longer-excluded), the
        first re-observation as unavailable would inherit the old outage
        start and instantly trip the threshold even though it's a brand
        new outage window.
        """
        entity_id = "binary_sensor.removed"
        monitor._unavailable_since[entity_id] = dt_util.utcnow() - timedelta(hours=10)

        # The next health-check pass sees a *different* entity — the
        # removed one is no longer in the area's entities map.
        replacement = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": replacement})

        assert entity_id not in monitor._unavailable_since

    def test_unavailable_clock_pruned_when_entity_excluded(
        self, monitor: HealthMonitor
    ) -> None:
        """Adding an entity to ``excluded_entity_ids`` clears its outage clock."""
        entity_id = "binary_sensor.wasp"
        monitor._unavailable_since[entity_id] = dt_util.utcnow() - timedelta(hours=10)

        entity = _make_entity(
            entity_id,
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=10),
            evidence=None,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"wasp": entity}, excluded_entity_ids={entity_id})

        assert entity_id not in monitor._unavailable_since


# --- Environmental Exclusion Tests ---


class TestEnvironmentalExclusion:
    """Tests that environmental sensors are excluded from stuck checks."""

    def test_temperature_not_stuck_checked(self, monitor: HealthMonitor) -> None:
        """Temperature sensor with old last_updated should NOT trigger stuck."""
        entity = _make_entity(
            "sensor.temperature_1",
            InputType.TEMPERATURE,
            state="22.5",
            last_updated=dt_util.utcnow() - timedelta(days=30),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"temp_1": entity})

        # Should not have stuck issues (environmental excluded from stuck checks)
        stuck_issues = [
            i
            for i in issues
            if i.issue_type
            in (HealthIssueType.STUCK_ACTIVE, HealthIssueType.STUCK_INACTIVE)
        ]
        assert len(stuck_issues) == 0

    def test_humidity_not_stuck_checked(self, monitor: HealthMonitor) -> None:
        """Humidity sensor with old last_updated should NOT trigger stuck."""
        entity = _make_entity(
            "sensor.humidity_1",
            InputType.HUMIDITY,
            state="65.0",
            last_updated=dt_util.utcnow() - timedelta(days=30),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"humidity_1": entity})

        stuck_issues = [
            i
            for i in issues
            if i.issue_type
            in (HealthIssueType.STUCK_ACTIVE, HealthIssueType.STUCK_INACTIVE)
        ]
        assert len(stuck_issues) == 0


# --- Sleep Sensor Exclusion Tests ---


class TestSleepExclusion:
    """Tests that sleep sensors are excluded from all health checks."""

    def test_sleep_sensor_excluded(self, monitor: HealthMonitor) -> None:
        """Sleep sensor should be excluded from all health checks."""
        entity = _make_entity(
            "binary_sensor.sleeping",
            InputType.SLEEP,
            state=None,  # unavailable
            last_updated=dt_util.utcnow() - timedelta(days=30),
            evidence=None,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"sleeping": entity})

        assert len(issues) == 0


# --- Never Triggered Tests ---


class TestNeverTriggered:
    """Tests for never-triggered sensor detection."""

    def test_never_triggered_old_last_updated(self, monitor: HealthMonitor) -> None:
        """A custom sensor idle for over 7 days should be flagged."""
        entity = _make_entity(
            "binary_sensor.oven",
            InputType.CUSTOM_BINARY,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=10),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"oven": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.NEVER_TRIGGERED

    def test_never_triggered_recent_last_updated(self, monitor: HealthMonitor) -> None:
        """Sensor with last_updated <7 days old should NOT trigger."""
        entity = _make_entity(
            "binary_sensor.oven",
            InputType.CUSTOM_BINARY,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=3),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"oven": entity})

        never_triggered = [
            i for i in issues if i.issue_type == HealthIssueType.NEVER_TRIGGERED
        ]
        assert len(never_triggered) == 0

    def test_previously_active_sensor_not_flagged(self, monitor: HealthMonitor) -> None:
        """Sensor with previous_evidence=True should NOT be flagged."""
        entity = _make_entity(
            "binary_sensor.oven",
            InputType.CUSTOM_BINARY,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=10),
            evidence=False,
        )
        # Simulate that the sensor was previously active
        entity.previous_evidence = True
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"oven": entity})

        never_triggered = [
            i for i in issues if i.issue_type == HealthIssueType.NEVER_TRIGGERED
        ]
        assert len(never_triggered) == 0

    def test_type_with_its_own_idle_threshold_is_not_flagged(
        self, monitor: HealthMonitor
    ) -> None:
        """A washing machine used last week is not "never active" (#1208)."""
        entity = _make_entity(
            "binary_sensor.washer",
            InputType.APPLIANCE,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=10),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"washer": entity})

        assert issues == []


# --- Issue Resolution Tests ---


class TestIssueResolution:
    """Tests that issues resolve when sensors recover."""

    def test_issues_clear_when_resolved(self, monitor: HealthMonitor) -> None:
        """Issues should clear when sensors come back to normal."""
        # First check - sensor unavailable (already 5h into the outage)
        entity_unavail = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity_unavail.entity_id] = (
            dt_util.utcnow() - timedelta(hours=5)
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity_unavail})
        assert len(issues) == 1

        # Second check - sensor recovered
        entity_ok = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity_ok})
        assert len(issues) == 0


# --- Repair Issue Tests ---


class TestRepairIssues:
    """Tests for HA repair issue creation and deletion."""

    def test_repair_created_on_issues(self, monitor: HealthMonitor) -> None:
        """Repair issue should be created when health issues are found."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=5
        )
        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            monitor.check_health({"motion_1": entity})

        mock_ir.async_create_issue.assert_called_once()
        call_kwargs = mock_ir.async_create_issue.call_args
        assert call_kwargs.kwargs["translation_key"] == "sensor_health_unavailable"
        assert (
            call_kwargs.kwargs["translation_placeholders"]["entity_id"]
            == "binary_sensor.motion_1"
        )
        assert call_kwargs.kwargs["translation_placeholders"]["area"] == "test_area"

    def test_repair_deleted_when_resolved(self, monitor: HealthMonitor) -> None:
        """Repair issue should be deleted when the problem resolves."""
        # First: create an issue
        entity_bad = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity_bad.entity_id] = dt_util.utcnow() - timedelta(
            hours=5
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": entity_bad})

        # Then: resolve the issue
        entity_ok = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            monitor.check_health({"motion_1": entity_ok})

        mock_ir.async_delete_issue.assert_called_once()

    def test_repair_not_recreated_if_unchanged(self, monitor: HealthMonitor) -> None:
        """Repair issues should still be created each check (idempotent)."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=5
        )
        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            monitor.check_health({"motion_1": entity})
            monitor.check_health({"motion_1": entity})

        # async_create_issue is called on every check (it's idempotent in HA)
        assert mock_ir.async_create_issue.call_count == 2
        # But no deletes since nothing resolved
        mock_ir.async_delete_issue.assert_not_called()


# --- Multiple Issues Tests ---


class TestMultipleIssues:
    """Tests for multiple issues in one area."""

    def test_multiple_issues_aggregated(self, monitor: HealthMonitor) -> None:
        """Multiple issues should be detected and aggregated."""
        entities = {
            "motion_1": _make_entity(
                "binary_sensor.motion_1",
                InputType.MOTION,
                state=None,
                last_updated=dt_util.utcnow() - timedelta(hours=5),
                evidence=None,
            ),
            "door_1": _make_entity(
                "binary_sensor.door_1",
                InputType.DOOR,
                state="on",
                last_updated=dt_util.utcnow() - timedelta(hours=50),
                evidence=True,
            ),
        }
        monitor._unavailable_since["binary_sensor.motion_1"] = (
            dt_util.utcnow() - timedelta(hours=5)
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health(entities)

        assert len(issues) == 2
        issue_types = {i.issue_type for i in issues}
        assert HealthIssueType.UNAVAILABLE in issue_types
        assert HealthIssueType.STUCK_ACTIVE in issue_types


# --- Excluded Entity IDs Tests ---


class TestExcludedEntities:
    """Tests for entity exclusion by ID."""

    def test_excluded_entity_ids_skipped(self, monitor: HealthMonitor) -> None:
        """Entities in excluded set should not be checked."""
        entity = _make_entity(
            "binary_sensor.wasp",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health(
                {"wasp": entity},
                excluded_entity_ids={"binary_sensor.wasp"},
            )

        assert len(issues) == 0


# --- get_issue_for_entity Tests ---


class TestGetIssueForEntity:
    """Tests for the get_issue_for_entity lookup method."""

    def test_returns_issue_when_exists(self, monitor: HealthMonitor) -> None:
        """Should return the issue for a specific entity."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=5
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": entity})

        issue = monitor.get_issue_for_entity("binary_sensor.motion_1")
        assert issue is not None
        assert issue.issue_type == HealthIssueType.UNAVAILABLE

    def test_returns_none_when_healthy(self, monitor: HealthMonitor) -> None:
        """Should return None for a healthy entity."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": entity})

        issue = monitor.get_issue_for_entity("binary_sensor.motion_1")
        assert issue is None


# --- Properties Tests ---


class TestProperties:
    """Tests for HealthMonitor properties."""

    def test_has_critical_issues(self, monitor: HealthMonitor) -> None:
        """has_critical_issues should be True when stuck_active or unavailable."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=10),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": entity})

        assert monitor.has_critical_issues is True

    def test_no_critical_issues_for_inactive(self, monitor: HealthMonitor) -> None:
        """has_critical_issues should be False for only stuck_inactive."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=10),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": entity})

        assert monitor.has_critical_issues is False

    def test_last_check_updated(self, monitor: HealthMonitor) -> None:
        """last_check should be updated after each check."""
        assert monitor.last_check is None
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": entity})

        assert monitor.last_check is not None


# --- Naive last_updated regression tests (PR #446 / issue #445) ---


class TestNaiveLastUpdatedRegression:
    """Regression: naive last_updated must not break health checks.

    Naive datetimes can leak in from SQLite-backed DB restoration —
    ``DateTime(timezone=True)`` columns return naive values on SQLite. The
    ``Entity`` contract is that ``last_updated`` is always tz-aware UTC, so
    ``Entity.__post_init__`` normalizes any naive input via ``to_utc()``.
    These tests pin both ends of that contract: the normalization itself,
    and the consumer-side health checks correctly handling caller-supplied
    naive timestamps.
    """

    def test_post_init_normalizes_naive_last_updated(self) -> None:
        """Construction with a naive last_updated yields tz-aware UTC."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            last_updated=dt_util.utcnow(),
            naive_last_updated=True,
        )
        assert entity.last_updated is not None
        assert entity.last_updated.tzinfo is dt_util.UTC

    def test_check_stuck_sensor_with_naive_input(self, monitor: HealthMonitor) -> None:
        """Stuck-active fires for motion sensor whose caller supplied naive."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=10),
            naive_last_updated=True,
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_ACTIVE

    def test_check_unavailable_with_naive_input(self, monitor: HealthMonitor) -> None:
        """Unavailable fires for entity whose caller supplied naive."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=3),
            naive_last_updated=True,
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=3
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"motion_1": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.UNAVAILABLE

    def test_check_never_triggered_with_naive_input(
        self, monitor: HealthMonitor
    ) -> None:
        """Never-triggered fires for a sensor whose caller supplied naive."""
        entity = _make_entity(
            "binary_sensor.oven",
            InputType.CUSTOM_BINARY,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=10),
            naive_last_updated=True,
            evidence=False,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"oven": entity})

        never_triggered = [
            i for i in issues if i.issue_type == HealthIssueType.NEVER_TRIGGERED
        ]
        assert len(never_triggered) == 1


# --- Pipeline-scope health tests ---


class TestPipelineHealth:
    """Cover pipeline-scope checks emitted by ``check_pipeline_health``."""

    def test_no_issues_when_all_inputs_healthy(self, monitor: HealthMonitor) -> None:
        """Healthy inputs produce no pipeline issues."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,  # mature area
                has_global_prior=True,
                last_analysis_duration_ms=2_000.0,
                correlation_failure_count=0,
                correlatable_entity_count=10,
            )
        assert issues == []

    def test_insufficient_priors_after_grace_period(
        self, monitor: HealthMonitor
    ) -> None:
        """Mature area with no global prior triggers insufficient_priors."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 14,  # 14 days
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.INSUFFICIENT_PRIORS
        assert issues[0].entity_id is None

    def test_insufficient_priors_within_grace_period(
        self, monitor: HealthMonitor
    ) -> None:
        """Young area with no prior is *not* flagged — still warming up."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 3,  # 3 days
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        assert issues == []

    def test_stale_prior_recalculation_flagged(self, monitor: HealthMonitor) -> None:
        """A prior that stopped recalculating is flagged even though it exists.

        Regression test for #520 Bug A (the silent freeze): before the fix,
        ``has_global_prior=True`` alone meant this check never fired again,
        no matter how long recalculation had actually stopped. 30h since
        the last successful calculation clears the 25h staleness threshold
        (``PRIOR_RECALCULATION_STALE_THRESHOLD``).
        """
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
                last_prior_calculation_hours_ago=30.0,
            )
        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.INSUFFICIENT_PRIORS
        assert "recalculated" in issues[0].details

    def test_recent_prior_recalculation_not_flagged(
        self, monitor: HealthMonitor
    ) -> None:
        """A prior recalculated within the staleness threshold is not flagged."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
                last_prior_calculation_hours_ago=2.0,
            )
        assert issues == []

    def test_stale_prior_recalculation_unknown_recency_not_flagged(
        self, monitor: HealthMonitor
    ) -> None:
        """A prior with no calculation timestamp (legacy data) is not flagged.

        We can't tell how stale it is, so this deliberately doesn't fire —
        matches the existing has_global_prior=True/no-timestamp case that
        predates #520.
        """
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
                last_prior_calculation_hours_ago=None,
            )
        assert issues == []

    def test_stored_stale_cache_repair_is_cleared(self, hass: HomeAssistant) -> None:
        """A repair an older release stored for the retired cache goes (#842)."""
        repair_id = "pipeline_health_lounge_stale_intervals_cache"
        ir.async_create_issue(
            hass,
            DOMAIN,
            repair_id,
            is_fixable=False,
            severity=ir.IssueSeverity.ERROR,
            translation_key="pipeline_health_stale_intervals_cache",
        )
        monitor = HealthMonitor("Lounge", "lounge", hass)

        issues = monitor.check_pipeline_health(
            area_age_hours=24 * 30,
            has_global_prior=True,
            last_analysis_duration_ms=None,
            correlation_failure_count=0,
            correlatable_entity_count=0,
        )

        assert issues == []
        assert ir.async_get(hass).async_get_issue(DOMAIN, repair_id) is None

    def test_slow_analysis_above_threshold(self, monitor: HealthMonitor) -> None:
        """Last analysis past the 3-minute threshold triggers slow_analysis."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=240_000.0,  # 4 minutes
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        types = {i.issue_type for i in issues}
        assert HealthIssueType.SLOW_ANALYSIS in types

    def test_slow_analysis_below_threshold(self, monitor: HealthMonitor) -> None:
        """A 45s analysis cycle no longer trips the (now 3-minute) threshold."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=45_000.0,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        assert HealthIssueType.SLOW_ANALYSIS not in {i.issue_type for i in issues}

    def test_correlation_failures_above_ratio(self, monitor: HealthMonitor) -> None:
        """≥50% correlatable entities failed → correlation_failures."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=6,
                correlatable_entity_count=10,
            )
        types = {i.issue_type for i in issues}
        assert HealthIssueType.CORRELATION_FAILURES in types

    def test_correlation_failures_below_ratio(self, monitor: HealthMonitor) -> None:
        """Failures under the 50% ratio are tolerated."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=3,
                correlatable_entity_count=10,
            )
        assert issues == []

    def test_correlation_failures_zero_correlatable(
        self, monitor: HealthMonitor
    ) -> None:
        """No correlatable entities → no failures issue (avoid div by zero)."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 30,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        assert issues == []

    def test_correlation_failures_within_grace_period(
        self, monitor: HealthMonitor
    ) -> None:
        """Warm-up window suppresses correlation_failures (issue #455).

        ``CORRELATION_FAILURE_ERRORS`` includes soft "not enough data yet"
        states like ``no_occupied_intervals`` and ``too_few_samples`` that
        are the *expected* outcome on a fresh install. Firing during warm-up
        produces a repair the user can't action — gate on the same grace
        period used for ``insufficient_priors``.
        """
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 3,  # 3 days — inside 7d grace
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=8,
                correlatable_entity_count=10,
            )
        assert issues == []

    def test_correlation_failures_unknown_age(self, monitor: HealthMonitor) -> None:
        """Unknown area age (e.g. DB read failed) suppresses the issue."""
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_pipeline_health(
                area_age_hours=None,
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=8,
                correlatable_entity_count=10,
            )
        assert HealthIssueType.CORRELATION_FAILURES not in {
            i.issue_type for i in issues
        }

    def test_pipeline_issues_use_distinct_repair_id_namespace(
        self, monitor: HealthMonitor
    ) -> None:
        """Pipeline issues are registered with the ``pipeline_health_*`` prefix."""
        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            monitor.check_pipeline_health(
                area_age_hours=24 * 14,
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )

        mock_ir.async_create_issue.assert_called_once()
        call = mock_ir.async_create_issue.call_args
        repair_id = call.args[2]
        assert repair_id.startswith("pipeline_health_")
        assert call.kwargs["translation_key"] == "pipeline_health_insufficient_priors"

    def test_pipeline_issues_merge_with_sensor_issues(
        self, monitor: HealthMonitor
    ) -> None:
        """Sensor issues from check_health survive a check_pipeline_health pass."""
        sensor_entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=3),
            evidence=None,
        )
        monitor._unavailable_since[sensor_entity.entity_id] = (
            dt_util.utcnow() - timedelta(hours=3)
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"motion_1": sensor_entity})
            issues = monitor.check_pipeline_health(
                area_age_hours=24 * 14,
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        types = {i.issue_type for i in issues}
        assert HealthIssueType.UNAVAILABLE in types  # from check_health
        assert HealthIssueType.INSUFFICIENT_PRIORS in types  # from pipeline check

    def test_pipeline_issues_clear_when_condition_resolves(
        self, monitor: HealthMonitor
    ) -> None:
        """A previously-flagged pipeline issue must drop out when its condition resolves.

        Regression: an earlier implementation copied the entire ``self._issues``
        list into the new run, so an issue whose check no longer fires would
        survive as a ghost entry on every subsequent call.
        """
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            # First pass: priors missing → insufficient_priors fires.
            first = monitor.check_pipeline_health(
                area_age_hours=24 * 14,
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
            assert HealthIssueType.INSUFFICIENT_PRIORS in {i.issue_type for i in first}

            # Second pass: priors now learned, no other anomalies →
            # insufficient_priors must clear.
            second = monitor.check_pipeline_health(
                area_age_hours=24 * 14,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        assert second == []


# --- Duration formatter ---


class TestFormatDurationHuman:
    """Cover the adaptive duration formatter used by pipeline placeholders."""

    @pytest.mark.parametrize(
        ("hours", "expected"),
        [
            # Sub-minute → seconds. A 30-second slow_analysis would have
            # collapsed to "0" under the previous str(round(hours)) pattern.
            (30 / 3600, "30s"),
            (0.0, "0s"),
            (59 / 3600, "59s"),
            # Minutes
            (5 / 60, "5m"),
            (59 / 60, "59m"),
            # Hours
            (1.0, "1h"),
            (12.0, "12h"),
            (23.9, "23h"),
            # Days (>= 24h)
            (24.0, "1d"),
            (24 * 7, "7d"),
            (24 * 14, "14d"),
        ],
    )
    def test_adaptive_units(self, hours: float, expected: str) -> None:
        assert _format_duration_human(hours) == expected


# --- Pipeline placeholder formatting ---


class TestPipelinePlaceholderFormatting:
    """Pipeline issues must populate placeholders with the adaptive format."""

    def test_pipeline_duration_uses_adaptive_format(
        self, monitor: HealthMonitor
    ) -> None:
        """A 14-day insufficient_priors duration is rendered as '14d'."""
        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            monitor.check_pipeline_health(
                area_age_hours=24 * 14,
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )

        mock_ir.async_create_issue.assert_called_once()
        placeholders = mock_ir.async_create_issue.call_args.kwargs[
            "translation_placeholders"
        ]
        assert placeholders["duration"] == "14d"


class TestClearAllIssues:
    """``clear_all_issues`` removes every active issue without losing context.

    Used by the integration-level ``health_enabled`` toggle: when the user
    disables health monitoring, existing repairs disappear immediately but
    in-memory state needed if they re-enable (the ``_unavailable_since``
    clock) is preserved so we don't instantly re-trip.
    """

    def test_clear_deletes_all_active_issues(self, monitor: HealthMonitor) -> None:
        """Every tracked issue id is deleted from the HA registry."""
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=5
        )
        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            monitor.check_health({"motion_1": entity})
            assert monitor._sensor_repairs._active_issue_ids  # sanity
            monitor.clear_all_issues()

        assert mock_ir.async_delete_issue.call_count == 1
        assert monitor._sensor_repairs._active_issue_ids == set()
        assert monitor.issues == []

    def test_clear_is_no_op_when_no_active_issues(self, monitor: HealthMonitor) -> None:
        """No registry calls when there's nothing to clear."""
        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            monitor.clear_all_issues()
        mock_ir.async_delete_issue.assert_not_called()

    def test_clear_preserves_unavailable_clock(self, monitor: HealthMonitor) -> None:
        """``_unavailable_since`` is intentionally not reset (vs. ``cleanup``).

        This is what differentiates ``clear_all_issues`` from ``cleanup``:
        toggling health monitoring off and back on must not make
        currently-unavailable sensors instantly trip the threshold.
        """
        monitor._unavailable_since["sensor.foo"] = dt_util.utcnow()
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.clear_all_issues()
        assert "sensor.foo" in monitor._unavailable_since


class TestStickyIgnore:
    """User-ignored repair issues must survive condition flaps.

    Regression for #463: deleting an issue when its condition cleared
    also wiped HA's ``dismissed_version`` (the field
    ``IssueRegistry.async_ignore`` sets to the current HA version when
    the user clicks Ignore), so when the condition recurred — TV
    unavailable again the next night — a fresh issue appeared and the
    Ignore was silently forgotten.
    """

    @staticmethod
    def _patch_ir(ignored: bool):
        """Return a context-manager-style mock for the ``ir`` module.

        Sets ``dismissed_version`` to a fake version string when
        ``ignored`` is ``True`` (matching what ``IssueRegistry.async_ignore``
        does at runtime) and ``None`` otherwise.
        """
        mock_ir = Mock()
        mock_entry = Mock()
        mock_entry.dismissed_version = "2026.5.0" if ignored else None
        mock_ir.async_get.return_value.async_get_issue.return_value = mock_entry
        return mock_ir

    def _seed_unavailable_issue(self, monitor: HealthMonitor) -> str:
        """Run one check that raises an unavailable issue; return its id."""
        entity = _make_entity(
            "binary_sensor.tv",
            InputType.MEDIA,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=5
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            monitor.check_health({"tv": entity})
        assert monitor._sensor_repairs._active_issue_ids, (
            "seed step must register an issue"
        )
        return next(iter(monitor._sensor_repairs._active_issue_ids))

    def test_ignored_issue_is_not_deleted_when_condition_clears(
        self, monitor: HealthMonitor
    ) -> None:
        """If HA marks the issue ignored, condition-clear must not delete."""
        self._seed_unavailable_issue(monitor)

        entity_ok = _make_entity(
            "binary_sensor.tv",
            InputType.MEDIA,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        mock_ir = self._patch_ir(ignored=True)
        with patch("custom_components.area_occupancy.health.monitor.ir", mock_ir):
            monitor.check_health({"tv": entity_ok})

        mock_ir.async_delete_issue.assert_not_called()

    def test_ignored_issue_stays_in_active_set(self, monitor: HealthMonitor) -> None:
        """Tracking the ignored id forward avoids spurious 'new' logs on recurrence."""
        issue_id = self._seed_unavailable_issue(monitor)

        entity_ok = _make_entity(
            "binary_sensor.tv",
            InputType.MEDIA,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        mock_ir = self._patch_ir(ignored=True)
        with patch("custom_components.area_occupancy.health.monitor.ir", mock_ir):
            monitor.check_health({"tv": entity_ok})

        assert issue_id in monitor._sensor_repairs._active_issue_ids

    def test_non_ignored_resolved_issue_is_deleted(
        self, monitor: HealthMonitor
    ) -> None:
        """Sanity: behavior is unchanged for issues the user never ignored."""
        self._seed_unavailable_issue(monitor)

        entity_ok = _make_entity(
            "binary_sensor.tv",
            InputType.MEDIA,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        mock_ir = self._patch_ir(ignored=False)
        with patch("custom_components.area_occupancy.health.monitor.ir", mock_ir):
            monitor.check_health({"tv": entity_ok})

        mock_ir.async_delete_issue.assert_called_once()
        assert monitor._sensor_repairs._active_issue_ids == set()

    def test_recurring_condition_is_idempotent_for_ignored_issue(
        self, monitor: HealthMonitor
    ) -> None:
        """When the condition recurs after an ignored flap, no 'new issue' fires.

        Without keeping the ignored id in ``_active_issue_ids``, the next
        cycle that re-triggers the condition would compute the id as a
        member of ``current - active`` and emit a fresh warning log even
        though HA already silenced it. This guards the log behavior so
        the integration stays quiet in ignored-issue steady state.
        """
        issue_id = self._seed_unavailable_issue(monitor)

        # Flap: clear with the ignore flag present.
        entity_ok = _make_entity(
            "binary_sensor.tv",
            InputType.MEDIA,
            state="off",
            last_updated=dt_util.utcnow(),
            evidence=False,
        )
        with patch(
            "custom_components.area_occupancy.health.monitor.ir",
            self._patch_ir(ignored=True),
        ):
            monitor.check_health({"tv": entity_ok})

        # Recurrence: condition is back, ignore flag still set.
        entity_unavail = _make_entity(
            "binary_sensor.tv",
            InputType.MEDIA,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=5),
            evidence=None,
        )
        monitor._unavailable_since[entity_unavail.entity_id] = (
            dt_util.utcnow() - timedelta(hours=5)
        )
        with (
            patch(
                "custom_components.area_occupancy.health.monitor.ir",
                self._patch_ir(ignored=True),
            ),
            patch(
                "custom_components.area_occupancy.health.monitor._LOGGER"
            ) as mock_logger,
        ):
            monitor.check_health({"tv": entity_unavail})

        # No "New sensor health issues" warning — the id was already tracked.
        warning_messages = [c.args[0] for c in mock_logger.warning.call_args_list]
        assert not any("New sensor health issues" in msg for msg in warning_messages), (
            warning_messages
        )
        assert issue_id in monitor._sensor_repairs._active_issue_ids


class TestSanerDefaults:
    """Regression guards on the tightened defaults shipped for #463 / #468."""

    def test_motion_default_is_eight_hours(self) -> None:
        """Motion stuck-active default must stay at 8h to silence #465/#468."""
        assert STUCK_ACTIVE_THRESHOLDS[InputType.MOTION] == timedelta(hours=8)

    def teststuck_active_threshold_unmultiplied_for_social(self) -> None:
        """SOCIAL areas use the base threshold (multiplier 1.0)."""
        assert stuck_active_threshold(InputType.MOTION, AreaPurpose.SOCIAL) == (
            timedelta(hours=8)
        )

    def teststuck_active_threshold_unmultiplied_for_none(self) -> None:
        """An unset purpose also yields the base threshold."""
        assert stuck_active_threshold(InputType.MOTION, None) == timedelta(hours=8)

    @pytest.mark.parametrize(
        ("purpose", "expected_hours"),
        [
            (AreaPurpose.SLEEPING, 48),  # 8h × 6
            (AreaPurpose.RELAXING, 32),  # 8h × 4
            (AreaPurpose.WORKING, 24),  # 8h × 3
        ],
    )
    def test_purpose_multipliers_extend_motion_threshold(
        self, purpose: AreaPurpose, expected_hours: int
    ) -> None:
        """Purposes where long active periods are normal get longer thresholds."""
        assert stuck_active_threshold(InputType.MOTION, purpose) == timedelta(
            hours=expected_hours
        )


class TestPurposeAwareStuckActive:
    """End-to-end check: a sleeping-area monitor doesn't trip on 12h of motion."""

    def test_sleeping_area_skips_stuck_active_at_twelve_hours(
        self, mock_hass: Mock
    ) -> None:
        """12h is past the base 8h threshold but inside the 48h SLEEPING window."""
        monitor = HealthMonitor(
            "bedroom", "bedroom_id", mock_hass, purpose=AreaPurpose.SLEEPING
        )
        entity = _make_entity(
            "binary_sensor.bedroom_mmwave",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=12),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"mmwave": entity})

        assert issues == []

    def test_sleeping_area_still_trips_above_multiplied_threshold(
        self, mock_hass: Mock
    ) -> None:
        """49h crosses the 48h SLEEPING threshold and still flags."""
        monitor = HealthMonitor(
            "bedroom", "bedroom_id", mock_hass, purpose=AreaPurpose.SLEEPING
        )
        entity = _make_entity(
            "binary_sensor.bedroom_mmwave",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=49),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"mmwave": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_ACTIVE

    def test_social_area_trips_at_nine_hours(self, mock_hass: Mock) -> None:
        """SOCIAL uses the base 8h threshold so 9h still trips (regression guard)."""
        monitor = HealthMonitor(
            "lounge", "lounge_id", mock_hass, purpose=AreaPurpose.SOCIAL
        )
        entity = _make_entity(
            "binary_sensor.lounge_motion",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=9),
            evidence=True,
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"lounge_motion": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.STUCK_ACTIVE


class TestMediaPlayerUnavailableExempt:
    """`media_player.*` unavailable is normal (TV off); skip the repair (#466)."""

    def test_media_player_unavailable_two_hours_is_not_flagged(
        self, monitor: HealthMonitor
    ) -> None:
        """A TV unavailable for 2h must not generate an UNAVAILABLE issue."""
        entity = _make_entity(
            "media_player.tv",
            InputType.MEDIA,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=2),
            evidence=None,
        )
        # Even if some prior cycle had marked it unavailable, the exempt
        # path must clear that tracking and return no issue.
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=2
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"tv": entity})

        assert issues == []
        assert "media_player.tv" not in monitor._unavailable_since

    def test_non_media_player_unavailable_still_flagged(
        self, monitor: HealthMonitor
    ) -> None:
        """A regular binary_sensor unavailable for 2h still flags (regression guard)."""
        entity = _make_entity(
            "binary_sensor.contact",
            InputType.DOOR,
            state=None,
            last_updated=dt_util.utcnow() - timedelta(hours=2),
            evidence=None,
        )
        monitor._unavailable_since[entity.entity_id] = dt_util.utcnow() - timedelta(
            hours=2
        )
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            issues = monitor.check_health({"contact": entity})

        assert len(issues) == 1
        assert issues[0].issue_type == HealthIssueType.UNAVAILABLE


class TestAwayFromHome:
    """Inactivity alerts pause while nobody is home and restart on return (#485)."""

    @staticmethod
    def _home(
        mock_hass: Mock, count: str | None, persons: tuple[str, ...] = ("home",)
    ) -> None:
        mock_hass.states.get.side_effect = lambda eid: (
            Mock(state=count) if eid == "zone.home" and count is not None else None
        )
        mock_hass.states.async_all.side_effect = lambda domain: (
            [Mock(state=s) for s in persons] if domain == "person" else []
        )

    @staticmethod
    def _idle_motion(days: float) -> Entity:
        return _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=days),
            evidence=False,
        )

    def _check(self, monitor: HealthMonitor, entity: Entity) -> list:
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            return monitor.check_health({"motion_1": entity})

    def test_no_inactivity_alerts_while_nobody_is_home(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Ten idle days (threshold 7) raise nothing while zone.home is 0."""
        self._home(mock_hass, "0")

        assert self._check(monitor, self._idle_motion(10)) == []

    def test_a_state_change_judges_who_is_home_as_the_check_did(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Away, then tracking lost: the check runs as home, and so does a change.

        The last usable reading still says away. Judging a state change by
        that took down the idle repair the hourly check had just raised, and
        the next check raised it again.
        """
        entity = self._idle_motion(10)
        self._home(mock_hass, "0")
        self._check(monitor, entity)
        self._home(mock_hass, "0", persons=("unknown",))
        assert [i.issue_type for i in self._check(monitor, entity)] == [
            HealthIssueType.STUCK_INACTIVE
        ]

        with patch("custom_components.area_occupancy.health.monitor.ir") as mock_ir:
            assert not monitor.entity_changed(entity)

        mock_ir.async_delete_issue.assert_not_called()
        assert monitor.get_issue_for_entity(entity.entity_id) is not None

    def test_stuck_active_is_still_reported_while_away(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """A sensor stuck on in an empty house is more suspicious, not less."""
        self._home(mock_hass, "0")
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=9),
            evidence=True,
        )

        issues = self._check(monitor, entity)

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_ACTIVE]

    def test_idleness_counts_from_the_return(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Back from a trip, the clock restarts rather than alerting at once."""
        self._home(mock_hass, "0")
        self._check(monitor, self._idle_motion(10))
        self._home(mock_hass, "2")

        assert self._check(monitor, self._idle_motion(10)) == []

        # Seven days after the return, the threshold is genuinely crossed.
        monitor._home_returned_at = dt_util.utcnow() - timedelta(days=8)
        issues = self._check(monitor, self._idle_motion(10))
        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_someone_home_throughout_behaves_as_before(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """zone.home changing between non-zero counts does not reset the clock."""
        self._home(mock_hass, "1")
        self._check(monitor, self._idle_motion(8))
        self._home(mock_hass, "2")

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_without_zone_home_behaves_as_before(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        self._home(mock_hass, None)

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_zone_home_zero_without_persons_is_not_away(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """No person entities: zone.home reads 0, and alerts still fire."""
        self._home(mock_hass, "0", persons=())

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_zone_home_zero_with_untracked_persons_is_not_away(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Every person unknown or unavailable is no tracking, not an empty house."""
        self._home(mock_hass, "0", persons=("unknown", "unavailable"))

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_zone_home_that_is_not_a_count_is_not_away(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """A zone.home state that is no count (unknown) is no reading, not an empty house."""
        self._home(mock_hass, "unknown")

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_reported_since_is_the_return(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """The issue's start matches its duration: the return, not pre-trip."""
        self._home(mock_hass, "2")
        returned = dt_util.utcnow() - timedelta(days=8)
        monitor._home_returned_at = returned

        issues = self._check(monitor, self._idle_motion(10))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]
        assert issues[0].since == returned
        assert issues[0].duration_hours == pytest.approx(8 * 24, abs=0.1)


class TestAwayModeEntity:
    """A boolean entity says when the household is away, instead of person tracking."""

    ENTITY = "input_boolean.vacation_mode"

    @staticmethod
    def _states(
        mock_hass: Mock,
        *,
        away: str | None = None,
        zone_count: str | None = None,
        persons: tuple[str, ...] = (),
    ) -> None:
        """Set what the away entity, ``zone.home`` and the person entities read."""
        readings = {}
        if away is not None:
            readings[TestAwayModeEntity.ENTITY] = away
        if zone_count is not None:
            readings["zone.home"] = zone_count
        mock_hass.states.get.side_effect = lambda eid: (
            Mock(state=readings[eid]) if eid in readings else None
        )
        mock_hass.states.async_all.side_effect = lambda domain: (
            [Mock(state=s) for s in persons] if domain == "person" else []
        )

    @staticmethod
    def _idle_motion(days: float) -> Entity:
        return _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=days),
            evidence=False,
        )

    def _check(
        self,
        monitor: HealthMonitor,
        entity: Entity,
        away_entity: str | None = ENTITY,
    ) -> list:
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            return monitor.check_health({"e": entity}, away_entity=away_entity)

    def test_stuck_inactive_pauses_while_the_entity_is_on(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Ten idle days (threshold 7) raise nothing, with no person entities at all."""
        self._states(mock_hass, away="on")

        assert self._check(monitor, self._idle_motion(10)) == []

    def test_never_triggered_pauses_while_the_entity_is_on(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """A custom sensor idle for ten days (threshold 7) raises nothing."""
        self._states(mock_hass, away="on")
        oven = _make_entity(
            "binary_sensor.oven",
            InputType.CUSTOM_BINARY,
            state="off",
            last_updated=dt_util.utcnow() - timedelta(days=10),
            evidence=False,
        )

        assert self._check(monitor, oven) == []

    def test_inactivity_alerts_run_while_the_entity_is_off(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        self._states(mock_hass, away="off")

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_stuck_active_is_still_reported_while_away(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """A sensor stuck on in an empty house is more suspicious, not less."""
        self._states(mock_hass, away="on")
        entity = _make_entity(
            "binary_sensor.motion_1",
            InputType.MOTION,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=9),
            evidence=True,
        )

        issues = self._check(monitor, entity)

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_ACTIVE]

    def test_entity_off_overrides_zone_home_reading_nobody_home(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Phones say the house is empty, the entity says it isn't: the entity wins."""
        self._states(mock_hass, away="off", zone_count="0", persons=("not_home",))

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_entity_on_overrides_zone_home_reading_someone_home(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """A house-sitter is in and the owners' phones are home-zone; entity says away."""
        self._states(mock_hass, away="on", zone_count="2", persons=("home", "home"))

        assert self._check(monitor, self._idle_motion(10)) == []

    def test_entity_is_ignored_when_it_is_not_configured(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Person tracking still decides when no away entity is passed in."""
        self._states(mock_hass, away="on", zone_count="2", persons=("home",))

        issues = self._check(monitor, self._idle_motion(8), away_entity=None)

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    @pytest.mark.parametrize("state", ["unavailable", "unknown", None])
    def test_unusable_entity_does_not_fall_back_to_person_tracking(
        self, monitor: HealthMonitor, mock_hass: Mock, state: str | None
    ) -> None:
        """Unavailable, unknown, or gone: alerts run as before, even with zone.home at 0."""
        self._states(mock_hass, away=state, zone_count="0", persons=("not_home",))

        issues = self._check(monitor, self._idle_motion(8))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_idleness_counts_from_the_return(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Back from a trip, the clock restarts rather than alerting at once."""
        self._states(mock_hass, away="on")
        self._check(monitor, self._idle_motion(10))
        self._states(mock_hass, away="off")

        assert self._check(monitor, self._idle_motion(10)) == []

        # Seven days after the return, the threshold is genuinely crossed.
        monitor._home_returned_at = dt_util.utcnow() - timedelta(days=8)
        issues = self._check(monitor, self._idle_motion(10))
        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]

    def test_the_return_is_still_seen_after_an_outage_of_the_entity(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """Away, the entity drops out for a check, then reads off: that is the return."""
        self._states(mock_hass, away="on")
        self._check(monitor, self._idle_motion(10))
        self._states(mock_hass, away="unavailable")
        self._check(monitor, self._idle_motion(10))
        self._states(mock_hass, away="off")

        assert self._check(monitor, self._idle_motion(10)) == []
        assert monitor._home_returned_at is not None

    def test_reported_since_is_the_return(
        self, monitor: HealthMonitor, mock_hass: Mock
    ) -> None:
        """The issue's start matches its duration: the return, not pre-trip."""
        self._states(mock_hass, away="off")
        returned = dt_util.utcnow() - timedelta(days=8)
        monitor._home_returned_at = returned

        issues = self._check(monitor, self._idle_motion(10))

        assert [i.issue_type for i in issues] == [HealthIssueType.STUCK_INACTIVE]
        assert issues[0].since == returned
        assert issues[0].duration_hours == pytest.approx(8 * 24, abs=0.1)


class TestStuckSensorsStopCounting:
    """A sensor flagged stuck active is a repair, not evidence.

    Live report: ``media_player.kitchen`` sat paused for 25h, was flagged
    stuck_active, and still held the Kitchen at 50-60% in an empty house.
    """

    @staticmethod
    def _stuck_media(state: dict[str, str]) -> Entity:
        entity = _make_entity(
            "media_player.kitchen",
            InputType.MEDIA,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=25),
            evidence=True,
        )
        entity.state_provider = lambda eid: Mock(state=state["value"])
        return entity

    @staticmethod
    def _check(monitor: HealthMonitor, entity: Entity, *, ignored: bool) -> None:
        with patch(
            "custom_components.area_occupancy.health.monitor.ir",
            TestStickyIgnore._patch_ir(ignored),
        ):
            monitor.check_health({"kitchen": entity})

    def test_flagged_sensor_contributes_nothing(self, monitor: HealthMonitor) -> None:
        """With its only active sensor stuck, the area sits at its prior."""
        entity = self._stuck_media({"value": "on"})

        self._check(monitor, entity, ignored=False)

        assert entity.stuck_since == entity.last_updated
        assert entity.is_stuck
        assert evidence_value(entity) == 0.0
        assert sigmoid_probability({entity.entity_id: entity}, prior=0.228) == (
            pytest.approx(0.228)
        )

    def test_ignored_repair_keeps_it_counting(self, monitor: HealthMonitor) -> None:
        """Ignoring the repair says the long activity is real."""
        entity = self._stuck_media({"value": "on"})

        self._check(monitor, entity, ignored=True)

        assert entity.stuck_since is None
        assert evidence_value(entity) == 1.0

    def test_release_counts_again_without_a_decay(self, monitor: HealthMonitor) -> None:
        """The stuck stretch never counted, so its end starts no decay."""
        state = {"value": "on"}
        entity = self._stuck_media(state)
        self._check(monitor, entity, ignored=False)

        state["value"] = "off"
        entity.has_new_evidence()

        assert not entity.is_stuck
        assert entity.stuck_since is None
        assert not entity.decay.is_decaying
        assert evidence_value(entity) == 0.0

        state["value"] = "on"
        entity.has_new_evidence()
        assert evidence_value(entity) == 1.0


class TestPriorAboveThreshold:
    """A learned prior that reaches the threshold stands, with a repair."""

    @staticmethod
    def _pipeline(monitor: HealthMonitor, peak, threshold):
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            return monitor.check_pipeline_health(
                area_age_hours=None,
                has_global_prior=True,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
                peak_prior=peak,
                threshold=threshold,
            )

    @pytest.mark.parametrize(
        ("peak", "expected"),
        [
            (0.5634, 0.62),
            (0.56, 0.61),
            (0.9, 0.95),
            (0.94, 0.99),
            (0.95, None),
            (0.99, None),
        ],
    )
    def test_suggested_threshold(self, peak: float, expected: float | None) -> None:
        """Five points above the peak, rounded up; none past 99%.

        Probability tops out at 99%, so a higher threshold would stop the
        area ever reading occupied.
        """
        if expected is None:
            assert suggested_threshold(peak) is None
            return
        assert suggested_threshold(peak) == pytest.approx(expected)

    def test_peak_at_threshold_raises_a_repair(self, monitor: HealthMonitor) -> None:
        issues = self._pipeline(monitor, (0.5634, "Monday 18:00"), 0.5)

        assert [i.issue_type for i in issues] == [HealthIssueType.PRIOR_ABOVE_THRESHOLD]
        assert issues[0].details == (
            "Busiest time: Monday 18:00. Learned chance someone is there: 56%. "
            "Occupancy threshold: 50%. Raise the threshold to 62% to stop this."
        )
        # The same number, for the Occupancy page's one-click fix (#824).
        assert issues[0].suggested_threshold == pytest.approx(0.62)

    def test_no_workable_threshold_says_so(self, monitor: HealthMonitor) -> None:
        """A 97% peak can't be cleared by any usable threshold."""
        issues = self._pipeline(monitor, (0.97, "Sunday 03:00"), 0.5)
        assert issues[0].suggested_threshold is None

        assert issues[0].details == (
            "Busiest time: Sunday 03:00. Learned chance someone is there: 97%. "
            "Occupancy threshold: 50%. The room is occupied at that time almost "
            "every week, so no threshold can stop this and still let sensors "
            "mark it occupied."
        )

    def test_equal_whole_percents_show_a_decimal(self, monitor: HealthMonitor) -> None:
        """#586: "60%, at or above the 60% threshold" read as a contradiction."""
        issues = self._pipeline(monitor, (0.6034, "Friday 06:00"), 0.6)

        assert issues[0].details == (
            "Busiest time: Friday 06:00. Learned chance someone is there: 60.3%. "
            "Occupancy threshold: 60.0%. Raise the threshold to 66% to stop this."
        )

    def test_a_stuck_sensor_is_not_ground_truth(
        self, monitor: HealthMonitor, coordinator: AreaOccupancyCoordinator
    ) -> None:
        entity = TestStuckSensorsStopCounting._stuck_media({"value": "on"})
        area = Mock()
        area.entities.entities = {"kitchen": entity}
        area.config.sensors.motion_timeout = 300
        with patch.object(coordinator.room_trackers, "media_readings", return_value={}):
            truth = coordinator.ground_truth
            assert truth.label("kitchen", area, dt_util.utcnow())
            TestStuckSensorsStopCounting._check(monitor, entity, ignored=False)
            assert not truth.label("kitchen", area, dt_util.utcnow())

    def test_peak_below_threshold_is_fine(self, monitor: HealthMonitor) -> None:
        assert self._pipeline(monitor, (0.49, "Monday 18:00"), 0.5) == []

    @pytest.mark.parametrize(
        ("peak", "expected"),
        [
            (0.58, 0.62),  # up a little: 62% still clears it
            (0.54, 0.62),  # down a little
            (0.62, 0.67),  # 62% no longer clears it
            (0.51, 0.56),  # five points or more too high by now
        ],
    )
    def test_the_suggestion_holds_still(
        self, monitor: HealthMonitor, peak: float, expected: float
    ) -> None:
        """The peak moves a little daily; the advice doesn't follow (#1117)."""
        self._pipeline(monitor, (0.5634, "Monday 18:00"), 0.5)
        issues = self._pipeline(monitor, (peak, "Monday 18:00"), 0.5)

        assert issues[0].suggested_threshold == pytest.approx(expected)
        assert f"Raise the threshold to {expected * 100:.0f}%" in issues[0].details

    def test_a_saved_threshold_settles_it_at_once(self, hass: HomeAssistant) -> None:
        """The page's fix clears the warning and its repair (#1117)."""
        monitor = HealthMonitor("Study", "study", hass)
        peak = (0.5634, "Monday 18:00")
        repair = _issue_id(
            monitor._area_id, None, HealthIssueType.PRIOR_ABOVE_THRESHOLD
        )
        registry = ir.async_get(hass)
        # Before the first full check, nothing is touched.
        monitor.recheck_threshold(peak, 0.5)
        assert monitor.issues == []

        monitor.check_pipeline_health(
            area_age_hours=None,
            has_global_prior=True,
            last_analysis_duration_ms=600_000.0,
            correlation_failure_count=0,
            correlatable_entity_count=0,
            peak_prior=peak,
            threshold=0.5,
        )
        assert registry.async_get_issue(DOMAIN, repair) is not None
        since = monitor.issues[-1].since

        monitor.recheck_threshold(peak, 0.55)  # Not enough: still there.
        assert monitor.issues[-1].since == since

        monitor.recheck_threshold(peak, 0.62)
        # The others wait for the hourly check.
        assert [i.issue_type for i in monitor.issues] == [HealthIssueType.SLOW_ANALYSIS]
        assert registry.async_get_issue(DOMAIN, repair) is None

        monitor.recheck_threshold(peak, 0.5)  # Lowered again: back at once.
        assert registry.async_get_issue(DOMAIN, repair) is not None

    def test_an_ignored_warning_stays_ignored(self, hass: HomeAssistant) -> None:
        """Settled and back again, the user's Ignore still holds (#1117)."""
        monitor = HealthMonitor("Study", "study", hass)
        peak = (0.5634, "Monday 18:00")
        repair = _issue_id("study", None, HealthIssueType.PRIOR_ABOVE_THRESHOLD)
        registry = ir.async_get(hass)
        monitor.check_pipeline_health(
            area_age_hours=None,
            has_global_prior=True,
            last_analysis_duration_ms=None,
            correlation_failure_count=0,
            correlatable_entity_count=0,
            peak_prior=peak,
            threshold=0.5,
        )
        ir.async_ignore_issue(hass, DOMAIN, repair, True)

        monitor.recheck_threshold(peak, 0.62)
        assert monitor.issues == []
        monitor.recheck_threshold(peak, 0.5)

        assert registry.async_get_issue(DOMAIN, repair).dismissed_version is not None

    def test_the_recheck_reads_each_area(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Each area's own peak and threshold; nothing with health off (#1117)."""
        area = coordinator.get_area(coordinator.get_area_names()[0])
        area.prior.global_prior = 0.9
        area.config.threshold = 0.37
        monitor = area._health_monitor = Mock()
        config = type(coordinator.integration_config)
        with patch.object(area, "room_tracker", return_value=None):
            with patch.object(config, "health_enabled", new=False):
                recheck_thresholds(coordinator)
            monitor.recheck_threshold.assert_not_called()
            with patch.object(config, "health_enabled", new=True):
                recheck_thresholds(coordinator)
            monitor.recheck_threshold.assert_called_once_with(
                _peak_learned_prior(area), 0.37
            )

    def test_no_warning_on_the_room_tracker(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The tracker stands in for the prior, so a high one is fine (#1117)."""
        area = coordinator.get_area(coordinator.get_area_names()[0])
        area.prior.global_prior = 0.9
        with patch.object(area, "room_tracker", return_value=None):
            assert warnable_peak_prior(area) is not None
        with patch.object(area, "room_tracker", return_value=Mock()):
            assert warnable_peak_prior(area) is None

    def test_peak_learned_prior_finds_the_slot(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Eight weeks at 0.9 on Sunday 18:00 against a 0.3 global.

        Shrunk: (8 * 0.9 + 2 * 0.3) / 10 = 0.78; combined:
        sigmoid(0.6 * logit(0.3) + 0.4 * logit(0.78)) = 0.49948. Every other
        slot is unlearned and sits at the global 0.3.
        """
        area = coordinator.get_area(coordinator.get_area_names()[0])
        area.prior.global_prior = 0.3
        area.prior._cached_time_priors = {(6, 18): 0.9}
        area.prior._cached_time_prior_points = {(6, 18): 8}

        peak, slot = _peak_learned_prior(area)

        assert peak == pytest.approx(0.49948, abs=1e-5)
        assert slot == "Sunday 18:00"


class TestRepairsClearOnRecovery:
    """A sensor's repair goes the moment the sensor recovers.

    Real states, issue registry and coordinator state listener, with the
    hourly check run as the analysis pipeline runs it. Before, a repair only
    went at the next hourly check; a sensor that came back ``unknown`` stayed
    offline; a stuck TV that resumed playing stayed stuck, and muted; and a
    sensor back from a long outage was reported idle for the outage.
    """

    MOTION = "binary_sensor.motion"
    TV = "media_player.tv"

    @staticmethod
    def _repair_id(
        coordinator: AreaOccupancyCoordinator,
        entity_id: str,
        issue_type: HealthIssueType,
    ) -> str:
        return _issue_id(
            coordinator.get_area(coordinator.get_area_names()[0]).config.area_id,
            entity_id,
            issue_type,
        )

    @staticmethod
    def _repair(hass: HomeAssistant, issue_id: str) -> ir.IssueEntry | None:
        return ir.async_get(hass).async_get_issue(DOMAIN, issue_id)

    @staticmethod
    async def _listen(coordinator: AreaOccupancyCoordinator) -> None:
        """Track the area's sensors from their current states, as setup does."""
        area = coordinator.get_area(coordinator.get_area_names()[0])
        await coordinator.source_entities.async_track(area.entities.entity_ids)
        for entity in area.entities.entities.values():
            entity.has_new_evidence()

    @staticmethod
    async def _set(
        hass: HomeAssistant, entity_id: str, state: str, **attributes: str
    ) -> None:
        hass.states.async_set(entity_id, state, attributes)
        await hass.async_block_till_done()

    async def _offline_repair(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> str:
        """Leave the motion sensor offline across two hours of hourly checks."""
        await self._listen(coordinator)
        await self._set(hass, self.MOTION, STATE_UNAVAILABLE)
        await _run_sensor_health_check(coordinator)
        freezer.tick(timedelta(hours=2))
        await _run_sensor_health_check(coordinator)
        issue_id = self._repair_id(
            coordinator, self.MOTION, HealthIssueType.UNAVAILABLE
        )
        assert self._repair(hass, issue_id) is not None
        return issue_id

    async def test_offline_repair_goes_when_the_sensor_returns(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        coordinator = coordinator_with_sensors
        issue_id = await self._offline_repair(hass, coordinator, freezer)

        await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")

        assert self._repair(hass, issue_id) is None
        monitor = coordinator.get_area(coordinator.get_area_names()[0]).health_monitor
        assert monitor.get_issue_for_entity(self.MOTION) is None

    async def test_offline_repair_goes_when_the_sensor_returns_unknown(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """Back, but with no reading yet: reachable, so not offline."""
        coordinator = coordinator_with_sensors
        issue_id = await self._offline_repair(hass, coordinator, freezer)

        await self._set(hass, self.MOTION, STATE_UNKNOWN, device_class="motion")

        assert self._repair(hass, issue_id) is None

    async def test_resolving_a_repair_refreshes_the_area(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """Coming back inactive is no new evidence, but the health sensor moves."""
        coordinator = coordinator_with_sensors
        await self._offline_repair(hass, coordinator, freezer)
        coordinator._setup_complete = True

        with patch.object(coordinator, "async_refresh", new=AsyncMock()) as refresh:
            await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")

        refresh.assert_awaited_once()

    async def test_stuck_repair_goes_when_the_sensor_changes_state(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        coordinator = coordinator_with_sensors
        area = coordinator.get_area(coordinator.get_area_names()[0])
        await self._listen(coordinator)  # the motion sensor is on
        threshold = stuck_active_threshold(InputType.MOTION, area.purpose.purpose)
        freezer.tick(threshold + timedelta(hours=1))
        await _run_sensor_health_check(coordinator)
        issue_id = self._repair_id(
            coordinator, self.MOTION, HealthIssueType.STUCK_ACTIVE
        )
        assert self._repair(hass, issue_id) is not None

        await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")

        assert self._repair(hass, issue_id) is None

    async def test_stuck_tv_that_resumes_playing_counts_again(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """Paused to playing changes the state, though not the evidence."""
        coordinator = coordinator_with_sensors
        area = coordinator.get_area(coordinator.get_area_names()[0])
        await self._set(hass, self.TV, "paused", device_class="tv")
        await self._listen(coordinator)
        threshold = stuck_active_threshold(InputType.MEDIA, area.purpose.purpose)
        freezer.tick(threshold + timedelta(hours=1))
        await _run_sensor_health_check(coordinator)
        issue_id = self._repair_id(coordinator, self.TV, HealthIssueType.STUCK_ACTIVE)
        tv = area.entities.get_entity(self.TV)
        assert self._repair(hass, issue_id) is not None
        assert evidence_value(tv) == 0.0

        await self._set(hass, self.TV, "playing", device_class="tv")

        assert self._repair(hass, issue_id) is None
        assert evidence_value(tv) == 1.0
        # Nor does the next hourly check flag it again.
        await _run_sensor_health_check(coordinator)
        assert self._repair(hass, issue_id) is None

    async def test_back_from_a_long_outage_is_not_idle(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """Idle three days, offline five: not "hasn't triggered for 8 days".

        An offline sensor could not trigger, so its idleness counts from its
        return, not from before the outage.
        """
        coordinator = coordinator_with_sensors
        await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")
        await self._listen(coordinator)
        freezer.tick(timedelta(days=3))
        await self._set(hass, self.MOTION, STATE_UNAVAILABLE)
        await _run_sensor_health_check(coordinator)
        freezer.tick(timedelta(days=5))
        await _run_sensor_health_check(coordinator)
        assert self._repair(
            hass,
            self._repair_id(coordinator, self.MOTION, HealthIssueType.UNAVAILABLE),
        )

        await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")
        await _run_sensor_health_check(coordinator)

        for issue_type in (
            HealthIssueType.UNAVAILABLE,
            HealthIssueType.STUCK_INACTIVE,
            HealthIssueType.NEVER_TRIGGERED,
        ):
            issue_id = self._repair_id(coordinator, self.MOTION, issue_type)
            assert self._repair(hass, issue_id) is None, issue_type

    async def test_a_short_outage_leaves_idleness_counting(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """A ten-minute blip after eight idle days is not a fresh start."""
        coordinator = coordinator_with_sensors
        await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")
        await self._listen(coordinator)
        freezer.tick(timedelta(days=8))
        await self._set(hass, self.MOTION, STATE_UNAVAILABLE)
        freezer.tick(timedelta(minutes=10))
        await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")

        await _run_sensor_health_check(coordinator)

        issue_id = self._repair_id(
            coordinator, self.MOTION, HealthIssueType.STUCK_INACTIVE
        )
        assert self._repair(hass, issue_id) is not None

    async def test_a_state_change_never_raises_a_repair(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """Raising stays with the hourly check; the outage counts from the change."""
        coordinator = coordinator_with_sensors
        await self._listen(coordinator)
        await self._set(hass, self.MOTION, STATE_UNAVAILABLE)
        freezer.tick(timedelta(hours=2))
        await self._set(hass, self.MOTION, STATE_UNAVAILABLE, reason="still gone")
        issue_id = self._repair_id(
            coordinator, self.MOTION, HealthIssueType.UNAVAILABLE
        )
        assert self._repair(hass, issue_id) is None

        await _run_sensor_health_check(coordinator)

        assert self._repair(hass, issue_id) is not None
        issue = coordinator.get_area(
            coordinator.get_area_names()[0]
        ).health_monitor.get_issue_for_entity(self.MOTION)
        assert issue is not None
        assert issue.duration_hours == 2.0

    async def test_ignored_repair_stays_ignored_when_the_sensor_returns(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """The state-change path keeps the sticky ignore (#473) intact."""
        coordinator = coordinator_with_sensors
        issue_id = await self._offline_repair(hass, coordinator, freezer)
        ir.async_ignore_issue(hass, DOMAIN, issue_id, True)

        await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")

        repair = self._repair(hass, issue_id)
        assert repair is not None
        assert repair.dismissed_version is not None

    @pytest.mark.parametrize(
        ("virtual", "health_enabled", "followed"),
        [(False, True, True), (True, True, False), (False, False, False)],
        ids=["monitored", "virtual_sensor", "monitoring_off"],
    )
    async def test_which_changes_the_monitor_follows(
        self,
        hass: HomeAssistant,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        virtual: bool,
        health_enabled: bool,
        followed: bool,
    ) -> None:
        """Not the area's own virtual sensors, nor with monitoring off."""
        coordinator = coordinator_with_sensors
        area = coordinator.get_area(coordinator.get_area_names()[0])
        if virtual:
            area.sleep_entity_id = self.MOTION
        coordinator.config_entry.options = {CONF_HEALTH_ENABLED: health_enabled}
        await self._listen(coordinator)

        with patch.object(
            area.health_monitor, "entity_changed", return_value=False
        ) as entity_changed:
            await self._set(hass, self.MOTION, STATE_OFF, device_class="motion")

        assert entity_changed.called is followed


class TestPipelineRepairsSurviveTheSensorCheck:
    """The hourly sensor check leaves pipeline repairs alone.

    It used to drop them, deleting each one every hour only for the
    pipeline check a few steps later to raise it again as new.
    """

    async def test_pipeline_repair_is_not_deleted_and_raised_again(
        self, hass: HomeAssistant
    ) -> None:
        monitor = HealthMonitor("Lounge", "lounge", hass)
        monitor.check_pipeline_health(
            area_age_hours=None,
            has_global_prior=True,
            last_analysis_duration_ms=10_000_000.0,
            correlation_failure_count=0,
            correlatable_entity_count=0,
        )
        issue_id = _issue_id("lounge", None, HealthIssueType.SLOW_ANALYSIS)
        registry = ir.async_get(hass)
        created = registry.async_get_issue(DOMAIN, issue_id).created

        monitor.check_health({})

        repair = registry.async_get_issue(DOMAIN, issue_id)
        assert repair is not None
        assert repair.created == created
        assert [issue.issue_type for issue in monitor.issues] == [
            HealthIssueType.SLOW_ANALYSIS
        ]


class TestPipelineRepairsAcrossARestart:
    """A restart must not delete a stored pipeline repair and raise it again.

    The monitor starts with no pipeline issues in memory, so the first sensor
    check used to resolve the repair stored before the restart, and the
    pipeline check seconds later raised it again as new, moving its created
    time to the restart.
    """

    SLOW = {
        "area_age_hours": None,
        "has_global_prior": True,
        "last_analysis_duration_ms": 10_000_000.0,
        "correlation_failure_count": 0,
        "correlatable_entity_count": 0,
    }

    async def test_the_first_sensor_check_leaves_the_stored_repair(
        self, hass: HomeAssistant
    ) -> None:
        before = HealthMonitor("Lounge", "lounge", hass)
        before.check_pipeline_health(**self.SLOW)
        issue_id = _issue_id("lounge", None, HealthIssueType.SLOW_ANALYSIS)
        registry = ir.async_get(hass)
        created = registry.async_get_issue(DOMAIN, issue_id).created

        # A restart: the new monitor knows only what the registry stored.
        after = HealthMonitor("Lounge", "lounge", hass)
        after.check_health({})

        assert registry.async_get_issue(DOMAIN, issue_id) is not None
        assert issue_id in after._active_issue_ids

        after.check_pipeline_health(**self.SLOW)
        assert registry.async_get_issue(DOMAIN, issue_id).created == created

    async def test_a_cleared_condition_is_still_resolved_after_a_restart(
        self, hass: HomeAssistant
    ) -> None:
        HealthMonitor("Lounge", "lounge", hass).check_pipeline_health(**self.SLOW)
        issue_id = _issue_id("lounge", None, HealthIssueType.SLOW_ANALYSIS)
        registry = ir.async_get(hass)

        after = HealthMonitor("Lounge", "lounge", hass)
        after.check_health({})
        after.check_pipeline_health(**{**self.SLOW, "last_analysis_duration_ms": 1.0})

        assert registry.async_get_issue(DOMAIN, issue_id) is None


class TestPipelineIssuesKeepTheirFirstSeenTime:
    """A lasting pipeline issue shows how long it has lasted, not a fresh start."""

    CALL = {
        "area_age_hours": None,
        "has_global_prior": True,
        "last_analysis_duration_ms": 1.0,
        "correlation_failure_count": 0,
        "correlatable_entity_count": 0,
        "peak_prior": (0.64, "Sunday 23:00"),
        "threshold": 0.5,
    }

    async def test_since_and_duration_carry_forward(
        self, hass: HomeAssistant, freezer: FrozenDateTimeFactory
    ) -> None:
        monitor = HealthMonitor("Bedroom", "bedroom", hass)
        first = monitor.check_pipeline_health(**self.CALL)[0]
        assert first.duration_hours == 0.0

        freezer.tick(timedelta(hours=3))
        second = monitor.check_pipeline_health(**self.CALL)[0]

        assert second.since == first.since
        assert second.duration_hours == pytest.approx(3.0, abs=0.1)

    async def test_a_cleared_issue_starts_again_when_it_returns(
        self, hass: HomeAssistant, freezer: FrozenDateTimeFactory
    ) -> None:
        monitor = HealthMonitor("Bedroom", "bedroom", hass)
        first = monitor.check_pipeline_health(**self.CALL)[0]

        freezer.tick(timedelta(hours=1))
        assert monitor.check_pipeline_health(**{**self.CALL, "peak_prior": None}) == []

        freezer.tick(timedelta(hours=1))
        again = monitor.check_pipeline_health(**self.CALL)[0]

        assert again.since > first.since
        assert again.duration_hours == 0.0


class TestFirstSeenSurvivesARestart:
    """The repair registry remembers when an issue was first raised."""

    CALL = TestPipelineIssuesKeepTheirFirstSeenTime.CALL

    async def test_a_restarted_monitor_takes_the_registered_time(
        self, hass: HomeAssistant, freezer: FrozenDateTimeFactory
    ) -> None:
        before = HealthMonitor("Bedroom", "bedroom", hass)
        first = before.check_pipeline_health(**self.CALL)[0]

        freezer.tick(timedelta(hours=30))
        after = HealthMonitor("Bedroom", "bedroom", hass)
        after.check_health({})
        again = after.check_pipeline_health(**self.CALL)[0]

        assert again.since == first.since
        assert again.duration_hours == pytest.approx(30.0, abs=0.1)

    async def test_a_new_issue_with_no_stored_repair_starts_now(
        self, hass: HomeAssistant
    ) -> None:
        issue = HealthMonitor("Bedroom", "bedroom", hass).check_pipeline_health(
            **self.CALL
        )[0]
        assert issue.duration_hours == 0.0


class TestPipelineRepairAge:
    """A repair reports the age of its current occurrence (#683)."""

    CALL = TestPipelineIssuesKeepTheirFirstSeenTime.CALL

    async def test_an_ignored_repair_that_recurs_starts_again(
        self, hass: HomeAssistant, freezer: FrozenDateTimeFactory
    ) -> None:
        monitor = HealthMonitor("Bedroom", "bedroom", hass)
        first = monitor.check_pipeline_health(**self.CALL)[0]
        issue_id = _issue_id("bedroom", None, HealthIssueType.PRIOR_ABOVE_THRESHOLD)
        ir.async_ignore_issue(hass, DOMAIN, issue_id, True)

        freezer.tick(timedelta(hours=2))
        assert monitor.check_pipeline_health(**{**self.CALL, "peak_prior": None}) == []
        registry = ir.async_get(hass)
        assert registry.async_get_issue(DOMAIN, issue_id) is not None  # Ignore kept

        freezer.tick(timedelta(hours=5))
        again = monitor.check_pipeline_health(**self.CALL)[0]

        # Before: since was the first occurrence and the age 7 h, healthy gap
        # included.
        assert again.since > first.since
        assert again.duration_hours == 0.0
        assert registry.async_get_issue(DOMAIN, issue_id).dismissed_version

        freezer.tick(timedelta(hours=1))
        later = monitor.check_pipeline_health(**self.CALL)[0]
        assert later.since == again.since
        assert later.duration_hours == pytest.approx(1.0, abs=0.1)

    async def test_an_unload_keeps_the_repair_and_its_age(
        self, hass: HomeAssistant, freezer: FrozenDateTimeFactory
    ) -> None:
        before = HealthMonitor("Bedroom", "bedroom", hass)
        first = before.check_pipeline_health(**self.CALL)[0]
        issue_id = _issue_id("bedroom", None, HealthIssueType.PRIOR_ABOVE_THRESHOLD)

        before.cleanup(delete_repairs=False)
        assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is not None

        freezer.tick(timedelta(hours=4))
        after = HealthMonitor("Bedroom", "bedroom", hass)
        again = after.check_pipeline_health(**self.CALL)[0]

        # Before: the unload deleted the repair, so the age restarted at 0.
        assert again.since == first.since
        assert again.duration_hours == pytest.approx(4.0, abs=0.1)

    async def test_removing_the_area_deletes_its_repairs(
        self, hass: HomeAssistant
    ) -> None:
        monitor = HealthMonitor("Bedroom", "bedroom", hass)
        monitor.check_pipeline_health(**self.CALL)
        issue_id = _issue_id("bedroom", None, HealthIssueType.PRIOR_ABOVE_THRESHOLD)

        monitor.cleanup()

        assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is None

    async def test_removing_an_area_spares_a_similarly_named_one(
        self, hass: HomeAssistant
    ) -> None:
        """Removing ``bedroom`` must not touch ``bedroom_2``'s repairs."""
        HealthMonitor("Bedroom 2", "bedroom_2", hass).check_pipeline_health(**self.CALL)
        other = _issue_id("bedroom_2", None, HealthIssueType.PRIOR_ABOVE_THRESHOLD)
        ir.async_ignore_issue(hass, DOMAIN, other, True)

        delete_pipeline_repairs(hass, "bedroom")

        # Before: the "pipeline_health_bedroom_" prefix matched bedroom_2 too.
        entry = ir.async_get(hass).async_get_issue(DOMAIN, other)
        assert entry is not None
        assert entry.dismissed_version is not None


class TestSharedSensorRepairs:
    """A shared input has one repair while each room retains its diagnosis."""

    SENSOR = "binary_sensor.shared_motion"

    @staticmethod
    def _monitors(hass: HomeAssistant) -> tuple[HealthMonitor, HealthMonitor]:
        """Create two room monitors using one sensor repair publisher."""
        repairs = SensorHealthRepairs(hass)
        return (
            HealthMonitor("Kitchen", "kitchen", hass, sensor_repairs=repairs),
            HealthMonitor("Hall", "hall", hass, sensor_repairs=repairs),
        )

    @staticmethod
    def _repairs(hass: HomeAssistant) -> list[ir.IssueEntry]:
        """Return sensor repairs without including per-room pipeline issues."""
        return [
            entry
            for (domain, issue_id), entry in ir.async_get(hass).issues.items()
            if domain == DOMAIN and issue_id.startswith("sensor_health_")
        ]

    @classmethod
    def _entity(
        cls,
        *,
        hours: int = 9,
        state: str = "on",
        input_type: InputType = InputType.MOTION,
    ) -> Entity:
        """Build a shared sensor with a controlled state and evidence age."""
        return _make_entity(
            cls.SENSOR,
            input_type,
            state=state,
            last_updated=dt_util.utcnow() - timedelta(hours=hours),
            evidence=state == "on",
        )

    @pytest.mark.parametrize(
        ("state", "hours", "input_type", "issue_type"),
        [
            ("on", 9, InputType.MOTION, HealthIssueType.STUCK_ACTIVE),
            ("off", 8 * 24, InputType.MOTION, HealthIssueType.STUCK_INACTIVE),
            ("off", 8 * 24, InputType.CUSTOM_BINARY, HealthIssueType.NEVER_TRIGGERED),
            ("unavailable", 2, InputType.MOTION, HealthIssueType.UNAVAILABLE),
        ],
    )
    async def test_one_repair_and_warning_per_sensor(
        self,
        hass: HomeAssistant,
        caplog: pytest.LogCaptureFixture,
        state: str,
        hours: int,
        input_type: InputType,
        issue_type: HealthIssueType,
    ) -> None:
        """Repeated room checks update one repair and announce a problem once."""
        monitors = self._monitors(hass)
        for _ in range(2):
            for monitor in monitors:
                entity = self._entity(hours=hours, state=state, input_type=input_type)
                if state == "unavailable":
                    monitor._unavailable_since[self.SENSOR] = entity.last_updated
                assert [
                    i.issue_type for i in monitor.check_health({self.SENSOR: entity})
                ] == [issue_type]
                assert monitor.issue_count == 1
        repairs = self._repairs(hass)
        assert len(repairs) == 1
        assert repairs[0].translation_key == f"sensor_health_{issue_type}"
        assert repairs[0].translation_placeholders["area"] == "Hall, Kitchen"
        assert sum("New sensor health issues" in r.message for r in caplog.records) == 1

    @pytest.mark.parametrize("action", ["recover", "exclude", "remove", "disable"])
    async def test_one_room_cannot_clear_another_rooms_repair(
        self, hass: HomeAssistant, action: str
    ) -> None:
        """Withdrawing one room leaves the other room's repair intact."""
        kitchen, hall = self._monitors(hass)
        for monitor in (kitchen, hall):
            monitor.check_health({self.SENSOR: self._entity()})
        created = self._repairs(hass)[0].created

        if action == "recover":
            assert kitchen.entity_changed(self._entity(hours=0, state="off"))
        elif action == "exclude":
            kitchen.check_health({self.SENSOR: self._entity()}, {self.SENSOR})
        elif action == "remove":
            kitchen.cleanup()
        else:
            kitchen.clear_all_issues()

        repairs = self._repairs(hass)
        assert len(repairs) == 1
        assert repairs[0].created == created
        assert repairs[0].translation_placeholders["area"] == "Hall"
        assert hall.issue_count == 1
        hall.cleanup()
        assert self._repairs(hass) == []

    async def test_distinct_sensors_still_have_distinct_repairs(
        self, hass: HomeAssistant
    ) -> None:
        """Consolidation groups rooms for a sensor without combining different sensors."""
        kitchen, hall = self._monitors(hass)
        kitchen.check_health({self.SENSOR: self._entity()})
        other = self._entity()
        other.entity_id = "binary_sensor.other_motion"
        hall.check_health({other.entity_id: other})
        assert {
            r.translation_placeholders["entity_id"] for r in self._repairs(hass)
        } == {self.SENSOR, other.entity_id}

    async def test_different_thresholds_keep_local_evidence_and_health(
        self, hass: HomeAssistant
    ) -> None:
        """Room-specific thresholds still decide whether an input counts as evidence."""
        kitchen, bedroom = self._monitors(hass)
        bedroom._purpose = AreaPurpose.SLEEPING
        first, second = self._entity(), self._entity()
        kitchen.check_health({self.SENSOR: first})
        bedroom.check_health({self.SENSOR: second})
        assert first.is_stuck
        assert not second.is_stuck
        assert kitchen.issue_count == 1
        assert bedroom.issue_count == 0
        assert self._repairs(hass)[0].translation_placeholders["area"] == "Kitchen"
        kitchen.cleanup()
        assert self._repairs(hass) == []

    async def test_different_findings_show_only_the_most_urgent(
        self, hass: HomeAssistant
    ) -> None:
        """A lower-priority finding becomes visible when the more urgent one clears."""
        kitchen, hall = self._monitors(hass)
        active = self._entity(hours=8 * 24)
        inactive = self._entity(hours=8 * 24)
        inactive.type.active_states = ["off"]
        kitchen.check_health({self.SENSOR: active})
        hall.check_health({self.SENSOR: inactive})
        assert [r.translation_key for r in self._repairs(hass)] == [
            "sensor_health_stuck_active"
        ]
        assert hall.issues[0].issue_type == HealthIssueType.STUCK_INACTIVE
        kitchen.check_health({})
        assert [r.translation_key for r in self._repairs(hass)] == [
            "sensor_health_stuck_inactive"
        ]

    async def test_ignore_survives_recovery_restart_and_room_removal(
        self, hass: HomeAssistant, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A saved Ignore applies across rooms and remains sticky after recovery."""
        monitors = self._monitors(hass)
        for monitor in monitors:
            monitor.check_health({self.SENSOR: self._entity()})
        repair_id = self._repairs(hass)[0].issue_id
        ir.async_ignore_issue(hass, DOMAIN, repair_id, True)
        for monitor in monitors:
            monitor.check_health({self.SENSOR: self._entity(hours=0, state="off")})

        # New runtime objects rediscover the saved ignore, even if the sensor
        # is healthy on their first check after a restart.
        monitors = self._monitors(hass)
        caplog.clear()
        for monitor in monitors:
            monitor.check_health({self.SENSOR: self._entity(hours=0, state="off")})
        for monitor in monitors:
            entity = self._entity()
            monitor.check_health({self.SENSOR: entity})
            assert not entity.is_stuck
        monitors[0].cleanup()
        repairs = self._repairs(hass)
        assert len(repairs) == 1
        assert repairs[0].dismissed_version is not None
        assert not any("New sensor health issues" in r.message for r in caplog.records)
        monitors[1].clear_all_issues()
        assert self._repairs(hass) == []

    async def test_ignore_and_outage_follow_a_renamed_sensor(
        self, hass: HomeAssistant, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Ignored under its old entity id, a warning stays ignored (#1086)."""
        new = "binary_sensor.renamed"
        monitors = self._monitors(hass)
        repairs = monitors[0]._sensor_repairs
        # Ignored while shown, and one saved from an earlier problem.
        for monitor in monitors:
            monitor.check_health({self.SENSOR: self._entity()})
        ir.async_ignore_issue(hass, DOMAIN, self._repairs(hass)[0].issue_id, True)
        saved = f"sensor_health_{self.SENSOR}_{HealthIssueType.UNAVAILABLE}"
        repairs._ignored_issue_ids.add(saved)
        since = dt_util.utcnow() - timedelta(hours=3)
        monitors[0]._unavailable_since[self.SENSOR] = since
        monitors[0]._back_online_at[self.SENSOR] = since
        caplog.clear()

        for monitor in monitors:
            monitor.rename_entity(self.SENSOR, new)
        repairs.rename_entity(self.SENSOR, new)

        def one_ignored_repair() -> bool:
            (repair,) = self._repairs(hass)
            return new in repair.issue_id and repair.dismissed_version is not None

        assert one_ignored_repair()
        assert monitors[0].issues[0].entity_id == new
        assert monitors[0]._unavailable_since == {new: since}
        assert monitors[0]._back_online_at == {new: since}
        assert monitors[0]._entity_ids == {new}
        assert all(ids == {new} for ids in repairs._entities.values())
        assert repairs.is_ignored(f"sensor_health_{new}_{HealthIssueType.UNAVAILABLE}")
        assert not repairs.is_ignored(saved)
        for monitor in monitors:
            entity = self._entity()
            entity.entity_id = new
            monitor.check_health({new: entity})
        assert one_ignored_repair()
        assert not any("New sensor health issues" in r.message for r in caplog.records)

    async def test_a_rename_before_the_first_check_leaves_other_warnings(
        self, hass: HomeAssistant
    ) -> None:
        """After a restart nothing is known yet; that isn't "all is well"."""
        other = self._entity()
        other.entity_id = "binary_sensor.other_motion"
        monitor, _ = self._monitors(hass)
        monitor.check_health({self.SENSOR: self._entity(), other.entity_id: other})
        before = {r.issue_id for r in self._repairs(hass)}
        assert len(before) == 2

        monitor, _ = self._monitors(hass)
        new = "binary_sensor.renamed"
        monitor.rename_entity(self.SENSOR, new)
        monitor._sensor_repairs.rename_entity(self.SENSOR, new)
        assert {r.issue_id for r in self._repairs(hass)} == before

        # The first check moves the renamed sensor's.
        renamed = self._entity()
        renamed.entity_id = new
        monitor.check_health({new: renamed, other.entity_id: other})
        assert {
            r.translation_placeholders["entity_id"] for r in self._repairs(hass)
        } == {
            new,
            other.entity_id,
        }

    async def test_an_ignore_left_by_another_sensor_is_not_inherited(
        self, hass: HomeAssistant
    ) -> None:
        """Renamed to an id that a removed sensor once had."""
        new = "binary_sensor.renamed"
        monitor, _ = self._monitors(hass)
        repairs = monitor._sensor_repairs
        gone = self._entity()
        gone.entity_id = new
        monitor.check_health({new: gone})
        ir.async_ignore_issue(hass, DOMAIN, self._repairs(hass)[0].issue_id, True)
        repairs._ignored_issue_ids.add(f"sensor_health_{new}_unavailable")
        monitor.check_health({self.SENSOR: self._entity()})

        monitor.rename_entity(self.SENSOR, new)
        repairs.rename_entity(self.SENSOR, new)

        (repair,) = self._repairs(hass)
        assert repair.translation_placeholders["entity_id"] == new
        assert repair.dismissed_version is None
        assert not repairs._ignored_issue_ids

    async def test_a_warning_not_ignored_moves_to_the_new_id(
        self, hass: HomeAssistant
    ) -> None:
        """One repair, under the new id, still not ignored (#1086)."""
        monitors = self._monitors(hass)
        monitors[0].check_health({self.SENSOR: self._entity()})
        monitors[0].rename_entity(self.SENSOR, "binary_sensor.renamed")
        monitors[0]._sensor_repairs.rename_entity(self.SENSOR, "binary_sensor.renamed")
        (repair,) = self._repairs(hass)
        assert repair.translation_placeholders["entity_id"] == "binary_sensor.renamed"
        assert repair.dismissed_version is None

    @pytest.mark.parametrize(
        ("state", "input_type", "issue_type"),
        [
            ("off", InputType.MOTION, HealthIssueType.STUCK_INACTIVE),
            ("off", InputType.CUSTOM_BINARY, HealthIssueType.NEVER_TRIGGERED),
            ("unavailable", InputType.MOTION, HealthIssueType.UNAVAILABLE),
        ],
    )
    async def test_ignored_problem_type_change_keeps_one_repair(
        self,
        hass: HomeAssistant,
        caplog: pytest.LogCaptureFixture,
        state: str,
        input_type: InputType,
        issue_type: HealthIssueType,
    ) -> None:
        """A different problem replaces an ignored repair without inheriting Ignore."""
        monitors = self._monitors(hass)
        for monitor in monitors:
            monitor.check_health({self.SENSOR: self._entity()})
        ignored_id = self._repairs(hass)[0].issue_id
        ir.async_ignore_issue(hass, DOMAIN, ignored_id, True)
        caplog.clear()

        for monitor in monitors:
            entity = self._entity(hours=8 * 24, state=state, input_type=input_type)
            if state == "unavailable":
                monitor._unavailable_since[self.SENSOR] = entity.last_updated
            monitor.check_health({self.SENSOR: entity})
            assert len(self._repairs(hass)) == 1

        repair = self._repairs(hass)[0]
        assert repair.translation_key == f"sensor_health_{issue_type}"
        assert repair.dismissed_version is None
        assert sum("New sensor health issues" in r.message for r in caplog.records) == 1

        # The original problem must still be ignored when it returns, including
        # while another room's higher-priority unavailable finding is visible.
        caplog.clear()
        for monitor in monitors:
            entity = self._entity()
            monitor.check_health({self.SENSOR: entity})
            assert not entity.is_stuck
            assert len(self._repairs(hass)) == 1
        repair = self._repairs(hass)[0]
        assert repair.issue_id == ignored_id
        assert repair.dismissed_version is not None
        assert not any("New sensor health issues" in r.message for r in caplog.records)

    async def test_type_specific_ignore_survives_restart_and_can_be_removed(
        self, hass: HomeAssistant, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Archived Ignore choices persist, but restoring one still allows Unignore."""
        kitchen, hall = self._monitors(hass)
        for monitor in (kitchen, hall):
            monitor.check_health({self.SENSOR: self._entity()})
        active_id = self._repairs(hass)[0].issue_id
        ir.async_ignore_issue(hass, DOMAIN, active_id, True)
        for monitor in (kitchen, hall):
            entity = self._entity(hours=2, state="unavailable")
            monitor._unavailable_since[self.SENSOR] = entity.last_updated
            monitor.check_health({self.SENSOR: entity})
        unavailable_id = self._repairs(hass)[0].issue_id
        ir.async_ignore_issue(hass, DOMAIN, unavailable_id, True)

        # Unload flushes the real HA Store before room cleanup. A new publisher
        # must restore choices even when the first check finds a healthy sensor.
        await kitchen._sensor_repairs.async_shutdown()
        kitchen.cleanup()
        hall.cleanup()
        publisher = SensorHealthRepairs(hass)
        await publisher.async_load()
        hall = HealthMonitor("Hall", "hall", hass, sensor_repairs=publisher)
        hall.check_health({self.SENSOR: self._entity(hours=0, state="off")})
        caplog.clear()
        entity = self._entity()
        hall.check_health({self.SENSOR: entity})
        assert not entity.is_stuck
        assert len(self._repairs(hass)) == 1
        assert self._repairs(hass)[0].issue_id == active_id
        assert self._repairs(hass)[0].dismissed_version is not None
        assert not any("New sensor health issues" in r.message for r in caplog.records)

        ir.async_ignore_issue(hass, DOMAIN, active_id, False)
        hall.check_health({self.SENSOR: entity})
        assert entity.is_stuck
        unavailable = self._entity(hours=2, state="unavailable")
        hall._unavailable_since[self.SENSOR] = unavailable.last_updated
        hall.check_health({self.SENSOR: unavailable})
        assert len(self._repairs(hass)) == 1
        assert self._repairs(hass)[0].issue_id == unavailable_id
        assert self._repairs(hass)[0].dismissed_version is not None

        # Another restart and type change must not resurrect the removed Ignore.
        await publisher.async_shutdown()
        hall.cleanup()
        publisher = SensorHealthRepairs(hass)
        await publisher.async_load()
        hall = HealthMonitor("Hall", "hall", hass, sensor_repairs=publisher)
        caplog.clear()
        entity = self._entity()
        hall.check_health({self.SENSOR: entity})
        assert entity.is_stuck
        assert len(self._repairs(hass)) == 1
        assert self._repairs(hass)[0].dismissed_version is None
        assert sum("New sensor health issues" in r.message for r in caplog.records) == 1

    @pytest.mark.parametrize(
        "action", ["disable", "remove_areas", "remove_integration"]
    )
    async def test_clearing_monitoring_removes_archived_ignores(
        self, hass: HomeAssistant, action: str
    ) -> None:
        """Explicit removal clears both the visible repair and older Ignore choices."""
        kitchen, hall = self._monitors(hass)
        for monitor in (kitchen, hall):
            monitor.check_health({self.SENSOR: self._entity()})
        ir.async_ignore_issue(hass, DOMAIN, self._repairs(hass)[0].issue_id, True)
        for monitor in (kitchen, hall):
            entity = self._entity(hours=2, state="unavailable")
            monitor._unavailable_since[self.SENSOR] = entity.last_updated
            monitor.check_health({self.SENSOR: entity})
        publisher = kitchen._sensor_repairs
        if action == "disable":
            publisher.clear()
        elif action == "remove_areas":
            kitchen.cleanup()
            # Removing just one room must retain the shared sensor's Ignore.
            assert publisher.is_ignored(
                _issue_id("", self.SENSOR, HealthIssueType.STUCK_ACTIVE)
            )
            hall.cleanup()
        else:
            await publisher.async_remove()
        assert self._repairs(hass) == []
        await publisher.async_shutdown()

        publisher = SensorHealthRepairs(hass)
        await publisher.async_load()
        hall = HealthMonitor("Hall", "hall", hass, sensor_repairs=publisher)
        entity = self._entity()
        hall.check_health({self.SENSOR: entity})
        assert entity.is_stuck
        assert self._repairs(hass)[0].dismissed_version is None

    async def test_legacy_ignores_for_other_types_do_not_leave_duplicate_repairs(
        self, hass: HomeAssistant
    ) -> None:
        """Migrate ignored legacy problems even when a different problem is shown."""
        for area_id, issue_type in (
            ("kitchen", HealthIssueType.STUCK_ACTIVE),
            ("hall", HealthIssueType.STUCK_INACTIVE),
        ):
            legacy_id = (
                f"sensor_health_{area_id}_{self.SENSOR.replace('.', '_')}_{issue_type}"
            )
            ir.async_create_issue(
                hass,
                DOMAIN,
                legacy_id,
                is_fixable=False,
                severity=ir.IssueSeverity.ERROR,
                translation_key=f"sensor_health_{issue_type}",
            )
            ir.async_ignore_issue(hass, DOMAIN, legacy_id, True)
        monitors = self._monitors(hass)
        for monitor in monitors:
            monitor._sensor_repairs.register_area(
                monitor._area_id, monitor._area_name, {self.SENSOR}
            )
        for monitor in monitors:
            entity = self._entity(hours=2, state="unavailable")
            monitor._unavailable_since[self.SENSOR] = entity.last_updated
            monitor.check_health({self.SENSOR: entity})
            assert len(self._repairs(hass)) == 1
            assert self._repairs(hass)[0].dismissed_version is None
        for state in ("on", "off"):
            for monitor in monitors:
                monitor.check_health(
                    {self.SENSOR: self._entity(hours=8 * 24, state=state)}
                )
                assert len(self._repairs(hass)) == 1
            assert self._repairs(hass)[0].dismissed_version is not None

    @pytest.mark.parametrize("ignored", [False, True])
    async def test_legacy_repairs_consolidate_and_preserve_ignore(
        self, hass: HomeAssistant, ignored: bool
    ) -> None:
        """Migrate old room repair IDs without losing a dismissal from either room."""
        for area_id in ("kitchen", "hall"):
            legacy_id = (
                f"sensor_health_{area_id}_binary_sensor_shared_motion_stuck_active"
            )
            ir.async_create_issue(
                hass,
                DOMAIN,
                legacy_id,
                is_fixable=False,
                severity=ir.IssueSeverity.ERROR,
                translation_key="sensor_health_stuck_active",
            )
            if ignored and area_id == "hall":
                ir.async_ignore_issue(hass, DOMAIN, legacy_id, True)

        monitors = self._monitors(hass)
        # As in the hourly pipeline, register every room before any check.
        for monitor in monitors:
            monitor._sensor_repairs.register_area(
                monitor._area_id, monitor._area_name, {self.SENSOR}
            )
        for monitor in monitors:
            entity = self._entity()
            monitor.check_health({self.SENSOR: entity})
            assert entity.is_stuck is not ignored
        repairs = self._repairs(hass)
        assert len(repairs) == 1
        assert (repairs[0].dismissed_version is not None) is ignored
        assert repairs[0].translation_placeholders["area"] == "Hall, Kitchen"

    async def test_first_check_after_a_restart_keeps_unchecked_rooms_repairs(
        self, hass: HomeAssistant
    ) -> None:
        """Nothing is resolved until every registered room has been checked."""
        stored = _issue_id("", "binary_sensor.hall_only", HealthIssueType.STUCK_ACTIVE)
        ir.async_create_issue(
            hass,
            DOMAIN,
            stored,
            is_fixable=False,
            severity=ir.IssueSeverity.ERROR,
            translation_key="sensor_health_stuck_active",
        )
        kitchen, hall = self._monitors(hass)
        publisher = kitchen._sensor_repairs
        publisher.register_area("kitchen", "Kitchen", set())
        publisher.register_area("hall", "Hall", {"binary_sensor.hall_only"})

        # A pipeline check before the first sensor check says nothing either.
        hall.check_pipeline_health(
            area_age_hours=0,
            has_global_prior=True,
            last_analysis_duration_ms=None,
            correlation_failure_count=0,
            correlatable_entity_count=0,
        )
        kitchen.check_health({})
        assert ir.async_get(hass).async_get_issue(DOMAIN, stored) is not None

        # The sensor has gone since: cleared once every room has reported.
        hall.check_health({})
        assert ir.async_get(hass).async_get_issue(DOMAIN, stored) is None

    async def test_renamed_room_updates_the_existing_repair(
        self, hass: HomeAssistant
    ) -> None:
        """Renaming a room changes repair text without replacing the repair."""
        kitchen, hall = self._monitors(hass)
        kitchen.check_health({self.SENSOR: self._entity()})
        hall.check_health({self.SENSOR: self._entity()})
        before = self._repairs(hass)[0]
        renamed = HealthMonitor(
            "Dining", "kitchen", hass, sensor_repairs=kitchen._sensor_repairs
        )
        renamed.check_health({self.SENSOR: self._entity()})
        after = self._repairs(hass)[0]
        assert after.issue_id == before.issue_id
        assert after.created == before.created
        assert after.translation_placeholders["area"] == "Dining, Hall"

    async def test_pipeline_repairs_remain_separate_per_room(
        self, hass: HomeAssistant
    ) -> None:
        """Shared sensor reporting leaves each room's pipeline repairs independent."""
        for monitor in self._monitors(hass):
            monitor.check_pipeline_health(
                area_age_hours=24 * 14,
                has_global_prior=False,
                last_analysis_duration_ms=None,
                correlation_failure_count=0,
                correlatable_entity_count=0,
            )
        assert self._repairs(hass) == []
        registry = ir.async_get(hass)
        for area in ("kitchen", "hall"):
            assert (
                registry.async_get_issue(
                    DOMAIN, f"pipeline_health_{area}_insufficient_priors"
                )
                is not None
            )

    async def test_real_coordinator_clears_shared_repair_on_state_change(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        freezer: FrozenDateTimeFactory,
    ) -> None:
        """One live sensor recovery clears every affected room and the shared repair."""
        rooms = [
            create_test_area(
                coordinator,
                area_name=name,
                area_id=name.lower(),
                entity_ids=[self.SENSOR],
            )
            for name in ("Kitchen", "Hall")
        ]
        await coordinator.source_entities.async_track([self.SENSOR])
        hass.states.async_set(self.SENSOR, STATE_UNAVAILABLE)
        await hass.async_block_till_done()
        await _run_sensor_health_check(coordinator)
        freezer.tick(timedelta(hours=2))
        await _run_sensor_health_check(coordinator)
        repairs = [
            r
            for r in self._repairs(hass)
            if r.translation_placeholders["entity_id"] == self.SENSOR
        ]
        assert len(repairs) == 1
        assert repairs[0].translation_placeholders["area"] == "Hall, Kitchen"
        assert all(room.health_monitor.issue_count == 1 for room in rooms)
        hass.states.async_set(self.SENSOR, STATE_OFF)
        await hass.async_block_till_done()
        assert not any(
            r.translation_placeholders["entity_id"] == self.SENSOR
            for r in self._repairs(hass)
        )
        assert all(room.health_monitor.issue_count == 0 for room in rooms)

    async def test_removing_replaced_area_with_no_monitor_clears_its_findings(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Remove stale findings even when a replacement area has no monitor yet."""
        area = create_test_area(
            coordinator,
            area_name="Kitchen",
            area_id="kitchen",
            entity_ids=[self.SENSOR],
        )
        area.health_monitor.check_health({self.SENSOR: self._entity()})
        # Options updates replace Area objects and the new monitor is lazy.
        replacement = create_test_area(
            coordinator,
            area_name="Kitchen",
            area_id="kitchen",
            entity_ids=[self.SENSOR],
        )
        assert replacement._health_monitor is None
        await replacement.async_cleanup()
        assert self._repairs(hass) == []

    async def test_disabling_monitoring_clears_all_shared_repairs_without_warnings(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Disabling health checks clears conflicting findings without new alerts."""
        for name in ("Kitchen", "Hall"):
            area = create_test_area(
                coordinator,
                area_name=name,
                area_id=name.lower(),
                entity_ids=[self.SENSOR],
            )
            entity = self._entity(hours=8 * 24)
            if name == "Hall":
                entity.type.active_states = ["off"]
            area.health_monitor.check_health({self.SENSOR: entity})
        assert len(self._repairs(hass)) == 1
        caplog.clear()
        coordinator.config_entry.options = {CONF_HEALTH_ENABLED: False}
        await _run_sensor_health_check(coordinator)
        assert self._repairs(hass) == []
        assert not any("New sensor health issues" in r.message for r in caplog.records)

    @pytest.mark.parametrize(
        ("area_id", "entity_id", "input_type"),
        [
            ("media", "media_player.shared", InputType.MEDIA),
            ("binary", "binary_sensor.shared", InputType.MOTION),
            ("input", "input_boolean.shared", InputType.APPLIANCE),
        ],
    )
    @pytest.mark.parametrize("cleanup_method", ["cleanup", "clear_all_issues"])
    async def test_area_domain_prefix_does_not_erase_shared_ignore(
        self,
        hass: HomeAssistant,
        caplog: pytest.LogCaptureFixture,
        area_id: str,
        entity_id: str,
        input_type: InputType,
        cleanup_method: str,
    ) -> None:
        """Cleaning up legacy repairs must preserve overlapping shared IDs."""
        legacy_id = f"sensor_health_{area_id}_binary_sensor.old_stuck_active".replace(
            ".", "_"
        )
        ir.async_create_issue(
            hass,
            DOMAIN,
            legacy_id,
            is_fixable=False,
            severity=ir.IssueSeverity.ERROR,
            translation_key="sensor_health_stuck_active",
        )
        ir.async_ignore_issue(hass, DOMAIN, legacy_id, True)
        publisher = SensorHealthRepairs(hass)
        removed = HealthMonitor(
            area_id.title(), area_id, hass, sensor_repairs=publisher
        )
        other = HealthMonitor("Kitchen", "kitchen", hass, sensor_repairs=publisher)
        removed.check_health({})
        entity = _make_entity(
            entity_id,
            input_type,
            state="on",
            last_updated=dt_util.utcnow() - timedelta(hours=25),
            evidence=True,
        )
        other.check_health({entity_id: entity})
        shared_id = _issue_id("kitchen", entity_id, HealthIssueType.STUCK_ACTIVE)
        ir.async_ignore_issue(hass, DOMAIN, shared_id, True)
        registry = ir.async_get(hass)
        before = registry.async_get_issue(DOMAIN, shared_id)
        caplog.clear()

        getattr(removed, cleanup_method)()

        assert registry.async_get_issue(DOMAIN, legacy_id) is None
        assert registry.async_get_issue(DOMAIN, shared_id) is before
        assert before.dismissed_version is not None
        assert len(self._repairs(hass)) == 1
        assert other.issue_count == 1
        assert not any("New sensor health issues" in r.message for r in caplog.records)


def test_unhealthy_sensor_count_leaves_out_pipeline_issues(
    monitor: HealthMonitor,
) -> None:
    """healthy_count subtracts sensors with issues, not pipeline issues (#884)."""
    now = dt_util.utcnow()

    def issue(entity_id: str | None, kind: HealthIssueType) -> HealthIssue:
        return HealthIssue(entity_id, kind, None, now, 1.0, "")

    monitor._issues = [
        issue("binary_sensor.a", HealthIssueType.STUCK_ACTIVE),
        issue("binary_sensor.a", HealthIssueType.NEVER_TRIGGERED),
        issue(None, HealthIssueType.SLOW_ANALYSIS),
        issue(None, HealthIssueType.INSUFFICIENT_PRIORS),
    ]
    assert monitor.issue_count == 4
    assert monitor.unhealthy_sensor_count == 1
