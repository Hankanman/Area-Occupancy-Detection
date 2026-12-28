"""Tests for binary_sensor module."""

from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from custom_components.area_occupancy.binary_sensor import (
    Occupancy,
    SleepPresenceSensor,
    WaspInBoxSensor,
    async_setup_entry,
)
from custom_components.area_occupancy.const import (
    ATTR_PERSON_SLEEPING,
    ATTR_PERSON_STATE,
    ATTR_SLEEP_SENSORS,
    MIN_PROBABILITY,
    NAME_WASP_IN_BOX,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.config import PersonConfig
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.tracker.door_hold import DoorHold
from custom_components.area_occupancy.utils import generate_entity_unique_id
from homeassistant.components.binary_sensor import BinarySensorDeviceClass
from homeassistant.const import STATE_OFF, STATE_ON
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

# Add marker for tests that may have lingering timers due to HA internals
pytestmark = [pytest.mark.parametrize("expected_lingering_timers", [True])]


# ruff: noqa: SLF001
class TestOccupancy:
    """Test Occupancy binary sensor entity."""

    def test_initialization(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test Occupancy entity initialization."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        entity = Occupancy(area_handle=handle)

        assert entity.coordinator == coordinator
        # unique_id uses entry_id, device_id, and entity_name
        entry_id = coordinator.entry_id
        area = coordinator.get_area(area_name)
        device_id = next(iter(area.device_info().identifiers))[1]
        expected_unique_id = f"{entry_id}_{device_id}_occupancy_status"
        assert entity.unique_id == expected_unique_id
        assert entity.translation_key == "occupancy_status"

    async def test_async_added_to_hass(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test entity added to Home Assistant."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        entity = Occupancy(area_handle=handle)
        # Set hass on entity so device registry can be accessed
        entity.hass = hass

        # Mock parent method
        with patch(
            "homeassistant.helpers.update_coordinator.CoordinatorEntity.async_added_to_hass"
        ) as mock_parent:
            await entity.async_added_to_hass()
            mock_parent.assert_called_once()

        # Should set occupancy entity ID in area
        area = coordinator.get_area(area_name)
        assert area.occupancy_entity_id == entity.entity_id

    async def test_async_will_remove_from_hass(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test entity removal from Home Assistant."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        entity = Occupancy(area_handle=handle)
        # Set entity_id first
        entity.entity_id = (
            f"binary_sensor.{area_name.lower().replace(' ', '_')}_occupancy_status"
        )
        area = coordinator.get_area(area_name)
        area.occupancy_entity_id = entity.entity_id

        await entity.async_will_remove_from_hass()

        # Should clear occupancy entity ID in area
        assert area.occupancy_entity_id is None

    @pytest.mark.parametrize(
        ("occupied", "expected_is_on"),
        [
            (True, True),
            (False, False),
        ],
    )
    def test_state_properties(
        self,
        coordinator: AreaOccupancyCoordinator,
        occupied: bool,
        expected_is_on: bool,
    ) -> None:
        """Test is_on based on occupancy state."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        handle = coordinator.get_area_handle(area_name)
        entity = Occupancy(area_handle=handle)
        # Mock area.occupied method
        area.occupied = Mock(return_value=occupied)

        assert entity.is_on is expected_is_on


def _stored_state(state: str, attributes: dict) -> Mock:
    """Build the last state RestoreEntity would hand back after a restart.

    Args:
        state: Stored state string (``on``, ``off``, ``unavailable``).
        attributes: Stored state attributes.
    """
    stored = Mock()
    stored.state = state
    stored.attributes = attributes
    return stored


class TestOccupancyStateSince:
    """The time the current state began survives an HA restart."""

    STORED_SINCE = "2026-11-21T16:00:00+00:00"

    @pytest.mark.parametrize(
        ("occupied", "stored", "expected_restored"),
        [
            # Same state as before the restart: the old time is kept.
            (
                True,
                (STATE_ON, {"occupied_since": STORED_SINCE, "vacant_since": None}),
                True,
            ),
            (
                False,
                (STATE_OFF, {"occupied_since": None, "vacant_since": STORED_SINCE}),
                True,
            ),
            # The state changed across the restart: a real transition, stamped now.
            (
                False,
                (STATE_ON, {"occupied_since": STORED_SINCE, "vacant_since": None}),
                False,
            ),
            # Nothing usable stored: first start, unavailable, older version.
            (True, None, False),
            (True, ("unavailable", {}), False),
            (True, (STATE_ON, {}), False),
            (True, (STATE_ON, {"occupied_since": "not a time"}), False),
        ],
    )
    async def test_restore_state_since(
        self,
        coordinator: AreaOccupancyCoordinator,
        occupied: bool,
        stored: tuple[str, dict] | None,
        expected_restored: bool,
    ) -> None:
        """Restore the stored time only when the state held across the restart."""
        area_name = coordinator.get_area_names()[0]
        coordinator.get_area(area_name).occupied = Mock(return_value=occupied)
        entity = Occupancy(area_handle=coordinator.get_area_handle(area_name))
        last_state = _stored_state(*stored) if stored is not None else None
        now = dt_util.utcnow()

        with (
            patch.object(
                entity, "async_get_last_state", AsyncMock(return_value=last_state)
            ),
            patch(
                "custom_components.area_occupancy.binary_sensor.dt_util.utcnow",
                return_value=now,
            ),
        ):
            await entity._restore_state_since()

        expected_since = self.STORED_SINCE if expected_restored else now.isoformat()
        attributes = entity.extra_state_attributes
        assert (
            attributes["occupied_since" if occupied else "vacant_since"]
            == expected_since
        )
        assert attributes["vacant_since" if occupied else "occupied_since"] is None

    async def test_transition_stamps_new_time(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A coordinator update that flips the state moves the time; one that does not, keeps it."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.occupied = Mock(return_value=False)
        entity = Occupancy(area_handle=coordinator.get_area_handle(area_name))
        stored = _stored_state(STATE_OFF, {"vacant_since": self.STORED_SINCE})
        with patch.object(
            entity, "async_get_last_state", AsyncMock(return_value=stored)
        ):
            await entity._restore_state_since()

        later = dt_util.utcnow() + timedelta(minutes=5)
        with (
            patch(
                "homeassistant.helpers.update_coordinator.CoordinatorEntity._handle_coordinator_update"
            ),
            patch(
                "custom_components.area_occupancy.binary_sensor.dt_util.utcnow",
                return_value=later,
            ),
        ):
            entity._handle_coordinator_update()
            assert entity.extra_state_attributes["vacant_since"] == self.STORED_SINCE

            area.occupied = Mock(return_value=True)
            entity._handle_coordinator_update()

        assert entity.extra_state_attributes == {
            "occupied_since": later.isoformat(),
            "vacant_since": None,
        }


class TestWaspInBoxSensor:
    """Wasp in Box 2.0 (#705): the sensor reports the closed-door hold."""

    T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)

    @staticmethod
    def _sensor(coordinator: AreaOccupancyCoordinator) -> WaspInBoxSensor:
        area_name = coordinator.get_area_names()[0]
        sensor = WaspInBoxSensor(coordinator.get_area_handle(area_name), Mock())
        sensor.entity_id = "binary_sensor.test_wasp_in_box"
        return sensor

    def test_keeps_the_unique_id_wasp_in_box_always_had(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area = coordinator.get_area(coordinator.get_area_names()[0])
        sensor = self._sensor(coordinator)
        assert sensor.unique_id == generate_entity_unique_id(
            coordinator.entry_id, area.device_info(), NAME_WASP_IN_BOX
        )
        assert sensor.device_class == BinarySensorDeviceClass.OCCUPANCY

    def test_off_without_a_hold(self, coordinator: AreaOccupancyCoordinator) -> None:
        sensor = self._sensor(coordinator)
        assert sensor.is_on is False
        attributes = sensor.extra_state_attributes
        assert attributes["held_since"] is None
        assert attributes["door_state"] is None

    def test_follows_the_hold(self, coordinator: AreaOccupancyCoordinator) -> None:
        area_name = coordinator.get_area_names()[0]
        hold = DoorHold()
        coordinator.door_holds.holds[area_name] = hold
        sensor = self._sensor(coordinator)

        def observe(seconds: int, *, doors_open: bool, motion_on: bool) -> None:
            hold.observe(
                self.T0 + timedelta(seconds=seconds),
                doors_open=doors_open,
                motion_on=motion_on,
                motion_window=90,
                max_hold=3600,
                fade_half_life=60,
            )

        # Someone walks in through the open door, then closes it.
        observe(0, doors_open=True, motion_on=False)
        observe(5, doors_open=True, motion_on=True)
        observe(10, doors_open=False, motion_on=True)
        assert sensor.is_on is True
        attributes = sensor.extra_state_attributes
        assert attributes["held_since"] == (self.T0 + timedelta(seconds=10)).isoformat()
        assert attributes["door_state"] == "off"

        # Motion again later renews the hold but not when it began.
        observe(600, doors_open=False, motion_on=False)
        observe(700, doors_open=False, motion_on=True)
        assert (
            sensor.extra_state_attributes["held_since"]
            == (self.T0 + timedelta(seconds=10)).isoformat()
        )

        # The door opens: released at once.
        observe(800, doors_open=True, motion_on=False)
        assert sensor.is_on is False
        assert sensor.extra_state_attributes["held_since"] is None
        assert sensor.extra_state_attributes["door_state"] == "on"


class TestAsyncSetupEntry:
    """Test async_setup_entry function."""

    @pytest.fixture
    def setup_config_entry(
        self, mock_config_entry: Mock, coordinator: AreaOccupancyCoordinator
    ) -> Mock:
        """Create a config entry for setup tests."""
        # Use real coordinator
        mock_config_entry.runtime_data = coordinator
        # Configure wasp setting on the area
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.closed_door_hold = True
        return mock_config_entry

    @pytest.mark.parametrize(
        ("wasp_enabled", "expected_entity_count", "expected_types"),
        [
            (
                True,
                3,
                [Occupancy, WaspInBoxSensor, Occupancy],
            ),  # Area + Wasp + All Areas
            (False, 2, [Occupancy, Occupancy]),  # Area + All Areas
        ],
    )
    async def test_async_setup_entry(
        self,
        hass: HomeAssistant,
        setup_config_entry: Mock,
        wasp_enabled: bool,
        expected_entity_count: int,
        expected_types: list,
    ) -> None:
        """Test setup entry with wasp enabled and disabled.

        Note: "All Areas" occupancy sensor is now created automatically when
        at least one area exists (changed from requiring 2+ areas).
        """
        # Configure wasp setting on the area
        coordinator = setup_config_entry.runtime_data
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.closed_door_hold = wasp_enabled

        mock_async_add_entities = Mock()

        await async_setup_entry(hass, setup_config_entry, mock_async_add_entities)

        # Called once per area + once for All Areas
        assert mock_async_add_entities.call_count == 2
        # Gather all entities from all calls
        entities = []
        for call_args in mock_async_add_entities.call_args_list:
            entities.extend(call_args[0][0])
        assert len(entities) == expected_entity_count

        # Check that we have the expected types (order may vary)
        entity_types = [type(entity).__name__ for entity in entities]
        expected_type_names = [t.__name__ for t in expected_types]
        for expected_type_name in expected_type_names:
            assert expected_type_name in entity_types, (
                f"Expected {expected_type_name} in {entity_types}"
            )

        # Verify we have exactly the right number of each type
        occupancy_count = sum(1 for e in entities if isinstance(e, Occupancy))
        wasp_count = sum(1 for e in entities if isinstance(e, WaspInBoxSensor))

        if wasp_enabled:
            assert occupancy_count == 2, (
                "Should have 2 Occupancy sensors (area + All Areas)"
            )
            assert wasp_count == 1, "Should have 1 WaspInBoxSensor"
        else:
            assert occupancy_count == 2, (
                "Should have 2 Occupancy sensors (area + All Areas)"
            )
            assert wasp_count == 0, "Should have no WaspInBoxSensor"


class TestOccupancyEntityEdgeCases:
    """Test Occupancy entity edge cases."""

    def test_all_areas_occupancy_sensor(
        self,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test All Areas occupancy sensor behavior."""
        all_areas = coordinator.get_all_areas()
        entity = Occupancy(all_areas=all_areas)

        # Should have correct unique_id
        assert entity.unique_id is not None
        assert "all_areas" in entity.unique_id or "all" in entity.unique_id.lower()

        # Mock all_areas.occupied method
        all_areas.occupied = Mock(return_value=True)
        assert entity.is_on is True

        all_areas.occupied = Mock(return_value=False)
        assert entity.is_on is False

        # Test when all_areas is None
        entity._all_areas = None
        assert entity.is_on is False


class TestSleepPresenceSensor:
    """Test SleepPresenceSensor presence gating and sleep evaluation."""

    @staticmethod
    def _make_sensor(
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        person: PersonConfig,
    ) -> SleepPresenceSensor:
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = SleepPresenceSensor(
            area_handle=handle, config_entry=Mock(), people=[person]
        )
        sensor.hass = hass
        # In the sleep window unless a test says otherwise, so these don't
        # depend on the time of day they run at (#895).
        sensor._in_sleep_window = lambda: True  # type: ignore[method-assign]
        return sensor

    @staticmethod
    def _asleep_outside_window(
        hass: HomeAssistant, sensor: SleepPresenceSensor
    ) -> None:
        hass.states.async_set("person.test", "home")
        hass.states.async_set("binary_sensor.in_bed", STATE_ON)
        sensor._in_sleep_window = lambda: False  # type: ignore[method-assign]

    def test_outside_the_window_an_empty_room_isnt_asleep(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A phone left untouched at midday, nobody in the room (#895)."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)
        self._asleep_outside_window(hass, sensor)
        coordinator.data = {coordinator.get_area_names()[0]: {}}
        area = sensor._get_area()
        assert area is not None
        with patch.object(type(area), "occupied_without_sleep", return_value=False):
            assert sensor._evaluate_sleep_state() is False
        with patch.object(type(area), "occupied_without_sleep", return_value=True):
            assert sensor._evaluate_sleep_state() is True

    async def test_the_area_can_ask_whether_people_say_asleep(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Lying in past the window: off itself, but the phone says asleep (#1135)."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)
        sensor.entity_id = "binary_sensor.asleep"
        self._asleep_outside_window(hass, sensor)
        area = sensor._get_area()
        assert area is not None
        coordinator.data = {area.area_name: {}}
        with (
            patch.object(sensor, "async_get_last_state", AsyncMock(return_value=None)),
            patch.object(sensor, "async_write_ha_state"),
            patch.object(coordinator.source_entities, "async_track_areas", AsyncMock()),
            patch.object(type(area), "occupied_without_sleep", return_value=False),
        ):
            await sensor.async_added_to_hass()
            assert sensor.is_on is False
            assert area.people_say_asleep is not None
            assert area.people_say_asleep() is True
            hass.states.async_set("binary_sensor.in_bed", STATE_OFF)
            assert area.people_say_asleep() is False
            await sensor.async_will_remove_from_hass()
        assert area.people_say_asleep is None
        for remove in sensor._on_remove or []:
            remove()

    def test_before_the_first_refresh_the_restored_state_stays(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A restart during a lie-in doesn't blip off before the tracker steps."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)
        self._asleep_outside_window(hass, sensor)
        coordinator.data = None  # type: ignore[assignment]
        area = sensor._get_area()
        assert area is not None
        with patch.object(type(area), "occupied_without_sleep", return_value=False):
            sensor._attr_is_on = True
            assert sensor._evaluate_sleep_state() is True
            sensor._attr_is_on = False
            assert sensor._evaluate_sleep_state() is False

    def test_on_its_tracker_the_room_holds_until_the_clear_level(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The area's own levels, with the sensor's state as the latch (#895)."""
        area = coordinator.get_area(coordinator.get_area_names()[0])
        assert area is not None
        name = area.area_name
        with (
            patch.object(type(area), "room_tracker", return_value=Mock()),
            patch.object(coordinator.room_trackers, "on_threshold", return_value=0.65),
            patch.object(
                coordinator.room_trackers, "clear_threshold", return_value=0.03
            ),
            patch.object(
                coordinator.room_trackers, "occupied_latch", return_value=True
            ),
        ):
            for reading, held, expected in (
                (0.70, False, True),  # past the learned on level
                (0.55, False, False),  # past the slider, short of the on level
                (0.20, True, True),  # dipping while on: held
                (0.02, True, False),  # below the clear level: off
            ):
                with patch.object(
                    type(area), "presence_probability", return_value=reading
                ):
                    assert area.occupied_without_sleep(held=held) is expected, (
                        name,
                        reading,
                        held,
                    )

    def test_the_rooms_reading_leaves_sleep_and_environment_out(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Only the sleep sensor on: not occupied without it (#895)."""
        area = coordinator.get_area(coordinator.get_area_names()[0])
        assert area is not None
        sleep = Mock()
        sleep.type.input_type = InputType.SLEEP
        sleep.evidence = True
        with patch.object(
            type(area.entities), "entities", new={"binary_sensor.sleep": sleep}
        ):
            assert area.presence_probability(without_sleep=True) == MIN_PROBABILITY
            assert area.occupied_without_sleep() is False

    @pytest.mark.parametrize(
        ("hour", "expected"), [(23, True), (3, True), (7, False), (12, False)]
    )
    def test_the_sleep_window_wraps_midnight(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        hour: int,
        expected: bool,
    ) -> None:
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        area_name = coordinator.get_area_names()[0]
        sensor = SleepPresenceSensor(
            area_handle=coordinator.get_area_handle(area_name),
            config_entry=Mock(),
            people=[person],
        )
        config = Mock(sleep_start="23:00:00", sleep_end="07:00:00")
        at = dt_util.as_utc(
            dt_util.now().replace(hour=hour, minute=0, second=0, microsecond=0)
        )
        with (
            patch.object(
                type(coordinator), "integration_config", new=config, create=True
            ),
            patch(
                "custom_components.area_occupancy.binary_sensor.dt_util.utcnow",
                return_value=at,
            ),
        ):
            assert sensor._in_sleep_window() is expected

    @pytest.mark.parametrize(
        ("person_state", "sleep_state", "expected"),
        [
            # Person home + sleep sensor on → sleeping
            ("home", STATE_ON, True),
            # Person home + sleep sensor off → not sleeping
            ("home", STATE_OFF, False),
            # Person definitively away → not sleeping even with sensor on
            ("not_home", STATE_ON, False),
            # Person in a named zone (away) → not sleeping
            ("work", STATE_ON, False),
            # Regression #464: person entity without device trackers reports
            # "unknown" — presence indeterminable, trust the sleep sensor
            ("unknown", STATE_ON, True),
            ("unknown", STATE_OFF, False),
            ("unavailable", STATE_ON, True),
        ],
    )
    def test_evaluate_sleep_state_person_entity(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        person_state: str,
        sleep_state: str,
        expected: bool,
    ) -> None:
        """Test sleep evaluation against person entity states (no device tracker)."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)

        hass.states.async_set("person.test", person_state)
        hass.states.async_set("binary_sensor.in_bed", sleep_state)

        assert sensor._evaluate_sleep_state() is expected

    def test_evaluate_sleep_state_missing_person_entity(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that a missing person entity does not block sleep detection."""
        person = PersonConfig(
            person_entity="person.missing",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)

        hass.states.async_set("binary_sensor.in_bed", STATE_ON)

        assert sensor._evaluate_sleep_state() is True

    @pytest.mark.parametrize(
        ("tracker_state", "expected"),
        [
            ("home", True),
            ("not_home", False),
            # Tracker unavailable → presence unknown, trust sleep sensor
            ("unavailable", True),
        ],
    )
    def test_evaluate_sleep_state_device_tracker_precedence(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        tracker_state: str,
        expected: bool,
    ) -> None:
        """Test that a configured device tracker takes precedence over the person entity."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
            device_tracker="device_tracker.phone",
        )
        sensor = self._make_sensor(hass, coordinator, person)

        # Person entity says not_home; tracker must win
        hass.states.async_set("person.test", "not_home")
        hass.states.async_set("device_tracker.phone", tracker_state)
        hass.states.async_set("binary_sensor.in_bed", STATE_ON)

        assert sensor._evaluate_sleep_state() is expected

    def test_evaluate_sleep_state_numeric_sensor_unknown_presence(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test numeric confidence threshold still applies when presence is unknown."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["sensor.sleep_confidence"],
            sleep_area_id="bedroom",
            confidence_threshold=80,
        )
        sensor = self._make_sensor(hass, coordinator, person)

        hass.states.async_set("person.test", "unknown")

        hass.states.async_set("sensor.sleep_confidence", "85")
        assert sensor._evaluate_sleep_state() is True

        hass.states.async_set("sensor.sleep_confidence", "40")
        assert sensor._evaluate_sleep_state() is False

    @pytest.mark.parametrize(
        ("states", "expected"),
        [
            # Nothing to go by: the phone is off, gone or yet to report.
            ({"sensor.phone": "unavailable"}, None),
            ({"sensor.phone": "unknown", "binary_sensor.mat": "unavailable"}, None),
            ({}, None),
            # One readable sensor is enough for an answer.
            ({"sensor.phone": "unavailable", "binary_sensor.mat": "off"}, False),
            ({"sensor.phone": "10", "binary_sensor.mat": "unavailable"}, False),
            ({"sensor.phone": "unavailable", "binary_sensor.mat": "on"}, True),
            # Out: not asleep here, whatever the phone says.
            ({"person.test": "not_home", "sensor.phone": "unavailable"}, False),
        ],
    )
    def test_no_readable_sleep_sensor_is_unknown(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        states: dict[str, str],
        expected: bool | None,
    ) -> None:
        """Off would say they're awake, which nothing does."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["sensor.phone", "binary_sensor.mat"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)
        for entity_id, state in ({"person.test": "home"} | states).items():
            hass.states.async_set(entity_id, state)

        assert sensor._evaluate_sleep_state() is expected

    @pytest.mark.parametrize(
        ("other", "expected"), [(STATE_ON, True), (STATE_OFF, None)]
    )
    def test_one_unreadable_person_of_two(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        other: str,
        expected: bool | None,
    ) -> None:
        """Someone asleep decides it; someone awake doesn't speak for the other."""
        people = [
            PersonConfig(
                person_entity=f"person.{name}",
                sleep_sensors=[f"binary_sensor.{name}_in_bed"],
                sleep_area_id="bedroom",
            )
            for name in ("one", "two")
        ]
        sensor = self._make_sensor(hass, coordinator, people[0])
        sensor._people = people
        hass.states.async_set("binary_sensor.one_in_bed", "unavailable")
        hass.states.async_set("binary_sensor.two_in_bed", other)

        assert sensor._evaluate_sleep_state() is expected

    def test_unreadable_outside_the_window(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An empty room by day has nobody asleep in it, readable or not."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)
        self._asleep_outside_window(hass, sensor)
        hass.states.async_set("binary_sensor.in_bed", "unavailable")
        area = sensor._get_area()

        coordinator.data = {}
        sensor._attr_is_on = True
        assert sensor._evaluate_sleep_state() is None  # not the restored "on"

        coordinator.data = {coordinator.get_area_names()[0]: {}}
        with patch.object(type(area), "occupied_without_sleep", return_value=False):
            assert sensor._evaluate_sleep_state() is False
        with patch.object(type(area), "occupied_without_sleep", return_value=True):
            assert sensor._evaluate_sleep_state() is None

    @pytest.mark.parametrize(
        ("reading", "was", "held"),
        [
            ("on", True, True),
            ("on", False, False),
            ("on", None, False),
            ("unavailable", True, True),
            ("unavailable", None, True),  # stays unknown while nothing changes
            ("unavailable", False, False),
        ],
    )
    def test_which_states_hold_the_room(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        reading: str,
        was: bool | None,
        held: bool,
    ) -> None:
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)
        self._asleep_outside_window(hass, sensor)
        hass.states.async_set("binary_sensor.in_bed", reading)
        coordinator.data = {coordinator.get_area_names()[0]: {}}
        sensor._attr_is_on = was
        with patch.object(
            type(sensor._get_area()), "occupied_without_sleep", return_value=True
        ) as occupied:
            sensor._evaluate_sleep_state()
        occupied.assert_called_once_with(held=held)

    def test_going_unreadable_and_back_is_written(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)
        seen = []
        with patch.object(sensor, "async_write_ha_state") as write:
            for state in ("on", "unavailable", "unavailable", "off"):
                hass.states.async_set("binary_sensor.in_bed", state)
                write.reset_mock()
                sensor._handle_coordinator_update()
                seen.append((sensor.state, write.called))
        assert seen == [
            (STATE_ON, True),
            (None, True),
            (None, False),
            (STATE_OFF, True),
        ]

    def test_extra_state_attributes_unknown_presence(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test attributes report sleeping when presence is unknown and sensor active."""
        person = PersonConfig(
            person_entity="person.test",
            sleep_sensors=["binary_sensor.in_bed"],
            sleep_area_id="bedroom",
        )
        sensor = self._make_sensor(hass, coordinator, person)

        hass.states.async_set("person.test", "unknown")
        hass.states.async_set("binary_sensor.in_bed", STATE_ON)

        attributes = sensor.extra_state_attributes
        assert attributes["people"][0]["sleeping"] is True
        assert attributes["people_sleeping"] == ["person.test"]


class TestEntityIdChangedInPlace:
    """HA 2026.11 renames entities in place; the area must follow (#614)."""

    async def test_sleep_sensor_keeps_feeding_its_area(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        sensor = SleepPresenceSensor(
            area_handle=coordinator.get_area_handle(area_name),
            config_entry=Mock(),
            people=[
                PersonConfig(
                    person_entity="person.test",
                    sleep_sensors=["binary_sensor.in_bed"],
                    sleep_area_id="bedroom",
                )
            ],
        )
        sensor.hass = hass
        old, new = "binary_sensor.old_sleep", "binary_sensor.new_sleep"
        area.sleep_entity_id = old
        area.entities.register_entity(old, "sleep")
        sensor.entity_id = new

        with patch.object(
            coordinator.source_entities, "async_track_areas", AsyncMock()
        ) as retrack:
            sensor.async_entity_id_changed(old)
            await hass.async_block_till_done()

        assert area.sleep_entity_id == new
        assert new in area.entities.entity_ids
        assert old not in area.entities.entity_ids
        retrack.assert_awaited_once()

    def test_occupancy_sensor_updates_its_id(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity = Occupancy(area_handle=coordinator.get_area_handle(area_name))
        area.occupancy_entity_id = "binary_sensor.old_occupancy"
        entity.entity_id = "binary_sensor.new_occupancy"

        entity.async_entity_id_changed("binary_sensor.old_occupancy")

        assert area.occupancy_entity_id == "binary_sensor.new_occupancy"

    def test_another_sensors_id_is_left_alone(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity = Occupancy(area_handle=coordinator.get_area_handle(area_name))
        area.occupancy_entity_id = "binary_sensor.someone_else"
        entity.entity_id = "binary_sensor.new_occupancy"

        entity.async_entity_id_changed("binary_sensor.old_occupancy")

        assert area.occupancy_entity_id == "binary_sensor.someone_else"


class TestSensorsAtTheirEdges:
    """Missing areas, restored state, the clock and unreadable sleep sensors."""

    @staticmethod
    def _person(**kwargs: Any) -> PersonConfig:
        values: dict[str, Any] = {
            "person_entity": "person.test",
            "sleep_sensors": ["sensor.sleep_confidence"],
            "sleep_area_id": "bedroom",
        }
        return PersonConfig(**{**values, **kwargs})

    @pytest.mark.parametrize("kind", ["wasp", "sleep"])
    def test_a_sensor_for_a_missing_area_is_refused(
        self, coordinator: AreaOccupancyCoordinator, kind: str
    ) -> None:
        handle = coordinator.get_area_handle(coordinator.get_area_names()[0])
        build = (
            partial(WaspInBoxSensor, area_handle=handle, config_entry=Mock())
            if kind == "wasp"
            else partial(
                SleepPresenceSensor,
                area_handle=handle,
                config_entry=Mock(),
                people=[self._person()],
            )
        )
        with (
            patch.object(handle, "resolve", return_value=None),
            pytest.raises(ValueError, match="is not available"),
        ):
            build()

    async def test_the_last_state_comes_back_and_the_clock_moves_it_on(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Restored on; the minute tick notices the sleep window has ended."""
        sensor = TestSleepPresenceSensor._make_sensor(
            hass, coordinator, self._person(device_tracker="device_tracker.phone")
        )
        sensor.entity_id = "binary_sensor.asleep"
        hass.states.async_set("person.test", "not_home")
        hass.states.async_set("device_tracker.phone", "home")
        hass.states.async_set("sensor.sleep_confidence", "90")
        with (
            patch.object(
                sensor,
                "async_get_last_state",
                AsyncMock(return_value=_stored_state(STATE_ON, {})),
            ),
            patch.object(sensor, "async_write_ha_state") as write,
            patch.object(coordinator.source_entities, "async_track_areas", AsyncMock()),
            patch(
                "custom_components.area_occupancy.binary_sensor.async_track_time_interval"
            ) as timer,
        ):
            await sensor.async_added_to_hass()
            assert sensor.is_on is True
            tick = timer.call_args.args[1]

            # The phone at home outranks the person entity.
            details = sensor.extra_state_attributes["people"][0]
            assert details[ATTR_PERSON_STATE] == "home"
            assert details[ATTR_PERSON_SLEEPING] is True

            write.reset_mock()
            tick(dt_util.utcnow())
            write.assert_not_called()  # nothing changed

            sensor._in_sleep_window = lambda: False  # type: ignore[method-assign]
            coordinator.data = {coordinator.get_area_names()[0]: {}}
            area = sensor._get_area()
            with patch.object(type(area), "occupied_without_sleep", return_value=False):
                tick(dt_util.utcnow())
            assert sensor.is_on is False
            write.assert_called_once()
            await sensor.async_will_remove_from_hass()
        for remove in sensor._on_remove or []:
            remove()

    def test_an_unreadable_confidence_says_nothing(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        sensor = TestSleepPresenceSensor._make_sensor(hass, coordinator, self._person())
        hass.states.async_set("person.test", "home")
        hass.states.async_set("sensor.sleep_confidence", "calibrating")

        assert sensor._sleep_sensors_say_asleep() is None
        details = sensor.extra_state_attributes["people"][0]
        assert details[ATTR_PERSON_SLEEPING] is False
        assert details[ATTR_SLEEP_SENSORS][0]["active"] is False
        assert details[ATTR_SLEEP_SENSORS][0]["state"] == "calibrating"

    def test_nobody_to_follow_is_reported(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        handle = coordinator.get_area_handle(coordinator.get_area_names()[0])
        sensor = SleepPresenceSensor(area_handle=handle, config_entry=Mock(), people=[])
        sensor.hass = hass

        sensor._setup_entity_tracking()

        assert "No entities to track" in caplog.text
        assert sensor._remove_state_listener is None

    def test_tracking_again_drops_the_old_listener(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        sensor = TestSleepPresenceSensor._make_sensor(hass, coordinator, self._person())
        old = Mock()
        sensor._remove_state_listener = old

        with patch.object(sensor, "async_write_ha_state"):
            sensor._setup_entity_tracking()

        old.assert_called_once_with()
        assert sensor._remove_state_listener is not old
        sensor._remove_state_listener()

    async def test_renaming_a_sensor_that_feeds_nothing_leaves_the_area_alone(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        sensor = TestSleepPresenceSensor._make_sensor(hass, coordinator, self._person())
        area = sensor._get_area()
        assert area is not None
        area.sleep_entity_id = "binary_sensor.another"
        before = set(area.entities.entity_ids)
        sensor.entity_id = "binary_sensor.new"

        sensor.async_entity_id_changed("binary_sensor.old")

        assert area.sleep_entity_id == "binary_sensor.another"
        assert set(area.entities.entity_ids) == before
