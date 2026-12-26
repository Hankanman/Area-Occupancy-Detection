"""The motion timeout holds PIR sensors in full before they decay."""

from datetime import UTC, datetime, timedelta

from freezegun import freeze_time
import pytest

from custom_components.area_occupancy.const import PRESENCE_RELEASE_HALF_LIFE
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.tracker.room_tracker import KIND_PRESENCE

T0 = datetime(2026, 10, 22, 12, 0, 0, tzinfo=UTC)


class TestDecayDelay:
    def test_counts_in_full_until_the_delay_ends(self) -> None:
        """Hall: 90 s timeout, 45 s half-life.

        Factor 1.0 at 89 s, 0.5 at 90 + 45 = 135 s: the hall stays
        occupied ~2 1/4 minutes after the PIR turns off, not 45 s.
        """
        with freeze_time(T0):
            decay = Decay(half_life=45.0)
            decay.start_decay(delay=90)
        with freeze_time(T0 + timedelta(seconds=89)):
            assert decay.decay_factor == 1.0
        with freeze_time(T0 + timedelta(seconds=135)):
            assert decay.decay_factor == pytest.approx(0.5)

    def test_no_delay_decays_at_once(self) -> None:
        with freeze_time(T0):
            decay = Decay(half_life=45.0)
            decay.start_decay()
        with freeze_time(T0 + timedelta(seconds=45)):
            assert decay.decay_factor == pytest.approx(0.5)


class TestPresenceRelease:
    def test_a_presence_sensor_releases_on_its_own_half_life(self) -> None:
        """Bathroom: 450 s half-life, 60 s release.

        A minute after an mmWave turns off its factor is 0.5, not the
        0.5 ** (60 / 450) = 0.91 the room's half-life gives: it held on
        while someone was there, so off is the room emptying.
        """
        with freeze_time(T0):
            decay = Decay(half_life=450.0)
            decay.release_half_life = 60.0
            decay.start_decay()
        with freeze_time(T0 + timedelta(seconds=60)):
            assert decay.half_life == 60.0
            assert decay.decay_factor == pytest.approx(0.5)

    def test_setting_it_mid_decay_keeps_the_decay_so_far(self) -> None:
        """225 s into a 450 s decay the factor is 0.5 ** 0.5 = 0.707.

        Classifying the sensor as presence then must not jump it to
        0.5 ** (225 / 60) = 0.074: it stays at 0.707 and halves over the
        next 60 s, to 0.354.
        """
        with freeze_time(T0):
            decay = Decay(half_life=450.0)
            decay.start_decay()
        with freeze_time(T0 + timedelta(seconds=225)):
            assert decay.decay_factor == pytest.approx(0.5**0.5)
            decay.release_half_life = 60.0
            assert decay.decay_factor == pytest.approx(0.5**0.5)
        with freeze_time(T0 + timedelta(seconds=285)):
            assert decay.decay_factor == pytest.approx(0.5**1.5)

    def test_the_release_never_slows_a_faster_room(self) -> None:
        """A hallway's 45 s half-life is already quicker than the release."""
        decay = Decay(half_life=45.0)
        decay.release_half_life = 60.0
        assert decay.half_life == 45.0

    def test_no_release_keeps_the_rooms_half_life(self) -> None:
        decay = Decay(half_life=450.0)
        assert decay.half_life == 450.0


class TestCoordinatorSetsTheDelay:
    async def test_pir_gets_the_timeout_and_presence_does_not(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        motion = [
            e
            for e in area.entities.entities.values()
            if e.type.input_type == InputType.MOTION
        ]
        assert motion, "fixture area needs a motion sensor"
        area.config.sensors.motion_timeout = 90
        now = datetime.now(UTC)

        # Nothing on the device says presence: a PIR, at the room's pace.
        coordinator.ground_truth.label(area_name, area, now)
        assert all(e.decay_delay == 90.0 for e in motion)
        assert all(e.decay.release_half_life is None for e in motion)

        # The device says presence (holds "on"): no timeout, and it releases
        # quickly.
        for e in motion:
            coordinator.ground_truth.sensor_kinds[e.entity_id] = (
                KIND_PRESENCE,
                "test",
            )
        coordinator.ground_truth.label(area_name, area, now)
        assert all(e.decay_delay == 0.0 for e in motion)
        assert all(
            e.decay.release_half_life == PRESENCE_RELEASE_HALF_LIFE for e in motion
        )

    async def test_turning_off_starts_the_delayed_decay(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity = next(
            e
            for e in area.entities.entities.values()
            if e.type.input_type == InputType.MOTION
        )
        entity.decay_delay = 90.0
        entity.decay.stop_decay()
        entity.previous_evidence = True
        entity.stuck_since = None
        with freeze_time(T0):
            coordinator.hass.states.async_set(entity.entity_id, "off")
            entity.has_new_evidence()
            assert entity.decay.is_decaying
            assert entity.decay.decay_start == T0 + timedelta(seconds=90)
