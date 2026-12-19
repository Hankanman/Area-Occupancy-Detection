"""Tests for telling PIR from presence sensors by what the device is (#896)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data import room_tracker as rt
from custom_components.area_occupancy.data.room_tracker import KIND_PIR, KIND_PRESENCE
from custom_components.area_occupancy.data.sensor_kind import (
    SensorFacts,
    classify,
    facts_for,
    sensor_kind,
)
from custom_components.area_occupancy.data.sensor_models import SENSOR_MODELS
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er

# Real devices, as Home Assistant reported them (siblings by object id).
HUE_SML001 = SensorFacts(
    has_device=True,
    platform="zha",
    unique_id="00:17:88:01:0b:0a:05:63-2-1030",
    device_class="occupancy",
    manufacturer="Philips",
    models=("SML001",),
    siblings=(
        "bathroom_battery",
        "bathroom_illuminance",
        "bathroom_motion_sensitivity",
        "bathroom_occupied_to_unoccupied_delay",
        "bathroom_temperature",
    ),
)
EWELINK_MS01 = SensorFacts(
    has_device=True,
    platform="zha",
    unique_id="00:12:4b:00:23:b3:74:03-1-1280",
    device_class="motion",
    manufacturer="eWeLink",
    models=("MS01",),
    siblings=("hall_motion_battery", "hall_motion_identify", "hall_motion_lqi"),
)
SONOFF_SNZB_03PR2 = SensorFacts(
    has_device=True,
    platform="zha",
    device_class="occupancy",
    manufacturer="SONOFF",
    models=("SNZB-03PR2",),
    siblings=("landing_illuminance", "landing_occupied_to_unoccupied_delay"),
)
ESPHOME_UNITY_MMWAVE = SensorFacts(
    has_device=True,
    platform="esphome",
    unique_id="binary_sensor/Unity Has Human Target",
    own_name=" Unity Has Human Target",
    device_class="occupancy",
    manufacturer="LoopOn",
    models=("Unity",),
    siblings=(
        "study_presence_unity_factory_reset_mmwave",
        "study_presence_unity_has_moving_human_target",
        "study_presence_unity_has_still_human_target",
        "study_presence_unity_human_clear_delay",
        "study_presence_unity_human_detection_distance",
        "study_presence_unity_illuminance",
    ),
)
ESPHOME_BED_PAD = SensorFacts(
    has_device=True,
    platform="esphome",
    unique_id="binary_sensor/Right Occupied",
    own_name=" Right Occupied",
    device_class="occupancy",
    manufacturer="Espressif",
    models=("az-delivery-devkit-v4",),
    siblings=(
        "bedroom_bed_presence_left_baseline",
        "bedroom_bed_presence_fsr_left",
        "bedroom_bed_presence_mat_left",
        "bedroom_bed_presence_restart",
    ),
)
PC_IN_USE_TEMPLATE = SensorFacts(
    has_device=False,
    entity_id="binary_sensor.starrunner_in_use",
    platform="template",
    unique_id="starrunner_in_use",
    own_name=" Starrunner in use",
    device_class="occupancy",
)


class TestClassify:
    """Each rule, on real and typical devices."""

    @pytest.mark.parametrize(
        ("facts", "kind"),
        [
            (HUE_SML001, KIND_PIR),
            (EWELINK_MS01, KIND_PIR),
            (SONOFF_SNZB_03PR2, KIND_PIR),
            (ESPHOME_UNITY_MMWAVE, KIND_PRESENCE),
            (ESPHOME_BED_PAD, KIND_PRESENCE),
            (PC_IN_USE_TEMPLATE, KIND_PRESENCE),
        ],
        ids=["hue", "ewelink", "sonoff", "unity-mmwave", "bed-pad", "pc-template"],
    )
    def test_the_reporters_devices(self, facts: SensorFacts, kind: str) -> None:
        """All of one home's 16 sensors, by type, read right (#850)."""
        assert classify(facts)[0] == kind

    def test_the_presence_device_class_reads_as_presence(self) -> None:
        """A device sensor reporting presence, with nothing else to go on."""
        facts = SensorFacts(
            has_device=True,
            platform="esphome",
            unique_id="binary_sensor/Living room",
            own_name=" Living room",
            device_class="presence",
            manufacturer="Espressif",
            models=("esp32dev",),
            siblings=("living_room_uptime", "living_room_wifi_signal"),
        )
        assert classify(facts) == (KIND_PRESENCE, "presence device class")

    def test_a_pir_beside_a_bed_pad_stays_pir(self) -> None:
        """A board with a PIR and a pad: the PIR is still the PIR."""
        facts = SensorFacts(
            has_device=True,
            platform="esphome",
            unique_id="binary_sensor/Bedroom PIR",
            own_name=" Bedroom PIR",
            device_class="motion",
            manufacturer="Espressif",
            models=("esp32dev",),
            siblings=("bedroom_bed_pressure", "bedroom_fsr_left"),
        )
        kind, why = classify(facts)
        assert kind == KIND_PIR
        assert "beside" in why

    def test_the_mmwave_reads_as_presence_because_of_its_radar(self) -> None:
        """The reason names what decided it, for diagnostics."""
        kind, why = classify(ESPHOME_UNITY_MMWAVE)
        assert kind == KIND_PRESENCE
        assert why.startswith("radar on the same device (")
        assert "study_presence_unity" in why

    def test_zigbee2mqtt_presence_property(self) -> None:
        """Z2M's ``presence`` property is a radar's, even with no siblings."""
        facts = SensorFacts(
            has_device=True,
            platform="mqtt",
            unique_id="0x00158d0008abcdef_presence_zigbee2mqtt",
            device_class="occupancy",
        )
        assert classify(facts) == (KIND_PRESENCE, "Zigbee2MQTT presence property")

    def test_zigbee2mqtt_radar_reporting_occupancy(self) -> None:
        """A radar Z2M exposes as ``occupancy`` is told by its settings."""
        facts = SensorFacts(
            has_device=True,
            platform="mqtt",
            unique_id="0xa4c138aabbccddee_occupancy_zigbee2mqtt",
            device_class="occupancy",
            siblings=(
                "0xa4c138aabbccddee_target_distance_zigbee2mqtt",
                "0xa4c138aabbccddee_fading_time_zigbee2mqtt",
            ),
        )
        assert classify(facts)[0] == KIND_PRESENCE

    def test_zigbee2mqtt_pir(self) -> None:
        facts = SensorFacts(
            has_device=True,
            platform="mqtt",
            unique_id="0x00158d0001234567_occupancy_zigbee2mqtt",
            device_class="occupancy",
            siblings=(
                "0x00158d0001234567_occupancy_timeout_zigbee2mqtt",
                "0x00158d0001234567_illuminance_zigbee2mqtt",
            ),
        )
        assert classify(facts)[0] == KIND_PIR

    @pytest.mark.parametrize(
        ("key", "kind"),
        [("tuya.bf1234presence_state", KIND_PRESENCE), ("tuya.bf1234pir", KIND_PIR)],
    )
    def test_tuya_categories(self, key: str, kind: str) -> None:
        facts = SensorFacts(has_device=True, platform="tuya", unique_id=key)
        assert classify(facts)[0] == kind

    def test_a_known_radar_model_with_no_telling_siblings(self) -> None:
        """Aqara FP1 on ZHA: the model table decides."""
        facts = SensorFacts(
            has_device=True,
            platform="zha",
            device_class="occupancy",
            manufacturer="aqara",
            models=("lumi.motion.ac01",),
            siblings=("fp1_identify", "fp1_lqi"),
        )
        assert classify(facts) == (
            KIND_PRESENCE,
            "known radar model (lumi.motion.ac01)",
        )

    def test_a_pir_beside_an_mmwave_on_one_board(self) -> None:
        """A board with both: the PIR entity is the PIR, the mmWave presence."""
        siblings = ("ep1_mmwave", "ep1_mmwave_distance", "ep1_pir_off_latency")
        pir = SensorFacts(
            has_device=True,
            platform="esphome",
            unique_id="ep1-binary_sensor-pir",
            own_name=" PIR",
            siblings=siblings,
        )
        mmwave = SensorFacts(
            has_device=True,
            platform="esphome",
            unique_id="ep1-binary_sensor-mmwave",
            own_name=" mmWave",
            siblings=siblings,
        )
        assert classify(pir)[0] == KIND_PIR
        assert classify(mmwave)[0] == KIND_PRESENCE

    def test_a_pir_named_plainly_on_a_board_whose_id_says_presence(self) -> None:
        """The integration's name decides before a device id that says both."""
        facts = SensorFacts(
            has_device=True,
            platform="esphome",
            unique_id="presence-board-binary_sensor-pir",
            own_name=" PIR",
            siblings=("presence_board_mmwave_distance",),
        )
        assert classify(facts)[0] == KIND_PIR

    def test_a_barometer_beside_a_pir_is_not_a_pad(self) -> None:
        """A multisensor's air pressure isn't a bed pad's."""
        facts = SensorFacts(
            has_device=True,
            platform="esphome",
            siblings=("hall_multi_pressure", "hall_multi_temperature"),
        )
        assert classify(facts)[0] == KIND_PIR

    def test_a_bed_pad_with_nothing_else_on_its_device(self) -> None:
        """A pad named as one by its integration holds, siblings or not."""
        facts = SensorFacts(
            has_device=True,
            platform="withings",
            own_name="in_bed In bed",
            device_class="occupancy",
        )
        assert classify(facts)[0] == KIND_PRESENCE

    @pytest.mark.parametrize(
        "own_name", [" Hall presence motion 1", " Study presence PIR"]
    )
    def test_a_name_that_says_both_decides_nothing(self, own_name: str) -> None:
        """A presence word from the area and a motion word from the sensor."""
        facts = SensorFacts(
            has_device=True,
            platform="demo",
            own_name=own_name,
            device_class="occupancy",
        )
        assert classify(facts) == (KIND_PIR, "nothing on the device says otherwise")

    def test_nothing_telling_is_a_pir(self) -> None:
        facts = SensorFacts(has_device=True, platform="zha", device_class="occupancy")
        assert classify(facts) == (KIND_PIR, "nothing on the device says otherwise")

    @pytest.mark.parametrize(
        ("entity_id", "kind"),
        [
            ("binary_sensor.office_desk_occupied", KIND_PRESENCE),
            ("binary_sensor.sofa_presence", KIND_PRESENCE),
            ("binary_sensor.downstairs_motion_group", KIND_PIR),
            ("binary_sensor.test_motion", KIND_PIR),
            # An area called "... presence" doesn't make its PIR one.
            ("binary_sensor.hall_presence_motion_1", KIND_PIR),
        ],
    )
    def test_a_helper_with_no_device_goes_by_its_entity_id(
        self, entity_id: str, kind: str
    ) -> None:
        """A group of PIRs stays PIR; a desk or sofa helper holds."""
        facts = SensorFacts(has_device=False, entity_id=entity_id, platform="group")
        assert classify(facts)[0] == kind


class TestModelTable:
    """The table generated from Zigbee2MQTT's device database."""

    @pytest.mark.parametrize(
        ("key", "kind"),
        [
            ("*|SML001", "pir"),
            ("*|SNZB-03PR2", "pir"),
            ("*|MS01", "pir"),
            ("*|lumi.motion.ac01", "radar"),
            ("*|lumi.sensor_occupy.agl1", "radar"),
            ("*|SNZB-06P", "radar"),
        ],
    )
    def test_known_models(self, key: str, kind: str) -> None:
        assert SENSOR_MODELS[key] == kind

    def test_it_is_substantial_and_only_has_two_kinds(self) -> None:
        assert len(SENSOR_MODELS) > 400
        assert set(SENSOR_MODELS.values()) == {"radar", "pir"}


class TestFromTheRegistries:
    """Facts read from Home Assistant's own device and entity registries."""

    async def test_an_mmwave_device(self, hass: HomeAssistant) -> None:
        owner = MockConfigEntry(domain="esphome")
        owner.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("esphome", "unity")},
            manufacturer="LoopOn",
            model="Unity",
        )
        registry = er.async_get(hass)
        target = registry.async_get_or_create(
            "binary_sensor",
            "esphome",
            "unity-binary_sensor-has_human_target",
            suggested_object_id="study_has_human_target",
            device_id=device.id,
            original_name="Has Human Target",
            original_device_class="occupancy",
        )
        registry.async_get_or_create(
            "sensor",
            "esphome",
            "unity-sensor-still_distance",
            suggested_object_id="study_still_distance",
            device_id=device.id,
            original_name="Still Distance",
        )
        facts = facts_for(hass, target.entity_id)
        assert facts.has_device
        assert facts.models == ("Unity",)
        assert any("still_distance" in s for s in facts.siblings)
        assert sensor_kind(hass, target.entity_id)[0] == KIND_PRESENCE

    async def test_a_renamed_sibling_doesnt_make_a_pir_a_radar(
        self, hass: HomeAssistant
    ) -> None:
        """Entity ids are the user's: only the integration's names count."""
        owner = MockConfigEntry(domain="zha")
        owner.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "00:17:88:01:0b:0a:05:63")},
            manufacturer="Philips",
            model="SML001",
        )
        registry = er.async_get(hass)
        target = registry.async_get_or_create(
            "binary_sensor",
            "zha",
            "00:17:88:01:0b:0a:05:63-2-1030",
            suggested_object_id="hall_occupancy",
            device_id=device.id,
            original_device_class="occupancy",
        )
        registry.async_get_or_create(
            "sensor",
            "zha",
            "00:17:88:01:0b:0a:05:63-1-1",
            suggested_object_id="hall_radar_battery",
            device_id=device.id,
            original_name="Battery",
        )
        assert sensor_kind(hass, target.entity_id)[0] == KIND_PIR

    async def test_an_unregistered_sensor(self, hass: HomeAssistant) -> None:
        """A YAML sensor with no unique id: device class from its state."""
        hass.states.async_set(
            "binary_sensor.yaml_pir", "off", {"device_class": "motion"}
        )
        assert sensor_kind(hass, "binary_sensor.yaml_pir") == (
            KIND_PIR,
            "motion device class",
        )


class TestCoordinatorCache:
    """The coordinator reads each kind once, and again after a registry change."""

    async def test_cached_then_cleared_on_registry_update(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        coordinator._sensor_kinds["binary_sensor.x"] = (KIND_PRESENCE, "cached")  # noqa: SLF001
        assert coordinator.sensor_kind("binary_sensor.x") == (KIND_PRESENCE, "cached")
        await coordinator.track_entity_state_changes(["binary_sensor.x"])
        coordinator._sensor_kinds["binary_sensor.x"] = (KIND_PRESENCE, "cached")  # noqa: SLF001
        hass.bus.async_fire(
            er.EVENT_ENTITY_REGISTRY_UPDATED,
            {"action": "create", "entity_id": "sensor.new_sibling"},
        )
        await hass.async_block_till_done()
        assert "binary_sensor.x" not in coordinator._sensor_kinds  # noqa: SLF001
        await coordinator.track_entity_state_changes([])


class TestKindChangeRefits:
    """A sensor that changes kind refits; the history stays (#896)."""

    def test_a_changed_kind_drops_the_fit_and_keeps_the_history(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure(["binary_sensor.a"], [KIND_PIR], rt.GROUP_OTHER)
        tracker.state.params = tracker.defaults
        tracker.state.fitted_at = datetime(2026, 12, 18, tzinfo=UTC)
        history = tracker.state.history
        # The same kinds again (every tick): the fit stays.
        tracker.configure(["binary_sensor.a"], [KIND_PIR], rt.GROUP_OTHER)
        assert tracker.state.params is not None
        tracker.configure(["binary_sensor.a"], [KIND_PRESENCE], rt.GROUP_OTHER)
        assert tracker.state.params is None
        assert tracker.state.fitted_at is None
        assert tracker.state.history is history

    def test_a_changed_kind_drops_its_learned_coverage(self) -> None:
        a, b = "binary_sensor.a", "binary_sensor.b"
        tracker = rt.RoomTracker()
        override = {b: False}
        tracker.configure(
            [a, b], [KIND_PRESENCE, KIND_PRESENCE], rt.GROUP_OTHER, override
        )
        tracker.state.partial_learned = {a: True, b: True}
        tracker.configure([a, b], [KIND_PIR, KIND_PRESENCE], rt.GROUP_OTHER, override)
        assert tracker.state.partial_learned == {b: True}  # only a changed
        assert tracker.state.partial_override == {b: False}

    def test_a_restored_tracker_keeps_its_fit(self) -> None:
        """The first configure after a restart, kinds unchanged, isn't a change."""
        state = rt.TrackerState(
            channels=["binary_sensor.a"],
            kinds=[KIND_PRESENCE],
            group=rt.GROUP_OTHER,
            fitted_at=datetime(2026, 12, 18, tzinfo=UTC),
        )
        tracker = rt.RoomTracker(rt.TrackerState.from_dict(state.to_dict()))
        tracker.configure(["binary_sensor.a"], [KIND_PRESENCE], rt.GROUP_OTHER)
        assert tracker.state.fitted_at is not None
