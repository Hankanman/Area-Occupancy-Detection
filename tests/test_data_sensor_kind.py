"""Tests for telling PIR from presence sensors by what the device is (#896)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.ground_truth import (
    LabelerState,
    LiveLabeler,
)
from custom_components.area_occupancy.tracker import (
    model as rt_model,
    room_tracker as rt,
    state as rt_state,
)
from custom_components.area_occupancy.tracker.model import KIND_PIR, KIND_PRESENCE
from custom_components.area_occupancy.tracker.sensor_kind import (
    SensorFacts,
    classify,
    facts_for,
    has_fixed_tail,
    sensor_kind,
    with_behaviour,
)
from custom_components.area_occupancy.tracker.sensor_models import SENSOR_MODELS
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.entity import entity_sources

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

    def test_a_radars_movement_entity_beside_its_occupancy_is_a_pir(self) -> None:
        """The Aqara FP1E on ZHA: an unnamed IAS-zone motion entity (#926)."""
        facts = SensorFacts(
            has_device=True,
            platform="zha",
            unique_id="54:ef:44:10:00:aa:bb:cc-1-1280",
            device_class="motion",
            manufacturer="Aqara",
            models=("lumi.sensor_occupy.agl1",),
            siblings=(
                "54_ef_44_10_00_aa_bb_cc_1_1030_occupancy",
                "54_ef_44_10_00_aa_bb_cc_1_approach_distance_approach_distance",
            ),
            held_sibling=True,
        )
        assert classify(facts) == (
            KIND_PIR,
            "movement entity beside the device's occupancy entity",
        )

    def test_a_moving_target_named_as_presence_is_still_the_pir(self) -> None:
        """ESPHome LD2410's "Moving Target": "target" reads as presence (#926)."""
        facts = SensorFacts(
            has_device=True,
            platform="esphome",
            unique_id="aabbcc-binary_sensor-has_moving_target",
            own_name=" Has Moving Target",
            device_class="motion",
            siblings=("aabbcc_sensor_moving_distance_moving_distance",),
            held_sibling=True,
        )
        assert classify(facts)[0] == KIND_PIR

    def test_a_lone_motion_entity_on_a_radar_stays_presence(self) -> None:
        """No held sibling: the motion class may be the radar's held output."""
        facts = SensorFacts(
            has_device=True,
            platform="zha",
            unique_id="54:ef:44:10:00:aa:bb:cc-1-1280",
            device_class="motion",
            siblings=("54_ef_44_10_00_aa_bb_cc_1_approach_distance",),
        )
        assert classify(facts)[0] == KIND_PRESENCE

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
        # The words that matched, not the whole sibling.
        assert "study_presence_unity" not in why

    def test_the_why_never_carries_a_hardware_id(self) -> None:
        """Users paste the why into public issues: no MAC from a unique id."""
        facts = SensorFacts(
            has_device=True,
            platform="esphome",
            unique_id="e0e2e6aabbcc-binary_sensor-zone_1",
            device_class="occupancy",
            siblings=("e0e2e6aabbcc_sensor_target_1_distance_target_1_distance",),
        )
        kind, why = classify(facts)
        assert kind == KIND_PRESENCE
        assert why == "radar on the same device (target_1_distance)"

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

    async def test_a_child_device_reads_its_parents_model(
        self, hass: HomeAssistant
    ) -> None:
        """A child device has no model of its own: its parent's counts (#921)."""
        owner = MockConfigEntry(domain="zha")
        owner.add_to_hass(hass)
        devices = dr.async_get(hass)
        parent = devices.async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "radar")},
            manufacturer="_TZE204",
            model="AY205Z",
        )
        child = devices.async_get_or_create_child(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "radar_zone")},
            parent_device_id=parent.id,
        )
        target = er.async_get(hass).async_get_or_create(
            "binary_sensor",
            "zha",
            "radar-zone-occupancy",
            device_id=child.id,
            original_device_class="occupancy",
        )
        facts = facts_for(hass, target.entity_id)
        assert facts.models == ("AY205Z",)
        assert sensor_kind(hass, target.entity_id) == (
            KIND_PRESENCE,
            "known radar model (AY205Z)",
        )

    async def test_a_child_device_with_its_parent_gone(
        self, hass: HomeAssistant
    ) -> None:
        """A parent that can't be found leaves the other rules to decide (#921)."""
        owner = MockConfigEntry(domain="zha")
        owner.add_to_hass(hass)
        devices = dr.async_get(hass)
        parent = devices.async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "radar")},
            manufacturer="_TZE204",
            model="AY205Z",
        )
        child = devices.async_get_or_create_child(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "radar_zone")},
            parent_device_id=parent.id,
        )
        target = er.async_get(hass).async_get_or_create(
            "binary_sensor",
            "zha",
            "radar-zone-occupancy",
            device_id=child.id,
            original_device_class="occupancy",
        )
        lookup = devices.async_get

        def without_parent(device_id: str) -> dr.AnyDeviceEntry | None:
            return None if device_id == parent.id else lookup(device_id)

        with patch.object(devices, "async_get", side_effect=without_parent):
            facts = facts_for(hass, target.entity_id)
        assert facts.models == ()
        assert classify(facts) == (KIND_PIR, "nothing on the device says otherwise")

    async def test_a_zone_on_a_child_device_sees_the_radar_on_its_parent(
        self, hass: HomeAssistant
    ) -> None:
        """A zone's own device has no radar readings; its parent does (#945)."""
        owner = MockConfigEntry(domain="esphome")
        owner.add_to_hass(hass)
        devices = dr.async_get(hass)
        main = devices.async_get_or_create(
            config_entry_id=owner.entry_id,
            connections={(dr.CONNECTION_NETWORK_MAC, "aa:bb:cc:dd:ee:ff")},
            manufacturer="Everything Smart Technology",
            model="Everything Presence Lite",
        )
        zone = devices.async_get_or_create_child(
            config_entry_id=owner.entry_id,
            identifiers={("esphome", "aa:bb:cc:dd:ee:ff_1")},
            parent_device_id=main.id,
        )
        registry = er.async_get(hass)
        target = registry.async_get_or_create(
            "binary_sensor",
            "esphome",
            "aabbccddeeff-binary_sensor-zone_1_occupancy",
            device_id=zone.id,
            original_name="Zone 1 Occupancy",
            original_device_class="occupancy",
        )
        registry.async_get_or_create(
            "sensor",
            "esphome",
            "aabbccddeeff-sensor-target_1_distance",
            device_id=main.id,
            original_name="Target 1 Distance",
        )
        registry.async_get_or_create(
            "switch",
            "esphome",
            "aabbccddeeff-switch-mmwave_bluetooth",
            device_id=main.id,
            original_name="mmWave Bluetooth",
        )
        kind, why = sensor_kind(hass, target.entity_id)
        assert kind == KIND_PRESENCE
        assert why.startswith("radar on the same device")

    async def test_a_zone_on_a_linked_sub_device_sees_the_radar_on_the_main_one(
        self, hass: HomeAssistant
    ) -> None:
        """ESPHome links a sub-device to the main one, same make and model (#945)."""
        owner = MockConfigEntry(domain="esphome")
        owner.add_to_hass(hass)
        devices = dr.async_get(hass)
        main = devices.async_get_or_create(
            config_entry_id=owner.entry_id,
            connections={(dr.CONNECTION_NETWORK_MAC, "aa:bb:cc:dd:ee:ff")},
            manufacturer="Everything Smart Technology",
            model="Everything Presence Lite",
        )
        zone = devices.async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("esphome", "aa:bb:cc:dd:ee:ff_2")},
            manufacturer="Everything Smart Technology",
            model="Everything Presence Lite",
            via_device_id=main.id,
        )
        registry = er.async_get(hass)
        target = registry.async_get_or_create(
            "binary_sensor",
            "esphome",
            "aabbccddeeff-binary_sensor-zone_2_occupancy",
            device_id=zone.id,
            original_name="Zone 2 Occupancy",
            original_device_class="occupancy",
        )
        registry.async_get_or_create(
            "sensor",
            "esphome",
            "aabbccddeeff-sensor-target_1_distance",
            device_id=main.id,
            original_name="Target 1 Distance",
        )
        assert sensor_kind(hass, target.entity_id)[0] == KIND_PRESENCE

    async def test_an_ld2410_reads_movement_as_pir_and_presence_as_presence(
        self, hass: HomeAssistant
    ) -> None:
        """ESPHome's LD2410 defaults: moving target motion, the rest occupancy (#926)."""
        owner = MockConfigEntry(domain="esphome")
        owner.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=owner.entry_id,
            connections={(dr.CONNECTION_NETWORK_MAC, "aa:bb:cc:00:11:22")},
            manufacturer="Espressif",
            model="esp32dev",
        )
        registry = er.async_get(hass)

        def binary(key: str, name: str, device_class: str) -> er.RegistryEntry:
            return registry.async_get_or_create(
                "binary_sensor",
                "esphome",
                f"aabbcc001122-binary_sensor-{key}",
                device_id=device.id,
                original_name=name,
                original_device_class=device_class,
            )

        moving = binary("has_moving_target", "Has Moving Target", "motion")
        target = binary("has_target", "Has Target", "occupancy")
        still = binary("has_still_target", "Has Still Target", "occupancy")
        registry.async_get_or_create(
            "sensor",
            "esphome",
            "aabbcc001122-sensor-moving_distance",
            device_id=device.id,
            original_name="Moving Distance",
        )
        assert facts_for(hass, moving.entity_id).held_sibling
        assert sensor_kind(hass, moving.entity_id)[0] == KIND_PIR
        assert sensor_kind(hass, target.entity_id)[0] == KIND_PRESENCE
        assert sensor_kind(hass, still.entity_id)[0] == KIND_PRESENCE

    async def test_the_users_class_counts_for_a_held_sibling(
        self, hass: HomeAssistant
    ) -> None:
        """A sibling the user set to occupancy counts, as for the sensor itself."""
        owner = MockConfigEntry(domain="zha")
        owner.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "54:ef:44:10:00:aa:bb:cc")},
            manufacturer="Aqara",
            model="lumi.sensor_occupy.agl1",
        )
        registry = er.async_get(hass)
        motion = registry.async_get_or_create(
            "binary_sensor",
            "zha",
            "54:ef:44:10:00:aa:bb:cc-1-1280",
            device_id=device.id,
            original_device_class="motion",
        )
        other = registry.async_get_or_create(
            "binary_sensor",
            "zha",
            "54:ef:44:10:00:aa:bb:cc-1-1030",
            device_id=device.id,
            original_device_class="opening",
        )
        registry.async_get_or_create(
            "sensor",
            "zha",
            "54:ef:44:10:00:aa:bb:cc-1-approach_distance",
            device_id=device.id,
            original_name="Approach distance",
        )
        assert sensor_kind(hass, motion.entity_id)[0] == KIND_PRESENCE
        _ = registry.async_update_entity(other.entity_id, device_class="occupancy")
        assert facts_for(hass, motion.entity_id).held_sibling
        assert sensor_kind(hass, motion.entity_id)[0] == KIND_PIR

    async def test_a_zigbee_sensor_doesnt_read_its_coordinator(
        self, hass: HomeAssistant
    ) -> None:
        """Linked to a different model (a coordinator) is not the same device."""
        owner = MockConfigEntry(domain="zha")
        owner.add_to_hass(hass)
        devices = dr.async_get(hass)
        coordinator = devices.async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "coordinator")},
            manufacturer="Nabu Casa",
            model="SkyConnect",
        )
        pir = devices.async_get_or_create(
            config_entry_id=owner.entry_id,
            identifiers={("zha", "00:12:4b:00:23:b3:74:03")},
            manufacturer="eWeLink",
            model="MS01",
            via_device_id=coordinator.id,
        )
        registry = er.async_get(hass)
        target = registry.async_get_or_create(
            "binary_sensor",
            "zha",
            "00:12:4b:00:23:b3:74:03-1-1280",
            device_id=pir.id,
            original_device_class="motion",
        )
        # Contrived, to prove the coordinator's entities aren't read.
        registry.async_get_or_create(
            "sensor",
            "zha",
            "coordinator-radar",
            device_id=coordinator.id,
            original_name="Radar",
        )
        facts = facts_for(hass, target.entity_id)
        assert not any("radar" in s for s in facts.siblings)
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
        coordinator.ground_truth.sensor_kinds["binary_sensor.x"] = (
            KIND_PRESENCE,
            "cached",
        )
        assert coordinator.ground_truth.sensor_kind("binary_sensor.x") == (
            KIND_PRESENCE,
            "cached",
        )
        await coordinator.source_entities.async_track(["binary_sensor.x"])
        coordinator.ground_truth.sensor_kinds["binary_sensor.x"] = (
            KIND_PRESENCE,
            "cached",
        )
        hass.bus.async_fire(
            er.EVENT_ENTITY_REGISTRY_UPDATED,
            {"action": "create", "entity_id": "sensor.new_sibling"},
        )
        await hass.async_block_till_done()
        assert "binary_sensor.x" not in coordinator.ground_truth.sensor_kinds
        await coordinator.source_entities.async_track([])


class TestBehaviourDecidesOnlyTheUnknown:
    """Where nothing says which kind it is, how it behaves does (#1055)."""

    @pytest.mark.parametrize(
        "facts",
        [
            SensorFacts(has_device=True, device_class="occupancy"),
            SensorFacts(has_device=True),
            SensorFacts(has_device=False, entity_id="binary_sensor.lounge"),
            SensorFacts(has_device=False, entity_id="binary_sensor.lounge_motion"),
        ],
    )
    def test_each_fallback_follows_behaviour(self, facts: SensorFacts) -> None:
        found = classify(facts)
        assert with_behaviour(found, False) == (KIND_PIR, found[1])
        assert with_behaviour(found, True)[0] == KIND_PRESENCE

    @pytest.mark.parametrize(
        "facts",
        [
            HUE_SML001,
            EWELINK_MS01,
            SONOFF_SNZB_03PR2,
            ESPHOME_UNITY_MMWAVE,
            ESPHOME_BED_PAD,
            SensorFacts(has_device=True, platform="tuya", unique_id="x_pir"),
            SensorFacts(has_device=True, own_name="motion"),
            SensorFacts(has_device=True, device_class="motion"),
            SensorFacts(has_device=False, device_class="motion"),
            SensorFacts(has_device=False, entity_id="binary_sensor.lounge_pir"),
        ],
    )
    def test_anything_that_says_still_wins(self, facts: SensorFacts) -> None:
        found = classify(facts)
        assert with_behaviour(found, True) == found

    async def test_the_coordinator_reads_the_fullest_history(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Shared between areas, one kind; and it stays presence near the line."""
        sensor = "binary_sensor.unknown"
        few = LabelerState(durations={sensor: [3600.0] * 19})
        coordinator.ground_truth.labelers = {"a": LiveLabeler(few)}
        assert coordinator.ground_truth.sensor_kind(sensor)[0] == KIND_PIR

        near = LabelerState(durations={sensor: [3600.0] * 3 + [60.0] * 47})
        coordinator.ground_truth.labelers["b"] = LiveLabeler(near)
        assert coordinator.ground_truth.sensor_kind(sensor)[0] == KIND_PIR
        near.pulse[sensor] = False
        kind, why = coordinator.ground_truth.sensor_kind(sensor)
        assert kind == KIND_PRESENCE
        assert "30 minutes" in why


class TestKindChangeRefits:
    """A sensor that changes kind refits; the history stays (#896)."""

    def test_a_changed_kind_drops_the_fit_and_keeps_the_history(self) -> None:
        tracker = rt.RoomTracker()
        tracker.configure(["binary_sensor.a"], [KIND_PIR], rt_model.GROUP_OTHER)
        tracker.state.params = tracker.defaults
        tracker.state.fitted_at = datetime(2026, 12, 18, tzinfo=UTC)
        history = tracker.state.history
        # The same kinds again (every tick): the fit stays.
        tracker.configure(["binary_sensor.a"], [KIND_PIR], rt_model.GROUP_OTHER)
        assert tracker.state.params is not None
        tracker.configure(["binary_sensor.a"], [KIND_PRESENCE], rt_model.GROUP_OTHER)
        assert tracker.state.params is None
        assert tracker.state.fitted_at is None
        assert tracker.state.history is history

    def test_a_changed_kind_drops_its_learned_coverage(self) -> None:
        a, b = "binary_sensor.a", "binary_sensor.b"
        tracker = rt.RoomTracker()
        override = {b: False}
        tracker.configure(
            [a, b], [KIND_PRESENCE, KIND_PRESENCE], rt_model.GROUP_OTHER, override
        )
        tracker.state.partial_learned = {a: True, b: True}
        tracker.configure(
            [a, b], [KIND_PIR, KIND_PRESENCE], rt_model.GROUP_OTHER, override
        )
        assert tracker.state.partial_learned == {b: True}  # only a changed
        assert tracker.state.partial_override == {b: False}

    def test_a_restored_tracker_keeps_its_fit(self) -> None:
        """The first configure after a restart, kinds unchanged, isn't a change."""
        state = rt_state.TrackerState(
            channels=["binary_sensor.a"],
            kinds=[KIND_PRESENCE],
            group=rt_model.GROUP_OTHER,
            fitted_at=datetime(2026, 12, 18, tzinfo=UTC),
        )
        tracker = rt.RoomTracker(rt_state.TrackerState.from_dict(state.to_dict()))
        tracker.configure(["binary_sensor.a"], [KIND_PRESENCE], rt_model.GROUP_OTHER)
        assert tracker.state.fitted_at is not None


class TestFixedTail:
    """Which sensors can have a clear time learned (#868)."""

    PIR = "binary_sensor.pir"

    def _register(
        self, hass: HomeAssistant, platform: str, device_id: str | None = None
    ) -> str:
        return (
            er.async_get(hass)
            .async_get_or_create("binary_sensor", platform, "one", device_id=device_id)
            .entity_id
        )

    @pytest.mark.parametrize(
        ("platform", "expected"),
        [
            ("zha", True),
            ("mqtt", True),
            ("area_occupancy", False),
            ("bayesian", False),
            ("frigate", False),
            ("group", False),
            ("magic_areas", False),
            ("nodered", False),
            ("template", False),
            ("threshold", False),
            ("trend", False),
        ],
    )
    def test_by_platform(
        self, hass: HomeAssistant, platform: str, expected: bool
    ) -> None:
        assert has_fixed_tail(hass, self._register(hass, platform)) is expected

    def test_a_list_of_members_marks_a_group(self, hass: HomeAssistant) -> None:
        entity_id = self._register(hass, "zha")
        hass.states.async_set(entity_id, "off", {"entity_id": [self.PIR]})
        assert not has_fixed_tail(hass, entity_id)

    def test_a_sensor_no_integration_provides(self, hass: HomeAssistant) -> None:
        hass.states.async_set(self.PIR, "off", {"device_class": "motion"})
        assert not has_fixed_tail(hass, self.PIR)

    def test_yaml_mqtt_without_a_unique_id(self, hass: HomeAssistant) -> None:
        entity_sources(hass)[self.PIR] = {"domain": "mqtt", "custom_component": False}
        assert has_fixed_tail(hass, self.PIR)

    def test_a_cameras_motion_sensor(self, hass: HomeAssistant) -> None:
        owner = MockConfigEntry(domain="test")
        owner.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=owner.entry_id, identifiers={("test", "cam")}
        )
        entity_id = self._register(hass, "reolink", device.id)
        assert has_fixed_tail(hass, entity_id)
        er.async_get(hass).async_get_or_create(
            "camera", "reolink", "stream", device_id=device.id
        )
        assert not has_fixed_tail(hass, entity_id)
