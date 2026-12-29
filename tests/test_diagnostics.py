"""Tests for diagnostics export."""

from __future__ import annotations

import json
from unittest.mock import Mock, PropertyMock, patch

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.diagnostics import (
    async_get_config_entry_diagnostics,
)
from custom_components.area_occupancy.tracker.model import GROUP_OTHER, KIND_PIR
from custom_components.area_occupancy.tracker.room_tracker import RoomTracker
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant


@pytest.fixture
def entry_with_runtime_data(
    coordinator: AreaOccupancyCoordinator,
):
    """Wire the autouse coordinator into the config entry's runtime_data.

    Mirrors what __init__.async_setup_entry does in production so the
    diagnostics entry point can resolve the coordinator from the entry.
    """
    entry = coordinator.config_entry
    entry.runtime_data = coordinator
    return entry


class TestDiagnosticsExport:
    """Cover the public async_get_config_entry_diagnostics entry point."""

    @pytest.mark.parametrize("decay_enabled", [True, False])
    async def test_room_tracker_distinguishes_engagement_from_use(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
        decay_enabled: bool,
    ) -> None:
        """An engaged tracker is visible even when decay is disabled."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        tracker = RoomTracker()
        tracker.configure(["binary_sensor.room_motion"], [KIND_PIR], GROUP_OTHER)
        tracker.state.engaged = True
        _ = coordinator.fusion.ensure_learner(area_name)
        with (
            patch.object(area.config.decay, "enabled", decay_enabled),
            patch.object(
                coordinator.room_trackers, "tracker_for", return_value=tracker
            ),
        ):
            result = await async_get_config_entry_diagnostics(
                hass, entry_with_runtime_data
            )

        snapshot = next(a for a in result["areas"] if a["area_name"] == area_name)
        block = snapshot["current"]["room_tracker"]
        assert block["engaged"] is True
        assert block["in_use"] is decay_enabled
        assert block["channels"] == {"binary_sensor.room_motion": KIND_PIR}
        assert block["on_threshold"] == area.threshold()
        assert block["clear_threshold"] == 0.03
        assert block["learned_threshold"]["on"] is None
        assert block["learned_threshold"]["clear"] is None
        # Learned weights don't apply while the tracker is in use (#1226).
        fusion = snapshot["current"]["fusion"]
        assert fusion["room_tracker_in_use"] is decay_enabled

    @pytest.mark.asyncio
    async def test_returns_full_snapshot(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """Happy path: snapshot has integration, areas and storage sections."""
        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        assert "integration" in result
        assert "areas" in result
        assert "storage" in result
        assert "database" not in result

        integration = result["integration"]
        assert integration["entry_id"] == entry_with_runtime_data.entry_id
        assert integration["area_count"] == len(coordinator.areas)
        assert "version" in integration
        assert "config_version" in integration
        assert "setup_complete" in integration

    @pytest.mark.asyncio
    async def test_snapshot_is_json_serializable(
        self,
        hass: HomeAssistant,
        entry_with_runtime_data,
    ) -> None:
        """HA core serializes diagnostics as JSON; nothing exotic must leak."""
        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        # json.dumps will raise TypeError on datetimes, enums, dataclasses, etc.
        json.dumps(result, allow_nan=False)

    @pytest.mark.parametrize(
        ("learned", "written"),
        [
            ((21.5, float("inf")), [21.5, None]),
            ((float("-inf"), 21.5), [None, 21.5]),
            ((18.0, 21.5), [18.0, 21.5]),
        ],
    )
    async def test_open_learned_range_is_valid_json(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
        learned: tuple[float, float],
        written: list[float | None],
    ) -> None:
        """A learned range's open end is null, as JSON has no infinity."""
        area = next(iter(coordinator.areas.values()))
        entity = next(iter(area.entities.entities.values()))
        entity.learned_active_range = learned

        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        json.dumps(result, allow_nan=False)
        [snapshot] = [
            item
            for block in result["areas"]
            if block["area_name"] == area.area_name
            for item in block["entities"]
            if item["entity_id"] == entity.entity_id
        ]
        assert snapshot["learned_active_range"] == written

    @pytest.mark.asyncio
    async def test_returns_error_when_coordinator_missing(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Diagnostics must degrade gracefully when called pre-setup."""
        entry = coordinator.config_entry
        entry.runtime_data = None

        result = await async_get_config_entry_diagnostics(hass, entry)

        assert result["error"] == "coordinator_not_initialized"
        assert result["entry_id"] == entry.entry_id

    @pytest.mark.asyncio
    async def test_each_area_has_expected_sections(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """Per-area snapshot exposes config, current state, prior, entities, health."""
        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        assert len(result["areas"]) == len(coordinator.areas)
        for area in result["areas"]:
            assert "area_name" in area
            assert "purpose" in area
            assert "threshold" in area
            assert "current" in area
            assert "prior" in area
            assert "config" in area
            assert "entities" in area
            assert "health" in area

            current = area["current"]
            assert "probability" in current
            assert "occupied" in current
            assert "decay_factor" in current
            assert "entity_count" in current
            # Each motion sensor's kind and the rule behind it (#896): every
            # motion sensor, and nothing else.
            entities = coordinator.areas[area["area_name"]].entities.entities
            motion = {
                entity_id
                for entity_id, entity in entities.items()
                if entity.type.input_type == InputType.MOTION
            }
            assert motion, "the fixture area should have a motion sensor"
            assert len(motion) < len(entities), "and a non-motion sensor"
            assert set(current["sensor_kinds"]) == motion
            for kind in current["sensor_kinds"].values():
                assert kind["kind"] in ("pir", "presence")
                assert kind["why"]

            prior = area["prior"]
            assert "prior_value" in prior
            assert "global_prior" in prior
            assert "time_prior" in prior
            assert "min_prior_floor_applied" in prior

    @pytest.mark.asyncio
    async def test_entity_snapshot_shape(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """Each entity entry surfaces likelihoods, evidence, and decay state."""
        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        for area in result["areas"]:
            for entity in area["entities"]:
                assert "entity_id" in entity
                assert "input_type" in entity
                assert "weight" in entity
                assert "prob_given_true" in entity
                assert "prob_given_false" in entity
                assert "evidence" in entity
                assert "decay" in entity

                decay = entity["decay"]
                assert "is_decaying" in decay
                assert "half_life" in decay
                assert "decay_factor" in decay

    @pytest.mark.asyncio
    async def test_health_section_present_with_no_issues(
        self,
        hass: HomeAssistant,
        entry_with_runtime_data,
    ) -> None:
        """Fresh coordinator has no health issues but still exports the section."""
        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        for area in result["areas"]:
            health = area["health"]
            assert "issue_count" in health
            assert health["issue_count"] == len(health["issues"])

    @pytest.mark.asyncio
    async def test_pipeline_health_issue_serializes_with_null_input_type(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """Pipeline issues have ``input_type=None``; diagnostics must not crash.

        Regression: an earlier version called ``issue.input_type.value``
        unconditionally. For pipeline-scope issues that's an
        ``AttributeError`` and the whole area's health snapshot fell back
        to a ``health_error`` field, hiding the issue from the dump.
        """
        # Seed a pipeline-scope issue on every area so the serializer hits
        # the null input_type branch.
        with patch("custom_components.area_occupancy.health.monitor.ir"):
            for area in coordinator.areas.values():
                area.health_monitor.check_pipeline_health(
                    area_age_hours=24 * 14,
                    has_global_prior=False,
                    last_analysis_duration_ms=None,
                    correlation_failure_count=0,
                    correlatable_entity_count=0,
                )

        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        for area in result["areas"]:
            assert "health_error" not in area
            health = area["health"]
            pipeline = [
                i for i in health["issues"] if i["issue_type"] == "insufficient_priors"
            ]
            assert len(pipeline) == 1
            assert pipeline[0]["input_type"] is None
            assert pipeline[0]["entity_id"] is None

    @pytest.mark.asyncio
    async def test_storage_section_reports_the_seeding(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """The storage section says where learning lives and how seeding went."""
        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        storage = result["storage"]
        assert storage["backend"] == "statistics"
        assert storage["migrated_from_database"] is True
        assert storage["all_seeded"] is False
        assert "all_areas" in storage["zones"]
        assert result["transitions"] == {"seeded": False, "chains": 0}

    @pytest.mark.asyncio
    async def test_resilient_to_per_area_failure(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """A failure in one section must not poison the whole diagnostic."""
        # Force area.probability() to raise; the other sections must still come back.
        with patch(
            "custom_components.area_occupancy.area.area.Area.probability",
            side_effect=RuntimeError("boom"),
        ):
            result = await async_get_config_entry_diagnostics(
                hass, entry_with_runtime_data
            )

        assert "areas" in result
        for area in result["areas"]:
            # The area entry exists and captured the failure of the failing section.
            assert "area_name" in area
            assert "current_error" in area
            # Other sections still populated.
            assert "prior" in area
            assert "entities" in area
            assert "health" in area

    @pytest.mark.asyncio
    async def test_house_context_block_after_a_tick(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """Each area's context cells and the house's current context (#690)."""
        area_name = coordinator.get_area_names()[0]
        await coordinator.update()

        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        area_snapshot = next(a for a in result["areas"] if a["area_name"] == area_name)
        block = area_snapshot["current"]["house_context"]
        assert block["current_cell"] is not None
        # No counted day yet: context leaves the prior alone.
        assert block["current_factor"] == 0.0
        assert result["house_context"]["current"]["home"] in (
            "home",
            "away",
            "unknown",
        )
        assert "adjacency" not in area_snapshot["current"]
        json.dumps(result)

    @pytest.mark.asyncio
    async def test_house_context_block_omitted_before_first_tick(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data,
    ) -> None:
        """No tick yet → no context counts for the area."""
        area_name = coordinator.get_area_names()[0]

        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        area_snapshot = next(a for a in result["areas"] if a["area_name"] == area_name)
        assert "house_context" not in area_snapshot["current"]


class TestDiagnosticsFailures:
    """Whatever can't be read is named, and the rest still comes."""

    @pytest.mark.parametrize(
        ("broken", "error_key", "still_there"),
        [
            ("purpose", "config_error", "entities"),
            ("weights", "config_snapshot_error", "current"),
            ("prior", "prior_error", "entities"),
            ("entities", "entities_error", "health"),
            ("health", "health_error", "entities"),
        ],
    )
    async def test_one_unreadable_part_of_an_area(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data: ConfigEntry,
        monkeypatch: pytest.MonkeyPatch,
        broken: str,
        error_key: str,
        still_there: str,
    ) -> None:
        """The section says what failed; the others are filled in."""
        area = next(iter(coordinator.areas.values()))
        boom = Mock(side_effect=RuntimeError("boom"))
        if broken in ("purpose", "weights"):
            monkeypatch.delattr(area.config, broken)
        elif broken == "prior":
            monkeypatch.setattr(area.prior, "diagnostic_snapshot", boom)
        elif broken == "entities":
            monkeypatch.setattr(coordinator, "get_cached_correlations", boom)
        else:
            monkeypatch.setattr(
                type(area), "health_monitor", property(lambda _: object())
            )

        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        snapshot = next(a for a in result["areas"] if a["area_name"] == area.area_name)
        assert snapshot[error_key]
        assert still_there in snapshot
        assert result["storage"]["backend"] == "statistics"
        json.dumps(result, allow_nan=False)

    async def test_unreadable_settings_and_storage(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data: ConfigEntry,
    ) -> None:
        """Both are named, and every area is still described."""
        with (
            patch.object(
                type(coordinator.integration_config),
                "people",
                new_callable=PropertyMock,
                side_effect=TypeError("bad people"),
            ),
            patch.object(
                coordinator.zones, "members", side_effect=RuntimeError("no zones")
            ),
        ):
            result = await async_get_config_entry_diagnostics(
                hass, entry_with_runtime_data
            )

        assert "bad people" in result["integration"]["config_error"]
        assert "people_count" not in result["integration"]
        assert "no zones" in result["storage"]["error"]
        assert len(result["areas"]) == len(coordinator.areas)

    async def test_learned_fusion_weights_are_shown(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data: ConfigEntry,
    ) -> None:
        """The learner is given each sensor's configured weight to compare with."""
        area = next(iter(coordinator.areas.values()))
        learner = Mock()
        learner.snapshot.return_value = {"gate": "closed"}
        with patch.object(coordinator.fusion, "learner_for", return_value=learner):
            result = await async_get_config_entry_diagnostics(
                hass, entry_with_runtime_data
            )

        snapshot = next(a for a in result["areas"] if a["area_name"] == area.area_name)
        assert snapshot["current"]["fusion"] == {"gate": "closed"}
        assert learner.snapshot.call_args_list[0].args[0] == {
            entity_id: entity.configured_weight
            for entity_id, entity in area.entities.entities.items()
        }

    async def test_the_settings_snapshot_counts_without_naming_people(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        entry_with_runtime_data: ConfigEntry,
    ) -> None:
        """People are a number, and an area's settings count its sensors."""
        entry_with_runtime_data.options = {
            "people": [
                {
                    "person_entity": "person.private_name",
                    "sleep_sensors": ["binary_sensor.private_bed"],
                    "sleep_area_id": "elsewhere",
                }
            ]
        }

        result = await async_get_config_entry_diagnostics(hass, entry_with_runtime_data)

        assert result["integration"]["people_count"] == 1
        assert "private_" not in json.dumps(result)
        for area in result["areas"]:
            assert all(
                isinstance(count, int)
                for count in area["config"]["sensor_counts"].values()
            )
