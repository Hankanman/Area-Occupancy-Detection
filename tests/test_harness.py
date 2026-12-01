"""Tests for the throwaway-instance harness (``harness/``).

Only the deterministic parts are covered here -- profiles, generated YAML,
seeded storage and synthesised history. Starting a real Home Assistant is
what ``scripts/harness verify`` is for; these tests guard the pieces that
decide what that instance will contain, so a broken generator is caught in
CI rather than in a five-minute boot.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import tarfile
from unittest.mock import Mock

import pytest
import sqlalchemy as sa
import yaml

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_AREAS,
    CONF_DECAY_HALF_LIFE,
    CONF_MOTION_SENSORS,
    CONF_VERSION,
    DB_NAME,
    DB_SCHEMA_VERSION,
    DOMAIN,
    RETIRED_STORES,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.db.schema import Entities
from harness import (
    __main__ as harness_cli,
    backfill,
    history,
    instance as instance_module,
    mock_config,
    score,
    simulate,
    snapshots,
    storage,
    upgrade,
)
from harness.profiles import (
    CHANNELS,
    FAULT_SILENT,
    PROFILES,
    AreaSpec,
    OccupancySpec,
    Profile,
    area_entities,
    get_profile,
)
from homeassistant.components.http import config as ha_http_config

FIXED_END = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)


@pytest.fixture
def profile() -> Profile:
    """A two-area profile small enough to generate quickly."""
    return Profile(
        name="test",
        description="test profile",
        areas=(
            AreaSpec(
                slug="living_room",
                name="Living Room",
                purpose="social",
                channels={"motion": 2, "media": 1, "temperature": 1},
                occupancy=OccupancySpec(hourly=(0.4,) * 24, mean_visit_minutes=45.0),
                adjacent=("kitchen", "not_in_profile"),
            ),
            AreaSpec(
                slug="kitchen",
                name="Kitchen",
                purpose="food_prep",
                channels={"motion": 1},
                occupancy=OccupancySpec(hourly=(0.1,) * 24, mean_visit_minutes=15.0),
                adjacent=("living_room",),
            ),
        ),
    )


class TestProfiles:
    def test_shipped_profiles_are_self_consistent(self) -> None:
        for name, shipped in PROFILES.items():
            assert shipped.name == name
            assert shipped.areas, f"{name} has no areas"
            slugs = [area.slug for area in shipped.areas]
            assert len(slugs) == len(set(slugs))
            for area in shipped.areas:
                assert set(area.channels) <= set(CHANNELS)

    def test_unknown_profile_names_the_alternatives(self) -> None:
        with pytest.raises(SystemExit, match="house"):
            get_profile("nope")

    def test_occupancy_needs_a_full_day(self) -> None:
        with pytest.raises(ValueError, match="24 values"):
            OccupancySpec(hourly=(0.5,) * 23)

    def test_weekend_scaling_clamps(self) -> None:
        spec = OccupancySpec(hourly=(0.8,) * 24, weekend_scale=2.0)
        assert spec.fraction_at(12, weekday=0) == 0.8
        assert spec.fraction_at(12, weekday=5) == 1.0

    def test_entity_ids_follow_the_channel_domain(self, profile: Profile) -> None:
        entities = area_entities(profile.area("living_room"))
        assert entities["motion"] == [
            "binary_sensor.living_room_motion_1",
            "binary_sensor.living_room_motion_2",
        ]
        assert entities["media"] == ["media_player.living_room_media_1"]
        assert entities["temperature"] == ["sensor.living_room_temperature_1"]


class TestMockConfig:
    def test_every_configured_sensor_has_a_backing_entity(
        self, profile: Profile
    ) -> None:
        # Nothing an area points at may be missing, or the instance loads
        # with dead sensors: every one is a mock device's entity.
        spec = mock_config.device_spec(profile)
        defined = {entity["entity_id"] for entity in spec["entities"]}
        for entity in spec["entities"]:
            assert entity["device"] in spec["devices"]

        for area in profile.areas:
            for entities in area_entities(area).values():
                for entity_id in entities:
                    assert entity_id in defined

    def test_knobs_exist_for_every_mock_entity(self, profile: Profile) -> None:
        document = yaml.safe_load(
            mock_config.render(
                profile, time_zone="Europe/London", frontend=True, port=8123
            )
        )
        helpers = (
            {f"input_boolean.{key}" for key in document.get("input_boolean", {})}
            | {f"input_select.{key}" for key in document.get("input_select", {})}
            | {f"input_number.{key}" for key in document.get("input_number", {})}
            | {f"input_button.{key}" for key in document.get("input_button", {})}
        )
        knobs = {
            entity["knob"] for entity in mock_config.device_spec(profile)["entities"]
        }
        # Every entity's helper exists, and every helper drives something.
        # The live simulation's pause switch drives no sensor: the simulator
        # reads it over the API.
        assert knobs <= helpers
        assert simulate.PAUSE_SWITCH in helpers
        assert helpers - knobs == {simulate.PAUSE_SWITCH}

    def test_no_http_block_is_rendered(self, profile: Profile) -> None:
        document = yaml.safe_load(
            mock_config.render(profile, time_zone="UTC", frontend=False, port=9999)
        )
        # Since 2026.9 an http: block is migrated into the HTTP config store
        # as an unconfirmed trial that reverts after five minutes, restarting
        # Home Assistant to do it. The port is seeded as the confirmed config
        # instead, so the YAML must not mention it.
        assert "http" not in document
        # Without the frontend the API pieces have to be asked for explicitly.
        assert "onboarding" in document
        assert "frontend" not in document

    def test_recorder_is_always_configured(self, profile: Profile) -> None:
        # The analysis pipeline's first step goes through the recorder and
        # raises without it, so an instance without one is not usable.
        document = yaml.safe_load(
            mock_config.render(profile, time_zone="UTC", frontend=True, port=8123)
        )
        assert "recorder" in document


class TestHttpConfig:
    def test_port_is_seeded_as_the_confirmed_config(self, tmp_path) -> None:
        storage.write_http_config(tmp_path, 54321)
        document = json.loads(
            (tmp_path / ".storage" / "http").read_text(encoding="utf-8")
        )

        assert document["data"]["stable"]["server_port"] == 54321
        # A pending config is a five-minute trial that reverts; there must not
        # be one, and the YAML migration must look done so a stray http:
        # block cannot stage one either.
        assert document["data"]["pending"] is None
        assert document["data"]["yaml_migration_done"] is True

    def test_store_carries_the_cores_version_stamps(self, tmp_path) -> None:
        storage.write_http_config(tmp_path, 8123)
        document = json.loads(
            (tmp_path / ".storage" / "http").read_text(encoding="utf-8")
        )
        assert document["version"] == ha_http_config.STORAGE_VERSION
        assert document["minor_version"] == ha_http_config.STORAGE_MINOR_VERSION
        assert document["key"] == ha_http_config.STORAGE_KEY


class TestStorage:
    def test_current_version_writes_one_subentry_per_area(
        self, tmp_path, profile: Profile
    ) -> None:
        entry_id = storage.write_config_entry(tmp_path, profile)
        entry = storage.read_config_entry(tmp_path)

        assert entry is not None
        assert entry["entry_id"] == entry_id
        assert entry["domain"] == DOMAIN
        assert entry["version"] == CONF_VERSION
        assert CONF_AREAS not in entry["data"]
        assert {sub["unique_id"] for sub in entry["subentries"]} == {
            "living_room",
            "kitchen",
        }
        assert all(
            sub["subentry_type"] == SUBENTRY_TYPE_AREA for sub in entry["subentries"]
        )

    def test_legacy_version_keeps_areas_in_the_old_list(
        self, tmp_path, profile: Profile
    ) -> None:
        storage.write_config_entry(
            tmp_path, profile, entry_version=storage.LEGACY_ENTRY_VERSION
        )
        entry = storage.read_config_entry(tmp_path)

        assert entry is not None
        assert entry["version"] == storage.LEGACY_ENTRY_VERSION
        assert entry["subentries"] == []
        assert [area[CONF_AREA_ID] for area in entry["data"][CONF_AREAS]] == [
            "living_room",
            "kitchen",
        ]

    def test_unsupported_version_is_rejected(self, tmp_path, profile: Profile) -> None:
        with pytest.raises(ValueError, match="entry_version"):
            storage.write_config_entry(tmp_path, profile, entry_version=17)

    def test_area_config_drops_unknown_adjacency_and_keeps_the_sentinel(
        self, profile: Profile
    ) -> None:
        config = storage.area_config(profile.area("living_room"), profile)

        assert config["adjacent_areas"] == ["kitchen"]
        assert config[CONF_MOTION_SENSORS] == [
            "binary_sensor.living_room_motion_1",
            "binary_sensor.living_room_motion_2",
        ]
        # 0 means "use the purpose default"; seeds keep that path in play.
        assert config[CONF_DECAY_HALF_LIFE] == 0

    def test_area_registry_names_every_area(self, tmp_path, profile: Profile) -> None:
        storage.write_area_registry(tmp_path, profile)
        document = json.loads(
            (tmp_path / ".storage" / "core.area_registry").read_text(encoding="utf-8")
        )
        areas = {area["id"]: area["name"] for area in document["data"]["areas"]}
        assert areas == {"living_room": "Living Room", "kitchen": "Kitchen"}


class TestHistory:
    @pytest.fixture
    def generated(self, profile: Profile) -> dict[str, history.AreaHistory]:
        return history.generate(
            profile, days=2, time_zone="UTC", seed=99, end=FIXED_END
        )

    def test_generation_is_reproducible(self, profile: Profile) -> None:
        first = history.generate(
            profile, days=1, time_zone="UTC", seed=5, end=FIXED_END
        )
        second = history.generate(
            profile, days=1, time_zone="UTC", seed=5, end=FIXED_END
        )
        assert [run.start for run in first["kitchen"].occupied] == [
            run.start for run in second["kitchen"].occupied
        ]

    def test_occupancy_tracks_the_routine(
        self, generated: dict[str, history.AreaHistory]
    ) -> None:
        # The chain is solved so its stationary occupancy matches the
        # routine; over two days it should land near it.
        assert generated["living_room"].global_prior == pytest.approx(0.4, abs=0.15)
        assert generated["kitchen"].global_prior == pytest.approx(0.1, abs=0.1)

    def test_runs_cover_the_window_without_gaps(
        self, generated: dict[str, history.AreaHistory]
    ) -> None:
        area = generated["living_room"]
        sensor = next(
            item for item in area.sensors if item.entity_id.endswith("motion_1")
        )
        assert sensor.runs[0].start == area.start
        assert sensor.runs[-1].end == area.end
        for earlier, later in zip(sensor.runs, sensor.runs[1:], strict=False):
            assert earlier.end == later.start
            assert earlier.active is not later.active

    def test_numeric_channels_produce_samples_not_runs(
        self, generated: dict[str, history.AreaHistory]
    ) -> None:
        sensor = next(
            item
            for item in generated["living_room"].sensors
            if item.channel == "temperature"
        )
        assert not sensor.runs
        assert sensor.samples
        values = [value for _, value in sensor.samples]
        assert min(values) > 15.0
        assert max(values) < 27.0

    def test_measured_correlation_is_reported(
        self, generated: dict[str, history.AreaHistory]
    ) -> None:
        sensor = next(
            item
            for item in generated["living_room"].sensors
            if item.channel == "motion"
        )
        # Measured, not declared: a sensor with a dwell time cannot track
        # occupancy exactly, and the measurement is what gets seeded.
        assert 0.0 < sensor.observed_prob_given_true <= 1.0
        assert 0.0 <= sensor.observed_prob_given_false < sensor.observed_prob_given_true

    def test_write_stamps_the_schema_and_fills_the_tables(
        self, tmp_path, profile: Profile, generated: dict[str, history.AreaHistory]
    ) -> None:
        counts = history.write(
            tmp_path, profile, generated, entry_id="entry-1", with_priors=True
        )

        assert counts["areas"] == 2
        assert counts["entities"] == 5
        assert counts["intervals"] > 0
        assert counts["numeric_samples"] > 0
        assert counts["global_priors"] == 2

        engine = sa.create_engine(f"sqlite:///{tmp_path / '.storage' / DB_NAME}")
        try:
            with engine.connect() as connection:
                version = connection.execute(
                    sa.text("SELECT value FROM metadata WHERE key = 'db_version'")
                ).scalar_one()
                # The stamp has to match or the integration wipes the database.
                assert version == str(DB_SCHEMA_VERSION)

                names = connection.execute(
                    sa.text("SELECT area_name FROM areas ORDER BY area_name")
                ).scalars()
                # Keyed by display name, which is how the integration reads it.
                assert list(names) == ["Kitchen", "Living Room"]

                threshold = connection.execute(
                    sa.text("SELECT threshold FROM areas WHERE area_name = 'Kitchen'")
                ).scalar_one()
                assert threshold == pytest.approx(0.5)

                slots = connection.execute(
                    sa.text(
                        "SELECT COUNT(DISTINCT time_slot) FROM priors"
                        " WHERE area_name = 'Kitchen'"
                    )
                ).scalar_one()
                assert 0 < slots <= history.SLOTS_PER_DAY
        finally:
            engine.dispose()

    def test_priors_can_be_left_out(
        self, tmp_path, profile: Profile, generated: dict[str, history.AreaHistory]
    ) -> None:
        counts = history.write(
            tmp_path, profile, generated, entry_id="entry-1", with_priors=False
        )
        assert counts["priors"] == 0
        assert counts["global_priors"] == 0
        assert counts["intervals"] > 0

    def test_until_pairs_two_builds(self, tmp_path) -> None:
        """Two builds ending at the same moment hold the same history: an A/B."""
        rows = []
        for name in ("a", "b"):
            made = instance_module.Instance.create(
                tmp_path / name,
                profile_name="house",
                entry_version=CONF_VERSION,
                days=1,
                seed=7,
                time_zone="UTC",
                port=8123,
                frontend=False,
                until=FIXED_END,
            )
            assert made.meta["until"] == FIXED_END.isoformat()
            engine = sa.create_engine(f"sqlite:///{made.path / '.storage' / DB_NAME}")
            try:
                with engine.connect() as connection:
                    rows.append(
                        connection.execute(
                            sa.text(
                                "SELECT entity_id, state, start_time, end_time"
                                " FROM intervals ORDER BY entity_id, start_time"
                            )
                        ).all()
                    )
            finally:
                engine.dispose()
        assert rows[0] == rows[1]
        assert rows[0][-1][3].startswith(FIXED_END.strftime("%Y-%m-%d %H:%M"))

    def test_intervals_are_stored_as_naive_utc(
        self, tmp_path, profile: Profile, generated: dict[str, history.AreaHistory]
    ) -> None:
        history.write(tmp_path, profile, generated, entry_id="entry-1")
        engine = sa.create_engine(f"sqlite:///{tmp_path / '.storage' / DB_NAME}")
        try:
            with engine.connect() as connection:
                start, end = connection.execute(
                    sa.text("SELECT MIN(start_time), MAX(end_time) FROM intervals")
                ).one()
        finally:
            engine.dispose()
        # SQLite hands back naive strings; what matters is that the window is
        # the one that was asked for, in UTC.
        assert start.startswith("2026-03-13")
        assert end.startswith("2026-03-15")
        assert FIXED_END - datetime.fromisoformat(end).replace(tzinfo=UTC) < timedelta(
            minutes=2
        )


def _capture(**overrides: object) -> dict:
    """A minimal upgrade capture, with sections replaced by ``overrides``."""
    base: dict = {
        "code": {"ref": "old", "version": "1", "sha": "a"},
        "entry": {
            "version": 18,
            "minor_version": 0,
            "areas": {"kitchen": {"area_id": "kitchen", "threshold": 50.0}},
            "data": {},
            "options": {},
            "subentries": 0,
        },
        "registry": {
            "uid-1": {
                "entity_id": "binary_sensor.kitchen_occupancy_status",
                "name": None,
                "disabled_by": None,
                "entity_category": None,
            }
        },
        "states": {
            "binary_sensor.kitchen_occupancy_status": {
                "state": "off",
                "attributes": ["friendly_name"],
            }
        },
        "services": ["run_analysis"],
        "stores": {"area_occupancy.online_prior.x": {"version": 1, "data": {"k": 1}}},
        "db": {},
        "diagnostics_ok": True,
        "log_problems": [],
    }
    return base | overrides


class TestWifiSamples:
    def test_a_room_occupied_from_the_start_opens_on_one_sample(self) -> None:
        # The direct seed stores one value per entity and moment, so an
        # occupied start must not emit 0.0 and 1.0 together.
        start = FIXED_END - timedelta(hours=2)
        end = FIXED_END
        stub = Mock()
        stub.residents = None
        stub.start, stub.end = start, end
        stub.occupied = [
            history.Run(True, start, start + timedelta(minutes=30)),
            history.Run(True, start + timedelta(hours=1), end),
        ]

        samples = history._wifi_samples(stub)  # noqa: SLF001

        assert samples == [
            (start, 1.0),
            (start + timedelta(minutes=30), 0.0),
            (start + timedelta(hours=1), 1.0),
        ]


class TestFaults:
    """The showcase profile's misbehaving sensors (for the Occupancy page)."""

    def test_offline_sensor_has_an_availability_switch(self) -> None:
        showcase = get_profile("showcase")
        rendered = yaml.safe_load(
            mock_config.render(showcase, time_zone="UTC", frontend=False, port=8123)
        )
        bedroom = showcase.area("bedroom")
        online = mock_config.online_knob(bedroom, "window", 1)
        assert rendered["input_boolean"][online]["initial"] == "off"
        window = next(
            entity
            for entity in mock_config.device_spec(showcase)["entities"]
            if entity["unique_id"] == "bedroom_window_1"
        )
        assert window["online"] == f"input_boolean.{online}"

    def test_silent_sensor_is_idle_and_last_changed_at_the_start(
        self, tmp_path
    ) -> None:
        showcase = get_profile("showcase")
        generated = history.generate(
            showcase, days=2, time_zone="UTC", seed=3, end=FIXED_END
        )
        door = next(
            s
            for s in generated["hallway"].sensors
            if s.entity_id == "binary_sensor.hallway_door_2"
        )
        assert [run.active for run in door.runs] == [False]
        assert door.fault == FAULT_SILENT

        history.write(tmp_path, showcase, generated, entry_id="e")
        # The file the harness wrote, not the integration's live database,
        # so no session fixture applies; read it through the ORM model.
        engine = sa.create_engine(f"sqlite:///{tmp_path / '.storage' / DB_NAME}")
        try:
            with engine.connect() as connection:
                stamp = connection.execute(
                    sa.select(Entities.last_updated).where(
                        Entities.entity_id == "binary_sensor.hallway_door_2"
                    )
                ).scalar_one()
        finally:
            engine.dispose()
        assert str(stamp).startswith(
            (FIXED_END - timedelta(days=2)).strftime("%Y-%m-%d %H:%M")
        )

    def test_faults_leave_the_other_sensors_unchanged(self) -> None:
        house = history.generate(
            get_profile("house"), days=1, time_zone="UTC", seed=3, end=FIXED_END
        )
        showcase = history.generate(
            get_profile("showcase"), days=1, time_zone="UTC", seed=3, end=FIXED_END
        )
        for slug, area in house.items():
            for before, after in zip(area.sensors, showcase[slug].sensors, strict=True):
                if after.fault is None:
                    assert before.runs == after.runs
                    assert before.samples == after.samples


class TestBackfill:
    def test_recorder_keeps_a_week_past_the_backfill(self, profile: Profile) -> None:
        config = mock_config.build(
            profile, time_zone="UTC", frontend=False, port=1, history_days=60
        )
        assert config["recorder"]["purge_keep_days"] == 67
        short = mock_config.build(profile, time_zone="UTC", frontend=False, port=1)
        assert short["recorder"]["purge_keep_days"] == 30

    def test_next_stop_skips_fast_housekeeping_intervals(self) -> None:
        # Stand-ins named like Home Assistant's interval tracker and the
        # asyncio pieces next_stop reads.
        class _TrackTimeInterval:
            def __init__(self, seconds: float) -> None:
                self.seconds = seconds

            def listener(self) -> None:
                """The bound method a timer handle calls."""

        class Handle:
            def __init__(self, when: float, callback: object) -> None:
                self._when = when
                self._callback = callback

            def when(self) -> float:
                return self._when

            def cancelled(self) -> bool:
                return False

        class Loop:
            def __init__(self, handles: list[Handle]) -> None:
                self._scheduled = handles

            def time(self) -> float:
                return 100.0

        commit = Handle(101.0, _TrackTimeInterval(1).listener)
        loop = Loop(
            [
                commit,
                Handle(110.0, lambda: None),
                Handle(105.0, _TrackTimeInterval(3600).listener),
            ]
        )
        # The 1 s commit is passed over; the next stop is the hourly interval.
        assert backfill.next_stop(loop) == pytest.approx(5.0)  # type: ignore[arg-type]
        assert backfill.next_stop(Loop([commit])) is None  # type: ignore[arg-type]

    async def test_a_drain_keeps_simulated_time_still(self, monkeypatch) -> None:
        """A recorder taking 0.3 real seconds moves the replay clock by none."""
        import asyncio  # noqa: PLC0415
        import time  # noqa: PLC0415

        import freezegun  # noqa: PLC0415

        from homeassistant.components import recorder  # noqa: PLC0415
        from homeassistant.util import dt as dt_util  # noqa: PLC0415

        class SlowRecorder:
            async def async_block_till_done(self) -> None:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, time.sleep, 0.3)

        monkeypatch.setattr(recorder, "get_instance", lambda _hass: SlowRecorder())
        with freezegun.freeze_time("2026-12-01 12:00:00", tick=True) as frozen:
            before = dt_util.utcnow()
            await backfill._drain_recorder(None, frozen)  # noqa: SLF001
            moved = dt_util.utcnow() - before
        assert moved < timedelta(seconds=0.1)

    async def test_a_stuck_recorder_ends_the_drain(self, monkeypatch) -> None:
        """A recorder that never answers fails the backfill instead of hanging."""
        import asyncio  # noqa: PLC0415

        import freezegun  # noqa: PLC0415

        from homeassistant.components import recorder  # noqa: PLC0415

        class StuckRecorder:
            async def async_block_till_done(self) -> None:
                await asyncio.Event().wait()

        monkeypatch.setattr(recorder, "get_instance", lambda _hass: StuckRecorder())
        monkeypatch.setattr(backfill, "DRAIN_TIMEOUT_SECONDS", 0.2)
        monkeypatch.setattr(backfill, "_DRAIN_POLL_SECONDS", 0.05)
        with (
            freezegun.freeze_time("2026-12-01 12:00:00", tick=True) as frozen,
            pytest.raises(RuntimeError, match="did not catch up"),
        ):
            await backfill._drain_recorder(None, frozen)  # noqa: SLF001

    def test_a_failed_backfill_keeps_its_traceback(self, tmp_path) -> None:
        # Not an instance: the process fails before Home Assistant's own
        # logging starts, which is the traceback that used to be lost.
        with pytest.raises(RuntimeError) as raised:
            backfill.run(tmp_path, days=1, seed="x")
        assert "InstanceError" in str(raised.value)
        assert "InstanceError" in (tmp_path / "backfill.log").read_text()

    def test_a_killed_backfill_leaves_the_configuration_as_it_was(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = tmp_path / "configuration.yaml"
        config.write_text("recorder:\n  commit_interval: 1\n")

        class Killed:
            """A child that swapped in the backfill's config, then died."""

            def __init__(self, *_args: object, **_kwargs: object) -> None:
                config.write_text("recorder:\n  commit_interval: 30\n")

            def wait(self, timeout: float | None = None) -> int:
                return -9

        monkeypatch.setattr(backfill.subprocess, "Popen", Killed)
        with pytest.raises(RuntimeError, match="exit -9"):
            backfill.run(tmp_path, days=1, seed="x")
        assert config.read_text() == "recorder:\n  commit_interval: 1\n"

    @pytest.mark.parametrize(
        ("waits", "calls"),
        [
            # Shut down within the grace period: left alone.
            ([0], []),
            # Overran it: terminated.
            ([subprocess.TimeoutExpired("x", 1), 0], ["terminate"]),
            # Ctrl-C again: terminated at once.
            ([KeyboardInterrupt(), 0], ["terminate"]),
            # Ctrl-C while waiting on terminate: killed, and reaped.
            (
                [subprocess.TimeoutExpired("x", 1), KeyboardInterrupt(), 0],
                ["terminate", "kill"],
            ),
            # Ignored terminate too: killed.
            (
                [
                    subprocess.TimeoutExpired("x", 1),
                    subprocess.TimeoutExpired("x", 1),
                    0,
                ],
                ["terminate", "kill"],
            ),
        ],
    )
    def test_an_interrupted_backfill_gets_time_to_stop(
        self, waits: list[object], calls: list[str]
    ) -> None:
        made: list[str] = []
        outcomes = iter(waits)

        class Child:
            def wait(self, timeout: float | None = None) -> int:
                outcome = next(outcomes)
                if isinstance(outcome, BaseException):
                    raise outcome
                return int(outcome)  # type: ignore[call-overload]

            def terminate(self) -> None:
                made.append("terminate")

            def kill(self) -> None:
                made.append("kill")

        backfill._stop_child(Child())  # type: ignore[arg-type]  # noqa: SLF001
        assert made == calls

    def test_new_backfills_after_the_instance_is_written(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[Path, float, str]] = []

        def fake_run(
            path: Path, *, days: float, seed: str, until: datetime | None = None
        ) -> None:
            # The instance must be complete on disk when the backfill boots it.
            assert json.loads((path / instance_module.MARKER).read_text())[
                "seeding"
            ] == ("backfill")
            calls.append((path, days, seed))

        monkeypatch.setattr(backfill, "run", fake_run)
        path = tmp_path / "inst"
        created = instance_module.Instance.create(
            path,
            profile_name="minimal",
            entry_version=CONF_VERSION,
            days=3,
            seed=9,
            time_zone="UTC",
            port=1234,
            frontend=False,
            backfill=True,
        )
        assert calls == [(path, 3, "9")]
        assert created.meta["rows"] == {}
        # Nothing written to the integration's database: it fills it itself.
        assert not (path / ".storage" / DB_NAME).exists()


class TestSnapshots:
    LIVED = datetime(2026, 11, 30, 9, 15, tzinfo=UTC)

    @pytest.fixture
    def built(self, tmp_path) -> instance_module.Instance:
        """A built (never started) instance with a little recorder history."""
        made = instance_module.Instance.create(
            tmp_path / "instances" / "house",
            profile_name="minimal",
            entry_version=CONF_VERSION,
            days=0,
            seed=1,
            time_zone="UTC",
            port=8123,
            frontend=False,
        )
        db = made.path / snapshots.RECORDER_DB
        with sqlite3.connect(db) as connection:
            connection.execute("CREATE TABLE states (last_updated_ts FLOAT)")
            connection.executemany(
                "INSERT INTO states VALUES (?)",
                [(self.LIVED.timestamp() - 600,), (self.LIVED.timestamp(),)],
            )
        (made.path / "home-assistant.log").write_text("noise")
        (made.path / "backfill.log").write_text("noise")
        return made

    def test_lived_until_is_the_recorders_latest_state(
        self, built: instance_module.Instance
    ) -> None:
        assert snapshots.lived_until(built.path) == self.LIVED
        assert snapshots.lived_until(built.path / "nowhere") is None

    def test_a_snapshot_keeps_the_history_not_the_logs_or_the_code_link(
        self, built: instance_module.Instance, tmp_path
    ) -> None:
        saved = snapshots.create(built, "month", directory=tmp_path / "snaps")

        assert saved.path == tmp_path / "snaps" / "month.tar.zst"
        assert saved.lived_until == self.LIVED
        assert saved.manifest["profile"] == "minimal"
        with tarfile.open(saved.path, "r:zst") as archive:
            names = archive.getnames()
        assert names[0] == snapshots.MANIFEST
        assert snapshots.RECORDER_DB in names
        assert instance_module.MARKER in names
        assert not any(n.endswith(".log") for n in names)
        assert not any(n.startswith("custom_components") for n in names)
        # Listed and found again by path.
        assert [s.label for s in snapshots.all_snapshots(tmp_path / "snaps")] == [
            "month"
        ]
        assert snapshots.find(str(saved.path)).label == "month"

    def test_a_running_instance_is_not_snapshotted(
        self,
        built: instance_module.Instance,
        tmp_path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(instance_module.Instance, "is_running", lambda _self: True)
        with pytest.raises(snapshots.SnapshotError, match="running"):
            snapshots.create(built, "x", directory=tmp_path / "snaps")

    def test_restoring_points_at_this_checkout(
        self, built: instance_module.Instance, tmp_path
    ) -> None:
        saved = snapshots.create(built, "month", directory=tmp_path / "snaps")
        target = tmp_path / "instances" / "copy"

        restored = snapshots.unpack(saved, target)

        assert (target / snapshots.RECORDER_DB).is_file()
        code = target / "custom_components"
        assert (code / DOMAIN).resolve() == (
            instance_module.REPO_ROOT / "custom_components" / DOMAIN
        )
        assert (code / mock_config.DEVICES_DOMAIN).resolve() == (
            instance_module.DEVICES_INTEGRATION
        )
        assert restored.meta["restored_from"] == "month"
        assert restored.meta["pid"] is None
        assert snapshots.lived_until(target) == self.LIVED
        # An existing instance is only replaced when asked.
        with pytest.raises(snapshots.SnapshotError, match="already exists"):
            snapshots.unpack(saved, target)
        snapshots.unpack(saved, target, force=True)

    def test_an_unknown_snapshot_says_where_it_looked(self) -> None:
        with pytest.raises(snapshots.SnapshotError, match="no snapshot"):
            snapshots.find("never-made")

    def test_force_never_deletes_what_the_harness_did_not_build(
        self, built: instance_module.Instance, tmp_path
    ) -> None:
        saved = snapshots.create(built, "month", directory=tmp_path / "snaps")
        precious = tmp_path / "precious"
        precious.mkdir()
        (precious / "thesis.tex").write_text("years of work")

        with pytest.raises(snapshots.SnapshotError, match="refusing to replace"):
            snapshots.unpack(saved, precious, force=True)
        assert (precious / "thesis.tex").read_text() == "years of work"

    def test_a_damaged_archive_leaves_the_existing_instance(
        self, built: instance_module.Instance, tmp_path
    ) -> None:
        # A readable manifest, but no instance inside.
        broken = tmp_path / "broken.tar.zst"
        with tarfile.open(broken, "w:zst") as archive:
            body = json.dumps({"label": "broken"}).encode()
            info = tarfile.TarInfo(snapshots.MANIFEST)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))

        with pytest.raises(snapshots.SnapshotError, match="holds no harness instance"):
            snapshots.unpack(snapshots.read(broken), built.path, force=True)
        # The existing history is untouched, and nothing is left half-unpacked.
        assert snapshots.lived_until(built.path) == self.LIVED
        assert not (built.path.with_name(f".{built.path.name}.restoring")).exists()

    def test_a_manifest_that_is_not_json_is_a_snapshot_error(self, tmp_path) -> None:
        bad = tmp_path / "bad.tar.zst"
        with tarfile.open(bad, "w:zst") as archive:
            info = tarfile.TarInfo(snapshots.MANIFEST)
            info.size = 5
            archive.addfile(info, io.BytesIO(b"{oops"))
        with pytest.raises(snapshots.SnapshotError, match="can't read"):
            snapshots.read(bad)

    def test_a_failed_snapshot_still_restarts_a_running_instance(
        self,
        built: instance_module.Instance,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        started: list[Path] = []
        monkeypatch.setattr(instance_module.Instance, "is_running", lambda _self: True)
        monkeypatch.setattr(instance_module.Instance, "stop", lambda _self: None)
        monkeypatch.setattr(
            harness_cli,
            "_start",
            lambda inst, **_kwargs: started.append(inst.path) or 0,
        )

        def full_disk(*_args: object, **_kwargs: object) -> None:
            raise OSError("No space left on device")

        monkeypatch.setattr(snapshots, "create", full_disk)
        args = harness_cli.build_parser().parse_args(
            ["snapshot", "--dir", str(built.path)]
        )
        with pytest.raises(OSError, match="No space"):
            harness_cli.cmd_snapshot(args)
        assert started == [built.path]

    def test_a_snapshot_without_history_still_lists_its_label(
        self,
        built: instance_module.Instance,
        tmp_path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        (built.path / snapshots.RECORDER_DB).unlink()
        snapshots.create(built, "empty", directory=tmp_path / "snaps")
        monkeypatch.setattr(snapshots, "SNAPSHOT_DIR", tmp_path / "snaps")

        harness_cli.cmd_snapshots(Mock())

        line = capsys.readouterr().out
        assert "empty" in line
        assert "minimal" in line
        assert "no recorder history" in line


class TestBackfillWindow:
    @pytest.mark.parametrize(
        "text", ["2026-11-29T09:00:00", "yesterday", "2026-13-01T00:00:00+00:00"]
    )
    def test_times_need_an_offset(self, text: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            backfill.aware_time(text)

    def test_an_offset_time_is_kept(self) -> None:
        assert backfill.aware_time("2026-11-29T09:00:00+01:00").utcoffset() == (
            timedelta(hours=1)
        )

    async def test_a_reversed_window_fails_before_home_assistant_starts(
        self, tmp_path
    ) -> None:
        built = instance_module.Instance.create(
            tmp_path / "inst",
            profile_name="minimal",
            entry_version=CONF_VERSION,
            days=0,
            seed=1,
            time_zone="UTC",
            port=8124,
            frontend=False,
        )
        with pytest.raises(ValueError, match="nothing to backfill"):
            await backfill.replay(
                built.path,
                days=0,
                seed="x",
                since=FIXED_END,
                until=FIXED_END - timedelta(hours=1),
            )


class TestSimulateSpeed:
    @pytest.mark.parametrize("text", ["0", "-2", "inf", "nan", "fast"])
    def test_rejects_what_cannot_pace_a_replay(self, text: str) -> None:
        with pytest.raises(SystemExit):
            harness_cli.build_parser().parse_args(
                ["simulate", "--name", "x", "--speed", text]
            )

    def test_accepts_positive_speeds(self) -> None:
        args = harness_cli.build_parser().parse_args(
            ["simulate", "--name", "x", "--speed", "0.5"]
        )
        assert args.speed == 0.5


class FakeClient:
    def __init__(self, paused: bool | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        # None: no pause switch at all (an older instance).
        self.paused = paused

    def set_state(self, entity_id: str, state: str) -> None:
        self.calls.append((entity_id, state))

    def state(self, entity_id: str) -> dict[str, str] | None:
        if entity_id != simulate.PAUSE_SWITCH or self.paused is None:
            return None
        return {"state": "on" if self.paused else "off"}


class FakeClock:
    """A monotonic clock that sleeping moves on."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class TestSimulate:
    def test_plan_drives_every_healthy_sensor_in_order(self) -> None:
        showcase = get_profile("showcase")
        start = FIXED_END
        changes = simulate.plan(
            showcase, start=start, hours=2, time_zone="UTC", seed="s"
        )
        assert [c.at for c in changes] == sorted(c.at for c in changes)
        knobs = {c.knob for c in changes if c.knob}
        bedroom = showcase.area("bedroom")
        hallway = showcase.area("hallway")
        # Faulty sensors are left alone; everything else gets a state at the start.
        assert mock_config.knob_entity(bedroom, "window", 1) not in knobs
        assert mock_config.knob_entity(hallway, "door", 2) not in knobs
        assert mock_config.knob_entity(hallway, "door", 1) in knobs
        first = {c.knob for c in changes if c.knob and c.at == start}
        assert mock_config.knob_entity(hallway, "door", 1) in first
        assert "input_number.mock_bedroom_temperature_1" in first

    def test_run_replays_the_plan_against_the_helpers(self) -> None:
        instance = Mock()
        instance.profile = get_profile("minimal")
        instance.meta = {"time_zone": "UTC"}
        client = FakeClient()
        waits: list[float] = []

        applied = simulate.run(
            instance,
            hours=1,
            speed=3600,
            seed="fixed",
            log=lambda _line: None,
            client=client,  # type: ignore[arg-type]
            sleep=waits.append,
        )

        assert applied == len(client.calls) > 0
        assert {knob for knob, _ in client.calls} == {
            "input_boolean.mock_living_room_motion_1"
        }
        assert {state for _, state in client.calls} <= {"on", "off"}
        # Waits run to each change's due time; at 3600x an hour of plan is
        # due within a second.
        assert waits
        assert max(waits) <= 1.0

    @staticmethod
    def _minimal() -> Mock:
        instance = Mock()
        instance.profile = get_profile("minimal")
        instance.meta = {"time_zone": "UTC"}
        return instance

    def test_the_pause_switch_holds_the_sensors(self) -> None:
        clock = FakeClock()
        client = FakeClient(paused=True)

        applied = simulate.run(
            self._minimal(),
            hours=2,
            speed=1,
            seed="p",
            log=lambda _line: None,
            client=client,  # type: ignore[arg-type]
            sleep=clock.sleep,
            clock=clock,
        )

        assert applied == 0
        assert client.calls == []

    def test_without_an_end_it_plans_day_after_day(self) -> None:
        clock = FakeClock()
        days_seen: set[int] = set()

        class Counting(FakeClient):
            def set_state(self, entity_id: str, state: str) -> None:
                days_seen.add(int(clock.now // 86400))
                if clock.now > 2.5 * 86400:
                    raise KeyboardInterrupt  # stand-in for stopping it
                super().set_state(entity_id, state)

        simulate.run(
            self._minimal(),
            hours=None,
            speed=1,
            seed="e",
            log=lambda _line: None,
            client=Counting(),  # type: ignore[arg-type]
            sleep=clock.sleep,
            clock=clock,
        )

        # It kept going past the first day's window, into the third.
        assert days_seen >= {0, 1, 2}

    def test_it_stops_once_home_assistant_has_been_gone_a_while(self) -> None:
        clock = FakeClock()
        lines: list[str] = []

        class Gone(FakeClient):
            def set_state(self, entity_id: str, state: str) -> None:
                raise OSError("connection refused")

        applied = simulate.run(
            self._minimal(),
            hours=None,
            speed=1,
            seed="g",
            log=lines.append,
            client=Gone(),  # type: ignore[arg-type]
            sleep=clock.sleep,
            clock=clock,
        )

        assert applied == 0
        assert any("unreachable" in line for line in lines)
        assert clock.now >= simulate.GIVE_UP_SECONDS

    def test_a_failed_write_is_kept_out_of_the_truth_until_it_lands(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The plan starts at the current time, and whether the failed helper
        # is written again within the hour depends on the time of day: pin it.
        monkeypatch.setattr(simulate.dt_util, "utcnow", lambda: FIXED_END)
        clock = FakeClock()

        class FailsOnce(FakeClient):
            def set_state(self, entity_id: str, state: str) -> None:
                if not self.calls and not getattr(self, "failed", False):
                    self.failed = True
                    raise OSError("connection reset")
                super().set_state(entity_id, state)

        client = FailsOnce()
        instance = self._minimal()
        instance.path = tmp_path
        instance.client = lambda: client

        simulate.run(
            instance,
            hours=1,
            speed=1,
            seed="f",
            log=lambda _line: None,
            sleep=clock.sleep,
            clock=clock,
        )

        records = [
            json.loads(line)
            for line in (tmp_path / score.TRUTH_FILE).read_text().splitlines()
        ]
        (window,) = [r["window"] for r in records if "window" in r]
        gaps = [r["gap"] for r in records if "gap" in r]
        # The first write (at the window's start) failed: no truth from
        # then until the next write to the same helper landed.
        assert gaps[0][0] == window[0]
        assert gaps[0][1] < window[1]
        assert client.calls

    def test_a_second_replay_beside_the_companion_is_refused(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        made = instance_module.Instance.create(
            tmp_path / "inst",
            profile_name="minimal",
            entry_version=CONF_VERSION,
            days=0,
            seed=1,
            time_zone="UTC",
            port=8125,
            frontend=False,
        )
        monkeypatch.setattr(instance_module.Instance, "is_running", lambda _self: True)
        monkeypatch.setattr(
            instance_module.Instance, "simulator_running", lambda _self: True
        )
        made.meta["simulator_pid"] = 4242
        made.save()
        ran: list[object] = []
        monkeypatch.setattr(simulate, "run", lambda *a, **k: ran.append(a))

        args = harness_cli.build_parser().parse_args(
            ["simulate", "--dir", str(made.path)]
        )
        assert harness_cli.cmd_simulate(args) == 1
        assert ran == []
        # The companion itself (--endless) is let through.
        args = harness_cli.build_parser().parse_args(
            ["simulate", "--dir", str(made.path), "--endless"]
        )
        assert harness_cli.cmd_simulate(args) == 0
        assert len(ran) == 1


class TestUpgrade:
    """The deterministic parts of upgrade testing: form filling and the diff."""

    def test_fill_form_nests_sections_and_skips_unknown_keys(self) -> None:
        form = {
            "data_schema": [
                {"name": "threshold", "selector": {"number": {}}},
                {"name": "motion_timeout", "selector": {"duration": {}}},
                {
                    "type": "expandable",
                    "name": "media",
                    "schema": [{"name": "media_devices"}, {"name": "weight_media"}],
                },
            ]
        }
        values = {
            "threshold": 60.0,
            "motion_timeout": 120,
            "media_devices": ["media_player.tv"],
            "not_in_this_version": True,
        }

        assert upgrade._fill_form(form, values) == {  # noqa: SLF001
            "threshold": 60.0,
            "motion_timeout": {"seconds": 120},
            "media": {"media_devices": ["media_player.tv"]},
        }

    def test_areas_by_id_reads_both_entry_shapes(self) -> None:
        legacy = {"data": {"areas": [{"area_id": "kitchen", "threshold": 50.0}]}}
        subentries = {
            "data": {},
            "subentries": [
                {
                    "subentry_type": SUBENTRY_TYPE_AREA,
                    "unique_id": "kitchen",
                    "data": {"area_id": "kitchen", "threshold": 50.0},
                }
            ],
        }

        assert upgrade._areas_by_id(legacy) == upgrade._areas_by_id(subentries)  # noqa: SLF001

    def test_identical_captures_raise_no_flags(self) -> None:
        assert upgrade.diff(_capture(), _capture()).flags == []

    def test_additions_are_reported_not_flagged(self) -> None:
        after = _capture()
        after["registry"] = {
            **after["registry"],
            "uid-2": {
                "entity_id": "sensor.kitchen_accuracy",
                "name": None,
                "disabled_by": "integration",
                "entity_category": "diagnostic",
            },
        }
        after["services"] = ["run_analysis", "get_time_priors"]
        after["stores"] = {
            "area_occupancy.online_prior.x": {"version": 2, "data": {"k": 1, "new": 2}}
        }

        report = upgrade.diff(_capture(), after)

        assert report.flags == []
        assert "sensor.kitchen_accuracy" in report.markdown
        assert "added get_time_priors" in report.markdown

    def test_losses_and_user_visible_changes_are_flagged(self) -> None:
        after = _capture()
        after["entry"] = {
            **after["entry"],
            "areas": {"kitchen": {"area_id": "kitchen", "threshold": 55.0}},
        }
        after["registry"] = {}
        after["states"] = {}
        after["services"] = []
        after["stores"] = {"area_occupancy.online_prior.x": {"version": 2, "data": {}}}
        after["diagnostics_ok"] = False

        flags = "\n".join(upgrade.diff(_capture(), after).flags)

        assert "kitchen.threshold" in flags
        assert "binary_sensor.kitchen_occupancy_status lost its registry entry" in flags
        assert "service run_analysis removed" in flags
        assert "lost k" in flags
        assert "diagnostics download failed" in flags

    def test_a_retired_store_removed_is_not_flagged(self) -> None:
        """The online prior's Store is deleted on purpose in 2026.12.1 (#745)."""
        after = _capture()
        after["code"] = {
            **after["code"],
            "retired_stores": ["area_occupancy.online_prior"],
        }
        after["stores"] = {}

        report = upgrade.diff(_capture(), after)

        assert report.flags == []
        assert "area_occupancy.online_prior.x: retired" in report.markdown

    def test_a_target_that_keeps_the_store_still_flags_its_loss(self) -> None:
        """Retirement is the target's own: one without RETIRED_STORES retires nothing."""
        after = _capture()
        after["stores"] = {}

        flags = upgrade.diff(_capture(), after).flags

        assert "store area_occupancy.online_prior.x removed" in flags

    def test_retired_stores_are_read_from_the_ref(self, monkeypatch) -> None:
        assert upgrade.retired_stores("working") == [
            prefix for _version, prefix in RETIRED_STORES
        ]
        monkeypatch.setattr(
            upgrade, "_const_source", lambda _ref: "CONF_VERSION = 21\n"
        )
        assert upgrade.retired_stores("2026.11.1") == []

    def test_another_store_removed_is_flagged(self) -> None:
        before = _capture()
        before["stores"] = {"area_occupancy.fusion.x": {"version": 1, "data": {}}}
        after = _capture()
        after["stores"] = {}

        flags = upgrade.diff(before, after).flags

        assert "store area_occupancy.fusion.x removed" in flags

    def test_rekeyed_entity_is_named_as_such(self) -> None:
        after = _capture()
        after["registry"] = {"uid-new": after["registry"]["uid-1"]}

        report = upgrade.diff(_capture(), after)

        assert any("now under unique_id uid-new" in flag for flag in report.flags)

    def test_entity_turning_unavailable_is_flagged(self) -> None:
        after = _capture()
        after["states"] = {
            "binary_sensor.kitchen_occupancy_status": {
                "state": "unavailable",
                "attributes": ["friendly_name"],
            }
        }

        assert upgrade.diff(_capture(), after).flags == [
            "binary_sensor.kitchen_occupancy_status became unavailable"
        ]
