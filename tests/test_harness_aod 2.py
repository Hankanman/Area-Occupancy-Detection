"""Tests for Area Occupancy Detection in the harness.

Two layers: the bundled plugin (``harness.plugins.aod``), which seeds the
integration without importing it and so has to be held to its constants
here, and this repo's tooling on top (``harness_aod``) -- legacy entries,
the database seed and upgrade testing. The harness's core is its own
project, ha-harness, which holds the boundary and source tests.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path

from harness.plugins import aod, household
from harness.profiles import (
    CHANNELS,
    FAULT_SILENT,
    PROFILES,
    AreaSpec,
    Fault,
    OccupancySpec,
    Profile,
    get_profile,
)
import pytest
import sqlalchemy as sa

from custom_components.area_occupancy import const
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
from custom_components.area_occupancy.data.ground_truth import is_pulse_like
from custom_components.area_occupancy.db.schema import Entities
from harness import cli, history, instance as instance_module, plugins, sources
import harness_aod
from harness_aod import seed_db, upgrade

FIXED_END = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)
REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKOUT = REPO_ROOT / "custom_components" / DOMAIN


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


@pytest.fixture
def generated(profile: Profile) -> dict[str, history.AreaHistory]:
    """Two days of the test profile's history."""
    return history.generate(profile, days=2, time_zone="UTC", seed=99, end=FIXED_END)


def build(path: Path, *, plugin: plugins.Plugin | None = None, **options: object):
    """Build an instance with Area Occupancy Detection from this checkout."""
    chosen = plugin or harness_aod.plugin
    days = int(options.pop("days", 0))  # type: ignore[call-overload]
    return instance_module.Instance.create(
        path,
        profile_name=str(options.pop("profile_name", "minimal")),
        integrations=[(chosen, sources.Source(sources.LOCAL, str(CHECKOUT)))],
        options=options,
        days=days,
        seed=int(options.pop("seed", 1)),  # type: ignore[call-overload]
        time_zone="UTC",
        port=8123,
        frontend=False,
        until=options.pop("until", None),  # type: ignore[arg-type]
    )


class TestPluginKeys:
    """The bundled plugin spells the integration's keys out; hold them to it."""

    @pytest.mark.parametrize(
        "name",
        [
            "DOMAIN",
            "SUBENTRY_TYPE_AREA",
            "CONF_AREA_ID",
            "CONF_PURPOSE",
            "CONF_THRESHOLD",
            "CONF_DECAY_ENABLED",
            "CONF_DECAY_HALF_LIFE",
            "CONF_ADJACENT_AREAS",
            "CONF_WASP_ENABLED",
            "CONF_PEOPLE",
            "CONF_PERSON_ENTITY",
            "CONF_PERSON_SLEEP_SENSORS",
            "CONF_PERSON_SLEEP_AREA",
            "CONF_PERSON_CONFIDENCE_THRESHOLD",
            "CONF_AWAY_MODE_ENTITY",
        ],
    )
    def test_keys_match_the_integration(self, name: str) -> None:
        assert getattr(aod, name) == getattr(const, name)

    def test_defaults_match_the_integration(self) -> None:
        assert aod.THRESHOLD == const.DEFAULT_THRESHOLD
        assert (
            aod.SLEEP_CONFIDENCE_THRESHOLD == const.DEFAULT_SLEEP_CONFIDENCE_THRESHOLD
        )

    def test_the_current_entry_version_is_seeded(self) -> None:
        assert CONF_VERSION in aod.SEED_VERSIONS
        assert aod.code_entry_version(CHECKOUT) == (
            CONF_VERSION,
            getattr(const, "CONF_VERSION_MINOR", 0),
        )

    def test_every_channel_has_a_section_and_an_input_type(self) -> None:
        assert set(aod.SECTIONS) == set(CHANNELS)
        assert set(seed_db.INPUT_TYPES) == set(CHANNELS)
        section_keys = {
            value
            for name, value in vars(const).items()
            if name.startswith("CONF_") and isinstance(value, str)
        }
        assert set(aod.SECTIONS.values()) <= section_keys

    def test_an_unknown_channel_is_refused(self, profile: Profile) -> None:
        odd = AreaSpec(
            slug="odd",
            name="Odd",
            purpose="social",
            channels={"motion": 1},
            occupancy=OccupancySpec(hourly=(0.1,) * 24),
        )
        sections = dict(aod.SECTIONS)
        del sections["motion"]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(aod, "SECTIONS", sections)
            with pytest.raises(plugins.PluginError, match="motion"):
                aod.area_config(odd, profile)


class TestSensorsAsTheIntegrationSeesThem:
    def test_the_integration_tells_pirs_from_mmwave(self) -> None:
        # Held to the integration's own rule, which decides who gets the
        # motion timeout. The minute-stepped chain once put every "PIR" on
        # exactly 120 s, the line, and the integration took them all for
        # presence sensors.
        generated = history.generate(
            get_profile("family"),
            days=7,
            time_zone="Europe/London",
            seed="sensors",
            end=datetime(2026, 11, 16, tzinfo=UTC),
        )
        for area in generated.values():
            for sensor in area.sensors:
                if sensor.channel not in ("motion", "mmwave", "mmwave_slow"):
                    continue
                stretches = [r.seconds for r in sensor.runs if r.active]
                expected = sensor.channel == "motion"
                assert is_pulse_like(stretches) is expected, sensor.entity_id


class TestSeeding:
    def test_area_config_drops_unknown_adjacency_and_keeps_the_sentinel(
        self, profile: Profile
    ) -> None:
        config = aod.area_config(profile.area("living_room"), profile)

        assert config["adjacent_areas"] == ["kitchen"]
        assert config[CONF_MOTION_SENSORS] == [
            "binary_sensor.living_room_motion_1",
            "binary_sensor.living_room_motion_2",
        ]
        # 0 means "use the purpose default"; seeds keep that path in play.
        assert config[CONF_DECAY_HALF_LIFE] == 0

    def test_bathrooms_get_wasp_and_the_family_away_mode(self) -> None:
        family = get_profile("family")
        entry = aod.config_entry(family, version=CONF_VERSION, minor=0)
        bathrooms = [
            sub["data"]
            for sub in entry["subentries"]
            if sub["data"]["purpose"] == "bathroom"
        ]
        assert bathrooms
        assert all(area[aod.CONF_WASP_ENABLED] for area in bathrooms)
        assert entry["options"][aod.CONF_AWAY_MODE_ENTITY]
        assert entry["options"][aod.CONF_PEOPLE]

    def test_current_version_writes_one_subentry_per_area(self, tmp_path) -> None:
        made = build(tmp_path / "inst")
        entry = harness_aod.read_entry(made.path)

        assert entry is not None
        assert entry["entry_id"] == harness_aod.entry_id(made)
        assert entry["version"] == CONF_VERSION
        assert CONF_AREAS not in entry["data"]
        assert {sub["unique_id"] for sub in entry["subentries"]} == {
            area.slug for area in made.profile.areas
        }
        assert all(
            sub["subentry_type"] == SUBENTRY_TYPE_AREA for sub in entry["subentries"]
        )
        assert made.integration("aod")["entry_version"] == CONF_VERSION
        assert (made.path / "custom_components" / DOMAIN).resolve() == CHECKOUT

    def test_legacy_version_keeps_areas_in_the_old_list(self, tmp_path) -> None:
        made = build(tmp_path / "inst", entry_version=harness_aod.LEGACY_ENTRY_VERSION)
        entry = harness_aod.read_entry(made.path)

        assert entry is not None
        assert entry["version"] == harness_aod.LEGACY_ENTRY_VERSION
        assert entry["subentries"] == []
        assert [area[CONF_AREA_ID] for area in entry["data"][CONF_AREAS]] == [
            area.slug for area in made.profile.areas
        ]

    def test_the_bundled_plugin_refuses_an_entry_version_it_cannot_write(
        self, tmp_path
    ) -> None:
        code = tmp_path / "code"
        code.mkdir()
        (code / "manifest.json").write_text('{"domain": "area_occupancy"}')
        (code / "const.py").write_text("CONF_VERSION = 19\n")
        with pytest.raises(instance_module.InstanceError, match="v19"):
            instance_module.Instance.create(
                tmp_path / "inst",
                profile_name="minimal",
                integrations=[(aod.plugin, sources.Source(sources.LOCAL, str(code)))],
                days=0,
                seed=1,
                time_zone="UTC",
                port=8123,
                frontend=False,
            )


class TestSeedDb:
    def test_write_stamps_the_schema_and_fills_the_tables(
        self, tmp_path, profile: Profile, generated: dict[str, history.AreaHistory]
    ) -> None:
        counts = seed_db.write(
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
        counts = seed_db.write(
            tmp_path, profile, generated, entry_id="entry-1", with_priors=False
        )
        assert counts["priors"] == 0
        assert counts["global_priors"] == 0
        assert counts["intervals"] > 0

    def test_intervals_are_stored_as_naive_utc(
        self, tmp_path, profile: Profile, generated: dict[str, history.AreaHistory]
    ) -> None:
        seed_db.write(tmp_path, profile, generated, entry_id="entry-1")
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

    def test_a_silent_sensor_last_changed_at_the_start(
        self, tmp_path, profile: Profile
    ) -> None:
        # No shipped profile has a silent sensor, so fit the test one with a
        # second hallway door that never fires.
        silent = replace(
            profile,
            areas=(
                *profile.areas,
                AreaSpec(
                    slug="hallway",
                    name="Hallway",
                    purpose="passageway",
                    channels={"motion": 1, "door": 2},
                    occupancy=OccupancySpec(hourly=(0.05,) * 24),
                    faults=(Fault("door", 2, FAULT_SILENT),),
                ),
            ),
        )
        generated = history.generate(
            silent, days=2, time_zone="UTC", seed=3, end=FIXED_END
        )
        seed_db.write(tmp_path, silent, generated, entry_id="e")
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

    def test_until_pairs_two_builds(self, tmp_path) -> None:
        """Two builds ending at the same moment hold the same history: an A/B."""
        rows = []
        for name in ("a", "b"):
            made = build(
                tmp_path / name, profile_name="family", days=1, seed=7, until=FIXED_END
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


class TestCommandLine:
    def test_the_dev_plugin_replaces_the_bundled_one_here(self) -> None:
        assert isinstance(plugins.available(REPO_ROOT)["aod"], harness_aod.AodDevPlugin)
        assert plugins.default_integrations(REPO_ROOT) == ["aod"]

    def test_the_tooling_adds_its_commands_and_options(self) -> None:
        parser = cli.build_parser(plugins.available(REPO_ROOT))
        args = parser.parse_args(["new", "--entry-version", "18", "--no-priors"])
        assert args.entry_version == 18
        assert args.no_priors
        assert parser.parse_args(["verify"]).func.__name__ == "cmd_verify"
        assert parser.parse_args(["shots"]).func.__name__ == "cmd_shots"
        assert parser.parse_args(["upgrade-base", "--from", "x"]).name == "upgrade"
        assert parser.parse_args(["upgrade", "--to", "x"]).name == "upgrade"

    def test_score_grades_the_occupancy_status(self, tmp_path) -> None:
        made = build(tmp_path / "inst")
        args = cli.build_parser(plugins.available(REPO_ROOT)).parse_args(
            ["score", "--dir", str(made.path)]
        )
        entity_for = household._entity_for(args, made)  # noqa: SLF001
        assert entity_for is not None
        assert entity_for("kitchen") == "binary_sensor.kitchen_occupancy_status"


class TestMigrateMeta:
    def test_an_instance_from_before_plugins_gets_aod(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        made = build(tmp_path / "inst")
        meta = dict(made.meta)
        notes = meta.pop("integrations")["aod"]
        meta["entry_id"] = notes["entry_id"]
        meta["entry_version"] = notes["entry_version"]
        (made.path / instance_module.MARKER).write_text(json.dumps(meta))
        monkeypatch.chdir(REPO_ROOT)

        loaded = instance_module.Instance.load(made.path)

        migrated = loaded.integration("aod")
        assert migrated["entry_id"] == notes["entry_id"]
        assert migrated["source"]["kind"] == sources.LOCAL
        assert Path(migrated["source"]["value"]) == CHECKOUT
        assert "entry_id" not in loaded.meta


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

    @staticmethod
    def _area_upgrade(old_area: dict, new_area: dict, *, migrated: bool = True) -> dict:
        """A capture pair differing only in kitchen's config; the target's migrations."""
        before = _capture()
        before["entry"]["areas"] = {"kitchen": {"area_id": "kitchen", **old_area}}
        after = _capture()
        after["entry"]["areas"] = {"kitchen": {"area_id": "kitchen", **new_area}}
        if migrated:
            after["code"] = {
                **after["code"],
                "migrated_config": {
                    "retired_keys": ["wasp_weight", "wasp_motion_timeout"],
                    "motion_timeout": [300, 90],
                },
            }
        return {"before": before, "after": after}

    def test_migrated_area_config_is_reported_not_flagged(self) -> None:
        """Wasp in Box 2.0 and the 90 s motion timeout move config on purpose (#705)."""
        pair = self._area_upgrade(
            {
                "wasp_enabled": True,
                "wasp_weight": 0.85,
                "wasp_motion_timeout": 300,
                "motion_timeout": 300,
            },
            {"closed_door_hold": True, "motion_timeout": 90},
        )

        report = upgrade.diff(pair["before"], pair["after"])

        assert report.flags == []
        assert "- removed kitchen.wasp_weight (was 0.85)  (migrated)" in report.markdown
        assert (
            "~ changed kitchen.motion_timeout: 300 -> 90  (migrated)" in report.markdown
        )
        assert (
            "- removed kitchen.wasp_enabled (was true)  (migrated)" in report.markdown
        )

    def test_a_target_without_the_migrations_still_flags_them(self) -> None:
        pair = self._area_upgrade(
            {"wasp_weight": 0.85, "motion_timeout": 300},
            {"motion_timeout": 90},
            migrated=False,
        )

        flags = "\n".join(upgrade.diff(pair["before"], pair["after"]).flags)

        assert "kitchen.wasp_weight" in flags
        assert "kitchen.motion_timeout" in flags

    def test_a_custom_motion_timeout_changing_is_still_flagged(self) -> None:
        """Only the legacy default moves; a user's own 120 s must be carried."""
        pair = self._area_upgrade({"motion_timeout": 120}, {"motion_timeout": 90})

        flags = upgrade.diff(pair["before"], pair["after"]).flags

        assert flags == ["area config ~ changed kitchen.motion_timeout: 120 -> 90"]

    @pytest.mark.parametrize(
        "new_area",
        [
            {},  # no closed_door_hold at all
            {"closed_door_hold": False},  # an enabled Wasp in Box that ended up off
        ],
    )
    def test_an_enabled_wasp_in_box_lost_is_still_flagged(self, new_area: dict) -> None:
        pair = self._area_upgrade({"wasp_enabled": True}, new_area)

        flags = "\n".join(upgrade.diff(pair["before"], pair["after"]).flags)

        assert "kitchen.wasp_enabled" in flags

    def test_a_disabled_wasp_in_box_going_is_migrated(self) -> None:
        pair = self._area_upgrade({"wasp_enabled": False}, {"closed_door_hold": False})

        assert upgrade.diff(pair["before"], pair["after"]).flags == []

    def test_migrated_config_is_read_from_the_ref(self, monkeypatch) -> None:
        assert upgrade.migrated_config("working") == {
            "retired_keys": list(const.RETIRED_WASP_KEYS),
            "motion_timeout": [
                const.LEGACY_DEFAULT_MOTION_TIMEOUT,
                const.DEFAULT_MOTION_TIMEOUT,
            ],
        }
        monkeypatch.setattr(
            upgrade, "_const_source", lambda _ref: "CONF_VERSION = 20\n"
        )
        assert upgrade.migrated_config("2026.11.3") == {
            "retired_keys": [],
            "motion_timeout": None,
        }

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

    def test_a_ref_installs_as_a_copy_and_working_as_a_link(self, tmp_path) -> None:
        made = build(tmp_path / "inst")
        made.meta["integrations"]["aod"]["source"] = sources.Source(
            sources.LOCAL, "/nowhere"
        ).to_meta()

        upgrade.install_code(made, "HEAD")
        code = made.path / "custom_components" / DOMAIN
        assert not code.is_symlink()
        assert made.integration("aod")["source"]["kind"] == sources.REF

        upgrade.install_code(made, "working")
        assert code.resolve() == CHECKOUT


class TestProfilesStayConfigurable:
    def test_every_shipped_profile_seeds(self) -> None:
        for shipped in PROFILES.values():
            entry = aod.config_entry(shipped, version=CONF_VERSION, minor=0)
            assert len(entry["subentries"]) == len(shipped.areas)
