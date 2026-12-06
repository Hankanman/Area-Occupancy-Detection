"""Tests for the harness's simulated household (``harness/household.py``).

The household decides who is home, where, and whether they are asleep; the
history generator turns that into areas and sensors. These tests hold the
household to what a real family's week looks like (the house empties on a
school day, the five-year-old is never left alone) and the machinery to
the properties the rest of the harness relies on (timelines without gaps,
any two windows agreeing on their overlap).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import pairwise
import json
from zoneinfo import ZoneInfo

import pytest
import yaml

from custom_components.area_occupancy.const import (
    CONF_AWAY_MODE_ENTITY,
    CONF_MOTION_SENSORS,
    CONF_PEOPLE,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSORS,
)
from custom_components.area_occupancy.data.ground_truth import is_pulse_like
from harness import history, household, mock_config, simulate, storage
from harness.household import FAMILY, OUT, Segment
from harness.profiles import CHANNELS, AreaSpec, OccupancySpec, Profile, get_profile

TZ_NAME = "Europe/London"
TZ = ZoneInfo(TZ_NAME)
#: A Monday in term time.
TERM_MONDAY = datetime(2026, 11, 9, 0, 0, tzinfo=TZ)


def _window(days: int, seed: str = "test") -> tuple[datetime, datetime, dict]:
    start = TERM_MONDAY.astimezone(UTC)
    end = start + timedelta(days=days)
    people = household.timelines(
        FAMILY, start=start, end=end, time_zone=TZ_NAME, seed=seed
    )
    return start, end, people


def _at(timeline: list[Segment], moment: datetime) -> Segment:
    for segment in timeline:
        if segment.start <= moment < segment.end:
            return segment
    raise AssertionError(f"no segment at {moment}")


def _local(day: datetime, hour: float) -> datetime:
    return (day + timedelta(hours=hour)).astimezone(UTC)


class TestTimelines:
    def test_every_person_is_somewhere_all_the_time(self) -> None:
        start, end, people = _window(14)
        for slug, timeline in people.items():
            assert timeline[0].start == start, slug
            assert timeline[-1].end == end, slug
            for before, after in pairwise(timeline):
                assert before.end == after.start, slug
                assert after.end > after.start, slug

    def test_nobody_sleeps_away_from_home(self) -> None:
        _, _, people = _window(14)
        for timeline in people.values():
            assert not any(s.asleep and s.place == OUT for s in timeline)

    def test_generation_is_reproducible(self) -> None:
        assert _window(3, "a")[2] == _window(3, "a")[2]
        assert _window(3, "a")[2] != _window(3, "b")[2]

    def test_back_to_back_activities_keep_their_labels(self) -> None:
        # Cooking runs straight into dinner in the kitchen; both must stay
        # findable by label (the oven keys on one, the meal on the other).
        _, _, people = _window(7)
        handovers = [
            (before.label, after.label)
            for timeline in people.values()
            for before, after in pairwise(timeline)
            if before.place == after.place == "kitchen"
        ]
        assert ("cooking", "dinner") in handovers
        for timeline in people.values():
            for before, after in pairwise(timeline):
                if before.place == after.place and before.asleep == after.asleep:
                    assert before.label != after.label

    def test_windows_agree_on_their_overlap(self) -> None:
        # The simulation and the backfill generate one window at a time;
        # people must carry on across the seams.
        start, end, whole = _window(4)
        middle = start + timedelta(days=2, hours=7, minutes=13)
        first = household.timelines(
            FAMILY, start=start, end=middle, time_zone=TZ_NAME, seed="test"
        )
        second = household.timelines(
            FAMILY, start=middle, end=end, time_zone=TZ_NAME, seed="test"
        )
        for slug in whole:
            moment = start
            while moment < end:
                part = first if moment < middle else second
                expected = _at(whole[slug], moment)
                actual = _at(part[slug], moment)
                assert (actual.place, actual.asleep) == (
                    expected.place,
                    expected.asleep,
                ), (slug, moment)
                moment += timedelta(minutes=7)


class TestFamilyLife:
    def test_the_house_empties_on_a_school_day(self) -> None:
        start, _, people = _window(7)
        home = household.anyone_home(people)
        empty = []
        cursor = start
        for a, b in home:
            if a > cursor:
                empty.append((cursor, a))
            cursor = b
        # Tuesday: office, work, two schools and lectures all overlap.
        tuesday = _local(TERM_MONDAY + timedelta(days=1), 13.0)
        assert any(a <= tuesday < b for a, b in empty)
        assert sum((b - a).total_seconds() for a, b in empty) > 8 * 3600

    def test_children_are_at_school_in_term_time(self) -> None:
        _, _, people = _window(14)
        at_school = checked = 0
        for offset in range(14):
            day = TERM_MONDAY + timedelta(days=offset)
            if day.weekday() >= 5:
                continue
            for slug in ("mia", "leo"):
                checked += 1
                segment = _at(people[slug], _local(day, 11.0))
                at_school += segment.place == OUT and segment.label == "school"
        # Allowing for the odd sick day.
        assert at_school >= checked - 2

    def test_school_nights_are_spent_asleep_in_their_own_rooms(self) -> None:
        _, _, people = _window(14)
        for offset in range(13):
            day = TERM_MONDAY + timedelta(days=offset)
            if day.weekday() >= 4:
                continue
            night = _local(day, 26.0)  # 02:00 the next morning
            for person in FAMILY.people:
                if person.slug in ("jordan", "mia"):
                    # Out late, or in with the parents before dawn.
                    continue
                segment = _at(people[person.slug], night)
                assert segment.asleep, (person.slug, night)
                assert segment.place == person.bedroom

    @pytest.mark.parametrize("seed", ["one", "two", "three"])
    def test_the_five_year_old_is_never_home_alone(self, seed: str) -> None:
        start, end, people = _window(56, seed)
        grown_ups = [people[slug] for slug in ("alex", "sam", "jordan")]
        moment = start
        while moment < end:
            if _at(people["mia"], moment).home:
                assert any(_at(t, moment).home for t in grown_ups), moment
            moment += timedelta(minutes=10)

    def test_children_are_home_in_the_summer_holidays(self) -> None:
        start = datetime(2026, 8, 3, tzinfo=TZ).astimezone(UTC)
        end = start + timedelta(days=21)
        people = household.timelines(
            FAMILY, start=start, end=end, time_zone=TZ_NAME, seed="summer"
        )
        assert not any(s.label == "school" for t in people.values() for s in t), (
            "no school in August"
        )
        assert not any(s.label == "uni" for s in people["jordan"])

    def test_the_cleaner_comes_while_the_family_is_out(self) -> None:
        _, _, people = _window(14)
        residents = {p.slug for p in FAMILY.people}
        cleaning = [s for s in people["cleaner"] if s.home]
        assert cleaning, "a fortnight without the cleaner"
        thursday_alone = 0.0
        for segment in cleaning:
            assert segment.start.astimezone(TZ).weekday() == 3
            middle = segment.start + (segment.end - segment.start) / 2
            if not any(_at(people[slug], middle).home for slug in residents):
                thursday_alone += (segment.end - segment.start).total_seconds()
        # The house is occupied with nobody who lives there in it.
        assert thursday_alone > 3600

    def test_the_cat_is_never_one_of_the_people(self) -> None:
        start, end, people = _window(7)
        assert "pepper" not in people
        pet = household.pet_timeline(
            FAMILY, start=start, end=end, time_zone=TZ_NAME, seed="test"
        )
        assert pet[0].start == start and pet[-1].end == end
        napping = sum((s.end - s.start).total_seconds() for s in pet if s.asleep)
        assert napping > 0.4 * (end - start).total_seconds()

    def test_vacation_mode_only_while_everyone_is_away(self) -> None:
        start = TERM_MONDAY.astimezone(UTC)
        end = start + timedelta(days=120)
        people = household.timelines(
            FAMILY, start=start, end=end, time_zone=TZ_NAME, seed="trips"
        )
        spans = household.vacation_spans(
            FAMILY, start=start, end=end, time_zone=TZ_NAME, seed="trips"
        )
        assert spans, "four months without a weekend away"
        home = household.anyone_home(people)
        for a, b in spans:
            assert not any(h_a < b and h_b > a for h_a, h_b in home), (a, b)


class TestDevices:
    """What the household's phones and sleep trackers report."""

    @pytest.fixture(scope="class")
    def window(self) -> dict:
        start = TERM_MONDAY.astimezone(UTC)
        return {
            "start": start,
            "end": start + timedelta(days=7),
            "time_zone": TZ_NAME,
            "seed": "devices",
        }

    def test_phones_notice_comings_and_goings_late(self, window) -> None:
        people = household.timelines(FAMILY, **window)
        phones = household.phone_reports(FAMILY, **window)
        assert "mia" not in phones, "no phone at five"
        leo = phones["leo"]
        truth = [
            (after.start, after.home)
            for before, after in pairwise(people["leo"])
            if before.home != after.home
        ]
        for moment, home in leo[1:]:
            # Each report follows a real change, within the lag.
            real = max(t for t, h in truth if t <= moment and h == home)
            assert timedelta(0) <= moment - real <= timedelta(minutes=6)

    def test_sleep_trackers_lag_and_sleep_through_the_loo(self, window) -> None:
        people = household.timelines(FAMILY, **window)
        reports = household.sleep_reports(FAMILY, **window)
        sam = reports["sam"]
        asleep_spans = [
            (a, b) for (a, on), (b, _) in pairwise([*sam, (window["end"], False)]) if on
        ]
        loo_trips = [s for s in people["sam"] if s.label == "night-time loo"]
        assert loo_trips, "a week without getting up in the night"
        for trip in loo_trips:
            # Still "asleep" while actually in the bathroom.
            assert any(a <= trip.start and trip.end <= b for a, b in asleep_spans)
        for a, _ in asleep_spans[1:]:
            segment = _at(people["sam"], a)
            assert segment.asleep, "the tracker only decides once they are asleep"

    def test_sleep_confidence_reads_high_while_asleep(self, window) -> None:
        reports = household.sleep_reports(FAMILY, **window)
        readings = household.sleep_confidence(
            reports["jordan"], end=window["end"], seed="devices", slug="jordan"
        )
        state = dict(reports["jordan"])
        current = False
        high = low = 0
        for moment, value in readings:
            current = state.get(moment, current)
            if current:
                high += value >= 75
            else:
                low += value < 75
        assert high and low
        assert high + low >= 0.97 * len(readings)

    def test_reports_agree_across_windows(self, window) -> None:
        middle = window["start"] + timedelta(days=3, hours=5, minutes=17)
        whole = household.sleep_reports(FAMILY, **window)
        later = household.sleep_reports(FAMILY, **{**window, "start": middle})

        def state_at(states, moment):
            value = states[0][1]
            for at, v in states:
                if at > moment:
                    break
                value = v
            return value

        moment = middle
        while moment < window["end"]:
            for slug in whole:
                assert state_at(whole[slug], moment) == state_at(later[slug], moment)
            moment += timedelta(minutes=11)


class TestSensors:
    @pytest.fixture(scope="class")
    def generated(self) -> dict[str, history.AreaHistory]:
        return history.generate(
            get_profile("family"),
            days=7,
            time_zone=TZ_NAME,
            seed="sensors",
            end=(TERM_MONDAY + timedelta(days=7)).astimezone(UTC),
        )

    @staticmethod
    def _sensor(area: history.AreaHistory, channel: str) -> history.SensorHistory:
        return next(s for s in area.sensors if s.channel == channel)

    def test_the_integration_tells_pirs_from_mmwave(self, generated) -> None:
        # Held to the integration's own rule, which decides who gets the
        # motion timeout. The minute-stepped chain once put every "PIR" on
        # exactly 120 s, the line, and the integration took them all for
        # presence sensors.
        for area in generated.values():
            for sensor in area.sensors:
                if sensor.channel not in ("motion", "mmwave", "mmwave_slow"):
                    continue
                stretches = [r.seconds for r in sensor.runs if r.active]
                expected = sensor.channel == "motion"
                assert is_pulse_like(stretches) is expected, sensor.entity_id

    def test_mmwave_sees_sleepers_the_pir_misses(self, generated) -> None:
        bedroom = generated["bedroom"]
        assert self._sensor(bedroom, "mmwave").observed_prob_given_true > 0.95
        assert self._sensor(bedroom, "motion").observed_prob_given_true < 0.2

    def test_a_long_unoccupied_delay_holds_the_room(self, generated) -> None:
        study = generated["study"]
        slow = self._sensor(study, "mmwave_slow")
        active = [r for r in slow.runs if r.active]
        for run in study.occupied[:-1]:
            # On for the full ten minutes after each visit, unless someone
            # came back sooner.
            held = any(r.start <= run.end and r.end >= run.end for r in active)
            assert held, run.end
        assert slow.observed_prob_given_false > 0.02

    def test_pir_and_mmwave_share_the_motion_section(self) -> None:
        config = storage.area_config(
            get_profile("family").area("bedroom"), get_profile("family")
        )
        assert config[CONF_MOTION_SENSORS] == [
            "binary_sensor.bedroom_motion_1",
            "binary_sensor.bedroom_mmwave_1",
        ]

    def test_the_cat_trips_the_pir_in_an_empty_room(self, generated) -> None:
        living = generated["living_room"]
        assert living.pet, "the cat never came in"
        empty = history._complement(  # noqa: SLF001
            [(r.start, r.end) for r in living.occupied], living.start, living.end
        )
        prowling = history._intersect_spans(  # noqa: SLF001
            empty, [(s.start, s.end) for s in living.pet if not s.asleep]
        )
        pir = self._sensor(living, "motion")
        caught = history._intersect_spans(  # noqa: SLF001
            prowling, [(r.start, r.end) for r in pir.runs if r.active]
        )
        assert caught, "a PIR that never sees the cat"
        # And the cat is no one: it adds nothing to occupancy.
        assert all(p.awake + p.asleep >= 1 for p in living.presence)

    def test_doors_rest_where_a_household_leaves_them(self, generated) -> None:
        def open_share(slug: str, index: int, while_occupied: bool) -> float:
            area = generated[slug]
            sensor = next(
                s
                for s in area.sensors
                if s.channel == "door" and s.entity_id.endswith(f"_{index}")
            )
            opened = [(r.start, r.end) for r in sensor.runs if r.active]
            occupied = [(r.start, r.end) for r in area.occupied]
            spans = (
                occupied
                if while_occupied
                else history._complement(occupied, area.start, area.end)  # noqa: SLF001
            )
            total = sum((b - a).total_seconds() for a, b in spans)
            overlap = history._overlap_seconds(  # noqa: SLF001
                [history.Run(True, a, b) for a, b in opened],
                [history.Run(True, a, b) for a, b in spans],
            )
            return overlap / total

        # A bathroom door: shut while someone's in, open while it's empty.
        assert open_share("bathroom", 1, while_occupied=True) < 0.3
        assert open_share("bathroom", 1, while_occupied=False) > 0.9
        # The front door: shut nearly all the time.
        assert open_share("hallway", 1, while_occupied=False) < 0.05

    def test_the_lock_is_locked_while_the_house_sleeps_or_is_empty(
        self, generated
    ) -> None:
        hallway = generated["hallway"]
        lock = self._sensor(hallway, "lock")
        unlocked = [r for r in lock.runs if r.active]
        people = next(iter(generated.values())).people
        awake_home = household.awake_at_home(people)
        for run in unlocked:
            if run.seconds <= 90:
                continue  # someone going through the door
            middle = run.start + (run.end - run.start) / 2
            assert any(a <= middle < b for a, b in awake_home), run
            assert 7 <= middle.astimezone(TZ).hour < 23, run

    def test_blinds_open_in_the_morning_and_close_at_night(self, generated) -> None:
        cover = self._sensor(generated["bedroom"], "cover")
        spec = CHANNELS["cover"]
        moves = [
            (run.start.astimezone(TZ), state)
            for run, state in zip(
                cover.runs, history.run_states(spec, cover), strict=True
            )
            if run.active
        ]
        assert moves, "a week without touching the blinds"
        for moment, state in moves:
            if state == "opening":
                assert 6 <= moment.hour < 12, moment
            else:
                assert state == "closing"
                assert moment.hour >= 16, moment
        # Between moves they rest open or closed, never mid-way.
        idle = {
            state
            for run, state in zip(
                cover.runs, history.run_states(spec, cover), strict=True
            )
            if not run.active
        }
        assert idle <= {"open", "closed"}

    def test_the_light_switch_is_pressed_on_entering_in_the_dark(
        self, generated
    ) -> None:
        hallway = generated["hallway"]
        presses = [r.start for r in self._sensor(hallway, "button").runs if r.active]
        assert presses
        days = (hallway.end - hallway.start).days
        assert len(presses) < 20 * days, "only when the light is off"
        for moment in presses:
            assert household.is_dark(moment, TZ), moment
            assert any(run.start == moment for run in hallway.occupied)

    def test_a_pc_draws_power_while_someone_is_at_it(self, generated) -> None:
        study = generated["study"]
        samples = self._sensor(study, "power").samples
        # Weighted by time: a reading holds until the next (a plug reports
        # every few minutes while on, hourly on standby).
        held = [
            (at, until, value)
            for (at, value), (until, _) in pairwise([*samples, (study.end, 0.0)])
        ]
        occupied = [(r.start, r.end) for r in study.occupied]

        def share(drawing: bool, in_use: bool) -> float:
            total = matched = 0.0
            for at, until, value in held:
                if any(a <= at < b for a, b in occupied) is not in_use:
                    continue
                seconds = (until - at).total_seconds()
                total += seconds
                matched += seconds if (value > 10) is drawing else 0.0
            return matched / total

        assert share(drawing=True, in_use=True) > 0.6
        assert share(drawing=False, in_use=False) > 0.8

    def test_access_points_count_the_phones_in_reach(self, generated) -> None:
        loft = generated["loft_room"]
        counts = [v for _, v in self._sensor(loft, "wifi_clients").samples]
        phones = sum(1 for p in FAMILY.people if p.phone)
        assert max(counts) <= phones
        assert min(counts) == 0

    def test_the_combined_sensor_is_one_device_in_its_room(self) -> None:
        spec = mock_config.device_spec(get_profile("family"))
        by_id = {e["entity_id"]: e for e in spec["entities"]}
        pir = by_id["binary_sensor.living_room_motion_1"]
        mmwave = by_id["binary_sensor.living_room_mmwave_1"]
        assert pir["device"] == mmwave["device"]
        device = spec["devices"][pir["device"]]
        assert device["area"] == "Living Room"
        assert "PIR" in device["model"] and "mmWave" in device["model"]
        # Everything else is its own device.
        assert by_id["binary_sensor.living_room_motion_2"]["device"] != pir["device"]

    def test_sleepers_barely_move(self, generated) -> None:
        def motion(slug: str) -> float:
            area = generated[slug]
            sensor = next(s for s in area.sensors if s.channel == "motion")
            return sensor.observed_prob_given_true

        # A bedroom is mostly occupied by sleepers; a living room by people
        # awake. The motion each sees follows.
        assert motion("small_bedroom") < motion("living_room") / 2

    def test_motion_fires_as_someone_walks_in(self, generated) -> None:
        area = generated["kitchen"]
        sensor = next(s for s in area.sensors if s.channel == "motion")
        active = [r for r in sensor.runs if r.active]
        # Within a few seconds of walking in (a PIR reports a moment later),
        # not on the step through the door.
        late = timedelta(seconds=history.PIR_ENTRY_LATENCY_SECONDS[1])
        caught = sum(
            any(r.start <= moment + late and moment < r.end for r in active)
            for moment in area.entries
        )
        assert caught >= 0.9 * len(area.entries)
        instant = sum(
            any(r.start <= moment < r.end and r.start != moment for r in active)
            for moment in area.entries
        )
        assert instant < len(area.entries)

    def test_the_front_door_opens_for_comings_and_goings(self, generated) -> None:
        hallway = generated["hallway"]
        front = next(
            s for s in hallway.sensors if s.entity_id == "binary_sensor.hallway_door_1"
        )
        active = [r for r in front.runs if r.active]
        assert hallway.departures
        for moment in hallway.departures:
            assert any(r.start <= moment < r.end for r in active), moment

    def test_presence_counts_heads(self, generated) -> None:
        # Family dinner fills the kitchen.
        assert max(p.awake for p in generated["kitchen"].presence) >= 4
        assert all(p.asleep == 0 for p in generated["kitchen"].presence), (
            "nobody sleeps in the kitchen"
        )


class TestProfiles:
    def test_household_profiles_need_no_routines(self) -> None:
        family = get_profile("family")
        assert family.household is FAMILY
        assert all(area.occupancy is None for area in family.areas[5:])

    def test_routine_profiles_need_every_routine(self) -> None:
        with pytest.raises(ValueError, match="needs an occupancy routine"):
            Profile(
                name="broken",
                description="",
                areas=(AreaSpec("a", "A", "social", {"motion": 1}),),
            )

    def test_away_mode_needs_a_household(self) -> None:
        with pytest.raises(ValueError, match="needs a household"):
            Profile(
                name="broken",
                description="",
                areas=(
                    AreaSpec(
                        "a",
                        "A",
                        "social",
                        {"motion": 1},
                        occupancy=OccupancySpec(hourly=(0.5,) * 24),
                    ),
                ),
                away_mode=True,
            )

    def test_family_entry_points_away_mode_at_vacation(self, tmp_path) -> None:
        storage.write_config_entry(tmp_path, get_profile("family"))
        entry = storage.read_config_entry(tmp_path)
        assert entry is not None
        assert entry["options"][CONF_AWAY_MODE_ENTITY] == household.VACATION_SENSOR
        storage.write_config_entry(tmp_path, get_profile("house"))
        house = storage.read_config_entry(tmp_path)
        assert house is not None
        assert CONF_AWAY_MODE_ENTITY not in house["options"]

    def test_everyone_with_a_bedroom_area_is_set_up_for_sleep(self) -> None:
        family = storage.entry_options(get_profile("family"))
        people = {p[CONF_PERSON_ENTITY]: p for p in family[CONF_PEOPLE]}
        assert set(people) == {f"person.{p.slug}" for p in FAMILY.people}
        assert people["person.jordan"][CONF_PERSON_SLEEP_AREA] == "loft_room"
        assert people["person.jordan"][CONF_PERSON_SLEEP_SENSORS] == [
            "sensor.jordan_sleep_confidence"
        ]
        assert people["person.mia"][CONF_PERSON_SLEEP_SENSORS] == [
            "binary_sensor.mia_asleep"
        ]
        # The five-area house has only the parents' bedroom.
        house = storage.entry_options(get_profile("house"))
        assert {p[CONF_PERSON_ENTITY] for p in house[CONF_PEOPLE]} == {
            "person.alex",
            "person.sam",
        }
        assert storage.entry_options(get_profile("single")) == {}

    def test_people_phones_and_sleep_sensors_are_rendered(self) -> None:
        rendered = yaml.safe_load(
            mock_config.render(
                get_profile("family"), time_zone=TZ_NAME, frontend=False, port=1
            )
        )
        persons = {p["id"]: p for p in rendered["person"]}
        assert persons["alex"]["device_trackers"] == ["device_tracker.alex_phone"]
        # No phone: the person entity stays unknown.
        assert persons["mia"]["device_trackers"] == []
        trackers = next(
            block["device_tracker"]
            for block in rendered["template"]
            if "device_tracker" in block
        )
        assert {t["unique_id"] for t in trackers} == {
            f"person_{p.slug}_phone" for p in FAMILY.people if p.phone
        }
        sensors = {
            entity["unique_id"]
            for block in rendered["template"]
            for entity in block.get("sensor", []) + block.get("binary_sensor", [])
        }
        assert {"person_alex_sleep_confidence", "person_sam_asleep"} <= sensors

    def test_presence_sensors_are_rendered(self) -> None:
        rendered = yaml.safe_load(
            mock_config.render(
                get_profile("family"), time_zone=TZ_NAME, frontend=False, port=1
            )
        )
        sensors = {
            entity["unique_id"]: entity
            for block in rendered["template"]
            for entity in block.get("binary_sensor", [])
        }
        assert "person_mia_home" in sensors
        assert sensors["household_vacation_mode"]["name"] == "Vacation Mode"
        assert "household_anyone_home" in sensors
        knob = mock_config.person_knob(FAMILY.person(household.INFANT))
        assert knob.split(".", 1)[1] in rendered["input_boolean"]


class TestRealHomeEdges:
    """Floors, misbehaving sensors and room trackers."""

    def test_areas_are_on_floors(self, tmp_path) -> None:
        storage.write_area_registry(tmp_path, get_profile("family"))
        storage_dir = tmp_path / ".storage"
        floors = json.loads((storage_dir / "core.floor_registry").read_text())
        assert {f["floor_id"] for f in floors["data"]["floors"]} == {
            "ground_floor",
            "first_floor",
            "loft",
        }
        areas = json.loads((storage_dir / "core.area_registry").read_text())
        by_id = {a["id"]: a["floor_id"] for a in areas["data"]["areas"]}
        assert by_id["loft_room"] == "loft"
        assert by_id["kitchen"] == "ground_floor"
        assert by_id["bathroom"] == "first_floor"

    @pytest.fixture(scope="class")
    def showcase(self) -> dict[str, history.AreaHistory]:
        return history.generate(
            get_profile("showcase"),
            days=10,
            time_zone=TZ_NAME,
            seed="faults",
            end=(TERM_MONDAY + timedelta(days=10)).astimezone(UTC),
        )

    def test_a_sensor_that_drops_out_goes_unavailable_briefly(self, showcase) -> None:
        sensor = next(
            s for s in showcase["kitchen"].sensors if s.entity_id.endswith("motion_2")
        )
        assert sensor.offline, "ten days without a dropout"
        for a, b in sensor.offline:
            assert timedelta(seconds=29) < b - a <= timedelta(minutes=10)
        start = showcase["kitchen"].start
        changes = simulate.plan(
            get_profile("showcase"),
            start=start,
            hours=240,
            time_zone=TZ_NAME,
            seed="faults",
        )
        online = "input_boolean.mock_kitchen_motion_2_online"
        offs = [c for c in changes if c.knob == online and c.state == "off"]
        assert len(offs) == len(sensor.offline)

    def test_a_stuck_sensor_holds_on_for_hours(self, showcase) -> None:
        sensor = next(
            s
            for s in showcase["living_room"].sensors
            if s.entity_id.endswith("appliance_2")
        )
        longest = max(r.seconds for r in sensor.runs if r.active)
        assert longest >= 2 * 3600

    def test_a_flapping_sensor_flaps(self, showcase) -> None:
        sensor = next(s for s in showcase["bathroom"].sensors if s.channel == "door")
        short = [r for r in sensor.runs if r.seconds <= 10]
        assert len(short) > 50

    def test_a_timed_tv_comes_on_whoever_is_home(self) -> None:
        """The family's TV: on 09:30-11:00 and 13:30-15:00 local every day."""
        start = TERM_MONDAY.astimezone(UTC)
        result = history.generate(
            get_profile("family"),
            days=2,
            time_zone=TZ_NAME,
            seed="timer",
            end=start + timedelta(days=2),
        )
        sensor = next(
            s for s in result["living_room"].sensors if s.entity_id.endswith("media_1")
        )
        tz = ZoneInfo(TZ_NAME)
        for day in range(2):
            for hour, minute in ((9, 45), (14, 0)):
                moment = (TERM_MONDAY + timedelta(days=day)).replace(
                    hour=hour, minute=minute, tzinfo=tz
                )
                assert any(
                    r.active and r.start <= moment < r.end for r in sensor.runs
                ), moment
        # Runs and states stay paired for the plan.
        assert not sensor.states or len(sensor.states) == len(sensor.runs)

    def test_a_timer_keeps_the_states_outside_its_slots(self) -> None:
        """Two evening sessions with a paused gap: still paused, not playing.

        Only the idle stretch inside the timer slot turns on.
        """
        day = datetime(2026, 11, 9, tzinfo=UTC)

        def at(hour: int, minute: int = 0) -> datetime:
            return day.replace(hour=hour, minute=minute)

        runs = [
            history.Run(active=False, start=at(0), end=at(19)),
            history.Run(active=True, start=at(19), end=at(20)),
            history.Run(active=True, start=at(20), end=at(20, 5)),
            history.Run(active=True, start=at(20, 5), end=at(21)),
            history.Run(active=False, start=at(21), end=at(23)),
        ]
        states = ["off", "playing", "paused", "playing", "off"]

        new_runs, new_states = history._switched_on(  # noqa: SLF001
            runs, states, [(at(9, 30), at(11))], "playing"
        )

        assert list(
            zip(new_states, [(r.start, r.end) for r in new_runs], strict=True)
        ) == [
            ("off", (at(0), at(9, 30))),
            ("playing", (at(9, 30), at(11))),
            ("off", (at(11), at(19))),
            ("playing", (at(19), at(20))),
            ("paused", (at(20), at(20, 5))),
            ("playing", (at(20, 5), at(21))),
            ("off", (at(21), at(23))),
        ]

    def test_room_trackers_follow_phones_late(self) -> None:
        start = TERM_MONDAY.astimezone(UTC) + timedelta(hours=6)
        changes = simulate.plan(
            get_profile("family"), start=start, hours=24, time_zone=TZ_NAME, seed="ble"
        )
        knob = mock_config.room_knob(FAMILY.person(household.STUDENT))
        reports = [c for c in changes if c.knob == knob]
        assert reports[0].at == start
        states = {c.state for c in reports}
        assert "Loft Room" in states
        assert mock_config.ROOM_AWAY in states  # off to uni
        # No phone at five, so no tracker.
        mia = mock_config.room_knob(FAMILY.person(household.INFANT))
        assert not any(c.knob == mia for c in changes)


class TestSimulation:
    def test_plan_moves_the_presence_switches(self) -> None:
        start = TERM_MONDAY.astimezone(UTC) + timedelta(hours=6)
        changes = simulate.plan(
            get_profile("house"),
            start=start,
            hours=24,
            time_zone=TZ_NAME,
            seed="plan",
        )
        knob = mock_config.person_knob(FAMILY.person(household.SECONDARY))
        moves = [c for c in changes if c.knob == knob]
        assert moves[0].at == start
        notes = [c.note for c in moves if c.note]
        assert any("leaves (school)" in note for note in notes)
        assert any("comes home (school)" in note for note in notes)
        # The household log replaces the per-area arrivals and departures.
        assert not any(c.occupancy is not None for c in changes)

    def test_windows_carry_people_on(self) -> None:
        start = TERM_MONDAY.astimezone(UTC) + timedelta(hours=9, minutes=30)
        changes = list(
            simulate._windows(  # noqa: SLF001
                get_profile("house"),
                start=start,
                hours=48,
                time_zone=TZ_NAME,
                seed="run",
            )
        )
        people = household.timelines(
            FAMILY,
            start=start,
            end=start + timedelta(hours=48),
            time_zone=TZ_NAME,
            seed="run",
        )
        for person in FAMILY.people:
            knob = mock_config.person_knob(person)
            states = [c for c in changes if c.knob == knob]
            # The second window opens by restating the state, which must be
            # where the first window left them.
            seam = start + timedelta(hours=simulate.WINDOW_HOURS)
            restated = next(c for c in states if c.at == seam and c.note is None)
            assert restated.state == (
                "on" if _at(people[person.slug], seam).home else "off"
            )


def _couple(days: int, seed: str = "test") -> tuple[datetime, datetime, dict]:
    start = TERM_MONDAY.astimezone(UTC)
    end = start + timedelta(days=days)
    people = household.timelines(
        household.COUPLE, start=start, end=end, time_zone=TZ_NAME, seed=seed
    )
    return start, end, people


class TestCoupleLife:
    """The second household: different people, rooms and layout."""

    def test_everyone_is_somewhere_all_the_time(self) -> None:
        start, end, people = _couple(21)
        for slug, timeline in people.items():
            assert timeline[0].start == start, slug
            assert timeline[-1].end == end, slug
            for before, after in pairwise(timeline):
                assert before.end == after.start, slug

    def test_every_place_is_one_of_its_rooms(self) -> None:
        # The place map turns the plans' kitchen, bathroom and hallway into
        # this house's rooms; nothing is left pointing at the family's.
        rooms = {area.slug for area in get_profile("couple").areas}
        _, _, people = _couple(21)
        pet = household.pet_timeline(
            household.COUPLE,
            start=TERM_MONDAY.astimezone(UTC),
            end=TERM_MONDAY.astimezone(UTC) + timedelta(days=21),
            time_zone=TZ_NAME,
            seed="test",
        )
        places = {s.place for timeline in [*people.values(), pet] for s in timeline}
        assert places <= rooms | {OUT, household.ELSEWHERE}
        assert {"living_kitchen", "ensuite", "office", "landing"} <= places

    def test_walks_follow_the_house_plan(self) -> None:
        # Room to room only through a door: the en suite through the
        # bedroom, upstairs through the hall and the landing.
        doors = {frozenset(pair) for pair in household.COUPLE.doors}
        _, _, people = _couple(21)
        moves = jumps = 0
        for timeline in people.values():
            for before, after in pairwise(timeline):
                if before.home and after.home and before.place != after.place:
                    moves += 1
                    jumps += frozenset((before.place, after.place)) not in doors
        # A stay too short to walk out of skips its walk; that's all.
        assert moves > 1000
        assert jumps / moves < 0.01

    def test_after_a_night_shift_she_sleeps_through_the_day(self) -> None:
        _, _, people = _couple(21)
        priya = people["priya"]
        mornings = {
            s.end.astimezone(TZ).date()
            for s in priya
            if s.label == "night shift" and s.end.astimezone(TZ).hour < 12
        }
        assert mornings, "three weeks should include a run of nights"
        for day in mornings:
            noon = datetime.combine(day, datetime.min.time(), TZ) + timedelta(hours=12)
            segment = _at(priya, noon.astimezone(UTC))
            assert (segment.place, segment.asleep) == ("bedroom", True), day

    def test_he_works_upstairs_on_weekdays(self) -> None:
        _, _, people = _couple(7)
        tuesday = TERM_MONDAY + timedelta(days=1)
        assert _at(people["tom"], _local(tuesday, 10.5)).place == "office"

    def test_the_dog_is_out_only_with_tom(self) -> None:
        start, end, people = _couple(14)
        dog = household.pet_timeline(
            household.COUPLE, start=start, end=end, time_zone=TZ_NAME, seed="test"
        )
        assert "biscuit" not in people
        for stay in dog:
            if stay.place == OUT and stay.label == "walk":
                middle = stay.start + (stay.end - stay.start) / 2
                assert _at(people["tom"], middle).place == OUT

    def test_the_family_house_is_unchanged(self) -> None:
        # A household without a room plan keeps every walk through the
        # hallway, so adding the couple's house changed nothing here.
        assert not FAMILY.doors
        assert not FAMILY.places
