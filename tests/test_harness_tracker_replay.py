"""Tests for the room tracker replay of a harness recording."""

from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sqlite3

from harness.score import TRUTH_FILE, TruthLog

from custom_components.area_occupancy.data import room_tracker as rt
from harness_aod.tracker_replay import _mark, replay


def test_replay_aligns_channels_edges_and_truth(tmp_path: Path) -> None:
    """Recorder activity and the covered truth share the same step grid."""
    start = datetime(2026, 11, 20, 12, tzinfo=UTC)

    def at(seconds: int) -> datetime:
        return start + timedelta(seconds=seconds)

    motion = "binary_sensor.bathroom_motion_pir"
    media = "media_player.bathroom"
    door = "binary_sensor.bathroom_door"
    neighbour = "binary_sensor.hall_presence"
    bathroom = {
        "area_id": "bathroom",
        "purpose": "bathroom",
        "motion_sensors": [motion],
        "media_devices": [media],
        "door_sensors": [door],
        "adjacent_areas": ["hall", "missing"],
    }
    hall = {
        "area_id": "hall",
        "purpose": "passageway",
        "motion_sensors": [neighbour],
    }
    config_dir = tmp_path / "replay_config"
    storage = config_dir / ".storage"
    storage.mkdir(parents=True)
    (storage / "core.config_entries").write_text(
        json.dumps(
            {
                "data": {
                    "entries": [
                        {
                            "domain": "area_occupancy",
                            "subentries": [
                                {"title": "Bathroom", "data": bathroom},
                                {"title": "Hall", "data": hall},
                                {"title": "Spare", "data": {"area_id": "spare"}},
                            ],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    truth = TruthLog(config_dir / TRUTH_FILE)
    truth.window(start, at(60))
    truth("Bathroom", at(10), at(39))
    truth.gap(at(29), at(40))

    # Insert out of time order to exercise the recorder query's ordering.
    states = [
        (1, "off", 29),
        (1, "on", 10),
        (2, "paused", 30),
        (2, "playing", 0),
        (2, "off", 9),
        # An initial off gives the door and neighbour a readable baseline:
        # a first sighting of "on" is not a verified crossing.
        (3, "off", 0),
        (3, "on", 20),
        (3, "off", 29),
        (4, "off", 0),
        (4, "on", 40),
        (4, "off", 49),
    ]
    with closing(sqlite3.connect(config_dir / "home-assistant_v2.db")) as connection:
        connection.executescript(
            """
            CREATE TABLE states_meta (metadata_id INTEGER, entity_id TEXT);
            CREATE TABLE states (metadata_id INTEGER, state TEXT, last_updated_ts REAL);
            """
        )
        connection.executemany(
            "INSERT INTO states_meta VALUES (?, ?)",
            enumerate([motion, media, door, neighbour], start=1),
        )
        connection.executemany(
            "INSERT INTO states VALUES (?, ?, ?)",
            [
                (entity, state, at(seconds).timestamp())
                for entity, state, seconds in states
            ],
        )
        connection.commit()

    rooms = {room.name: room for room in replay(config_dir)}
    room = rooms["Bathroom"]
    assert room.start == start
    assert room.group == rt.GROUP_BATHROOM
    assert room.channels == [motion, media]
    assert room.kinds == [rt.KIND_PIR, rt.KIND_MEDIA]
    assert room.steps.on.tolist() == [[0, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]]
    assert room.steps.edge.tolist() == [0, 0, 1, 0, 1, 0]
    assert room.steps.neighbour.tolist() == [0, 0, 0, 0, 1, 0]
    assert room.steps.observed.tolist() == [1, 1, 1, 0, 1, 1]
    assert room.occupied.tolist() == [0, 1, 1, 0, 0, 0]
    assert rooms["Hall"].kinds == [rt.KIND_PRESENCE]
    assert rooms["Spare"].steps.on.shape == (0, 6)


def test_spans_are_half_open_on_the_ten_second_grid() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    step = rt.STEP_SECONDS

    def marked(a: float, b: float) -> list[int]:
        span = (start + timedelta(seconds=a), start + timedelta(seconds=b))
        return list(_mark([span], start, 4))

    assert marked(0, step) == [1, 0, 0, 0]  # ends before the next sample
    assert marked(step / 2, 2 * step) == [0, 1, 0, 0]  # starts after sample 0
    assert marked(step, step) == [0, 0, 0, 0]  # empty
