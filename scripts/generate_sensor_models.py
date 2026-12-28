#!/usr/bin/env python3
"""Generate the Zigbee motion sensor table (``tracker/sensor_models.py``).

Reads a checkout of zigbee-herdsman-converters (Zigbee2MQTT's device
database, MIT licence, https://github.com/Koenkk/zigbee-herdsman-converters)
and writes which Zigbee motion sensors are radar (mmWave) and which are PIR.
The room tracker uses it to tell the two apart for a device that has no
telling sibling entities (see ``tracker/sensor_kind.py``).

A device is listed only when two independent readings of its definition
agree:

* what it exposes: radar if it reports ``presence`` or any radar setting or
  reading (target distance, fading time, motionless detection...), PIR if it
  reports only ``occupancy``;
* how it is described: radar for mmWave, radar, human presence and the like,
  PIR for PIR, motion and occupancy.

Where they disagree the device is left out (it falls to the next rule),
except for the corrections below, which were checked by hand.

Keys are ``manufacturer|model`` for Tuya-style fingerprints (one model ID
shared by many products) and ``*|model`` otherwise, for both the Zigbee model
ID (what ZHA shows as the device's model) and Zigbee2MQTT's model (what it
shows as the model ID).

Usage:
    python scripts/generate_sensor_models.py PATH/TO/zigbee-herdsman-converters
"""

# ruff: noqa: T201
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

OUT = (
    Path(__file__).resolve().parent.parent
    / "custom_components"
    / "area_occupancy"
    / "tracker"
    / "sensor_models.py"
)

RADAR_EXPOSES = (
    "target_distance",
    "presence_sensitivity",
    "fading_time",
    "detection_distance",
    "motionless",
    "static_detection",
    "breath",
    "human_motion_state",
    "presence_state",
    "large_motion",
    "small_motion",
    "move_sensitivity",
    "radar_sensitivity",
    "radar_scene",
    "distance_tracking",
    "presence_timeout",
)
RADAR_WORDS = re.compile(
    r"mmwave|radar|millimet|24\s?ghz|5\.8\s?ghz|human presence|presence sensor"
    r"|human body presence|presence detector"
)
PIR_WORDS = re.compile(r"\bpir\b|motion sensor|motion detector|occupancy sensor")

#: Checked by hand: the generated readings disagree or miss these.
CORRECTIONS: dict[str, str] = {
    # SONOFF SNZB-06P: a 5.8 GHz mmWave presence sensor that Zigbee2MQTT
    # exposes only as "occupancy".
    "*|SNZB-06P": "radar",
    # Aqara FP1E: an mmWave presence sensor defined through a shared
    # extension the exposes reading doesn't see.
    "*|lumi.sensor_occupy.agl1": "radar",
    "*|RTCZCGQ13LM": "radar",
}

DEF_START = re.compile(r"\n\s{4}\{\n")


def classify(block: str) -> str | None:
    """``radar``, ``pir`` or None (undecided) for one definition."""
    has_occupancy = bool(
        re.search(r"e\.occupancy\(\)|m\.occupancy\(|\"occupancy\"", block)
    )
    has_presence = bool(
        re.search(r"e\.presence\(\)|\"presence\"\s*,|m\.presence\(", block)
    )
    if not (has_occupancy or has_presence):
        return None
    low = block.lower()
    by_exposes = (
        "radar" if has_presence or any(w in low for w in RADAR_EXPOSES) else "pir"
    )
    description = re.search(r"description:\s*\"([^\"]+)\"", block)
    text = description.group(1).lower() if description else ""
    if RADAR_WORDS.search(text):
        by_words = "radar"
    elif PIR_WORDS.search(text):
        by_words = "pir"
    else:
        return None
    return by_exposes if by_exposes == by_words else None


def keys_of(block: str) -> list[str]:
    """The table keys a definition matches."""
    keys: list[str] = []
    zigbee = re.search(r"zigbeeModel:\s*\[([^\]]*)\]", block)
    if zigbee:
        keys += [f"*|{m}" for m in re.findall(r"\"([^\"]+)\"", zigbee.group(1))]
    model = re.search(r"\n\s{8}model:\s*\"([^\"]+)\"", block)
    if model:
        keys.append(f"*|{model.group(1)}")
    for fp in re.finditer(
        r"modelID:\s*\"([^\"]+)\"\s*,\s*manufacturerName:\s*\"([^\"]+)\"", block
    ):
        keys.append(f"{fp.group(2)}|{fp.group(1)}")
    for fp in re.finditer(
        r"tuya\.fingerprint\(\s*\"([^\"]+)\"\s*,\s*\[([^\]]*)\]", block
    ):
        keys += [f"{m}|{fp.group(1)}" for m in re.findall(r"\"([^\"]+)\"", fp.group(2))]
    return keys


def main(root: Path) -> None:
    """Write the table from the zigbee-herdsman-converters checkout at ``root``."""
    table: dict[str, str] = {}
    dropped: set[str] = set()
    sources = sorted((root / "src" / "devices").glob("*.ts"))
    if len(sources) < 100:
        # A wrong path would otherwise replace the table with the corrections.
        sys.exit(f"{root} is not a zigbee-herdsman-converters checkout")
    for path in sources:
        for block in DEF_START.split(path.read_text(errors="ignore")):
            if "model:" not in block or "vendor:" not in block:
                continue
            kind = classify(block)
            if kind is None:
                continue
            for key in keys_of(block):
                if key in table and table[key] != kind:
                    dropped.add(key)  # two definitions disagree: leave it out
                table[key] = kind
    for key in dropped:
        table.pop(key, None)
    table.update(CORRECTIONS)
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    lines = [
        '"""Zigbee motion sensors known to be radar (mmWave) or PIR.',
        "",
        "Generated by scripts/generate_sensor_models.py from",
        f"zigbee-herdsman-converters {commit or '(unknown commit)'}",
        "(Zigbee2MQTT's device database, MIT licence, (c) Koen Kanters).",
        "Do not edit by hand: change the script's corrections and regenerate.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Final",
        "",
        "#: ``manufacturer|model`` or ``*|model`` -> ``radar`` or ``pir``.",
        "SENSOR_MODELS: Final[dict[str, str]] = {",
    ]
    # Some firmware pads its model with NULs; Home Assistant shows it without.
    table = {key.replace("\\u0000", "").strip(): kind for key, kind in table.items()}
    lines += [
        f"    {json.dumps(key)}: {json.dumps(table[key])}," for key in sorted(table)
    ]
    lines.append("}")
    OUT.write_text("\n".join(lines) + "\n")
    radar = sum(1 for v in table.values() if v == "radar")
    print(
        f"wrote {OUT.name}: {len(table)} keys ({radar} radar, {len(table) - radar} PIR)"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
