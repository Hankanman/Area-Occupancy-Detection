#!/usr/bin/env python3
"""Build the zip a release installs, with the Occupancy page as one file (#947).

The page's source is some 60 plain modules, which a browser runs as they are:
that is what a checkout serves, and nothing needs building to work on it. A
release carries them bundled and minified by esbuild instead, under the entry
module's own name, so the integration serves either without knowing which.

``scripts/release-zip`` installs esbuild, runs this and checks the result. The
same source always gives the same files, so anyone can check a published zip
against its tag: build it again and compare the files inside. The zips
themselves can differ, as machines compress differently.
"""

# ruff: noqa: T201
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
COMPONENT = ROOT / "custom_components" / "area_occupancy"
ESBUILD = ROOT / "node_modules" / ".bin" / "esbuild"
PANEL = Path("frontend/panel")
ENTRY = PANEL / "area-occupancy-panel.js"
# For whoever works on the page.
NOT_SHIPPED = ("STYLE_GUIDE.md", "demo.html")
# Loaded by themselves, on every page of Home Assistant.
SINGLES = (
    Path("frontend/area-occupancy-icons.js"),
    Path("frontend/area-occupancy-time-priors-card.js"),
)
# The oldest JavaScript to write, so that minifying never brings in syntax
# newer than the browsers the source already runs in.
TARGET = "es2022"
STAMP = (2020, 1, 1, 0, 0, 0)


def bundle(source: Path, target: Path) -> None:
    """Write ``source``, and all it imports, as one minified module."""
    subprocess.run(
        [
            str(ESBUILD),
            str(source),
            "--bundle",
            "--minify",
            "--format=esm",
            "--charset=utf8",
            f"--target={TARGET}",
            "--log-level=warning",
            f"--outfile={target}",
        ],
        check=True,
        cwd=ROOT,
    )


def stage(folder: Path) -> None:
    """Fill ``folder`` with the integration as a release has it.

    Only what git tracks, so nothing left lying in a checkout gets in.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "."],
        check=True,
        cwd=COMPONENT,
        capture_output=True,
        text=True,
    ).stdout
    for path in map(Path, filter(None, listed.split("\0"))):
        if path.is_relative_to(PANEL):
            if path.suffix != ".js" and path.name not in NOT_SHIPPED:
                raise SystemExit(f"{path} wouldn't be in the release: bundle it")
            continue
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        _ = shutil.copyfile(COMPONENT / path, folder / path)
    (folder / PANEL).mkdir(parents=True)
    for path in (ENTRY, *SINGLES):
        bundle(COMPONENT / path, folder / path)


def write_zip(folder: Path, out: Path) -> None:
    """Zip ``folder``'s files in a fixed order, with fixed dates and modes."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(path.relative_to(folder).as_posix(), STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())


def main() -> None:
    """Build the zip named on the command line."""
    parser = argparse.ArgumentParser(description="Build a release's zip.")
    _ = parser.add_argument("out", type=Path, help="the zip to write")
    out: Path = parser.parse_args().out
    if not ESBUILD.exists():
        parser.error("esbuild isn't installed: use scripts/release-zip")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        stage(folder)
        write_zip(folder, out)
    print(f"{out}: {out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
