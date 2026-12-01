"""Snapshots: keep an instance's lived history and pick it up again later.

A month of backfill takes hours, so it is worth keeping. A snapshot is the
whole instance -- its configuration, ``.storage`` (the integration's
database and stores, Home Assistant's registries and auth) and the
recorder's database -- as one zstd-compressed tar in ``instances/snapshots/``.
Logs and lock files are left out, and so is the ``custom_components`` link:
restoring recreates it against the current checkout, so a snapshot runs
today's code and can move between machines.

Restoring unpacks it and backfills only the gap from when its house last
lived (the recorder's latest state) up to now, so a snapshot taken weeks
ago comes back current.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import io
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tarfile
from typing import Any

from .instance import MARKER, REPO_ROOT, Instance

#: Where snapshots are kept (gitignored with the instances).
SNAPSHOT_DIR = REPO_ROOT / "instances" / "snapshots"

#: The archive member that describes the snapshot.
MANIFEST = "SNAPSHOT.json"

SUFFIX = ".tar.zst"

#: Left out of a snapshot: logs, locks, and the link to the code.
_EXCLUDE_NAMES = frozenset({"custom_components", ".ha_run.lock", "captures"})
_EXCLUDE_SUFFIXES = (".log", ".log.1", ".log.fault")

#: The recorder database the history lives in.
RECORDER_DB = "home-assistant_v2.db"


class SnapshotError(RuntimeError):
    """A snapshot is missing, malformed or can't be restored."""


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A snapshot on disk and what it holds.

    Attributes:
        path: The archive.
        manifest: Its ``SNAPSHOT.json``.
    """

    path: Path
    manifest: dict[str, Any]

    @property
    def label(self) -> str:
        """The snapshot's name."""
        return str(self.manifest["label"])

    @property
    def lived_until(self) -> datetime | None:
        """When its house last lived, if it ever did."""
        value = self.manifest.get("lived_until")
        return datetime.fromisoformat(value) if value else None


def lived_until(config_dir: Path) -> datetime | None:
    """When an instance's house last lived: the recorder's latest state.

    Read from the recorder rather than from when the instance was stopped,
    so a snapshot of an instance that sat stopped catches up from the
    right place.

    Returns:
        The time, aware UTC, or ``None`` without a recorder history.
    """
    db = config_dir / RECORDER_DB
    if not db.is_file():
        return None
    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT max(last_updated_ts) FROM states").fetchone()
    except sqlite3.DatabaseError:
        return None
    finally:
        connection.close()
    if not row or row[0] is None:
        return None
    return datetime.fromtimestamp(float(row[0]), tz=UTC)


def _commit() -> str | None:
    """The checkout's commit, recorded so a snapshot says what made it."""
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def _included(path: Path, root: Path) -> bool:
    """Whether a file under the instance belongs in its snapshot."""
    relative = path.relative_to(root)
    if relative.parts and relative.parts[0] in _EXCLUDE_NAMES:
        return False
    return not path.name.endswith(_EXCLUDE_SUFFIXES)


def path_for(label: str) -> Path:
    """Where a snapshot with this label lives."""
    return SNAPSHOT_DIR / f"{label}{SUFFIX}"


def create(
    instance: Instance, label: str, *, directory: Path = SNAPSHOT_DIR
) -> Snapshot:
    """Snapshot a stopped instance.

    Args:
        instance: The instance. It must be stopped, so its databases are
            complete on disk.
        label: The snapshot's name; an existing one is replaced.
        directory: Where to write it.

    Returns:
        The snapshot.

    Raises:
        SnapshotError: If the instance is running.
    """
    if instance.is_running():
        raise SnapshotError(f"{instance.path} is running; stop it first")
    until = lived_until(instance.path)
    manifest: dict[str, Any] = {
        "label": label,
        "created": datetime.now(UTC).isoformat(),
        "lived_until": until.isoformat() if until else None,
        "source": instance.path.name,
        "profile": instance.meta.get("profile"),
        "days": instance.meta.get("days"),
        "time_zone": instance.meta.get("time_zone"),
        "commit": _commit(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{label}{SUFFIX}"
    partial = target.with_name(target.name + ".partial")
    root = instance.path
    with tarfile.open(partial, "w:zst") as archive:
        body = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo(MANIFEST)
        info.size = len(body)
        archive.addfile(info, io.BytesIO(body))
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink() and _included(path, root):
                archive.add(path, arcname=str(path.relative_to(root)))
    # Written aside and moved into place, so a half-written archive never
    # replaces a good one.
    partial.replace(target)
    return Snapshot(target, manifest)


def read(path: Path) -> Snapshot:
    """Read a snapshot's manifest.

    Raises:
        SnapshotError: If it has none.
    """
    try:
        with tarfile.open(path, "r:zst") as archive:
            member = archive.next()
            if member is None or member.name != MANIFEST:
                raise SnapshotError(f"{path} has no {MANIFEST}")
            handle = archive.extractfile(member)
            assert handle is not None
            manifest = json.loads(handle.read())
    except (OSError, tarfile.TarError, ValueError) as err:
        # ValueError covers a manifest that isn't valid JSON.
        raise SnapshotError(f"can't read {path}: {err}") from err
    if not isinstance(manifest, dict) or "label" not in manifest:
        raise SnapshotError(f"{path} has a malformed {MANIFEST}")
    return Snapshot(path, manifest)


def find(name: str) -> Snapshot:
    """A snapshot by label, or by path to its archive.

    Raises:
        SnapshotError: If there is no such snapshot.
    """
    candidate = Path(name)
    path = candidate if candidate.suffix and candidate.is_file() else path_for(name)
    if not path.is_file():
        raise SnapshotError(f"no snapshot {name!r} (looked for {path})")
    return read(path)


def all_snapshots(directory: Path | None = None) -> list[Snapshot]:
    """Every snapshot, newest first (in ``SNAPSHOT_DIR`` unless told)."""
    directory = directory or SNAPSHOT_DIR
    if not directory.is_dir():
        return []
    found = [read(path) for path in directory.glob(f"*{SUFFIX}")]
    return sorted(found, key=lambda s: s.manifest.get("created", ""), reverse=True)


def unpack(snapshot: Snapshot, path: Path, *, force: bool = False) -> Instance:
    """Unpack a snapshot into an instance directory, ready to start.

    Args:
        snapshot: The snapshot.
        path: The instance directory to create.
        force: Replace an existing instance there (stopping it first).

    Returns:
        The instance, stopped, its code link pointing at this checkout.

    Raises:
        SnapshotError: If the directory exists and ``force`` isn't set, it
            isn't a harness instance, or the archive doesn't hold one.

    The replacement is unpacked and checked beside the target first; an
    existing instance is only removed once it is ready, so a damaged
    archive costs nothing.
    """
    if path.exists():
        if not force:
            raise SnapshotError(f"{path} already exists; pass --force to replace it")
        # Only ever a harness instance: anything without the marker is
        # refused, never deleted (a mistyped --dir must not cost files).
        if not (path / MARKER).is_file():
            raise SnapshotError(
                f"refusing to replace {path}: no {MARKER}, so it was not built "
                "by the harness"
            )

    staging = path.with_name(f".{path.name}.restoring")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        with tarfile.open(snapshot.path, "r:zst") as archive:
            members = [m for m in archive.getmembers() if m.name != MANIFEST]
            archive.extractall(staging, members=members, filter="data")
    except (OSError, tarfile.TarError) as err:
        shutil.rmtree(staging, ignore_errors=True)
        raise SnapshotError(f"can't unpack {snapshot.path}: {err}") from err
    if not (staging / MARKER).is_file():
        shutil.rmtree(staging, ignore_errors=True)
        raise SnapshotError(f"{snapshot.path} holds no harness instance")

    if path.exists():
        Instance.load(path).stop()
        Instance._remove_tree(path)  # noqa: SLF001
    staging.rename(path)
    (path / "custom_components").symlink_to(
        REPO_ROOT / "custom_components", target_is_directory=True
    )
    instance = Instance.load(path)
    instance.meta["pid"] = None
    instance.meta["restored_from"] = snapshot.label
    instance.save()
    return instance
