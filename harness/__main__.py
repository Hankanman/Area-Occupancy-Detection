"""Command line interface for the test harness.

Run through ``scripts/harness`` so the repo's interpreter and working
directory are set up. ``scripts/harness --help`` lists the commands; each one
takes ``--help`` of its own.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import math
from pathlib import Path
import socket
import sys
import time

from custom_components.area_occupancy.const import CONF_VERSION

from . import (
    backfill,
    score,
    screenshots,
    simulate,
    snapshots,
    storage,
    upgrade,
    verify,
)
from .instance import (
    DEFAULT_PASSWORD,
    DEFAULT_USERNAME,
    Instance,
    InstanceError,
    free_port,
)
from .profiles import DEFAULT_PROFILE, PROFILES
from .storage import LEGACY_ENTRY_VERSION, SUPPORTED_ENTRY_VERSIONS

#: Where instances live unless ``--dir`` says otherwise. Gitignored.
DEFAULT_ROOT = Path("instances")

GREEN = "\033[0;32m"
RED = "\033[0;31m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _colour(text: str, code: str) -> str:
    """Colour text when stdout is a terminal.

    Args:
        text: The text to colour.
        code: The ANSI escape to wrap it in.

    Returns:
        The text, wrapped only if colour will be rendered.
    """
    if not sys.stdout.isatty():
        return text
    return f"{code}{text}{RESET}"


def _instance_path(args: argparse.Namespace) -> Path:
    """Resolve the instance directory an invocation refers to.

    Args:
        args: Parsed arguments.

    Returns:
        The directory path.
    """
    if args.dir:
        return Path(args.dir)
    return DEFAULT_ROOT / args.name


def _add_target_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments identifying which instance to act on.

    Args:
        parser: The subcommand parser to extend.
    """
    parser.add_argument(
        "--name",
        default="dev",
        help="instance name under ./instances (default: dev)",
    )
    parser.add_argument(
        "--dir",
        default=None,
        help="explicit instance directory, overriding --name",
    )


def _add_simulate_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--no-simulate`` to a command that starts an instance."""
    parser.add_argument(
        "--no-simulate",
        action="store_true",
        help=(
            "don't run the live simulation alongside it (by default the mock "
            "sensors follow the profile's routine for as long as it runs)"
        ),
    )


def _positive_float(text: str) -> float:
    """An argparse type: a finite number above zero.

    Raises:
        argparse.ArgumentTypeError: If the text isn't one.
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number above 0, not {text}")
    return value


def _add_build_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments describing how to build an instance.

    Args:
        parser: The subcommand parser to extend.
    """
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        choices=sorted(PROFILES),
        help=f"which profile to build (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--entry-version",
        type=int,
        default=CONF_VERSION,
        choices=SUPPORTED_ENTRY_VERSIONS,
        help=(
            f"config entry version to seed; {LEGACY_ENTRY_VERSION} seeds a "
            f"pre-subentry entry so startup runs the real migration "
            f"(default: {CONF_VERSION})"
        ),
    )
    parser.add_argument(
        "--days",
        type=int,
        default=14,
        help="days of synthetic history to seed, 0 for none (default: 14)",
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="random seed for history (default: 1234)"
    )
    parser.add_argument(
        "--until",
        type=backfill.aware_time,
        default=None,
        help=(
            "end the history here (ISO time with offset) instead of now; builds "
            "with the same --until and --seed live identical histories, for A/B"
        ),
    )
    parser.add_argument(
        "--time-zone",
        default="Europe/London",
        help=(
            "instance time zone; prior slots are local time, so a zone with "
            "DST is the more honest default (default: Europe/London)"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="port to listen on, 0 picks a free one (default: 0)",
    )
    parser.add_argument(
        "--no-frontend",
        action="store_true",
        help="skip the frontend for a faster boot (no clicking, API only)",
    )
    parser.add_argument(
        "--no-priors",
        action="store_true",
        help="seed intervals but not the priors they imply (database seeding)",
    )
    parser.add_argument(
        "--force", action="store_true", help="replace an existing instance"
    )


def _build(args: argparse.Namespace) -> Instance:
    """Create an instance from build arguments.

    Args:
        args: Parsed arguments.

    Returns:
        The created instance.
    """
    path = _instance_path(args)
    instance = Instance.create(
        path,
        profile_name=args.profile,
        entry_version=args.entry_version,
        days=args.days,
        seed=args.seed,
        time_zone=args.time_zone,
        port=args.port,
        frontend=not args.no_frontend,
        with_priors=not args.no_priors,
        force=args.force,
        backfill=not getattr(args, "seed_db", True),
        until=args.until,
    )
    rows = instance.meta["rows"]
    print(f"{_colour('created', GREEN)} {path}")
    print(f"  profile       {args.profile} ({len(instance.profile.areas)} areas)")
    print(f"  entry version {args.entry_version}")
    print(f"  time zone     {args.time_zone}")
    if instance.meta.get("seeding") == "backfill":
        print(f"  backfilled    {args.days} days, lived through Home Assistant")
    elif rows:
        summary = ", ".join(
            f"{count} {table}" for table, count in rows.items() if count
        )
        print(f"  seeded        {args.days} days -- {summary}")
    else:
        print("  seeded        no history")
    return instance


def cmd_new(args: argparse.Namespace) -> int:
    """Create an instance and, unless told not to, start it.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = _build(args)
    if args.no_start:
        print(f"\nstart it with: scripts/harness start --dir {instance.path}")
        return 0
    return _start(instance, follow=not args.detach, simulating=not args.no_simulate)


def cmd_start(args: argparse.Namespace) -> int:
    """Start an existing instance.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = Instance.load(_instance_path(args))
    return _start(instance, follow=not args.detach, simulating=not args.no_simulate)


def _start(instance: Instance, *, follow: bool, simulating: bool = True) -> int:
    """Start an instance and report how to reach it.

    Args:
        instance: The instance to start.
        follow: Stay in the foreground and stop the instance on Ctrl-C.
        simulating: Run the live simulation alongside it, moving the mock
            sensors through the profile's routine until it stops.

    Returns:
        Process exit code.
    """
    print(f"\nstarting {instance.path} ...")
    instance.start()
    entry = instance.wait_for_entry()
    instance.wait_for_running()
    print(f"{_colour('running', GREEN)} {instance.base_url}")
    print(f"  login         {DEFAULT_USERNAME} / {DEFAULT_PASSWORD}")
    print(f"  token         {instance.meta['token']}")
    print(f"  config entry  {entry.get('state')}")
    print(f"  log           {instance.path / 'home-assistant.log'}")
    if simulating:
        pid = instance.start_simulator()
        print(
            f"  simulating    pid {pid}, log {instance.simulator_log_path}; "
            f"{simulate.PAUSE_SWITCH} on pauses it"
        )

    if not follow:
        print(f"\nstop it with:  scripts/harness stop --dir {instance.path}")
        return 0

    print("\nCtrl-C to stop the instance.")
    try:
        while instance.is_running():
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nstopping ...")
    instance.stop()
    print("stopped")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    """Stop a running instance.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = Instance.load(_instance_path(args))
    instance.stop()
    print(f"stopped {instance.path}")
    return 0


def cmd_destroy(args: argparse.Namespace) -> int:
    """Stop and delete an instance.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = Instance.load(_instance_path(args))
    path = instance.path
    instance.destroy()
    print(f"destroyed {path}")
    return 0


def _port_free(port: int) -> bool:
    """Whether a localhost port can be listened on now."""
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def cmd_snapshot(args: argparse.Namespace) -> int:
    """Snapshot an instance, stopping it for the copy if it is running.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = Instance.load(_instance_path(args))
    was_running = instance.is_running()
    was_simulating = instance.simulator_running()
    if was_running:
        print(f"stopping {instance.path} for the snapshot ...")
        instance.stop()
    label = args.label or instance.path.name
    # A running instance is started again whatever happens to the copy (a
    # full disk, say), simulating if it was; the copy's own error still
    # carries on.
    try:
        snapshot = snapshots.create(instance, label)
    finally:
        if was_running:
            _start(instance, follow=False, simulating=was_simulating)
    size = snapshot.path.stat().st_size / 1e6
    until = snapshot.lived_until
    print(f"{_colour('saved', GREEN)} {snapshot.path} ({size:.0f} MB)")
    if until:
        print(f"  lived until   {until.astimezone():%a %d %b %Y %H:%M}")
    print(f"  restore with: scripts/harness restore {label} --name <instance>")
    return 0


def cmd_snapshots(_args: argparse.Namespace) -> int:
    """List the snapshots.

    Returns:
        Process exit code.
    """
    found = snapshots.all_snapshots()
    if not found:
        print(f"no snapshots in {snapshots.SNAPSHOT_DIR}")
        return 0
    for snapshot in found:
        until = snapshot.lived_until
        manifest = snapshot.manifest
        lived = (
            f"lived until {until.astimezone():%a %d %b %H:%M}"
            if until
            else "no recorder history"
        )
        print(
            f"{snapshot.label:20s} {manifest.get('profile') or '?':10s} {lived}  "
            f"{snapshot.path.stat().st_size / 1e6:6.0f} MB  "
            f"from {manifest.get('source')} at {manifest.get('commit')}"
        )
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    """Restore a snapshot, backfill the time since it last lived, and start it.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    try:
        snapshot = snapshots.find(args.snapshot)
        path = _instance_path(args)
        instance = snapshots.unpack(snapshot, path, force=args.force)
    except snapshots.SnapshotError as err:
        print(err, file=sys.stderr)
        return 1
    print(f"{_colour('restored', GREEN)} {snapshot.label} into {path}")

    port = args.port if args.port is not None else instance.port
    if not port or not _port_free(port):
        port = free_port()
    if port != instance.port:
        storage.write_http_config(path, port)
        instance.meta["port"] = port
        instance.save()
        print(f"  port          {port} (the snapshot's was taken)")

    until = snapshot.lived_until
    if until is not None and not args.no_catch_up:
        gap = datetime.now(UTC) - until
        if gap > timedelta(minutes=1):
            print(f"  catching up   {gap} since it last lived")
            backfill.run(path, days=0, seed=datetime.now(UTC).isoformat(), since=until)
    if args.no_start:
        print(f"\nstart it with: scripts/harness start --dir {path}")
        return 0
    return _start(instance, follow=not args.detach, simulating=not args.no_simulate)


def cmd_score(args: argparse.Namespace) -> int:
    """Grade an instance's occupancy against the truth it was driven with.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = Instance.load(_instance_path(args))
    areas = [(area.slug, area.name) for area in instance.profile.areas]
    try:
        scores = score.score_instance(
            instance.path,
            areas,
            last_hours=args.hours,
            min_visit_seconds=args.min_visit,
        )
        audit = score.audit_sojourn(instance.path, areas) if args.sojourn else None
    except FileNotFoundError as err:
        print(
            f"nothing to score in {instance.path}: no {err.filename}. Scoring "
            "needs an instance that lived through backfill or the real-time "
            "simulation (not --seed-db).",
            file=sys.stderr,
        )
        return 1
    if (lost := score.missing_history(instance.path)) is not None:
        print(
            f"warning: the recorder holds nothing for the last "
            f"{lost.total_seconds() / 3600:.1f} h of the truth. Its last writes "
            "were lost, so each area is scored at its last recorded state for "
            "that stretch. Rebuild the instance.",
            file=sys.stderr,
        )
    print(score.scores_json(scores) if args.json else score.format_scores(scores))
    if audit is not None:
        print()
        print(score.format_audit(audit))
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    """Drive a running instance's sensors in real time.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = Instance.load(_instance_path(args))
    if not instance.is_running():
        print(f"{instance.path} is not running; start it first", file=sys.stderr)
        return 1
    # --endless is the companion itself; a second replay beside it would
    # fight it for the same helpers.
    if not args.endless and instance.simulator_running():
        print(
            f"{instance.path} already simulates (pid {instance.meta['simulator_pid']}); "
            "restart it with --no-simulate to drive it from here, or turn "
            f"{simulate.PAUSE_SWITCH} on to pause it",
            file=sys.stderr,
        )
        return 1
    simulate.run(
        instance,
        hours=None if args.endless else args.hours,
        speed=args.speed,
        seed=args.seed,
    )
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """Print what an instance is and whether it is running.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = Instance.load(_instance_path(args))
    running = instance.is_running()
    print(f"{_colour(str(instance.path), BOLD)}")
    print(f"  state         {'running' if running else 'stopped'}")
    print(f"  url           {instance.base_url}")
    for key in ("profile", "entry_version", "days", "seed", "time_zone", "entry_id"):
        print(f"  {key:13s} {instance.meta[key]}")
    if rows := instance.meta.get("rows"):
        for table, count in rows.items():
            if count:
                print(f"  {table:13s} {count} rows")
    return 0


def cmd_profiles(args: argparse.Namespace) -> int:
    """List the available profiles.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    for name in sorted(PROFILES):
        profile = PROFILES[name]
        marker = " (default)" if name == DEFAULT_PROFILE else ""
        print(f"{_colour(name, BOLD)}{marker}")
        print(f"  {profile.description}")
        for area in profile.areas:
            channels = ", ".join(
                f"{channel}x{count}" for channel, count in area.channels.items()
            )
            print(f"    {area.name:14s} {area.purpose:12s} {channels}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Build a throwaway instance, run every check, and report.

    Args:
        args: Parsed arguments.

    Returns:
        0 if every check passed, 1 otherwise.
    """
    # Only --reuse checks an existing instance; --dir alone just says where
    # to build. A reused instance is the user's, so it is never destroyed.
    reused = args.reuse
    if reused:
        instance = Instance.load(_instance_path(args))
        if not instance.is_running():
            instance.start()
            instance.wait_for_entry()
        instance.wait_for_running()
        client = instance.client()
    else:
        instance = _build(args)
        print(f"\nstarting {instance.path} ...")
        client = instance.start()
        instance.wait_for_entry()
        instance.wait_for_running()

    print()
    results = verify.run_all(instance, client)

    failures = [result for result in results if not result.passed]
    for result in results:
        mark = _colour("PASS", GREEN) if result.passed else _colour("FAIL", RED)
        print(f"{mark}  {result.name}: {result.detail}")
        if result.notes and (not result.passed or args.verbose):
            for note in result.notes:
                if note:
                    print(f"      {_colour(note, DIM)}")

    print()
    summary = f"{len(results) - len(failures)}/{len(results)} checks passed"
    print(_colour(summary, RED if failures else GREEN))

    if args.keep or reused:
        print(f"\ninstance kept at {instance.path}")
    else:
        instance.destroy()

    return 1 if failures else 0


def cmd_shots(args: argparse.Namespace) -> int:
    """Capture the documentation screenshots from a running instance.

    Args:
        args: Parsed arguments.

    Returns:
        0 if every shot was captured, 1 otherwise.
    """
    instance = Instance.load(_instance_path(args))
    if not instance.is_running():
        print(f"starting {instance.path} ...")
        instance.start()
        instance.wait_for_entry()
        instance.wait_for_running()

    output = Path(args.output)
    print(f"capturing into {output} ...\n")
    try:
        results = screenshots.capture(instance, output, only=args.only or None)
    except screenshots.ShotError as err:
        print(f"{_colour('error', RED)}: {err}", file=sys.stderr)
        return 2

    failures = [name for name, ok, _ in results if not ok]
    for name, ok, detail in results:
        mark = _colour("OK  ", GREEN) if ok else _colour("FAIL", RED)
        print(f"{mark}  {name}: {detail}")

    print()
    summary = f"{len(results) - len(failures)}/{len(results)} captured"
    print(_colour(summary, RED if failures else GREEN))
    return 1 if failures else 0


def cmd_upgrade_base(args: argparse.Namespace) -> int:
    """Build a lived-in instance on a released version and snapshot it.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    instance = upgrade.build_base(
        _instance_path(args),
        ref=args.from_ref,
        profile_name=args.profile,
        days=args.days,
        seed=args.seed,
        time_zone=args.time_zone,
        port=args.port,
        laps=args.laps,
        force=args.force,
        log=lambda line: print(f"  {line}"),
    )
    print(f"\n{_colour('baseline ready', GREEN)} {instance.base_url}")
    print(f"  login         {DEFAULT_USERNAME} / {DEFAULT_PASSWORD}")
    print(f"  snapshot      {upgrade.snapshot_path(instance, upgrade.BASELINE)}")
    print(f"  upgrade with  scripts/harness upgrade --dir {instance.path} --to next")
    return 0


def cmd_upgrade(args: argparse.Namespace) -> int:
    """Upgrade a base instance to another ref and report what changed.

    Args:
        args: Parsed arguments.

    Returns:
        0 if there were no red flags and every check passed, 1 otherwise.
    """
    instance, report = upgrade.run_upgrade(
        _instance_path(args),
        ref=args.to,
        settle=args.settle,
        restore_first=not args.no_restore,
        log=lambda line: print(f"  {line}"),
    )
    print()
    print(report.markdown)

    # The standard checks encode the working tree's expectations (subentries,
    # the current flows), so they only mean something when the target writes
    # the same entry version the working tree does.
    target_version = upgrade.conf_version(args.to)
    run_checks = not args.no_checks and target_version == CONF_VERSION
    if not args.no_checks and not run_checks:
        print(
            f"standard checks skipped: {args.to} writes v{target_version} "
            f"entries, the checks expect v{CONF_VERSION}"
        )
    results = verify.run_all(instance, instance.client()) if run_checks else []
    failures = [result for result in results if not result.passed]
    for result in results:
        mark = _colour("PASS", GREEN) if result.passed else _colour("FAIL", RED)
        print(f"{mark}  {result.name}: {result.detail}")
        if not result.passed:
            for note in result.notes:
                if note:
                    print(f"      {_colour(note, DIM)}")

    # The on-disk checks stop the instance; bring it back up to poke at.
    if not instance.is_running():
        instance.start()
        instance.wait_for_running()

    ok = not report.flags and not failures
    print()
    print(
        _colour(
            f"{len(report.flags)} red flag(s), {len(failures)} failed check(s)",
            GREEN if ok else RED,
        )
    )
    print(f"  report        {instance.path / 'captures'}")
    print(
        f"  running at    {instance.base_url} ({DEFAULT_USERNAME} / {DEFAULT_PASSWORD})"
    )
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="scripts/harness",
        description=(
            "Build, run and check throwaway Home Assistant instances for "
            "Area Occupancy Detection."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    new = subparsers.add_parser("new", help="create an instance and start it")
    _add_target_arguments(new)
    _add_build_arguments(new)
    new.add_argument(
        "--no-start", action="store_true", help="create it but do not start"
    )
    new.add_argument(
        "--detach", action="store_true", help="leave it running in the background"
    )
    new.add_argument(
        "--seed-db",
        action="store_true",
        help=(
            "write the history straight into the integration's database (fast) "
            "instead of living it through Home Assistant (the default, minutes)"
        ),
    )
    _add_simulate_argument(new)
    new.set_defaults(func=cmd_new)

    start = subparsers.add_parser("start", help="start an existing instance")
    _add_target_arguments(start)
    start.add_argument(
        "--detach", action="store_true", help="leave it running in the background"
    )
    _add_simulate_argument(start)
    start.set_defaults(func=cmd_start)

    stop = subparsers.add_parser("stop", help="stop a running instance")
    _add_target_arguments(stop)
    stop.set_defaults(func=cmd_stop)

    destroy = subparsers.add_parser("destroy", help="stop and delete an instance")
    _add_target_arguments(destroy)
    destroy.set_defaults(func=cmd_destroy)

    sim = subparsers.add_parser(
        "simulate",
        help="drive a running instance's sensors in real time, following each "
        "area's routine",
    )
    _add_target_arguments(sim)
    sim.add_argument(
        "--hours", type=float, default=24.0, help="simulated hours (default 24)"
    )
    sim.add_argument(
        "--endless",
        action="store_true",
        help="run until stopped (what start launches alongside an instance)",
    )
    sim.add_argument(
        "--speed",
        type=_positive_float,
        default=1.0,
        help="simulated seconds per real second (default 1, real time)",
    )
    sim.add_argument("--seed", default=None, help="random seed (default: fresh)")
    sim.set_defaults(func=cmd_simulate)

    grade = subparsers.add_parser(
        "score",
        help="grade each area's occupancy against the truth the harness drove",
    )
    _add_target_arguments(grade)
    grade.add_argument(
        "--hours",
        type=_positive_float,
        default=None,
        help="score only the last N hours (default: everything covered)",
    )
    grade.add_argument(
        "--min-visit",
        type=float,
        default=0.0,
        help="leave out visits shorter than this many seconds (walks through)",
    )
    grade.add_argument(
        "--sojourn",
        action="store_true",
        help="also grade the sojourn learner's fitted model against the truth",
    )
    grade.add_argument("--json", action="store_true", help="print JSON")
    grade.set_defaults(func=cmd_score)

    snap = subparsers.add_parser(
        "snapshot",
        help="save an instance's lived history to instances/snapshots/ "
        "(stops it for the copy, then starts it again)",
    )
    _add_target_arguments(snap)
    snap.add_argument(
        "--label", default=None, help="the snapshot's name (default: the instance's)"
    )
    snap.set_defaults(func=cmd_snapshot)

    snaps = subparsers.add_parser("snapshots", help="list the saved snapshots")
    snaps.set_defaults(func=cmd_snapshots)

    restore = subparsers.add_parser(
        "restore",
        help="restore a snapshot, backfill the time since it last lived, and start it",
    )
    restore.add_argument("snapshot", help="snapshot label, or path to its archive")
    _add_target_arguments(restore)
    restore.add_argument(
        "--force", action="store_true", help="replace an existing instance"
    )
    restore.add_argument(
        "--port",
        type=int,
        default=None,
        help="port to listen on (default: the snapshot's, or a free one if taken)",
    )
    restore.add_argument(
        "--no-catch-up",
        action="store_true",
        help="start from the snapshot as it was, without backfilling the gap",
    )
    restore.add_argument(
        "--no-start", action="store_true", help="restore it but do not start"
    )
    restore.add_argument(
        "--detach", action="store_true", help="leave it running in the background"
    )
    _add_simulate_argument(restore)
    restore.set_defaults(func=cmd_restore)

    info = subparsers.add_parser("info", help="describe an instance")
    _add_target_arguments(info)
    info.set_defaults(func=cmd_info)

    profiles = subparsers.add_parser("profiles", help="list the available profiles")
    profiles.set_defaults(func=cmd_profiles)

    check = subparsers.add_parser(
        "verify", help="build an instance, run every check, and destroy it"
    )
    _add_target_arguments(check)
    _add_build_arguments(check)
    check.add_argument(
        "--reuse", action="store_true", help="check an existing instance instead"
    )
    check.add_argument(
        "--keep", action="store_true", help="do not destroy it afterwards"
    )
    check.add_argument(
        "--verbose", action="store_true", help="show the detail of passing checks too"
    )
    check.set_defaults(func=cmd_verify)

    shots = subparsers.add_parser(
        "shots", help="capture the documentation screenshots from an instance"
    )
    _add_target_arguments(shots)
    shots.add_argument(
        "--output",
        default=str(screenshots.DEFAULT_OUTPUT),
        help=f"where to write the PNGs (default: {screenshots.DEFAULT_OUTPUT})",
    )
    shots.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="capture only these shots by name",
    )
    shots.set_defaults(func=cmd_shots)

    base = subparsers.add_parser(
        "upgrade-base",
        help="build a lived-in instance on a released version, for upgrade testing",
    )
    _add_target_arguments(base)
    base.set_defaults(name="upgrade")
    base.add_argument(
        "--from",
        dest="from_ref",
        required=True,
        help="git ref whose integration code to run, e.g. a release tag",
    )
    base.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        choices=sorted(PROFILES),
        help=f"which profile to build (default: {DEFAULT_PROFILE})",
    )
    base.add_argument(
        "--days", type=int, default=14, help="days of recorder history (default: 14)"
    )
    base.add_argument(
        "--seed", type=int, default=1234, help="history seed (default: 1234)"
    )
    base.add_argument("--time-zone", default="Europe/London", help="instance time zone")
    base.add_argument("--port", type=int, default=0, help="port, 0 picks a free one")
    base.add_argument(
        "--laps", type=int, default=2, help="live walks through the house (default: 2)"
    )
    base.add_argument(
        "--force", action="store_true", help="replace an existing instance"
    )
    base.set_defaults(func=cmd_upgrade_base)

    up = subparsers.add_parser(
        "upgrade",
        help="upgrade an upgrade-base instance to another ref and diff it",
    )
    _add_target_arguments(up)
    up.set_defaults(name="upgrade")
    up.add_argument(
        "--to",
        required=True,
        help="git ref to upgrade to, or 'working' for the working tree",
    )
    up.add_argument(
        "--settle",
        type=float,
        default=60.0,
        help="seconds to run before capturing (default: 60)",
    )
    up.add_argument(
        "--no-restore",
        action="store_true",
        help="upgrade the instance as it is instead of restoring the baseline first",
    )
    up.add_argument(
        "--no-checks", action="store_true", help="skip the standard verify checks"
    )
    up.set_defaults(func=cmd_upgrade)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Argument list, defaulting to ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except InstanceError as err:
        print(f"{_colour('error', RED)}: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
