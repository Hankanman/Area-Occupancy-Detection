"""Area Occupancy Detection's own commands: verify, shots and upgrade testing."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from harness import cli
from harness.instance import DEFAULT_PASSWORD, DEFAULT_USERNAME, Instance
from harness.profiles import DEFAULT_PROFILE, PROFILES

from custom_components.area_occupancy.const import CONF_VERSION

from . import screenshots, upgrade, verify


def cmd_verify(args: argparse.Namespace) -> int:
    """Build a throwaway instance, run every check, and report.

    Returns:
        0 if every check passed, 1 otherwise.
    """
    # Only --reuse checks an existing instance; --dir alone just says where
    # to build. A reused instance is the user's, so it is never destroyed.
    reused = args.reuse
    if reused:
        instance = Instance.load(cli.instance_path(args))
        cli.ensure_running(instance)
    else:
        if args.integrations is None:
            args.integrations = ["aod"]
        # The checks read the history from the integration's database, and
        # seeding it is seconds where living it is minutes.
        args.seed_db = True
        instance = cli.build(args, args.available)
        print(f"\nstarting {instance.path} ...")
        instance.start()
        instance.wait_until_ready()
        instance.wait_for_running()
    client = instance.client()

    print()
    results = verify.run_all(instance, client)
    failures = cli.run_checks(results, verbose=args.verbose)

    print()
    summary = f"{len(results) - len(failures)}/{len(results)} checks passed"
    print(cli.colour(summary, cli.RED if failures else cli.GREEN))

    if args.keep or reused:
        print(f"\ninstance kept at {instance.path}")
    else:
        instance.destroy()

    return 1 if failures else 0


def cmd_shots(args: argparse.Namespace) -> int:
    """Capture the documentation screenshots from a running instance.

    Returns:
        0 if every shot was captured, 1 otherwise.
    """
    instance = Instance.load(cli.instance_path(args))
    cli.ensure_running(instance)

    output = Path(args.output)
    print(f"capturing into {output} ...\n")
    try:
        results = screenshots.capture(instance, output, only=args.only or None)
    except screenshots.ShotError as err:
        print(f"{cli.colour('error', cli.RED)}: {err}")
        return 2

    failures = [name for name, ok, _ in results if not ok]
    for name, ok, detail in results:
        mark = cli.colour("OK  ", cli.GREEN) if ok else cli.colour("FAIL", cli.RED)
        print(f"{mark}  {name}: {detail}")

    print()
    summary = f"{len(results) - len(failures)}/{len(results)} captured"
    print(cli.colour(summary, cli.RED if failures else cli.GREEN))
    return 1 if failures else 0


def cmd_upgrade_base(args: argparse.Namespace) -> int:
    """Build a lived-in instance on a released version and snapshot it."""
    instance = upgrade.build_base(
        cli.instance_path(args),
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
    print(f"\n{cli.colour('baseline ready', cli.GREEN)} {instance.base_url}")
    print(f"  login         {DEFAULT_USERNAME} / {DEFAULT_PASSWORD}")
    print(f"  snapshot      {upgrade.snapshot_path(instance, upgrade.BASELINE)}")
    print(f"  upgrade with  {cli.PROG} upgrade --dir {instance.path} --to next")
    return 0


def cmd_upgrade(args: argparse.Namespace) -> int:
    """Upgrade a base instance to another ref and report what changed.

    Returns:
        0 if there were no red flags and every check passed, 1 otherwise.
    """
    instance, report = upgrade.run_upgrade(
        cli.instance_path(args),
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
    failures = cli.run_checks(results, verbose=False)

    # The on-disk checks stop the instance; bring it back up to poke at.
    if not instance.is_running():
        instance.start()
        instance.wait_for_running()

    ok = not report.flags and not failures
    print()
    print(
        cli.colour(
            f"{len(report.flags)} red flag(s), {len(failures)} failed check(s)",
            cli.GREEN if ok else cli.RED,
        )
    )
    print(f"  report        {instance.path / 'captures'}")
    print(
        f"  running at    {instance.base_url} ({DEFAULT_USERNAME} / {DEFAULT_PASSWORD})"
    )
    return 0 if ok else 1


def add(subparsers: Any, available: dict[str, Any]) -> None:
    """Add the commands to the harness's command line."""
    check = subparsers.add_parser(
        "verify", help="[aod] build an instance, run every check, and destroy it"
    )
    cli.add_target_arguments(check)
    cli.add_build_arguments(check, available)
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
        "shots", help="[aod] capture the documentation screenshots from an instance"
    )
    cli.add_target_arguments(shots)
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
        help="[aod] build a lived-in instance on a released version, for upgrade testing",
    )
    cli.add_target_arguments(base)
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
        help="[aod] upgrade an upgrade-base instance to another ref and diff it",
    )
    cli.add_target_arguments(up)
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
