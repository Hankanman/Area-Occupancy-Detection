"""Backfill: live an instance's past through Home Assistant on a fast clock.

A seeded database only gives the integration inputs; everything it works
out live -- accuracy, the shadow learners, health, its long-term
statistics -- would start empty. Backfill instead boots the instance's own
Home Assistant (its configuration, recorder and integration) on a clock set
``days`` in the past, switches the mock sensors' helpers through Home
Assistant's own services as the profile's routine says (the same plan
``simulate`` replays live), and moves the clock from one due timer to the
next. Every number the instance then holds came from the integration's real
code reacting to those helpers. When the clock reaches the present, Home
Assistant stops cleanly and saves everything; the instance then starts
normally on top of it.

The clock is freezegun with ``tick=True``, which moves wall time and the
monotonic clock (so the event loop's timers) together. Interval timers
faster than ``_HOUSEKEEPING_SECONDS`` (the recorder's commit) are not
stopped at one by one; they run whenever the clock passes them.

Runs in its own process (``python -m harness.backfill <dir> <days>``) because
bootstrap takes over logging, threads and the clock.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any

import freezegun
import yaml

#: Interval timers at least this fast are housekeeping, not stops.
_HOUSEKEEPING_SECONDS = 5.0

#: Seconds of real time between progress lines.
_REPORT_EVERY = 15.0

#: Simulated time between waits for the recorder to write everything
#: queued. The clock runs far faster than the recorder can write, so
#: without them its queue grows for the whole backfill, and Home
#: Assistant's stop gives up on the final write with days of rows (and the
#: integration's long-term statistics behind them) still queued. How much
#: was lost depended on how busy the machine was, so two builds of one
#: history scored differently. Waiting at fixed simulated times keeps every
#: build's writes complete.
DRAIN_EVERY = timedelta(hours=6)

#: Real seconds a drain may take before the backfill gives up on the
#: recorder. A healthy one catches up on six simulated hours in seconds.
DRAIN_TIMEOUT_SECONDS = 600.0

#: Real seconds between checks of that deadline while waiting.
_DRAIN_POLL_SECONDS = 0.5

#: The recorder's commit interval while backfilling. The instance commits
#: every second so live changes show at once; over a backfill that is a
#: commit at nearly every clock stop, and committing is much of the
#: database's cost. Batching changes when rows are written, not what.
BACKFILL_COMMIT_INTERVAL = 30


@contextmanager
def _batched_commits(config_dir: Path) -> Iterator[None]:
    """Run with a longer recorder commit interval, restoring the file after."""
    path = config_dir / "configuration.yaml"
    original = path.read_text(encoding="utf-8")
    config = yaml.safe_load(original)
    config.setdefault("recorder", {})["commit_interval"] = BACKFILL_COMMIT_INTERVAL
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    try:
        yield
    finally:
        path.write_text(original, encoding="utf-8")


def _use_instance_code(config_dir: Path) -> None:
    """Load integrations from the instance, as its own Home Assistant would.

    This process imported the repo's ``custom_components`` package (the
    harness reads the integration's constants), and it is a regular
    package, so Home Assistant's loader would only look in the repo's
    copy: the harness's mock devices, which live in the instance's
    ``custom_components``, would never load, and an instance running
    another release (``harness upgrade-base``) would silently run the
    working tree instead. So the instance's directory goes first on the
    package's path, and the integration the harness imported is dropped,
    for Home Assistant to import afresh from there. The harness has
    planned everything it needs by now.

    Args:
        config_dir: The instance directory.
    """
    import custom_components  # noqa: PLC0415

    instance_code = str((config_dir / "custom_components").absolute())
    if instance_code not in custom_components.__path__:
        custom_components.__path__.insert(0, instance_code)
    for name in [m for m in sys.modules if m.startswith("custom_components.")]:
        del sys.modules[name]


def _patch_freezegun() -> None:
    """Apply Home Assistant's freezegun adjustments, as its test plugin does."""
    from pytest_homeassistant import patch_time  # noqa: PLC0415

    api: Any = freezegun.api
    api.FakeDate = patch_time.HAFakeDate
    api.datetime_to_fakedatetime = patch_time.ha_datetime_to_fakedatetime
    api.FakeDatetime = patch_time.HAFakeDatetime
    api._get_module_attributes = patch_time.ha_get_module_attributes  # noqa: SLF001
    api._get_module_attributes_hash = patch_time.ha_get_module_attributes_hash  # noqa: SLF001
    api._should_use_real_time = patch_time.ha_should_use_real_time  # noqa: SLF001
    api.get_current_time = patch_time.ha_get_current_time
    sqlite3.register_adapter(patch_time.HAFakeDatetime, lambda v: v.isoformat(" "))


def _real_seconds() -> float:
    """A stopwatch that the frozen clock doesn't stop."""
    return freezegun.api.real_monotonic()


def _is_housekeeping(handle: asyncio.TimerHandle) -> bool:
    """Whether a timer is a fast interval not worth stopping the clock for."""
    owner = getattr(handle._callback, "__self__", None)  # noqa: SLF001
    seconds = getattr(owner, "seconds", None)
    return (
        type(owner).__name__ == "_TrackTimeInterval"
        and isinstance(seconds, int | float)
        and seconds < _HOUSEKEEPING_SECONDS
    )


def next_stop(loop: asyncio.AbstractEventLoop) -> float | None:
    """Seconds until the next timer worth stopping at, if any."""
    scheduled: list[asyncio.TimerHandle] = loop._scheduled  # type: ignore[attr-defined]  # noqa: SLF001
    due = [
        handle.when()
        for handle in scheduled
        if not handle.cancelled() and not _is_housekeeping(handle)
    ]
    if not due:
        return None
    return max(min(due) - loop.time(), 0.0)


async def _settle(hass: Any) -> None:
    """Let due timers run and the work they start finish."""
    for _ in range(3):
        await asyncio.sleep(0)
    await hass.async_block_till_done()


async def _advance_to(hass: Any, frozen: Any, target: datetime) -> int:
    """Move the clock to ``target``, stopping at every timer due on the way.

    Returns:
        How many stops it took.
    """
    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    loop = asyncio.get_running_loop()
    stops = 0
    while (now := dt_util.utcnow()) < target:
        delay = next_stop(loop)
        step = target
        if delay is not None:
            # At least a millisecond on, so a timer due "now" can't stall it.
            step = min(target, now + timedelta(seconds=max(delay, 0.001)))
        frozen.move_to(step)
        stops += 1
        await _settle(hass)
    return stops


async def _drain_recorder(hass: Any, frozen: Any) -> None:
    """Wait until the recorder has written everything queued so far.

    Simulated time stands still meanwhile: the wait runs under a clock
    that doesn't tick, so no timer comes due during it, and the replay
    clock is then put back to the moment it began, which is safe because
    nothing ran in between. However long the wait takes, every later
    helper change lands at its planned time.

    The wait is bounded in real time (``DRAIN_TIMEOUT_SECONDS``): a
    recorder thread that died with work queued would otherwise never
    answer, and the backfill would never reach Home Assistant's stop.

    Args:
        hass: Home Assistant.
        frozen: The replay's ticking clock.

    Raises:
        RuntimeError: The recorder didn't catch up in time.
    """
    from homeassistant.components.recorder import get_instance  # noqa: PLC0415
    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    loop = asyncio.get_running_loop()
    at = dt_util.utcnow()
    with freezegun.freeze_time(at):
        wait = asyncio.ensure_future(get_instance(hass).async_block_till_done())
        deadline = _real_seconds() + DRAIN_TIMEOUT_SECONDS
        # The event loop's own timeouts run on the stopped clock, so the
        # deadline is checked against real time, waking every so often.
        while not wait.done():
            if _real_seconds() > deadline:
                wait.cancel()
                raise RuntimeError(
                    "the recorder did not catch up within "
                    f"{DRAIN_TIMEOUT_SECONDS:.0f}s; it may have stopped"
                )
            _ = await asyncio.wait(
                {wait, loop.run_in_executor(None, time.sleep, _DRAIN_POLL_SECONDS)},
                return_when=asyncio.FIRST_COMPLETED,
            )
        wait.result()
    frozen.move_to(at)


async def _apply(hass: Any, knob: str, state: str) -> None:
    """Move one helper through Home Assistant's own service."""
    domain = knob.split(".", 1)[0]
    if domain == "input_boolean":
        service = "turn_on" if state == "on" else "turn_off"
        data: dict[str, Any] = {}
    elif domain == "input_select":
        service, data = "select_option", {"option": state}
    elif domain == "input_button":
        service, data = "press", {}
    else:
        service, data = "set_value", {"value": float(state)}
    await hass.services.async_call(
        domain, service, {"entity_id": knob, **data}, blocking=True
    )


async def replay(
    config_dir: Path,
    *,
    days: float,
    seed: str,
    log: Callable[[str], None] = print,
    since: datetime | None = None,
    until: datetime | None = None,
) -> dict[str, int]:
    """Live up to now through the instance's own Home Assistant.

    Args:
        config_dir: The instance directory, not running.
        days: How far back to begin, unless ``since`` is given.
        seed: Seed for the routine's plan.
        log: Where progress lines go.
        since: Begin here instead: where a restored snapshot's house last
            lived, so only the gap since is filled.
        until: End here instead of now. Only for throwaway copies: a time
            ahead of now leaves the instance's history in the future
            (profiling a late-history day on a restored copy).

    Returns:
        Counts for the report: helper changes and clock stops.
    """
    from homeassistant import bootstrap  # noqa: PLC0415
    from homeassistant.runner import RuntimeConfig  # noqa: PLC0415
    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    from . import simulate  # noqa: PLC0415
    from .instance import Instance  # noqa: PLC0415
    from .score import TRUTH_FILE, TruthLog  # noqa: PLC0415

    instance = Instance.load(config_dir)
    end = (until or dt_util.utcnow()).replace(microsecond=0)
    start = since if since is not None else end - timedelta(days=days)
    if end <= start:
        raise ValueError(
            f"nothing to backfill: the window ends ({end.isoformat()}) "
            f"at or before it starts ({start.isoformat()})"
        )
    hours = (end - start).total_seconds() / 3600
    # What really happened, for ``harness score``: afresh for a new past,
    # added to when catching a restored snapshot up.
    truth = TruthLog(config_dir / TRUTH_FILE, reset=since is None)
    changes = [
        change
        for change in simulate.plan(
            instance.profile,
            start=start,
            hours=hours,
            time_zone=str(instance.meta["time_zone"]),
            seed=seed,
            truth=truth,
        )
        if change.knob
    ]
    log(
        f"backfill: {hours / 24:.2f} days from {dt_util.as_local(start):%a %d %b %H:%M},"
        f" {len(changes)} sensor changes"
    )

    wall = _real_seconds()
    stops = 0
    _use_instance_code(config_dir)
    with (
        _batched_commits(config_dir),
        freezegun.freeze_time(start, tick=True) as frozen,
    ):
        hass = await bootstrap.async_setup_hass(
            RuntimeConfig(config_dir=str(config_dir), skip_pip=True)
        )
        if hass is None:
            raise RuntimeError("Home Assistant failed to set up for the backfill")
        # Shut down whatever happens from here, so a failure part-way still
        # runs Home Assistant's stop and final writes; the error carries on.
        try:
            await hass.async_start()
            # The instance logs the integration at debug for live work; over
            # a month that is gigabytes and most of the time. Warnings only
            # here, without touching the instance's own configuration.
            await hass.services.async_call(
                "logger",
                "set_level",
                {"custom_components.area_occupancy": "warning"},
                blocking=True,
            )
            await _settle(hass)

            reported = _real_seconds()
            next_drain = start + DRAIN_EVERY
            for index, change in enumerate(changes):
                stops += await _advance_to(hass, frozen, change.at)
                if change.at >= next_drain:
                    await _drain_recorder(hass, frozen)
                    next_drain = change.at + DRAIN_EVERY
                await _apply(hass, change.knob, change.state)
                if _real_seconds() - reported >= _REPORT_EVERY:
                    reported = _real_seconds()
                    done = (change.at - start) / (end - start)
                    log(
                        f"  {done:5.1%}  {dt_util.as_local(change.at):%a %d %b %H:%M}"
                        f"  {index + 1}/{len(changes)} changes"
                        f"  {_real_seconds() - wall:.0f}s"
                    )
            # Catch up to the real present, which moved on while this ran
            # (not when told where to end).
            while until is None and (
                (now := freezegun.api.real_datetime.now(dt_util.UTC)) > dt_util.utcnow()
            ):
                stops += await _advance_to(hass, frozen, now)
            if until is not None:
                stops += await _advance_to(hass, frozen, end)
            # Everything written before the stop, whose final write has a
            # time limit.
            await _drain_recorder(hass, frozen)
        finally:
            await hass.async_stop()
    log(f"backfill: done in {_real_seconds() - wall:.0f}s ({stops} clock stops)")
    return {"changes": len(changes), "stops": stops}


def run(
    config_dir: Path,
    *,
    days: float,
    seed: str,
    since: datetime | None = None,
    until: datetime | None = None,
) -> None:
    """Backfill an instance in a separate process.

    ``since`` begins there instead of ``days`` ago (catching a restored
    snapshot up to now). ``until`` ends there instead of now (``days``
    before it), so builds given the same one are paired.

    Progress lines reach the terminal. Everything the process writes to
    stderr -- Home Assistant's console output and any traceback, including
    one from before Home Assistant's own logging starts -- goes to
    ``backfill.log`` in the instance directory, beside its
    ``home-assistant.log``.

    On Ctrl-C the process gets the same interrupt and stops Home Assistant
    cleanly; it is given ``_SHUTDOWN_GRACE`` seconds to, and only then
    terminated. Whatever happens, the instance's ``configuration.yaml`` is
    left as it was: if the process didn't get to restore it, this does.

    Raises:
        RuntimeError: If the backfill process fails, quoting the end of
            ``backfill.log``.
    """
    config_file = config_dir / "configuration.yaml"
    original_config = (
        config_file.read_text(encoding="utf-8") if config_file.exists() else None
    )
    stderr_log = config_dir / "backfill.log"
    try:
        with stderr_log.open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "harness.backfill",
                    str(config_dir),
                    str(days),
                    "--seed",
                    seed,
                    *(["--since", since.isoformat()] if since is not None else []),
                    *(["--until", until.isoformat()] if until is not None else []),
                ],
                stderr=stderr,
            )
            try:
                returncode = process.wait()
            except KeyboardInterrupt:
                _stop_child(process)
                raise
    finally:
        if (
            original_config is not None
            and config_file.read_text(encoding="utf-8") != original_config
        ):
            config_file.write_text(original_config, encoding="utf-8")
    if returncode != 0:
        tail = stderr_log.read_text(encoding="utf-8").splitlines()[-15:]
        raise RuntimeError(
            f"backfill failed (exit {returncode}); see {stderr_log} "
            f"and {config_dir / 'home-assistant.log'}\n" + "\n".join(tail)
        )


#: Seconds a backfill process gets to stop Home Assistant after Ctrl-C.
_SHUTDOWN_GRACE = 60.0


def _stop_child(process: subprocess.Popen[bytes]) -> None:
    """Let an interrupted backfill finish shutting down, then make sure.

    A second Ctrl-C during the grace period ends it at once.
    """
    try:
        process.wait(timeout=_SHUTDOWN_GRACE)
    except subprocess.TimeoutExpired, KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired, KeyboardInterrupt:
            # Reaped before returning, so the caller restores the
            # configuration only once nothing can rewrite it.
            process.kill()
            process.wait()


def aware_time(text: str) -> datetime:
    """An argparse type: an ISO time with a UTC offset.

    Raises:
        argparse.ArgumentTypeError: If it isn't one, or has no offset (a
            naive time can't be placed against the instance's clock).
    """
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an ISO time") from None
    if value.tzinfo is None or value.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            f"{text!r} has no UTC offset; add one, e.g. +00:00"
        )
    return value


def main(argv: list[str] | None = None) -> int:
    """Entry point for the backfill process."""
    parser = argparse.ArgumentParser(prog="python -m harness.backfill")
    parser.add_argument("config_dir", type=Path)
    parser.add_argument("days", type=float)
    parser.add_argument("--seed", default="backfill")
    parser.add_argument(
        "--since",
        type=aware_time,
        default=None,
        help="begin here (ISO time with offset) instead of DAYS ago",
    )
    parser.add_argument(
        "--until",
        type=aware_time,
        default=None,
        help="end here instead of now; ahead of now only on a throwaway copy",
    )
    args = parser.parse_args(argv)
    _patch_freezegun()

    def log(line: str) -> None:
        print(line, flush=True)

    asyncio.run(
        replay(
            args.config_dir,
            days=args.days,
            seed=args.seed,
            log=log,
            since=args.since,
            until=args.until,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
