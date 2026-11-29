"""Shadow-mode showering decay stretch (#676).

A motion sensor can't see someone in the shower. With motion gone, humidity
(weight 0.1) can't hold the room, so it clears 10 to 13 minutes after the
last motion while the shower is still running.

The candidate fix: while Showering (or Bathing) is detected and the area's
humidity is not falling, the room decays on a longer half-life. When
humidity drops ``HUMIDITY_DROP`` points below its peak, that is the
shower stopping or the door or fan opening, and the stretch ends. There is
no reliable exit signal in a bathroom: neighbouring motion fires during
showers in homes with more than one person, and a room with no extraction
stays saturated after the person has gone. So a stretch costs time after a
quiet exit, and this measures how much before anything changes.

An episode opens while the room's ground-truth sensors are quiet, it is
still occupied, Showering is detected and humidity is not falling; it
counts from when the sensors went quiet (Showering is often detected a few
seconds after the last motion). A
stretched room clears at a time proportional to its half-life, so each
candidate stretch in ``STRETCHES`` clears at ``live x stretch``, or when
humidity falls if that is sooner (never before the live clear). Episodes the live model rode through (it never cleared and the
sensors fired again) aren't counted. The rest end:

* **resumed**: the room's sensors fire again within ``EPISODE_MAX_SECONDS``.
  The person was still there. If today's model had already cleared the
  room, that was a false vacancy; a stretch *avoided* it if it would still
  have been holding.
* **ended**: no resume. The person left, and any time a stretch held the
  room past today's clear is *extra occupancy*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, cast

from ..time_utils import ensure_utc_datetime, to_local

# Candidate half-life multipliers, scored side by side.
STRETCHES: tuple[float, ...] = (1.5, 2.0)
# Points below the peak at which humidity counts as falling.
HUMIDITY_DROP = 1.5
# A resume later than this is a new visit, not the same shower.
EPISODE_MAX_SECONDS = 1080.0
# Days of counters kept, and how many of the latest are pooled.
HISTORY_DAYS = 45
WINDOW_DAYS = 30


def _key(stretch: float) -> str:
    return f"x{stretch:g}"


def _counter_names() -> tuple[str, ...]:
    names = ["episodes", "resumed", "ended", "live_missed"]
    for stretch in STRETCHES:
        key = _key(stretch)
        names += [f"{key}_avoided", f"{key}_extra_seconds", f"{key}_extra_episodes"]
    return tuple(names)


_COUNTERS = _counter_names()


@dataclass
class ShowerEpisode:
    """One open episode: the room went quiet mid-shower at ``start``."""

    start: datetime
    live_cleared: float | None = None
    humidity_fell: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return {
            "start": self.start.isoformat(),
            "live_cleared": self.live_cleared,
            "humidity_fell": self.humidity_fell,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShowerEpisode:
        """Restore; raises on malformed data."""
        cleared = data.get("live_cleared")
        fell = data.get("humidity_fell")
        return cls(
            start=ensure_utc_datetime(datetime.fromisoformat(data["start"])),
            live_cleared=None if cleared is None else float(cleared),
            humidity_fell=None if fell is None else float(fell),
        )

    def stretched_clear(self, stretch: float) -> float | None:
        """Seconds after ``start`` a room stretched by ``stretch`` clears."""
        live = self.live_cleared
        if live is None:
            return None
        clear = live * stretch
        if self.humidity_fell is not None:
            clear = min(clear, max(self.humidity_fell, live))
        return clear


@dataclass
class ShowerState:
    """One area's shower shadow (persisted)."""

    present: bool | None = None
    # When the ground-truth sensors last went quiet (None while active).
    quiet_since: datetime | None = None
    # Highest humidity seen while showering (None outside a shower).
    peak: float | None = None
    episode: ShowerEpisode | None = None
    days: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "present": self.present,
            "quiet_since": self.quiet_since.isoformat() if self.quiet_since else None,
            "peak": self.peak,
            "episode": self.episode.to_dict() if self.episode else None,
            "days": {day: dict(c) for day, c in self.days.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShowerState:
        """Restore from storage; malformed payloads fall back to empty."""
        try:
            present = data.get("present")
            peak = data.get("peak")
            quiet = data.get("quiet_since")
            episode = data.get("episode")
            return cls(
                present=None if present is None else bool(present),
                quiet_since=(
                    ensure_utc_datetime(datetime.fromisoformat(quiet))
                    if quiet
                    else None
                ),
                peak=None if peak is None else float(peak),
                episode=ShowerEpisode.from_dict(episode) if episode else None,
                days=_restore_days(data.get("days")),
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return cls()


def _restore_days(raw: object) -> dict[str, dict[str, float]]:
    """Restore the per-day counters; raises on a malformed payload."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError("days must be a mapping")
    days: dict[str, dict[str, float]] = {}
    for day, counters in cast("dict[object, object]", raw).items():
        if not isinstance(counters, dict):
            raise TypeError("each day's counters must be a mapping")
        values = cast("dict[str, object]", counters)
        days[str(day)] = {
            k: float(cast("float", values.get(k, 0.0))) for k in _COUNTERS
        }
    return days


class ShowerShadow:
    """Scores showering decay stretches against today's decay for one area."""

    def __init__(self, state: ShowerState | None = None) -> None:
        """Initialize from persisted state (or empty)."""
        self.state: ShowerState = state or ShowerState()

    def observe(
        self,
        now: datetime,
        *,
        present: bool,
        occupied: bool,
        showering: bool,
        humidity: float | None,
    ) -> None:
        """Record one tick.

        Args:
            now: The tick time.
            present: Whether any of the room's ground-truth sensors is active.
            occupied: Today's published decision for the room.
            showering: Whether Showering or Bathing is detected now.
            humidity: The area's highest humidity reading now, if any.
        """
        now = ensure_utc_datetime(now)
        state = self.state
        was_present = state.present
        state.present = present
        if present:
            state.quiet_since = None
        elif was_present is True or (state.quiet_since and state.quiet_since > now):
            state.quiet_since = now
        if humidity is not None and (showering or state.episode is not None):
            state.peak = humidity if state.peak is None else max(state.peak, humidity)
        elif state.episode is None:
            state.peak = None
        falling = (
            humidity is not None
            and state.peak is not None
            and humidity <= state.peak - HUMIDITY_DROP
        )
        episode = state.episode
        if episode is not None:
            elapsed = max((now - episode.start).total_seconds(), 0.0)
            if falling and episode.humidity_fell is None:
                episode.humidity_fell = elapsed
            if present and elapsed < EPISODE_MAX_SECONDS:
                self._close(episode, "resumed", elapsed)
            elif elapsed >= EPISODE_MAX_SECONDS:
                # Also a return after the window (no tick closed it first,
                # e.g. across a restart): a new visit, not the same shower.
                self._close(episode, "ended", elapsed)
            elif episode.live_cleared is None and not occupied:
                episode.live_cleared = elapsed
        if (
            state.episode is None
            and state.quiet_since is not None
            and occupied
            and showering
            and humidity is not None
            and not falling
        ):
            state.episode = ShowerEpisode(start=state.quiet_since)
            # Only one episode per quiet spell.
            state.quiet_since = None

    def _close(self, episode: ShowerEpisode, outcome: str, elapsed: float) -> None:
        """Score a finished episode into its day's counters."""
        if episode.live_cleared is None and outcome == "resumed":
            # The live model rode through the gap: nothing to compare.
            self.state.episode = None
            return
        day = to_local(episode.start).date().isoformat()
        counters = self.state.days.setdefault(day, dict.fromkeys(_COUNTERS, 0.0))
        counters["episodes"] += 1
        counters[outcome] += 1
        live = episode.live_cleared
        if live is not None:
            if outcome == "resumed":
                counters["live_missed"] += 1
            for stretch in STRETCHES:
                key = _key(stretch)
                clear = episode.stretched_clear(stretch)
                if clear is None:
                    continue
                if outcome == "resumed":
                    if clear >= elapsed:
                        counters[f"{key}_avoided"] += 1
                elif clear > live:
                    counters[f"{key}_extra_episodes"] += 1
                    counters[f"{key}_extra_seconds"] += clear - live
        self.state.episode = None
        if not self.state.present:
            self.state.peak = None
        for old in sorted(self.state.days)[:-HISTORY_DAYS]:
            del self.state.days[old]

    def summary(self) -> dict[str, Any] | None:
        """Outcomes pooled over the latest days (diagnostics)."""
        days = sorted(self.state.days)[-WINDOW_DAYS:]
        if not days:
            return None
        total: dict[str, float] = dict.fromkeys(_COUNTERS, 0.0)
        for day in days:
            for name in _COUNTERS:
                total[name] += self.state.days[day].get(name, 0.0)
        stretches: dict[str, Any] = {}
        for stretch in STRETCHES:
            key = _key(stretch)
            ended = total["ended"]
            stretches[key] = {
                "false_vacancies_avoided": int(total[f"{key}_avoided"]),
                "extra_occupancy_minutes": round(total[f"{key}_extra_seconds"] / 60, 1),
                "mean_extra_minutes_per_exit": (
                    round(total[f"{key}_extra_seconds"] / 60 / ended, 1)
                    if ended
                    else None
                ),
            }
        return {
            "shadow_mode": True,
            "days": len(days),
            "episodes": int(total["episodes"]),
            "resumed": int(total["resumed"]),
            "ended": int(total["ended"]),
            # Showers where today's model cleared the room with someone in it.
            "false_vacancies_live": int(total["live_missed"]),
            "stretches": stretches,
            "open_episode": self.state.episode is not None,
        }
