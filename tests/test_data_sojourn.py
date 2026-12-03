"""Tests for the sojourn learner: silences as "everyone left" vs "someone is still"."""

from datetime import UTC, datetime, timedelta

import pytest

from custom_components.area_occupancy.const import MAX_TICK_GAP_SECONDS
from custom_components.area_occupancy.data.sojourn import (
    SOJOURN_BIN_EDGES,
    SOJOURN_BLEND_PRIOR,
    SOJOURN_EPISODE_MAX_SECONDS,
    SOJOURN_EPISODES_KEPT,
    SOJOURN_INITIAL_DEPARTURE,
    SOJOURN_LOOKBACK_SECONDS,
    SOJOURN_MIN_CONTEXT_WEIGHT,
    SOJOURN_SIGNAL_AFTER_SECONDS,
    SojournEpisode,
    SojournLearner,
    SojournState,
    fit_two_cause,
    sojourn_context,
)
from homeassistant.util import dt as dt_util

T0 = datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)
HALF_LIFE = 600.0
# Under MAX_TICK_GAP_SECONDS, or the learner treats the span as downtime.
TICK = 10.0


def _tick(learner: SojournLearner, seconds: float, **kwargs: object) -> None:
    """One observe call at T0 + ``seconds``; kwargs override the quiet defaults."""
    learner.observe(
        T0 + timedelta(seconds=seconds),
        room_held=bool(kwargs.get("room_held", True)),
        present=bool(kwargs.get("present", False)),
        doors_open=bool(kwargs.get("doors_open", False)),
        neighbours=dict(kwargs.get("neighbours", {"Hall": False})),  # type: ignore[call-overload]
        half_life_seconds=HALF_LIFE,
        context=str(kwargs.get("context", "")),
        eligible=bool(kwargs.get("eligible", False)),
    )


def _run(
    learner: SojournLearner,
    start: float,
    end: float,
    at: dict[float, dict[str, object]] | None = None,
    **base: object,
) -> None:
    """Tick every TICK seconds from ``start`` to ``end``.

    ``at`` overrides the kwargs from that second onwards (each entry until
    the next), so ``{0: {"present": True}, 30: {}}`` is "present until 30".
    """
    changes = sorted((at or {}).items())
    current = dict(base)
    t = start
    while t <= end + 1e-9:
        for when, kwargs in changes:
            if when <= t:
                current = {**base, **kwargs}
        _tick(learner, t, **current)
        t += TICK


def _silence(
    learner: SojournLearner,
    *,
    silence: float,
    resume: bool = True,
    before: dict[float, dict[str, object]] | None = None,
) -> None:
    """Someone present for a minute, then ``silence`` seconds of quiet.

    ``before`` adds overrides at times relative to the silence's start
    (negative = before it). Ends with the room resuming unless ``resume``
    is False.
    """
    at: dict[float, dict[str, object]] = {-60.0: {"present": True}, 0.0: {}}
    for when, kwargs in (before or {}).items():
        at[when] = {"present": when < 0, **kwargs}
    _run(learner, -60.0, silence - TICK, at=at)
    if resume:
        _tick(learner, silence, present=True)


def _episode(
    silence: float,
    *,
    signal: bool = False,
    outcome: str = "resumed",
    context: str = "",
    start: datetime = T0,
) -> SojournEpisode:
    return SojournEpisode(
        start=start,
        silence_seconds=silence,
        outcome=outcome,
        signal=signal,
        context=context,
        half_life_seconds=HALF_LIFE,
    )


def _bin_of(seconds: float) -> int:
    return next(i for i, e in enumerate(SOJOURN_BIN_EDGES) if seconds <= e)


class TestEpisodes:
    def test_a_silence_that_resumes_is_recorded(self) -> None:
        learner = SojournLearner()
        _silence(learner, silence=120.0)
        (episode,) = learner.state.episodes
        assert episode.outcome == "resumed"
        assert episode.silence_seconds == pytest.approx(120.0)
        assert not episode.signal
        assert learner.state.episode_start is None

    def test_no_episode_while_the_room_is_not_held(self) -> None:
        learner = SojournLearner()
        _run(
            learner,
            -60.0,
            120.0,
            at={-60.0: {"present": True}, 0.0: {"room_held": False}},
        )
        assert learner.state.episode_start is None
        assert learner.state.episodes == []

    def test_a_neighbour_coming_on_just_before_the_silence_is_its_signal(
        self,
    ) -> None:
        """The PIR holds on after the person leaves: they're already next door."""
        learner = SojournLearner()
        _silence(
            learner,
            silence=120.0,
            before={-40.0: {"neighbours": {"Hall": True}}},
        )
        assert learner.state.episodes[0].signal

    def test_a_neighbour_long_before_the_silence_is_not(self) -> None:
        learner = SojournLearner()
        early = -(SOJOURN_LOOKBACK_SECONDS + 30.0)
        _run(
            learner,
            early - 20.0,
            100.0,
            at={
                early - 20.0: {"present": True},
                early: {"present": True, "neighbours": {"Hall": True}},
                0.0: {"neighbours": {"Hall": True}},
            },
        )
        _tick(learner, 110.0, present=True)
        assert not learner.state.episodes[0].signal

    def test_a_neighbour_already_on_is_not_a_signal(self) -> None:
        """Only rising edges count: a neighbour on all along says nothing."""
        learner = SojournLearner()
        _run(
            learner,
            -60.0,
            100.0,
            at={-60.0: {"present": True}, 0.0: {}},
            neighbours={"Hall": True},
        )
        _tick(learner, 110.0, present=True, neighbours={"Hall": True})
        assert not learner.state.episodes[0].signal

    def test_a_door_soon_after_the_silence_starts_is_its_signal(self) -> None:
        learner = SojournLearner()
        _silence(learner, silence=300.0, before={60.0: {"doors_open": True}})
        assert learner.state.episodes[0].signal

    def test_a_door_long_after_the_silence_starts_is_not(self) -> None:
        learner = SojournLearner()
        late = SOJOURN_SIGNAL_AFTER_SECONDS + 60.0
        _silence(learner, silence=late + 120.0, before={late: {"doors_open": True}})
        assert not learner.state.episodes[0].signal

    def test_a_long_silence_is_censored_at_the_cap(self) -> None:
        learner = SojournLearner()
        _run(
            learner,
            -60.0,
            SOJOURN_EPISODE_MAX_SECONDS + TICK,
            at={-60.0: {"present": True}, 0.0: {}},
        )
        (episode,) = learner.state.episodes
        assert episode.outcome == "censored"
        assert episode.silence_seconds >= SOJOURN_EPISODE_MAX_SECONDS

    def test_a_tick_gap_censors_the_open_silence(self) -> None:
        learner = SojournLearner()
        _run(learner, -60.0, 120.0, at={-60.0: {"present": True}, 0.0: {}})
        _tick(learner, 120.0 + MAX_TICK_GAP_SECONDS + 60.0)
        (episode,) = learner.state.episodes
        assert episode.outcome == "censored"
        assert episode.silence_seconds == pytest.approx(120.0)
        assert learner.state.signals == []

    def test_old_episodes_are_dropped(self) -> None:
        state = SojournState(episodes=[_episode(60.0)] * (SOJOURN_EPISODES_KEPT + 5))
        learner = SojournLearner(state)
        learner.state.episode_start = T0
        learner.state.last_tick = T0
        _tick(learner, 30.0, present=True)
        assert len(learner.state.episodes) == SOJOURN_EPISODES_KEPT

    def test_someone_coming_in_before_the_resume_is_recorded(self) -> None:
        learner = SojournLearner()
        _silence(learner, silence=600.0, before={560.0: {"neighbours": {"Hall": True}}})
        assert learner.state.episodes[0].entry is True

    def test_waking_up_inside_is_recorded(self) -> None:
        learner = SojournLearner()
        _silence(learner, silence=600.0)
        assert learner.state.episodes[0].entry is False

    def test_a_censored_silence_has_no_entry(self) -> None:
        learner = SojournLearner()
        _run(learner, -60.0, 120.0, at={-60.0: {"present": True}, 0.0: {}})
        _tick(learner, 120.0 + MAX_TICK_GAP_SECONDS + 60.0)
        assert learner.state.episodes[0].entry is None

    def test_eligibility_is_recorded(self) -> None:
        learner = SojournLearner()
        _tick(learner, 0.0, eligible=True)
        assert learner.state.eligible


def _cells(
    stays: int, departures: int, signal_share: tuple[float, float]
) -> dict[tuple[int, bool, bool], float]:
    """A room whose stays resume within a minute and departures after an hour.

    ``signal_share`` is the share of (stays, departures) with an onset signal.
    """
    stay_bin, return_bin = _bin_of(45.0), _bin_of(3600.0)
    cells: dict[tuple[int, bool, bool], float] = {}
    for count, j, share in (
        (stays, stay_bin, signal_share[0]),
        (departures, return_bin, signal_share[1]),
    ):
        with_signal = round(count * share)
        cells[j, False, True] = cells.get((j, False, True), 0.0) + with_signal
        cells[j, False, False] = cells.get((j, False, False), 0.0) + count - with_signal
    return cells


class TestFit:
    def test_it_recovers_the_departure_chances(self) -> None:
        """300 stays (10% with a signal) and 100 departures (80% with one).

        True departure chances: 20/290 = 0.07 without a signal, 80/110 =
        0.73 with one. The return curve is free to include quick returns,
        so it claims a few of the quick stays and the fit lands a little
        high (0.76).
        """
        fit = fit_two_cause(_cells(300, 100, (0.1, 0.8)))
        assert fit.departure[0] == pytest.approx(20 / 290, abs=0.03)
        assert fit.departure[1] == pytest.approx(80 / 110, abs=0.05)
        assert fit.weight == pytest.approx(400.0)

    def test_still_here_falls_once_the_stays_would_have_ended(self) -> None:
        fit = fit_two_cause(_cells(300, 100, (0.1, 0.8)))
        assert fit.p_still(20.0, signal=False) > 0.85
        assert fit.p_still(600.0, signal=False) < 0.1
        assert fit.p_still(20.0, signal=True) < fit.p_still(20.0, signal=False)

    def test_a_room_that_only_empties_learns_silence_means_empty(self) -> None:
        """A presence-sensor room: it goes quiet only when everyone has gone."""
        fit = fit_two_cause(_cells(0, 200, (0.0, 0.5)))
        assert fit.departure[0] > 0.9
        assert fit.departure[1] > 0.9
        assert fit.p_still(120.0, signal=False) < 0.1

    def test_a_signal_never_makes_a_departure_less_likely(self) -> None:
        """Every silence a departure, the signalled ones followed by quick returns.

        Unconstrained, the "stay" curve takes over the quick returns and the
        signalled silences get labelled stays (the Living Room on the
        harness: 0.92 without a signal, 0.05 with one).
        """
        quick, slow = _bin_of(60.0), _bin_of(3600.0)
        fit = fit_two_cause({(quick, False, True): 150.0, (slow, False, False): 150.0})
        assert fit.departure[1] >= fit.departure[0]

    def test_censored_silences_are_still_silent_at_the_cap(self) -> None:
        cap_bin = _bin_of(SOJOURN_EPISODE_MAX_SECONDS)
        fit = fit_two_cause({(cap_bin, True, False): 50.0})
        # Nothing ever ended: the curves can't have fallen to nothing.
        assert fit.p_still(SOJOURN_EPISODE_MAX_SECONDS - 1, signal=False) > 0.0

    def test_no_episodes_keeps_the_starting_point(self) -> None:
        fit = fit_two_cause({})
        assert fit.departure == SOJOURN_INITIAL_DEPARTURE
        assert fit.weight == 0.0

    def test_the_posterior_uses_how_the_silence_ended(self) -> None:
        fit = fit_two_cause(_cells(300, 100, (0.1, 0.8)))
        assert fit.p_departed(45.0, signal=True, censored=False) < 0.5
        assert fit.p_departed(3600.0, signal=False, censored=False) > 0.5


class TestSurvival:
    def test_zero_silence_is_certain(self) -> None:
        assert SojournLearner().survival_at(0.0) == 1.0

    def test_no_episodes_is_the_exponential(self) -> None:
        learner = SojournLearner()
        assert learner.survival_at(600.0, baseline_half_life=600.0) == pytest.approx(
            0.5
        )

    def test_no_episodes_and_no_baseline_is_neutral(self) -> None:
        assert SojournLearner().survival_at(600.0) == 0.5

    def test_the_learned_curve_is_blended_by_its_weight(self) -> None:
        episodes = [_episode(3600.0, start=T0)] * 30
        learner = SojournLearner(SojournState(episodes=episodes))
        fit = learner.fit_for()
        learned = fit.p_still(600.0, signal=False)
        share = fit.weight / (fit.weight + SOJOURN_BLEND_PRIOR)
        assert learner.survival_at(600.0, baseline_half_life=600.0) == pytest.approx(
            share * learned + (1 - share) * 0.5
        )

    def test_a_thin_context_uses_the_pooled_fit(self) -> None:
        episodes = [_episode(45.0, context="day")] * 20 + [
            _episode(3600.0, context="night")
        ] * 5
        learner = SojournLearner(SojournState(episodes=episodes))
        assert "night" not in learner.fits()
        assert learner.fit_for("night") is learner.fits()[""]

    def test_a_context_with_enough_weight_gets_its_own_fit(self) -> None:
        # One over: recency weights sit just under 1.0.
        count = int(SOJOURN_MIN_CONTEXT_WEIGHT) + 1
        episodes = [_episode(45.0, context="day")] * count + [
            _episode(3600.0, context="night")
        ] * count
        learner = SojournLearner(SojournState(episodes=episodes))
        assert {"", "day", "night"} <= set(learner.fits())
        assert learner.fit_for("day") is not learner.fit_for("night")

    def test_a_closed_episode_refits(self) -> None:
        learner = SojournLearner()
        before = learner.fit_for().weight
        _silence(learner, silence=120.0)
        assert learner.fit_for().weight > before


def _night(entry: bool, *, signal: bool = False) -> SojournEpisode:
    episode = _episode(5400.0, signal=signal, context="night")
    episode.entry = entry
    return episode


class TestNightHold:
    def test_it_is_the_share_that_woke_up_inside(self) -> None:
        """18 nights woken from inside, 2 ended by someone coming in."""
        episodes = [_night(False)] * 18 + [_night(True)] * 2
        rate, weight = SojournLearner(SojournState(episodes=episodes)).night_hold()
        assert rate == pytest.approx(19 / 22)
        assert weight == pytest.approx(20.0, rel=1e-3)

    def test_only_quiet_nights_with_nobody_seen_leaving_count(self) -> None:
        episodes = [
            _night(False, signal=True),
            _episode(5400.0, context="day"),
            _episode(5400.0, context="night", outcome="censored"),
        ]
        rate, weight = SojournLearner(SojournState(episodes=episodes)).night_hold()
        assert (rate, weight) == (0.5, 0.0)

    def test_a_quiet_night_follows_the_hold(self) -> None:
        episodes = [_night(False)] * 60
        learner = SojournLearner(SojournState(episodes=episodes))
        rate, weight = learner.night_hold()
        share = weight / (weight + SOJOURN_BLEND_PRIOR)
        baseline = 0.5 ** (3600.0 / HALF_LIFE)
        assert learner.survival_at(
            3600.0, context="night", baseline_half_life=HALF_LIFE
        ) == pytest.approx(share * rate + (1 - share) * baseline)

    def test_a_night_with_a_signal_follows_the_fit(self) -> None:
        episodes = [_night(False)] * 60
        learner = SojournLearner(SojournState(episodes=episodes))
        fit = learner.fit_for("night")
        share = fit.weight / (fit.weight + SOJOURN_BLEND_PRIOR)
        baseline = 0.5 ** (3600.0 / HALF_LIFE)
        assert learner.survival_at(
            3600.0, signal=True, context="night", baseline_half_life=HALF_LIFE
        ) == pytest.approx(
            share * fit.p_still(3600.0, signal=True) + (1 - share) * baseline
        )

    def test_a_weekend_night_counts_too(self) -> None:
        episode = _episode(5400.0, context="night_weekend")
        episode.entry = False
        _, weight = SojournLearner(SojournState(episodes=[episode])).night_hold()
        assert weight > 0.0


class TestContext:
    def test_sojourn_context_sleep_window_and_weekend(self) -> None:
        # The sleep window is wall-clock local time; pin UTC so the
        # expectations below don't depend on the test runner's zone.
        original = dt_util.DEFAULT_TIME_ZONE
        dt_util.DEFAULT_TIME_ZONE = dt_util.UTC
        try:
            # 2026-11-20 is a Friday; 2026-11-21/22 are the weekend.
            night = datetime(2026, 11, 20, 23, 0, tzinfo=UTC)
            day = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
            weekend_day = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)
            assert sojourn_context(night, "22:00:00", "08:00:00") == "night"
            assert sojourn_context(day, "22:00:00", "08:00:00") == "day"
            assert sojourn_context(weekend_day, "22:00:00", "08:00:00") == "day_weekend"
            # No sleep window configured: the day/night split would be
            # invented, not learned.
            assert sojourn_context(night, None, None) == "any"
            assert sojourn_context(weekend_day, None, None) == "any_weekend"
            # Same-day window and unparseable bounds mean "no window".
            assert sojourn_context(night, "08:00:00", "08:00:00") == "any"
            assert sojourn_context(night, "junk", "08:00:00") == "any"
        finally:
            dt_util.DEFAULT_TIME_ZONE = original

    def test_the_context_is_stored_on_the_episode(self) -> None:
        learner = SojournLearner()
        _run(
            learner,
            -60.0,
            50.0,
            at={-60.0: {"present": True}, 0.0: {}},
            context="night",
        )
        _tick(learner, 60.0, present=True, context="night")
        assert learner.state.episodes[0].context == "night"


class TestSummary:
    def test_nothing_learned_reports_nothing(self) -> None:
        assert SojournLearner().summary() is None

    def test_it_reports_the_fitted_model(self) -> None:
        episodes = [_episode(45.0)] * 20 + [_episode(3600.0, signal=True)] * 10
        learner = SojournLearner(SojournState(episodes=episodes, eligible=True))
        summary = learner.summary()
        assert summary is not None
        assert summary["shadow_mode"] is True
        assert summary["engaged"] is False
        assert summary["eligible"] is True
        assert summary["episodes"] == 30
        assert summary["with_signal"] == 10
        assert summary["outcomes"] == {"resumed": 30, "censored": 0}
        assert set(summary["departure_chance"]) == {"no_signal", "signal"}
        assert set(summary["night_hold"]) == {"rate", "weight"}
        assert set(summary["p_still"]["signal"]) == {"60s", "300s", "1800s"}


class TestPersistence:
    def test_roundtrip(self) -> None:
        state = SojournState(
            episode_start=T0,
            episode_signal=True,
            episode_half_life=HALF_LIFE,
            episode_context="day",
            present=False,
            doors_open=True,
            neighbours={"Hall": True},
            signals=[T0],
            last_tick=T0,
            last_half_life=HALF_LIFE,
            eligible=True,
            episodes=[
                _night(True, signal=True),
                _episode(60.0, outcome="censored"),
            ],
        )
        assert SojournState.from_dict(state.to_dict()) == state

    def test_a_malformed_payload_starts_empty(self) -> None:
        assert SojournState.from_dict({"episodes": 5}) == SojournState()

    def test_malformed_episodes_are_skipped(self) -> None:
        good = _episode(120.0).to_dict()
        restored = SojournState.from_dict(
            {
                "episodes": [
                    good,
                    {**good, "silence_seconds": -1},
                    {**good, "outcome": "exits"},
                    {"start": "junk"},
                    "junk",
                ]
            }
        )
        assert restored.episodes == [_episode(120.0)]
