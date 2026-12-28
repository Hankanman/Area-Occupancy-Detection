"""The room tracker: is anyone still in this room? (#743, #734).

Plain English first. A room's sensors tell us when someone moves, not
whether anyone is there: a sleeper, a reader or someone in the shower goes
quiet while still in the room, and a TV on a timer or a stray PIR trigger
makes an empty room look busy. The half-life decay answered "how long has
it been quiet?" with one fixed curve per room. The room tracker instead
keeps track of the room itself, the way a person would: someone came in, so
the room is occupied until they are seen leaving; a quiet night after
someone went to bed is a sleeper, not an empty room.

How it works (the sojourn model, for the technically curious)
-------------------------------------------------------------

Each room is a small hidden-state model, stepped every ``STEP_SECONDS``:

* **States.** ``ACTIVE`` (someone there and moving), ``STILL`` (someone
  there, quiet: reading, asleep, in the shower), ``EMPTY``, and ``PHANTOM``
  (empty, but a sensor is going off anyway: a pet, a curtain, a TV on a
  timer). The room is occupied in ``ACTIVE`` and ``STILL``.
* **Changes happen at a way in or out.** Someone arriving or leaving shows
  as a door opening or an adjacent room lighting up (the *signal*). It
  only counts when the room's own sensors were active in the last
  ``GATE_SECONDS``: leaving means moving to the door, arriving means moving
  once through it, and someone walking past outside while you sit still
  changes nothing. A still person can't leave without moving first, and
  nobody arrives already still. A phantom comes and goes without a signal
  but never becomes a person or sits still.
* **What the sensors say.** Every motion sensor (PIR or presence/mmWave)
  and media player is its own channel, with its own chance of turning on
  in each state, by night and day and by whether it was on the step before
  (activity comes in bursts). That is how a room learns that its mmWave
  holds a sleeper while its PIR doesn't, or that its TV runs on with nobody
  there.

The belief over the four states is updated causally (forward filtering) at
every step; P(occupied) is ``P(ACTIVE) + P(STILL)``.
An unavailable channel is unknown, not off, unless it was on just before
(``DROPPED_SECONDS``).

Where the numbers come from
---------------------------

**Defaults** are fitted once, offline, from the development harness's
simulated households, where the truth is known
(``scripts/fit_tracker_defaults.py``), and shipped in
``room_tracker_defaults.json``: transitions by room purpose group
(sleeping, passageway, bathroom, other) and emissions by sensor kind (PIR, presence,
media). **Each home then adapts them** once a day, on the last
``HISTORY_DAYS`` of its own steps, by expectation-maximisation pulled
towards the defaults (a MAP fit). There are no labels in a real home, so
the fit uses only the moments the room is known to be empty from hindsight
(:func:`empty_labels`): a gap between two visits that started with someone
coming in and ended with someone leaving, or hours of complete silence.
Those were right 79-100% of the time in the harness households.

Until a room has ``ENGAGE_DAYS`` of history, and while it is stuck on (it
calls the room occupied through most of its long silences,
:func:`run_adapt`), the area keeps the half-life decay: the cold-start
curve and the fallback.

Where the code lives
--------------------

This module is the live tracker, :class:`RoomTracker`: it takes each look,
steps the belief and hands the daily fit its copy. The model is in
:mod:`.model`, the step records in :mod:`.history`, what is stored in
:mod:`.state`, the decision levels in :mod:`.thresholds` and the daily fit in
:mod:`.fit`. None of them imports this module.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Any

import numpy as np

from ..time_utils import to_utc
from ..utils import rekey
from .fit import AdaptJob, AdaptResult
from .history import (
    _BREAK,
    _HISTORY_STEPS,
    History,
    _last_readable_neighbours,
    _neighbours_known,
    _readability_record,
    _record,
    _rising,
)
from .model import (
    ACTIVE,
    GROUP_PASSAGEWAY,
    INITIAL_BELIEF,
    KIND_MEDIA,
    KIND_PIR,
    KIND_PRESENCE,
    SIGNAL_WINDOW_STEPS,
    STATES,
    STEP_SECONDS,
    STILL,
    TrackerParams,
    default_params,
    floor_arrival,
    signal_at,
    tie_phantom,
)
from .state import TrackerState
from .thresholds import CLEAR_DEFAULT, clear_level

# --- History and engagement ----------------------------------------------


#: A gap between looks longer than this (a restart) counts as an edge on
#: the step after it: a door may have opened unseen.
MAX_GAP_SECONDS = 60.0
#: In a room with no door sensor, its motion sensors coming on after this
#: long quiet count as an edge (#777): nothing else can say someone came in,
#: and without a cue an arrival is explained as a phantom. It counts in a
#: passageway with a door sensor too, while an adjacent room is active (#1070).
ONSET_QUIET_SECONDS = 60.0
_ONSET_QUIET_STEPS = round(ONSET_QUIET_SECONDS / STEP_SECONDS)
#: A sensor that can't be read, but was on this recently, counts as off rather
#: than unknown: one dropping in and out must not hold an empty room on.
DROPPED_SECONDS = 600.0


#: Across a gap the belief is carried through at most a day of steps; the
#: quiet transitions barely move it after that.
_COAST_MAX_STEPS = round(86400 / STEP_SECONDS)


# --- The live tracker -------------------------------------------------------


def held_pir(on: list[bool], earlier: list[bool], kinds: list[str]) -> list[bool]:
    """``on``, with each PIR channel kept on if it was on ``earlier`` in the step.

    A PIR pulse shorter than a step is on at one look and off at the next;
    the step still saw someone move (#841). Other kinds keep their latest
    state.
    """
    return [
        value
        or (c < len(earlier) and earlier[c] and c < len(kinds) and kinds[c] == KIND_PIR)
        for c, value in enumerate(on)
    ]


class RoomTracker:
    """One room's tracker: steps live, adapts daily, decides when to engage."""

    def __init__(self, state: TrackerState | None = None) -> None:
        """Initialise from saved state, or empty."""
        self.state: TrackerState = state or TrackerState()
        self._belief: list[float] = list(self.state.belief or INITIAL_BELIEF)
        self._window: deque[tuple[list[bool], bool, list[bool]]] = deque(
            maxlen=SIGNAL_WINDOW_STEPS
        )
        self._doors_open: bool = False
        #: Seen, quiet steps in a row before the current one, and the count
        #: the current step started from (for a revise). An unseen step
        #: breaks the run: an outage isn't quiet (#777).
        self._quiet_run: int = 0
        self._quiet_before: int = 0
        self._neighbours: dict[str, bool | None] = {}
        #: When each channel last read on, unless it has read off since.
        self._read_on: dict[str, datetime] = {}
        self._defaults: TrackerParams | None = None
        #: Bumped when the channels change, so a fit of the old room is refused.
        self._generation: int = 0
        #: The step in progress: the belief and inputs before it, and whether
        #: it has an edge. None when there's no step to redo.
        self._before: tuple[list[float], bool, dict[str, bool | None]] | None = None
        self._edge: bool = False
        #: The step in progress's channel bits, so a later look in the same
        #: step keeps a PIR that was on earlier in it (#841).
        self._step_on: list[bool] = []
        #: The last look's raw channel states. A sensor changing refreshes the
        #: coordinator, so a PIR on at the last look of the step before was
        #: still on when this step began (#841). Empty after a gap.
        self._last_look: list[bool] = []
        #: Whether the last look was in the sleep window; None before one.
        self._night: bool | None = None
        #: Whether each channel could be read at the last step taken.
        self._known: list[bool] = []
        #: Whether this process has taken a step since it started (or since
        #: the room was reconfigured): the first one counts as an edge.
        self._started: bool = False

    # -- configuration --

    def configure(
        self,
        channels: list[str],
        kinds: list[str],
        group: str,
        partial_override: dict[str, bool] | None = None,
    ) -> None:
        """Set the room's channels, purpose group and partial-coverage settings.

        A change of channels makes the history and fitted values meaningless,
        so both are dropped and the room starts over (on decay meanwhile).
        A change of group only changes which defaults apply; a change of a
        channel's kind also drops the stored fit, keeping the history, so the
        next tick refits under the new kind's rules. The partial-coverage
        settings (#767) apply from the next step; the history is kept.
        """
        override = {
            c: bool(v) for c, v in (partial_override or {}).items() if c in channels
        }
        if override != self.state.partial_override:
            # A changed setting (compared with the one saved alongside the
            # fit, so a change across a restart counts too): the stored fit
            # and any fit running now assumed the old coverage; refit on the
            # next tick.
            self._generation += 1
            self.state.fitted_at = None
            self.state.partial_override = override
        if channels != self.state.channels:
            self.state = TrackerState(
                channels=list(channels), partial_override=override
            )
            self._belief = list(INITIAL_BELIEF)
            self._window.clear()
            self._before = None
            self._step_on = []
            self._last_look = []
            self._started = False
            self._quiet_run = 0
            self._quiet_before = 0
            self._generation += 1
        if kinds != self.state.kinds or group != self.state.group:
            if self.state.kinds and kinds != self.state.kinds:
                # A sensor changed kind (#896): the stored fit was made under
                # the old kind's rules, so the defaults stand in until the
                # next tick refits from the history, which stays.
                self.state.params = None
                self.state.fitted_at = None
                # Learned coverage was learned under the old kind too: a PIR
                # mustn't keep a presence channel's "partial" flag. Explicit
                # overrides stay.
                for channel, old, new in zip(
                    self.state.channels, self.state.kinds, kinds, strict=False
                ):
                    if old != new:
                        _ = self.state.partial_learned.pop(channel, None)
            self.state.kinds = list(kinds)
            self.state.group = group
            self._defaults = None
            # A fit running now used the old kinds' defaults and labels.
            self._generation += 1

    def rename_entity(self, old: str, new: str) -> None:
        """Follow a channel's new entity id, keeping its column and history."""
        state = self.state
        state.channels = [new if c == old else c for c in state.channels]
        # What was found and set for it goes with it: a part-of-the-room
        # sensor that lost its flag would let its "off" empty the room.
        rekey(state.partial_learned, old, new)
        rekey(state.partial_override, old, new)
        rekey(self._read_on, old, new)

    @property
    def defaults(self) -> TrackerParams:
        """The shipped starting values for this room."""
        if self._defaults is None:
            self._defaults = default_params(self.state.group, self.state.kinds)
        return self._defaults

    @property
    def params(self) -> TrackerParams:
        """The values in use: the room's own once fitted, else the defaults."""
        # Tied in place (idempotent): a fit stored before #777 is read the same way.
        return floor_arrival(
            tie_phantom(self.state.params or self.defaults, self.state.kinds)
        )

    @property
    def partial(self) -> list[bool]:
        """Per channel, whether it covers only part of the room (#767).

        The area's setting if it has one, else what the fit learned, else
        room-wide.
        """
        learned = self.state.partial_learned
        return [
            self.state.partial_override.get(c, learned.get(c, False))
            for c in self.state.channels
        ]

    # -- live --

    def observe(
        self,
        now: datetime,
        *,
        channel_on: dict[str, bool | None],
        doors_open: bool | None,
        neighbour_present: dict[str, bool | None],
        night: bool,
        observed: bool = True,
        has_doors: bool = True,
        masked: bool = False,
        whole_step: bool = False,
    ) -> None:
        """Take one look: record the step and update the belief.

        Steps sit on the 10 s clock counted from the history's start, so the
        history keeps wall-clock time. A look within the step already taken
        revises that step (the latest look stands; an edge seen in either
        counts), so an arrival shows on the refresh it triggers rather than
        at the next tick. Missed steps are recorded as breaks, which carry no
        evidence, and the belief carries on across them. After a gap of more
        than ``MAX_GAP_SECONDS``, or on the first look after a restart, the
        step counts as an edge: a door may have opened unseen.

        Args:
            now: When.
            channel_on: Each channel's state: on, off, or None when unreadable.
            doors_open: Whether a door of the room reads open; None when no
                door can be read, which keeps the last known state (an
                unreadable door coming back open is not an opening).
            neighbour_present: Each adjacent room's raw activity.
            night: Whether it's in the sleep window.
            observed: False when the room's motion sensors can't be read:
                the step is recorded as unseen, not as quiet.
            has_doors: Whether the room has a door sensor. Without one, its
                motion sensors coming on after ``ONSET_QUIET_SECONDS`` of quiet
                count as an edge (#777). In a passageway they also do with
                one, while an adjacent room is active (#1070).
            masked: A channel that is on reads off only because it is held
                off (media while away, #831). The room isn't seen quiet, so
                the channel reading on again later isn't an arrival.
            whole_step: ``channel_on`` already says what each channel did
                over the whole step (a replay, which reads the recorder), so
                a PIR isn't carried over from the last look (#841).
        """
        now = to_utc(now)
        self._night = night
        if doors_open is None:
            doors_open = self._doors_open
        history = self.state.history
        # A player that stops counting (#1106) is unknown at once: only a sensor
        # that can't be read is taken as off for having just been on.
        known = [
            channel_on.get(entity_id) is not None
            or (kind != KIND_MEDIA and self._dropped(entity_id, now))
            for entity_id, kind in zip(
                self.state.channels, self.state.kinds, strict=True
            )
        ]
        for entity_id in self.state.channels:
            if channel_on.get(entity_id) is True:
                self._read_on[entity_id] = now
            elif channel_on.get(entity_id) is False:
                _ = self._read_on.pop(entity_id, None)
        on = [channel_on.get(entity_id) is True for entity_id in self.state.channels]
        resumed = False
        if not history.runs:
            history.start = None
        else:
            slot = history.slot_of(now)
            last = history.length - 1
            if slot <= last:
                if not observed:
                    self._last_look = []  # an unreadable look: nothing carries
                # An unreadable look doesn't revise the step: the last
                # readable one stands (unseen, not quiet).
                if observed and slot == last and self._before is not None:
                    self._revise(
                        on,
                        doors_open,
                        neighbour_present,
                        night,
                        has_doors,
                        masked,
                        known,
                    )
                return
            missing = slot - last - 1
            if not observed:
                # The motion sensors can't be read: an unseen step, like a gap.
                self._skip(missing + 1, now, night)
                return
            if missing:
                self._last_look = []  # unseen steps between: nothing carries
            resumed = not self._started or missing * STEP_SECONDS > MAX_GAP_SECONDS
            if missing >= _HISTORY_STEPS:
                # Away for longer than the history holds: it starts over.
                self.state.history = history = History()
            elif missing:
                history.append(_BREAK, now, count=missing)
            self._coast(missing, night)
        if not observed:
            return
        # A whole-step reading isn't a look: nothing is carried into it, and
        # a live look after a replay mustn't carry it over.
        carried, self._last_look = (
            ([], []) if whole_step else (self._last_look, list(on))
        )
        on, known, motion = self._look(on, carried, known)
        self._started = True
        edge = (
            resumed
            or _rising(
                doors_open, neighbour_present, self._doors_open, self._neighbours
            )
            or self._unseen_arrival(
                motion, self._quiet_run, has_doors, neighbour_present
            )
        )
        # A held-off channel means the room wasn't quiet: a later look in
        # this step mustn't count an onset from the quiet before it.
        self._quiet_before = 0 if masked else self._quiet_run
        self._quiet_run = (
            0
            if any(motion) or masked or not self._motion_read(known)
            else self._quiet_run + 1
        )
        self._before = (list(self._belief), self._doors_open, dict(self._neighbours))
        self._step_on = list(on)
        self._edge = edge
        record, readability = self._note(doors_open, neighbour_present, on, edge, known)
        history.append(record, now, readability=readability)
        self._window.append((on, edge, known))
        self._step(on, night, known)

    def _skip(self, count: int, now: datetime, night: bool) -> None:
        """Record ``count`` unseen steps ending now, and carry the belief on."""
        history = self.state.history
        if count >= _HISTORY_STEPS:
            self.state.history = History()
        else:
            history.append(_BREAK, now, count=count)
        self._coast(count, night)
        # A later look in this step mustn't redo it from an older belief.
        self._before = None
        self._last_look = []

    def _dropped(self, entity_id: str, now: datetime) -> bool:
        """Whether an unreadable channel was on until just now."""
        since = self._read_on.get(entity_id)
        return since is not None and (now - since).total_seconds() <= DROPPED_SECONDS

    def _motion_read(self, known: list[bool]) -> bool:
        """Whether a motion sensor could be read, or the room has none to read."""
        motion = [
            readable
            for readable, kind in zip(known, self.state.kinds, strict=True)
            if kind != KIND_MEDIA
        ]
        return not motion or any(motion)

    @staticmethod
    def _onset(on: list[bool], quiet_steps: int) -> bool:
        """Whether ``on`` starts activity after ``ONSET_QUIET_SECONDS`` seen quiet."""
        return any(on) and quiet_steps >= _ONSET_QUIET_STEPS

    def _unseen_arrival(
        self,
        motion: list[bool],
        quiet_steps: int,
        has_doors: bool,
        neighbour_present: dict[str, bool | None],
    ) -> bool:
        """Whether the room's own onset is an arrival no door or neighbour showed.

        Always in a room with no door sensor (#777). With one, a door is how
        people come in and motion without it is suspect, except in a
        passageway: a hallway's sensor is often on the front door, while
        people walk in from rooms that were active already, so none lights
        up (#1070). There it counts while an adjacent room is active.
        """
        if not self._onset(motion, quiet_steps):
            return False
        return not has_doors or (
            self.state.group == GROUP_PASSAGEWAY
            and any(present is True for present in neighbour_present.values())
        )

    def _look(
        self, on: list[bool], earlier: list[bool], known: list[bool]
    ) -> tuple[list[bool], list[bool], list[bool]]:
        """A look as its step counts it: channels on, readable, and motion on.

        A PIR on ``earlier`` in the step stays on (#841), and a lit one is
        readable however it reads now.
        """
        on = held_pir(on, earlier, self.state.kinds)
        known = [
            readable or (active and kind == KIND_PIR)
            for active, readable, kind in zip(on, known, self.state.kinds, strict=True)
        ]
        motion = [
            active
            for active, kind in zip(on, self.state.kinds, strict=False)
            if kind != KIND_MEDIA
        ]
        return on, known, motion

    def _note(
        self,
        doors_open: bool,
        neighbour_present: dict[str, bool | None],
        on: list[bool],
        edge: bool,
        known: list[bool],
    ) -> tuple[int, int | None]:
        """Remember the doors and neighbours as read, and pack the step."""
        self._doors_open = doors_open
        self._neighbours = _last_readable_neighbours(
            self._neighbours, neighbour_present
        )
        values = list(neighbour_present.values())
        return (
            _record(on, edge, any(value is True for value in values)),
            _readability_record(known, _neighbours_known(values)),
        )

    def _revise(
        self,
        on: list[bool],
        doors_open: bool,
        neighbour_present: dict[str, bool | None],
        night: bool,
        has_doors: bool,
        masked: bool,
        known: list[bool],
    ) -> None:
        """Redo the step in progress with a later look.

        The latest look stands, except that a PIR on at any look in the step
        stays on for it: a pulse shorter than a step, on at one look and off
        by the next, is still someone moving (#841). A presence sensor or
        media player keeps its latest state.
        """
        if self._before is None:
            return
        self._last_look = list(on)
        on, known, motion = self._look(on, self._step_on, known)
        self._step_on = list(on)
        belief, doors_before, neighbours_before = self._before
        neighbour_baseline = {
            name: reading if reading is not None else self._neighbours.get(name)
            for name, reading in neighbours_before.items()
        }
        for name, reading in self._neighbours.items():
            _ = neighbour_baseline.setdefault(name, reading)
        self._edge = (
            self._edge
            or _rising(doors_open, neighbour_present, doors_before, neighbour_baseline)
            or self._unseen_arrival(
                motion, self._quiet_before, has_doors, neighbour_present
            )
        )
        if masked:
            # As in observe: this look's own motion onset still counts, but
            # a later look in the step mustn't count the held-off player
            # reading on again as one.
            self._quiet_before = 0
        self._quiet_run = (
            0
            if any(motion) or masked or not self._motion_read(known)
            else self._quiet_before + 1
        )
        record, readability = self._note(
            doors_open, neighbour_present, on, self._edge, known
        )
        self.state.history.replace_last(record, readability=readability)
        self._window[-1] = (on, self._edge, known)
        self._belief = list(belief)
        self._step(on, night, known)

    def _coast(self, missing: int, night: bool) -> None:
        """Carry the belief across ``missing`` unseen steps (no evidence)."""
        if missing <= 0:
            return
        self._quiet_run = 0  # unseen steps aren't quiet
        silent = [False] * len(self.state.channels)
        unknown = [False] * len(self.state.channels)
        for _ in range(min(missing, SIGNAL_WINDOW_STEPS)):
            self._window.append((silent, False, unknown))
        m = self.params.transitions[int(night)]
        belief = self._belief
        for _ in range(min(missing, _COAST_MAX_STEPS)):
            belief = [
                sum(belief[i] * m[i][j] for i in range(STATES)) for j in range(STATES)
            ]
        total = sum(belief)
        self._belief = (
            [x / total for x in belief] if total > 0 else list(INITIAL_BELIEF)
        )
        # What is saved must follow the belief across an unseen stretch too.
        self.state.belief = self._belief

    def _step(self, on: list[bool], night: bool, known: list[bool]) -> None:
        self._known = list(known)
        params = self.params
        width = len(self._window)
        window_on = np.array([w[0] for w in self._window], dtype=bool).T.reshape(
            len(on), width
        )
        window_edge = np.array([w[1] for w in self._window], dtype=bool)
        window_known = np.array([w[2] for w in self._window], dtype=bool).T.reshape(
            len(on), width
        )
        signal = signal_at(window_on, window_edge, window_known)
        key = int(signal) * 2 + int(night)
        m = params.transitions[key]
        v = [
            sum(self._belief[i] * m[i][j] for i in range(STATES)) for j in range(STATES)
        ]
        prev = self._window[-2][0] if width > 1 else [False] * len(on)
        partial = self.partial
        kinds = self.state.kinds
        # A PIR on silences a presence channel's "off" (#798), as in the fit.
        pir_on = any(
            value for value, kind in zip(on, kinds, strict=False) if kind == KIND_PIR
        )
        # Channels held on (on now and at the step before), as in the fit (#850).
        held = [bool(value and was) for value, was in zip(on, prev, strict=False)]
        for c, value in enumerate(on):
            if not known[c]:
                continue  # says nothing, neither on nor off
            if not value and partial[c]:
                continue  # a bed sensor off says nothing about the room (#767)
            if not value and pir_on and c < len(kinds) and kinds[c] == KIND_PRESENCE:
                continue  # silent presence beside a moving PIR says nothing (#798)
            if (
                not value
                and c < len(kinds)
                and kinds[c] in (KIND_PIR, KIND_PRESENCE)
                and any(h for i, h in enumerate(held) if i != c)
            ):
                # A quiet PIR (#850) or presence sensor (#945) beside a held
                # one: someone still, or out of that sensor's view.
                continue
            table = params.emissions[c]
            for state in range(STATES):
                p = table[state, int(night), int(prev[c])]
                v[state] *= p if value else 1.0 - p
        z = sum(v)
        self._belief = [x / z for x in v] if z > 0 else list(INITIAL_BELIEF)
        self.state.belief = self._belief

    @property
    def probability(self) -> float:
        """P(occupied) now."""
        return self._belief[ACTIVE] + self._belief[STILL]

    @property
    def clear_level(self) -> float:
        """The level the room clears below: learned, or :func:`clear_level`."""
        if self.state.learned_clear is not None:
            return self.state.learned_clear
        if self._night is None or not self.state.channels:
            return CLEAR_DEFAULT
        known = self._known
        unheard = [
            covers_part or (c < len(known) and not known[c])
            for c, covers_part in enumerate(self.partial)
        ]
        return clear_level(self.params, unheard, self.state.group, night=self._night)

    @property
    def belief(self) -> tuple[float, ...]:
        """The belief over ``(ACTIVE, STILL, EMPTY, PHANTOM)``."""
        return tuple(self._belief)

    @property
    def engaged(self) -> bool:
        """Whether the area should use the tracker rather than decay."""
        return self.state.engaged

    # -- daily --

    def snapshot(self, slider: float = 0.5) -> AdaptJob:
        """What the daily fit needs, copied so live steps can carry on.

        Take it in the event loop, run :func:`run_adapt` on it in an
        executor, and hand the result back to :meth:`apply_adapt`.

        Args:
            slider: The area's configured threshold.
        """
        state = self.state
        return AdaptJob(
            slider=slider,
            learned_on=state.learned_on,
            learned_clear=state.learned_clear,
            channels=list(state.channels),
            kinds=list(state.kinds),
            group=state.group,
            history=History(
                start=state.history.start,
                runs=[list(run) for run in state.history.runs],
                readability_runs=list(state.history.readability_runs),
            ),
            start=(state.params or self.defaults).copy(),
            prior=self.defaults.copy(),
            warm=state.params is not None,
            engaged=state.engaged,
            stuck_days=state.stuck_days,
            generation=self._generation,
            partial_learned=dict(state.partial_learned),
            partial_override=dict(state.partial_override),
        )

    def job_is_current(self, job: AdaptJob) -> bool:
        """Whether a fit job was taken under the room's current configuration."""
        return (
            job.generation == self._generation and job.channels == self.state.channels
        )

    def apply_adapt(self, job: AdaptJob, result: AdaptResult, now: datetime) -> None:
        """Take a finished fit, unless the room was reconfigured meanwhile."""
        if not self.job_is_current(job):
            return
        state = self.state
        if result.params is not None:
            state.params = result.params
        state.fitted_at = to_utc(now)
        state.empty_agreement = result.empty_agreement
        state.engaged = result.engaged
        state.reason = result.reason
        state.stuck_days = result.stuck_days
        state.learned_on = result.learned_on
        state.learned_clear = result.learned_clear
        state.threshold_reason = result.threshold_reason
        if result.partial_learned is not None:
            state.partial_learned = dict(result.partial_learned)

    def summary(self) -> dict[str, Any]:
        """For diagnostics."""
        state = self.state
        return {
            "engaged": state.engaged,
            "reason": state.reason,
            "group": state.group,
            "channels": dict(zip(state.channels, state.kinds, strict=False)),
            # Channels covering only part of the room, and why (#767).
            "partial": {
                c: "setting" if c in state.partial_override else "learned"
                for c, flag in zip(state.channels, self.partial, strict=True)
                if flag
            },
            "history_days": round(state.history.observed_days, 2),
            "fitted_at": state.fitted_at.isoformat() if state.fitted_at else None,
            "empty_agreement": None
            if state.empty_agreement is None
            else round(state.empty_agreement, 4),
            "learned_threshold": {
                "on": state.learned_on,
                "clear": state.learned_clear,
                "reason": state.threshold_reason,
            },
            "probability": round(self.probability, 4),
            "belief": self.belief_summary(),
        }

    def belief_summary(self) -> dict[str, float]:
        """The belief by state name, rounded: one read of one list."""
        return {
            name: round(value, 4)
            for name, value in zip(
                ("active", "still", "empty", "phantom"), self._belief, strict=True
            )
        }
