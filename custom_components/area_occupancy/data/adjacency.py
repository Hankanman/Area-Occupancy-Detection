"""Adjacent areas: the household's recent trajectory and transition lookups.

The adjacency boost and decay modifier (#454) that once bent each area's
probability by hand-tuned gains are gone (#690): house-wide context learns
what a neighbour's recent occupancy means for each room from its own
history. What remains here is shared plumbing for the learners that still
read the household's movements (sojourn, prediction): the
:class:`Trajectory` a move left behind, and the shape of a transition
lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from datetime import datetime

    from ..db.transitions import TransitionLookupResult


# A small Protocol matching the signature of
# ``db.transitions.AdjacencySnapshot.lookup`` so callers and tests
# can pass either the real function or a stub. Keyword-only fields match
# the public API.
class TransitionLookupFn(Protocol):
    """Callable that returns ``P(to | from, mid, hour)`` with smoothing fallback."""

    def __call__(
        self,
        *,
        from_area: str,
        mid_area: str,
        to_area: str,
        hour_of_week: int,
    ) -> TransitionLookupResult:
        """Return ``P(to_area | from_area, mid_area, hour_of_week)``."""
        ...


@dataclass(frozen=True)
class Trajectory:
    """The household's recent departures.

    Attributes:
        prev_area: The area most recently left (one hop back). ``None``
            when no other area was left within the trajectory window.
        prev_prev_area: The area left before ``prev_area`` (two hops
            back). ``None`` until a 2-hop trajectory exists.
        hour_of_week: 0..167 bucket for time-of-day learning. Caller
            computes this from the current local time.
        prev_end_time: When ``prev_area`` was left.
    """

    prev_area: str | None
    prev_prev_area: str | None
    hour_of_week: int
    prev_end_time: datetime | None = None
