"""What the room tracker keeps for one room between restarts.

:class:`TrackerState` with its stored form, and the checks that stored values
pass on the way back in. Imports :mod:`.model` and :mod:`.history`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Any, cast

from ..time_utils import to_utc
from .history import History
from .model import GROUP_OTHER, STATES, TrackerParams


@dataclass
class TrackerState:
    """What persists for one room (JSON-safe via ``to_dict``)."""

    channels: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    group: str = GROUP_OTHER
    history: History = field(default_factory=History)
    #: The room's own fitted parameters, once adapted.
    params: TrackerParams | None = None
    fitted_at: datetime | None = None
    engaged: bool = False
    #: Why it isn't engaged ("" when it is).
    reason: str = "collecting history"
    #: Last engagement check: share of the past week's long silences (all
    #: channels quiet for hours) the tracker called empty.
    empty_agreement: float | None = None
    #: Daily fits in a row that found the room stuck on.
    stuck_days: int = 0
    #: The learned switch-on and clear levels (#499), once learning has
    #: started; None until then (the slider and ``CLEAR_DEFAULT`` apply).
    learned_on: float | None = None
    learned_clear: float | None = None
    #: Why the levels aren't learning yet ("" when they are).
    threshold_reason: str = "collecting history"
    #: The live belief as of the last step, so a restart carries it on.
    belief: list[float] | None = None
    #: Per channel, whether the daily fit found it covers only part of the
    #: room (#767); absent until it has enough PIR onsets to tell.
    partial_learned: dict[str, bool] = field(default_factory=dict)
    #: The area's coverage settings the fit was made under, so a change
    #: (even across a restart) is noticed and refits.
    partial_override: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return {
            "channels": self.channels,
            "kinds": self.kinds,
            "group": self.group,
            "history": self.history.to_dict(),
            "params": self.params.to_dict() if self.params else None,
            "fitted_at": self.fitted_at.isoformat() if self.fitted_at else None,
            "engaged": self.engaged,
            "reason": self.reason,
            "empty_agreement": self.empty_agreement,
            "stuck_days": self.stuck_days,
            "learned_on": self.learned_on,
            "learned_clear": self.learned_clear,
            "threshold_reason": self.threshold_reason,
            "belief": self.belief,
            "partial_learned": self.partial_learned,
            "partial_override": self.partial_override,
        }

    @classmethod
    def from_dict(cls, raw: object) -> TrackerState:
        """Restore; raises ValueError (or KeyError/TypeError) on malformed data."""
        if not isinstance(raw, dict):
            raise TypeError("room tracker record is not a mapping")
        data = cast("dict[str, Any]", raw)
        channels = [str(c) for c in data.get("channels", [])]
        params = data.get("params")
        fitted = data.get("fitted_at")
        agreement = data.get("empty_agreement")
        return cls(
            channels=channels,
            kinds=[str(k) for k in data.get("kinds", [])],
            group=str(data.get("group", GROUP_OTHER)),
            history=History.from_dict(data.get("history") or {}),
            params=TrackerParams.from_dict(params, len(channels)) if params else None,
            fitted_at=to_utc(datetime.fromisoformat(fitted)) if fitted else None,
            engaged=bool(data.get("engaged", False)),
            reason=str(data.get("reason", "collecting history")),
            empty_agreement=float(agreement) if agreement is not None else None,
            stuck_days=max(int(data.get("stuck_days", 0)), 0),
            learned_on=_optional_level(data.get("learned_on")),
            learned_clear=_optional_level(data.get("learned_clear")),
            threshold_reason=str(data.get("threshold_reason", "collecting history")),
            belief=_valid_belief(data.get("belief")),
            partial_learned={
                str(k): bool(v)
                for k, v in cast(
                    "dict[Any, Any]", data.get("partial_learned") or {}
                ).items()
                if str(k) in channels
            },
            partial_override={
                str(k): bool(v)
                for k, v in cast(
                    "dict[Any, Any]", data.get("partial_override") or {}
                ).items()
                if str(k) in channels
            },
        )


def _valid_belief(value: Any) -> list[float] | None:
    """A stored belief, normalised, or None if it isn't four sensible numbers."""
    if not isinstance(value, list):
        return None
    items = cast("list[float]", value)
    if len(items) != STATES:
        return None
    try:
        belief = [float(x) for x in items]
    except TypeError, ValueError:
        return None
    total = sum(belief)
    if not all(math.isfinite(x) and x >= 0.0 for x in belief) or total <= 0.0:
        return None
    return [x / total for x in belief]


def _optional_level(value: Any) -> float | None:
    """A stored level in (0, 1), or None; raises ValueError on anything else."""
    if value is None:
        return None
    level = float(value)
    if not 0.0 < level < 1.0:
        raise ValueError(f"malformed learned level: {value!r}")
    return level
