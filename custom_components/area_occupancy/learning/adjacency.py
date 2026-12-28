"""Adjacent areas: the in-memory snapshot of who is next to whom."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AdjacencySnapshot:
    """In-memory copy of one entry's adjacency index.

    The coordinator refreshes on every sensor state change and every decay
    tick, so the neighbours are kept ready here. It is rebuilt when the
    configuration is saved, an area is purged, or the hourly analysis has
    run.
    """

    adjacency_index: dict[str, set[str]] = field(default_factory=dict)
