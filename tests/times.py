"""Time helpers for tests."""

from datetime import UTC, datetime


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    """A UTC datetime, for readable tests and seeding."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC)
