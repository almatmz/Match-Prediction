"""Time-aware round selection shared by the dashboard and forecast refresh."""

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Protocol


class FixtureLike(Protocol):
    id: int
    gameweek: int | None
    kickoff_utc: datetime
    is_finished: bool


def as_utc(value: datetime) -> datetime:
    """SQLite tests return naive timestamps; production PostgreSQL returns aware values."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def next_gameweeks(
    fixtures: Iterable[FixtureLike], now: datetime, live_ids: set[int] | None = None
) -> list[int]:
    """Select two rounds by actual next kickoff, allowing postponed/out-of-order round numbers."""
    now, live_ids = as_utc(now), live_ids or set()
    starts: dict[int, datetime] = {}
    for fixture in fixtures:
        kickoff = as_utc(fixture.kickoff_utc)
        if fixture.is_finished or fixture.gameweek is None or (kickoff <= now and fixture.id not in live_ids):
            continue
        starts[fixture.gameweek] = min(starts.get(fixture.gameweek, kickoff), kickoff)
    return sorted(starts, key=lambda week: (starts[week], week))[:2]
