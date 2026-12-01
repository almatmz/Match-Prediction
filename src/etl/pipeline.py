"""Transactional, idempotent ETL orchestration with strict source joins."""

import logging

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.config.teams import TeamRegistry
from src.db.models import Match, PlayerAvailability, PlayerGWStat, Team
from src.etl import football_data, fpl, understat
from src.etl.common import SourceSchemaError, season_name

log = logging.getLogger(__name__)


class PipelineBusyError(RuntimeError):
    """A concurrent writer holds the transaction-scoped ingestion lock."""


def upsert(session: Session, model, records: list[dict], keys: list[str]) -> None:
    """Chunk inserts to stay below PostgreSQL bind limits, update provided fields only."""
    if not records:
        return
    # Different source dictionaries may expose different optional columns.
    groups: dict[tuple[str, ...], list[dict]] = {}
    for record in records:
        groups.setdefault(tuple(sorted(record)), []).append(record)
    for fields, rows in groups.items():
        for offset in range(0, len(rows), 500):
            statement = insert(model).values(rows[offset : offset + 500])
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=keys,
                    set_={k: getattr(statement.excluded, k) for k in fields if k not in keys},
                )
            )


def seed_teams(session: Session) -> TeamRegistry:
    """Load the reviewed registry, preserving stable ids across all sources."""
    registry = TeamRegistry()
    columns = {column.name for column in Team.__table__.columns}
    upsert(
        session, Team, [{k: v for k, v in team.items() if k in columns} for team in registry.teams], ["id"]
    )
    return registry


def ingest_history(session: Session, start: int, end: int, sources: set[str]) -> dict:
    """Fetch each source, validate full season joins, commit only at caller's boundary."""
    registry = seed_teams(session)
    summary = {}
    for year in range(start, end + 1):
        season = season_name(year)
        if "football-data" in sources:
            records = football_data.fetch(year, registry)
            upsert(session, Match, records, ["season", "home_team_id", "away_team_id"])
            session.flush()
        matches = session.scalars(select(Match).where(Match.season == season)).all()
        if not matches:
            raise SourceSchemaError(f"Load Football-Data first: {season}")
        if "understat" in sources:
            by_pair = {(m.home_team_id, m.away_team_id): m for m in matches}
            stats = understat.fetch(year, registry)
            for row in stats:
                match = by_pair.get((row["home_team_id"], row["away_team_id"]))
                if match is None:
                    raise SourceSchemaError(f"Unmatched Understat club pair {season}: {row}")
                # Compare calendar dates only: Understat's naive times have no trusted timezone contract.
                local_day = match.kickoff_utc.astimezone(football_data.LONDON).date()
                if abs((row["date"] - local_day).days) > 1:
                    raise SourceSchemaError(f"Understat fixture date mismatch: match {match.id}")
                for key, value in row.items():
                    if key.startswith(("home_", "away_")) and key not in {"home_team_id", "away_team_id"}:
                        setattr(match, key, value)
        if "fpl" in sources and year >= 2016:
            rows = [{c.name: getattr(m, c.name) for c in Match.__table__.columns} for m in matches]
            records = fpl.fetch_history(year, registry, rows)
            # Source occasionally repeats rows: collapse only byte-equivalent identities, reject conflicting values.
            unique = {}
            for row in records:
                key = (row["season"], row["player_id"], row["fixture_id"])
                if key in unique and unique[key] != row:
                    raise SourceSchemaError(f"Conflicting FPL duplicate {key}")
                unique[key] = row
            upsert(session, PlayerGWStat, list(unique.values()), ["season", "player_id", "fixture_id"])
        summary[season] = len(matches)
        log.info("Loaded %s: %d matches", season, len(matches))
    return summary


def ingest_live(session: Session) -> dict:
    """Refresh fixtures and availability; existing result statistics stay intact."""
    registry = seed_teams(session)
    fixtures, availability, _ = fpl.fetch_live(registry)
    # Never overwrite a completed result with transient live scores.
    for row in fixtures:
        if not row["is_finished"]:
            for field in ("fthg", "ftag", "ftr"):
                row.pop(field, None)
            existing = session.scalar(
                select(Match).where(
                    Match.season == row["season"],
                    Match.home_team_id == row["home_team_id"],
                    Match.away_team_id == row["away_team_id"],
                )
            )
            if existing is not None and existing.is_finished:
                # Transient lag in FPL's finished flag must not downgrade a final FD result.
                row.pop("is_finished")
    upsert(session, Match, fixtures, ["season", "home_team_id", "away_team_id"])
    upsert(session, PlayerAvailability, availability, ["season", "player_id", "recorded_at"])
    return {"fixtures": len(fixtures), "availability": len(availability)}


def advisory_lock(session: Session, key: int = 77221002) -> None:
    """Prevent concurrent CLI/API ETL writers in different processes."""
    if not session.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": key}):
        raise PipelineBusyError("Another pipeline is running; retry after it completes")
