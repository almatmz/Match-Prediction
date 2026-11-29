"""One feature contract shared by offline training, backtests and API inference."""

from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config.teams import TeamRegistry
from src.db.models import Match, PlayerAvailability, PlayerGWStat
from src.features.elo import elo_features
from src.features.rolling import rolling_features
from src.features.squad_strength import squad_features

FEATURE_VERSION = "pit-v1"
OUTCOMES = {"H": 0, "D": 1, "A": 2}


def frame_for(session: Session, model) -> pd.DataFrame:
    """Materialize named columns, preserving schema for empty tables."""
    frame = pd.read_sql(select(model), session.connection())
    for column in ("kickoff_utc", "stats_available_at", "recorded_at"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def build_features(
    matches: pd.DataFrame,
    players: pd.DataFrame | None = None,
    availability: pd.DataFrame | None = None,
    as_of: datetime | None = None,
    query_ids: list[int] | None = None,
) -> pd.DataFrame:
    """Return numeric X only. Targets, ids, season and postmatch values are never feature columns."""
    if matches.empty:
        raise ValueError("No matches: ingest data first")
    if matches.id.duplicated().any():
        raise ValueError("Duplicate match ids")
    matches = matches.copy()
    for column in ("kickoff_utc", "stats_available_at"):
        matches[column] = pd.to_datetime(matches[column], utc=True)
    if (matches.stats_available_at <= matches.kickoff_utc).any():
        raise ValueError("Stats must become available strictly after kickoff")
    queries = matches if query_ids is None else matches[matches.id.isin(query_ids)]
    queries = queries[["id", "season", "kickoff_utc", "home_team_id", "away_team_id"]].copy()
    queries["cutoff"] = queries.kickoff_utc
    if as_of is not None:
        stamp = pd.Timestamp(as_of)
        if stamp.tzinfo is None:
            raise ValueError("as_of must be timezone aware")
        queries["cutoff"] = queries.cutoff.clip(upper=stamp)
    players = players if players is not None else pd.DataFrame()
    availability = availability if availability is not None else pd.DataFrame()
    result = pd.concat(
        [
            elo_features(matches, queries),
            rolling_features(matches, queries, TeamRegistry()),
            squad_features(queries, players, availability),
        ],
        axis=1,
    )
    result = result.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
    if result.columns.duplicated().any():
        raise ValueError("Duplicate feature names")
    return result


def load_data(session: Session) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read all sources inside one database transaction for a consistent snapshot."""
    return frame_for(session, Match), frame_for(session, PlayerGWStat), frame_for(session, PlayerAvailability)


def json_features(row: pd.Series) -> dict:
    """PostgreSQL JSONB rejects NaN: represent missingness explicitly as null."""
    return {str(k): float(v) if pd.notna(v) else None for k, v in row.items()}
