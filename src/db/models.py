"""Database entities, including provenance needed for point-in-time joins."""

from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, JSON, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

Json = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    """Shared declarative base."""


class Team(Base):
    __tablename__ = "teams"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    canonical_name: Mapped[str] = mapped_column(String(80), unique=True)
    fd_name: Mapped[str] = mapped_column(String(80), unique=True)
    understat_name: Mapped[str] = mapped_column(String(80))
    fpl_code: Mapped[int] = mapped_column(unique=True)
    stadium_name: Mapped[str] = mapped_column(String(120))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)


class Match(Base):
    __tablename__ = "matches"
    __table_args__ = (
        UniqueConstraint("season", "home_team_id", "away_team_id"),
        CheckConstraint("home_team_id <> away_team_id"),
        CheckConstraint("fthg IS NULL OR fthg >= 0"),
        CheckConstraint("ftag IS NULL OR ftag >= 0"),
        CheckConstraint("NOT is_finished OR (fthg IS NOT NULL AND ftag IS NOT NULL AND ftr IS NOT NULL)"),
        CheckConstraint("ftr IS NULL OR ftr IN ('H','D','A')"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    season: Mapped[str] = mapped_column(String(7), index=True)
    gameweek: Mapped[int | None]
    kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    kickoff_precision: Mapped[str] = mapped_column(String(10), default="minute")
    stats_available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    fpl_fixture_id: Mapped[int | None]
    fthg: Mapped[int | None]
    ftag: Mapped[int | None]
    ftr: Mapped[str | None] = mapped_column(String(1))
    home_xg: Mapped[float | None]
    away_xg: Mapped[float | None]
    home_npxg: Mapped[float | None]
    away_npxg: Mapped[float | None]
    home_deep: Mapped[float | None]
    away_deep: Mapped[float | None]
    home_shots: Mapped[float | None]
    away_shots: Mapped[float | None]
    home_sot: Mapped[float | None]
    away_sot: Mapped[float | None]
    home_ppda: Mapped[float | None]
    away_ppda: Mapped[float | None]
    odds_home: Mapped[float | None]
    odds_draw: Mapped[float | None]
    odds_away: Mapped[float | None]
    odds_source: Mapped[str | None] = mapped_column(String(30))
    is_finished: Mapped[bool] = mapped_column(Boolean, default=False)


class FixtureLiveState(Base):
    """Observed FPL scoreboard; never an input to prematch features or model fitting."""

    __tablename__ = "fixture_live_states"
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), primary_key=True)
    fixture_kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    started: Mapped[bool] = mapped_column(Boolean)
    finished: Mapped[bool] = mapped_column(Boolean)
    finished_provisional: Mapped[bool] = mapped_column(Boolean)
    home_score: Mapped[int | None]
    away_score: Mapped[int | None]
    elapsed_minutes: Mapped[int | None]
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PlayerGWStat(Base):
    __tablename__ = "player_gw_stats"
    __table_args__ = (UniqueConstraint("season", "player_id", "fixture_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    season: Mapped[str] = mapped_column(String(7), index=True)
    gameweek: Mapped[int]
    fixture_id: Mapped[int]
    player_id: Mapped[int]
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    position: Mapped[int]
    minutes: Mapped[int]
    xg: Mapped[float | None]
    xa: Mapped[float | None]
    ict_index: Mapped[float | None]
    chance_of_playing: Mapped[int | None]
    kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    stats_available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PlayerAvailability(Base):
    __tablename__ = "player_availability"
    __table_args__ = (UniqueConstraint("season", "player_id", "recorded_at"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    season: Mapped[str] = mapped_column(String(7), index=True)
    player_id: Mapped[int]
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    position: Mapped[int]
    status: Mapped[str] = mapped_column(String(1))
    chance_of_playing: Mapped[int | None]
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class MatchFeature(Base):
    __tablename__ = "match_features"
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), primary_key=True)
    feature_version: Mapped[str] = mapped_column(String(80))
    features_json: Mapped[dict[str, Any]] = mapped_column(Json)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("match_id", "model_version", "as_of"),
        CheckConstraint(
            "prob_home >= 0 AND prob_home <= 1 AND prob_draw >= 0 AND prob_draw <= 1 AND prob_away >= 0 AND prob_away <= 1"
        ),
        CheckConstraint("abs(prob_home + prob_draw + prob_away - 1) < 0.000001"),
        CheckConstraint("lambda_home > 0 AND lambda_away > 0"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), index=True)
    model_version: Mapped[str] = mapped_column(String(80))
    prob_home: Mapped[float]
    prob_draw: Mapped[float]
    prob_away: Mapped[float]
    lambda_home: Mapped[float]
    lambda_away: Mapped[float]
    score_matrix: Mapped[list] = mapped_column(Json)
    shap_top_factors: Mapped[dict] = mapped_column(Json)
    markets: Mapped[dict] = mapped_column(Json)
    matrix_tail_mass: Mapped[float]
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    prediction_kind: Mapped[str] = mapped_column(String(20), default="live")
    fixture_kickoff_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    component_probabilities: Mapped[dict] = mapped_column(Json, default=dict)


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(20))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    details: Mapped[dict] = mapped_column(Json)
