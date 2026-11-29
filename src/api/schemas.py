"""Public API types, with explicit unavailable/stale predictions."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    match_id: int = Field(gt=0)
    explain: bool = True


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    match_id: int
    model_version: str
    prob_home: float
    prob_draw: float
    prob_away: float
    lambda_home: float
    lambda_away: float
    score_matrix: list[list[float]]
    matrix_tail_mass: float
    markets: dict[str, float]
    shap_top_factors: dict
    as_of: datetime
    created_at: datetime
    prediction_kind: str = "live"
    fixture_kickoff_utc: datetime | None = None
    component_probabilities: dict[str, list[float]] = {}


class FixtureOut(BaseModel):
    id: int
    season: str
    gameweek: int | None
    kickoff_utc: datetime
    home_team: str
    away_team: str
    prediction: PredictionOut | None
    prediction_status: str
    market_probabilities: list[float] | None = None
    market_source: str | None = None


class PipelineRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    status: str
    started_at: datetime
    finished_at: datetime | None
    details: dict
