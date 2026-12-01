"""Read API plus authenticated CPU-intensive prediction/refresh operations."""

import hmac
import json
import logging
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Annotated
from uuid import uuid4

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, aliased

from src.api.jobs import run_refresh, scheduled_refresh
from src.etl.live_scores import scheduled_scores
from src.api.season_routes import router as season_router
from src.api.schemas import FixtureOut, PipelineRunOut, PredictionOut, PredictRequest
from src.config import get_settings
from src.db.models import Match, PipelineRun, Prediction, Team
from src.db.session import get_session
from src.etl.common import utcnow
from src.etl.common import SourceUnavailableError
from src.models.artifacts import load_bundle
from src.models.predict import forecast

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """One Uvicorn worker owns one optional scheduler, jobs are DB-serialized."""
    scheduler = None
    if get_settings().scheduler_enabled:
        scheduler = BackgroundScheduler(timezone="UTC")
        scheduler.add_job(
            scheduled_refresh,
            "interval",
            minutes=1,
            id="refresh",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=300,
            next_run_time=utcnow(),
        )
        scheduler.add_job(
            scheduled_scores,
            "interval",
            seconds=60,
            id="scoreboard",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=60,
            next_run_time=utcnow(),
        )
        scheduler.start()
    yield
    if scheduler is not None:
        scheduler.shutdown(wait=False)


app = FastAPI(title="PitchPulse ML", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Admin-Token"],
)
app.include_router(season_router)
DB = Annotated[Session, Depends(get_session)]


def require_admin(x_admin_token: Annotated[str | None, Header()] = None) -> None:
    """Protect writes and expensive computations; disabled until a real token is set."""
    expected = get_settings().admin_token
    if len(expected) < 32 or expected.startswith("replace-"):
        raise HTTPException(503, "Configure ADMIN_TOKEN with at least 32 random characters")
    if x_admin_token is None or not hmac.compare_digest(expected, x_admin_token):
        raise HTTPException(401, "Invalid admin token")


@app.get("/health/live")
def live() -> dict:
    """Process liveness; does not imply DB or model readiness."""
    return {"status": "ok"}


@app.get("/health/ready")
def ready(session: DB) -> dict:
    """DB readiness is independent of whether a trained model is available."""
    try:
        session.execute(text("SELECT 1 FROM schema_migrations LIMIT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Database unavailable or migrations not applied") from exc
    return {"database": "ready", "model": (get_settings().artifact_dir / "active.json").exists()}


@app.get("/model")
def active_model() -> dict:
    """Expose model training dates and validation provenance, never serialized estimators."""
    try:
        _, manifest = load_bundle()
        return manifest
    except FileNotFoundError as exc:
        raise HTTPException(503, "No active model; ingest, train and promote") from exc


@app.get("/fixtures/upcoming", response_model=list[FixtureOut])
def upcoming(session: DB, days: int = Query(14, ge=1, le=60), limit: int = Query(50, ge=1, le=100)) -> list:
    """Scheduled future fixtures with the latest saved pre-match prediction."""
    home, away = aliased(Team), aliased(Team)
    now = utcnow()
    rows = session.execute(
        select(Match, home.canonical_name, away.canonical_name)
        .join(home, Match.home_team_id == home.id)
        .join(away, Match.away_team_id == away.id)
        .where(
            Match.is_finished.is_(False),
            Match.kickoff_utc > now,
            Match.kickoff_utc < now + timedelta(days=days),
        )
        .order_by(Match.kickoff_utc, Match.id)
        .limit(limit)
    ).all()
    result = []
    for match, home_name, away_name in rows:
        prediction = session.scalar(
            select(Prediction)
            .where(Prediction.match_id == match.id, Prediction.as_of < match.kickoff_utc)
            .order_by(Prediction.created_at.desc())
            .limit(1)
        )
        status = (
            "missing"
            if prediction is None
            else "stale"
            if prediction.as_of < now - timedelta(hours=48)
            else "ready"
        )
        # The four configured feeds do not guarantee a timestamped LIVE market. Historical closing prices are not a live quote.
        result.append(
            FixtureOut(
                id=match.id,
                season=match.season,
                gameweek=match.gameweek,
                kickoff_utc=match.kickoff_utc,
                home_team=home_name,
                away_team=away_name,
                prediction=PredictionOut.model_validate(prediction) if prediction else None,
                prediction_status=status,
            )
        )
    return result


@app.get("/predictions/{match_id}", response_model=PredictionOut)
def saved_prediction(match_id: int, session: DB):
    """Read a saved forecast; expensive generation uses authenticated POST /predict."""
    row = session.scalar(
        select(Prediction)
        .where(Prediction.match_id == match_id)
        .order_by(Prediction.created_at.desc())
        .limit(1)
    )
    if row is None:
        raise HTTPException(404, "No saved prediction for this fixture")
    return row


@app.post("/predict", response_model=PredictionOut, dependencies=[Depends(require_admin)])
def predict(request: PredictRequest, session: DB):
    """Generate and store one real forecast using the promoted local model."""
    try:
        isolation = "REPEATABLE READ" if session.get_bind().dialect.name == "postgresql" else "SERIALIZABLE"
        session.connection(execution_options={"isolation_level": isolation})
        result = forecast(session, request.match_id, explain=request.explain)
        session.commit()
        return result
    except LookupError as exc:
        session.rollback()
        raise HTTPException(404, str(exc)) from exc
    except FileNotFoundError as exc:
        session.rollback()
        raise HTTPException(503, "Model unavailable; train and promote") from exc
    except SourceUnavailableError as exc:
        session.rollback()
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        session.rollback()
        raise HTTPException(422, str(exc)) from exc


@app.get("/metrics/backtest")
def metrics() -> dict:
    """Latest audited benchmark report, with model version and coverage."""
    paths = list((get_settings().artifact_dir / "backtests").glob("*.json"))
    if not paths:
        raise HTTPException(404, "No backtest report. Run 'python -m src.cli backtest --version VERSION'")
    path = max(paths, key=lambda p: p.stat().st_mtime)
    return json.loads(path.read_text(encoding="utf-8"))


@app.post(
    "/pipeline/refresh", status_code=202, response_model=PipelineRunOut, dependencies=[Depends(require_admin)]
)
def refresh(background: BackgroundTasks, session: DB):
    """Queue a persisted job id. Cross-process serialization occurs in the worker."""
    run = PipelineRun(id=str(uuid4()), status="queued", started_at=utcnow(), details={})
    session.add(run)
    session.commit()
    background.add_task(run_refresh, run.id)
    return run


@app.get("/pipeline/runs/{run_id}", response_model=PipelineRunOut, dependencies=[Depends(require_admin)])
def run_status(run_id: str, session: DB):
    """Return durable job status; CLI can rerun interrupted work idempotently."""
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise HTTPException(404, "Pipeline run does not exist")
    return run
