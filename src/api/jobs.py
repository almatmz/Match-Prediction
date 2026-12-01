"""Single-process scheduler with cross-process PostgreSQL serialization."""

import logging
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import func, or_, select

from src.db.models import Match, PipelineRun
from src.db.session import session_factory
from src.etl.common import current_season, season_name, utcnow
from src.etl.pipeline import advisory_lock, ingest_history, ingest_live
from src.models.predict import forecast
from src.models.artifacts import load_bundle

log = logging.getLogger(__name__)


def run_refresh(run_id: str | None = None) -> None:
    """ETL and predictions commit together; error state commits separately.

    No automatic retraining: serving artifacts change only through explicit promotion.
    """
    run_id = run_id or str(uuid4())
    with session_factory().begin() as session:
        if session.get(PipelineRun, run_id) is None:
            session.add(PipelineRun(id=run_id, status="queued", started_at=utcnow(), details={}))
    with session_factory().begin() as session:
        session.get(PipelineRun, run_id).status = "running"
    try:
        with session_factory().begin() as session:
            advisory_lock(session)
            run = session.get(PipelineRun, run_id)
            year = current_season()
            errors, source_results = {}, {}
            try:
                _, manifest = load_bundle()
                core_profile = manifest.get("feature_version") == "pit-fpl-v2"
            except FileNotFoundError:
                core_profile = False
            operations = {
                "live": lambda: ingest_live(session),
                "football-data": lambda: ingest_history(session, year, year, {"football-data"}),
                "understat": lambda: ingest_history(session, year, year, {"understat"}),
                "fpl": lambda: ingest_history(session, year, year, {"fpl"}),
            }
            if core_profile:
                from src.etl.fpl_results import ingest_fpl_season
                from src.etl.fpl_live_history import refresh_player_history
                from src.config.teams import TeamRegistry

                operations = {
                    "live": lambda: ingest_live(session),
                    "fpl_history": lambda: ingest_fpl_season(session, year, TeamRegistry()),
                    "fpl_official": lambda: refresh_player_history(session=session),
                }
            # Independent source savepoints preserve genuine availability observations
            # even while Understat is under maintenance. Partial success is explicit.
            for name, operation in operations.items():
                try:
                    with session.begin_nested():
                        source_results[name] = operation()
                except Exception as exc:
                    log.exception("Refresh source %s failed", name)
                    errors[name] = type(exc).__name__
            now = utcnow()
            upcoming = session.scalars(
                select(Match)
                .where(
                    Match.is_finished.is_(False),
                    Match.kickoff_utc > now,
                    Match.kickoff_utc < now + timedelta(days=7),
                )
                .order_by(Match.kickoff_utc)
            ).all()
            n = 0
            model_missing = False
            if core_profile:
                from src.models.season import score_season, evaluate_season
                from src.features.build import load_data
                from src.etl.common import season_name

                from src.fixtures import as_utc, next_gameweeks
                from src.db.models import FixtureLiveState

                games = session.scalars(select(Match).where(Match.season == season_name(year))).all()
                live_ids = set(
                    session.scalars(
                        select(FixtureLiveState.match_id).where(
                            FixtureLiveState.started.is_(True),
                            FixtureLiveState.finished.is_(False),
                            FixtureLiveState.finished_provisional.is_(False),
                            FixtureLiveState.fixture_kickoff_utc > now - timedelta(hours=6),
                        )
                    )
                )
                weeks = next_gameweeks(games, now, live_ids)
                ids = [
                    g.id
                    for g in games
                    if g.gameweek in weeks and as_utc(g.kickoff_utc) > now and not g.is_finished
                ]
                if ids:
                    generated = score_season(session, season_name(year), match_ids=ids)
                    n = sum(generated["counts"].values())
                matches, players, _ = load_data(session)
                from src.features.build import frame_for
                from src.db.models import Prediction

                session.flush()
                evaluate_season(
                    matches, players, season_name(year), manifest["version"], frame_for(session, Prediction)
                )
                upcoming = []
            for match in upcoming:
                try:
                    with session.begin_nested():
                        forecast(session, match.id)
                    n += 1
                except FileNotFoundError:
                    model_missing = True
                    break
                except Exception as exc:
                    log.exception("Forecast failed for match %s", match.id)
                    errors[f"prediction_{match.id}"] = type(exc).__name__
            run.status = "partial" if errors else "succeeded"
            run.finished_at = utcnow()
            run.details = {
                "sources": source_results,
                "errors": errors,
                "predictions": n,
                "model_missing": model_missing,
            }
    except Exception as exc:
        log.exception("Pipeline %s failed", run_id)
        with session_factory().begin() as session:
            run = session.get(PipelineRun, run_id)
            run.status = "failed"
            run.finished_at = utcnow()
            # Persist a safe diagnostic, never connection URLs/credentials from exception strings.
            run.details = {
                "error_type": type(exc).__name__,
                "message": "See API/CLI logs for source diagnostics",
            }


def scheduled_refresh() -> None:
    """Check each minute, do hourly work near games and daily work between rounds.

    A busy/failed attempt does not advance the successful-refresh timestamp, so
    startup contention is retried next minute rather than postponed for an hour.
    """
    with session_factory()() as session:
        now = utcnow()
        refreshed = session.scalar(
            select(func.max(PipelineRun.finished_at)).where(PipelineRun.status.in_(["succeeded", "partial"]))
        )
        from src.fixtures import as_utc

        if refreshed is not None and now - as_utc(refreshed) < timedelta(hours=1):
            return
        match = session.scalar(
            select(Match.id)
            .where(
                Match.season == season_name(current_season(now)),
                Match.kickoff_utc < now + timedelta(hours=24),
                or_(Match.is_finished.is_(False), Match.kickoff_utc > now - timedelta(hours=8)),
            )
            .limit(1)
        )
    if match is not None or refreshed is None or now - as_utc(refreshed) >= timedelta(days=1):
        run_refresh()
