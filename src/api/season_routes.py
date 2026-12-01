"""All-season results, honest forecast provenance, EDA and version-aligned evaluation."""

import csv
import io
import json
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from src.api.schemas import PredictionOut
from src.config import get_settings
from src.db.models import FixtureLiveState, Match, PlayerGWStat, Prediction, Team
from src.db.session import get_session
from src.features.build import frame_for
from src.features.core import team_observations
from src.etl.common import utcnow
from src.fixtures import as_utc, next_gameweeks
from src.models.draws import draw_summary

router = APIRouter()
DB = Annotated[Session, Depends(get_session)]
Season = Annotated[str, Query(pattern=r"^20\d{2}-\d{2}$")]


def active_manifest() -> dict:
    """Read manifest without deserializing the ML estimators on every dashboard request."""
    root = get_settings().artifact_dir
    try:
        version = json.loads((root / "active.json").read_text(encoding="utf-8"))["version"]
        if "/" in version or "\\" in version or version in {".", ".."}:
            raise ValueError("Invalid active version")
        return json.loads((root / "models" / version / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(503, "No active trained model") from exc


def season_data(session: Session, season: str, scope: str = "season") -> dict:
    """Use forecasts from one active version; exact kickoff match invalidates rescheduled predictions."""
    try:
        manifest = active_manifest()
    except HTTPException:
        manifest = None
    home, away = aliased(Team), aliased(Team)
    games = session.execute(
        select(Match, home.canonical_name, away.canonical_name)
        .join(home, Match.home_team_id == home.id)
        .join(away, Match.away_team_id == away.id)
        .where(Match.season == season)
        .order_by(Match.kickoff_utc, Match.id)
    ).all()
    now = utcnow()
    states = {
        row.match_id: row
        for row in session.scalars(select(FixtureLiveState).join(Match).where(Match.season == season))
    }
    live_ids = {
        key
        for key, state in states.items()
        if state.started
        and not state.finished
        and not state.finished_provisional
        and (now - as_utc(state.fixture_kickoff_utc)).total_seconds() < 21600
    }
    weeks = next_gameweeks([row[0] for row in games], now, live_ids)
    season_total = len(games)
    if scope == "upcoming":
        games = [row for row in games if row[0].gameweek in weeks or row[0].id in live_ids]
    elif scope == "results":
        games = [
            row
            for row in reversed(games)
            if row[0].is_finished
            or (
                row[0].id in states
                and (states[row[0].id].finished or states[row[0].id].finished_provisional)
                and as_utc(states[row[0].id].fixture_kickoff_utc) == as_utc(row[0].kickoff_utc)
            )
        ]
    forecasts = {}
    if manifest is not None:
        ids = [row[0].id for row in games]
        if ids:
            predictions = session.scalars(
                select(Prediction)
                .where(Prediction.match_id.in_(ids), Prediction.model_version == manifest["version"])
                .order_by(Prediction.created_at.desc())
            ).all()
            for row in predictions:
                forecasts.setdefault(row.match_id, row)
    rows = []
    for game, h, a in games:
        state = states.get(game.id)
        if state and as_utc(state.fixture_kickoff_utc) != as_utc(game.kickoff_utc):
            state = None
        status = "finished" if game.is_finished else "scheduled"
        live_score = None
        if state is not None:
            age = max(0.0, (now - as_utc(state.observed_at)).total_seconds())
            status = (
                "finished"
                if game.is_finished
                else "provisional"
                if state.finished or state.finished_provisional
                else "in_progress"
                if state.started
                else "scheduled"
            )
            live_score = dict(
                home=state.home_score,
                away=state.away_score,
                minutes=state.elapsed_minutes,
                observed_at=state.observed_at,
                stale=age > 180,
                source="FPL",
            )
        prediction = forecasts.get(game.id)
        if prediction and (
            (
                prediction.fixture_kickoff_utc is not None
                and pd.to_datetime(prediction.fixture_kickoff_utc, utc=True)
                != pd.to_datetime(game.kickoff_utc, utc=True)
            )
            or pd.to_datetime(prediction.as_of, utc=True) >= pd.to_datetime(game.kickoff_utc, utc=True)
        ):
            prediction = None
        winner = (
            None
            if prediction is None
            else ("H", "D", "A")[
                int(np.argmax([prediction.prob_home, prediction.prob_draw, prediction.prob_away]))
            ]
        )
        score = None
        if prediction is not None:
            score = list(map(int, np.unravel_index(np.argmax(prediction.score_matrix), (6, 6))))
        provisional_outcome = None
        if (
            status == "provisional"
            and state is not None
            and state.home_score is not None
            and state.away_score is not None
        ):
            provisional_outcome = (
                "H"
                if state.home_score > state.away_score
                else "A"
                if state.away_score > state.home_score
                else "D"
            )
        rows.append(
            dict(
                id=game.id,
                season=season,
                gameweek=game.gameweek,
                kickoff_utc=game.kickoff_utc,
                home_team=h,
                away_team=a,
                is_finished=game.is_finished,
                match_status=status,
                live_score=live_score,
                fthg=game.fthg,
                ftag=game.ftag,
                ftr=game.ftr,
                prediction=PredictionOut.model_validate(prediction).model_dump(mode="json")
                if prediction
                else None,
                prediction_status="missing" if prediction is None else prediction.prediction_kind,
                predicted_outcome=winner,
                predicted_score=score,
                correct=(winner == game.ftr) if winner and game.is_finished else None,
                provisional_outcome=provisional_outcome,
                provisional_correct=(winner == provisional_outcome)
                if winner and provisional_outcome
                else None,
                market_probabilities=None,
                market_source=None,
            )
        )
    evaluated = [row for row in rows if row["correct"] is not None]
    return dict(
        season=season,
        model_version=manifest["version"] if manifest else None,
        champion=manifest.get("champion") if manifest else None,
        scope=scope,
        upcoming_gameweeks=weeks,
        season_total=season_total,
        source_checked_at=max((row.observed_at for row in states.values()), default=None),
        server_time=now,
        refresh_seconds=30,
        summary=dict(
            total=len(rows),
            finished=sum(row["is_finished"] for row in rows),
            predicted=sum(row["prediction"] is not None for row in rows),
            evaluated=len(evaluated),
            correct=sum(row["correct"] for row in evaluated),
            accuracy=sum(row["correct"] for row in evaluated) / len(evaluated) if evaluated else None,
        ),
        fixtures=rows,
    )


@router.get("/fixtures/season")
def all_fixtures(session: DB, season: Season = "2026-27") -> dict:
    """Every scheduled fixture, including played matches and real score comparisons."""
    return season_data(session, season)


@router.get("/fixtures/match-centre")
def match_centre(
    session: DB, season: Season = "2026-27", scope: Literal["upcoming", "results"] = "upcoming"
) -> dict:
    """Two imminent rounds plus actual in-progress games; archive exposes completed games only."""
    return season_data(session, season, scope)


@router.get("/analytics/draws")
def draw_diagnostics() -> dict:
    """Validation-only investigation; never alter probabilities just to produce more X labels."""
    manifest = active_manifest()
    path = get_settings().artifact_dir / "diagnostics" / f"{manifest['version']}_draw_validation.json"
    if not path.exists():
        raise HTTPException(404, "Draw validation audit is not available yet")
    report = json.loads(path.read_text(encoding="utf-8"))
    for name in ("baseline", "candidate"):
        report[name]["draw"] = draw_summary(report[name])
    return report


@router.get("/analytics/evaluation")
def evaluation(season: Season = "2026-27") -> dict:
    """Only the active model's report, so a new model never inherits old accuracy numbers."""
    manifest = active_manifest()
    path = get_settings().artifact_dir / "evaluations" / f"{manifest['version']}_{season}.json"
    if not path.exists():
        raise HTTPException(404, "Evaluation is not calculated for this model and season")
    report = json.loads(path.read_text(encoding="utf-8"))
    for score in list(report["models"].values()) + [report["selected"]]:
        score["draw"] = draw_summary(score)
    return report


@router.get("/analytics/eda")
def eda(session: DB, season: Season = "2026-27") -> dict:
    """Describe real observations; completed-fixture denominators exclude future matches."""
    matches = frame_for(session, Match)
    if matches.empty:
        raise HTTPException(404, "No source data loaded")
    completed = matches[matches.is_finished].copy()
    selected = completed[completed.season.eq(season)]
    goals = np.r_[selected.fthg.to_numpy(float), selected.ftag.to_numpy(float)]
    histogram = [
        dict(goals=i, count=int((goals == i).sum()))
        for i in range(int(max(6, goals.max() if len(goals) else 6)) + 1)
    ]
    outcomes = [dict(outcome=label, count=int(selected.ftr.eq(label).sum())) for label in ["H", "D", "A"]]
    seasons = []
    for name, group in completed.groupby("season", sort=True):
        seasons.append(
            dict(
                season=name,
                n=len(group),
                goals_per_match=float((group.fthg + group.ftag).mean()),
                home_goals=float(group.fthg.mean()),
                away_goals=float(group.ftag.mean()),
                home_win_rate=float(group.ftr.eq("H").mean()),
                draw_rate=float(group.ftr.eq("D").mean()),
            )
        )
    columns = ["fthg", "ftag", "home_xg", "away_xg", "home_sot", "away_sot", "home_ppda", "away_ppda"]
    missing = [
        dict(
            field=name,
            missing=int(selected[name].isna().sum()),
            total=len(selected),
            fraction=float(selected[name].isna().mean()) if len(selected) else None,
        )
        for name in columns
    ]
    total_players = session.scalar(select(func.count()).select_from(PlayerGWStat))
    stats = pd.read_sql(select(PlayerGWStat).where(PlayerGWStat.season == season), session.connection())
    for column in ("kickoff_utc", "stats_available_at"):
        stats[column] = pd.to_datetime(stats[column], utc=True)
    if not stats.empty:
        p = stats[stats.season.eq(season)]
        totals = team_observations(p)
        aggregate = []
        names = {team.id: team.canonical_name for team in session.scalars(select(Team))}
        for team, group in totals.groupby("team_id"):
            sides = selected[
                ((selected.home_team_id == team) | (selected.away_team_id == team))
                & selected.fpl_fixture_id.isin(group.fixture_id)
            ]
            actual = sum(row.fthg if row.home_team_id == team else row.ftag for row in sides.itertuples())
            xg = group.fpl_xg.sum(min_count=1)
            aggregate.append(
                dict(
                    team=names[int(team)],
                    matches=len(sides),
                    fpl_xg=float(xg) if pd.notna(xg) else None,
                    goals=int(actual),
                    xg_matches=int(group.fpl_xg.notna().sum()),
                )
            )
    else:
        aggregate = []
    return dict(
        season=season,
        completed=len(selected),
        outcomes=outcomes,
        goal_histogram=histogram,
        seasons=seasons,
        missing=missing,
        team_xg=aggregate,
        player_records=int(total_players),
        source="FPL actual fixture history; xG aggregates are FPL, not Understat",
        notes=[
            "Historical injury snapshots are unavailable",
            "Unplayed matches are excluded from EDA goal/outcome denominators",
            "Retrospective EDA never changes the frozen model parameters",
        ],
    )


@router.get("/analytics/predictions.csv")
def export_csv(session: DB, season: Season = "2026-27"):
    """Export the actual dashboard comparison with provenance and model version."""
    result = season_data(session, season)
    output = io.StringIO()
    fields = [
        "season",
        "gameweek",
        "kickoff_utc",
        "home_team",
        "away_team",
        "fthg",
        "ftag",
        "ftr",
        "predicted_outcome",
        "correct",
        "match_status",
        "provisional_outcome",
        "provisional_correct",
        "prob_home",
        "prob_draw",
        "prob_away",
        "prediction_kind",
        "model_version",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in result["fixtures"]:
        prediction = row["prediction"] or {}
        writer.writerow({name: row.get(name, prediction.get(name)) for name in fields})
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="pitchpulse-{season}.csv"'},
    )
