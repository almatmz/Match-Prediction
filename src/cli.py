"""Operational command line: explicit data, model selection, evaluation and promotion."""

import argparse
import json
import logging
from datetime import timedelta

from sqlalchemy import select, text

from src.config import get_settings
from src.db.migrate import migrate
from src.db.models import Match, MatchFeature
from src.db.session import engine, session_factory
from src.etl.common import current_season, utcnow
from src.etl.pipeline import advisory_lock, ingest_history, ingest_live, seed_teams
from src.features.build import FEATURE_VERSION, build_features, json_features, load_data
from src.models.artifacts import promote


def parser() -> argparse.ArgumentParser:
    """Build a discoverable CLI with safe explicit season/source controls."""
    root = argparse.ArgumentParser(description="PitchPulse ML operations")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Apply immutable migrations and seed teams")
    ingest = commands.add_parser("ingest", help="Load historical data; fails loudly on source errors")
    ingest.add_argument("--from-season", type=int, default=2014)
    ingest.add_argument("--to-season", type=int, default=current_season())
    ingest.add_argument("--sources", default="football-data,understat,fpl")
    commands.add_parser("live", help="Capture actual current fixtures and availability")
    archived = commands.add_parser(
        "import-understat", help="Import a verified soccerdata wide-schema CSV export"
    )
    archived.add_argument("--file", required=True)
    commands.add_parser("features", help="Build and persist the point-in-time feature table")
    commands.add_parser(
        "refresh-player-history", help="Fill current-season mirror lag with official FPL player histories"
    )
    history = commands.add_parser(
        "bootstrap-history", help="Load FPL results and player history without Understat"
    )
    history.add_argument("--from-season", type=int, default=2016)
    history.add_argument("--to-season", type=int, default=2026)
    history.add_argument("--force", action="store_true")
    season_train = commands.add_parser(
        "train-season", help="Tune on 2024/25; keep 2025/26 and 2026/27 untouched"
    )
    season_train.add_argument("--trials", type=int, default=40)
    season_eval = commands.add_parser(
        "evaluate-season", help="Evaluate a frozen model on a complete or ongoing season"
    )
    season_eval.add_argument("--season", default="2026-27")
    season_eval.add_argument("--version")
    season_score = commands.add_parser(
        "score-season", help="Precompute historical and future season forecasts"
    )
    season_score.add_argument("--season", default="2026-27")
    season_score.add_argument("--no-shap", action="store_true")
    training = commands.add_parser("train", help="Train a candidate; does not activate it")
    training.add_argument("--trials", type=int, default=40)
    training.add_argument("--calibration", choices=["sigmoid", "isotonic"], default="sigmoid")
    training.add_argument("--profile", choices=["benchmark", "live"], default="benchmark")
    training.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Explicit incomplete-source experiment; recorded in manifest",
    )
    testing = commands.add_parser("backtest", help="Run the fixed 2024/25–2025/26 holdout")
    testing.add_argument("--version", required=True)
    promotion = commands.add_parser("promote", help="Atomically activate a verified local candidate")
    promotion.add_argument("--version")
    predictions = commands.add_parser("predict-upcoming", help="Generate saved forecasts for the dashboard")
    predictions.add_argument("--days", type=int, default=7)
    predictions.add_argument(
        "--no-shap", action="store_true", help="Explicitly disable expensive explanations"
    )
    commands.add_parser("refresh", help="Run a serialized refresh and report its durable status")
    serve = commands.add_parser("serve", help="Migrate, seed and start a single API/scheduler process")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    return root


def main() -> None:
    """Commands exit nonzero on errors so CI/schedulers do not report false success."""
    args = parser().parse_args()
    logging.basicConfig(
        level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.command == "bootstrap-history":
        from src.etl.fpl_results import bootstrap_history

        print(json.dumps(bootstrap_history(args.from_season, args.to_season, args.force), indent=2))
        return
    if args.command == "refresh-player-history":
        from src.etl.fpl_live_history import refresh_player_history

        print(json.dumps(refresh_player_history(), indent=2))
        return
    if args.command == "score-season":
        from src.models.season import score_season

        with session_factory().begin() as session:
            advisory_lock(session)
            print(json.dumps(score_season(session, args.season, not args.no_shap), indent=2))
        return
    if args.command in {"init", "serve"}:
        migrate()
        with session_factory().begin() as session:
            seed_teams(session)
        if args.command == "init":
            print("Database migrated; team registry loaded")
            return
        import uvicorn

        # A previous process may have stopped during a background job. No false running state survives restart.
        with engine().begin() as connection:
            connection.execute(
                text(
                    "UPDATE pipeline_runs SET status='interrupted', finished_at=now() WHERE status IN ('queued','running')"
                )
            )
        uvicorn.run("src.api.main:app", host=args.host, port=args.port, workers=1)
        return
    if args.command == "promote":
        print(promote(args.version))
        return
    if args.command == "refresh":
        from src.api.jobs import run_refresh
        from src.db.models import PipelineRun
        from uuid import uuid4

        run_id = str(uuid4())
        run_refresh(run_id)
        with session_factory()() as session:
            run = session.get(PipelineRun, run_id)
            print(
                json.dumps({"id": run.id, "status": run.status, "details": run.details}, ensure_ascii=False)
            )
            if run.status != "succeeded":
                raise SystemExit(1)
        return
    if args.command == "import-understat":
        import pandas as pd
        from src.etl.understat import normalize
        from src.etl.common import season_name

        with session_factory().begin() as session:
            advisory_lock(session)
            registry = seed_teams(session)
            records = normalize(pd.read_csv(args.file), registry)
            for row in records:
                match = session.scalar(
                    select(Match).where(
                        Match.season == season_name(row["season_start"]),
                        Match.home_team_id == row["home_team_id"],
                        Match.away_team_id == row["away_team_id"],
                    )
                )
                if match is None:
                    raise ValueError("Archive fixture not matched to Football-Data")
                if abs((row["date"] - match.kickoff_utc.date()).days) > 1:
                    raise ValueError("Archive fixture date mismatch")
                for key in (
                    "home_xg",
                    "away_xg",
                    "home_npxg",
                    "away_npxg",
                    "home_ppda",
                    "away_ppda",
                    "home_deep",
                    "away_deep",
                ):
                    setattr(match, key, row[key])
        print(f"Imported {len(records)} verified Understat match rows")
        return
    if args.command in {"ingest", "live"}:
        with session_factory().begin() as session:
            advisory_lock(session)
            if args.command == "live":
                result = ingest_live(session)
            else:
                sources = set(args.sources.split(","))
                if not sources <= {"football-data", "understat", "fpl"} or not sources:
                    raise ValueError("Sources: football-data,understat,fpl")
                if not 2014 <= args.from_season <= args.to_season <= current_season():
                    raise ValueError("Invalid season range")
                result = ingest_history(session, args.from_season, args.to_season, sources)
        print(json.dumps(result))
        return
    if args.command == "predict-upcoming":
        from src.models.predict import forecast

        with session_factory().begin() as session:
            advisory_lock(session)
            now = utcnow()
            ids = list(
                session.scalars(
                    select(Match.id)
                    .where(
                        Match.is_finished.is_(False),
                        Match.kickoff_utc > now,
                        Match.kickoff_utc < now + timedelta(days=args.days),
                    )
                    .order_by(Match.kickoff_utc)
                )
            )
            for match_id in ids:
                prediction = forecast(session, match_id, explain=not args.no_shap)
                print(
                    f"match={match_id} H/D/A={prediction.prob_home:.4f}/{prediction.prob_draw:.4f}/{prediction.prob_away:.4f}"
                )
        return
    # Repeatable read ensures the three tables are one coherent dataset snapshot.
    with session_factory().begin() as session:
        session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        data = load_data(session)
    if args.command == "train-season":
        from src.models.season import train_season

        print(train_season(data[0], data[1], trials=args.trials))
        return
    if args.command == "evaluate-season":
        from src.models.season import evaluate_season
        from src.models.artifacts import load_bundle

        _, manifest = load_bundle(args.version)
        from src.features.build import frame_for
        from src.db.models import Prediction

        with session_factory()() as session:
            persisted = frame_for(session, Prediction)
        result = evaluate_season(data[0], data[1], args.season, manifest["version"], persisted)
        print(
            json.dumps(
                {key: result[key] for key in ("season", "model_version", "champion", "n", "selected")},
                indent=2,
            )
        )
        return
    if args.command == "train":
        from src.models.train import train

        if args.trials < 1:
            raise ValueError("trials must be positive")
        print(
            train(
                *data,
                trials=args.trials,
                calibration=args.calibration,
                profile=args.profile,
                allow_incomplete=args.allow_incomplete,
            )
        )
    elif args.command == "backtest":
        from src.models.backtest import backtest

        print(json.dumps(backtest(*data, version=args.version), indent=2, ensure_ascii=False))
    elif args.command == "features":
        features = build_features(*data)
        with session_factory().begin() as session:
            for match_id, row in features.iterrows():
                session.merge(
                    MatchFeature(
                        match_id=int(match_id),
                        feature_version=FEATURE_VERSION,
                        features_json=json_features(row),
                        created_at=utcnow(),
                    )
                )
        print(f"Stored {len(features)} matches x {len(features.columns)} features")


if __name__ == "__main__":
    main()
