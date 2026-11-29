"""Reproduce the complete season workflow without tuning on 2026 results."""

import argparse
import logging

from src.db.migrate import migrate
from src.db.models import Prediction
from src.db.session import session_factory
from src.etl.fpl_results import bootstrap_history
from src.etl.fpl_live_history import refresh_player_history
from src.etl.pipeline import ingest_live, advisory_lock
from src.features.build import load_data, frame_for
from src.models.artifacts import load_bundle, promote
from src.models.season import train_season, evaluate_season, score_season


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce FPL season analysis and saved predictions")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    migrate()
    bootstrap_history()
    with session_factory().begin() as session:
        advisory_lock(session)
        ingest_live(session)
    refresh_player_history()
    with session_factory()() as session:
        matches, players, _ = load_data(session)
    try:
        _, manifest = load_bundle()
        if args.retrain or manifest.get("feature_version") != "pit-fpl-v2":
            raise FileNotFoundError
        version = manifest["version"]
    except FileNotFoundError:
        version = train_season(matches, players, args.trials)
        evaluate_season(matches, players, "2025-26", version)
        promote(version)
    for season in ["2025-26", "2026-27"]:
        with session_factory().begin() as session:
            advisory_lock(session)
            score_season(session, season, explain=not args.no_shap and season == "2026-27")
        with session_factory()() as session:
            persisted = frame_for(session, Prediction)
        report = evaluate_season(matches, players, season, version, persisted)
        print(season, report["selected"]["log_loss"], report["selected"]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
