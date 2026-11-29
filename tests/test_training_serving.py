"""End-to-end artifact promotion and serving on explicitly synthetic test data."""

from datetime import datetime, timezone

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db.models import Base, Match
from src.models.artifacts import load_bundle, promote
from src.models.train import train


def test_training_artifact_can_be_promoted_and_served(matches, tmp_path, monkeypatch):
    """Exercise the real train/calibrate/blend/save/load/predict path, with no fake estimator."""
    monkeypatch.setattr(get_settings(), "artifact_dir", tmp_path)
    blocks = [matches.copy()]
    for offset, day in enumerate(["2023-08-15T15:00Z", "2024-01-15T15:00Z", "2024-04-15T15:00Z"], start=1):
        block = matches.head(42).copy()
        block["id"] += offset * 100
        block["season"] = "2023-24"
        block["kickoff_utc"] = pd.Timestamp(day)
        block["stats_available_at"] = block.kickoff_utc + pd.Timedelta(hours=3)
        blocks.append(block)
    history = pd.concat(blocks, ignore_index=True)
    version = train(history, pd.DataFrame(), pd.DataFrame(), trials=1, allow_incomplete=True)
    assert not (tmp_path / "active.json").exists()
    assert promote(version) == version
    _, manifest = load_bundle()
    assert manifest["allow_incomplete"] and not manifest["data_quality"]["passed"]
    future = matches.iloc[[0]].copy()
    future["id"] = 1000
    future["season"] = "2024-25"
    future["kickoff_utc"] = pd.Timestamp("2024-08-16T15:00Z")
    future["stats_available_at"] = future.kickoff_utc + pd.Timedelta(hours=3)
    future["is_finished"] = False
    future[["fthg", "ftag", "ftr"]] = None
    all_matches = pd.concat([history, future], ignore_index=True)
    import src.models.predict as serving

    monkeypatch.setattr(serving, "load_data", lambda session: (all_matches, pd.DataFrame(), pd.DataFrame()))
    db = create_engine("sqlite://")
    Base.metadata.create_all(db)
    with Session(db) as session:
        session.add(
            Match(
                id=1000,
                season="2024-25",
                kickoff_utc=future.iloc[0].kickoff_utc,
                stats_available_at=future.iloc[0].stats_available_at,
                kickoff_precision="minute",
                home_team_id=1,
                away_team_id=3,
                is_finished=False,
            )
        )
        session.flush()
        prediction = serving.forecast(
            session, 1000, as_of=datetime(2024, 8, 15, tzinfo=timezone.utc), explain=False
        )
        session.commit()
        assert prediction.model_version == version
        assert prediction.prob_home + prediction.prob_draw + prediction.prob_away == pytest.approx(1)
        assert len(prediction.score_matrix) == 6
        assert sum(map(sum, prediction.score_matrix)) + prediction.matrix_tail_mass == pytest.approx(1)
