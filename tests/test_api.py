"""API auth, empty states and real schema serialization with an isolated local database."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.api.main import app
from src.config import get_settings
from src.config.teams import TeamRegistry
from src.db.models import Base, Match, Team
from src.db.session import get_session
from src.etl.common import utcnow


@pytest.fixture
def client(tmp_path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "artifact_dir", tmp_path)
    monkeypatch.setattr(settings, "admin_token", "a" * 40)
    monkeypatch.setattr(settings, "scheduler_enabled", False)
    db = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(db)
    with Session(db) as session:
        for team in TeamRegistry().teams:
            session.add(Team(**{k: v for k, v in team.items() if k in Team.__table__.columns}))
        kickoff = utcnow() + timedelta(days=1)
        session.add(
            Match(
                season="2026-27",
                gameweek=12,
                kickoff_utc=kickoff,
                stats_available_at=kickoff + timedelta(hours=3),
                home_team_id=1,
                away_team_id=8,
                is_finished=False,
                kickoff_precision="minute",
            )
        )
        session.commit()

    def override():
        with Session(db) as session:
            yield session

    app.dependency_overrides[get_session] = override
    with TestClient(app) as value:
        yield value
    app.dependency_overrides.clear()
    db.dispose()


def test_liveness_and_empty_model_state(client):
    assert client.get("/health/live").status_code == 200
    assert client.get("/model").status_code == 503
    assert client.get("/metrics/backtest").status_code == 404


def test_upcoming_serializes_names_without_fake_prediction(client):
    response = client.get("/fixtures/upcoming")
    assert response.status_code == 200
    fixture = response.json()[0]
    assert fixture["home_team"] == "Arsenal"
    assert fixture["prediction"] is None
    assert fixture["market_probabilities"] is None
    assert fixture["prediction_status"] == "missing"


def test_mutations_require_admin(client):
    assert client.post("/predict", json={"match_id": 1}).status_code == 401
    assert client.post("/pipeline/refresh").status_code == 401
    assert (
        client.post("/predict", headers={"X-Admin-Token": "a" * 40}, json={"match_id": 0}).status_code == 422
    )


def test_no_model_is_503_instead_of_a_dummy_forecast(client):
    response = client.post("/predict", headers={"X-Admin-Token": "a" * 40}, json={"match_id": 1})
    assert response.status_code == 503


def test_match_centre_restricts_future_rounds_and_keeps_live_score_separate(client, monkeypatch):
    from src.api import season_routes
    from src.db.models import FixtureLiveState

    now = utcnow()
    monkeypatch.setattr(season_routes, "utcnow", lambda: now)
    generator = app.dependency_overrides[get_session]()
    session = next(generator)
    try:
        first = session.get(Match, 1)
        first.kickoff_utc = now - timedelta(minutes=50)
        session.add(
            FixtureLiveState(
                match_id=1,
                fixture_kickoff_utc=first.kickoff_utc,
                started=True,
                finished=False,
                finished_provisional=False,
                home_score=1,
                away_score=1,
                elapsed_minutes=45,
                observed_at=now,
            )
        )
        for identifier, week in [(2, 13), (3, 14)]:
            kickoff = now + timedelta(days=identifier * 7)
            session.add(
                Match(
                    id=identifier,
                    season="2026-27",
                    gameweek=week,
                    kickoff_utc=kickoff,
                    stats_available_at=kickoff + timedelta(hours=3),
                    home_team_id=identifier,
                    away_team_id=8,
                    is_finished=False,
                )
            )
        session.commit()
        response = client.get("/fixtures/match-centre?season=2026-27")
        assert response.status_code == 200
        body = response.json()
        assert body["upcoming_gameweeks"] == [12, 13]
        assert [row["id"] for row in body["fixtures"]] == [1, 2]
        row = body["fixtures"][0]
        assert row["match_status"] == "in_progress" and row["live_score"]["home"] == 1
        assert row["fthg"] is None and row["correct"] is None and row["is_finished"] is False
        state = session.get(FixtureLiveState, 1)
        state.observed_at = now - timedelta(minutes=5)
        session.commit()
        assert client.get("/fixtures/match-centre").json()["fixtures"][0]["live_score"]["stale"] is True
        state.finished_provisional = True
        session.commit()
        archive = client.get("/fixtures/match-centre?scope=results").json()
        assert archive["fixtures"][0]["match_status"] == "provisional"
        assert archive["fixtures"][0]["correct"] is None
    finally:
        generator.close()


def test_season_api_shows_actual_score_and_retrospective_provenance(client, monkeypatch):
    from src.api import season_routes
    from src.db.models import FixtureLiveState, Prediction

    monkeypatch.setattr(
        season_routes, "active_manifest", lambda: {"version": "test-season", "champion": "ensemble"}
    )
    generator = app.dependency_overrides[get_session]()
    session = next(generator)
    kickoff = utcnow() - timedelta(days=7)
    try:
        game = session.get(Match, 1)
        game.kickoff_utc = kickoff
        game.stats_available_at = kickoff + timedelta(hours=3)
        game.is_finished = True
        game.fthg, game.ftag, game.ftr = 2, 1, "H"
        session.add(
            Prediction(
                match_id=1,
                model_version="test-season",
                prob_home=0.6,
                prob_draw=0.25,
                prob_away=0.15,
                lambda_home=1.5,
                lambda_away=0.8,
                score_matrix=[[1 / 36] * 6 for _ in range(6)],
                matrix_tail_mass=0.0,
                markets={},
                shap_top_factors={"factors": []},
                as_of=kickoff - timedelta(microseconds=1),
                created_at=utcnow(),
                prediction_kind="retrospective",
                fixture_kickoff_utc=kickoff,
                component_probabilities={"ensemble": [0.6, 0.25, 0.15]},
            )
        )
        session.commit()
        body = client.get("/fixtures/season?season=2026-27").json()
        assert body["summary"]["total"] == 1 and body["summary"]["accuracy"] == 1
        row = body["fixtures"][0]
        assert (row["fthg"], row["ftag"], row["predicted_outcome"], row["correct"]) == (2, 1, "H", True)
        assert row["prediction_status"] == "retrospective"
        # A stale provisional scoreboard must not hide the independently confirmed final.
        session.add(
            FixtureLiveState(
                match_id=1,
                fixture_kickoff_utc=kickoff,
                started=True,
                finished=False,
                finished_provisional=True,
                home_score=0,
                away_score=1,
                elapsed_minutes=90,
                observed_at=kickoff + timedelta(hours=2),
            )
        )
        session.commit()
        row = client.get("/fixtures/match-centre?scope=results").json()["fixtures"][0]
        assert row["match_status"] == "finished" and row["correct"] is True
        # Before confirmation, comparison is exposed separately and excluded from accuracy.
        game.is_finished = False
        game.fthg, game.ftag, game.ftr = None, None, None
        session.commit()
        body = client.get("/fixtures/match-centre?scope=results").json()
        row = body["fixtures"][0]
        assert row["match_status"] == "provisional" and row["correct"] is None
        assert row["provisional_outcome"] == "A" and row["provisional_correct"] is False
        assert body["summary"]["evaluated"] == 0 and body["summary"]["accuracy"] is None
        export = client.get("/analytics/predictions.csv?season=2026-27")
        assert export.status_code == 200 and "test-season" in export.text and "retrospective" in export.text
        from sqlalchemy import select

        prediction = session.scalar(select(Prediction))
        prediction.as_of = kickoff
        session.commit()
        assert client.get("/fixtures/season?season=2026-27").json()["fixtures"][0]["prediction"] is None
        prediction.as_of = kickoff - timedelta(microseconds=1)
        game.kickoff_utc = kickoff + timedelta(days=1)
        session.commit()
        assert client.get("/fixtures/season?season=2026-27").json()["fixtures"][0]["prediction"] is None
    finally:
        generator.close()
