"""Round horizons and isolation between observed scores and prematch model inputs."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from src.etl.common import SourceSchemaError
from src.etl.live_scores import normalize_scores
from src.fixtures import next_gameweeks
from src.models.draws import draw_summary, fit_draw_bias, recalibrate_draw
from src.models.season import detailed_metrics

NOW = datetime(2026, 11, 29, 14, tzinfo=timezone.utc)


def game(identifier: int, week: int | None, hours: int, finished: bool = False):
    return SimpleNamespace(
        id=identifier, gameweek=week, kickoff_utc=NOW + timedelta(hours=hours), is_finished=finished
    )


def test_round_window_includes_live_round_but_no_third_distant_round():
    fixtures = [game(1, 12, -1), game(2, 13, 100), game(3, 14, 200), game(4, 11, -200, True)]
    assert next_gameweeks(fixtures, NOW, {1}) == [12, 13]
    assert next_gameweeks(fixtures, NOW) == [13, 14]


def test_postponed_rounds_are_ordered_by_actual_kickoff_not_round_number():
    fixtures = [game(1, 15, 3), game(2, 10, 50), game(3, 16, 70), game(4, None, 1)]
    assert next_gameweeks(fixtures, NOW) == [15, 10]
    assert next_gameweeks([game(1, 38, -1, True)], NOW) == []


def test_scoreboard_does_not_infer_started_or_final_from_clock_or_goals():
    fixture = dict(
        id=1,
        kickoff_time="2026-11-29T12:00:00Z",
        started=False,
        finished=False,
        finished_provisional=False,
        team_h_score=None,
        team_a_score=None,
        minutes=0,
    )
    state = normalize_scores([fixture], NOW)[1]
    assert state["started"] is False and state["home_score"] is None and state["elapsed_minutes"] is None
    fixture.update(started=True, team_h_score=1, team_a_score=1, minutes=72)
    state = normalize_scores([fixture], NOW)[1]
    assert (state["home_score"], state["away_score"], state["elapsed_minutes"], state["finished"]) == (
        1,
        1,
        72,
        False,
    )
    fixture["finished_provisional"] = True
    assert normalize_scores([fixture], NOW)[1]["finished"] is False
    fixture["team_h_score"] = -1
    with pytest.raises(SourceSchemaError):
        normalize_scores([fixture], NOW)


def test_missing_live_schema_fails_instead_of_fabricating_status():
    with pytest.raises(SourceSchemaError):
        normalize_scores([dict(id=1)], NOW)


@pytest.mark.parametrize("invalid", [{"team_h_score": None}, {"team_a_score": True}, {"finished": "false"}])
def test_confirmed_results_require_valid_flags_and_both_scores(invalid):
    fixture = dict(
        id=1,
        kickoff_time=NOW.isoformat(),
        started=True,
        finished=True,
        finished_provisional=True,
        team_h_score=1,
        team_a_score=0,
        minutes=90,
    )
    fixture.update(invalid)
    with pytest.raises(SourceSchemaError):
        normalize_scores([fixture], NOW)


def test_draw_probabilities_can_be_calibrated_without_any_draw_argmax():
    p = np.tile([0.4, 0.28, 0.32], (100, 1))
    y = np.array([0] * 40 + [1] * 28 + [2] * 32)
    score = detailed_metrics(y, p)
    draws = draw_summary(score)
    assert draws["actual"] == 28 and draws["predicted"] == 0
    assert draws["observed_rate"] == pytest.approx(draws["mean_probability"])
    assert abs(fit_draw_bias(y, p)) < 0.0001
    adjusted = recalibrate_draw(p, 0.3)
    assert np.allclose(adjusted.sum(1), 1)
    assert np.allclose(adjusted[:, 0] / adjusted[:, 2], p[:, 0] / p[:, 2])
    assert (adjusted[:, 1] > p[:, 1]).all()


def test_scoreboard_refresh_scopes_reused_fpl_ids_and_preserves_final_columns(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from src.db.models import Base, Match
    from src.etl import live_scores

    db = create_engine("sqlite://")
    Base.metadata.create_all(db)
    fixture = dict(
        id=1,
        kickoff_time=NOW.isoformat(),
        started=True,
        finished=False,
        finished_provisional=False,
        team_h_score=3,
        team_a_score=2,
        minutes=71,
    )
    monkeypatch.setattr(live_scores, "download", lambda *args: (json.dumps([fixture]).encode(), NOW))
    monkeypatch.setattr(live_scores, "current_season", lambda: 2026)
    captured = []
    monkeypatch.setattr(live_scores, "upsert", lambda s, model, rows, keys: captured.extend(rows))
    with Session(db) as session:
        for identifier, season, finished in [(1, "2025-26", True), (2, "2026-27", False)]:
            session.add(
                Match(
                    id=identifier,
                    season=season,
                    gameweek=12,
                    kickoff_utc=NOW,
                    stats_available_at=NOW + timedelta(hours=3),
                    home_team_id=1,
                    away_team_id=2,
                    fpl_fixture_id=1,
                    is_finished=finished,
                    fthg=0 if finished else None,
                    ftag=0 if finished else None,
                    ftr="D" if finished else None,
                )
            )
        session.flush()
        assert live_scores.refresh_scores(session) == 1
        assert [row["match_id"] for row in captured] == [2]
        assert session.get(Match, 2).fthg is None and session.get(Match, 2).is_finished is False
        assert session.get(Match, 1).fthg == 0
    db.dispose()


@pytest.mark.parametrize("home,away,result", [(2, 1, "H"), (0, 0, "D"), (1, 3, "A")])
def test_confirmed_score_reconciles_an_old_match_without_rewriting_prediction(
    monkeypatch, home, away, result
):
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import Session
    from src.db.models import Base, FixtureLiveState, Match, Prediction
    from src.etl import live_scores

    db = create_engine("sqlite://")
    Base.metadata.create_all(db)
    kickoff = NOW - timedelta(days=2)
    fixture = dict(
        id=1,
        kickoff_time=kickoff.isoformat(),
        started=True,
        finished=True,
        finished_provisional=True,
        team_h_score=home,
        team_a_score=away,
        minutes=90,
    )
    monkeypatch.setattr(live_scores, "current_season", lambda: 2026)
    monkeypatch.setattr(live_scores, "download", lambda *args: (json.dumps([fixture]).encode(), NOW))
    with Session(db) as session:
        session.add(
            Match(
                id=1,
                season="2026-27",
                gameweek=12,
                kickoff_utc=kickoff,
                stats_available_at=kickoff + timedelta(hours=3),
                home_team_id=1,
                away_team_id=2,
                fpl_fixture_id=1,
                is_finished=False,
            )
        )
        session.flush()
        session.add(
            Prediction(
                match_id=1,
                model_version="frozen",
                prob_home=0.6,
                prob_draw=0.25,
                prob_away=0.15,
                lambda_home=1.5,
                lambda_away=1.0,
                score_matrix=[[1 / 36] * 6 for _ in range(6)],
                matrix_tail_mass=0.0,
                markets={},
                shap_top_factors={},
                as_of=kickoff - timedelta(minutes=20),
                created_at=kickoff - timedelta(minutes=19),
                prediction_kind="live",
                fixture_kickoff_utc=kickoff,
                component_probabilities={},
            )
        )
        session.flush()
        prediction = session.scalar(select(Prediction))
        saved = {column.name: getattr(prediction, column.name) for column in Prediction.__table__.columns}
        assert live_scores.refresh_scores(session) == 1
        session.flush()
        match = session.get(Match, 1)
        assert (match.fthg, match.ftag, match.ftr, match.is_finished) == (home, away, result, True)
        assert session.get(FixtureLiveState, 1).finished is True
        # Repeated polls are idempotent and a lagging provisional flag cannot undo a final.
        fixture.update(finished=False, team_h_score=9)
        live_scores.refresh_scores(session)
        session.flush()
        assert (match.fthg, match.ftag, match.ftr, match.is_finished) == (home, away, result, True)
        assert {
            column.name: getattr(prediction, column.name) for column in Prediction.__table__.columns
        } == saved
        assert len(session.scalars(select(Prediction)).all()) == 1
    db.dispose()


def test_poll_catches_missed_finals_after_six_hours_and_throttles_off_match_requests():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from src.db.models import Base, FixtureLiveState, Match
    from src.etl.live_scores import score_poll_due

    db = create_engine("sqlite://")
    Base.metadata.create_all(db)
    with Session(db) as session:
        kickoff = NOW - timedelta(days=2)
        match = Match(
            id=1,
            season="2026-27",
            gameweek=12,
            kickoff_utc=kickoff,
            stats_available_at=kickoff + timedelta(hours=3),
            home_team_id=1,
            away_team_id=2,
            fpl_fixture_id=1,
            is_finished=False,
        )
        session.add(match)
        session.flush()
        state = FixtureLiveState(
            match_id=1,
            fixture_kickoff_utc=kickoff,
            started=True,
            finished=False,
            finished_provisional=True,
            home_score=2,
            away_score=1,
            elapsed_minutes=90,
            observed_at=NOW - timedelta(days=1),
        )
        session.add(state)
        session.flush()
        assert score_poll_due(session, NOW) is True
        state.observed_at = NOW - timedelta(minutes=14)
        assert score_poll_due(session, NOW) is False
        state.observed_at = NOW - timedelta(minutes=16)
        assert score_poll_due(session, NOW) is True
        match.is_finished, match.fthg, match.ftag, match.ftr = True, 2, 1, "H"
        assert score_poll_due(session, NOW) is False
        state.observed_at = NOW - timedelta(hours=2)
        assert score_poll_due(session, NOW) is True
        # Last season's observations cannot suppress the initial current-season poll.
        match.season = "2025-26"
        state.observed_at = NOW
        assert score_poll_due(session, NOW) is True
    db.dispose()


def test_full_refresh_recovers_overdue_results_and_updates_distant_fixtures_daily(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.api import jobs
    from src.db.models import Base, Match, PipelineRun

    db = create_engine("sqlite://")
    Base.metadata.create_all(db)
    factory = sessionmaker(db)
    monkeypatch.setattr(jobs, "session_factory", lambda: factory)
    monkeypatch.setattr(jobs, "utcnow", lambda: NOW)
    refreshed = []
    monkeypatch.setattr(jobs, "run_refresh", lambda: refreshed.append(True))
    with factory.begin() as session:
        kickoff = NOW - timedelta(days=2)
        session.add(
            Match(
                id=1,
                season="2026-27",
                gameweek=12,
                kickoff_utc=kickoff,
                stats_available_at=kickoff + timedelta(hours=3),
                home_team_id=1,
                away_team_id=2,
                is_finished=False,
            )
        )
        session.add(
            PipelineRun(
                id="recent",
                status="succeeded",
                started_at=NOW - timedelta(hours=3),
                finished_at=NOW - timedelta(hours=2),
                details={},
            )
        )
    jobs.scheduled_refresh()
    assert len(refreshed) == 1
    # A failed/busy attempt leaves the last successful timestamp unchanged and is retried.
    jobs.scheduled_refresh()
    assert len(refreshed) == 2
    with factory.begin() as session:
        match = session.get(Match, 1)
        match.is_finished, match.fthg, match.ftag, match.ftr = True, 2, 1, "H"
    jobs.scheduled_refresh()
    assert len(refreshed) == 2
    with factory.begin() as session:
        run = session.get(PipelineRun, "recent")
        run.finished_at = NOW - timedelta(days=2)
    jobs.scheduled_refresh()
    assert len(refreshed) == 3
    with factory.begin() as session:
        session.get(Match, 1).is_finished = False
        session.get(PipelineRun, "recent").finished_at = NOW - timedelta(minutes=5)
    jobs.scheduled_refresh()
    assert len(refreshed) == 3  # Do not repeat the expensive successful refresh every minute.
    db.dispose()
