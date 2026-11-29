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
