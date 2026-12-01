"""Temporal invariants and source edge cases for the operational season profile."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.etl.common import SourceSchemaError
from src.etl.fpl_results import fixture_results, resolve_postponed
from src.features.core import build_core, team_observations
from src.models.season import block_intervals, detailed_metrics, elo_probabilities


def test_fpl_results_use_both_opponent_groups():
    frame = pd.DataFrame(
        [
            dict(
                fixture=1,
                opponent_team=2,
                was_home=True,
                team_h_score=2,
                team_a_score=1,
                kickoff_time="2026-08-01T12:00Z",
                round=1,
            ),
            dict(
                fixture=1,
                opponent_team=1,
                was_home=False,
                team_h_score=2,
                team_a_score=1,
                kickoff_time="2026-08-01T12:00Z",
                round=1,
            ),
        ]
    )
    result = fixture_results(frame, {1: 3, 2: 8}, "2026-27")[0]
    assert (result["home_team_id"], result["away_team_id"], result["ftr"]) == (3, 8, "H")
    frame.loc[1, "team_h_score"] = 3
    with pytest.raises(SourceSchemaError):
        fixture_results(frame, {1: 3, 2: 8}, "2026-27")


def test_postponed_zero_minute_rows_are_removed_without_changing_real_stats():
    frame = pd.DataFrame(
        [
            dict(fixture=275, kickoff_time="2020-03-11T19:30Z", minutes=0),
            dict(fixture=275, kickoff_time="2020-06-17T19:15Z", minutes=90),
        ]
    )
    result = resolve_postponed(frame)
    assert result.minutes.tolist() == [90]
    frame.loc[0, "minutes"] = 90
    with pytest.raises(SourceSchemaError):
        resolve_postponed(frame)


def test_core_features_do_not_read_current_or_future_results(matches):
    before = build_core(matches, pd.DataFrame())
    changed = matches.copy()
    changed.loc[changed.id >= 35, ["fthg", "ftag"]] = 99
    after = build_core(changed, pd.DataFrame())
    assert_frame_equal(before.loc[:35], after.loc[:35])
    assert not any("_ppda" in name or "ewma5_xg_" in name for name in before.columns)


def team_players(xg=None):
    return pd.DataFrame(
        [
            dict(
                season="2022-23",
                fixture_id=1,
                team_id=1,
                kickoff_utc=pd.Timestamp("2022-08-01T15:00Z"),
                stats_available_at=pd.Timestamp("2022-08-01T18:00Z"),
                position=4,
                minutes=90,
                xg=xg,
                xa=xg,
                ict_index=1.0,
            )
            for _ in range(11)
        ]
    )


def test_absent_fpl_xg_does_not_turn_into_zero_for_other_lines():
    rows = team_observations(team_players())
    assert rows.fpl_xg.isna().all()
    assert rows.filter(like="fpl_xgi_").isna().all().all()


def test_real_player_xg_is_aggregated_in_its_own_source_family():
    rows = team_observations(team_players(0.1))
    assert rows.iloc[0].fpl_xg == pytest.approx(1.1)
    assert rows.iloc[0].fpl_xgi_attack == pytest.approx(2.2)
    assert rows.iloc[0].fpl_xgi_defence == 0


def test_fpl_own_fixture_output_is_shifted(matches):
    x = build_core(matches, team_players(0.1))
    assert pd.isna(x.loc[1, "ewma5_fpl_xg_home"])


def test_future_player_output_cannot_rewrite_past_features(matches):
    past = team_players(0.1)
    future = team_players(0.3).assign(
        fixture_id=36,
        kickoff_utc=matches.kickoff_utc.iloc[35],
        stats_available_at=matches.stats_available_at.iloc[35],
    )
    stats = pd.concat([past, future], ignore_index=True)
    before = build_core(matches, stats)
    stats.loc[stats.fixture_id == 36, ["xg", "xa", "ict_index"]] = 99
    after = build_core(matches, stats)
    assert_frame_equal(before.loc[:36], after.loc[:36])


def test_davidson_elo_and_evaluation_are_valid_three_class_probabilities():
    x = pd.DataFrame({"elo_diff": [0.0, 200.0, -200.0]})
    p = elo_probabilities(x, 0.8)
    assert np.allclose(p.sum(1), 1)
    assert p[1, 0] > p[0, 0] > p[2, 0]
    report = detailed_metrics(np.array([0, 1, 2]), p)
    assert np.asarray(report["confusion_matrix"]).sum() == 3
    assert 0 <= report["ece"] <= 1
    assert 0 <= report["brier_score"] <= 2


def test_matchday_bootstrap_is_reproducible():
    y = np.array([0, 1, 2, 0])
    p = np.full((4, 3), 1 / 3)
    days = pd.Series(pd.to_datetime(["2026-08-01", "2026-08-01", "2026-08-02", "2026-08-03"], utc=True))
    assert block_intervals(y, p, days, 30) == block_intervals(y, p, days, 30)


def test_saved_forecasts_require_matching_fixture_and_pre_match_cutoff():
    from src.models.season import eligible_saved_predictions

    kickoff = pd.Timestamp("2026-11-29T15:00Z")
    query = pd.DataFrame({"id": [1, 2, 3, 4], "kickoff_utc": [kickoff] * 4})
    before, after = kickoff - pd.Timedelta(hours=1), kickoff + pd.Timedelta(hours=3)
    rows = []
    for identifier in range(1, 5):
        rows.append(
            dict(
                match_id=identifier,
                model_version="frozen",
                fixture_kickoff_utc=kickoff,
                as_of=before,
                created_at=before,
                prediction_kind="live",
            )
        )
    rows[1].update(created_at=after, prediction_kind="retrospective")
    rows[2]["as_of"] = kickoff  # Information available at kickoff is not strictly before it.
    rows[3]["fixture_kickoff_utc"] = kickoff + pd.Timedelta(days=1)  # Rescheduled prediction.
    rows.append({**rows[0], "fixture_kickoff_utc": kickoff + pd.Timedelta(hours=1), "created_at": after})
    rows.append({**rows[0], "model_version": "another-version", "created_at": after})
    saved = eligible_saved_predictions(pd.DataFrame(rows), query, "frozen")
    assert saved.index.tolist() == [1, 2]
    assert bool(saved.loc[1, "published_before_kickoff"]) is True
    assert bool(saved.loc[2, "published_before_kickoff"]) is False
