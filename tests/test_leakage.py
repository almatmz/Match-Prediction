"""Adversarial point-in-time invariants across current, future and equal-time matches."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.features.build import build_features
from src.features.elo import Elo
from src.features.squad_strength import squad_at


def test_changing_future_and_current_results_cannot_change_past_features(matches):
    original = build_features(matches)
    modified = matches.copy()
    modified.loc[
        modified.id >= 35, ["fthg", "ftag", "home_xg", "away_xg", "home_sot", "away_sot", "home_ppda"]
    ] = 99
    changed = build_features(modified)
    assert_frame_equal(original.loc[:35], changed.loc[:35])
    assert not original.loc[36:].equals(changed.loc[36:])


def test_postmatch_fields_and_target_are_not_feature_columns(matches):
    features = build_features(matches)
    forbidden = {"id", "season", "fthg", "ftag", "ftr", "home_xg", "away_xg", "home_sot", "odds_home"}
    assert not forbidden.intersection(features.columns)
    assert features.loc[1, "elo_home"] == 1500
    assert np.isnan(features.loc[1, "ewma5_xg_home"])


def test_equal_kickoffs_are_not_order_dependent(matches):
    same = matches.head(3).copy()
    same["kickoff_utc"] = same.kickoff_utc.iloc[0]
    same["stats_available_at"] = same.kickoff_utc + timedelta(hours=3)
    first = build_features(same)
    shuffled = build_features(same.iloc[::-1])
    assert_frame_equal(first.sort_index(), shuffled.sort_index())
    assert (first.elo_home == 1500).all()
    assert first.ewma5_goals_for_home.isna().all()


def test_started_but_not_available_result_is_excluded(matches):
    subset = matches.head(2).copy()
    subset.loc[1, "kickoff_utc"] = subset.loc[0, "kickoff_utc"] + timedelta(hours=1)
    subset.loc[1, "stats_available_at"] = subset.loc[1, "kickoff_utc"] + timedelta(hours=3)
    features = build_features(subset)
    assert features.loc[2, "elo_home"] == 1500
    assert features.loc[2, "history_count_home"] == 0


def test_strict_availability_equality_excluded(matches):
    subset = matches.head(2).copy()
    subset.loc[1, "kickoff_utc"] = subset.loc[0, "stats_available_at"]
    subset.loc[1, "stats_available_at"] = subset.loc[1, "kickoff_utc"] + timedelta(hours=3)
    features = build_features(subset)
    assert features.loc[2, "history_count_home"] == 0


def test_prediction_as_of_uses_now_not_future_fixture_time(matches):
    cutoff = matches.kickoff_utc.iloc[20]
    first = build_features(matches, as_of=cutoff.to_pydatetime(), query_ids=[60])
    altered = matches.copy()
    altered.loc[altered.kickoff_utc >= cutoff, "fthg"] = 100
    assert_frame_equal(first, build_features(altered, as_of=cutoff.to_pydatetime(), query_ids=[60]))


def test_invalid_observation_time_rejected(matches):
    matches.loc[0, "stats_available_at"] = matches.loc[0, "kickoff_utc"]
    with pytest.raises(ValueError, match="strictly after"):
        build_features(matches)


def test_elo_zero_sum_and_home_advantage():
    elo = Elo()
    elo.update(1, 2, 1, 1)
    assert elo.rating(1) < 1500
    assert elo.rating(2) > 1500
    assert elo.rating(1) + elo.rating(2) == pytest.approx(3000)


def player_history():
    return pd.DataFrame(
        [
            dict(
                season="2023-24",
                gameweek=1,
                fixture_id=1,
                player_id=1,
                team_id=1,
                position=4,
                xg=0.4,
                xa=0.2,
                ict_index=10.0,
                kickoff_utc=pd.Timestamp("2023-08-10T12:00Z"),
                stats_available_at=pd.Timestamp("2023-08-10T15:00Z"),
            )
        ]
    )


def test_future_availability_snapshot_cannot_rewrite_injury_history():
    stats = player_history()
    cutoff = pd.Timestamp("2023-08-15T12:00Z")
    unknown = squad_at(stats, pd.DataFrame(), "2023-24", 1, cutoff)
    future = pd.DataFrame(
        [
            dict(
                season="2023-24",
                player_id=1,
                team_id=1,
                status="i",
                chance_of_playing=0,
                recorded_at=cutoff + timedelta(hours=1),
            )
        ]
    )
    result = squad_at(stats, future, "2023-24", 1, cutoff)
    assert result["squad_baseline_xgi_attack"] == pytest.approx(0.6)
    assert result["squad_availability_coverage"] == unknown["squad_availability_coverage"] == 0
    assert np.isnan(result["squad_loss_index"])
    assert np.isnan(result["squad_available_xgi_attack"])


def test_known_injury_and_75_percent_rule():
    stats = player_history()
    cutoff = pd.Timestamp("2023-08-15T12:00Z")
    availability = pd.DataFrame(
        [
            dict(
                season="2023-24",
                player_id=1,
                team_id=1,
                status="d",
                chance_of_playing=75,
                recorded_at=cutoff - timedelta(hours=1),
            )
        ]
    )
    assert squad_at(stats, availability, "2023-24", 1, cutoff)["squad_loss_index"] == 0
    availability["chance_of_playing"] = 50
    assert squad_at(stats, availability, "2023-24", 1, cutoff)["squad_loss_index"] == 1


def test_season_scoped_player_ids_do_not_cross_seasons():
    stats = player_history()
    result = squad_at(stats, pd.DataFrame(), "2024-25", 1, pd.Timestamp("2024-08-15T12:00Z"))
    assert result["squad_history_players"] == 0
