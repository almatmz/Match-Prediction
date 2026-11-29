"""Source column contracts, missing-era fields, identity mapping and odds provenance."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.config.teams import TeamRegistry
from src.etl.common import SourceSchemaError
from src.etl.football_data import parse_matches
from src.etl.fpl import normalize_history, season_team_map
from src.etl.understat import normalize


def test_fd_missing_time_and_no_fake_closing_odds():
    source = pd.DataFrame(
        [
            dict(
                Date="16/08/14",
                HomeTeam="Arsenal",
                AwayTeam="Crystal Palace",
                FTHG=2,
                FTAG=1,
                FTR="H",
                B365H=1.3,
                B365D=5,
                B365A=10,
            )
        ]
    )
    record = parse_matches(source, 2014, TeamRegistry())[0]
    assert record["kickoff_precision"] == "date"
    assert record["odds_source"] == "bet365_preclosing"
    assert record["home_sot"] is None
    assert (record["stats_available_at"] - record["kickoff_utc"]).total_seconds() == 86400


def test_fd_pinnacle_triplet_never_mixed_with_bet365():
    source = pd.DataFrame(
        [
            dict(
                Date="01/09/2024",
                Time="15:00",
                HomeTeam="Arsenal",
                AwayTeam="Chelsea",
                FTHG=0,
                FTAG=0,
                FTR="D",
                PSCH=2.0,
                PSCD=3.0,
                PSCA=None,
                B365CH=2.1,
                B365CD=3.2,
                B365CA=4.0,
            )
        ]
    )
    result = parse_matches(source, 2024, TeamRegistry())[0]
    assert result["odds_source"] == "bet365_closing"
    assert result["odds_home"] == 2.1
    assert result["kickoff_utc"].hour == 14  # BST -> UTC


def test_unknown_club_is_not_fuzzy_matched():
    registry = TeamRegistry()
    with pytest.raises(ValueError, match="Unknown club"):
        registry.resolve("Arsena1")
    assert registry.resolve("Man Utd") == registry.resolve("Manchester United")
    assert registry.resolve("Coventry City") == 35


def test_understat_actual_wide_columns():
    frame = pd.DataFrame(
        [
            dict(
                season_id=2023,
                date="2023-08-15",
                home_team="Arsenal",
                away_team="Chelsea",
                home_xg=1.2,
                away_xg=0.8,
                home_np_xg=1.2,
                away_np_xg=0.8,
                home_ppda=9,
                away_ppda=14,
            )
        ]
    )
    result = normalize(frame, TeamRegistry())[0]
    assert result["home_npxg"] == 1.2
    assert result["home_deep"] is None
    with pytest.raises(SourceSchemaError):
        normalize(frame.drop(columns="home_xg"), TeamRegistry())


def test_fpl_transfer_uses_match_team_and_missing_xg_is_null():
    registry = TeamRegistry()
    # player 1 ended season at Chelsea, yet this historical fixture was Arsenal vs Chelsea.
    raw = pd.DataFrame(
        [dict(id=1, element_type=4, team=2, team_code=8), dict(id=2, element_type=2, team=1, team_code=3)]
    )
    team_map = season_team_map(raw, registry)
    kickoff = pd.Timestamp("2023-08-15T14:00:00Z")
    matches = [
        dict(
            kickoff_utc=kickoff,
            stats_available_at=kickoff + pd.Timedelta(hours=3),
            home_team_id=1,
            away_team_id=8,
            is_finished=True,
        )
    ]
    gw = pd.DataFrame(
        [
            dict(
                element=1,
                fixture=5,
                kickoff_time=kickoff.isoformat(),
                opponent_team=2,
                was_home=True,
                minutes=90,
                ict_index=10,
                round=1,
            )
        ]
    )
    result = normalize_history(gw, {1: 4}, team_map, matches, "2023-24", datetime.now(timezone.utc))[0]
    assert result["team_id"] == 1
    assert result["xg"] is None
    assert result["chance_of_playing"] is None
