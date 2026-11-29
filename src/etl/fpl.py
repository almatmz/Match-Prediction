"""FPL history and genuine observed availability, with season-scoped identities."""

import json
from datetime import timedelta
from typing import Any

import pandas as pd

from src.config.teams import TeamRegistry
from src.etl.common import (
    SourceSchemaError,
    current_season,
    download,
    optional_number,
    read_csv,
    require_columns,
    season_name,
)

BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"


def season_team_map(players_raw: pd.DataFrame, registry: TeamRegistry) -> dict[int, int]:
    """Team ids change annually; team_code is stable. End-season team assignment is NOT player history."""
    require_columns(players_raw, {"id", "element_type", "team", "team_code"}, "FPL players_raw")
    pairs = players_raw[["team", "team_code"]].drop_duplicates()
    result = {}
    for _, row in pairs.iterrows():
        source_id, code = int(row["team"]), int(row["team_code"])
        if code not in registry.by_code:
            raise SourceSchemaError(f"Unknown FPL stable team code {code}")
        mapped = registry.by_code[code]["id"]
        if source_id in result and result[source_id] != mapped:
            raise SourceSchemaError("Conflicting FPL team crosswalk")
        result[source_id] = mapped
    return result


def normalize_history(
    frame: pd.DataFrame,
    positions: dict[int, int],
    team_map: dict[int, int],
    matches: list[dict],
    season: str,
    captured: Any,
) -> list[dict]:
    """Infer historical club from the actual fixture/opponent, never players_raw's final club."""
    require_columns(
        frame,
        {"element", "fixture", "kickoff_time", "opponent_team", "was_home", "minutes", "ict_index", "round"},
        "FPL merged_gw/history",
    )
    lookup: dict[tuple, dict] = {}
    for match in matches:
        day = pd.Timestamp(match["kickoff_utc"]).tz_convert("Europe/London").date()
        lookup[(day, match["away_team_id"], True)] = match
        lookup[(day, match["home_team_id"], False)] = match
    result = []
    for _, row in frame.dropna(subset=["kickoff_time"]).iterrows():
        kickoff = pd.Timestamp(row["kickoff_time"]).tz_convert("UTC")
        opponent = team_map[int(row["opponent_team"])]
        was_home = str(row["was_home"]).lower() in {"true", "1"}
        key = (kickoff.tz_convert("Europe/London").date(), opponent, was_home)
        match = lookup.get(key)
        if match is None:
            raise SourceSchemaError(f"FPL fixture cannot be joined: {season} {key}")
        if not match["is_finished"]:
            continue
        player = int(row["element"])
        if player not in positions:
            raise SourceSchemaError(f"FPL player {player} missing position metadata")
        available = max(kickoff.to_pydatetime() + timedelta(hours=3), match["stats_available_at"])
        result.append(
            dict(
                season=season,
                gameweek=int(row["round"]),
                fixture_id=int(row["fixture"]),
                player_id=player,
                team_id=match["home_team_id"] if was_home else match["away_team_id"],
                position=positions[player],
                minutes=int(row["minutes"]),
                xg=optional_number(row.get("expected_goals")),
                xa=optional_number(row.get("expected_assists")),
                ict_index=optional_number(row.get("ict_index")),
                chance_of_playing=None,
                kickoff_utc=kickoff.to_pydatetime(),
                stats_available_at=available,
                recorded_at=captured,
            )
        )
    return result


def fetch_history(start: int, registry: TeamRegistry, matches: list[dict]) -> list[dict]:
    """2016/17+ CSV; xG/xA are optional and never replaced with goals/assists."""
    if start < 2016:
        return []
    season = season_name(start)
    payload, _ = download(f"{BASE}/{season}/players_raw.csv", "fpl_history", "csv")
    players = read_csv(payload)
    team_map = season_team_map(players, registry)
    positions = dict(zip(players["id"].astype(int), players["element_type"].astype(int)))
    payload, captured = download(f"{BASE}/{season}/gws/merged_gw.csv", "fpl_history", "csv")
    return normalize_history(read_csv(payload), positions, team_map, matches, season, captured)


def fetch_live(registry: TeamRegistry) -> tuple[list[dict], list[dict], dict]:
    """Capture bootstrap and fixtures as observed now; no retrospective injury invention."""
    payload, captured = download("https://fantasy.premierleague.com/api/bootstrap-static/", "fpl_bootstrap")
    bootstrap = json.loads(payload)
    if not {"teams", "elements", "events"} <= bootstrap.keys():
        raise SourceSchemaError("FPL bootstrap missing teams/elements/events")
    # Derive season from the first event, not machine date when API rolls over early.
    first_deadline = pd.Timestamp(bootstrap["events"][0]["deadline_time"])
    start = current_season(first_deadline.to_pydatetime())
    season = season_name(start)
    team_map = {int(t["id"]): registry.resolve(t["name"]) for t in bootstrap["teams"]}
    for team in bootstrap["teams"]:
        if registry.by_id[team_map[int(team["id"])]]["fpl_code"] != int(team["code"]):
            raise SourceSchemaError(f"FPL code/name mismatch: {team['name']}")
    availability = []
    required = {"id", "team", "element_type", "status", "chance_of_playing_next_round"}
    for player in bootstrap["elements"]:
        if not required <= player.keys():
            raise SourceSchemaError("FPL player availability schema changed")
        availability.append(
            dict(
                season=season,
                player_id=int(player["id"]),
                team_id=team_map[int(player["team"])],
                position=int(player["element_type"]),
                status=player["status"],
                chance_of_playing=player["chance_of_playing_next_round"],
                recorded_at=captured,
            )
        )
    payload, _ = download("https://fantasy.premierleague.com/api/fixtures/", "fpl_fixtures")
    fixtures = []
    for fixture in json.loads(payload):
        if not {"id", "event", "kickoff_time", "team_h", "team_a", "finished"} <= fixture.keys():
            raise SourceSchemaError("FPL fixtures schema changed")
        if fixture["kickoff_time"] is None:
            continue  # Unscheduled fixtures have no honest timestamp; retained in raw capture.
        kickoff = pd.Timestamp(fixture["kickoff_time"]).to_pydatetime()
        record = dict(
            season=season,
            gameweek=fixture["event"],
            fpl_fixture_id=fixture["id"],
            kickoff_utc=kickoff,
            kickoff_precision="minute",
            stats_available_at=kickoff + timedelta(hours=3),
            home_team_id=team_map[fixture["team_h"]],
            away_team_id=team_map[fixture["team_a"]],
            is_finished=bool(fixture["finished"]),
            fthg=fixture.get("team_h_score"),
            ftag=fixture.get("team_a_score"),
        )
        hg, ag = record["fthg"], record["ftag"]
        if record["is_finished"] and (hg is None or ag is None):
            raise SourceSchemaError("Finished FPL fixture lacks score")
        record["ftr"] = ("H" if hg > ag else "A" if ag > hg else "D") if record["is_finished"] else None
        fixtures.append(record)
    return fixtures, availability, bootstrap
