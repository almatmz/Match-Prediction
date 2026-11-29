"""Build historical match results directly from actual FPL fixture/player records."""

import logging

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.config.teams import TeamRegistry
from src.db.models import Match, PlayerGWStat
from src.db.session import session_factory
from src.etl.common import SourceSchemaError, download, read_csv, require_columns, season_name
from src.etl.fpl import BASE, normalize_history, season_team_map
from src.etl.pipeline import advisory_lock, seed_teams, upsert

log = logging.getLogger(__name__)


def resolve_postponed(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove cancelled zero-minute rows when an identical FPL fixture was played later."""
    data = frame.dropna(subset=["kickoff_time"]).copy()
    multiple = data.groupby("fixture").kickoff_time.nunique()
    for fixture in multiple[multiple > 1].index:
        group = data[data.fixture == fixture]
        last = pd.to_datetime(group.kickoff_time, utc=True).max()
        earlier = (data.fixture == fixture) & (pd.to_datetime(data.kickoff_time, utc=True) < last)
        if data.loc[earlier, "minutes"].fillna(0).sum() != 0:
            raise SourceSchemaError(f"Conflicting played dates for FPL fixture {fixture}")
        log.info(
            "Discarding %d cancelled zero-minute rows for rescheduled fixture %s", int(earlier.sum()), fixture
        )
        data = data.loc[~earlier]
    return data


def fixture_results(frame: pd.DataFrame, team_map: dict[int, int], season: str) -> list[dict]:
    """Both opponent/venue groups identify each side; never infer a player's club from season end."""
    require_columns(
        frame,
        {"fixture", "opponent_team", "was_home", "team_h_score", "team_a_score", "kickoff_time", "round"},
        "FPL results",
    )
    data = frame.dropna(subset=["kickoff_time"]).copy()
    data["was_home"] = data.was_home.astype(str).str.lower().isin(["true", "1"])
    records = []
    for fixture, group in data.groupby("fixture", sort=False):
        home = group.loc[~group.was_home, "opponent_team"].dropna().unique()
        away = group.loc[group.was_home, "opponent_team"].dropna().unique()
        if len(home) != 1 or len(away) != 1:
            raise SourceSchemaError(f"Ambiguous clubs in FPL fixture {season}/{fixture}")
        values = {}
        for name in ("team_h_score", "team_a_score", "kickoff_time", "round"):
            unique = group[name].dropna().unique()
            if len(unique) != 1:
                raise SourceSchemaError(f"Inconsistent FPL {name} in {season}/{fixture}: {unique}")
            values[name] = unique[0]
        kickoff = pd.Timestamp(values["kickoff_time"])
        if kickoff.tzinfo is None:
            raise SourceSchemaError("FPL kickoff is not timezone aware")
        hg, ag = int(values["team_h_score"]), int(values["team_a_score"])
        records.append(
            dict(
                season=season,
                gameweek=int(values["round"]),
                fpl_fixture_id=int(fixture),
                kickoff_utc=kickoff.to_pydatetime(),
                kickoff_precision="minute",
                stats_available_at=(kickoff + pd.Timedelta(hours=3)).to_pydatetime(),
                home_team_id=team_map[int(home[0])],
                away_team_id=team_map[int(away[0])],
                fthg=hg,
                ftag=ag,
                ftr="H" if hg > ag else "A" if hg < ag else "D",
                is_finished=True,
            )
        )
    pairs = [(r["home_team_id"], r["away_team_id"]) for r in records]
    if len(set(pairs)) != len(pairs):
        raise SourceSchemaError(f"Duplicate club pairs in {season}")
    return records


def ingest_fpl_season(session: Session, year: int, registry: TeamRegistry) -> dict:
    """One source capture supplies verified results and player fixtures, with optional xG kept distinct."""
    season = season_name(year)
    payload, _ = download(f"{BASE}/{season}/players_raw.csv", "fpl_history", "csv")
    players = read_csv(payload)
    teams = season_team_map(players, registry)
    unknown = set(players.element_type.dropna().astype(int)) - {1, 2, 3, 4, 5}
    if unknown:
        raise SourceSchemaError(f"Unknown FPL element types: {unknown}")
    footballers = players[players.element_type.isin([1, 2, 3, 4])]
    positions = dict(zip(footballers.id.astype(int), footballers.element_type.astype(int)))
    payload, captured = download(f"{BASE}/{season}/gws/merged_gw.csv", "fpl_history", "csv")
    frame = resolve_postponed(read_csv(payload))
    matches = fixture_results(frame, teams, season)
    upsert(session, Match, matches, ["season", "home_team_id", "away_team_id"])
    # FPL 2024/25 includes Assistant Manager chip entities (element_type=5), not footballers.
    manager_rows = int((~frame.element.isin(positions)).sum())
    if manager_rows:
        log.info("Excluded %d non-player Assistant Manager records in %s", manager_rows, season)
    frame = frame[frame.element.isin(positions)]
    player_rows = normalize_history(frame, positions, teams, matches, season, captured)
    unique = {}
    for row in player_rows:
        key = (row["season"], row["player_id"], row["fixture_id"])
        if key in unique and unique[key] != row:
            raise SourceSchemaError(f"Conflicting FPL player fixture {key}")
        unique[key] = row
    upsert(session, PlayerGWStat, list(unique.values()), ["season", "player_id", "fixture_id"])
    return {
        "matches": len(matches),
        "player_fixtures": len(unique),
        "source": "vaastav/Fantasy-Premier-League",
    }


def bootstrap_history(start: int = 2016, end: int = 2026, force: bool = False) -> dict:
    """Commit complete seasons independently so a failed network request cannot discard prior work."""
    summary = {}
    for year in range(start, end + 1):
        season = season_name(year)
        with session_factory().begin() as session:
            advisory_lock(session)
            registry = seed_teams(session)
            n = session.scalar(
                select(func.count()).select_from(PlayerGWStat).where(PlayerGWStat.season == season)
            )
            games = session.scalar(
                select(func.count())
                .select_from(Match)
                .where(Match.season == season, Match.is_finished.is_(True))
            )
            if not force and year < end and n >= 10000 and games == 380:
                summary[season] = {"matches": games, "player_fixtures": n, "cached": True}
            else:
                summary[season] = ingest_fpl_season(session, year, registry)
        log.info("FPL %s: %s", season, summary[season])
    return summary
