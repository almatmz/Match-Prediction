"""Operational FPL profile: explicit source families, no invented Understat statistics."""

import hashlib
import logging

import joblib
import numpy as np
import pandas as pd

from src.config import get_settings
from src.config.teams import TeamRegistry
from src.features.elo import elo_features
from src.features.rolling import _stream, rolling_features

VERSION = "pit-fpl-v2"
log = logging.getLogger(__name__)


def team_observations(players: pd.DataFrame) -> pd.DataFrame:
    """Aggregate real player-fixture xG/ICT; xG remains NULL before its source introduction."""
    if players.empty:
        return pd.DataFrame()
    keys = ["season", "fixture_id", "team_id", "kickoff_utc", "stats_available_at"]
    data = players.copy()
    data["fpl_xg"] = data.xg
    data["fpl_xa"] = data.xa
    data["fpl_ict"] = data.ict_index
    for position, name in [(1, "goalkeeper"), (2, "defence"), (3, "midfield"), (4, "attack")]:
        data[f"fpl_ict_{name}"] = data.ict_index.where(data.position == position, 0.0)
        data[f"fpl_xgi_{name}"] = (data.xg + data.xa).where(data.position == position, 0.0)
    metrics = [name for name in data if name.startswith("fpl_")]
    totals = data.groupby(keys, dropna=False)[metrics].sum(min_count=1).reset_index()
    minutes = data.groupby(keys, dropna=False).minutes.sum().reset_index(name="team_minutes")
    totals = totals.merge(minutes, on=keys, validate="one_to_one")
    totals.loc[totals.fpl_xg.isna(), [name for name in metrics if "xgi" in name]] = np.nan
    totals.loc[totals.fpl_ict.isna(), [name for name in metrics if name.startswith("fpl_ict_")]] = np.nan
    # Partial player coverage must not be presented as a low-output complete squad.
    totals.loc[totals.team_minutes < 700, metrics] = np.nan
    return totals


def build_core(
    matches: pd.DataFrame, players: pd.DataFrame, as_of: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Shared batch/live feature definition. Current-match rows are query events, never observations."""
    queries = matches[["id", "season", "home_team_id", "away_team_id", "kickoff_utc"]].copy()
    queries["cutoff"] = queries.kickoff_utc
    if as_of is not None:
        queries["cutoff"] = queries.cutoff.clip(upper=as_of)
    base = pd.concat(
        [elo_features(matches, queries), rolling_features(matches, queries, TeamRegistry())], axis=1
    )
    # No silently stale/nonexistent Understat family in this deliberately independent model profile.
    base = base[
        [
            name
            for name in base
            if not any(part in name for part in ("_xg", "_xga", "_ppda", "attack_defence"))
        ]
    ]
    for span in (5, 10):
        for side in ("home", "away"):
            opposite = "away" if side == "home" else "home"
            base[f"goal_matchup{span}_{side}"] = base[f"ewma{span}_goals_for_{side}"] / base[
                f"ewma{span}_goals_against_{opposite}"
            ].clip(lower=0.15)
            base[f"goal_balance{span}_{side}"] = (
                base[f"ewma{span}_goals_for_{side}"] - base[f"ewma{span}_goals_against_{side}"]
            )
    observations = team_observations(players)
    if not observations.empty:
        metrics = tuple(name for name in observations if name.startswith("fpl_"))
        for side in ("home", "away"):
            for team, requested in queries.groupby(f"{side}_team_id", sort=False):
                rows = observations[observations.team_id == team].copy()
                rows = rows.rename(
                    columns={
                        "stats_available_at": "event_time",
                        "kickoff_utc": "played_at",
                        "fixture_id": "id",
                    }
                )
                values = _stream(rows, requested, metrics)
                for name in values:
                    if name.startswith("ewma"):
                        base.loc[values.index, f"{name}_{side}"] = values[name]
    return base.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)


def cached_core(
    matches: pd.DataFrame, players: pd.DataFrame, as_of: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Content-keyed feature cache; changed future data cannot reuse an incompatible frame."""
    digest = hashlib.sha256(VERSION.encode())
    for frame in (matches, players):
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    digest.update(str(as_of).encode())
    root = get_settings().artifact_dir / "feature_cache"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{digest.hexdigest()}.joblib"
    if path.exists():
        return joblib.load(path)
    log.info("Building %s for %d fixtures and %d player records", VERSION, len(matches), len(players))
    result = build_core(matches, players, as_of)
    joblib.dump(result, path, compress=2)
    return result
