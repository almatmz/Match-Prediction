"""Shifted EWM event streams, fixture rest and stadium-distance context."""

import math

import numpy as np
import pandas as pd

from src.config.teams import TeamRegistry

METRICS = ("goals_for", "goals_against", "xg", "xga", "shots_on_target", "ppda")


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle kilometres between two WGS84 points."""
    a, b, c, d = map(math.radians, (lat1, lon1, lat2, lon2))
    value = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, value))))


def long_results(matches: pd.DataFrame) -> pd.DataFrame:
    """Two observation rows per completed match, indexed by availability time."""
    parts = []
    for side, opposite in [("home", "away"), ("away", "home")]:
        played = matches[matches.is_finished].copy()
        parts.append(
            pd.DataFrame(
                {
                    "team_id": played[f"{side}_team_id"],
                    "venue": side,
                    "event_time": played.stats_available_at,
                    "played_at": played.kickoff_utc,
                    "id": played.id,
                    "goals_for": played["fthg" if side == "home" else "ftag"],
                    "goals_against": played["ftag" if side == "home" else "fthg"],
                    "xg": played[f"{side}_xg"],
                    "xga": played[f"{opposite}_xg"],
                    "shots_on_target": played[f"{side}_sot"],
                    "ppda": played[f"{side}_ppda"],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _stream(
    observations: pd.DataFrame, queries: pd.DataFrame, metrics: tuple[str, ...] = METRICS
) -> pd.DataFrame:
    """Queries precede equal-time observations; shifted EWM cannot read the query's result."""
    observed = observations.assign(priority=1, query=False)
    requested = queries.assign(event_time=queries.cutoff, priority=0, query=True)
    stream = pd.concat([observed, requested], ignore_index=True).sort_values(["event_time", "priority", "id"])
    out = pd.DataFrame(index=stream.index)
    for span in (5, 10):
        for metric in metrics:
            # ignore_na means query events never change decay or create synthetic matches.
            out[f"ewma{span}_{metric}"] = (
                stream[metric].ewm(span=span, adjust=False, ignore_na=True).mean().shift(1)
            )
    out["previous_kickoff"] = stream.played_at.ffill().shift(1)
    out["history_count"] = (~stream["query"]).cumsum().shift(1, fill_value=0)
    out["id"] = stream.id
    return out.loc[stream["query"]].set_index("id")


def rolling_features(matches: pd.DataFrame, queries: pd.DataFrame, registry: TeamRegistry) -> pd.DataFrame:
    """All-form and home-only/away-only EWM, with no cross-team fills."""
    observations = long_results(matches)
    output = pd.DataFrame(index=queries.id)
    for side in ("home", "away"):
        for team, requested in queries.groupby(f"{side}_team_id", sort=False):
            history = observations[observations.team_id == team]
            for split, subset in [("all", history), ("venue", history[history.venue == side])]:
                values = _stream(subset, requested)
                for column in values.columns:
                    if column == "previous_kickoff":
                        if split == "all":
                            # Rest is measured at actual fixture kickoff, even if prediction is made earlier.
                            delta = (
                                requested.set_index("id").kickoff_utc - values[column]
                            ).dt.total_seconds() / 86400
                            output.loc[values.index, f"rest_days_{side}"] = delta.clip(lower=0, upper=14)
                    else:
                        name = f"{column}_{side}" if split == "all" else f"{column}_{side}_venue"
                        output.loc[values.index, name] = values[column]
    output["rest_diff"] = output.rest_days_home - output.rest_days_away
    output["attack_defence_home"] = output.ewma5_xg_home / output.ewma5_xga_away.replace(0, np.nan)
    output["attack_defence_away"] = output.ewma5_xg_away / output.ewma5_xga_home.replace(0, np.nan)
    for query in queries.itertuples(index=False):
        day = query.kickoff_utc.date()
        output.loc[query.id, "travel_distance_km"] = haversine(
            *registry.stadium(query.home_team_id, day), *registry.stadium(query.away_team_id, day)
        )
    return output
