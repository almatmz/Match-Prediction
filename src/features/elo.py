"""Elo updated only after historical results become available."""

import math

import pandas as pd


class Elo:
    """K=20, home advantage=65, goal-margin multiplier with rating-gap correction."""

    def __init__(self, k: float = 20, home_advantage: float = 65) -> None:
        self.k = k
        self.home_advantage = home_advantage
        self.ratings: dict[int, float] = {}

    def rating(self, team: int) -> float:
        """Unobserved/promoted teams start at 1500; no future-season initialization."""
        return self.ratings.get(team, 1500.0)

    def update(self, home: int, away: int, hg: int, ag: int) -> None:
        """Zero-sum update after a played match, never at its prediction time."""
        rh, ra = self.rating(home), self.rating(away)
        expectation = 1 / (1 + 10 ** ((ra - rh - self.home_advantage) / 400))
        score = 1.0 if hg > ag else 0.0 if hg < ag else 0.5
        winner_gap = (rh - ra) if hg > ag else (ra - rh)
        margin = 1.0 if hg == ag else math.log1p(abs(hg - ag)) * 2.2 / max(0.5, 2.2 + 0.001 * winner_gap)
        delta = self.k * margin * (score - expectation)
        self.ratings[home], self.ratings[away] = rh + delta, ra - delta


def elo_features(matches: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    """Replay result-availability events before each query with strict '<' cutoff."""
    history = matches[matches.is_finished].sort_values(["stats_available_at", "kickoff_utc", "id"])
    records = list(history.itertuples(index=False))
    state, cursor, output = Elo(), 0, []
    for query in queries.sort_values(["cutoff", "id"]).itertuples(index=False):
        while cursor < len(records) and records[cursor].stats_available_at < query.cutoff:
            event = records[cursor]
            if event.kickoff_utc >= query.cutoff:
                raise ValueError("Invalid stats_available_at ordering")
            state.update(event.home_team_id, event.away_team_id, event.fthg, event.ftag)
            cursor += 1
        home, away = state.rating(query.home_team_id), state.rating(query.away_team_id)
        output.append({"id": query.id, "elo_home": home, "elo_away": away, "elo_diff": home - away})
    return pd.DataFrame(output).set_index("id")
