"""Deterministic synthetic fixtures for invariants, never production demo data."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def matches() -> pd.DataFrame:
    """Six clubs with reproducible scores and genuine temporal ordering."""
    rng = np.random.default_rng(123)
    rows = []
    for i in range(72):
        home, away = (i % 6) + 1, ((i + 2 + i // 6) % 6) + 1
        if away == home:
            away = away % 6 + 1
        kickoff = pd.Timestamp("2022-08-01T15:00:00Z") + timedelta(days=i * 2)
        hg, ag = int(rng.poisson(1.7)), int(rng.poisson(1.2))
        rows.append(
            dict(
                id=i + 1,
                season="2022-23",
                gameweek=i // 3 + 1,
                kickoff_utc=kickoff,
                kickoff_precision="minute",
                stats_available_at=kickoff + timedelta(hours=3),
                home_team_id=home,
                away_team_id=away,
                is_finished=True,
                fthg=hg,
                ftag=ag,
                ftr="H" if hg > ag else "A" if ag > hg else "D",
                home_xg=1.5 + i / 100,
                away_xg=1.1,
                home_sot=4.0,
                away_sot=3.0,
                home_ppda=10.0,
                away_ppda=12.0,
                odds_home=2.0,
                odds_draw=3.5,
                odds_away=4.0,
                odds_source="pinnacle_closing",
            )
        )
    return pd.DataFrame(rows)
