"""Training gates and an explicit report of source coverage."""

import pandas as pd


def data_quality(matches: pd.DataFrame, players: pd.DataFrame, last_season: int) -> dict:
    """Check completed protocol seasons; availability has a separate honest coverage status."""
    coverage, failures = {}, []
    for year in range(2014, last_season + 1):
        season = f"{year}-{(year + 1) % 100:02d}"
        rows = matches[matches.season.eq(season) & matches.is_finished]
        advanced = (
            rows[["home_xg", "away_xg", "home_ppda", "away_ppda"]].notna().all(axis=1).mean()
            if len(rows)
            else 0.0
        )
        n_players = 0 if players.empty else int((players.season == season).sum())
        coverage[season] = {
            "finished_matches": len(rows),
            "advanced_match_coverage": float(advanced),
            "fpl_player_fixtures": n_players,
        }
        if len(rows) != 380:
            failures.append(f"{season}: expected 380 completed EPL matches, got {len(rows)}")
        if advanced < 0.95:
            failures.append(f"{season}: xG+PPDA coverage {advanced:.1%} <95%")
        if year >= 2016 and n_players < 5000:
            failures.append(f"{season}: FPL history incomplete ({n_players} player-fixtures)")
    return {
        "seasons": coverage,
        "failures": failures,
        "passed": not failures,
        "availability_note": "Historical merged_gw has no guaranteed pre-match injury snapshots; unavailable features remain missing",
    }
