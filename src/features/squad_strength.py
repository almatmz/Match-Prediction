"""FPL rolling player output and as-observed availability, never inferred injuries."""

import numpy as np
import pandas as pd

LINES = {1: "goalkeeper", 2: "defence", 3: "midfield", 4: "attack"}


def squad_at(
    stats: pd.DataFrame, availability: pd.DataFrame, season: str, team: int, cutoff: pd.Timestamp
) -> dict:
    """Use prior player fixtures grouped into the last five observed gameweeks.

    Unknown availability remains unknown. Historical player output may be used
    as a baseline; it is never relabelled as available squad strength.
    """
    output = {
        f"squad_{kind}_{line}": np.nan
        for kind in ("baseline_xgi", "baseline_ict", "available_xgi", "available_ict")
        for line in LINES.values()
    }
    output.update(squad_loss_index=np.nan, squad_availability_coverage=0.0, squad_history_players=0.0)
    if stats.empty:
        return output
    eligible = stats[
        (stats.season == season) & (stats.kickoff_utc < cutoff) & (stats.stats_available_at < cutoff)
    ].copy()
    if eligible.empty:
        return output
    # Transfers: last observed fixture determines club. No end-season players_raw.team join.
    eligible = eligible.sort_values(["kickoff_utc", "fixture_id"])
    latest = eligible.groupby("player_id", sort=False).tail(1)
    roster = latest[latest.team_id == team]
    if roster.empty:
        return output
    rows = []
    for player in roster.itertuples(index=False):
        history = eligible[eligible.player_id == player.player_id]
        weeks = (
            history.groupby("gameweek", sort=False)
            .agg(
                xg=("xg", lambda x: x.sum(min_count=1)),
                xa=("xa", lambda x: x.sum(min_count=1)),
                ict=("ict_index", lambda x: x.sum(min_count=1)),
                last_kickoff=("kickoff_utc", "max"),
            )
            .sort_values("last_kickoff")
            .tail(5)
        )
        # Double gameweeks contribute both fixtures to the same round.
        rows.append(
            {
                "player_id": player.player_id,
                "position": player.position,
                "xgi": (weeks.xg + weeks.xa).mean(),
                "ict": weeks.ict.mean(),
            }
        )
    players = pd.DataFrame(rows)
    output["squad_history_players"] = float(len(players))
    observed = availability
    if not observed.empty:
        observed = observed[
            (observed.season == season)
            & (observed.recorded_at < cutoff)
            & (observed.recorded_at >= cutoff - pd.Timedelta(hours=48))
        ]
        observed = observed.sort_values("recorded_at").groupby("player_id", sort=False).tail(1)
        observed = observed[observed.team_id == team]
    if observed.empty:
        players["status"] = None
        players["chance_of_playing"] = np.nan
    else:
        players = players.merge(
            observed[["player_id", "status", "chance_of_playing"]],
            on="player_id",
            how="left",
            validate="one_to_one",
        )
    known = players.status.notna()
    available = known & ((players.status == "a") | (players.chance_of_playing >= 75))
    output["squad_availability_coverage"] = float(known.mean())
    for position, line in LINES.items():
        group = players.position == position
        for metric in ("xgi", "ict"):
            output[f"squad_baseline_{metric}_{line}"] = players.loc[group, metric].sum(min_count=1)
            # Partial roster observation cannot yield a trustworthy aggregate.
            if known.all():
                output[f"squad_available_{metric}_{line}"] = (
                    players.loc[group & available, metric].sum(min_count=1)
                    if (group & available).any()
                    else 0.0
                )
    baseline = players.ict.sum(min_count=1)
    if known.all() and pd.notna(baseline) and baseline > 0:
        output["squad_loss_index"] = float(players.loc[~available, "ict"].sum() / baseline)
    return output


def squad_features(queries: pd.DataFrame, stats: pd.DataFrame, availability: pd.DataFrame) -> pd.DataFrame:
    """Compute team-line aggregates at each fixture's prediction cutoff."""
    output = []
    for query in queries.itertuples(index=False):
        row = {"id": query.id}
        for side in ("home", "away"):
            row.update(
                {
                    f"{name}_{side}": value
                    for name, value in squad_at(
                        stats, availability, query.season, getattr(query, f"{side}_team_id"), query.cutoff
                    ).items()
                }
            )
        output.append(row)
    return pd.DataFrame(output).set_index("id")
