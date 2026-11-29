"""Football-Data E0: historical results, statistics and explicitly typed odds."""

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from src.config.teams import TeamRegistry
from src.etl.common import (
    SourceSchemaError,
    download,
    optional_number,
    read_csv,
    require_columns,
    season_name,
)

LONDON = ZoneInfo("Europe/London")


def parse_matches(frame: pd.DataFrame, start: int, registry: TeamRegistry) -> list[dict]:
    """Normalize real columns; Time is absent in older seasons and stays date precision."""
    require_columns(frame, {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}, "Football-Data")
    records = []
    for _, row in frame.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).iterrows():
        raw_date = str(row["Date"]).strip()
        parsed = None
        for pattern in ("%d/%m/%Y", "%d/%m/%y"):
            try:
                parsed = datetime.strptime(raw_date, pattern).date()
                break
            except ValueError:
                continue
        if parsed is None:
            raise SourceSchemaError(f"Football-Data: invalid Date {raw_date!r}")
        raw_time = row.get("Time")
        precise = isinstance(raw_time, str) and bool(raw_time.strip())
        local = datetime.combine(
            parsed, datetime.strptime(raw_time.strip(), "%H:%M").time() if precise else time.min, LONDON
        )
        kickoff = local.astimezone(timezone.utc)
        # Date-only rows become available on the following local day, excluding same-day ordering assumptions.
        available = (
            kickoff + timedelta(hours=3)
            if precise
            else datetime.combine(parsed + timedelta(days=1), time.min, LONDON).astimezone(timezone.utc)
        )
        hg, ag = optional_number(row["FTHG"]), optional_number(row["FTAG"])
        finished = hg is not None and ag is not None
        result = "H" if finished and hg > ag else "A" if finished and ag > hg else "D" if finished else None
        if finished and row["FTR"] != result:
            raise SourceSchemaError(f"Football-Data: goals/FTR mismatch on {parsed}")
        record = dict(
            season=season_name(start),
            kickoff_utc=kickoff,
            kickoff_precision="minute" if precise else "date",
            stats_available_at=available,
            home_team_id=registry.resolve(row["HomeTeam"]),
            away_team_id=registry.resolve(row["AwayTeam"]),
            fthg=int(hg) if finished else None,
            ftag=int(ag) if finished else None,
            ftr=result,
            is_finished=finished,
        )
        for db, csv in {"home_shots": "HS", "away_shots": "AS", "home_sot": "HST", "away_sot": "AST"}.items():
            record[db] = optional_number(row.get(csv))
        record.update(odds_home=None, odds_draw=None, odds_away=None, odds_source=None)
        for names, source in [
            (("PSCH", "PSCD", "PSCA"), "pinnacle_closing"),
            (("B365CH", "B365CD", "B365CA"), "bet365_closing"),
            (("B365H", "B365D", "B365A"), "bet365_preclosing"),
        ]:
            odds = [optional_number(row.get(name)) for name in names]
            if all(x is not None and x > 1 for x in odds):
                record.update(zip(("odds_home", "odds_draw", "odds_away"), odds))
                record["odds_source"] = source
                break
        records.append(record)
    if not records:
        raise SourceSchemaError("Football-Data: empty season")
    return records


def fetch(start: int, registry: TeamRegistry) -> list[dict]:
    """Download one EPL season; missing current season is an explicit error."""
    code = f"{start % 100:02d}{(start + 1) % 100:02d}"
    payload, _ = download(f"https://www.football-data.co.uk/mmz4281/{code}/E0.csv", "football_data", "csv")
    return parse_matches(read_csv(payload), start, registry)
